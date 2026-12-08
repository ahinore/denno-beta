//! P-MOE-F5: `qwen4exp` の貪欲 decode 駆動部。
//!
//! [`Qwen4Exp::forward_token`] は 1 トークンぶんの logits を返すところまで出来て
//! いる。このモジュールはその上に「プロンプトを食わせて N トークン伸ばす」層だけ
//! を足す。**新しい数式は書かない** — トークンの埋め込み・層ループ・logits は
//! すべて `Qwen4Exp` の中にある。
//!
//! attention の実装は [`crate::model::qwen4exp::LayerAttn`] 越しなので、
//! ここは `Qwen4Exp` が持っている `attn` をそのまま使う (F4 の full attention が
//! 入っても駆動部は変えなくてよい)。
//!
//! # 決定性
//!
//! 貪欲の規則は 3 つだけ:
//!
//! 1. logits は **f32 の生値**で比べる (丸めない・量子化しない)。
//! 2. 同値のときは **添字が小さい方**を採る (`>` で更新し `>=` にしない)。
//! 3. NaN が 1 つでも混じったらエラーにする (黙って 0 番を返さない)。
//!
//! # 文脈の渡し方
//!
//! [`Qwen4Exp::forward_token`] の契約は「`ctx` は古い順で末尾が現在のトークン」。
//! このモジュールは `tokens` (食わせた全トークン) の**末尾 `ple_window` 個**を
//! そのまま古い順で渡す。PLE の n-gram 索引は `ctx` の末尾 3 個しか見ないので、
//! 窓を切っても意味は変わらず、履歴長に依存しない。
//!
//! 注意: `ple.rs` の [`crate::ple::PleNgram::indices`] は「`ctx[0]` が現在の
//! トークン」(新しい順) を前提にしている。`qwen4exp.rs` の `forward_token_with`
//! は末尾 `n_gram` 個を反転してから `gather` に渡す (P-MOE-F7 で修正済み)。
//! このモジュールは古い順のまま渡してよい。

use crate::model::qwen4exp::{
    one, q4prof, HeadOut, LayerOut, ModelSeqState, Qwen4Exp, Qwen4ExpError, RoleRms, TapTokens,
};

/// `qwen4exp.rs` と同じ「1 行 1 件」のエラー型を使う。
type Result<T> = std::result::Result<T, Qwen4ExpError>;

/// PLE 索引の窓の既定値 (実モデルの `ple.ngram_size` = 3)。
pub const DEFAULT_PLE_WINDOW: usize = 3;

/// decode の駆動設定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderConfig {
    /// KV / ssm 状態を保持する上限トークン数 (プロンプト + 生成の合計)。
    /// 超えたらエラーにする (黙って古いトークンを捨てない。窓の管理は後で設計する)。
    pub max_ctx: usize,
    /// PLE 索引に渡す履歴の窓 (`qwen4exp.ple.ngram_size`)。既定は 3。
    pub ple_window: usize,
}

impl DecoderConfig {
    /// `max_ctx` だけ決めて、PLE の窓は既定 (`DEFAULT_PLE_WINDOW`) にする。
    pub fn new(max_ctx: usize) -> Self {
        DecoderConfig {
            max_ctx,
            ple_window: DEFAULT_PLE_WINDOW,
        }
    }
}

/// logits の argmax。**f32 の生値**で比べ、同値なら添字が小さい方を返す。
///
/// - `logits` が空ならエラー (0 番を返さない)
/// - NaN が 1 つでもあればエラー (位置をメッセージに出す)
/// - `+inf` / `-inf` は比較可能なのでそのまま扱う (NaN だけを弾く)
pub fn argmax(logits: &[f32]) -> Result<usize> {
    if logits.is_empty() {
        return Err(one("argmax: logits が空"));
    }
    let mut best = 0usize;
    let mut best_v = logits[0];
    if best_v.is_nan() {
        return Err(one("argmax: logits[0] が NaN"));
    }
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v.is_nan() {
            return Err(one(format!("argmax: logits[{i}] が NaN")));
        }
        // `>` で更新する (`>=` にすると同値のとき後ろの添字が勝つ)
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    Ok(best)
}

/// argmax の添字をトークン id (u32) に落とす (語彙は u32 に収まる前提)。
fn tok32(i: usize) -> Result<u32> {
    u32::try_from(i).map_err(|_| one(format!("argmax の {i} が u32 に収まらない")))
}

/// P109: [`Qwen4ExpDecoder::spec_verify`] の結果。
#[derive(Debug, Clone)]
pub struct SpecStep {
    /// 確定したトークン列 (古い順)。検証 forward で実際に食ったトークンそのもの:
    /// `q0` と、貪欲照合に一致した draft。**修正トークン (draft と一致しなかった
    /// 貪欲の予測) と全受理の継続トークンは含まれない** — それらは [`Self::logits`]
    /// の argmax になり、次のステップの `q0` として呼び出し側が食わせる。
    /// **EOS は含まない** (serve 契約「EOS は食わない」)。
    pub confirmed: Vec<u32>,
    /// 確定列の末尾で EOS に到達した。EOS は食っていないので
    /// [`Self::confirmed`] には含まれず、[`Self::logits`] は空。
    pub eos: bool,
    /// 続行するときの次の logits。`confirmed` の最後のトークンを
    /// 食い終わった直後の値 (`eos == true` のときは空)。
    pub logits: Vec<f32>,
    /// draft のうち貪欲照合で受理された本数 (診断・受理率の計測用)。
    pub n_accepted: usize,
    /// 実際に照合した draft の本数 (task 1637)。`max_ctx` で切り詰めた後の値
    /// なので、呼び出し側が渡した `draft.len()` より小さいことがある。
    /// 受理率の分母はこれを使う (切り詰めを見落とすと accept が過小に出る)。
    pub n_offered: usize,
}

/// task 206: 1 つの文脈 (会話) ぶんの decoder 状態 = トークン列 + モデルの系列状態。
///
/// [`Qwen4ExpDecoder::take_seq_state`] で取り出し、
/// [`Qwen4ExpDecoder::put_seq_state`] で戻す。取り出し / 復元はどちらも
/// **コピーしない** (KV は `Vec` ごと移す)。重みは含まないので、同じモデルを
/// 共有したまま複数の文脈を持ち回れる。
pub struct DecoderSeqState {
    tokens: Vec<u32>,
    model: ModelSeqState,
}

impl DecoderSeqState {
    /// この状態が食ったトークン列 (古い順)。
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// この状態が持っている RAM バイト数 (KV の容量 + GDN + PLE conv + トークン列)。
    pub fn bytes(&self) -> usize {
        self.model.bytes() + self.tokens.capacity() * std::mem::size_of::<u32>()
    }
}

/// プロンプトを食わせて N トークン貪欲に伸ばす駆動部。
pub struct Qwen4ExpDecoder {
    model: Qwen4Exp,
    cfg: DecoderConfig,
    /// これまでに食わせたトークン (古い順)
    tokens: Vec<u32>,
}

impl Qwen4ExpDecoder {
    pub fn new(model: Qwen4Exp, cfg: DecoderConfig) -> Self {
        Qwen4ExpDecoder {
            model,
            cfg,
            tokens: Vec::new(),
        }
    }

    /// これまでに食わせたトークン (古い順)。
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// 使っている設定。
    pub fn cfg(&self) -> &DecoderConfig {
        &self.cfg
    }

    /// P118: 系列を打ち切って新しい系列の先頭に戻す。
    ///
    /// `tokens` を空にし、モデル側の per-sequence 状態 (PLE conv 履歴、
    /// full attention の KV・pos・QSA、ssm の GDN conv/ssm) を全て消す。
    /// 重み・expert キャッシュは触らない ([`Qwen4Exp::reset`] のドキュメント参照)。
    ///
    /// 契約: reset 直後のこの decoder は [`Qwen4ExpDecoder::new`] 直後と同じ
    /// (同じ入力なら logits が `to_bits` で一致する。テスト
    /// `reset_matches_fresh_decoder_bitexact` が逐次・バッチ prefill の両経路で
    /// 突き合わせる)。forward が途中で失敗して半端に進んだ decoder も、
    /// reset すればこの契約に戻る。
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.model.reset();
        // task 854: 文脈が 0 に戻ったので expert プールの上限も戻す (既定 off)。
        crate::model::expert_vram::note_context(0, self.model.p.kv_bytes_per_token());
    }

    /// task 206: 系列状態の差し替えに対応しているか
    /// ([`Qwen4Exp::seq_state_supported`])。
    pub fn seq_state_supported(&self) -> bool {
        self.model.seq_state_supported()
    }

    /// task 206: この decoder の系列状態 (トークン列 + KV / GDN / PLE conv) を
    /// 取り出し、decoder を新規構築直後と同じ状態に戻す。
    ///
    /// コピーしない (KV は `Vec` ごと移す)。非対応 (QSA 有効など) なら `None` を
    /// 返し、状態は変えない。取り出した状態は [`Self::put_seq_state`] で戻せる。
    pub fn take_seq_state(&mut self) -> Option<DecoderSeqState> {
        let model = self.model.seq_state_take()?;
        let tokens = std::mem::take(&mut self.tokens);
        // task 854: 文脈を手放したので expert プールの上限を戻す (既定 off)。
        crate::model::expert_vram::note_context(0, self.model.p.kv_bytes_per_token());
        Some(DecoderSeqState { tokens, model })
    }

    /// task 206: [`Self::take_seq_state`] で取り出した状態へ戻す。
    /// 今の (空の) 状態は捨てる。形状が違えば `Err` (状態は変えない)。
    pub fn put_seq_state(&mut self, st: DecoderSeqState) -> Result<()> {
        self.model.seq_state_put(st.model)?;
        self.tokens = st.tokens;
        // task 854: 戻した文脈長で expert プールを見直す (既定 off)。
        crate::model::expert_vram::note_context(
            self.tokens.len(),
            self.model.p.kv_bytes_per_token(),
        );
        Ok(())
    }

    /// 層数 (P54: expert 在庫スナップショットの本数)。
    pub fn n_layer(&self) -> usize {
        self.model.n_layer()
    }

    /// P54: expert の置き場所の統計 `(RAM 常駐 expert 数, SSD 読みの累計)`。
    pub fn expert_tier_stats(&self) -> (u32, u32) {
        self.model.expert_tier_stats()
    }

    /// 1 トークン進めて logits を返す。`tokens` の末尾に積む。
    ///
    /// `max_ctx` を超えるときは **積む前に** エラーを返す。forward が途中で
    /// 失敗した場合は `tokens` にそのトークンが残り、ssm / attention の状態は
    /// 進んだところまで進んでいる (その decoder は作り直すこと)。
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.step_inner(token, None, None)
    }

    /// 1 トークン進めて logits を返す。層の出口フック付き (P53)。
    ///
    /// `on_layer` は層ごとに 1 回、**層の出口 (ffn の `hc_combine` の後)** で
    /// 呼ばれる。読むだけなので logits は [`Self::step`] とビット一致する。
    pub fn step_tapped<F>(&mut self, token: u32, on_layer: F) -> Result<Vec<f32>>
    where
        F: FnMut(&LayerOut<'_>),
    {
        self.step_tapped_roles(token, on_layer, None)
    }

    /// P54: 役割別 RMS も取る [`Self::step_tapped`]。
    ///
    /// `roles` が `Some` のときだけ層の中で RMS を取り、[`LayerOut::roles`] に載せる。
    /// 読むだけなので logits は [`Self::step`] とビット一致する。
    pub fn step_tapped_roles<F>(
        &mut self,
        token: u32,
        mut on_layer: F,
        roles: Option<&mut RoleRms>,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&LayerOut<'_>),
    {
        let mut hook = |o: &LayerOut<'_>| -> Result<()> {
            on_layer(o);
            Ok(())
        };
        self.step_inner(token, Some(&mut hook), roles)
    }

    /// プロンプトを全部食わせて、最後の logits を返す。
    ///
    /// 1 トークンずつ [`Qwen4ExpDecoder::step`] を呼ぶ。**最後の 1 回だけ**
    /// logits を返す (途中の logits は捨てる)。空のプロンプトはエラー。
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            return Err(one("prefill: プロンプトが空"));
        }
        let mut logits = Vec::new();
        for &t in prompt {
            logits = self.step(t)?;
        }
        // P58: 1 リクエスト 1 回の階層統計 (prefill 終了時)。arch off なら即座に戻る。
        self.model.arch_emit_prefill_done();
        Ok(logits)
    }

    /// 層優先のバッチ経路で prefill する (`batch == false` なら [`Self::prefill`] と同じ)。
    ///
    /// `Qwen4Exp::forward_prefill_with_hist` に渡し、`tokens` を同期させる。
    /// 数値は逐次版と一致する (テスト `real_model_prefill_timings` が logits の
    /// `to_bits()` で突き合わせている)。速さは層優先 + 行並列ぶんだけ違う。
    ///
    /// task 5139: 既に系列状態を持っている (prefix cache 復元・前チャンク) 場合、
    /// 先頭 `ple_window - 1` 個の PLE 窓に直前の文脈を混ぜる。これが無いと
    /// 一括 prefill と最大 1.8e-4 ずれる (合成モデルで確認)。
    pub fn prefill_batched(&mut self, prompt: &[u32], batch: bool) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            return Err(one("prefill_batched: プロンプトが空"));
        }
        if !batch {
            return self.prefill(prompt);
        }
        // task 854: prefill で伸びる先の文脈長で expert プールを見直す (既定 off)。
        crate::model::expert_vram::note_context(
            self.tokens.len().saturating_add(prompt.len()),
            self.model.p.kv_bytes_per_token(),
        );
        let hist = self.ple_hist();
        let logits = self.model.forward_prefill_with_hist(&hist, prompt, true)?;
        self.tokens.extend_from_slice(prompt);
        Ok(logits)
    }

    /// task 5139: PLE の n-gram 窓に必要な直前トークン (`ple_window - 1` 個)。
    fn ple_hist(&self) -> Vec<u32> {
        let keep = self.cfg.ple_window.saturating_sub(1);
        let start = self.tokens.len().saturating_sub(keep);
        self.tokens[start..].to_vec()
    }

    /// [`Self::prefill_batched`] の層の出口フック付き版 (P53)。
    ///
    /// `tokens` で観測するトークンを選ぶ。`TapTokens::Last` は**チャンクの
    /// 最後のトークンだけ**を流す (`batch == false` の逐次経路では prompt の
    /// 最後の 1 トークンだけ)。読むだけなので logits は [`Self::prefill_batched`]
    /// とビット一致する。
    pub fn prefill_batched_tapped<F>(
        &mut self,
        prompt: &[u32],
        batch: bool,
        tokens: TapTokens,
        on_layer: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&LayerOut<'_>),
    {
        self.prefill_batched_tapped_roles(prompt, batch, tokens, on_layer, None)
    }

    /// P54: 役割別 RMS も取る [`Self::prefill_batched_tapped`]。
    ///
    /// `roles` が `Some` のときだけ層の中で RMS を取る。観測するトークンは
    /// `tokens` に従う (`TapTokens::Last` ならチャンク末尾だけ)。
    pub fn prefill_batched_tapped_roles<F>(
        &mut self,
        prompt: &[u32],
        batch: bool,
        tokens: TapTokens,
        mut on_layer: F,
        mut roles: Option<&mut RoleRms>,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&LayerOut<'_>),
    {
        if prompt.is_empty() {
            return Err(one("prefill_batched: プロンプトが空"));
        }
        if !batch {
            // 逐次経路は `step` を 1 トークンずつ (max_ctx の検査も従来どおり)。
            let nt = prompt.len();
            let mut logits = Vec::new();
            for (i, &t) in prompt.iter().enumerate() {
                let want = match tokens {
                    TapTokens::All => true,
                    TapTokens::Last => i + 1 == nt,
                };
                if want {
                    let mut hook = |o: &LayerOut<'_>| -> Result<()> {
                        on_layer(o);
                        Ok(())
                    };
                    logits = self.step_inner(t, Some(&mut hook), roles.as_deref_mut())?;
                } else {
                    logits = self.step_inner(t, None, None)?;
                }
            }
            // P58: 逐次経路の prefill 終了時 (バッチ経路は
            // `Qwen4Exp::forward_prefill_inner` が送る)。
            self.model.arch_emit_prefill_done();
            return Ok(logits);
        }
        // task 854: prefill で伸びる先の文脈長で expert プールを見直す (既定 off)。
        crate::model::expert_vram::note_context(
            self.tokens.len().saturating_add(prompt.len()),
            self.model.p.kv_bytes_per_token(),
        );
        let hist = self.ple_hist();
        let logits = self.model.forward_prefill_with_hist_tapped_roles(
            &hist, prompt, true, tokens, on_layer, roles,
        )?;
        self.tokens.extend_from_slice(prompt);
        Ok(logits)
    }

    /// 貪欲に `n_new` 個伸ばす。生成した id を返す (プロンプトは含めない)。
    ///
    /// `n_new == 0` は何も食わせずに空を返す (エラーにしない)。
    /// 最後の 1 トークンも forward する (`tokens` と状態を食い違わせない)。
    pub fn decode_greedy(&mut self, prompt: &[u32], n_new: usize) -> Result<Vec<u32>> {
        if n_new == 0 {
            return Ok(Vec::new());
        }
        let mut logits = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(n_new);
        for _ in 0..n_new {
            let id = argmax(&logits)?;
            let id = u32::try_from(id).map_err(|_| one(format!("argmax の {id} が u32 に収まらない")))?;
            out.push(id);
            logits = self.step(id)?;
        }
        Ok(out)
    }

    /// 貪欲に伸ばし、`stop` に入った id を出したら止める。
    ///
    /// 停止トークンも `out` に含める (呼び出し側が detokenize して落とせる)。
    /// 停止語も `tokens` に積むため forward する (`tokens` と状態を食い違わせない)。
    /// `n_new` に達した場合も止まる。それ以外は [`Self::decode_greedy`] と同じ。
    pub fn decode_greedy_stop(
        &mut self,
        prompt: &[u32],
        n_new: usize,
        stop: &[u32],
    ) -> Result<Vec<u32>> {
        if n_new == 0 {
            return Ok(Vec::new());
        }
        let mut logits = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(n_new);
        for _ in 0..n_new {
            let id = argmax(&logits)?;
            let id = u32::try_from(id).map_err(|_| one(format!("argmax の {id} が u32 に収まらない")))?;
            out.push(id);
            if stop.contains(&id) {
                // 停止語も forward して `tokens` と状態を食い違わせない
                // (`decode_greedy` と同じ約束)。戻り値の logits は捨てる。
                self.step(id)?;
                break;
            }
            logits = self.step(id)?;
        }
        Ok(out)
    }

    /// 層別 trace 付きの貪欲 decode。
    ///
    /// `on_layer(step, il, norm, head)` を、生成した各トークンの各層の出口で
    /// 呼ぶ (`step` は生成の 0 始まり、`il` は層番号、`norm` は `res_hc` の
    /// L2 ノルム、`head` は先頭 4 要素)。**プロンプトの forward では呼ばない**
    /// ので、フックの回数は `n_new * n_layer`。
    ///
    /// `norm` は f64 で二乗和してから f32 に落とす (実モデルの `||res_hc||` は
    /// 1e2 級なので f32 の逐次加算では桁が落ちる)。NaN/inf が出たらエラー。
    pub fn decode_greedy_traced<F>(
        &mut self,
        prompt: &[u32],
        n_new: usize,
        mut on_layer: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(usize, usize, f32, [f32; 4]) -> Result<()>,
    {
        if n_new == 0 {
            return Ok(Vec::new());
        }
        let mut logits = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(n_new);
        for step in 0..n_new {
            let id = argmax(&logits)?;
            let id = u32::try_from(id).map_err(|_| one(format!("argmax の {id} が u32 に収まらない")))?;
            out.push(id);
            logits = self.step_with(id, |il, res| {
                let (norm, head) = layer_trace(step, il, res)?;
                on_layer(step, il, norm, head)
            })?;
        }
        Ok(out)
    }

    /// [`Qwen4ExpDecoder::step_tapped`] の旧フック版 (内部用)。
    fn step_with<F>(&mut self, token: u32, mut on_layer: F) -> Result<Vec<f32>>
    where
        F: FnMut(usize, &[f32]) -> Result<()>,
    {
        let mut hook = |o: &LayerOut<'_>| -> Result<()> { on_layer(o.il, o.res) };
        self.step_inner(token, Some(&mut hook), None)
    }

    /// [`Qwen4ExpDecoder::step`] / [`Qwen4ExpDecoder::step_tapped`] の共通本体。
    fn step_inner(
        &mut self,
        token: u32,
        on_layer: Option<&mut dyn FnMut(&LayerOut<'_>) -> Result<()>>,
        roles: Option<&mut RoleRms>,
    ) -> Result<Vec<f32>> {
        match self.step_common(token, on_layer, roles, false)? {
            HeadOut::Logits(v) => Ok(v),
            HeadOut::Token(_) => Err(one(
                "内部不整合: greedy=false の step が token を返した",
            )),
        }
    }

    /// task 1650: 貪欲 (temp == 0) の 1 歩。デバイス argmax が撃てれば logits を
    /// 降ろさずに次の token id を返す (`DENNO_CUDA_DEV_ARGMAX`)。撃てなければ
    /// 従来どおり logits を降ろして `argmax_first` で決める。どちらでも同じ id。
    ///
    /// 前処理・窓・系列状態の進み方は [`Self::step`] と 1 つも変わらない。
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        match self.step_common(token, None, None, true)? {
            HeadOut::Token(t) => Ok(t),
            HeadOut::Logits(v) => Ok(crate::sampler::argmax_first(&v) as u32),
        }
    }

    /// [`Self::step_inner`] / [`Self::step_greedy`] の共通部分。`greedy` は
    /// head の出口だけを変える。
    fn step_common(
        &mut self,
        token: u32,
        on_layer: Option<&mut dyn FnMut(&LayerOut<'_>) -> Result<()>>,
        roles: Option<&mut RoleRms>,
        greedy: bool,
    ) -> Result<HeadOut> {
        let max = self.cfg.max_ctx;
        if max == 0 {
            return Err(one("max_ctx が 0 (1 トークンも食わせられない)"));
        }
        if self.tokens.len() >= max {
            return Err(one(format!(
                "max_ctx {max} を超える: すでに {} トークンを食わせた",
                self.tokens.len()
            )));
        }
        let win = self.cfg.ple_window;
        if win == 0 {
            return Err(one("ple_window が 0 (PLE 索引の窓が無い)"));
        }

        // task 132: step の入口 (push と窓の組み立て) を層の外として測る。
        let d_step = q4prof::dstamp();
        self.tokens.push(token);
        // task 854: 文脈が伸びたぶん expert プールの上限を見直す
        // (`DENNO_EXPERT_VRAM_DYNAMIC` が off なら即座に戻る)。
        crate::model::expert_vram::note_context(
            self.tokens.len(),
            self.model.p.kv_bytes_per_token(),
        );
        // task 177: 診断 (`DENNO_GDN_DEC_KPROF`) 用の絶対位置 (prompt + 生成の通し)。
        #[cfg(feature = "cuda")]
        crate::cuda::dec_kprof::set_pos(self.tokens.len() as u64);

        // 末尾 `win` 個を古い順のまま渡す (窓を切っても末尾の意味は変わらない)。
        let start = self.tokens.len().saturating_sub(win);
        let ctx: Vec<u32> = self.tokens[start..].to_vec();
        q4prof::dmark(q4prof::D_STEP, d_step);

        let out = if greedy {
            self.model.forward_token_greedy(&ctx, 0, 1, on_layer, roles)?
        } else {
            HeadOut::Logits(self.model.forward_token_at(&ctx, 0, 1, false, on_layer, roles)?)
        };
        // P58: decode 1 トークンぶんの構造テレメトリ (変化した expert 在庫と
        // 100 トークンごとの階層統計)。arch off ならエンジン側で即座に戻る。
        let d_arch = q4prof::dstamp();
        {
            // task 155: 台帳の区間 (arch)。購読者が居ないときは組み立てごと飛ばす。
            let _l = crate::model::q4ledger::enter(crate::model::q4ledger::ARCH);
            self.model.arch_emit_token();
        }
        q4prof::dmark(q4prof::D_ARCH, d_arch);
        Ok(out)
    }

    /// P109: 1 トークン食わせて logits を返す (spec の逐次経路用)。
    ///
    /// [`Self::step_inner`] と同じ窓 (末尾 `ple_window` 個)・同じ `max_ctx` 検査。
    /// 構造テレメトリ ([`Self::step`] が 1 トークンごとに送るもの) は
    /// spec ステップの末尾で 1 回だけ送るので、ここでは送らない。
    fn feed_one(&mut self, token: u32) -> Result<Vec<f32>> {
        let max = self.cfg.max_ctx;
        if max == 0 {
            return Err(one("max_ctx が 0 (1 トークンも食わせられない)"));
        }
        if self.tokens.len() >= max {
            return Err(one(format!(
                "max_ctx {max} を超える: すでに {} トークンを食わせた",
                self.tokens.len()
            )));
        }
        let win = self.cfg.ple_window;
        if win == 0 {
            return Err(one("ple_window が 0 (PLE 索引の窓が無い)"));
        }
        self.tokens.push(token);
        // task 177: 診断 (`DENNO_GDN_DEC_KPROF`) 用の絶対位置。
        #[cfg(feature = "cuda")]
        crate::cuda::dec_kprof::set_pos(self.tokens.len() as u64);
        let start = self.tokens.len().saturating_sub(win);
        let ctx: Vec<u32> = self.tokens[start..].to_vec();
        self.model.forward_token_at(&ctx, 0, 1, false, None, None)
    }

    /// P109: n-gram 投機的デコードの検証ステップ (逐次照合のみ)。
    ///
    /// 前提: 呼び出し側は直前の logits から貪欲で選んだ次のトークン `q0` を
    /// 持っているが、まだ食わせていない ([`Self::tokens`] に含まれない)。
    /// `draft` は n-gram 辞書が取った継続候補 (最大 k 個、空も可)。
    ///
    /// 動作: `q0` を 1 トークン食い、その後は「貪欲の予測が draft と一致する
    /// 限り」draft を順に食う。確定列 ([`SpecStep::confirmed`]) は**食った
    /// トークンそのもの** (`q0` と受理した draft)。照合が破れたトークン
    /// (修正トークン) と全受理の継続トークンは**食わずに戻す** — それらは
    /// [`SpecStep::logits`] の argmax になり、次のステップの `q0` として
    /// 呼び出し側が食わせる。したがって forward は「確定 1 トークンにつき
    /// 1 回」で、棄却時に確定列を re-forward する経路は存在しない (P109 修正。
    /// 旧実装の「snapshot 復元 + 確定列の再 forward」は受理 0 のステップで
    /// 検証 1 回 + 再 forward 1 回の 2 倍になり、実機 3.4 倍劣化の主因だった)。
    ///
    /// 数値: 食うのは常に 1 トークンずつで、通常 decode ([`Self::step`]) と同じ
    /// [`Qwen4Exp::forward_token_at`] を同じ順序で通るので **ビット一致**する。
    /// 旧 batch 経路の検証 forward ([`Qwen4Exp::forward_verify`]、prefill と同じ
    /// `gemv_batch`) は nt == 1 でも逐次とビットがずれる (合成モデルで確認。
    /// 実機で greedy 出力が off と不一致になった原因) ので、spec からは外した。
    /// greedy 出力を off と完全一致させるには、貪欲の決定に効く logits を
    /// すべて逐次経路で出すしかない。
    ///
    /// - EOS は照合で到達した時点で打ち切り。受理せず食わない
    ///   (`confirmed` に含まれず、`logits` は空。serve 契約どおり)。
    /// - `q0` が EOS のときも同様に食わず、`confirmed` 空 / `eos = true` /
    ///   `logits` 空を返す (fail-closed。呼び出し側が EOS を渡し忘れても
    ///   EOS を KV に残さない)。
    /// - `draft` が `max_ctx` を超えるぶんだけ長いときは切り詰める
    ///   (通常 decode の到達点と同じ上限)。
    pub fn spec_verify(&mut self, q0: u32, draft: &[u32], eos: Option<u32>) -> Result<SpecStep> {
        let max = self.cfg.max_ctx;
        if max == 0 {
            return Err(one("max_ctx が 0 (1 トークンも食わせられない)"));
        }
        let win = self.cfg.ple_window;
        if win == 0 {
            return Err(one("ple_window が 0 (PLE 索引の窓が無い)"));
        }
        // task 5119: q0 が EOS なら食わずに停止する。旧実装は feed_one(q0) を
        // 先に呼んでいたので、EOS が `tokens` / KV と `confirmed` に入った
        // (post-EOS leak)。max_ctx が埋まっていてもエラーにせず EOS 停止にする。
        if Some(q0) == eos {
            return Ok(SpecStep {
                confirmed: Vec::new(),
                eos: true,
                logits: Vec::new(),
                n_accepted: 0,
                n_offered: 0,
            });
        }
        // max_ctx に収まるぶんだけ draft を使う (通常 decode の到達点と同じ上限)。
        let room = max.saturating_sub(self.tokens.len() + 1);
        let draft = if draft.len() > room { &draft[..room] } else { draft };

        // 逐次照合: 通常 decode と同じ 1 トークン forward の連続。q0 と受理した
        // draft だけを食い、修正トークン / 全受理の継続トークンは食わないで戻す
        // (次のステップの q0)。巻き戻しも再 forward も存在しない。
        let mut confirmed: Vec<u32> = Vec::with_capacity(draft.len() + 1);
        let mut logits = self.feed_one(q0)?;
        confirmed.push(q0);
        let mut n_acc = 0usize;
        let mut eos_hit = false;
        while n_acc < draft.len() {
            let g = tok32(argmax(&logits)?)?;
            if Some(g) == eos {
                eos_hit = true;
                break;
            }
            if g != draft[n_acc] {
                // 修正トークン g は食わない (logits の argmax = 次のステップの q0)。
                break;
            }
            logits = self.feed_one(g)?;
            confirmed.push(g);
            n_acc += 1;
        }
        if !eos_hit && n_acc == draft.len() {
            // 全受理: 継続トークンの貪欲予測を確認するだけ (食わない)。
            // EOS なら打ち切りを報せる。それ以外は次のステップの q0 になる。
            if Some(tok32(argmax(&logits)?)?) == eos {
                eos_hit = true;
            }
        }
        self.model.arch_emit_token();
        let logits = if eos_hit { Vec::new() } else { logits };
        Ok(SpecStep {
            confirmed,
            eos: eos_hit,
            logits,
            n_accepted: n_acc,
            n_offered: draft.len(),
        })
    }
}

/// task 3020: 多トークン検証 (`forward_verify_m`、m = 2..=4) の自己診断。
///
/// 現在の系列 (長さ L) から m 本のダミー列 (直近のトークン) を食い、逐次 decode
/// ([`Qwen4Exp::forward_token_at`] を 1 本ずつ) と多トークン batch
/// ([`Qwen4Exp::forward_verify_m`]) の各位置 argmax を比べる。状態は
/// `spec_snapshot` / `spec_restore` で元へ戻すので、serve の出力・状態に影響しない。
/// `DENNO_CUDA_DEC_MT_ATTN=1` のとき serve がリクエスト先頭で 1 回だけ呼ぶ。
#[derive(Clone, Copy, Debug, Default)]
pub struct DecMtAttnCheck {
    pub m: usize,
    /// 多トークン batch の所要 (us)。
    pub batch_us: u64,
    /// 逐次 decode (m 本) の所要 (us)。
    pub seq_us: u64,
    /// 位置ごとの argmax が一致した本数。
    pub matches: usize,
    /// 検証列 argmax 列のハッシュ (FNV-1a)。逐次と同じなら一致する。
    pub hash_batch: u64,
    pub hash_seq: u64,
}

impl Qwen4ExpDecoder {
    /// task 3020: 多トークン検証の自己診断 (m = 2..=4)。状態は元へ戻す。
    ///
    /// `m` 本のダミー列は系列の直近 m トークン。文脈長は `ple_window` の窓で切る。
    pub fn dec_mt_attn_selfcheck(&mut self, m: usize) -> Result<DecMtAttnCheck> {
        if !(2..=4).contains(&m) {
            return Err(one(format!("dec_mt_attn_selfcheck: m={m} が 2..=4 の外")));
        }
        let win = self.cfg.ple_window;
        let l = self.tokens.len();
        if win == 0 || l < m + 1 {
            return Err(one("dec_mt_attn_selfcheck: 文脈が短い"));
        }
        if !self.model.spec_restorable() {
            return Err(one("dec_mt_attn_selfcheck: 巻き戻し非対応 (QSA)"));
        }
        let extra: Vec<u32> = self.tokens[l - m..].to_vec();
        let snap = self.model.spec_snapshot();
        // 1. 多トークン batch: 窓 + m 本を 1 回で食う。
        let w0 = l.saturating_sub(win);
        let mut ctx: Vec<u32> = self.tokens[w0..].to_vec();
        let n_hist = ctx.len();
        ctx.extend_from_slice(&extra);
        let t0 = std::time::Instant::now();
        let batch = self.model.forward_verify_m(&ctx, n_hist, m)?;
        let batch_us = t0.elapsed().as_micros() as u64;
        self.model.spec_restore(&snap)?;
        // 2. 逐次 decode: 同じ m 本を 1 本ずつ (decode 常駐経路)。
        let t1 = std::time::Instant::now();
        let mut work: Vec<u32> = self.tokens[w0..].to_vec();
        let mut seq: Vec<Vec<f32>> = Vec::with_capacity(m);
        for i in 0..m {
            work.push(extra[i]);
            let s = work.len().saturating_sub(win);
            let lg = self.model.forward_token_at(&work[s..], 0, 1, false, None, None)?;
            seq.push(lg);
        }
        let seq_us = t1.elapsed().as_micros() as u64;
        self.model.spec_restore(&snap)?;
        if batch.len() != m || seq.len() != m {
            return Err(one(format!(
                "dec_mt_attn_selfcheck: logits の本数 (batch {} / seq {}) が m={m} と違う",
                batch.len(),
                seq.len()
            )));
        }
        let mut matches = 0usize;
        let mut hash_batch = 1469598103934665603u64;
        let mut hash_seq = 1469598103934665603u64;
        for i in 0..m {
            let ab = argmax(&batch[i])? as u64;
            let asq = argmax(&seq[i])? as u64;
            if ab == asq {
                matches += 1;
            }
            hash_batch = (hash_batch ^ ab).wrapping_mul(1099511628211);
            hash_seq = (hash_seq ^ asq).wrapping_mul(1099511628211);
        }
        Ok(DecMtAttnCheck {
            m,
            batch_us,
            seq_us,
            matches,
            hash_batch,
            hash_seq,
        })
    }
}

/// 層の出口の `res_hc` から (L2 ノルム, 先頭 4 要素) を作る。
///
/// `n_embd * n_hc >= 4` は `validate` が保証している (`n_embd >= 1`) が、
/// 念のため足りないときはエラーにする (添字 panic を起こさない)。
fn layer_trace(step: usize, il: usize, res: &[f32]) -> Result<(f32, [f32; 4])> {
    if res.len() < 4 {
        return Err(one(format!(
            "step {step} 層 {il}: res_hc の長さ {} が 4 未満",
            res.len()
        )));
    }
    let mut ss = 0.0f64;
    for (i, &v) in res.iter().enumerate() {
        if !v.is_finite() {
            return Err(one(format!(
                "step {step} 層 {il}: res_hc[{i}] が有限でない ({v})"
            )));
        }
        ss += (v as f64) * (v as f64);
    }
    let norm = ss.sqrt() as f32;
    if !norm.is_finite() {
        return Err(one(format!(
            "step {step} 層 {il}: ||res_hc|| が有限でない ({norm})"
        )));
    }
    Ok((norm, [res[0], res[1], res[2], res[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_smallest_index_on_ties() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]).expect("argmax"), 1);
        assert_eq!(argmax(&[3.0, 3.0, 3.0]).expect("argmax"), 0);
        assert_eq!(argmax(&[-0.0, 0.0]).expect("argmax"), 0, "+0 と -0 は同値");
    }

    #[test]
    fn argmax_uses_raw_f32_bits() {
        // f32 で隣り合う 2 値は丸めずに比べる
        let a = 1.0f32;
        let b = f32::from_bits(a.to_bits() + 1);
        assert!(b > a);
        assert_eq!(argmax(&[a, b]).expect("argmax"), 1);
        assert_eq!(argmax(&[b, a]).expect("argmax"), 0);
    }

    #[test]
    fn argmax_rejects_nan_and_empty() {
        let e = argmax(&[]).expect_err("空で Ok が返った");
        assert!(e.to_string().contains("空"), "{e}");
        let e = argmax(&[0.0, f32::NAN, 1.0]).expect_err("NaN で Ok が返った");
        assert!(e.to_string().contains("NaN"), "{e}");
        assert!(e.to_string().contains("logits[1]"), "{e}");
        let e = argmax(&[f32::NAN]).expect_err("先頭 NaN で Ok が返った");
        assert!(e.to_string().contains("logits[0]"), "{e}");
    }
}
