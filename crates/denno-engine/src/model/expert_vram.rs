//! P39: expert 重みの VRAM 常駐 LRU と decode の GPU GEMV (**既定 off**)。
//!
//! # 何をするか
//!
//! decode 189 ms/token の主因は expert の CPU GEMV (480 本 × 3.072 MB =
//! 2.36 GMAC/token)。RAM 常駐キャッシュはページキャッシュを追い出して逆効果
//! だった (実測 189 -> 230/293/422/298 ms) ので、置き場所を VRAM に変える。
//!
//! expert 1 本 = gate (Q4_K [2560,640]) + up (Q4_K) + down (Q5_1 [640,2560]) の
//! 3 行列で、合計 3.072 MB。鍵を (layer, expert) にして 3 本まとめて 1 エントリ
//! として載せる (gate/up/down は同じ expert の同じトークンで必ず続けて使う)。
//!
//! # 契約
//!
//! - `DENNO_EXPERT_VRAM_MB` (既定 0) と `DENNO_EXPERT_GPU` (=1) の**両方**が
//!   立ったときだけ有効。片方でも欠ければ従来の CPU 経路で、数値も呼び出し順も
//!   1 バイト変わらない。
//! - 上限に達したら **最終使用が最も古い** expert を落としてから確保する
//!   ([`VramLru::make_room`] が先、`DevBuffer::from_slice` が後)。cuMemAlloc の
//!   失敗を通常経路にしないための順序。
//! - 既存の `cuda.rs::weights_for_gguf` (dense 重みの uid 登録簿) は**通さない**。
//!   あちらは dense 専用なので、同じ expert が 2 か所に常駐することはない。
//! - 1 本が上限より大きい / 型かカーネルが非対応 → `Ok(None)` を返し、
//!   呼び出し側は CPU へ落ちる (fail closed)。
//! - 全 evict の後でも `cuMemAlloc` が失敗したら 1 回だけ警告して以降 CPU
//!   経路に固定する (プロセス寿命のラッチ。リクエストは落とさない)。
//! - `DENNO_EXPERT_GPU_CHECK=1` のときは expert 1 本ごとに CPU で同じ計算を
//!   走らせ、最終寄与 `h` の max abs diff / argmax 一致を**層ごとに 1 行**出す。
//! - P45: `DENNO_EXPERT_GPU_MIN_HIT` (既定 0.5)。直近 64 トークンのヒット率が
//!   これ未満なら、そのトークンは CPU 経路で計算する ([`ExpertGate`])。
//!   `0` で常に GPU (= P39 までと同じ)。VRAM が温まっていない起動直後は
//!   サンプルが無いので CPU に倒れる。
//! - 並行 decode では [`acquire`] が返す `Arc` を計算中は保持する。追い出しで
//!   登録簿から外れても、使用中のバッファは最後の利用者が drop するまで残る
//!   (したがって上限は並行時にわずかに超え得る)。
//!
//! # P43: 予算の共有 (prefill のパック済み重みと decode の LRU が同じ上限を見る)
//!
//! P39 の実測では `DENNO_EXPERT_VRAM_MB=18000` でも 10,372 MiB で
//! `cuMemAlloc` が失敗し、CPU 固定のラッチが発火した。原因は prefill の
//! grouped GEMM が層ごとに確保するパック済み重み (1 層 ≈ 1.5 GB) が
//! **上限の外**で VRAM を食っていたこと。
//!
//! そこで LRU に「外部予約 (pinned)」を持たせ、`used + pinned <= cap` を
//! 不変条件にする:
//!
//! - [`reserve_external`] は prefill 側 (LRU 管理外) の常駐を予算から借りる。
//!   借りる前に LRU の古い expert を追い出す ([`VramLru::reserve_pinned`])。
//!   返る [`ExternalReserve`] を drop すると予算へ返る。
//! - decode の [`acquire`] は `pinned` を差し引いた残りにしか載せない
//!   (入らなければ `Ok(None)` = CPU 経路。cuMemAlloc の失敗まで進まない)。
//! - 予算が未初期化 (`DENNO_EXPERT_VRAM_MB` = 0 / 未設定) のときは
//!   [`reserve_external`] が**会計なしの予約**を返すので、既定の挙動は不変。
//! - 予算が埋まっているときに外部予約が入らない場合は `None` を返し、
//!   呼び出し側 (prefill) は CPU 経路へ落ちる (fail closed)。
//!
//! # P60: 在庫の情報源 (テレメトリの kind 14 / 15)
//!
//! 「VRAM に何本居るか」は 1 か所では分からない。実装上の置き場所は 2 つ:
//!
//! 1. このモジュールの LRU (decode の expert 1 本 = 3 行列、鍵は `(層, expert)`)。
//! 2. prefill の層一括 GEMM (`model::moe_grouped_gpu` → `cuda::moe_grouped_gemm_layer`)
//!    が層ぶんの expert を詰め直して置く **パック済みバッファ**。こちらは
//!    `reserve_external` でこの LRU の予算を借りるが、鍵は cuda 側の stamp で
//!    `(層, expert)` を持たない。
//!
//! `cuda.rs` の GGUF 重みレジストリ (`DENNO_GPU_WEIGHT_MB`) には **expert は入らない**
//! (uid は `quant::next_q8_uid` の通し番号で、層・expert を復元できない。expert は
//! `ExpertW` が mmap の生ブロックを持ち、dense の `GgufLinear` を通らない)。
//!
//! そこで [`note_staging`] で 2 の内容 (層・expert 集合・バイト数) を推論スレッドから
//! 登録し、[`resident_keys`] が 1 と 2 の和集合を返す。`budget_usage()` の予算は
//! `DENNO_EXPERT_VRAM_MB` + `DENNO_GPU_WEIGHT_MB` の合計とする (エンジンが VRAM に
//! ついて持っている上限の和。カードの全容量ではない)。

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::model::cache_policy::{CachePolicy, FreqSketch};
use crate::model::expert_cache::ExpertKey;

/// `DENNO_EXPERT_VRAM_MB`: expert の VRAM 常駐に使う上限 (MiB)。既定 0 = 無効。
pub const EXPERT_VRAM_MB_ENV: &str = "DENNO_EXPERT_VRAM_MB";
/// `DENNO_EXPERT_GPU=1`: m=1 の expert GEMV を GPU で回す。既定 off。
pub const EXPERT_GPU_ENV: &str = "DENNO_EXPERT_GPU";
/// `DENNO_EXPERT_GPU_CHECK=1`: GPU と CPU の差を層ごとに 1 行で出す。
pub const EXPERT_GPU_CHECK_ENV: &str = "DENNO_EXPERT_GPU_CHECK";
/// P45: `DENNO_EXPERT_GPU_MIN_HIT`: 直近のヒット率がこれ未満なら CPU 経路。既定 0.5。
/// `0` は「常に GPU」(P39 までと同じ挙動)。
pub const EXPERT_GPU_MIN_HIT_ENV: &str = "DENNO_EXPERT_GPU_MIN_HIT";

/// [`EXPERT_GPU_MIN_HIT_ENV`] の既定値。
pub const DEFAULT_EXPERT_GPU_MIN_HIT: f32 = 0.5;

/// 移動平均を取るトークン数 (直近何トークンぶんの MoE 呼び出しを見るか)。
pub const GATE_WINDOW_TOKENS: usize = 64;

/// CPU に倒してから何トークン目で 1 回だけ GPU を試すか (計測用の probe)。
pub const GATE_PROBE_TOKENS: u32 = 8;

/// `"1"` / `"true"` / `"on"` だけを真として扱う (`cuda_enabled` と同じ集合)。
///
/// 前後の空白は落とす。`"0"` / 空 / 未設定 / その他の値はすべて偽。
pub fn flag_on(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, false) }

/// [`EXPERT_VRAM_MB_ENV`] の解釈 (純粋関数)。未設定・空・`"0"`・数値でない値は 0。
///
/// 0 は「無効」で、[`resolve_route`] が必ず CPU 経路を返す。
pub fn vram_mb_from_value(v: Option<&str>) -> usize {
    denno_telemetry::env_parse::parse_usize(EXPERT_VRAM_MB_ENV, v, 0)
}

/// expert の計算経路。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    /// 従来の CPU (`moe_expert::expert_gemv_any`)。**既定**。
    Cpu,
    /// VRAM 常駐 + `cuda::moe_gemv_dev_buf`。**トークンごとに [`ExpertGate`] が
    /// CPU へ落とすことがある** (P45)。
    Vram,
}

/// 経路の決定 (純粋関数)。env を読む部分から切り離してテストできるようにしてある。
///
/// VRAM 経路は「(`DENNO_EXPERT_GPU` が真 **または** task 144 の
/// `DENNO_EXPERT_IQ_GPU` が真)」かつ「`DENNO_EXPERT_VRAM_MB` > 0」かつ
/// 「CUDA が有効」の 3 つが揃ったときだけ。`VRAM_MB=0` で GPU だけ立てても
/// 毎回 3 MB を H2D するだけなので、そちらは明示的に無効にしてある。
///
/// `iq_gate` は task 144 で足した IQ 系カーネルのゲート。旧来の 4 型
/// (Q8_0 / Q5_1 / Q4_K / Q5_K) を読む `DENNO_EXPERT_GPU` とは独立に、
/// **IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_0** の expert を VRAM に
/// 載せるための入口。`DENNO_EXPERT_GPU` は「既定 off のまま」なので、
/// 本番のモデルではこちらだけで経路が立つ。
pub fn resolve_route(
    gpu: Option<&str>,
    vram_mb: usize,
    gpu_available: bool,
    iq_gate: bool,
) -> Route {
    if (!flag_on(gpu) && !iq_gate) || vram_mb == 0 || !gpu_available {
        return Route::Cpu;
    }
    Route::Vram
}

/// CUDA が使えるか (`cuda` feature が無ければ常に false)。
pub fn gpu_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::cuda_enabled()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// P45: 直近のヒット率で GPU / CPU を選ぶゲート (GPU 無しでテストできる中核)
// ---------------------------------------------------------------------------

/// [`EXPERT_GPU_MIN_HIT_ENV`] の解釈 (純粋関数)。
///
/// - 未設定 / 空 / 数値でない値 → 既定 [`DEFAULT_EXPERT_GPU_MIN_HIT`] (0.5)。
/// - `"0"` → 0.0 = **常に GPU** (P39 までと同じ)。
/// - 範囲外は 0..1 に丸める (負は「常に GPU」、1 超は「常に CPU」と同じ意味)。
pub fn min_hit_from_value(v: Option<&str>) -> f32 {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_EXPERT_GPU_MIN_HIT;
    };
    match s.parse::<f32>() {
        Ok(x) if x.is_finite() => x.clamp(0.0, 1.0),
        _ => DEFAULT_EXPERT_GPU_MIN_HIT,
    }
}

/// task 830: `DENNO_EXPERT_GATE_TINYLFU` — 載せ替えが `tinylfu` のとき、P45 の
/// ヒット率ゲート (トークン単位で CPU へ降格) を迂回するか。既定 on。
///
/// # なぜ迂回するか (lab t794a / t794b)
///
/// TinyLFU は「1 回しか使われない expert を載せない」ことで温かい集合を守る。
/// 載せない判断はそのままヒット率の分母に入るので、**thrash していなくても**
/// ヒット率は 0.5 を割る (観測した 1 サンプル = 全層の選択 expert のうち VRAM に
/// 載っていた割合)。P45 は LRU 時代の「低ヒット率 = 積み直しの損」を前提にした
/// 降格なので、TinyLFU の下では当たっている expert まで CPU に落とすだけになる。
/// 実測 (Q4_K_XL 14k / VRAM 14000 MiB): `MIN_HIT=0.5` で 27.3 ms/tok、
/// `MIN_HIT=0` で 16.5 ms/tok (同じ木・同じ予算)。
///
/// `lru` (切り戻し用) では従来どおりゲートを掛ける。
pub const EXPERT_GATE_TINYLFU_ENV: &str = "DENNO_EXPERT_GATE_TINYLFU";

/// [`EXPERT_GATE_TINYLFU_ENV`] の解釈 (純粋関数)。未設定・空・その他は on。
///
/// - `0` / `off` / `false` / `no` → false (従来どおり P45 を掛ける)
/// - それ以外 → true (TinyLFU のときは降格しない)
pub fn gate_bypass_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0") | Some("off") | Some("false") | Some("no") => false,
        _ => true,
    }
}

/// task 830: ゲートを迂回してよいか (純粋関数)。
///
/// 迂回するのは「`min_hit` が効いていて (= 0 でなく)、載せ替えが `lru` でない」
/// ときだけ。`lru` では従来の P45 がそのまま要る (積み直しの損を避ける門)。
pub fn gate_bypass(min_hit: f32, policy: CachePolicy, env: Option<&str>) -> bool {
    min_hit > 0.0 && policy != CachePolicy::Lru && gate_bypass_from_value(env)
}

/// ゲートの判定。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GateDecision {
    /// ヒット率がしきい値以上 (または `min_hit = 0`) → GPU 経路。
    Gpu,
    /// ヒット率がしきい値未満 → CPU 経路。
    Cpu,
    /// ヒット率がしきい値未満だが、計測のためこの 1 トークンだけ GPU を試す。
    /// 実行そのものは [`GateDecision::Gpu`] と同じ。
    Probe,
}

impl GateDecision {
    /// この判定で GPU を使うか。
    pub fn uses_gpu(self) -> bool {
        !matches!(self, GateDecision::Cpu)
    }
}

/// ゲートの設定。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateConfig {
    /// ヒット率のしきい値。0 以下ならゲート無効 (常に GPU)。
    pub min_hit: f32,
    /// 移動平均を取るトークン数 (> 0)。
    pub window: usize,
    /// CPU に倒してから何トークン目で probe するか (> 0)。
    pub probe_every: u32,
}

impl Default for GateConfig {
    fn default() -> Self {
        GateConfig {
            min_hit: DEFAULT_EXPERT_GPU_MIN_HIT,
            window: GATE_WINDOW_TOKENS,
            probe_every: GATE_PROBE_TOKENS,
        }
    }
}

/// 直近 `window` トークンのヒット率で GPU / CPU を選ぶ判定器 (P45)。
///
/// # 1 サンプル = 1 トークン (全層ぶん)
///
/// 観測は「1 トークンで全層が使った expert 集合のうち、VRAM に載っていた割合」。
/// VRAM の LRU は**全層で共有**なので、層ごとに独立して判定・probe すると
/// 「他の層が積んだぶんを追い出した状態」を測ってしまい、定常状態より低い
/// ヒット率が出る。トークンの先頭 (`layer == 0`) で判定し、層 1 以降は同じ判定を
/// 使い、実測はトークンの終わりに 1 サンプルへ畳む。
///
/// # 復帰 (probe)
///
/// ヒット率が低いまま CPU に倒し続けると VRAM が温まらないので永久に CPU になる
/// (ラッチ)。これを避けるため、CPU に倒してから `probe_every` トークン目だけ
/// GPU で回して測り直す。CPU のトークンは LRU を 1 本も挿れないので、probe の
/// ヒット率は「いま GPU に戻したらどれだけ当たるか」をそのまま表す。
pub struct ExpertGate {
    cfg: GateConfig,
    /// task 830: TinyLFU のときは降格しない (常に GPU)。
    bypass: bool,
    /// 直近のヒット率 (トークンごとの 0..1) のリングバッファ
    samples: Vec<f32>,
    next: usize,
    filled: usize,
    sum: f64,
    /// CPU に倒してからの連続トークン数 (probe の間隔を数える)
    cpu_streak: u32,
    probes: u64,
    /// いまのトークンの判定 (layer 0 で決めて層 1 以降が使う)
    cur: Option<GateDecision>,
    /// いまのトークンの実測 (層ぶんを足して、次のトークンの先頭で 1 サンプルにする)
    acc_hits: u32,
    acc_lookups: u32,
    /// task 830: 判定の内訳 (リクエスト終端の 1 行で読む)。
    tok_gpu: u64,
    tok_cpu: u64,
    tok_probe: u64,
    tok_bypass: u64,
}

impl ExpertGate {
    /// 設定 `cfg` で作る (`window` 0 は 1 に丸める)。
    pub fn new(cfg: GateConfig) -> Self {
        let window = cfg.window.max(1);
        ExpertGate {
            cfg: GateConfig { window, ..cfg },
            bypass: false,
            samples: vec![0.0; window],
            next: 0,
            filled: 0,
            sum: 0.0,
            cpu_streak: 0,
            probes: 0,
            cur: None,
            acc_hits: 0,
            acc_lookups: 0,
            tok_gpu: 0,
            tok_cpu: 0,
            tok_probe: 0,
            tok_bypass: 0,
        }
    }

    /// task 830: ヒット率での降格を使わない (TinyLFU のとき)。
    ///
    /// サンプルは従来どおり溜めるので、診断のヒット率はそのまま読める。
    pub fn with_bypass(mut self, bypass: bool) -> Self {
        self.bypass = bypass;
        self
    }

    /// 迂回が有効か (診断用)。
    pub fn bypass(&self) -> bool {
        self.bypass
    }

    pub fn cfg(&self) -> GateConfig {
        self.cfg
    }

    /// 窓に入っているサンプル数 (最大 `window`)。1 サンプル = 1 トークン。
    pub fn samples(&self) -> usize {
        self.filled
    }

    /// 直近のヒット率。サンプルが 1 本も無ければ `None`。
    pub fn hit_rate(&self) -> Option<f32> {
        if self.filled == 0 {
            return None;
        }
        Some((self.sum / self.filled as f64) as f32)
    }

    /// 1 層ぶんの実測を足す。**サンプルにはまだしない** (次のトークンの先頭で畳む)。
    pub fn record(&mut self, hits: u32, lookups: u32) {
        if lookups == 0 {
            return;
        }
        self.acc_hits = self.acc_hits.saturating_add(hits.min(lookups));
        self.acc_lookups = self.acc_lookups.saturating_add(lookups);
    }

    /// 前のトークンの実測を 1 サンプルとして確定する (実測が無ければ何もしない)。
    ///
    /// 窓が埋まっていれば最も古いサンプルを落として入れ替える (移動平均)。
    fn flush(&mut self) {
        let (hits, lookups) = (self.acc_hits, self.acc_lookups);
        self.acc_hits = 0;
        self.acc_lookups = 0;
        if lookups == 0 {
            return;
        }
        let f = (hits.min(lookups) as f64) / lookups as f64;
        if self.filled == self.samples.len() {
            self.sum -= self.samples[self.next] as f64;
        } else {
            self.filled += 1;
        }
        self.samples[self.next] = f as f32;
        self.sum += f;
        self.next = (self.next + 1) % self.samples.len();
    }

    /// 1 層ぶんの入口。`layer == 0` を「トークンの先頭」として扱う。
    ///
    /// - `layer == 0`: 前のトークンの実測を 1 サンプルに畳んでから、このトークンの
    ///   判定を出す。
    /// - `layer >= 1`: トークンの途中なので、layer 0 で決めた判定をそのまま返す
    ///   (層によって GPU / CPU が混ざらない)。
    /// - 先頭を通らずに呼ばれた場合 (層の部分実行) は従来どおり GPU。
    pub fn decide(&mut self, layer: usize, h2d_bytes: Option<u64>) -> GateDecision {
        if layer == 0 {
            self.flush();
            let d = self.decide_token(h2d_bytes);
            self.cur = Some(d);
            return d;
        }
        self.cur.unwrap_or(GateDecision::Gpu)
    }

    /// このトークンを GPU で回してよいか。
    ///
    /// `h2d_bytes` は「このトークンでミスした場合に VRAM へ積む量」の見積り。
    /// **`None` は見積れない = fail-safe で CPU** に倒す (型が非対応・形が読めない)。
    fn decide_token(&mut self, h2d_bytes: Option<u64>) -> GateDecision {
        // 1. `DENNO_EXPERT_GPU_MIN_HIT=0` はゲート無効 = P39 までと同じ挙動。
        if self.cfg.min_hit <= 0.0 {
            self.tok_gpu += 1;
            return GateDecision::Gpu;
        }
        // 2. ミス時に積む量が読めないなら GPU にしない (fail-safe)。
        if h2d_bytes.is_none() {
            self.tok_cpu += 1;
            return GateDecision::Cpu;
        }
        // 3. task 830: TinyLFU は「載せない」で thrash を防ぐので、その下の
        //    ヒット率は構造的に低い。ここで降格すると、当たっている expert まで
        //    CPU で計算し直すだけになる (lab t794a 対 t794b: 27.3 対 16.5 ms/tok)。
        if self.bypass {
            self.tok_bypass += 1;
            self.cpu_streak = 0;
            return GateDecision::Gpu;
        }
        // 4. 直近のヒット率で決める。まだ 1 本も測っていない (起動直後) も CPU。
        let warm = self.hit_rate().is_some_and(|r| r >= self.cfg.min_hit);
        if warm {
            self.cpu_streak = 0;
            self.tok_gpu += 1;
            return GateDecision::Gpu;
        }
        // 5. 低いままなら probe_every トークンに 1 回だけ測り直す。
        self.cpu_streak = self.cpu_streak.saturating_add(1);
        if self.cpu_streak >= self.cfg.probe_every.max(1) {
            self.cpu_streak = 0;
            self.probes += 1;
            self.tok_probe += 1;
            return GateDecision::Probe;
        }
        self.tok_cpu += 1;
        GateDecision::Cpu
    }

    /// probe した回数 (診断用)。
    pub fn probes(&self) -> u64 {
        self.probes
    }

    /// task 830: 判定の内訳 `(gpu, cpu, probe, bypass)`。迂回が効いていると
    /// `bypass` だけが増え、`cpu` は 0 のままになる。
    pub fn decision_counts(&self) -> (u64, u64, u64, u64) {
        (self.tok_gpu, self.tok_cpu, self.tok_probe, self.tok_bypass)
    }

    /// task 830: 内訳を 0 に戻す (リクエスト終端で 1 行出したあと)。
    pub fn reset_decision_counts(&mut self) {
        self.tok_gpu = 0;
        self.tok_cpu = 0;
        self.tok_probe = 0;
        self.tok_bypass = 0;
    }

    /// task 830: リクエスト終端の 1 行。`hit` は直近ウィンドウのヒット率、
    /// `tok` はこのリクエストで出した判定の内訳。迂回が効いている証拠は
    /// `bypass` が増えて `cpu` が 0 のままであること。
    pub fn stats_line(&self) -> String {
        let (gpu, cpu, probe, bypass) = self.decision_counts();
        let hit = match self.hit_rate() {
            Some(r) => format!("{r:.3}"),
            None => "-".to_string(),
        };
        format!(
            "[exp-gate] min_hit={:.2} bypass={} hit={} samples={} tok gpu={} cpu={} probe={} bypass_gpu={}",
            self.cfg.min_hit,
            u8::from(self.bypass),
            hit,
            self.filled,
            gpu,
            cpu,
            probe,
            bypass
        )
    }
}

// ---------------------------------------------------------------------------
// task 4420: decode の hot expert を prefill の追い出しから守る (DENNO_DEC_EXP_HIT2)
// ---------------------------------------------------------------------------
//
// 機序 (task 4420 の診断): prefill は 14k トークンで 1 万本規模の expert を
// VRAM へ上げ、作業域の外部予約と合わせて decode の作業集合 (48 層 x k 本) を
// 押し出す。decode は直後の数十トークンでそれを上げ直すので `[dec-hit]` の
// rate が 0.965-0.971 まで落ち、`miss_wait_ms_tok` が 0.5-1.46 ms/tok になる。
//
// 対策: decode 中に触れた鍵へ hot の印を付け、追い出しの犠牲者を選ぶときに
// hot でない 1 本を優先する。印は prefill の入口で全消しするので、守る集合は
// 「直前の decode が触った集合」だけ。VRAM は 1 バイトも増えない (Slot の bool)。
// 既定 off。頻度ゲート (`tinylfu`) の推定頻度より先に hot を見るので、
// 「prefill が 1 回だけ使う expert (推定 15) が decode の多ヒット expert を
// 押し出す」経路も止まる。

/// `DENNO_DEC_EXP_HIT2`: decode-hot の印で prefill の追い出しを避ける。**既定 off**。
pub const DEC_EXP_HIT2_ENV: &str = "DENNO_DEC_EXP_HIT2";

/// [`DEC_EXP_HIT2_ENV`] の既定 (off。lab の A/B で採否を決める)。
pub const DEFAULT_DEC_EXP_HIT2: bool = false;

/// [`DEC_EXP_HIT2_ENV`] の解釈 (純関数)。**明示的な真値だけ on** (既定 off)。
pub fn dec_exp_hit2_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, false)
}

/// 保護を使うか (プロセスで 1 回だけ env を読む)。既定 off (リテラル)。
pub fn dec_exp_hit2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        denno_telemetry::env_parse::bool_or(std::env::var(DEC_EXP_HIT2_ENV).ok().as_deref(), false)
    })
}

/// いま prefill の中か (task 4420)。prefill の入口で +1、出口で -1。
///
/// hot の印は prefill の間は付けず、入口で全消しする (守る集合を「直前の
/// decode が触った集合」に限るため)。
static IN_PREFILL_PHASE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// prefill の中か (hot の印を付けるかの判定に使う)。
pub fn in_prefill_phase() -> bool {
    IN_PREFILL_PHASE.load(std::sync::atomic::Ordering::Relaxed) > 0
}

// ---------------------------------------------------------------------------
// LRU (GPU 無しでテストできる中核)
// ---------------------------------------------------------------------------

/// LRU の統計。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramStats {
    /// ヒットした回数
    pub hits: u64,
    /// 載せた回数 (ミス)
    pub misses: u64,
    /// 追い出した expert の本数
    pub evictions: u64,
    /// 1 本が上限より大きくて載せられなかった回数
    pub oversize: u64,
    /// 外部予約 (prefill のパック済み重み) が予算に収まらなかった回数
    pub pinned_oversize: u64,
    /// H2D したバイト数の累計
    pub upload_bytes: u64,
    /// task 794: 頻度ゲートで載せなかった回数 (`tinylfu` のときだけ増える)
    pub admission_rejects: u64,
}

/// [`VramLru::make_room`] の失敗。上限より大きい 1 本は載せない (静かに切り詰めない)。
///
/// P43: `bytes` は**要求量**で、`pinned` (外部予約) と合わせて上限を超えた場合も
/// 要求量をそのまま返す。呼び出し側は「上限を上げるしかない」と読めばよい。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LruError {
    TooBig { bytes: usize, cap: usize },
    /// task 794: 頻度ゲートが「この候補は載せる価値が無い」と判断した。
    /// 1 本も追い出していない (呼び出し側は CPU 経路へ落ちる)。
    Rejected { key_freq: u8, victim_freq: u8 },
}

impl std::fmt::Display for LruError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LruError::TooBig { bytes, cap } => {
                write!(f, "1 本 {bytes} B が VRAM 上限 {cap} B を超える")
            }
            LruError::Rejected {
                key_freq,
                victim_freq,
            } => write!(
                f,
                "頻度ゲート: 候補 {key_freq} < 犠牲者 {victim_freq} なので載せない"
            ),
        }
    }
}

struct Slot<V> {
    value: V,
    bytes: usize,
    last_use: u64,
    /// task 4420: decode 中に触れた (prefill の追い出しから守る) 印。
    hot: bool,
}

/// `(key, value)` の LRU。追い出しは「最終使用の通し番号が最小」の 1 本から。
///
/// 通し番号は [`VramLru::get_mut`] と [`VramLru::insert`] で単調増加するので、
/// 同じ番号の 2 本は存在せず、追い出し対象は常に一意に決まる。
///
/// task 794: `policy == TinyLfu` のときは
///   - 追い出し対象を「推定頻度が最小、同点なら最終使用が最も古い」に変え、
///   - [`VramLru::make_room_for`] で候補の推定頻度が犠牲者より低ければ載せない
/// となる (頻度ゲート)。`policy == Lru` (切り戻し) は上の LRU そのままで、
/// sketch の加算も一切しない。
pub struct VramLru<K, V> {
    cap_bytes: usize,
    used_bytes: usize,
    /// LRU 管理外の常駐 (prefill のパック済み重み) が借りているバイト数
    pinned_bytes: usize,
    clock: u64,
    policy: CachePolicy,
    freq: FreqSketch,
    entries: HashMap<K, Slot<V>>,
    stats: VramStats,
    /// task 3867: 犠牲者の抽選本数 (0 = 全件走査 = task 794 からの従来動作)。
    sample: usize,
    /// task 3867: 抽選の母集団 (insert した鍵を積む。消えた鍵は抽選時に飛ばす)。
    ring: Vec<K>,
    /// task 3867: 抽選の乱数状態 (決定的な LCG。プロセス内で再現する)。
    rng: u64,
    /// task 4420: decode-hot の印で追い出しを避けるか (`DENNO_DEC_EXP_HIT2`)。
    protect_dec: bool,
    /// task 4420: いま hot の印が付いている本数。
    hot_n: usize,
    /// task 4420: hot の印を付けた回数 (プロセス積算。発火の証拠)。
    hot_marked: u64,
    /// task 4420: 犠牲者が hot しか居なかった回数 (保護の枯れ具合)。
    hot_fallback: u64,
}

impl<K: Eq + Hash + Copy, V> VramLru<K, V> {
    /// 上限 `cap_bytes` で空の LRU を作る。`cap_bytes == 0` は「何も載せない」。
    ///
    /// task 794: ここは env を見ずに **常に LRU** で作る (テストが env に左右され
    /// ないようにするため)。実経路は [`ExpertVram::init`] が
    /// `DENNO_EXPERT_CACHE_POLICY` を読んで [`VramLru::with_policy`] を使う。
    pub fn new(cap_bytes: usize) -> Self {
        VramLru::with_policy(cap_bytes, CachePolicy::Lru)
    }

    /// task 794: 方針を指定して作る。
    pub fn with_policy(cap_bytes: usize, policy: CachePolicy) -> Self {
        VramLru::with_policy_sample(cap_bytes, policy, 0)
    }

    /// task 3867: 方針と犠牲者の抽選本数を指定して作る (`sample == 0` は全件走査)。
    pub fn with_policy_sample(cap_bytes: usize, policy: CachePolicy, sample: usize) -> Self {
        VramLru {
            cap_bytes,
            used_bytes: 0,
            pinned_bytes: 0,
            clock: 0,
            policy,
            freq: FreqSketch::default(),
            entries: HashMap::new(),
            stats: VramStats::default(),
            sample,
            ring: Vec::new(),
            rng: 0x3867_0000_0000_0001,
            protect_dec: false,
            hot_n: 0,
            hot_marked: 0,
            hot_fallback: 0,
        }
    }

    /// task 4420: decode-hot の印で prefill の追い出しを避ける (`DENNO_DEC_EXP_HIT2`)。
    ///
    /// 既定は off (このコンストラクタの既定は env を見ない)。実経路は
    /// [`ExpertVram::init`] が [`dec_exp_hit2_on`] を読んでここへ渡す。
    pub fn with_dec_protect(mut self, on: bool) -> Self {
        self.protect_dec = on;
        self
    }

    /// task 4420: 保護が on か。
    pub fn dec_protect(&self) -> bool {
        self.protect_dec
    }

    /// task 4420: `(いま hot の本数, hot を付けた回数, hot しか居なかった追い出し回数)`。
    pub fn hot_stats(&self) -> (usize, u64, u64) {
        (self.hot_n, self.hot_marked, self.hot_fallback)
    }

    /// task 4420: hot の印を全部消す (prefill の入口で 1 回)。
    pub fn clear_dec_hot(&mut self) {
        if self.hot_n == 0 {
            return;
        }
        for s in self.entries.values_mut() {
            s.hot = false;
        }
        self.hot_n = 0;
    }

    /// task 3867: 犠牲者の抽選本数 (0 = 全件走査)。
    pub fn victim_sample(&self) -> usize {
        self.sample
    }

    /// task 794: いまの載せ替え方針。
    pub fn policy(&self) -> CachePolicy {
        self.policy
    }

    /// task 794: 頻度 sketch (診断用。`tinylfu` 以外では空のまま)。
    pub fn freq_sketch(&self) -> &FreqSketch {
        &self.freq
    }

    /// 鍵の推定頻度 (0..=15)。`lru` のときは常に 0。
    pub fn freq_of(&self, key: &K) -> u8 {
        if self.policy == CachePolicy::TinyLfu {
            self.freq.estimate(crate::model::cache_policy::key_hash(key))
        } else {
            0
        }
    }

    pub fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// 外部予約 (LRU 管理外) が借りているバイト数。
    pub fn pinned_bytes(&self) -> usize {
        self.pinned_bytes
    }

    /// 予算の消費量 (`used + pinned`)。これが `cap_bytes` を超えない。
    pub fn total_bytes(&self) -> usize {
        self.used_bytes + self.pinned_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn stats(&self) -> VramStats {
        self.stats
    }

    /// 参照だけ (最終使用を更新しない)。
    ///
    /// task 148: prefill は 1 チャンクで全層の expert を引くので、`get_mut` で
    /// 触ると LRU の順序が prefill の走査順に塗り替えられ、**その後の decode の
    /// ヒット率が落ちる** (lab t148c: 14k で 0.966 → 0.866、CPU expert 15.0 →
    /// 26.9 ms/tok)。見るだけの経路はこちらを使う。
    pub fn peek(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|s| &s.value)
    }

    /// ヒットしたら最終使用を更新して値を返す。ミスは数えない
    /// (ミスは [`VramLru::insert`] で数える)。
    ///
    /// task 794: `tinylfu` のときはここで sketch に 1 回加算する (ヒット =
    /// その expert は「温かい」)。`lru` では何もしない。
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if self.policy == CachePolicy::TinyLfu {
            self.freq.record(crate::model::cache_policy::key_hash(key));
        }
        // task 4420: decode 中に触れた鍵へ hot の印を付ける (prefill 中は付けない)。
        let protect = self.protect_dec && !in_prefill_phase();
        let this = &mut *self;
        let slot = this.entries.get_mut(key)?;
        if protect && !slot.hot {
            slot.hot = true;
            this.hot_n += 1;
            this.hot_marked += 1;
        }
        this.clock = this.clock.saturating_add(1);
        slot.last_use = this.clock;
        this.stats.hits += 1;
        Some(&mut slot.value)
    }

    /// `bytes` を載せる余地を作る。追い出した `(key, value)` を返す
    /// (**呼び出し側がすぐ drop すれば VRAM が空く**)。
    ///
    /// `bytes + pinned > cap` は [`LruError::TooBig`]。このときは 1 本も追い出さない
    /// (外部予約は LRU からは動かせないので、追い出しても入らない)。
    ///
    /// これは「候補の鍵を言わない」版で、頻度ゲートは掛からない (`lru` と同じ)。
    /// 実経路は [`VramLru::make_room_for`] を使う。
    pub fn make_room(&mut self, bytes: usize) -> Result<Vec<(K, V)>, LruError> {
        self.make_room_inner(None, bytes)
    }

    /// task 794: 候補 `key` を載せる余地を作る。`tinylfu` では
    /// **候補の推定頻度が犠牲者 (今追い出す 1 本) の推定頻度より低ければ、
    /// 1 本も追い出さずに [`LruError::Rejected`] を返す**。
    ///
    /// 頻度はここで 1 回加算する (候補は「ミスして引かれた」= 1 回使われた)。
    /// 加算は載せる前に行うので、初めての鍵でも推定 1 になり、頻度 1 の
    /// 犠牲者 (載せただけで二度と使われていない) とは同点 = 載せてよい。
    pub fn make_room_for(&mut self, key: &K, bytes: usize) -> Result<Vec<(K, V)>, LruError> {
        self.make_room_inner(Some(key), bytes)
    }

    /// `used + pinned + bytes > cap` か。足し算が溢れるなら「確実に超える」。
    fn over_cap(&self, bytes: usize) -> bool {
        self.used_bytes
            .checked_add(self.pinned_bytes)
            .and_then(|s| s.checked_add(bytes))
            .map_or(true, |s| s > self.cap_bytes)
    }

    fn make_room_inner(&mut self, key: Option<&K>, bytes: usize) -> Result<Vec<(K, V)>, LruError> {
        // task 3964: `bytes + pinned` の加算が usize を溢れる要求は必ず TooBig。
        // 溢れを小さい要求と誤認すると、追い出さずに Ok を返して容量を超える。
        if self
            .pinned_bytes
            .checked_add(bytes)
            .map_or(true, |s| s > self.cap_bytes)
        {
            self.stats.oversize += 1;
            return Err(LruError::TooBig {
                bytes,
                cap: self.cap_bytes,
            });
        }
        let mut cand_freq = 0u8;
        if self.policy == CachePolicy::TinyLfu {
            if let Some(k) = key {
                let h = crate::model::cache_policy::key_hash(k);
                self.freq.record(h);
                cand_freq = self.freq.estimate(h);
            }
        }
        if self.policy == CachePolicy::TinyLfu && key.is_some() && self.over_cap(bytes) {
            if let Some(victim) = self.victim() {
                let victim_freq = self.freq_of(&victim);
                if cand_freq < victim_freq {
                    self.stats.admission_rejects += 1;
                    return Err(LruError::Rejected {
                        key_freq: cand_freq,
                        victim_freq,
                    });
                }
            }
        }
        let mut evicted = Vec::new();
        while self.over_cap(bytes) {
            let Some(victim) = self.victim() else {
                // entries が空なら used_bytes == 0 なので、ここには来ない
                // (`bytes + pinned <= cap` が前提)。
                break;
            };
            if let Some(v) = self.remove(&victim) {
                evicted.push((victim, v));
            }
        }
        self.stats.evictions += evicted.len() as u64;
        Ok(evicted)
    }

    /// LRU 管理外の常駐 (prefill のパック済み重み) のために `bytes` を借りる (P43)。
    ///
    /// 予算 (`cap`) に収めるために、必要なら**最終使用が古い expert から追い出す**。
    /// 追い出した `(key, value)` を返す (呼び出し側がすぐ drop すれば VRAM が空く)。
    /// 成功すると `pinned_bytes` が `bytes` 増える ([`VramLru::release_pinned`] で返す)。
    ///
    /// `bytes + pinned > cap` は [`LruError::TooBig`] (このときは 1 本も追い出さない
    /// うえで `pinned_bytes` も増やさない)。
    pub fn reserve_pinned(&mut self, bytes: usize) -> Result<Vec<(K, V)>, LruError> {
        // task 3964: 予約の加算が溢れる要求も TooBig (溢れを小さい要求と誤認しない)。
        if self
            .pinned_bytes
            .checked_add(bytes)
            .map_or(true, |s| s > self.cap_bytes)
        {
            self.stats.pinned_oversize += 1;
            return Err(LruError::TooBig {
                bytes,
                cap: self.cap_bytes,
            });
        }
        let mut evicted = Vec::new();
        while self.over_cap(bytes) {
            let Some(victim) = self.victim() else {
                break;
            };
            if let Some(v) = self.remove(&victim) {
                evicted.push((victim, v));
            }
        }
        self.stats.evictions += evicted.len() as u64;
        self.pinned_bytes += bytes;
        Ok(evicted)
    }

    /// 外部予約を予算へ返す。借りた量より多く返しても `pinned_bytes` は 0 で止まる
    /// (二重返却で予算が増えない)。
    pub fn release_pinned(&mut self, bytes: usize) {
        self.pinned_bytes = self.pinned_bytes.saturating_sub(bytes);
    }

    /// [`VramLru::make_room`] の後で載せる。同じ key が既にあれば置き換える
    /// (同じ expert を二重に持たない)。
    pub fn insert(&mut self, key: K, bytes: usize, value: V) {
        debug_assert!(
            self.used_bytes.checked_add(self.pinned_bytes).and_then(|v| v.checked_add(bytes)).is_some_and(|v| v <= self.cap_bytes),
            "make_room を通さずに上限を超えて insert した"
        );
        self.remove(&key);
        self.clock = self.clock.saturating_add(1);
        // task 4420: decode 中に上げた 1 本は hot (prefill 中は付けない)。
        let hot = self.protect_dec && !in_prefill_phase();
        self.entries.insert(
            key,
            Slot {
                value,
                bytes,
                last_use: self.clock,
                hot,
            },
        );
        if hot {
            self.hot_n += 1;
            self.hot_marked += 1;
        }
        self.used_bytes += bytes;
        self.stats.misses += 1;
        self.stats.upload_bytes = self.stats.upload_bytes.saturating_add(bytes as u64);
        // task 3867: 抽選の母集団へ積む。消えた鍵は抽選時に飛ばすので、
        // ここでは取り除かない (母集団が実体の 2 倍 + 64 を超えたら組み直す)。
        if self.sample > 0 {
            self.ring.push(key);
            let cap = self.entries.len().saturating_mul(2).saturating_add(64);
            if self.ring.len() > cap {
                let keys: Vec<K> = self.entries.keys().copied().collect();
                self.ring = keys;
            }
        }
    }

    /// 複数の key の最終使用時刻を「今」にする (**H2D しない**)。
    ///
    /// 渡した順に新しくなる (最後の要素が一番新しく、最後に追い出される)。
    /// task 146 の事前ロードが、載せ終わったあとに「回数の少ない順」へ並べ直す
    /// ために使う。載っていない key は黙って飛ばす。
    pub fn touch_many(&mut self, keys: &[K]) {
        let _ = self.touch_many_count(keys);
    }

    /// [`VramLru::touch_many`] と同じで、載っていて触れた本数を返す (task 246)。
    ///
    /// 呼び出し側が「寄せ直しが何本に当たったか」を 1 行で出せるようにする
    /// (緑 = 発火の証拠ではないので、発火と当たり数を数える)。
    pub fn touch_many_count(&mut self, keys: &[K]) -> usize {
        let mut n = 0usize;
        let protect = self.protect_dec && !in_prefill_phase();
        for k in keys {
            let this = &mut *self;
            if let Some(s) = this.entries.get_mut(k) {
                this.clock = this.clock.saturating_add(1);
                s.last_use = this.clock;
                // task 4420: 触り直しも「decode が使っている」印にする。
                if protect && !s.hot {
                    s.hot = true;
                    this.hot_n += 1;
                    this.hot_marked += 1;
                }
                n += 1;
            }
        }
        n
    }

    /// 登録簿から外す (値は呼び出し側へ返す)。
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let slot = self.entries.remove(key)?;
        self.used_bytes = self.used_bytes.saturating_sub(slot.bytes);
        if slot.hot {
            self.hot_n = self.hot_n.saturating_sub(1);
        }
        Some(slot.value)
    }

    /// 追い出しの犠牲者。`lru` は「最終使用が最も古い」1 本、`tinylfu` は
    /// 「推定頻度が最小、同点なら最終使用が最も古い」1 本。
    ///
    /// `last_use` は一意なので、同点でも対象は一意に決まる。
    fn victim(&mut self) -> Option<K> {
        // task 3867: 全件走査の時間を台帳 (`[seg-prof] lru_victim=`) に出す。
        let t = crate::model::seg_prof::stamp();
        let out = self.victim_inner();
        if let Some(t) = t {
            crate::model::seg_prof::note_victim_scan(t.elapsed().as_nanos() as u64);
        }
        out
    }

    /// [`VramLru::victim`] の本体 (抽選 or 全件走査)。
    fn victim_inner(&mut self) -> Option<K> {
        let tiny = self.policy == CachePolicy::TinyLfu;
        // task 4420: decode-hot の印が付いた 1 本は最後まで犠牲者にしない。
        let protect = self.protect_dec;
        // task 3867: 抽選 (母集団から `sample` 本だけ引いて、その中の最冷 1 本)。
        // 全件走査は 11,300 本 x (key_hash + sketch 参照) で 1 回 300 us 級になり、
        // 呼び出し元が LRU のロックを持ったままなので decode の lookup が待たされる。
        if self.sample > 0 && self.ring.len() > self.sample {
            // (key, hot, 頻度, 最終使用)。hot が先、次に頻度、最後に古さ。
            let mut best: Option<(K, bool, u8, u64)> = None;
            let n = self.ring.len();
            let mut state = self.rng;
            for _ in 0..self.sample {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let k = self.ring[((state >> 33) as usize) % n];
                let Some(slot) = self.entries.get(&k) else {
                    continue;
                };
                let f = if tiny {
                    self.freq.estimate(crate::model::cache_policy::key_hash(&k))
                } else {
                    0
                };
                let hot = protect && slot.hot;
                let lu = slot.last_use;
                match best {
                    None => best = Some((k, hot, f, lu)),
                    Some((_, bh, bf, bt)) if (hot, f, lu) < (bh, bf, bt) => {
                        best = Some((k, hot, f, lu))
                    }
                    _ => {}
                }
            }
            self.rng = state;
            // task 3964: 母集団 (ring) は insert でしか組み直さないので、大量に
            // remove した直後は消えた鍵だらけになる。抽選が全部外れて `None` を
            // 返すと `make_room` が 1 本も追い出さずに容量を超えるため、
            // その場合は全件走査へ落ちて必ず常駐している 1 本を返す。
            if let Some((k, hot, _, _)) = best {
                if hot {
                    self.hot_fallback += 1;
                }
                return Some(k);
            }
        }
        let mut best: Option<(K, bool, u8, u64)> = None;
        for (k, s) in self.entries.iter() {
            let f = if tiny {
                self.freq.estimate(crate::model::cache_policy::key_hash(k))
            } else {
                0
            };
            let hot = protect && s.hot;
            match best {
                None => best = Some((*k, hot, f, s.last_use)),
                Some((_, bh, bf, bt)) if (hot, f, s.last_use) < (bh, bf, bt) => {
                    best = Some((*k, hot, f, s.last_use))
                }
                _ => {}
            }
        }
        if let Some((_, true, _, _)) = best {
            self.hot_fallback += 1;
        }
        best.map(|(k, _, _, _)| k)
    }

    /// 追い出す順 (先頭から) の key 列。`lru` は古い順、`tinylfu` は
    /// 「頻度が低い順 → 同点は古い順」。テストとログ用。
    pub fn eviction_order(&self) -> Vec<K> {
        let tiny = self.policy == CachePolicy::TinyLfu;
        let mut v: Vec<(K, u8, u64)> = self
            .entries
            .iter()
            .map(|(k, s)| {
                let f = if tiny {
                    self.freq.estimate(crate::model::cache_policy::key_hash(k))
                } else {
                    0
                };
                (*k, f, s.last_use)
            })
            .collect();
        v.sort_by_key(|(_, f, t)| (*f, *t));
        v.into_iter().map(|(k, _, _)| k).collect()
    }

    /// LRU 順 (古い → 新しい) の key 列。テストとログ用。
    pub fn lru_keys(&self) -> Vec<K> {
        let mut v: Vec<(K, u64)> = self.entries.iter().map(|(k, s)| (*k, s.last_use)).collect();
        v.sort_by_key(|(_, t)| *t);
        v.into_iter().map(|(k, _)| k).collect()
    }

    /// task 149: 上限を差し替える (カード実容量からの予算を毎回反映するため)。
    ///
    /// 呼び出し側は差し替えた直後に [`VramLru::make_room`] を通すこと
    /// (ここでは 1 本も追い出さない)。
    pub fn set_cap(&mut self, cap: usize) {
        self.cap_bytes = cap;
    }

    /// task 149: `want` バイト以上が空くまで、最終使用が古い順に**全部**追い出し、
    /// 追い出した `(key, value)` を返す (呼び出し側が drop すれば VRAM が空く)。
    ///
    /// 予算 (`cap`) では追い出せない状況 — カードが他の常駐で埋まっている —
    /// のための最終手段。[`VramLru::make_room`] と違い `pinned_bytes` は動かさない。
    pub fn evict_until_free(&mut self, want: usize) -> Vec<(K, V)> {
        let mut out = Vec::new();
        let mut freed = 0usize;
        // task 794: 順序は [`VramLru::eviction_order`] (`tinylfu` では頻度が低い順)。
        for k in self.eviction_order() {
            if freed >= want {
                break;
            }
            let had = self.entries.get(&k).map(|s| s.bytes).unwrap_or(0);
            if let Some(v) = self.remove(&k) {
                freed = freed.saturating_add(had);
                out.push((k, v));
            }
        }
        self.stats.evictions = self.stats.evictions.saturating_add(out.len() as u64);
        out
    }

    /// task 854: 上限を下げたあとに呼ぶ。`used + pinned <= cap` に収まるまで、
    /// 冷たい順 (`tinylfu` は頻度最小 → 同点は古い順) に追い出して返す。
    ///
    /// 呼び出し側が返り値をすぐ drop すれば VRAM が空く。値は `Arc` などなら
    /// 使用中の参照が生きている間は解放されない (use-after-free しない)。
    ///
    /// `pinned` (prefill の外部予約) だけで上限を超えているときは 1 本も
    /// 追い出さずに止まる (外部予約はこの LRU からは動かせない)。
    pub fn trim_to_cap(&mut self) -> Vec<(K, V)> {
        let mut out = Vec::new();
        while self.used_bytes + self.pinned_bytes > self.cap_bytes {
            let Some(victim) = self.victim() else {
                break;
            };
            match self.remove(&victim) {
                Some(v) => out.push((victim, v)),
                None => break,
            }
        }
        self.stats.evictions = self.stats.evictions.saturating_add(out.len() as u64);
        out
    }
}

// ---------------------------------------------------------------------------
// P43: 予算の外部予約 (prefill のパック済み重みなど、LRU 管理外の常駐)
// ---------------------------------------------------------------------------

/// 予算から借りた「LRU 管理外の常駐」1 本。**drop すると予算へ返る**。
///
/// `is_guarded() == false` は「予算が未初期化 (会計なし)」で、返しても何も起きない
/// (既定経路の挙動を変えないための区別)。
pub struct ExternalReserve {
    bytes: usize,
    guarded: bool,
}

impl ExternalReserve {
    /// 借りたバイト数。
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// 予算に計上されているか (false = 予算未初期化で素通し)。
    pub fn is_guarded(&self) -> bool {
        self.guarded
    }
}

impl Drop for ExternalReserve {
    fn drop(&mut self) {
        if self.guarded {
            release_external(self.bytes);
        }
    }
}

/// 予算から `bytes` を外部予約する (P43)。
///
/// 戻り値:
/// - `Some(r)` — 予約できた (`r.is_guarded()` が false なら会計なし = 予算未初期化)。
/// - `None` — 予算が埋まっていて入らない。呼び出し側は CPU 経路へ (fail closed)。
///
/// 予算が初期化済みなら、入れるために LRU の古い expert を追い出す。
pub fn reserve_external(bytes: usize) -> Option<ExternalReserve> {
    #[cfg(feature = "cuda")]
    {
        gpu::reserve_external(bytes)
    }
    #[cfg(not(feature = "cuda"))]
    {
        // cuda feature 無しでは VRAM 経路そのものが動かない (予算も未初期化)。
        Some(ExternalReserve {
            bytes,
            guarded: false,
        })
    }
}

/// [`ExternalReserve`] を予算へ返す (`ExternalReserve::drop` から呼ばれる)。
pub fn release_external(bytes: usize) {
    #[cfg(feature = "cuda")]
    {
        gpu::release_pinned(bytes);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = bytes;
    }
}

/// task 149: デバイス確保が失敗したときの**最終手段**。expert の LRU を古い順に
/// 追い出して `need` バイト以上を空け、空けたバイト数を返す。
///
/// 呼び出し元は [`crate::cuda::DevBuffer`] の確保失敗経路。ここで追い出せば
/// 1 回だけやり直せるので、「確保失敗 → expert を CPU に固定」という
/// プロセス寿命のラッチを通常経路にしない。LRU のロックが取れないとき
/// (expert の確保がロック保持中に走っている) は 0 を返して何もしない。
pub fn emergency_free(need: usize) -> usize {
    #[cfg(feature = "cuda")]
    {
        gpu::emergency_free(need)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = need;
        0
    }
}

/// task 242: [`emergency_free`] の「追い出した鍵も返す」版 (古い順)。
///
/// 層優先 prefill が作業域を空けるために追い出した expert を、prefill の終端で
/// 戻すために使う。GPU 無しのビルドは `(0, [])`。
pub fn emergency_free_keys(need: usize) -> (usize, Vec<ExpertKey>) {
    #[cfg(feature = "cuda")]
    {
        gpu::emergency_free_keys(need)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = need;
        (0, Vec::new())
    }
}

/// task 256: 1 回の追い出しイベントの記録 (ログ 1 行ぶん)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictReport {
    /// 確保したかったバイト数。
    pub requested: usize,
    /// 実際に解放できたチャンク数。
    pub chunks: usize,
    /// 追い出した expert 数。
    pub experts: usize,
    /// 解放できた実バイト数。
    pub released: usize,
}

impl EvictReport {
    /// ログ 1 行 (要求・解放チャンク数・追い出した expert 数・解放バイト)。
    pub fn line(&self) -> String {
        format!(
            "requested={} MiB chunks={} experts={} released={} MiB",
            self.requested >> 20,
            self.chunks,
            self.experts,
            self.released >> 20
        )
    }

    /// 何も解放できなかったか。
    pub fn is_empty(&self) -> bool {
        self.released == 0 && self.chunks == 0 && self.experts == 0
    }
}

/// task 256: 1 本の確保のために **slab のチャンクを丸ごと**空けて実メモリを返す。
///
/// `request` は確保したいバイト数。不足分だけを、アドレスが連続するチャンクの
/// 窓で空ける (`plan_eviction`)。cuda feature 無しでは何も解放しない。
pub fn emergency_free_chunks(request: usize) -> EvictReport {
    emergency_free_chunks_keys(request).0
}

/// task 279: [`emergency_free_chunks`] の「追い出した expert の鍵」も返す版。
///
/// 鍵は**古い順** (LRU の先頭から)。prefill の作業域を借りるために追い出した
/// expert を、借りた作業域を返すときに戻すために使う (task 242 の
/// `emergency_free_keys` と同じ契約)。cuda feature 無しでは何も解放しない。
pub fn emergency_free_chunks_keys(request: usize) -> (EvictReport, Vec<ExpertKey>) {
    #[cfg(feature = "cuda")]
    {
        gpu::emergency_free_chunks(request)
    }
    #[cfg(not(feature = "cuda"))]
    {
        (
            EvictReport {
                requested: request,
                ..EvictReport::default()
            },
            Vec::new(),
        )
    }
}

/// task 290: [`emergency_free_chunks_keys`] の「確保が既に失敗した」版。
///
/// `cuMemGetInfo` の空きが要求以上でも断片化で `cuMemAlloc` は落ちる。その場合
/// 不足分は 0 になるので、通常版は 1 本も空けられず諦めてしまう。こちらは
/// **必ず 1 チャンク以上**空ける (lab t286c の UD-Q4_K_XL 14k: 空き 3 MiB で
/// 3 MiB の確保が error 2)。cuda feature 無しでは何も解放しない。
pub fn emergency_free_chunks_forced(request: usize) -> (EvictReport, Vec<ExpertKey>) {
    #[cfg(feature = "cuda")]
    {
        gpu::emergency_free_chunks_forced(request)
    }
    #[cfg(not(feature = "cuda"))]
    {
        (
            EvictReport {
                requested: request,
                ..EvictReport::default()
            },
            Vec::new(),
        )
    }
}

/// task 290: LRU に載っている expert の実バイト数。
///
/// プールが「追い出して作れる余裕」の上限。ロックが取れない (expert の確保中)
/// ときは 0 を返す (呼び出し側は実空きだけで判断する)。
pub fn resident_bytes() -> usize {
    #[cfg(feature = "cuda")]
    {
        gpu::resident_bytes()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// task 256: prefill の作業域を予約する (`DENNO_PREFILL_WORK_MB`、既定 0 = 予約しない)。
///
/// 予約は「これから N バイトの作業域を確保する」という宣言で、確保そのものは
/// しない。`reserve_work_area` が不足分のチャンクを空け、prefill の中の確保が
/// その空きを使う。終わったら [`WorkReserve`] を drop する (= `release`)。
pub fn prefill_work_bytes() -> usize {
    static B: OnceLock<usize> = OnceLock::new();
    *B.get_or_init(|| {
        std::env::var(PREFILL_WORK_MB_ENV)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .map(|mb| mb.saturating_mul(1 << 20))
            .unwrap_or(0)
    })
}

/// `DENNO_PREFILL_WORK_MB`: prefill の作業域として予約する MiB (既定 0)。
pub const PREFILL_WORK_MB_ENV: &str = "DENNO_PREFILL_WORK_MB";

/// task 256: 予約中のバイト数 (入れ子の予約を二重に空けないため)。
static RESERVED: AtomicUsize = AtomicUsize::new(0);

/// task 3107: 予約カウンタから `need` を引く (0 で止まる)。
///
/// 以前は `fetch_sub(need.min(RESERVED.load()))` だった。load と sub の間に
/// 別スレッドが同じだけ引くと 0 を通り越して `usize::MAX` 付近へ回り込む
/// (mem_audit の `LIVE_BYTES` と同じ class。task 2502 でそちらは CAS にした)。
/// ここも CAS で現在値を読み直してから引く。
fn release_reserved(need: usize) {
    let _ = RESERVED.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(need))
    });
}

/// task 3107: いま予約中のバイト数 (診断・テスト用。値は変えない)。
pub fn reserved_work_bytes() -> usize {
    RESERVED.load(Ordering::Relaxed)
}

/// `need` の予約で空けるべき不足分 (純関数)。
///
/// 既に `reserved` バイト予約済みなら、その分は「これから使う空き」として数える。
pub fn reserve_deficit(need: usize, free: usize, reserved: usize) -> usize {
    need.saturating_sub(reserved).saturating_sub(free)
}

/// task 256: prefill の作業域の予約 (drop = release)。
///
/// 例:
/// ```text
/// let _work = expert_vram::reserve_work_area(1500 << 20);
/// // prefill (この中の確保は、予約で空けたチャンクを使う)
/// // drop で release。解放したチャンクは通常の LRU が後で埋め直す。
/// ```
pub struct WorkReserve {
    need: usize,
    report: EvictReport,
}

impl WorkReserve {
    /// 予約したバイト数。
    pub fn bytes(&self) -> usize {
        self.need
    }

    /// 予約のために空けた内容 (何も空けなかったら空)。
    pub fn report(&self) -> EvictReport {
        self.report
    }

    /// 明示的に release する (drop と同じ)。
    pub fn release(self) {}
}

impl Drop for WorkReserve {
    fn drop(&mut self) {
        release_reserved(self.need);
        if !self.report.is_empty() {
            tracing::info!(
                "task256: prefill の作業域を解放 ({} / 予約 {} MiB)",
                self.report.line(),
                self.need >> 20
            );
        }
    }
}

/// task 256: prefill の作業域を予約する。既に空きが足りていれば何もしない。
///
/// 予約はバイト数の記録だけで、メモリを掴み続けない (作業域そのものは prefill が
/// 確保する)。予約で空けたチャンクは、release 後は通常の LRU が埋め直す。
pub fn reserve_work_area(need: usize) -> WorkReserve {
    if need == 0 {
        return WorkReserve {
            need: 0,
            report: EvictReport::default(),
        };
    }
    let reserved = RESERVED.load(Ordering::Relaxed);
    let free = dev_free_bytes();
    let deficit = reserve_deficit(need, free, reserved);
    let mut report = if deficit > 0 {
        // 空きが足りない分だけ、チャンクを丸ごと空ける。予約済みのぶんは
        // 既に空けてあるので、`need` から引いた分だけを要求する。
        emergency_free_chunks(need.saturating_sub(reserved))
    } else {
        EvictReport {
            requested: 0,
            ..EvictReport::default()
        }
    };
    // ログは「予約した総量」で出す (空けたのは不足分だけ)。
    if !report.is_empty() {
        report.requested = need;
        tracing::warn!("task256: 予約 {} MiB → {}", need >> 20, report.line());
    }
    RESERVED.fetch_add(need, Ordering::Relaxed);
    WorkReserve { need, report }
}

/// task 256: デバイスの空きバイト数 (cuda 無しは 0)。
fn dev_free_bytes() -> usize {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::dev_mem_mb()
            .map(|(f, _)| f.saturating_mul(1 << 20))
            .unwrap_or(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// task 149: 確保に失敗したあと「LRU を追い出して再試行」するかの判定 (純関数)。
///
/// - 再試行は **1 回だけ** (`attempt == 0`)。
/// - 追い出しが 1 バイトも無ければ再試行しない (同じ失敗を繰り返さない)。
///
/// この順序 (失敗 → 追い出し → 再試行) が「確保失敗で expert を CPU に固定する」
/// ラッチを通常経路にしないための契約。
pub fn should_retry_after_fail(attempt: usize, freed: usize) -> bool {
    attempt == 0 && freed > 0
}

/// task 149: expert LRU の実効上限 (カード実容量 - 余裕 - expert 以外の常駐)。
///
/// `DENNO_VRAM_BUDGET_CARD=0` のときは `env_cap` をそのまま返す = 従来の挙動。
/// 予算が 0 (無制限) でもカード側の上限は返る (「予算を本物にする」の本体)。
#[cfg(feature = "cuda")]
pub fn effective_expert_cap(env_cap: usize) -> usize {
    if !crate::mem_audit::card_budget_on() {
        return env_cap;
    }
    // task 152: キャッシュ版 (64 MiB の増減 / 2 秒で引き直す)。expert 1 本ごとに
    // cuMemGetInfo を呼ばない。
    let Some((free_mb, _total_mb)) = crate::cuda::dev_mem_mb_cached() else {
        return env_cap;
    };
    // task 149: 台帳の合計ではなく**いまの空き**から引く。CUDA context / JIT の
    // 実バイト数はドライバが公開せず、prefill の一時バッファは一瞬しか生きない。
    // 空きを直接使えばその両方が自動的に効く (確保のたびに引き直す)。
    let free = free_mb.saturating_mul(1 << 20);
    let reserve = (crate::mem_audit::vram_reserve_mb() as usize).saturating_mul(1 << 20);
    crate::mem_audit::card_expert_cap_from_free_with(
        env_cap,
        crate::mem_audit::experts_live_bytes(),
        free,
        reserve,
        crate::mem_audit::fill_free_on(),
    )
}

/// CUDA 無しのビルドでは VRAM 予算そのものが無い (`env_cap` をそのまま返す)。
#[cfg(not(feature = "cuda"))]
pub fn effective_expert_cap(env_cap: usize) -> usize {
    env_cap
}

/// 予算の消費量 `(使用中バイト, ピン留めバイト, 予算バイト)`。1 つも設定が無ければ `None`。
///
/// - 使用中 = decode の LRU に載っている expert のバイト数。
/// - ピン留め = 「LRU 管理外だが同じ予算を使っている常駐」= prefill のパック済み重み
///   ([`reserve_external`] が計上した分) + 会計が無いときの staging のバイト数
///   ([`Staging::guarded`] が false のもの。二重計上しない)。
/// - 予算 = `DENNO_EXPERT_VRAM_MB` + `DENNO_GPU_WEIGHT_MB` の合計 (MiB 単位の env を
///   バイトに直して足す)。**カードの全容量ではない**。
///
/// 値を返す条件: 予算か在庫のどちらかが 0 でないとき。両方 0 なら `None`。
pub fn budget_usage() -> Option<(usize, usize, usize)> {
    let (used, pinned, cap_lru) = lru_budget();
    let expert_cap = if cap_lru > 0 {
        cap_lru
    } else {
        env_expert_cap()
    };
    let weight_cap = crate::gpu_budget::weight_cap_bytes().min(usize::MAX as u64) as usize;
    let unguarded_staged = staged()
        .filter(|s| !s.guarded)
        .map_or(0, |s| s.bytes);
    budget_from_parts(
        used,
        pinned.saturating_add(unguarded_staged),
        expert_cap,
        weight_cap,
    )
}

/// [`budget_usage`] の中身 (純関数)。予算も在庫も 0 なら `None`。
///
/// `expert_cap` は expert の LRU+外部予約の上限、`weight_cap` は dense 重みレジストリ
/// (`DENNO_GPU_WEIGHT_MB`) の上限。予算はこの 2 つの合計として扱う。
pub fn budget_from_parts(
    used: usize,
    pinned: usize,
    expert_cap: usize,
    weight_cap: usize,
) -> Option<(usize, usize, usize)> {
    let cap = expert_cap.saturating_add(weight_cap);
    if cap == 0 && used == 0 && pinned == 0 {
        return None;
    }
    Some((used, pinned, cap))
}

/// P60: [`budget_usage`] を TierStats の `(vramMB, vramTotalMB)` に落とす (純関数)。
///
/// 使用量が 1 MiB 未満なら 0 になる (ワイヤは MB 単位)。
pub fn tier_mb(usage: Option<(usize, usize, usize)>) -> (u32, u32) {
    match usage {
        Some((used, pinned, cap)) => (
            bytes_to_mb(used.saturating_add(pinned)),
            bytes_to_mb(cap),
        ),
        None => (0, 0),
    }
}

fn bytes_to_mb(bytes: usize) -> u32 {
    ((bytes >> 20).min(u32::MAX as usize)) as u32
}

/// LRU 側の `(使用中, ピン留め, 上限)`。未初期化 (cuda 無し / `DENNO_EXPERT_VRAM_MB` = 0)
/// なら `(0, 0, 0)`。
fn lru_budget() -> (usize, usize, usize) {
    #[cfg(feature = "cuda")]
    {
        gpu::budget_usage().unwrap_or((0, 0, 0))
    }
    #[cfg(not(feature = "cuda"))]
    {
        (0, 0, 0)
    }
}

/// `DENNO_EXPERT_VRAM_MB` のバイト数 (LRU が未初期化のときの予算の代わり)。
fn env_expert_cap() -> usize {
    vram_mb_from_value(std::env::var(EXPERT_VRAM_MB_ENV).ok().as_deref())
        .saturating_mul(1024 * 1024)
}

// ---------------------------------------------------------------------------
// task 854: 文脈長に応じた expert プールの増減 (DENNO_EXPERT_VRAM_DYNAMIC)
// ---------------------------------------------------------------------------

/// `DENNO_EXPERT_VRAM_DYNAMIC=1`: 文脈長に応じて expert プールの上限を動かす。**既定 off**。
pub const EXPERT_VRAM_DYNAMIC_ENV: &str = "DENNO_EXPERT_VRAM_DYNAMIC";
/// `DENNO_EXPERT_VRAM_DYNAMIC_MIN_MB`: 縮めても残す床 (MiB)。既定 4096。
pub const EXPERT_VRAM_DYNAMIC_MIN_MB_ENV: &str = "DENNO_EXPERT_VRAM_DYNAMIC_MIN_MB";
/// `DENNO_EXPERT_VRAM_DYNAMIC_HYST_TOKENS`: 見直しの最小間隔 (トークン)。既定 1024。
pub const EXPERT_VRAM_DYNAMIC_HYST_TOKENS_ENV: &str = "DENNO_EXPERT_VRAM_DYNAMIC_HYST_TOKENS";
/// `DENNO_EXPERT_VRAM_DYNAMIC_HYST_MB`: 見直しの最小差 (MiB)。既定 64。
pub const EXPERT_VRAM_DYNAMIC_HYST_MB_ENV: &str = "DENNO_EXPERT_VRAM_DYNAMIC_HYST_MB";
/// `DENNO_EXPERT_VRAM_DYNAMIC_KV_PCT`: KV 見積りの倍率 (%)。既定 100。
///
/// `200` は「KV と同量の予備 (prefill の作業域) も空ける」の意味。KV が小さい形で
/// 効果を測りたいときのノブ。
pub const EXPERT_VRAM_DYNAMIC_KV_PCT_ENV: &str = "DENNO_EXPERT_VRAM_DYNAMIC_KV_PCT";

/// [`EXPERT_VRAM_DYNAMIC_MIN_MB_ENV`] の既定値 (MiB)。
pub const DEFAULT_DYNAMIC_MIN_MB: usize = 4096;
/// [`EXPERT_VRAM_DYNAMIC_HYST_TOKENS_ENV`] の既定値。
pub const DEFAULT_DYNAMIC_HYST_TOKENS: usize = 1024;
/// [`EXPERT_VRAM_DYNAMIC_HYST_MB_ENV`] の既定値 (MiB)。
pub const DEFAULT_DYNAMIC_HYST_MB: usize = 64;

/// 上限を動かす向き。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicDir {
    /// 文脈が伸びた → 冷たい expert を落として上限を下げる。
    Shrink,
    /// 文脈が 0 に戻った → 上限を元へ戻す。
    Grow,
}

/// 1 回ぶんの予算変更 (`from` / `to` はバイト)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicEvent {
    pub dir: DynamicDir,
    pub from: usize,
    pub to: usize,
    pub ctx_tokens: usize,
}

/// 文脈長から「expert に使ってよい上限」を出す規則 (**純粋データ**)。
///
/// - `base_cap` — `DENNO_EXPERT_VRAM_MB` のバイト数 (動かす前の上限)
/// - `min_cap` — 縮めても残す床
/// - `kv_per_token` — 文脈 1 トークンで KV が増えるバイト数 (モデルの形から)
/// - `hyst_tokens` / `hyst_bytes` — 見直しの最小間隔 (振動で往復しないため)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicBudget {
    pub base_cap: usize,
    pub min_cap: usize,
    pub kv_per_token: usize,
    pub hyst_tokens: usize,
    pub hyst_bytes: usize,
}

impl DynamicBudget {
    /// 文脈長 `ctx_tokens` のときの上限。KV の見積りを引いて床で止める。
    pub fn target_cap(&self, ctx_tokens: usize) -> usize {
        let kv = ctx_tokens.saturating_mul(self.kv_per_token);
        self.base_cap
            .saturating_sub(kv)
            .max(self.min_cap.min(self.base_cap))
            .min(self.base_cap)
    }
}

/// 予算変更の状態機械 (**GPU 非依存**。単体テストはこれだけを見る)。
///
/// 文脈が伸びる / 戻るのを跨いだときに、ヒステリシスの範囲内では 1 バイトも
/// 動かさない (振動で cold expert を往復させない)。向きが反転した回だけは
/// 2 倍の間隔を要求する (縮む・戻るを繰り返す文脈でも往復しない)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicState {
    last_ctx: usize,
    last_cap: usize,
    last_dir: Option<DynamicDir>,
}

impl DynamicState {
    pub const fn new() -> Self {
        DynamicState {
            last_ctx: 0,
            last_cap: 0,
            last_dir: None,
        }
    }

    /// 直前の適用値へ戻す (テストと、上限の再初期化用)。
    pub fn reset(&mut self) {
        *self = DynamicState::new();
    }

    /// 直近に適用した上限 (0 = まだ 1 度も動かしていない)。
    pub fn cap(&self) -> usize {
        self.last_cap
    }

    /// 直近に見た文脈長 (トークン)。
    pub fn ctx(&self) -> usize {
        self.last_ctx
    }

    /// 文脈長 `ctx` での新しい上限を決める。動かさないなら `None`。
    ///
    /// 状態 (`last_ctx` / `last_cap` / `last_dir`) は**動かしたときだけ**進める。
    pub fn update(&mut self, b: &DynamicBudget, ctx: usize) -> Option<DynamicEvent> {
        if b.base_cap == 0 {
            return None;
        }
        let cur = if self.last_cap == 0 {
            b.base_cap
        } else {
            self.last_cap
        };
        let to = b.target_cap(ctx);
        let dir = match to.cmp(&cur) {
            std::cmp::Ordering::Less => DynamicDir::Shrink,
            std::cmp::Ordering::Greater => DynamicDir::Grow,
            std::cmp::Ordering::Equal => return None,
        };
        let reverse = matches!(
            (self.last_dir, dir),
            (Some(DynamicDir::Shrink), DynamicDir::Grow) | (Some(DynamicDir::Grow), DynamicDir::Shrink)
        );
        let need_tokens = if reverse {
            b.hyst_tokens.saturating_mul(2)
        } else {
            b.hyst_tokens
        };
        if ctx.abs_diff(self.last_ctx) < need_tokens {
            return None;
        }
        if to.abs_diff(cur) < b.hyst_bytes {
            return None;
        }
        self.last_ctx = ctx;
        self.last_cap = to;
        self.last_dir = Some(dir);
        Some(DynamicEvent {
            dir,
            from: cur,
            to,
            ctx_tokens: ctx,
        })
    }
}

/// 動的予算の状態 ([`note_context`] が更新する)。
static DYN_STATE: std::sync::Mutex<DynamicState> = std::sync::Mutex::new(DynamicState::new());

/// いま LRU に適用している動的な上限 (0 = 動かしていない)。
static DYN_CAP: AtomicUsize = AtomicUsize::new(0);

/// `DENNO_EXPERT_VRAM_DYNAMIC` が立っているか。
pub fn dynamic_enabled() -> bool {
    flag_on(std::env::var(EXPERT_VRAM_DYNAMIC_ENV).ok().as_deref())
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

/// env とモデルの形から [`DynamicBudget`] を組み立てる。
pub fn dynamic_budget(base_cap: usize, kv_per_token: usize) -> DynamicBudget {
    let min_mb = env_usize(EXPERT_VRAM_DYNAMIC_MIN_MB_ENV, DEFAULT_DYNAMIC_MIN_MB);
    let pct = env_usize(EXPERT_VRAM_DYNAMIC_KV_PCT_ENV, 100);
    DynamicBudget {
        base_cap,
        min_cap: min_mb.saturating_mul(1 << 20).min(base_cap),
        kv_per_token: kv_per_token.saturating_mul(pct) / 100,
        hyst_tokens: env_usize(
            EXPERT_VRAM_DYNAMIC_HYST_TOKENS_ENV,
            DEFAULT_DYNAMIC_HYST_TOKENS,
        ),
        hyst_bytes: env_usize(EXPERT_VRAM_DYNAMIC_HYST_MB_ENV, DEFAULT_DYNAMIC_HYST_MB)
            .saturating_mul(1 << 20),
    }
}

/// [`note_context`] が適用した直近の上限 (0 = 未適用)。
///
/// [`gpu::refresh_cap`] が確保のたびに読む。**env は読まない** (フラグが
/// off なら 0 のままなので、既定経路の予算は 1 バイトも変わらない)。
pub fn dynamic_cap_now() -> usize {
    DYN_CAP.load(Ordering::Relaxed)
}

/// 実効上限に動的な上限を被せる (純関数)。off / 未適用なら `base` のまま。
pub fn dynamic_clamp_cap(base: usize) -> usize {
    let cap = DYN_CAP.load(Ordering::Relaxed);
    if cap == 0 || cap >= base {
        base
    } else {
        cap
    }
}

/// task 854: いまの文脈長を推論スレッドから知らせる。上限が動いたら 1 行出す。
///
/// `ctx_tokens` は**この forward が終わったあとの**文脈長 (prefill は
/// 既存 + プロンプト長)、`kv_per_token` はモデルの形から出した 1 トークン
/// あたりの KV 増分。文脈が 0 に戻ったら 0 を渡す。
///
/// 既定 off。`DENNO_EXPERT_VRAM_MB` が 0 のときも何もしない。
pub fn note_context(ctx_tokens: usize, kv_per_token: usize) -> Option<DynamicEvent> {
    if kv_per_token == 0 || !dynamic_enabled() {
        return None;
    }
    let base = env_expert_cap();
    if base == 0 {
        return None;
    }
    let b = dynamic_budget(base, kv_per_token);
    let Ok(mut st) = DYN_STATE.lock() else {
        return None;
    };
    let ev = st.update(&b, ctx_tokens)?;
    #[cfg(feature = "cuda")]
    let (applied, freed, evicted) = gpu::apply_dynamic_cap(ev.to);
    #[cfg(not(feature = "cuda"))]
    let (applied, freed, evicted) = (ev.to, 0usize, 0usize);
    DYN_CAP.store(applied, Ordering::Relaxed);
    st.last_cap = applied;
    drop(st);
    let dir = match ev.dir {
        DynamicDir::Shrink => "shrink",
        DynamicDir::Grow => "grow",
    };
    eprintln!(
        "[exp-dyn] {dir} ctx={} cap={} -> {} MiB (freed={} MiB experts={})",
        ctx_tokens,
        ev.from >> 20,
        applied >> 20,
        freed >> 20,
        evicted
    );
    Some(ev)
}

/// テスト用: 動的予算の状態を初期化する (グローバルの取り合いを避ける)。
#[cfg(test)]
pub fn reset_dynamic_state_for_test() {
    if let Ok(mut st) = DYN_STATE.lock() {
        st.reset();
    }
    DYN_CAP.store(0, Ordering::Relaxed);
}


/// 予算が初期化されているか (= 外部予約が会計に載るか)。
///
/// prefill の staging が [`budget_usage`] の `pinned` に二重計上されないように、
/// 呼び出し側はこれを `Staging::guarded` として渡す。
pub fn accounting_active() -> bool {
    #[cfg(feature = "cuda")]
    {
        gpu::accounting_active()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// P60: prefill のパック済み重み (VRAM staging) の在庫
// ---------------------------------------------------------------------------

/// P60: prefill の層一括 GEMM が VRAM に置いている「パック済み expert 群」1 本。
///
/// 1 層ぶんの gate/up/down を expert 昇順に詰め直したバッファで、実形 (27B) では
/// 512 本 × 3 行列 ≈ 1.5 GB。**中身は 1 層ぶんだけ** (層が変われば作り直す)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Staging {
    /// 一意な識別子 (cuda 側のパック cache の stamp = 層と expert 集合のハッシュ)
    pub stamp: u64,
    /// 層番号
    pub layer: u16,
    /// 昇順・重複なしの expert index
    pub experts: Vec<u16>,
    /// このバッファが VRAM で占めているバイト数
    pub bytes: usize,
    /// [`reserve_external`] が予算へ計上した (`pinned` に含まれる) か
    pub guarded: bool,
}

thread_local! {
    /// このスレッドが最後に VRAM へ載せたパック。
    ///
    /// 推論と構造テレメトリの送出は同じスレッドで走り、cuda 側の
    /// `GROUPED_SCRATCH` も thread_local なので、スレッドごとに 1 本で足りる。
    /// スレッドが終わればエントリも消える (VRAM も同じ寿命)。
    static STAGING: std::cell::RefCell<Option<Staging>> =
        const { std::cell::RefCell::new(None) };
}

/// P60: prefill が VRAM に置いたパックを登録する (層が変われば置き換え)。
///
/// `experts` は問い合わせ順で良い (ここで昇順・重複なしに畳む)。
/// `bytes` は VRAM を占めているバイト数 (`packed_bytes`)。
/// `guarded` は「その VRAM がすでに [`budget_usage`] の `pinned` に計上されている」か。
pub fn note_staging(stamp: u64, layer: u16, experts: &[u16], bytes: usize, guarded: bool) {
    let mut v = experts.to_vec();
    v.sort_unstable();
    v.dedup();
    let s = Staging {
        stamp,
        layer,
        experts: v,
        bytes,
        guarded,
    };
    STAGING.with(|c| *c.borrow_mut() = Some(s));
}

/// P60: パックを手放したことを登録する (`stamp` が一致するときだけ)。
pub fn clear_staging(stamp: u64) {
    STAGING.with(|c| {
        let mut b = c.borrow_mut();
        if b.as_ref().is_some_and(|s| s.stamp == stamp) {
            *b = None;
        }
    });
}

/// P60: このスレッドが VRAM に持っているパックの写し (テレメトリ・テスト用)。
pub fn staged() -> Option<Staging> {
    STAGING.with(|c| c.borrow().clone())
}

/// P60: 複数の情報源の鍵を `(層, expert)` 昇順・重複なしに畳む (純関数)。
pub fn union_keys(sources: &[&[ExpertKey]]) -> Vec<ExpertKey> {
    let mut out: Vec<ExpertKey> = sources
        .iter()
        .flat_map(|s| s.iter().copied())
        .collect();
    out.sort_unstable_by_key(|k| (k.layer, k.expert));
    out.dedup();
    out
}

/// LRU 側の鍵 (cuda 無し・未初期化なら空)。
fn lru_keys() -> Vec<ExpertKey> {
    #[cfg(feature = "cuda")]
    {
        gpu::resident_keys()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Vec::new()
    }
}

/// P60: いま VRAM に載っている expert の鍵 `(層, expert)` 昇順・重複なし。
///
/// 情報源は「decode の LRU」+「prefill のパック済み staging」の和集合。
/// どちらも空なら空。ロックは LRU の写しを作るときだけ取る (この関数の中で
/// ソートするのは写しの後)。
pub fn resident_keys() -> Vec<ExpertKey> {
    let lru = lru_keys();
    let mut staged_keys: Vec<ExpertKey> = Vec::new();
    if let Some(s) = staged() {
        staged_keys.reserve(s.experts.len());
        for &expert in &s.experts {
            staged_keys.push(ExpertKey {
                layer: s.layer,
                expert,
            });
        }
    }
    union_keys(&[&lru, &staged_keys])
}

/// P54: いま VRAM に載っている expert の層別一覧 `(層, 昇順の expert index 列)`。
///
/// 層番号の昇順で返す。**載っていない層は含めない** (呼び出し側は
/// 「送られてこない層 = 変化なし」として扱う)。VRAM 経路が無効/未初期化で
/// staging も無ければ空。
///
/// 走査は [`resident_keys`] 1 回。LRU のロックは写しを作るときだけ取る。
pub fn resident_by_layer() -> Vec<(u16, Vec<u16>)> {
    let mut out: Vec<(u16, Vec<u16>)> = Vec::new();
    for k in resident_keys() {
        match out.last_mut() {
            Some((layer, v)) if *layer == k.layer => v.push(k.expert),
            _ => out.push((k.layer, vec![k.expert])),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GPU 側 (feature = "cuda" のみ)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
pub use gpu::{
    acquire, acquire_deferred, acquire_host, acquire_soft, cache_usage, check_enabled, evictions,
    fallback_breakdown, fallbacks, hot_stats, init, keys, lookup, lookup_many, lookup_many_into,
    note_check, peek_many, policy, policy_line, policy_stats, prefill_phase_guard, resident_count,
    take_alloc_error, take_check, touch_many, touch_many_count, Acquired, CheckAcc, ExpertDev,
    ExpertShape, PrefillPhaseGuard,
};

/// task 794: CUDA 無しのビルドには VRAM の expert キャッシュが無い (方針は `None`)。
#[cfg(not(feature = "cuda"))]
pub fn policy() -> Option<CachePolicy> {
    None
}

/// task 794: CUDA 無しのビルドには VRAM の expert キャッシュが無い。
#[cfg(not(feature = "cuda"))]
pub fn policy_stats() -> Option<(CachePolicy, u64, u64)> {
    None
}

/// task 794: CUDA 無しのビルドには VRAM の expert キャッシュが無い (行を出さない)。
#[cfg(not(feature = "cuda"))]
pub fn policy_line() -> Option<String> {
    None
}

/// task 3772: CUDA 無しのビルドには VRAM に載った expert が無い。
#[cfg(not(feature = "cuda"))]
pub fn resident_count() -> usize {
    0
}

/// task 3772: CUDA 無しのビルドには追い出しも無い。
#[cfg(not(feature = "cuda"))]
pub fn evictions() -> u64 {
    0
}

/// task 4420: CUDA 無しのビルドには hot の印も無い。
#[cfg(not(feature = "cuda"))]
pub fn hot_stats() -> (usize, u64, u64) {
    (0, 0, 0)
}

/// task 4420: CUDA 無しのビルドでは prefill の入口/出口の印だけを動かす。
///
/// hot の印は VRAM キャッシュ (cuda) の中にしか無いので、ここでは
/// [`IN_PREFILL_PHASE`] の増減だけを行う (テストと CPU 経路の一貫性のため)。
#[cfg(not(feature = "cuda"))]
pub struct PrefillPhaseGuard {
    was: bool,
}

#[cfg(not(feature = "cuda"))]
impl Drop for PrefillPhaseGuard {
    fn drop(&mut self) {
        if !self.was {
            IN_PREFILL_PHASE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// task 4420: prefill の入口で取るガード (Drop で出口)。
#[cfg(not(feature = "cuda"))]
pub fn prefill_phase_guard() -> PrefillPhaseGuard {
    let was = IN_PREFILL_PHASE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) > 0;
    PrefillPhaseGuard { was }
}

/// CUDA 無しのビルドには VRAM の expert キャッシュが無い (使用量は `None`)。
#[cfg(not(feature = "cuda"))]
pub fn cache_usage() -> Option<(usize, usize)> {
    None
}

/// CUDA 無しのビルドには VRAM の expert キャッシュが無い (載っている鍵は空)。
#[cfg(not(feature = "cuda"))]
pub fn keys() -> Vec<ExpertKey> {
    Vec::new()
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use anyhow::{bail, Result};

    use crate::cuda::DevBuffer;
    use crate::kquant::GgmlType;
    use crate::model::expert_cache::{ExpertKey, ExpertMatrix};

    /// 1 行列ぶんの形。載っているバッファの再利用時に突き合わせる
    /// (同じ鍵に別の形が来たらエラー。黙って別の重みで計算しない)。
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ExpertShape {
        pub ty: GgmlType,
        pub k: usize,
        pub n: usize,
    }

    impl ExpertShape {
        /// 1 expert ぶんのバイト数。
        pub fn bytes(&self) -> Result<usize> {
            let rb = crate::model::moe_expert::row_bytes(self.ty, self.k)?;
            rb.checked_mul(self.n).ok_or_else(|| {
                anyhow::anyhow!(
                    "expert のバイト数が usize を溢れる (k={}, n={}, ty={:?})",
                    self.k,
                    self.n,
                    self.ty
                )
            })
        }
    }

    /// expert 1 本ぶん (gate / up / down の 3 行列) の置き場所。
    ///
    /// task 152: slab 経路では 1 本の大きな確保 (チャンク) から切り出した
    /// **スロット**に入る。スロットを drop しても `cuMemFree` は呼ばず、空きリストへ
    /// 返すだけ (断片化が戻らない)。
    pub enum ExpertBufs {
        /// 従来の per-expert 確保 (3 本)。
        Direct([DevBuffer; 3]),
        /// slab のスロット。`offs` はスロット先頭からの 3 行列のオフセット。
        Slab {
            slot: crate::model::expert_slab::SlabSlot<DevBuffer>,
            offs: [usize; 3],
        },
    }

    /// expert 1 本ぶん (gate / up / down の 3 行列) のデバイス上の実体。
    pub struct ExpertDev {
        /// task 834: 非同期 H2D の完了待ち (**先頭に置く**)。
        ///
        /// 構造体のフィールドは宣言順に drop されるので、`bufs` の VRAM を
        /// `cuMemFree` で返す前に、このフィールドの `Drop` が DMA の完了を
        /// ホストで待つ。順序を入れ替えると転送中の領域を解放する
        /// (`unsafe` な use-after-free)。テスト
        /// `cuda::h2d::tests::pending_drops_before_buffers` がこの順序を見ている。
        pending: Option<crate::cuda::h2d::H2dPending>,
        bufs: ExpertBufs,
        shapes: [ExpertShape; 3],
        /// 3 行列の合計バイト数 (LRU の会計に使う)。
        bytes: usize,
    }

    /// task 834: 積んだが `ExpertDev` に渡していない非同期 H2D。
    ///
    /// スコープを抜けるときにホストで待つ (確保に失敗して VRAM を返す経路で、
    /// 転送中の領域を解放しないため)。`take` したら `ExpertDev` 側が持つ。
    #[derive(Default)]
    struct PendingH2d(Option<u64>);

    impl PendingH2d {
        /// 新しいイベントだけを覚える (行列ごとに呼ぶので、最後の 1 本でよい:
        /// 3 本は同じコピーストリームへ順に積まれるので、最後の完了が前を含む)。
        fn set(&mut self, ev: Option<u64>) {
            if ev.is_some() {
                self.0 = ev;
            }
        }

        fn take(&mut self) -> Option<u64> {
            self.0.take()
        }
    }

    impl Drop for PendingH2d {
        fn drop(&mut self) {
            if let Some(ev) = self.0.take() {
                crate::cuda::h2d::sync(ev);
            }
        }
    }

    impl ExpertBufs {
        /// task 248: slab のスロットなら `(チャンク id, チャンク 1 本のバイト数)`。
        ///
        /// per-expert 確保 (`Direct`) はチャンクを持たないので `None`。
        pub fn chunk_info(&self) -> Option<(usize, usize)> {
            match self {
                ExpertBufs::Slab { slot, .. } => Some((slot.chunk_id(), slot.chunk_bytes())),
                ExpertBufs::Direct(_) => None,
            }
        }

        /// task 256: slab のスロットなら `(チャンク id, 先頭アドレス, バイト数)`。
        ///
        /// 「アドレスが連続するチャンクの窓」を選ぶために、先頭アドレスが要る
        /// (`cuMemAlloc` は連続した空きしか返せないので、飛び飛びに空けても
        /// 大きな確保は通らない)。
        pub fn chunk_span(&self) -> Option<(usize, usize, usize)> {
            match self {
                ExpertBufs::Slab { slot, .. } => Some((
                    slot.chunk_id(),
                    slot.handle().ptr() as usize,
                    slot.chunk_bytes(),
                )),
                ExpertBufs::Direct(_) => None,
            }
        }
    }

    impl ExpertDev {
        /// task 834: 実体を作る。`ev` は非同期 H2D を積んだときの完了イベント。
        fn new_dev(bufs: ExpertBufs, shapes: [ExpertShape; 3], bytes: usize, ev: Option<u64>) -> Self {
            Self {
                pending: ev.map(crate::cuda::h2d::H2dPending::new),
                bufs,
                shapes,
                bytes,
            }
        }

        /// task 834: この expert のデバイス領域を読む前に呼ぶ (冪等)。
        ///
        /// 非同期 H2D を積んでいなければ何もしない (分岐 1 回)。
        /// `ptr` / `gemv` の入口で呼ぶので、表を組む経路 (`ptr`) も
        /// 1 本ずつ回す経路 (`gemv`) も必ず待ちが入る。
        pub fn wait_ready(&self) {
            if let Some(p) = &self.pending {
                p.wait_for_compute();
            }
        }

        pub fn bytes(&self) -> usize {
            self.bytes
        }

        /// task 248: slab のスロットなら `(チャンク id, チャンク 1 本のバイト数)`。
        pub fn chunk_info(&self) -> Option<(usize, usize)> {
            self.bufs.chunk_info()
        }

        /// task 256: slab のスロットなら `(チャンク id, 先頭アドレス, バイト数)`。
        pub fn chunk_span(&self) -> Option<(usize, usize, usize)> {
            self.bufs.chunk_span()
        }

        pub fn shapes(&self) -> [ExpertShape; 3] {
            self.shapes
        }

        /// 行列 `m` の重みのデバイスアドレス (P43: 層一括 GEMV のポインタ表に載せる)。
        ///
        /// 呼び出し側は**計算が終わるまで `Arc<ExpertDev>` を保持する**こと
        /// (保持している間は追い出されても実体が残る)。
        pub fn ptr(&self, m: ExpertMatrix) -> u64 {
            // task 834: 非同期 H2D の完了を計算ストリームへ並べる (冪等)。
            self.wait_ready();
            let i = m.index();
            match &self.bufs {
                ExpertBufs::Direct(b) => b[i].ptr(),
                ExpertBufs::Slab { slot, offs } => {
                    slot.handle().ptr() + (slot.offset() + offs[i]) as u64
                }
            }
        }

        /// 行列 `m` の非所有ビュー (カーネルへ渡す `&DevBuffer`)。
        fn view(&self, m: ExpertMatrix) -> Result<DevBuffer> {
            let i = m.index();
            Ok(match &self.bufs {
                ExpertBufs::Direct(b) => b[i].alias(),
                ExpertBufs::Slab { slot, offs } => {
                    slot.handle().view_at(slot.offset() + offs[i], self.shapes[i].bytes()?)
                }
            })
        }

        /// 行列 `m` の GEMV。`x` は行列の入力長、`out` は出力長でなければならない
        /// (検査は `cuda::moe_gemv_dev_buf` が行う)。
        ///
        /// 載せる前に [`crate::cuda::CudaCtx::moe_gemv_dev_ready`] を通しているので、
        /// ここで `false` が返るのは「載せた後にコンテキストが変わった」場合だけ。
        /// 途中で CPU に混ざると 1 expert の計算が 2 経路に割れるので、**エラー**にする。
        pub fn gemv(&self, m: ExpertMatrix, x: &[f32], out: &mut [f32]) -> Result<()> {
            // task 834: 非同期 H2D の完了を計算ストリームへ並べる (冪等)。
            self.wait_ready();
            let i = m.index();
            let s = self.shapes[i];
            let view = self.view(m)?;
            if !crate::cuda::CudaCtx::moe_gemv_dev_buf(s.ty, &view, x, s.k, s.n, out)? {
                bail!(
                    "expert GEMV: moe_gemv_dev が false を返した (matrix={}, ty={:?}, k={}, n={})",
                    m.name(),
                    s.ty,
                    s.k,
                    s.n
                );
            }
            Ok(())
        }
    }

    static CACHE: OnceLock<Mutex<VramLru<ExpertKey, Arc<ExpertDev>>>> = OnceLock::new();
    /// task 149: `DENNO_EXPERT_VRAM_MB` の生値 (バイト)。カード予算の計算元。
    static ENV_CAP: OnceLock<usize> = OnceLock::new();
    /// 全 evict 後も確保できなかった回数 (診断用)
    static FALLBACKS: AtomicU64 = AtomicU64::new(0);
    /// task 261: フォールバックの理由別カウンタ (type = カーネルが無い型 /
    /// budget = 予算に 1 本が入らない / alloc = 実メモリの確保に失敗)。
    /// 合計は [`FALLBACKS`] と一致する (どの経路で落ちたかを切り分けるため)。
    static FB_TYPE: AtomicU64 = AtomicU64::new(0);
    static FB_BUDGET: AtomicU64 = AtomicU64::new(0);
    static FB_ALLOC: AtomicU64 = AtomicU64::new(0);
    /// task 794: 頻度ゲートで載せなかった回数 (FB_BUDGET とは別。予算では無く
    /// 「載せる価値が無い」で落ちたぶん)。
    static FB_ADMISSION: AtomicU64 = AtomicU64::new(0);
    /// 1 本が上限より大きいことを 1 回だけ言うためのラッチ
    static OVERSIZE_LOGGED: AtomicBool = AtomicBool::new(false);
    /// task 152: slab のチャンク確保に失敗したことを 1 回だけ言うためのラッチ
    static SLAB_FAIL_LOGGED: AtomicBool = AtomicBool::new(false);
    /// 確保失敗で VRAM 経路を諦めた (プロセス寿命)
    static ALLOC_DEAD: AtomicBool = AtomicBool::new(false);
    /// task 149: 連続で確保に失敗した回数。`ALLOC_FAIL_LATCH` 回で初めて
    /// `ALLOC_DEAD` を立てる (1 回の失敗で decode 全体を CPU に落とさない)。
    static ALLOC_FAIL_STREAK: AtomicU64 = AtomicU64::new(0);
    /// task 149: 諦めるまでの連続失敗回数。
    const ALLOC_FAIL_LATCH: u64 = 64;
    /// 直近の確保失敗の理由 (診断用。1 回 take したら消える)
    static LAST_ALLOC_ERR: Mutex<Option<String>> = Mutex::new(None);

    /// 直前の確保失敗の理由を取り出す (`acquire_soft` の停止理由を 1 行に出すため)。
    pub fn take_alloc_error() -> Option<String> {
        LAST_ALLOC_ERR.lock().ok()?.take()
    }

    /// 載っている expert の LRU 順を「渡した順に新しい」へ並べ直す (H2D しない)。
    ///
    /// task 146: 事前ロードの最後に、回数の少ない順で呼んで「一番よく使う expert が
    /// 一番追い出されにくい」状態にする。未初期化・ロック破損なら何もしない。
    pub fn touch_many(keys: &[ExpertKey]) {
        let _ = touch_many_count(keys);
    }

    /// [`touch_many`] と同じで、載っていて触れた本数を返す (task 246 の診断用)。
    pub fn touch_many_count(keys: &[ExpertKey]) -> usize {
        let Some(c) = CACHE.get() else {
            return 0;
        };
        match c.lock() {
            Ok(mut g) => g.touch_many_count(keys),
            Err(_) => 0,
        }
    }

    /// 上限 `cap_bytes` で LRU を作る (プロセスで 1 回)。2 回目以降は無視する。
    ///
    /// task 794: 載せ替え方は `DENNO_EXPERT_CACHE_POLICY` で決める
    /// (既定 `tinylfu`、`lru` で従来に切り戻し)。
    pub fn init(cap_bytes: usize) {
        let _ = ENV_CAP.set(cap_bytes);
        // task 149: 起動時点の実効上限 (カード実容量 - 余裕 - 他の常駐) で作る。
        // 以後も確保のたびに引き直す (`DENNO_VRAM_BUDGET_CARD=0` なら env のまま)。
        let policy = crate::model::cache_policy::policy_from_env();
        if policy != CachePolicy::Lru {
            // 発火の証拠を 1 行残す (緑 = 有効とは限らないため)。
            eprintln!(
                "[exp-vram] 載せ替え = {} (task 794 の頻度ゲート)",
                policy.as_str()
            );
        }
        // task 3867: 犠牲者の抽選本数 (`DENNO_DEC_LRU_SAMPLE`、既定 64 = 抽選)。
        let sample = crate::model::cache_policy::victim_sample();
        if sample > 0 {
            eprintln!(
                "[exp-vram] 犠牲者の抽選 = {sample} 本 ({})",
                crate::model::cache_policy::VICTIM_SAMPLE_ENV
            );
        }
        let _ = CACHE.set(Mutex::new(
            VramLru::with_policy_sample(
                super::effective_expert_cap(cap_bytes),
                policy,
                sample,
            )
            .with_dec_protect(super::dec_exp_hit2_on()),
        ));
        // task 4420: 発火の証拠を 1 行 (既定 off なので普段は出ない)。
        if super::dec_exp_hit2_on() {
            eprintln!(
                "[exp-vram] decode-hot 保護 = on ({})",
                super::DEC_EXP_HIT2_ENV
            );
        }
    }

    /// task 794: いまの載せ替え方針 (未初期化なら `None`)。
    pub fn policy() -> Option<CachePolicy> {
        let g = CACHE.get()?.lock().ok()?;
        Some(g.policy())
    }

    /// task 794: `(方針, 頻度ゲートで載せなかった回数, sketch の半減回数)` の診断値。
    pub fn policy_stats() -> Option<(CachePolicy, u64, u64)> {
        let g = CACHE.get()?.lock().ok()?;
        Some((
            g.policy(),
            g.stats().admission_rejects,
            g.freq_sketch().halvings(),
        ))
    }

    /// task 794: リクエスト終端に出す 1 行 (載せ替えが `lru` なら出さない)。
    ///
    /// 数はプロセス積算。行が出ること = 頻度ゲートが有効、`adm_rej` の増加 =
    /// 実際に「載せない」判断が起きた回数。
    pub fn policy_line() -> Option<String> {
        let g = CACHE.get()?.lock().ok()?;
        let policy = g.policy();
        if policy == CachePolicy::Lru {
            return None;
        }
        Some(format!(
            "[exp-vram] policy={} adm_rej={} age_halvings={} sketch_kib={}",
            policy.as_str(),
            g.stats().admission_rejects,
            g.freq_sketch().halvings(),
            g.freq_sketch().bytes() >> 10
        ))
    }

    /// `DENNO_EXPERT_VRAM_MB` の生値 (バイト)。実効上限の計算に使う。
    fn env_cap() -> usize {
        ENV_CAP.get().copied().unwrap_or(0)
    }

    /// task 149: LRU の上限をカードの実情へ合わせ直す。
    ///
    /// task 854: 動的予算 (`DENNO_EXPERT_VRAM_DYNAMIC`) が適用済みなら、
    /// そちらの上限も被せる (off / 未適用なら `DYN_CAP` が 0 なので従来と同じ)。
    fn refresh_cap(g: &mut VramLru<ExpertKey, Arc<ExpertDev>>) {
        let base = super::effective_expert_cap(env_cap());
        g.set_cap(super::dynamic_clamp_cap(base));
    }

    /// task 854: 動的予算の新しい上限を LRU へ反映する。
    ///
    /// 上限を下げたときは、`used + pinned <= cap` に収まるまで冷たい expert を
    /// 追い出し、空になった slab のチャンクも解放する (VRAM を KV に明け渡す)。
    /// 追い出した `ExpertDev` は使用中の参照が drop されるまで生きるので、
    /// **use-after-free はしない** (このモジュールの既存の契約と同じ)。
    ///
    /// 戻り値は `(実際に適用した上限, 解放バイト, 追い出した本数)`。
    pub fn apply_dynamic_cap(target: usize) -> (usize, usize, usize) {
        let Some(c) = CACHE.get() else {
            return (target, 0, 0);
        };
        let Ok(mut g) = c.lock() else {
            return (target, 0, 0);
        };
        // カード予算 (`DENNO_VRAM_BUDGET_CARD`) が既に下げていれば、そちらを守る。
        let cap = target.min(super::effective_expert_cap(env_cap()));
        g.set_cap(cap);
        let evicted = g.trim_to_cap();
        let freed: usize = evicted.iter().map(|(_, v)| v.bytes()).sum();
        let n = evicted.len();
        drop(evicted); // DevBuffer / SlabSlot が落ちる
        let released = crate::model::expert_slab::release_empty(freed);
        (cap, freed.saturating_add(released), n)
    }

    /// task 149: 確保失敗時の最終手段 (LRU を古い順に追い出して `need` を空ける)。
    ///
    /// `try_lock` なので、expert の確保が LRU のロック保持中に走っている場合は
    /// 何もしない (呼び出し側 = [`acquire_opts`] が自分で追い出して再試行する)。
    pub fn emergency_free(need: usize) -> usize {
        emergency_free_keys(need).0
    }

    /// task 242: [`emergency_free`] の「追い出した鍵も返す」版。
    ///
    /// 戻り値は `(空けたバイト数, 追い出した鍵)`。鍵は**古い順** (LRU の先頭から)。
    /// 層優先 prefill は、作業域を空けるために追い出した expert を prefill の
    /// 終端で戻す (戻さないと次の decode のヒット率が 0.75 → 0.25 に落ちる)。
    pub fn emergency_free_keys(need: usize) -> (usize, Vec<ExpertKey>) {
        let Some(c) = CACHE.get() else {
            return (0, Vec::new());
        };
        let Ok(mut g) = c.try_lock() else {
            return (0, Vec::new());
        };
        let evicted = g.evict_until_free(need);
        let freed: usize = evicted.iter().map(|(_, v)| v.bytes()).sum();
        let keys: Vec<ExpertKey> = evicted.iter().map(|(k, _)| *k).collect();
        drop(evicted); // DevBuffer が落ちて VRAM が空く
        // task 152: slab ではスロットを返してもデバイスメモリは戻らない。空に
        // なったチャンクを落として**実メモリ**を返す (lab t152a の g24 は
        // これが無くて 14k で q4 attention が CPU に落ちた)。
        let released = crate::model::expert_slab::release_empty(need);
        (freed.saturating_add(released), keys)
    }

    /// task 256: 1 本の確保のために、**チャンクを丸ごと**空けて実メモリを返す。
    ///
    /// 選ぶのは「アドレスが連続するチャンクの窓」のうち一番冷たいもの
    /// ([`crate::model::expert_slab::plan_eviction`])。窓の expert を全員追い出して
    /// から空チャンクを解放する (slab はチャンクが空にならないと `cuMemFree`
    /// しない)。合計は不足分 + チャンク 1 本未満に収まる。
    ///
    /// `request` は**確保したいバイト数**。いまの空き (`cuMemGetInfo`) を引いた
    /// 不足分だけを空ける。戻り値に「要求・解放チャンク数・追い出した expert 数・
    /// 実際に解放できたバイト数」を入れる (呼び出し側が 1 行で記録する)。
    ///
    /// LRU のロックを持っているスレッド (expert のロード中) からは何もできない
    /// (`try_lock`)。その場合は 0 を返し、呼び出し側が CPU 経路へ落ちる。
    /// task 279: 追い出した鍵も返す (借りた作業域を返すときに expert を戻す)。
    pub fn emergency_free_chunks(request: usize) -> (EvictReport, Vec<ExpertKey>) {
        emergency_free_chunks_inner(request, false)
    }

    /// task 290: 確保が**既に失敗した**あとの版。空きが要求以上に見えても
    /// (断片化で落ちた) 冷たいチャンクを 1 本空けて実メモリを返す。
    pub fn emergency_free_chunks_forced(request: usize) -> (EvictReport, Vec<ExpertKey>) {
        emergency_free_chunks_inner(request, true)
    }

    fn emergency_free_chunks_inner(request: usize, force: bool) -> (EvictReport, Vec<ExpertKey>) {
        let mut rep = EvictReport {
            requested: request,
            ..EvictReport::default()
        };
        if request == 0 {
            return (rep, Vec::new());
        }
        let Some(c) = CACHE.get() else {
            return (rep, Vec::new());
        };
        let Ok(mut g) = c.try_lock() else {
            return (rep, Vec::new());
        };
        // 失敗直後なので、キャッシュ (64 MiB / 2 秒) ではなく実測を引く。
        let free = crate::cuda::dev_mem_mb()
            .map(|(f, _)| f.saturating_mul(1 << 20))
            .unwrap_or(0);
        // チャンクごとに (先頭アドレス, バイト数, 一番新しい最終使用, 鍵) を集める。
        let mut map: std::collections::HashMap<usize, (usize, usize, u64, Vec<ExpertKey>)> =
            std::collections::HashMap::new();
        for (k, s) in g.entries.iter() {
            let Some((id, addr, bytes)) = s.value.chunk_span() else {
                continue;
            };
            let e = map.entry(id).or_insert((addr, bytes, 0, Vec::new()));
            e.2 = e.2.max(s.last_use);
            e.3.push(*k);
        }
        if map.is_empty() {
            // slab に載っていない (per-expert 確保) なら、追い出しで実メモリが戻る。
            let deficit = if force {
                request.saturating_sub(free).max(1)
            } else {
                request.saturating_sub(free)
            };
            let evicted = g.evict_until_free(deficit);
            rep.experts = evicted.len();
            let keys: Vec<ExpertKey> = evicted.iter().map(|(k, _)| *k).collect();
            let freed: usize = evicted.iter().map(|(_, v)| v.bytes()).sum();
            drop(evicted);
            drop(g);
            let released = crate::model::expert_slab::release_empty(deficit);
            rep.released = freed.saturating_add(released);
            return (rep, keys);
        }
        let spans: Vec<crate::model::expert_slab::ChunkSpan> = map
            .iter()
            .map(|(id, (addr, bytes, last_use, _))| crate::model::expert_slab::ChunkSpan {
                id: *id,
                addr: *addr,
                bytes: *bytes,
                last_use: *last_use,
            })
            .collect();
        let plan = if force {
            crate::model::expert_slab::plan_eviction_forced(&spans, free, request)
        } else {
            crate::model::expert_slab::plan_eviction(&spans, free, request)
        };
        if plan.ids.is_empty() {
            return (rep, Vec::new());
        }
        let chunks_before = crate::model::expert_slab::chunk_count();
        let bytes_before = crate::model::expert_slab::stats().2;
        let mut evicted = Vec::new();
        let mut keys: Vec<ExpertKey> = Vec::new();
        for id in &plan.ids {
            if let Some((_, _, _, chunk_keys)) = map.remove(id) {
                for k in chunk_keys {
                    keys.push(k);
                    if let Some(v) = g.remove(&k) {
                        evicted.push(v);
                    }
                }
            }
        }
        rep.experts = evicted.len();
        drop(evicted); // SlabSlot が空きリストへ戻る
        drop(g); // LRU のロックを離してからチャンクを解放する
        let deficit = request.saturating_sub(free);
        let released = crate::model::expert_slab::release_empty(deficit);
        rep.released = released;
        rep.chunks = chunks_before.saturating_sub(crate::model::expert_slab::chunk_count());
        let bytes_after = crate::model::expert_slab::stats().2;
        if rep.released == 0 {
            rep.released = bytes_before.saturating_sub(bytes_after);
        }
        (rep, keys)
    }

    /// task 834: slab のスロットへ 3 行列を上げる。
    ///
    /// 非同期ゲート (`DENNO_EXPERT_H2D_ASYNC`) が立っていれば専用コピーストリームへ
    /// 積むだけで戻る。完了待ちは `ExpertDev::wait_ready` (読む直前) と
    /// `H2dPending` の `Drop` (VRAM を返す前) が担う。
    fn upload_slab_parts(
        h: &DevBuffer,
        base: usize,
        offs: [usize; 3],
        parts: [&[u8]; 3],
        src_pinned: bool,
        pend: &mut PendingH2d,
    ) -> anyhow::Result<()> {
        for (i, part) in parts.iter().enumerate() {
            let ev = h.upload_at_async(base + offs[i], part, src_pinned)?;
            pend.set(ev);
        }
        Ok(())
    }

    /// task 834: 3 本を別々に確保して上げる ([`alloc_three`] の非同期版)。
    ///
    /// ゲート off / 転送元が pinned のときは従来の [`alloc_three`] と同一経路。
    /// ゲート on のときは確保だけ先に済ませ、転送は [`DevBuffer::upload_at_async`]
    /// (pinned リング + 専用コピーストリーム) に任せる。
    fn alloc_three_maybe_async(
        pinned: bool,
        parts: [&[u8]; 3],
        src_pinned: bool,
        pend: &mut PendingH2d,
    ) -> anyhow::Result<[DevBuffer; 3]> {
        let biggest = parts.iter().map(|p| p.len()).max().unwrap_or(0);
        if !crate::model::h2d_ring::take_async(
            crate::model::h2d_ring::enabled(),
            src_pinned,
            biggest,
            crate::cuda::h2d::MAX_SLOT_BYTES,
        ) {
            return alloc_three(pinned, parts[0], parts[1], parts[2]);
        }
        let one = |b: &[u8]| DevBuffer::alloc_tagged(b.len().max(1), crate::mem_audit::TAG_EXPERTS);
        let bufs = [one(parts[0])?, one(parts[1])?, one(parts[2])?];
        for (b, part) in bufs.iter().zip(parts.iter()) {
            let ev = b.upload_at_async(0, part, false)?;
            pend.set(ev);
        }
        Ok(bufs)
    }

    /// task 149: expert 1 本 (gate/up/down) を**左から順に**確保する。
    ///
    /// 失敗した時点で先に確保したぶんはこの関数を抜けるときに drop され、
    /// VRAM が戻る (従来の closure 3 連と同じ順序・同じ後始末)。
    fn alloc_three(
        pinned: bool,
        gb: &[u8],
        ub: &[u8],
        db: &[u8],
    ) -> anyhow::Result<[DevBuffer; 3]> {
        let one = |b: &[u8]| -> anyhow::Result<DevBuffer> {
            if pinned {
                crate::cuda::from_slice_pinned(b)
            } else {
                DevBuffer::from_slice_tagged(b, crate::mem_audit::TAG_EXPERTS)
            }
        };
        let gate = one(gb)?;
        let up = one(ub)?;
        let down = one(db)?;
        Ok([gate, up, down])
    }

    /// task 290: LRU に載っている expert の実バイト数 (`try_lock`、取れなければ 0)。
    ///
    /// プールが「追い出して作れる余裕」の見積りに使う。ロック保持中 (expert の
    /// 確保中) に待つと prefill の入口で詰まるので、取れないときは 0 にする。
    pub fn resident_bytes() -> usize {
        let Some(c) = CACHE.get() else {
            return 0;
        };
        match c.try_lock() {
            Ok(g) => g.used_bytes(),
            Err(_) => 0,
        }
    }

    /// (使用中バイト, 上限バイト)。未初期化なら `None`。
    pub fn cache_usage() -> Option<(usize, usize)> {
        let c = CACHE.get()?;
        let g = c.lock().ok()?;
        Some((g.used_bytes(), g.cap_bytes()))
    }

    /// task 263: いま VRAM に載っている expert の鍵 (エンドポイントと再調整用)。
    /// 未初期化なら空。
    pub fn keys() -> Vec<ExpertKey> {
        let Some(c) = CACHE.get() else {
            return Vec::new();
        };
        let Ok(g) = c.lock() else {
            return Vec::new();
        };
        g.lru_keys()
    }

    /// task 3772: いま VRAM に載っている expert の本数 (確保しない)。未初期化なら 0。
    pub fn resident_count() -> usize {
        let Some(c) = CACHE.get() else {
            return 0;
        };
        match c.lock() {
            Ok(g) => g.len(),
            Err(_) => 0,
        }
    }

    /// task 3772: 追い出した expert の累計 (プロセス積算)。未初期化なら 0。
    pub fn evictions() -> u64 {
        let Some(c) = CACHE.get() else {
            return 0;
        };
        match c.lock() {
            Ok(g) => g.stats().evictions,
            Err(_) => 0,
        }
    }

    /// task 4420: decode-hot 保護の台帳 `(hot 本数, 付けた回数, hot しか居なかった回数)`。
    ///
    /// 1 リクエスト 1 回だけ呼ぶ (`[dec-hit]` の行)。未初期化なら 0。
    pub fn hot_stats() -> (usize, u64, u64) {
        let Some(c) = CACHE.get() else {
            return (0, 0, 0);
        };
        match c.lock() {
            Ok(g) => g.hot_stats(),
            Err(_) => (0, 0, 0),
        }
    }

    /// task 4420: prefill の入口で取るガード (Drop で出口)。
    ///
    /// 最外の入口で hot の印を全消しする (守る集合を「直前の decode が触った
    /// 集合」に限る)。`DENNO_DEC_EXP_HIT2` が off でも増減だけは行う
    /// (atomic 2 回/prefill で、判定は [`super::in_prefill_phase`])。
    pub struct PrefillPhaseGuard {
        was: bool,
    }

    impl Drop for PrefillPhaseGuard {
        fn drop(&mut self) {
            if !self.was {
                super::IN_PREFILL_PHASE.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// task 4420: prefill の入口で取るガードを作る。
    pub fn prefill_phase_guard() -> PrefillPhaseGuard {
        let was = super::IN_PREFILL_PHASE.fetch_add(1, Ordering::Relaxed) > 0;
        if !was {
            if let Some(c) = CACHE.get() {
                if let Ok(mut g) = c.lock() {
                    g.clear_dec_hot();
                }
            }
        }
        PrefillPhaseGuard { was }
    }

    /// (LRU 使用中バイト, 外部予約バイト, 上限バイト)。未初期化なら `None`。
    ///
    /// task 149: 上限は「env の値」ではなく**いまの実効上限**を返す
    /// (カード予算が有効なら、他の常駐が増えた分だけ小さくなる)。
    pub fn budget_usage() -> Option<(usize, usize, usize)> {
        let c = CACHE.get()?;
        let g = c.lock().ok()?;
        Some((
            g.used_bytes(),
            g.pinned_bytes(),
            super::dynamic_clamp_cap(super::effective_expert_cap(env_cap())),
        ))
    }

    /// P60: 予算が初期化されているか (= [`reserve_external`] が会計に載るか)。
    pub fn accounting_active() -> bool {
        CACHE.get().is_some()
    }

    /// P54: いま載っている expert の鍵を `(層, expert)` 昇順で返す。
    ///
    /// 未初期化・ロック破損なら空 (テレメトリなので落とさない)。
    pub fn resident_keys() -> Vec<ExpertKey> {
        let Some(c) = CACHE.get() else {
            return Vec::new();
        };
        let Ok(g) = c.lock() else {
            return Vec::new();
        };
        let mut keys = g.lru_keys();
        keys.sort_unstable_by_key(|k| (k.layer, k.expert));
        keys
    }

    /// P43: LRU 管理外の常駐 (prefill のパック済み重み) を予算から借りる。
    ///
    /// - 予算が未初期化 (`DENNO_EXPERT_VRAM_MB` = 0) → 会計なしの予約
    ///   (`is_guarded() == false`)。既定の挙動を変えない。
    /// - 予算が埋まっていて LRU を全部追い出しても入らない → `None` (CPU へ)。
    /// - `ALLOC_DEAD` (確保失敗で CPU 固定) の間は `None`。
    pub fn reserve_external(bytes: usize) -> Option<ExternalReserve> {
        let Some(cache) = CACHE.get() else {
            return Some(ExternalReserve {
                bytes,
                guarded: false,
            });
        };
        if ALLOC_DEAD.load(Ordering::Relaxed) {
            return None;
        }
        let mut g = match cache.lock() {
            Ok(g) => g,
            // ロックが壊れている = 実装の誤り。会計を諦めて素通しする
            // (ここで落とすと prefill が丸ごと CPU になる)。
            Err(_) => {
                return Some(ExternalReserve {
                    bytes,
                    guarded: false,
                })
            }
        };
        // task 149: 予約の前に上限をカードの実情へ合わせる (他の常駐が増えていれば
        // その分だけ expert が譲る)。
        refresh_cap(&mut g);
        let evicted = g.reserve_pinned(bytes).ok()?;
        drop(evicted); // ここで DevBuffer が落ちて VRAM が空く
        Some(ExternalReserve {
            bytes,
            guarded: true,
        })
    }

    /// P43: 外部予約を予算へ返す (`ExternalReserve::drop` から)。
    pub fn release_pinned(bytes: usize) {
        let Some(cache) = CACHE.get() else {
            return;
        };
        if let Ok(mut g) = cache.lock() {
            g.release_pinned(bytes);
        }
    }

    /// 上限超過・未対応・確保失敗で CPU へ落ちた回数 (診断用)。
    pub fn fallbacks() -> u64 {
        FALLBACKS.load(Ordering::Relaxed)
    }

    /// task 261: フォールバックの内訳 `(合計, 型, 予算, 確保失敗)`。
    ///
    /// 「GPU に載らなかった理由」を 1 行で出すためのもの。合計は
    /// [`fallbacks`] と同じで、内訳の和が合計と一致する。
    pub fn fallback_breakdown() -> (u64, u64, u64, u64) {
        (
            FALLBACKS.load(Ordering::Relaxed),
            FB_TYPE.load(Ordering::Relaxed),
            FB_BUDGET.load(Ordering::Relaxed),
            FB_ALLOC.load(Ordering::Relaxed),
        )
    }

    /// task 144: **載っているときだけ** expert を返す (ミスで H2D しない)。
    ///
    /// 層一括の IQ 経路は「ヒットした expert だけ GPU、ミスは CPU」で回すので、
    /// ミスのときに 2 MB を同期で上げる [`acquire`] とは別の入口が要る。
    /// 形が登録済みと違えばエラー (黙って別の重みで計算しない)。
    pub fn lookup(key: ExpertKey, shapes: [ExpertShape; 3]) -> Result<Option<Arc<ExpertDev>>> {
        let Some(cache) = CACHE.get() else {
            return Ok(None);
        };
        let mut g = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("expert VRAM LRU のロックが poisoned"))?;
        let Some(dev) = g.get_mut(&key) else {
            return Ok(None);
        };
        if dev.shapes != shapes {
            bail!(
                "expert VRAM: 同じ鍵 {:?} に別の形が来た (登録済み {:?} / 今回 {:?})",
                key,
                dev.shapes,
                shapes
            );
        }
        Ok(Some(Arc::clone(dev)))
    }

    /// [`lookup`] の複数版 (task 148)。ロックを 1 回だけ取り、prefill の 1 層ぶん
    /// (数百本) の参照をまとめて引く。
    ///
    /// 載っている expert は LRU の先頭へ移す (prefill でも「最近使った」を保つ)。
    /// 形が登録済みと違う鍵があれば [`lookup`] と同じくエラー。
    /// task 3867: ロック待ちを積み、参照ループの開始時刻を返す (計測 off なら `None`)。
    fn note_lk_wait(t_lk: Option<std::time::Instant>) -> Option<std::time::Instant> {
        let t_loop = crate::model::seg_prof::stamp();
        if let (Some(a), Some(b)) = (t_lk, t_loop) {
            crate::model::seg_prof::add_ns(
                crate::model::seg_prof::PH_LKWAIT,
                b.saturating_duration_since(a).as_nanos() as u64,
            );
        }
        t_loop
    }

    /// task 3867: 参照ループ 1 回ぶんの時間を積む。
    fn note_lk_loop(t_loop: Option<std::time::Instant>) {
        if let Some(t) = t_loop {
            crate::model::seg_prof::add_ns(
                crate::model::seg_prof::PH_LKLOOP,
                t.elapsed().as_nanos() as u64,
            );
        }
    }

    pub fn lookup_many(
        keys: &[ExpertKey],
        shapes: [ExpertShape; 3],
    ) -> Result<Vec<Option<Arc<ExpertDev>>>> {
        let Some(cache) = CACHE.get() else {
            return Ok(vec![None; keys.len()]);
        };
        // task 3867: 15 us/層の内訳を「ロック待ち」と「参照ループ」に分ける。
        let t_lk = crate::model::seg_prof::stamp();
        let mut g = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("expert VRAM LRU のロックが poisoned"))?;
        let t_loop = note_lk_wait(t_lk);
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(dev) = g.get_mut(key) else {
                out.push(None);
                continue;
            };
            if dev.shapes != shapes {
                bail!(
                    "expert VRAM: 同じ鍵 {:?} に別の形が来た (登録済み {:?} / 今回 {:?})",
                    key,
                    dev.shapes,
                    shapes
                );
            }
            out.push(Some(Arc::clone(dev)));
        }
        note_lk_loop(t_loop);
        Ok(out)
    }

    /// [`lookup_many`] の**器を渡す**版 (task 3570)。decode は 1 層 1 回これを
    /// 呼ぶので、戻り `Vec` の確保と解放を層ごとにしない。中身は `lookup_many`
    /// と 1 対 1 (同じ順に `get_mut` して同じ `Arc` を積む)。
    pub fn lookup_many_into(
        keys: &[ExpertKey],
        shapes: [ExpertShape; 3],
        out: &mut Vec<Option<Arc<ExpertDev>>>,
    ) -> Result<()> {
        out.clear();
        let Some(cache) = CACHE.get() else {
            out.resize(keys.len(), None);
            return Ok(());
        };
        // task 3867: ロック待ちと参照ループを分けて積む (lookup_many と同じ)。
        let t_lk = crate::model::seg_prof::stamp();
        let mut g = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("expert VRAM LRU のロックが poisoned"))?;
        let t_loop = note_lk_wait(t_lk);
        out.reserve(keys.len());
        for key in keys {
            let Some(dev) = g.get_mut(key) else {
                out.push(None);
                continue;
            };
            if dev.shapes != shapes {
                bail!(
                    "expert VRAM: 同じ鍵 {:?} に別の形が来た (登録済み {:?} / 今回 {:?})",
                    key,
                    dev.shapes,
                    shapes
                );
            }
            out.push(Some(Arc::clone(dev)));
        }
        note_lk_loop(t_loop);
        Ok(())
    }

    /// [`lookup_many`] の**触らない**版 (task 148)。prefill が見るだけで
    /// LRU の順序を変えないための経路。形が違う鍵はエラー。
    pub fn peek_many(
        keys: &[ExpertKey],
        shapes: [ExpertShape; 3],
    ) -> Result<Vec<Option<Arc<ExpertDev>>>> {
        let Some(cache) = CACHE.get() else {
            return Ok(vec![None; keys.len()]);
        };
        let g = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("expert VRAM LRU のロックが poisoned"))?;
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(dev) = g.peek(key) else {
                out.push(None);
                continue;
            };
            if dev.shapes != shapes {
                bail!(
                    "expert VRAM: 同じ鍵 {:?} に別の形が来た (登録済み {:?} / 今回 {:?})",
                    key,
                    dev.shapes,
                    shapes
                );
            }
            out.push(Some(Arc::clone(dev)));
        }
        Ok(out)
    }

    /// [`acquire`] の結果。`hit` は「すでに VRAM に載っていたか」(P45 のゲートが
    /// ヒット率として数える)。
    pub struct Acquired {
        pub dev: Arc<ExpertDev>,
        pub hit: bool,
    }

    /// expert 1 本を VRAM から取る。無ければ `load` でバイト列を取って載せる。
    ///
    /// 戻り値:
    /// - `Ok(Some(a))` — GPU で回すこと。`a.dev` は計算中ずっと保持してよい
    ///   (追い出されても drop まで生きている)。`a.hit` は載っていたかどうか。
    /// - `Ok(None)` — この expert は GPU で回せない。呼び出し側は CPU へ。
    /// - `Err` — 同じ鍵に別の形が来た / ロックが壊れた (実装の誤り)。
    ///
    /// `load` は**ミスのときだけ**呼ばれる (ヒットで mmap を触らない)。
    pub fn acquire<'a, F>(
        key: ExpertKey,
        shapes: [ExpertShape; 3],
        load: F,
    ) -> Result<Option<Acquired>>
    where
        F: FnOnce() -> Result<[&'a [u8]; 3]>,
    {
        acquire_opts(key, shapes, load, true)
    }

    /// task 260: バイト列が **すでに pinned** (ホスト RAM tier の区間) のときの
    /// [`acquire`]。bounce コピーを挟まず、そのまま DMA する。
    ///
    /// `src_pinned` が嘘でも壊れない (pageable からの `cuMemcpyHtoD` は合法。
    /// driver が内部で staging するだけ = 従来と同じ速さ)。
    pub fn acquire_host<'a, F>(
        key: ExpertKey,
        shapes: [ExpertShape; 3],
        load: F,
        src_pinned: bool,
    ) -> Result<Option<Acquired>>
    where
        F: FnOnce() -> Result<[&'a [u8]; 3]>,
    {
        acquire_opts_p(key, shapes, load, true, src_pinned)
    }

    /// 1 本を VRAM へ上げる (事前ロード用)。`acquire_opts` の非ラッチ版。
    pub fn acquire_soft<'a, F>(
        key: ExpertKey,
        shapes: [ExpertShape; 3],
        load: F,
    ) -> Result<Option<Acquired>>
    where
        F: FnOnce() -> Result<[&'a [u8]; 3]>,
    {
        acquire_opts(key, shapes, load, false)
    }

    /// [`acquire`] の本体。`latch_on_fail == false` では、確保に失敗しても
    /// `ALLOC_DEAD` (プロセス寿命の CPU 固定) を立てない。
    ///
    /// task 146: 起動時の事前ロードはこれを使う。事前ロードの 1 回の失敗で
    /// decode 全体が CPU に落ちるのは、起動順の事故 (context が current でない、
    /// 一時的な断片化) に対して代償が大きすぎる。
    pub fn acquire_opts<'a, F>(
        key: ExpertKey,
        shapes: [ExpertShape; 3],
        load: F,
        latch_on_fail: bool,
    ) -> Result<Option<Acquired>>
    where
        F: FnOnce() -> Result<[&'a [u8]; 3]>,
    {
        acquire_opts_p(key, shapes, load, latch_on_fail, false)
    }

    /// [`acquire_opts`] の本体 (+ task 260 の転送元 pinned 指定)。
    fn acquire_opts_p<'a, F>(
        key: ExpertKey,
        shapes: [ExpertShape; 3],
        load: F,
        latch_on_fail: bool,
        src_pinned: bool,
    ) -> Result<Option<Acquired>>
    where
        F: FnOnce() -> Result<[&'a [u8]; 3]>,
    {
        if ALLOC_DEAD.load(Ordering::Relaxed) {
            // task 261: プロセス寿命のラッチ。静かに全部 CPU へ落ちるので 1 回だけ出す。
            static DEAD_LOGGED: AtomicBool = AtomicBool::new(false);
            if !DEAD_LOGGED.swap(true, Ordering::Relaxed) {
                eprintln!("[exp-vram] ALLOC_DEAD: 以後すべて CPU 経路 (確保失敗のラッチ)");
            }
            return Ok(None);
        }
        let Some(cache) = CACHE.get() else {
            static NOCACHE_LOGGED: AtomicBool = AtomicBool::new(false);
            if !NOCACHE_LOGGED.swap(true, Ordering::Relaxed) {
                eprintln!("[exp-vram] CACHE 未初期化: すべて CPU 経路");
            }
            return Ok(None);
        };
        let mut g = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("expert VRAM LRU のロックが poisoned"))?;

        if let Some(dev) = g.get_mut(&key) {
            if dev.shapes != shapes {
                bail!(
                    "expert VRAM: 同じ鍵 {:?} に別の形が来た (登録済み {:?} / 今回 {:?})",
                    key,
                    dev.shapes,
                    shapes
                );
            }
            return Ok(Some(Acquired {
                dev: Arc::clone(dev),
                hit: true,
            }));
        }

        // 載せる前に「型・カーネルが対応しているか」を確かめる。載せてから
        // `false` で落ちると VRAM が無駄に埋まる。
        //
        // task 144: 旧来の 4 型 (Q8_0 / Q5_1 / Q4_K / Q5_K) に加えて、IQ 系の
        // 6 型 (IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_0) も
        // `kernels_exp_iq.ptx` があれば載せてよい (`DENNO_EXPERT_IQ_GPU=1` のときだけ
        // `moe_gemv_iq_ready` が真になる)。ゲートが off なら従来どおり false。
        //
        // task 268: **層一括カーネル (`kernels_moe_batch.ptx`) で回せる型も受ける**。
        // UD-Q4_K_XL の decode は層一括経路 (`moe_experts_gpu_batched`) だけを通り、
        // ここの判定は per-expert カーネル (`kernels_moe.ptx`) しか見ていなかった。
        // 一括カーネルは Q4_K / Q5_K / Q5_1 / Q8_0 を全部持つので、載せてよい
        // (= 事前ロードが 1 本も載せられない、を防ぐ)。
        let mut want = 0usize;
        // task 152: 3 行列のバイト数 (slab のスロット配分に使う)。
        let mut mbytes = [0usize; 3];
        for (i, s) in shapes.iter().enumerate() {
            if !crate::cuda::CudaCtx::moe_gemv_dev_ready(s.ty, s.k)
                && !crate::cuda::moe_gemv_iq_ready(s.ty, s.k)
                && !crate::cuda::moe_gemv_seg_ready(s.ty, s.k)
            {
                FALLBACKS.fetch_add(1, Ordering::Relaxed);
                FB_TYPE.fetch_add(1, Ordering::Relaxed);
                // task 261: 型で落ちるのは静かなので 1 回だけ理由を出す
                // (どの型が・どのカーネル不足で載らないか)。
                static TYPE_LOGGED: AtomicU64 = AtomicU64::new(0);
                if TYPE_LOGGED.fetch_add(1, Ordering::Relaxed) < 3 {
                    eprintln!(
                        "[exp-vram] 型が GPU 経路に無い: ty={:?} k={} n={} (旧 4 型 ready={} / IQ ready={})",
                        s.ty,
                        s.k,
                        s.n,
                        crate::cuda::CudaCtx::moe_gemv_dev_ready(s.ty, s.k),
                        crate::cuda::moe_gemv_iq_ready(s.ty, s.k)
                    );
                }
                return Ok(None);
            }
            mbytes[i] = s.bytes()?;
            want = want.saturating_add(mbytes[i]);
        }

        // 追い出してから確保する (cuMemAlloc の失敗を通常経路にしない)。
        // task 149: 上限は毎回カードの実情へ合わせ直す (他の常駐が増えていれば
        // その分だけ expert が譲る = 予算を本物にする)。
        refresh_cap(&mut g);
        // task 794: 候補の鍵を渡す。`tinylfu` では頻度ゲートが掛かり、
        // 「1 回しか使わない expert が温かい expert を押し出す」のを防ぐ。
        let evicted = match g.make_room_for(&key, want) {
            Ok(v) => v,
            Err(LruError::Rejected {
                key_freq,
                victim_freq,
            }) => {
                // 失敗ではなく方針の判断なので FALLBACKS には足さない
                // (`fallback_breakdown` の内訳の和 = 合計 を崩さない)。
                FB_ADMISSION.fetch_add(1, Ordering::Relaxed);
                static ADM_REJ_LOGGED: AtomicBool = AtomicBool::new(false);
                if !ADM_REJ_LOGGED.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        "task794: 頻度ゲートで載せない ({:?} 推定 {key_freq} < 犠牲者 {victim_freq}) → この 1 本は CPU",
                        key
                    );
                }
                return Ok(None);
            }
            Err(e) => {
                if !OVERSIZE_LOGGED.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        "expert VRAM: {e} → この expert 以降も CPU 経路 (DENNO_EXPERT_VRAM_MB を上げる)"
                    );
                }
                FALLBACKS.fetch_add(1, Ordering::Relaxed);
                FB_BUDGET.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
        };
        drop(evicted); // ここで DevBuffer が落ちて VRAM が空く

        let [gb, ub, db] = load()?;
        // task 144: H2D は pinned staging 経由が既定 (lab t144b の実測で pageable は
        // 2.4 GB/s しか出ず、expert 1 本の転送が CPU 計算の 10 倍かかっていた)。
        let pinned = crate::cuda::expert_pin_h2d();
        // task 149: 確保に失敗したら LRU を (予算ではなく) 実メモリの都合で
        // 追い出して 1 回だけやり直す。**それでも駄目ならこの expert だけ CPU**
        // にし、プロセス寿命のラッチ (`ALLOC_DEAD`) は立てない — 次の expert /
        // 次のトークンでまた試す。連続で失敗し続けたときだけ、ログを 1 行出して
        // 諦める (無限に 2 MB の確保を試し続けないため)。
        let mut last_err: Option<anyhow::Error> = None;
        let mut bufs: Option<ExpertBufs> = None;
        // task 152: slab のスロットを 1 本だけ用意して使い回す (再試行でも同じ場所)。
        // チャンクの確保に失敗したら per-expert 確保へ落ちる (このトークンだけ遅い)。
        //
        // task 882: `DENNO_EXPERT_SLAB_REUSE=1` のときは、`alloc_slot` が
        // 「容量が足りて余りが上限内の空きスロット」も使う (サイズの種類だけ
        // 256 MiB チャンクが増える断片化を抑える)。数値は変わらない
        // (スロットの先頭から同じ 3 行列を同じ順で書く)。
        let (slot_bytes, offs) = if crate::model::expert_slab::slab_enabled() {
            let (offs, slot_bytes) =
                crate::model::expert_slab::slot_layout([mbytes[0], mbytes[1], mbytes[2]]);
            (slot_bytes, offs)
        } else {
            (0, [0usize; 3])
        };
        let mut slot: Option<crate::model::expert_slab::SlabSlot<DevBuffer>> = None;
        let mut slab_failed = !crate::model::expert_slab::slab_enabled();
        // task 834: 非同期 H2D を積んだら完了イベントをここへ控える。確保に失敗して
        // VRAM を返す経路では `Drop` が待ってから解放する。
        let mut pend = PendingH2d::default();
        for attempt in 0..2 {
            if !slab_failed && slot.is_none() {
                match crate::model::expert_slab::alloc_slot(slot_bytes) {
                    Ok(s) => slot = Some(s),
                    Err(e) => {
                        slab_failed = true;
                        if !SLAB_FAIL_LOGGED.swap(true, Ordering::Relaxed) {
                            tracing::warn!(
                                "task152: slab のチャンクを確保できないので per-expert 確保へ: {e:#}"
                            );
                        }
                    }
                }
            }
            let mut direct: Option<[DevBuffer; 3]> = None;
            let r: Result<()> = match slot.as_ref() {
                Some(s) => {
                    let base = s.offset();
                    let h = s.handle();
                    upload_slab_parts(&h, base, offs, [gb, ub, db], src_pinned, &mut pend)
                }
                None => alloc_three_maybe_async(pinned, [gb, ub, db], src_pinned, &mut pend)
                    .map(|b| direct = Some(b)),
            };
            match r {
                Ok(()) => {
                    bufs = Some(match slot.take() {
                        Some(s) => ExpertBufs::Slab { slot: s, offs },
                        None => ExpertBufs::Direct(
                            direct.take().expect("alloc_three が成功した"),
                        ),
                    });
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                    // 予算の残りではなく実メモリが足りない。全部追い出して再試行。
                    if attempt != 0 {
                        break;
                    }
                    let ev = g.evict_until_free(want);
                    let freed: usize = ev.iter().map(|(_, v)| v.bytes()).sum();
                    drop(ev); // DevBuffer が落ちて VRAM が空く
                    if !super::should_retry_after_fail(attempt, freed) {
                        break;
                    }
                    tracing::warn!(
                        "task149: expert の確保失敗 → LRU を {} MiB 追い出して再試行",
                        freed >> 20
                    );
                }
            }
        }
        let Some(bufs) = bufs else {
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
            FB_ALLOC.fetch_add(1, Ordering::Relaxed);
            let n = ALLOC_FAIL_STREAK.fetch_add(1, Ordering::Relaxed) + 1;
            let msg = last_err
                .map(|e| format!("{e:#}"))
                .unwrap_or_else(|| "確保に失敗 (理由不明)".to_string());
            if let Ok(mut slot) = LAST_ALLOC_ERR.lock() {
                if slot.is_none() {
                    *slot = Some(msg.clone());
                }
            }
            if latch_on_fail && n >= ALLOC_FAIL_LATCH && !ALLOC_DEAD.swap(true, Ordering::Relaxed) {
                tracing::error!(
                    "expert VRAM: 連続 {n} 回の確保失敗 → 以後 CPU 経路に固定する: {msg}"
                );
            }
            return Ok(None);
        };
        ALLOC_FAIL_STREAK.store(0, Ordering::Relaxed);
        if ALLOC_DEAD.load(Ordering::Relaxed) {
            ALLOC_DEAD.store(false, Ordering::Relaxed);
        }

        let dev = Arc::new(ExpertDev::new_dev(bufs, shapes, want, pend.take()));
        g.insert(key, want, Arc::clone(&dev));
        Ok(Some(Acquired { dev, hit: false }))
    }

    // -----------------------------------------------------------------------
    // task 214: 背景スレッド用の「転送をロックの外でやる」経路
    // -----------------------------------------------------------------------

    /// [`acquire_soft`] の**転送を LRU のロックの外でやる**版 (背景スレッド専用)。
    ///
    /// `acquire_opts` はホスト写し + H2D (実測 1 本 0.15〜0.25 ms) の間ずっと
    /// ロックを持つ。メインスレッドの参照 (1 層 1 回) がそこへ当たると待つので、
    /// lab t214a では 14,157 で +6% になっていた (ワーカーのロック保持は
    /// GPU 待ちを含んで 0.23 ms、その duty が 3〜7%)。ここでは 3 段に割る:
    ///
    /// 1. 参照 + 追い出し + 予算の会計 (**ロック内**、数 us)
    /// 2. デバイス確保 + ホスト写し + H2D (**ロック外**)
    /// 3. 挿入 (**ロック内**、数 us)
    ///
    /// 2 の間は「確保済みで未挿入」の 1 本ぶん (約 3 MB) だけ `used_bytes` が
    /// 過小になる。ワーカーは 1 本ずつしか走らないので高々 1 本
    /// (22 GB に対して 0.014%) で、追い出しが数 MB 余分に起きるだけ。
    ///
    /// 確保に失敗したときの「全追い出し → 再試行」はしない (1 回で諦めて
    /// `Ok(None)`)。呼び出し側 (ワーカー) は次の 1 本へ進む。
    pub fn acquire_deferred<'a, F>(
        key: ExpertKey,
        shapes: [ExpertShape; 3],
        load: F,
    ) -> Result<Option<Acquired>>
    where
        F: FnOnce() -> Result<[&'a [u8]; 3]>,
    {
        if ALLOC_DEAD.load(Ordering::Relaxed) {
            // task 261: プロセス寿命のラッチ。静かに全部 CPU へ落ちるので 1 回だけ出す。
            static DEAD_LOGGED: AtomicBool = AtomicBool::new(false);
            if !DEAD_LOGGED.swap(true, Ordering::Relaxed) {
                eprintln!("[exp-vram] ALLOC_DEAD: 以後すべて CPU 経路 (確保失敗のラッチ)");
            }
            return Ok(None);
        }
        let Some(cache) = CACHE.get() else {
            static NOCACHE_LOGGED: AtomicBool = AtomicBool::new(false);
            if !NOCACHE_LOGGED.swap(true, Ordering::Relaxed) {
                eprintln!("[exp-vram] CACHE 未初期化: すべて CPU 経路");
            }
            return Ok(None);
        };
        // 1. 参照と場所の確保 (ロック内)。
        let (want, mbytes) = {
            let mut g = cache
                .lock()
                .map_err(|_| anyhow::anyhow!("expert VRAM LRU のロックが poisoned"))?;
            if let Some(dev) = g.get_mut(&key) {
                if dev.shapes != shapes {
                    bail!(
                        "expert VRAM: 同じ鍵 {:?} に別の形が来た (登録済み {:?} / 今回 {:?})",
                        key,
                        dev.shapes,
                        shapes
                    );
                }
                return Ok(Some(Acquired {
                    dev: Arc::clone(dev),
                    hit: true,
                }));
            }
            let mut want = 0usize;
            let mut mbytes = [0usize; 3];
            for (i, s) in shapes.iter().enumerate() {
                if !crate::cuda::CudaCtx::moe_gemv_dev_ready(s.ty, s.k)
                    && !crate::cuda::moe_gemv_iq_ready(s.ty, s.k)
                {
                    FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    FB_TYPE.fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
                mbytes[i] = s.bytes()?;
                want = want.saturating_add(mbytes[i]);
            }
            refresh_cap(&mut g);
            // task 794: 背景スレッドの事前上げも頻度ゲートに従う。
            match g.make_room_for(&key, want) {
                Ok(v) => drop(v),
                Err(LruError::Rejected { .. }) => {
                    // 方針の判断なので FALLBACKS (失敗の合計) には足さない。
                    FB_ADMISSION.fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
                Err(_) => {
                    FALLBACKS.fetch_add(1, Ordering::Relaxed);
                    FB_BUDGET.fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
            }
            (want, mbytes)
        };
        // 2. 確保 + 転送 (ロックの外)。
        let [gb, ub, db] = load()?;
        let pinned = crate::cuda::expert_pin_h2d();
        let (slot_bytes, offs) = if crate::model::expert_slab::slab_enabled() {
            let (offs, sb) = crate::model::expert_slab::slot_layout(mbytes);
            (sb, offs)
        } else {
            (0, [0usize; 3])
        };
        let mut bufs: Option<ExpertBufs> = None;
        // task 834: 背景の上げ直しは専用コピーストリームへ積んで先へ進む
        // (完了待ちは VRAM を読む直前と解放前)。
        let mut pend = PendingH2d::default();
        if !crate::model::expert_slab::slab_enabled() {
            bufs = alloc_three_maybe_async(pinned, [gb, ub, db], false, &mut pend)
                .ok()
                .map(ExpertBufs::Direct);
        } else {
            match crate::model::expert_slab::alloc_slot(slot_bytes) {
                Ok(slot) => {
                    let base = slot.offset();
                    let h = slot.handle();
                    let r = upload_slab_parts(&h, base, offs, [gb, ub, db], false, &mut pend);
                    if r.is_ok() {
                        bufs = Some(ExpertBufs::Slab { slot, offs });
                    }
                }
                // slab のチャンクが無い → この 1 本だけ per-expert 確保へ。
                Err(_) => {
                    bufs = alloc_three_maybe_async(pinned, [gb, ub, db], false, &mut pend)
                        .ok()
                        .map(ExpertBufs::Direct);
                }
            }
        }
        let Some(bufs) = bufs else {
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
            FB_ALLOC.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        };
        let dev = Arc::new(ExpertDev::new_dev(bufs, shapes, want, pend.take()));
        // 3. 挿入 (ロック内)。転送中に誰かが同じ鍵を入れたら、そちらを使う。
        let mut g = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("expert VRAM LRU のロックが poisoned"))?;
        if let Some(existing) = g.get_mut(&key) {
            if existing.shapes != shapes {
                bail!(
                    "expert VRAM: 同じ鍵 {:?} に別の形が来た (登録済み {:?} / 今回 {:?})",
                    key,
                    existing.shapes,
                    shapes
                );
            }
            return Ok(Some(Acquired {
                dev: Arc::clone(existing),
                hit: true,
            }));
        }
        g.insert(key, want, Arc::clone(&dev));
        Ok(Some(Acquired { dev, hit: false }))
    }

    // -----------------------------------------------------------------------
    // DENNO_EXPERT_GPU_CHECK: CPU との差を層ごとに 1 行で出す
    // -----------------------------------------------------------------------

    /// 1 層ぶんの比較結果。
    #[derive(Clone, Copy, Debug, Default)]
    pub struct CheckAcc {
        /// 比較した expert 数
        pub n: u64,
        /// argmax が一致した数
        pub argmax: u64,
        /// 最大絶対差
        pub max_abs: f32,
        /// 最大相対差 (`|gpu-cpu| / max(|cpu|, 1e-6)`)
        pub max_rel: f32,
    }

    static CHECK: Mutex<Option<CheckAcc>> = Mutex::new(None);

    /// `DENNO_EXPERT_GPU_CHECK` が真か (プロセスで 1 回だけ読む)。
    pub fn check_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| flag_on(std::env::var(EXPERT_GPU_CHECK_ENV).ok().as_deref()))
    }

    /// GPU の結果と CPU の結果を 1 本ぶん突き合わせる。
    pub fn note_check(gpu: &[f32], cpu: &[f32]) {
        let mut g = match CHECK.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let acc = g.get_or_insert_with(CheckAcc::default);
        acc.n += 1;
        if argmax(gpu) == argmax(cpu) {
            acc.argmax += 1;
        }
        for (a, b) in gpu.iter().zip(cpu.iter()) {
            let d = (a - b).abs();
            if d > acc.max_abs {
                acc.max_abs = d;
            }
            let r = d / b.abs().max(1e-6);
            if r > acc.max_rel {
                acc.max_rel = r;
            }
        }
    }

    /// 溜まった比較結果を取り出して 0 に戻す (比較が 1 件も無ければ `None`)。
    pub fn take_check() -> Option<CheckAcc> {
        let mut g = CHECK.lock().ok()?;
        g.take()
    }

    fn argmax(v: &[f32]) -> usize {
        let mut best = 0usize;
        for (i, &x) in v.iter().enumerate() {
            if x > v[best] {
                best = i;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::expert_cache::ExpertKey;

    // ---- task 854: 文脈長に応じた expert プールの増減 ----------------------

    const MIB: usize = 1 << 20;

    /// 実形 (Flash-Next 27B: full 24 層 x kv 2 x dh 256 x2 x f32) の 1 トークン増分。
    const KV_PER_TOKEN: usize = 24 * 2 * (256 + 256) * 4;

    fn dyn_budget(base_mb: usize, min_mb: usize) -> DynamicBudget {
        DynamicBudget {
            base_cap: base_mb * MIB,
            min_cap: min_mb * MIB,
            kv_per_token: KV_PER_TOKEN,
            hyst_tokens: DEFAULT_DYNAMIC_HYST_TOKENS,
            hyst_bytes: DEFAULT_DYNAMIC_HYST_MB * MIB,
        }
    }

    /// 文脈が伸びると KV の見積りぶんだけ上限が下がり、床 (min) で止まる。
    #[test]
    fn dynamic_target_cap_subtracts_kv_and_stops_at_min() {
        let b = dyn_budget(22000, 4096);
        assert_eq!(b.target_cap(0), b.base_cap, "文脈 0 では元の上限");
        assert_eq!(
            b.target_cap(8192),
            b.base_cap - 8192 * KV_PER_TOKEN,
            "KV の見積りを引く"
        );
        // 床より下がらない (32k でも 4096 MiB 以上)。
        assert_eq!(b.target_cap(32 * 1024), b.min_cap.max(b.base_cap - 32 * 1024 * KV_PER_TOKEN));
        assert!(b.target_cap(32 * 1024) >= b.min_cap);
        assert_eq!(b.target_cap(usize::MAX), b.min_cap, "溢れずに床で止まる");
        // 床が上限より大きい設定でも上限を超えない。
        let b2 = dyn_budget(2048, 4096);
        assert_eq!(b2.target_cap(0), 2048 * MIB);
        assert_eq!(b2.target_cap(64 * 1024), 2048 * MIB);
    }

    /// 文脈が伸びるたびに 1 段ずつ縮み、戻さない (単調)。
    #[test]
    fn dynamic_state_shrinks_in_steps_and_keeps_the_new_cap() {
        let b = dyn_budget(22000, 4096);
        let mut st = DynamicState::new();
        assert_eq!(st.update(&b, 0), None, "文脈 0 では動かさない");
        let mut caps = Vec::new();
        for ctx in [1024usize, 2048, 4096, 8192] {
            let ev = st.update(&b, ctx).expect("窓を跨いだら縮む");
            assert_eq!(ev.dir, DynamicDir::Shrink);
            assert_eq!(ev.to, b.target_cap(ctx));
            assert_eq!(st.cap(), ev.to);
            caps.push(ev.to);
        }
        assert!(caps.windows(2).all(|w| w[0] > w[1]), "単調に縮む: {caps:?}");
    }

    /// ヒステリシス内の揺れ (前回から 1024 トークン未満) では 1 バイトも動かさない。
    #[test]
    fn dynamic_state_ignores_context_jitter() {
        let b = dyn_budget(22000, 4096);
        let mut st = DynamicState::new();
        let ev = st.update(&b, 4096).expect("最初の窓で縮む");
        let cap = ev.to;
        for ctx in [4600usize, 4300, 4900, 4096, 5000] {
            assert_eq!(
                st.update(&b, ctx),
                None,
                "前回 ({}) から 1024 トークン未満の揺れは無視: ctx={ctx}",
                st.ctx()
            );
        }
        assert_eq!(st.cap(), cap, "上限は動かない");
        assert_eq!(st.ctx(), 4096, "状態も進まない");
    }

    /// 文脈が 0 に戻ったら上限を元へ戻す。
    #[test]
    fn dynamic_state_grows_back_on_context_reset() {
        let b = dyn_budget(22000, 4096);
        let mut st = DynamicState::new();
        let shrunk = st.update(&b, 16384).expect("縮む").to;
        assert!(shrunk < b.base_cap);
        let ev = st.update(&b, 0).expect("文脈 0 で戻る");
        assert_eq!(ev.dir, DynamicDir::Grow);
        assert_eq!(ev.from, shrunk);
        assert_eq!(ev.to, b.base_cap);
        assert_eq!(st.cap(), b.base_cap);
    }

    /// 向きが反転する回は 2 倍の窓を要求する (縮む・戻るを短い間隔で往復しない)。
    #[test]
    fn dynamic_state_needs_a_wider_window_to_reverse() {
        let b = dyn_budget(22000, 4096);
        let mut st = DynamicState::new();
        st.update(&b, 8192).expect("縮む");
        // 1 窓ぶん (1024) は跨いだが 2 窓 (2048) 未満 → 反転しない。
        assert_eq!(st.update(&b, 7000), None, "反転は 2 窓必要");
        // 2 窓を跨げば戻る。
        let ev = st.update(&b, 5000).expect("2 窓なら戻る");
        assert_eq!(ev.dir, DynamicDir::Grow);
    }

    /// 上限が 0 (無効) なら何も決めない。
    #[test]
    fn dynamic_state_is_inert_without_a_base_cap() {
        let b = dyn_budget(0, 4096);
        let mut st = DynamicState::new();
        assert_eq!(st.update(&b, 32768), None);
        assert_eq!(st.cap(), 0);
        // 動的予算の入口も、kv 0 / 上限未適用では動かない。
        assert_eq!(note_context(32768, 0), None);
        assert_eq!(dynamic_clamp_cap(12345), 12345, "未適用なら素通し");
    }

    /// env のフラグで入口が開き、縮小 → 復帰の 2 方向が実際に適用される
    /// (分岐が発火した証拠を数える)。
    ///
    /// env を触るテストは終わったら元へ戻す (直列化はクレート共有の
    /// `crate::env_test_lock()`、復元は `crate::EnvTestGuard` で行う)。
    #[test]
    fn note_context_applies_shrink_and_grow_only_when_enabled() {
        // env (`DENNO_EXPERT_VRAM_MB` 等) はプロセス全体。自前の錠では
        // `external_reserve_without_budget_is_unguarded` や auto_config の env
        // テストと直列化できないので、クレート共有の錠を使う。
        let _g = crate::env_test_lock();
        let _env = crate::EnvTestGuard::capture(&[
            EXPERT_VRAM_DYNAMIC_ENV,
            EXPERT_VRAM_MB_ENV,
            EXPERT_VRAM_DYNAMIC_MIN_MB_ENV,
            EXPERT_VRAM_DYNAMIC_HYST_TOKENS_ENV,
            EXPERT_VRAM_DYNAMIC_HYST_MB_ENV,
            EXPERT_VRAM_DYNAMIC_KV_PCT_ENV,
        ]);
        std::env::set_var(EXPERT_VRAM_MB_ENV, "22000");
        std::env::remove_var(EXPERT_VRAM_DYNAMIC_ENV);
        reset_dynamic_state_for_test();

        // 既定 (フラグ off) では 1 バイトも動かない。
        assert_eq!(note_context(8192, KV_PER_TOKEN), None, "既定 off");
        assert_eq!(dynamic_cap_now(), 0);

        std::env::set_var(EXPERT_VRAM_DYNAMIC_ENV, "1");
        let base = 22000usize << 20;
        let ev = note_context(8192, KV_PER_TOKEN).expect("flag on で縮む");
        assert_eq!(ev.dir, DynamicDir::Shrink);
        assert_eq!(ev.from, base);
        assert_eq!(ev.to, base - 8192 * KV_PER_TOKEN);
        assert_eq!(dynamic_cap_now(), ev.to, "適用値が読める (refresh_cap 用)");
        assert_eq!(dynamic_clamp_cap(base), ev.to, "実効上限に被さる");

        let grow = note_context(0, KV_PER_TOKEN).expect("文脈 0 で戻る");
        assert_eq!(grow.dir, DynamicDir::Grow);
        assert_eq!(grow.to, base);
        assert_eq!(dynamic_cap_now(), base);
        assert_eq!(dynamic_clamp_cap(base), base);

        reset_dynamic_state_for_test();
    }

    /// 上限を下げたら冷たい順 (lru は古い順) に落ちる。
    #[test]
    fn trim_to_cap_evicts_the_coldest_first() {
        let mut c: VramLru<u16, ()> = VramLru::new(5 * 100);
        for k in 1..=5u16 {
            assert!(c.make_room(100).is_ok());
            c.insert(k, 100, ());
        }
        // 4, 5 を使って 1, 2, 3 を古い順に残す。
        assert!(c.get_mut(&4).is_some());
        assert!(c.get_mut(&5).is_some());
        c.set_cap(3 * 100);
        let evicted = c.trim_to_cap();
        let keys: Vec<u16> = evicted.iter().map(|(k, _)| *k).collect();
        assert_eq!(keys, vec![1, 2], "最終使用が古い順に落ちる");
        assert_eq!(c.used_bytes(), 300);
        assert_eq!(c.len(), 3);
        // 既に収まっていれば何もしない。
        assert!(c.trim_to_cap().is_empty());
    }

    /// 追い出しても、使用中の参照 (Arc) が生きている間は中身が有効 (use-after-free しない)。
    #[test]
    fn trim_to_cap_keeps_a_live_reference_valid() {
        use std::sync::Arc;
        let mut c: VramLru<u16, Arc<Vec<u8>>> = VramLru::new(2 * 100);
        let hot = Arc::new(vec![7u8; 100]);
        assert!(c.make_room(100).is_ok());
        c.insert(1, 100, hot.clone());
        assert!(c.make_room(100).is_ok());
        c.insert(2, 100, Arc::new(vec![9u8; 100]));
        // 1 番の参照を握ったまま上限を 100 バイトへ落とす。
        c.set_cap(100);
        let evicted = c.trim_to_cap();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, 1, "古い方が落ちる");
        // 落とした側の参照はまだ読める (Arc が 1 本残っている)。
        assert_eq!(hot.len(), 100);
        assert_eq!(hot[0], 7);
        assert_eq!(
            Arc::strong_count(&hot),
            2,
            "返した値と手元の参照 = 転送中の領域を壊していない"
        );
        drop(evicted);
        assert_eq!(Arc::strong_count(&hot), 1);
    }

    /// 外部予約 (prefill) だけで上限を超えているときは、LRU を空にしたら止まる。
    #[test]
    fn trim_to_cap_stops_when_only_pinned_exceeds_the_cap() {
        let mut c: VramLru<u16, ()> = VramLru::new(5 * 100);
        for k in 1..=2u16 {
            assert!(c.make_room(100).is_ok());
            c.insert(k, 100, ());
        }
        // prefill の作業域を 400 借りる (1 本追い出される)。
        assert!(c.reserve_pinned(400).is_ok());
        assert_eq!(c.pinned_bytes(), 400);
        c.set_cap(300);
        let evicted = c.trim_to_cap();
        assert_eq!(evicted.len(), 1);
        assert_eq!(c.used_bytes(), 0, "載っている分は全部落ちる");
        assert_eq!(c.pinned_bytes(), 400, "外部予約は動かさない");
    }

    // ---- task 256: 作業域の予約 ------------------------------------------

    /// 予約の不足分は「必要 - 予約済み - 空き」。0 未満は 0。
    #[test]
    fn reserve_deficit_accounts_for_reserved_and_free() {
        let mib = 1usize << 20;
        assert_eq!(reserve_deficit(1500 * mib, 1800 * mib, 0), 0, "空きで足りる");
        assert_eq!(reserve_deficit(1500 * mib, 1000 * mib, 0), 500 * mib);
        // 入れ子の予約は二重に空けない (既に予約した分は「これから使う空き」)。
        assert_eq!(reserve_deficit(1500 * mib, 1000 * mib, 500 * mib), 0);
        assert_eq!(reserve_deficit(1500 * mib, 0, 0), 1500 * mib);
        assert_eq!(reserve_deficit(0, 0, 0), 0);
        // 予約済みが要求より大きくても負にしない。
        assert_eq!(reserve_deficit(100 * mib, 0, 200 * mib), 0);
    }

    /// task 3107: 予約カウンタは引きすぎても 0 で止まる (回り込まない)。
    ///
    /// 以前は `fetch_sub(need.min(RESERVED.load()))` だったので、load と sub の
    /// 間に別スレッドが同じだけ引くと 0 を通り越して `usize::MAX` 付近へ回り込んだ
    /// (mem_audit の `LIVE_BYTES` と同じ class。task 2502 でそちらは修正済み)。
    /// 逐次の二重解放は `min` で 0 に落ちるので、**競合**を回して縛る。
    #[test]
    fn release_reserved_never_wraps() {
        use std::sync::atomic::{AtomicBool, Ordering as O};
        let base = reserved_work_bytes();
        // 逐次: 二重解放でも 0 で止まる。
        RESERVED.store(100, O::Relaxed);
        release_reserved(100);
        release_reserved(100);
        assert_eq!(reserved_work_bytes(), 0, "逐次の引きすぎで回り込んだ");

        // 競合: 予約を 100 に戻す役 (main) と、引く役 (8 本) を同時に回す。
        // 旧実装は stale な load で 0 を越えて引くので、途中で巨大値が観測される。
        static WRAPPED: AtomicBool = AtomicBool::new(false);
        WRAPPED.store(false, O::Relaxed);
        let barrier = std::sync::Barrier::new(9);
        std::thread::scope(|s| {
            let b = &barrier;
            s.spawn(move || {
                b.wait();
                for _ in 0..200_000 {
                    RESERVED.store(100, O::Relaxed);
                }
            });
            for _ in 0..8 {
                let b = &barrier;
                s.spawn(move || {
                    b.wait();
                    for _ in 0..200_000 {
                        release_reserved(100);
                        if reserved_work_bytes() > 1_000 {
                            WRAPPED.store(true, O::Relaxed);
                        }
                    }
                });
            }
        });
        assert!(
            !WRAPPED.load(O::Relaxed),
            "0 を通り越して usize::MAX 付近へ回り込んだ"
        );
        RESERVED.store(base, O::Relaxed);
    }

    /// ログ 1 行に要求・チャンク数・expert 数・解放バイトが入る。
    #[test]
    fn evict_report_line_has_the_four_numbers() {
        let r = EvictReport {
            requested: 1505 << 20,
            chunks: 2,
            experts: 96,
            released: 512 << 20,
        };
        assert_eq!(
            r.line(),
            "requested=1505 MiB chunks=2 experts=96 released=512 MiB"
        );
        assert!(!r.is_empty());
        assert!(EvictReport::default().is_empty());
        // 予約なし (need = 0) は何もしない。
        assert_eq!(reserve_work_area(0).bytes(), 0);
    }

    // ---- task 149: 確保失敗 → 追い出し → 再試行の順序 ----------------------

    /// 失敗のあと LRU を古い順に追い出し、1 回だけやり直す。
    ///
    /// 実機の `cuMemAlloc` は呼べないので、確保だけを偽物にした**同じ順序**を
    /// ここで回す (追い出しは本物の [`VramLru`]・本物の [`should_retry_after_fail`])。
    #[test]
    fn alloc_failure_evicts_oldest_then_retries_once() {
        let mut lru: VramLru<u16, usize> = VramLru::new(10_000);
        for (i, k) in [7u16, 8, 9].iter().enumerate() {
            lru.make_room(2_000).unwrap();
            lru.insert(*k, 2_000, i); // 7 が一番古い
        }
        let mut fail_left = 1u32; // 最初の 1 回だけ「実メモリが足りない」
        let mut tries = 0u32;
        let mut ok = false;
        for attempt in 0..2 {
            tries += 1;
            if fail_left == 0 {
                ok = true;
                break;
            }
            fail_left -= 1;
            if attempt != 0 {
                break;
            }
            let ev = lru.evict_until_free(2_000);
            let freed: usize = ev.len() * 2_000; // この模擬では 1 本 = 2,000 B
            let evicted: Vec<u16> = ev.iter().map(|(k, _)| *k).collect();
            drop(ev);
            assert_eq!(evicted, vec![7], "最終使用が最も古い 7 だけ追い出す");
            assert!(!should_retry_after_fail(attempt, 0), "空なら再試行しない");
            if !should_retry_after_fail(attempt, freed) {
                break;
            }
        }
        assert!(ok, "追い出したあとの再試行で成功する");
        assert_eq!(tries, 2, "試行は 2 回まで");
        assert_eq!(lru.len(), 2, "追い出した 1 本だけが消える");
        assert_eq!(lru.used_bytes(), 4_000);
    }

    /// 追い出せるものが無ければ再試行しない (= 2 回目の失敗で止まる)。
    #[test]
    fn no_retry_without_evictable_experts() {
        let mut lru: VramLru<u16, usize> = VramLru::new(10_000);
        lru.make_room(2_000).unwrap();
        lru.insert(1, 2_000, 0);
        let ev = lru.evict_until_free(2_000);
        drop(ev);
        assert_eq!(lru.len(), 0);
        // 2 回目の失敗では追い出しを試みない (空振りを繰り返さない)。
        assert!(!should_retry_after_fail(1, 2_000));
        assert!(!should_retry_after_fail(0, 0));
        assert!(should_retry_after_fail(0, 1));
    }

    /// `evict_until_free` は必要な量に達したら止まる (全部は落とさない)。
    #[test]
    fn evict_until_free_stops_when_enough() {
        let mut c: VramLru<u8, usize> = VramLru::new(10_000);
        for i in 0..5u8 {
            c.make_room(100).unwrap();
            c.insert(i, 100, i as usize);
        }
        let ev = c.evict_until_free(250);
        let keys: Vec<u8> = ev.iter().map(|(k, _)| *k).collect();
        assert_eq!(keys, vec![0, 1, 2], "古い順に 3 本で 300 >= 250");
        assert_eq!(c.len(), 2);
        // 全部要求すると空になる。
        let ev = c.evict_until_free(usize::MAX);
        assert_eq!(ev.len(), 2);
        assert!(c.is_empty());
    }

    /// 追い出しは「最終使用が最も古い」1 本から。
    #[test]
    fn lru_evicts_least_recently_used() {
        let mut c: VramLru<u8, String> = VramLru::new(300);
        c.make_room(100).unwrap();
        c.insert(1, 100, "a".into());
        c.make_room(100).unwrap();
        c.insert(2, 100, "b".into());
        c.make_room(100).unwrap();
        c.insert(3, 100, "c".into());
        assert_eq!(c.len(), 3);
        assert_eq!(c.used_bytes(), 300);

        // 1 を使う → 次に追い出されるのは 2
        assert_eq!(c.get_mut(&1).map(|s| s.as_str()), Some("a"));
        let ev = c.make_room(100).unwrap();
        assert_eq!(ev.len(), 1, "1 本だけ追い出す");
        assert_eq!(ev[0].0, 2, "最終使用が最も古いのは 2");
        assert_eq!(c.lru_keys(), vec![3, 1]);
        c.insert(4, 100, "d".into());
        assert_eq!(c.used_bytes(), 300, "上限を超えない");
        assert_eq!(c.stats().evictions, 1);
        assert_eq!(c.stats().hits, 1);
        assert_eq!(c.stats().misses, 4, "insert した回数 (1,2,3,4)");
    }

    /// task 146: `touch_many` は H2D もバイト会計も変えず、追い出し順だけ変える。
    #[test]
    fn touch_many_reorders_without_uploading() {
        let mut c: VramLru<u8, String> = VramLru::new(400);
        for i in 1..=4u8 {
            c.make_room(100).unwrap();
            c.insert(i, 100, format!("{i}"));
        }
        let (used, misses) = (c.used_bytes(), c.stats().misses);
        // 3 -> 2 の順に触る = 3 が一番新しく、1 が一番古い
        c.touch_many(&[3, 2]);
        assert_eq!(c.used_bytes(), used, "バイト数は変わらない");
        assert_eq!(c.stats().misses, misses, "H2D (insert) は起きない");
        let ev = c.make_room(100).unwrap();
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, 1, "触っていない 1 が最初に追い出される");
        // 載っていない key は黙って飛ばす
        c.touch_many(&[99]);
        assert_eq!(c.used_bytes(), used - 100);
        // task 246: 当たった本数を返す版 (`pf-reseed` の診断がこれで発火を数える)。
        // この時点で載っているのは 3 と 4 だけ (1 は追い出し済み)。
        let n = c.touch_many_count(&[4, 99, 1, 3]);
        assert_eq!(n, 2, "載っている 2 本だけ数える");
        assert_eq!(c.used_bytes(), used - 100, "触ってもバイト数は変わらない");
        assert_eq!(c.stats().misses, misses, "H2D は起きない");
    }

    /// どの並びで入れても `used_bytes` は上限を超えない。
    #[test]
    fn lru_never_exceeds_cap() {
        let cap = 1000usize;
        let mut c: VramLru<u16, usize> = VramLru::new(cap);
        for i in 0..200u16 {
            let bytes = 17 + (i as usize * 37) % 211;
            let evicted = c.make_room(bytes).unwrap();
            drop(evicted);
            c.insert(i, bytes, i as usize);
            assert!(
                c.used_bytes() <= cap,
                "i={i} で上限超過 ({} > {cap})",
                c.used_bytes()
            );
        }
        assert!(c.stats().evictions > 0, "追い出しが 1 度も起きていない");
        assert_eq!(
            c.used_bytes(),
            (0..200u16)
                .filter(|i| c.entries.contains_key(i))
                .map(|i| c.entries[&i].bytes)
                .sum::<usize>(),
            "used_bytes が実体の合計と合わない"
        );
    }

    /// 上限より大きい 1 本は載せない。このとき既存のエントリを巻き込まない。
    #[test]
    fn lru_rejects_oversize_without_evicting() {
        let mut c: VramLru<u8, &'static str> = VramLru::new(100);
        c.make_room(100).unwrap();
        c.insert(1, 100, "a");
        let err = c.make_room(101).unwrap_err();
        assert_eq!(err, LruError::TooBig { bytes: 101, cap: 100 });
        assert_eq!(c.len(), 1, "追い出してはいけない");
        assert_eq!(c.used_bytes(), 100);
        assert_eq!(c.stats().oversize, 1);
        assert_eq!(c.stats().evictions, 0);
    }

    /// 同じ key を載せ直しても二重に数えない。
    #[test]
    fn lru_replace_does_not_double_count() {
        let mut c: VramLru<u8, &'static str> = VramLru::new(100);
        c.make_room(40).unwrap();
        c.insert(7, 40, "a");
        c.make_room(60).unwrap();
        c.insert(7, 60, "b");
        assert_eq!(c.len(), 1);
        assert_eq!(c.used_bytes(), 60);
        assert_eq!(c.get_mut(&7).map(|s| *s), Some("b"));
        assert_eq!(c.stats().misses, 2);
    }

    /// 上限 0 は「何も載せない」。`insert` は呼ばれない前提だが、呼ばれても
    /// 上限を超えない (make_room が必ず TooBig)。
    #[test]
    fn cap_zero_holds_nothing() {
        let mut c: VramLru<u8, u32> = VramLru::new(0);
        assert!(matches!(
            c.make_room(1),
            Err(LruError::TooBig { bytes: 1, cap: 0 })
        ));
        assert_eq!(c.len(), 0);
        assert_eq!(c.used_bytes(), 0);
    }

    /// 経路の決定表: GPU フラグ・上限・CUDA 可用性の 3 条件がすべて要る。
    #[test]
    fn route_needs_flag_cap_and_cuda() {
        assert_eq!(
            resolve_route(None, 4096, true, false),
            Route::Cpu,
            "未設定は従来どおり"
        );
        assert_eq!(resolve_route(Some("0"), 4096, true, false), Route::Cpu);
        assert_eq!(resolve_route(Some(""), 4096, true, false), Route::Cpu);
        assert_eq!(resolve_route(Some("off"), 4096, true, false), Route::Cpu);
        assert_eq!(
            resolve_route(Some("1"), 0, true, false),
            Route::Cpu,
            "上限 0 は完全に従来経路"
        );
        assert_eq!(
            resolve_route(Some("1"), 4096, false, false),
            Route::Cpu,
            "CUDA が無効なら GPU 経路に入らない"
        );
        assert_eq!(resolve_route(Some("1"), 4096, true, false), Route::Vram);
        assert_eq!(resolve_route(Some("true"), 1, true, false), Route::Vram);
        assert_eq!(resolve_route(Some("on"), 1, true, false), Route::Vram);
        assert_eq!(resolve_route(Some(" 1 "), 1, true, false), Route::Vram);
        assert_eq!(resolve_route(Some("2"), 1, true, false), Route::Cpu);
        // task 144: IQ ゲート単独でも VRAM 経路に入る (DENNO_EXPERT_GPU は off のまま)。
        assert_eq!(resolve_route(None, 14000, true, true), Route::Vram);
        assert_eq!(resolve_route(Some("0"), 14000, true, true), Route::Vram);
        assert_eq!(
            resolve_route(None, 0, true, true),
            Route::Cpu,
            "VRAM 上限 0 は IQ ゲートでも無効"
        );
        assert_eq!(resolve_route(None, 14000, false, true), Route::Cpu);
    }

    /// `DENNO_EXPERT_VRAM_MB` の解釈。
    #[test]
    fn vram_mb_parsing() {
        assert_eq!(vram_mb_from_value(None), 0);
        assert_eq!(vram_mb_from_value(Some("")), 0);
        assert_eq!(vram_mb_from_value(Some("  ")), 0);
        assert_eq!(vram_mb_from_value(Some("0")), 0);
        assert_eq!(vram_mb_from_value(Some("4096")), 4096);
        assert_eq!(vram_mb_from_value(Some(" 8192 ")), 8192);
        assert_eq!(vram_mb_from_value(Some("12x")), 0, "数値でない値は無効");
        assert_eq!(vram_mb_from_value(Some("-1")), 0, "負は無効");
    }

    /// フラグの解釈 (`cuda_enabled` と同じ集合)。
    #[test]
    fn flag_parsing() {
        assert!(flag_on(Some("1")));
        assert!(flag_on(Some("true")));
        assert!(flag_on(Some("on")));
        assert!(flag_on(Some(" on ")));
        assert!(!flag_on(None));
        assert!(!flag_on(Some("")));
        assert!(!flag_on(Some("0")));
        assert!(flag_on(Some("TRUE")));
    }

    // -----------------------------------------------------------------------
    // P43: 予算の共有 (外部予約 = prefill のパック済み重み)
    // -----------------------------------------------------------------------

    /// 外部予約は「LRU の古い expert を追い出して」予算に収まる。
    #[test]
    fn pinned_reservation_evicts_lru_first() {
        let mut c: VramLru<u8, &'static str> = VramLru::new(1000);
        for i in 0..4u8 {
            c.make_room(250).unwrap();
            c.insert(i, 250, "e");
        }
        assert_eq!(c.used_bytes(), 1000);
        assert_eq!(c.pinned_bytes(), 0);

        // 予算は 1000 なので 400 を借りるには 400 ぶん追い出す (2 本)。
        let ev = c.reserve_pinned(400).unwrap();
        assert_eq!(ev.len(), 2, "最終使用が古い 0 と 1 を追い出す");
        assert_eq!(c.pinned_bytes(), 400);
        assert_eq!(c.used_bytes(), 500);
        assert_eq!(c.total_bytes(), 900, "上限は超えない");
        assert_eq!(c.lru_keys(), vec![2, 3]);
        assert_eq!(c.stats().evictions, 2);
    }

    /// 外部予約が載っている間は、残りにしか expert を載せない (入らなければ追い出す)。
    #[test]
    fn pinned_limits_expert_loads() {
        let mut c: VramLru<u8, &'static str> = VramLru::new(1000);
        c.reserve_pinned(800).unwrap();
        assert!(c.make_room(200).is_ok(), "残り 200 は載る");
        c.insert(1, 200, "a");
        // 1000 - 800 = 200 しか空きが無いので、1 バイト載せるには expert 1 を
        // 追い出す (外部予約は LRU から追い出せない)。
        let ev = c.make_room(1).unwrap();
        assert_eq!(ev.len(), 1, "残りに収めるために expert を追い出す");
        assert_eq!(ev[0].0, 1);
        assert_eq!(c.used_bytes(), 0);
        // 残り (200) より大きい要求は、追い出しても入らないので届かない。
        c.make_room(200).unwrap();
        c.insert(2, 200, "b");
        let err = c.make_room(201).unwrap_err();
        assert_eq!(err, LruError::TooBig { bytes: 201, cap: 1000 });
        assert_eq!(c.len(), 1, "追い出しても入らないので何もしない");
        assert_eq!(c.pinned_bytes(), 800);
        assert_eq!(c.stats().oversize, 1);
    }

    /// 予約を返すと、その分だけ expert が載るようになる。
    #[test]
    fn release_pinned_returns_room() {
        let mut c: VramLru<u8, &'static str> = VramLru::new(1000);
        c.reserve_pinned(900).unwrap();
        assert_eq!(c.make_room(200).unwrap_err(), LruError::TooBig { bytes: 200, cap: 1000 });
        c.release_pinned(900);
        assert_eq!(c.pinned_bytes(), 0);
        c.make_room(900).unwrap();
        c.insert(1, 900, "a");
        assert_eq!(c.total_bytes(), 900);
        // 借りた量より多く返しても 0 で止まる。
        c.release_pinned(12345);
        assert_eq!(c.pinned_bytes(), 0);
    }

    /// 上限より大きい外部予約は断る。このとき既存のエントリを巻き込まない。
    #[test]
    fn pinned_rejects_oversize_without_evicting() {
        let mut c: VramLru<u8, &'static str> = VramLru::new(100);
        c.make_room(60).unwrap();
        c.insert(1, 60, "a");
        let err = c.reserve_pinned(101).unwrap_err();
        assert_eq!(err, LruError::TooBig { bytes: 101, cap: 100 });
        assert_eq!(c.len(), 1, "追い出してはいけない");
        assert_eq!(c.pinned_bytes(), 0, "予約も増やさない");
        assert_eq!(c.stats().pinned_oversize, 1);
        assert_eq!(c.stats().evictions, 0);
    }

    /// 予算が未初期化 (cuda feature 無し / `DENNO_EXPERT_VRAM_MB` = 0) のときの
    /// [`reserve_external`] は会計なしで素通しする = 既定の挙動が変わらない。
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn external_reserve_without_budget_is_unguarded() {
        // 予算は env (`DENNO_EXPERT_VRAM_MB` / `DENNO_GPU_WEIGHT_MB`) から毎回読む。
        // 他のテストが同じ env を書き換えている最中だと、下の 2 回の読みが
        // 食い違う (host の速さではなく並列度に依存)。env を触るテストと直列化する。
        let _env = crate::env_test_lock();
        let r = reserve_external(3_000_000).expect("予算が無いときは必ず借りられる");
        assert!(!r.is_guarded(), "会計なし (予算未初期化)");
        assert_eq!(r.bytes(), 3_000_000);
        // 予算が 1 つも設定されていなければ会計は無い。`DENNO_GPU_WEIGHT_MB` だけが
        // 立っている環境では「dense の予算だけある」状態なので、そのときは
        // `used + pinned == 0` かつ `cap == weight_cap` を返す (P60)。
        match budget_usage() {
            None => assert_eq!(crate::gpu_budget::weight_cap_bytes(), 0, "予算が設定済み"),
            Some((used, pinned, cap)) => {
                assert_eq!((used, pinned), (0, 0));
                assert_eq!(cap as u64, crate::gpu_budget::weight_cap_bytes());
            }
        }
        drop(r); // 何も起きない (パニックしないこと)
    }

    // -----------------------------------------------------------------------
    // P60: 在庫の情報源 (LRU + prefill staging) と TierStats の値
    // -----------------------------------------------------------------------

    fn key(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    /// 2 つの情報源 (LRU と staging) の和集合が `(層, expert)` 昇順・重複なしになる。
    #[test]
    fn union_of_sources_is_sorted_and_deduped() {
        let lru = [key(3, 7), key(1, 2)];
        let staged = [key(1, 2), key(0, 9), key(3, 1)];
        assert_eq!(
            union_keys(&[&lru, &staged]),
            vec![key(0, 9), key(1, 2), key(3, 1), key(3, 7)],
            "和集合が昇順・重複なしでない"
        );
        assert_eq!(union_keys(&[]), Vec::<ExpertKey>::new());
        assert_eq!(union_keys(&[&[], &[]]), Vec::<ExpertKey>::new());
        // 片方が空でも他方は残る (GPU 無しのビルドで staging だけが見える場合)。
        assert_eq!(union_keys(&[&lru, &[]]), vec![key(1, 2), key(3, 7)]);
    }

    /// staging に載せた expert が在庫として見える。層が変われば置き換わる。
    ///
    /// `STAGING` は thread_local なので、テストごとのスレッドで独立している
    /// (他のテストや推論スレッドの在庫と混ざらない)。
    #[test]
    fn staging_keys_are_part_of_the_inventory() {
        assert!(staged().is_none(), "このスレッドに前の登録が残っている");
        note_staging(11, 4, &[9, 3, 3, 5], 1 << 20, true);
        let s = staged().expect("登録した staging が無い");
        assert_eq!(s.experts, vec![3, 5, 9], "昇順・重複なしに畳んでいない");
        assert_eq!(s.bytes, 1 << 20);
        assert!(s.guarded);
        assert_eq!(
            resident_keys(),
            vec![key(4, 3), key(4, 5), key(4, 9)],
            "staging の expert が在庫に入っていない"
        );
        assert_eq!(resident_by_layer(), vec![(4u16, vec![3u16, 5, 9])]);

        // 層が変われば置き換え (VRAM には 1 層ぶんしか無い)。
        note_staging(12, 7, &[1], 1 << 20, true);
        assert_eq!(resident_keys(), vec![key(7, 1)], "前の層の在庫が残っている");
        clear_staging(11); // 古い stamp では消えない
        assert!(staged().is_some(), "stamp が違うのに消した");
        clear_staging(12);
        assert!(staged().is_none());
        assert!(resident_keys().is_empty());
    }

    /// 会計が無い (予算未初期化) ときの staging も `pinned` に足す = 在庫を隠さない。
    #[test]
    fn unguarded_staging_is_counted_as_pinned() {
        note_staging(21, 2, &[1, 2], 5 * 1024 * 1024, false);
        let (used, pinned, _cap) = budget_usage().expect("在庫があるので会計は返る");
        assert_eq!(used, 0, "LRU は空 (GPU 無し / 未初期化)");
        assert_eq!(
            pinned,
            5 * 1024 * 1024,
            "会計なしの staging が pinned に入っていない"
        );
        clear_staging(21);

        // 計上済み (guarded) の staging は足さない (二重計上しない)。
        // 予算も無いので会計そのものは `None` (返るなら pinned は 0)。
        note_staging(22, 2, &[1, 2], 5 * 1024 * 1024, true);
        if let Some((_used, pinned, _cap)) = budget_usage() {
            assert_eq!(pinned, 0, "guarded の stage を二重に数えている");
        }
        clear_staging(22);
    }

    /// TierStats の `vramMB` は「予算 > 0 かつ在庫 > 0」で 0 でなくなる。
    ///
    /// 実機 (GPU) では `budget_usage()` が LRU の実バイトを返す。ここではその
    /// 組み立てを純関数で固定する (GPU 無しで回る)。
    #[test]
    fn tier_stats_mb_is_nonzero_with_budget_and_inventory() {
        const MIB: usize = 1024 * 1024;
        let usage = budget_from_parts(1 * MIB, 2 * MIB, 18 * 1024 * MIB, 0)
            .expect("予算があるので会計は返る");
        let (used_mb, total_mb) = tier_mb(Some(usage));
        assert_eq!(used_mb, 3, "在庫 3 MiB が 0 になっている");
        assert_ne!(used_mb, 0, "在庫 > 0 なのに vramMB が 0");
        assert_eq!(total_mb, 18 * 1024);

        // 予算は expert (18 GiB) + dense 重み (6 GiB) の合計。
        let usage = budget_from_parts(0, 3 * MIB, 18 * 1024 * MIB, 6 * 1024 * MIB).unwrap();
        assert_eq!(tier_mb(Some(usage)), (3, 24 * 1024));

        // 予算も在庫も無い → 0/0 (`tier_mb(None)`)。
        assert_eq!(budget_from_parts(0, 0, 0, 0), None);
        assert_eq!(tier_mb(None), (0, 0));

        // 予算だけある (在庫 0) → used 0 / total > 0。0 を 0 のまま出す。
        let usage = budget_from_parts(0, 0, 0, 18 * 1024 * MIB).unwrap();
        assert_eq!(tier_mb(Some(usage)), (0, 18 * 1024));
    }

    // -----------------------------------------------------------------------
    // P45: ヒット率ゲート
    // -----------------------------------------------------------------------

    /// `DENNO_EXPERT_GPU_MIN_HIT` の解釈。
    #[test]
    fn min_hit_parsing() {
        assert_eq!(min_hit_from_value(None), 0.5, "未設定は既定 0.5");
        assert_eq!(min_hit_from_value(Some("")), 0.5);
        assert_eq!(min_hit_from_value(Some("   ")), 0.5);
        assert_eq!(min_hit_from_value(Some("0")), 0.0, "0 は常に GPU");
        assert_eq!(min_hit_from_value(Some("0.3")), 0.3);
        assert_eq!(min_hit_from_value(Some(" 0.75 ")), 0.75);
        assert_eq!(min_hit_from_value(Some("1")), 1.0);
        assert_eq!(min_hit_from_value(Some("2")), 1.0, "1 超は 1 に丸める");
        assert_eq!(min_hit_from_value(Some("-1")), 0.0, "負は 0 (常に GPU) に丸める");
        assert_eq!(min_hit_from_value(Some("abc")), 0.5, "数値でない値は既定");
        assert_eq!(min_hit_from_value(Some("nan")), 0.5, "NaN は既定");
    }

    /// 起動直後 (サンプル 0) は CPU。probe の間隔でだけ GPU を試す。
    #[test]
    fn gate_cold_start_is_cpu_and_probes_periodically() {
        let mut g = ExpertGate::new(GateConfig {
            min_hit: 0.5,
            window: 64,
            probe_every: 8,
        });
        assert_eq!(g.hit_rate(), None, "最初はサンプルが無い");
        let first: Vec<GateDecision> = (0..8).map(|_| g.decide(0, Some(1024))).collect();
        assert_eq!(
            first,
            vec![
                GateDecision::Cpu,
                GateDecision::Cpu,
                GateDecision::Cpu,
                GateDecision::Cpu,
                GateDecision::Cpu,
                GateDecision::Cpu,
                GateDecision::Cpu,
                GateDecision::Probe,
            ],
            "冷えた状態では CPU、8 トークン目だけ計測のため GPU"
        );
        assert_eq!(g.probes(), 1);
        // probe の後もヒット率が低いままなら CPU に戻る
        g.record(0, 10);
        assert_eq!(g.decide(0, Some(1024)), GateDecision::Cpu);
    }

    /// 1 サンプル = 1 トークン。層 1 以降はトークン先頭の判定をそのまま使う。
    #[test]
    fn gate_one_sample_per_token_and_layers_share_the_decision() {
        let mut g = ExpertGate::new(GateConfig::default());
        assert_eq!(g.decide(0, Some(1024)), GateDecision::Cpu, "1 トークン目は冷えている");
        for layer in 1..48 {
            assert_eq!(
                g.decide(layer, Some(1024)),
                GateDecision::Cpu,
                "層 {layer} で判定が変わった (トークン内で混ざる)"
            );
        }
        // 48 層ぶんの実測 (全ヒット) を足す → まだサンプルではない
        for _ in 0..48 {
            g.record(10, 10);
        }
        assert_eq!(g.samples(), 0, "トークンの先頭までサンプルにしない");
        // 次のトークンの先頭で 1 サンプルに畳まれ、ヒット率 1.0 で GPU に戻る
        assert_eq!(g.decide(0, Some(1024)), GateDecision::Gpu);
        assert_eq!(g.samples(), 1);
        assert_eq!(g.hit_rate(), Some(1.0));
        // 層 1 以降も GPU のまま
        assert_eq!(g.decide(1, None), GateDecision::Gpu);
    }

    /// ヒット率 0 / 0.3 / 0.9 で経路が期待どおりになる (しきい値 0.5)。
    #[test]
    fn gate_switches_on_hit_rate() {
        let cases: [(f64, GateDecision); 3] = [
            (0.0, GateDecision::Cpu),
            (0.3, GateDecision::Cpu),
            (0.9, GateDecision::Gpu),
        ];
        for (rate, want) in cases {
            let mut g = ExpertGate::new(GateConfig {
                min_hit: 0.5,
                window: 64,
                probe_every: 8,
            });
            let hits = (rate * 10.0).round() as u32;
            for _ in 0..64 {
                g.record(hits, 10);
                g.decide(0, Some(4096)); // 1 トークンぶんを確定させる
            }
            let got = g.hit_rate().expect("サンプルあり") as f64;
            assert!(
                (got - rate).abs() < 1e-6,
                "ヒット率 {got} が {rate} にならない"
            );
            assert_eq!(g.decide(0, Some(4096)), want, "ヒット率 {rate} の経路");
        }
    }

    /// しきい値 0 はゲート無効 = 常に GPU (P39 までと同じ)。
    #[test]
    fn gate_zero_threshold_always_gpu() {
        let mut g = ExpertGate::new(GateConfig {
            min_hit: 0.0,
            window: 64,
            probe_every: 8,
        });
        for _ in 0..200 {
            assert_eq!(g.decide(0, Some(4096)), GateDecision::Gpu);
        }
        g.record(0, 10); // 全部ミスでも関係ない
        assert_eq!(g.decide(0, None), GateDecision::Gpu, "0 は見積り不能でも GPU");
        assert_eq!(g.probes(), 0);
    }

    /// H2D 量が見積れない (`None`) ときは CPU に倒す (fail-safe)。
    #[test]
    fn gate_unknown_h2d_is_cpu() {
        let mut g = ExpertGate::new(GateConfig::default());
        for _ in 0..64 {
            g.record(10, 10); // ヒット率 1.0 = 温まっていても
            g.decide(0, Some(1));
        }
        assert_eq!(
            g.decide(0, None),
            GateDecision::Cpu,
            "積む量が読めないなら GPU にしない"
        );
        assert_eq!(
            g.decide(0, Some(1)),
            GateDecision::Gpu,
            "読めればヒット率で判断"
        );
    }

    /// 移動平均は「直近 window トークン」だけを見る。
    #[test]
    fn gate_window_keeps_only_recent_samples() {
        let mut g = ExpertGate::new(GateConfig {
            min_hit: 0.5,
            window: 4,
            probe_every: 8,
        });
        let push = |g: &mut ExpertGate, hits: u32| {
            g.record(hits, 10);
            g.decide(0, Some(1));
        };
        push(&mut g, 0);
        push(&mut g, 0);
        assert_eq!(g.hit_rate(), Some(0.0));
        push(&mut g, 10);
        push(&mut g, 10);
        assert_eq!(g.hit_rate(), Some(0.5), "4 本そろった時点の平均");
        push(&mut g, 10); // 古い 0.0 が落ちる
        assert_eq!(g.samples(), 4, "窓は 4 本で固定");
        assert_eq!(g.hit_rate(), Some(0.75));
        // 全部ミスで埋めると 0 に戻る
        for _ in 0..4 {
            g.record(0, 5);
            g.decide(0, Some(1));
        }
        assert_eq!(g.hit_rate(), Some(0.0));
    }

    /// `lookups == 0` はサンプルにしない。
    #[test]
    fn gate_ignores_empty_lookups() {
        let mut g = ExpertGate::new(GateConfig::default());
        g.record(0, 0);
        g.decide(0, Some(1));
        assert_eq!(g.samples(), 0);
        assert_eq!(g.hit_rate(), None);
    }

    /// 窓 0 は 1 に丸める (0 除算しない)。
    #[test]
    fn gate_window_zero_is_one() {
        let mut g = ExpertGate::new(GateConfig {
            min_hit: 0.5,
            window: 0,
            probe_every: 0,
        });
        assert_eq!(g.cfg().window, 1);
        assert_eq!(g.cfg().probe_every, 0);
        g.record(0, 2);
        // probe_every 0 は「毎回 probe」= 1 トークン目から GPU (0 除算しない)
        assert_eq!(g.decide(0, Some(8)), GateDecision::Probe);
        assert_eq!(g.samples(), 1, "トークンの先頭で 1 サンプル確定");
        assert_eq!(g.hit_rate(), Some(0.0));
        assert_eq!(g.probes(), 1);
        assert_eq!(g.decide(0, Some(8)), GateDecision::Probe);
        assert_eq!(g.probes(), 2);
    }

    /// task 830: `DENNO_EXPERT_GATE_TINYLFU` の解釈と、迂回の条件。
    #[test]
    fn gate_bypass_parsing() {
        // 未設定・空・数値以外は既定 on
        assert!(gate_bypass_from_value(None), "未設定は既定 on");
        assert!(gate_bypass_from_value(Some("")), "空は「未設定」と同じ");
        assert!(gate_bypass_from_value(Some("1")));
        assert!(gate_bypass_from_value(Some("yes")));
        // 明示 off だけ従来
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!gate_bypass_from_value(Some(v)), "{v}");
        }
        // lru は迂回しない (P45 は LRU 時代の門。切り戻しでそのまま要る)
        assert!(!gate_bypass(0.5, CachePolicy::Lru, None), "lru は従来どおり");
        assert!(gate_bypass(0.5, CachePolicy::TinyLfu, None), "tinylfu は迂回");
        assert!(
            !gate_bypass(0.5, CachePolicy::TinyLfu, Some("0")),
            "env で切り戻せる"
        );
        // min_hit 0 は「常に GPU」なので、迂回の出番は無い (ゲート自体が無効)
        assert!(!gate_bypass(0.0, CachePolicy::TinyLfu, None));
    }

    /// task 830: TinyLFU の下の低ヒット率 (0.3) で、迂回が有ると GPU 固定・
    /// 無いと CPU に落ちる。迂回の計数が増えることも見る (発火の証拠)。
    #[test]
    fn gate_bypass_keeps_gpu_at_tinylfu_hit_rate() {
        let feed = |bypass: bool| {
            let mut g = ExpertGate::new(GateConfig {
                min_hit: 0.5,
                window: 64,
                probe_every: 8,
            })
            .with_bypass(bypass);
            for _ in 0..GATE_WINDOW_TOKENS {
                g.record(3, 10); // 1 サンプル = ヒット率 0.3 (TinyLFU の典型)
                g.decide(0, Some(4096));
            }
            g
        };
        // 従来 (迂回なし): ヒット率 0.3 < 0.5 で CPU に倒れ、8 トークンに 1 回だけ probe
        let legacy = feed(false);
        assert_eq!(legacy.hit_rate(), Some(0.3));
        let (gpu, cpu, probe, bypass) = legacy.decision_counts();
        assert_eq!(
            (gpu, cpu, probe, bypass),
            (0, 56, 8, 0),
            "従来は CPU に倒れる (64 トークン中 56 が CPU / 8 が probe)"
        );
        // 迂回あり: 同じヒット率でも GPU のまま。サンプルは溜まる (診断用)
        let mut tinylfu = feed(true);
        assert_eq!(tinylfu.hit_rate(), Some(0.3), "ヒット率の計測は続く");
        assert_eq!(tinylfu.samples(), GATE_WINDOW_TOKENS);
        let (gpu, cpu, probe, bypass) = tinylfu.decision_counts();
        assert_eq!((gpu, cpu, probe, bypass), (0, 0, 0, 64), "迂回が全てのトークンで効く");
        // さらに 100 トークン回しても CPU / probe は 0 のまま
        for _ in 0..100 {
            tinylfu.record(0, 10);
            assert_eq!(tinylfu.decide(0, Some(4096)), GateDecision::Gpu);
        }
        let (_, cpu, probe, bypass) = tinylfu.decision_counts();
        assert_eq!((cpu, probe, bypass), (0, 0, 164));
        let line = tinylfu.stats_line();
        assert!(line.contains("bypass=1"), "{line}");
        assert!(line.contains("bypass_gpu=164"), "{line}");
        // 内訳はリクエスト終端で 0 に戻る
        tinylfu.reset_decision_counts();
        assert_eq!(tinylfu.decision_counts(), (0, 0, 0, 0));
    }

    /// task 830: 迂回していても「積む量が読めない」は fail-safe で CPU のまま。
    #[test]
    fn gate_bypass_keeps_unknown_h2d_cpu() {
        let mut g = ExpertGate::new(GateConfig::default()).with_bypass(true);
        assert_eq!(g.decide(0, None), GateDecision::Cpu, "見積り不能は CPU");
        assert_eq!(g.decide(0, Some(1)), GateDecision::Gpu);
    }

    /// task 268: 事前ロードのバイト数が K 系 / legacy 型でも求まること。
    ///
    /// UD-Q4_K_XL の実形 (hidden 2560 / expert FF 640、gate/up = Q4_K、
    /// down = Q5_1) で 1 本 = 3,072,000 B。`bytes()` が型で落ちると
    /// 起動プランが VRAM に 1 本も載せられない (t263c でそう読めた)。
    #[cfg(feature = "cuda")]
    #[test]
    fn plan_bytes_cover_k_and_legacy_types() {
        use crate::kquant::GgmlType as T;
        let ud = [
            ExpertShape {
                ty: T::Q4K,
                k: 2560,
                n: 640,
            },
            ExpertShape {
                ty: T::Q4K,
                k: 2560,
                n: 640,
            },
            ExpertShape {
                ty: T::Q5_1,
                k: 640,
                n: 2560,
            },
        ];
        let sizes: Vec<usize> = ud.iter().map(|s| s.bytes().expect("K 系で求まる")).collect();
        // Q4_K: 2560/256 * 144 = 1440 B/行 * 640 = 921,600
        assert_eq!(sizes[0], 921_600);
        assert_eq!(sizes[1], 921_600);
        // Q5_1: 640/32 * 24 = 480 B/行 * 2560 = 1,228,800
        assert_eq!(sizes[2], 1_228_800);
        assert_eq!(sizes.iter().sum::<usize>(), 3_072_000);
        // Q5_K / Q8_0 も同じ入口で求まる (legacy 4 型。k は型のブロックで割り切る)
        for ty in [T::Q5K, T::Q8_0, T::Q5_1] {
            let s = ExpertShape {
                ty,
                k: 2560,
                n: 640,
            };
            assert!(s.bytes().is_ok(), "{ty:?} のバイト数が求まらない");
        }
        // 端数 (ブロックで割り切れない) は今までどおり Err (fail closed)
        let bad = ExpertShape {
            ty: T::Q4K,
            k: 640,
            n: 2560,
        };
        assert!(bad.bytes().is_err(), "Q4_K の 640 は 256 で割り切れない");
    }

    // ---- task 794: 頻度ゲート (TinyLFU) の挙動 ----------------------------

    /// 決定的な疑似乱数 (テストで同じトレースを再現する)。
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut z = self.0 ^ (self.0 >> 33);
            z = z.wrapping_mul(0xff51afd7ed558ccd);
            z ^= z >> 33;
            z
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Zipf(alpha) に従う 0..n の鍵を 1 つ返す (累積分布を毎回引く素朴版)。
    struct Zipf {
        cdf: Vec<f64>,
    }
    impl Zipf {
        fn new(n: usize, alpha: f64) -> Self {
            let mut cdf = Vec::with_capacity(n);
            let mut acc = 0.0;
            for i in 1..=n {
                acc += 1.0 / (i as f64).powf(alpha);
                cdf.push(acc);
            }
            for v in cdf.iter_mut() {
                *v /= acc;
            }
            Zipf { cdf }
        }
        fn sample(&self, r: f64) -> u16 {
            let i = self.cdf.partition_point(|&c| c < r);
            i.min(self.cdf.len() - 1) as u16
        }
    }

    /// 1 本 = 100 バイトの模擬キャッシュでトレースを流す。
    /// 戻り値は (ヒット数, 載せた本数 = H2D 回数, 頻度ゲートで断った回数)。
    fn run_trace(policy: CachePolicy, cap_slots: usize, trace: &[u16]) -> (u64, u64, u64) {
        let mut c: VramLru<u16, ()> = VramLru::with_policy(cap_slots * 100, policy);
        let (mut hits, mut adm) = (0u64, 0u64);
        for &k in trace {
            if c.get_mut(&k).is_some() {
                hits += 1;
                continue;
            }
            if c.make_room_for(&k, 100).is_ok() {
                c.insert(k, 100, ());
                adm += 1;
            }
        }
        (hits, adm, c.stats().admission_rejects)
    }

    /// Zipf のトレース (純粋) と、prefill の 1 回読みに相当する冷たい鍵を
    /// 混ぜたトレース。後者は「1 回だけ使う expert が温かい expert を押し出す」
    /// 状況そのもの。
    fn zipf_traces(n: usize, len: usize, cold: usize) -> (Vec<u16>, Vec<u16>) {
        let z = Zipf::new(n, 1.1);
        let mut rng = Rng(0x1234_5678_9abc_def0);
        let mut pure = Vec::with_capacity(len);
        let mut mixed = Vec::with_capacity(len);
        let cold_base = n as u16;
        for i in 0..len {
            let k = z.sample(rng.unit());
            pure.push(k);
            // 4 回に 1 回は「そのトークンだけ引かれる冷たい expert」を挟む
            if i % 4 == 3 {
                mixed.push(cold_base + (rng.next() % cold as u64) as u16);
            } else {
                mixed.push(k);
            }
        }
        (pure, mixed)
    }

    /// 純粋な Zipf では、どの予算でも TinyLFU は LRU に負けない。
    #[test]
    fn tinylfu_not_worse_than_lru_on_zipf() {
        let (pure, _) = zipf_traces(512, 120_000, 512);
        for pct in [20usize, 35, 50] {
            let cap = 512 * pct / 100;
            let (hl, al, _) = run_trace(CachePolicy::Lru, cap, &pure);
            let (ht, at, rej) = run_trace(CachePolicy::TinyLfu, cap, &pure);
            eprintln!(
                "zipf pct={pct} cap={cap}: lru hits={hl} adm={al} / tinylfu hits={ht} adm={at} rej={rej}"
            );
            assert!(
                ht * 100 >= hl * 97,
                "pct={pct}: tinylfu {ht} が lru {hl} より 3% 以上悪い"
            );
        }
    }

    /// 冷たい鍵 (prefill の 1 回読み) が混ざると、頻度ゲートが温かい集合を守る。
    #[test]
    fn tinylfu_protects_hot_set_under_cold_pollution() {
        let (_, mixed) = zipf_traces(512, 120_000, 4096);
        for pct in [20usize, 35, 50] {
            let cap = 512 * pct / 100;
            let (hl, al, _) = run_trace(CachePolicy::Lru, cap, &mixed);
            let (ht, at, rej) = run_trace(CachePolicy::TinyLfu, cap, &mixed);
            eprintln!(
                "mixed pct={pct} cap={cap}: lru hits={hl} adm={al} / tinylfu hits={ht} adm={at} rej={rej}"
            );
            assert!(rej > 0, "pct={pct}: 頻度ゲートが 1 回も発火していない");
            assert!(
                ht > hl,
                "pct={pct}: tinylfu のヒット数 {ht} が lru {hl} を上回らない"
            );
            assert!(
                at < al,
                "pct={pct}: tinylfu の載せ替え {at} が lru {al} より少なくない"
            );
        }
    }

    /// `VramLru::new` (env を見ない方) は従来の LRU で、sketch も空。
    #[test]
    fn new_without_policy_is_plain_lru() {
        let mut c: VramLru<u8, usize> = VramLru::new(300);
        assert_eq!(c.policy(), CachePolicy::Lru);
        for i in 0..3u8 {
            c.make_room(100).unwrap();
            c.insert(i, 100, i as usize);
        }
        c.get_mut(&0);
        let ev = c.make_room(100).unwrap();
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, 1, "LRU は最終使用が古い 1 を落とす");
        assert_eq!(c.stats().admission_rejects, 0);
        assert_eq!(c.freq_sketch().additions(), 0, "lru では sketch に触らない");
    }

    /// 頻度ゲート: 温かい 1 本は、1 回だけの候補に押し出されない。
    #[test]
    fn tinylfu_rejects_one_off_candidate() {
        let mut c: VramLru<u8, usize> = VramLru::with_policy(300, CachePolicy::TinyLfu);
        for i in 0..3u8 {
            c.make_room_for(&i, 100).unwrap();
            c.insert(i, 100, i as usize);
        }
        // 0 を 8 回、1 を 3 回、2 を 5 回使う (推定頻度 9 / 4 / 6 まで上がる)
        for _ in 0..8 {
            assert!(c.get_mut(&0).is_some());
        }
        for _ in 0..3 {
            assert!(c.get_mut(&1).is_some());
        }
        for _ in 0..5 {
            assert!(c.get_mut(&2).is_some());
        }
        assert_eq!(c.eviction_order(), vec![1, 2, 0], "頻度 4 が先、頻度 9 が最後");
        // 温かい集合 (推定 4 以上) に、初出の鍵 7 (推定 1) を載せ替えようとすると断る。
        let err = c.make_room_for(&7, 100).unwrap_err();
        assert!(
            matches!(err, LruError::Rejected { key_freq, victim_freq } if key_freq < victim_freq),
            "{err:?}"
        );
        assert_eq!(c.len(), 3, "断ったら 1 本も追い出さない");
        assert_eq!(c.stats().admission_rejects, 1);
        assert_eq!(c.used_bytes(), 300);
        assert!(c.get_mut(&0).is_some(), "温かい 0 は生きている");
        assert!(c.get_mut(&1).is_some(), "温かい 1 は生きている");
    }

    /// 追い出しは「頻度が最小 → 同点は古い」順 (LRU と違う順になる例)。
    #[test]
    fn tinylfu_victim_is_coldest_not_oldest() {
        let mut c: VramLru<u8, usize> = VramLru::with_policy(300, CachePolicy::TinyLfu);
        for i in 0..3u8 {
            c.make_room_for(&i, 100).unwrap();
            c.insert(i, 100, i as usize);
        }
        // 0 は最古だが 6 回使って温かい。2 は最新だが 1 回しか使っていない。
        for _ in 0..6 {
            c.get_mut(&0);
        }
        assert_eq!(c.eviction_order(), vec![1, 2, 0], "頻度 1 が先、0 は最後");
        let ev = c.make_room_for(&5, 100).unwrap();
        // 断られない (候補 1 >= 犠牲者 1) ので 1 本落ちる。
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, 1, "最古ではなく頻度が最小の 1");
        assert!(c.get_mut(&0).is_some(), "最古でも温かい 0 は残る");
    }

    // -----------------------------------------------------------------
    // task 907: 12-16 GiB の VRAM と 32-64 GiB の RAM が同時に詰まったとき
    // -----------------------------------------------------------------

    /// 12 / 16 GiB の VRAM 予算で 27B の decode 列 (48 層 × top-10) を回しても
    /// `used + pinned <= cap` が崩れない (頻度ゲートが断っても会計は動かない)。
    ///
    /// RAM tier (32-64 GiB) は別の予算・別のストアなので、ここには一切効かない
    /// (`budget_from_parts` の `expert_cap` は VRAM のぶんだけ)。
    #[test]
    fn task907_vram_budget_holds_under_12_to_16_gib_pressure() {
        for cap_gib in [12usize, 16] {
            let cap = cap_gib << 30;
            let per = 3 * 1024 * 1024; // 1 本 3 MiB
            let mut c: VramLru<ExpertKey, u64> =
                VramLru::with_policy(cap, CachePolicy::TinyLfu);
            let mut inserts = 0u64;
            for tok in 0..120u64 {
                for l in 0..48u16 {
                    for j in 0..10u64 {
                        let e = ((tok * 131 + l as u64 * 17 + j * 7) % 256) as u16;
                        let key = ExpertKey { layer: l, expert: e };
                        if c.get_mut(&key).is_some() {
                            continue;
                        }
                        // 断られたら CPU 経路へ落ちる (1 本も追い出さない)。
                        let Ok(ev) = c.make_room_for(&key, per) else {
                            continue;
                        };
                        drop(ev);
                        c.insert(key, per, inserts);
                        inserts += 1;
                        assert!(
                            c.total_bytes() <= cap,
                            "cap {cap_gib} GiB: {} > {cap}",
                            c.total_bytes()
                        );
                    }
                }
            }
            assert!(c.stats().evictions > 0, "cap {cap_gib} GiB: 追い出しが無い");
            assert!(
                c.stats().admission_rejects > 0,
                "cap {cap_gib} GiB: 頻度ゲートが 1 度も断らない"
            );
            let real: usize = c.entries.values().map(|s| s.bytes).sum();
            assert_eq!(c.used_bytes(), real, "used_bytes が実体と合わない");
            assert_eq!(c.pinned_bytes(), 0, "外部予約が残っている");
        }
    }

    /// 16 GiB の予算で prefill の外部予約 (1.5 GiB) を 100 回 借りて返しても、
    /// `pinned` が漏れず `used` を二重に数えない。
    #[test]
    fn task907_pinned_reservations_do_not_double_count() {
        let cap = 16usize << 30;
        let per = 3 * 1024 * 1024;
        let mut c: VramLru<ExpertKey, u64> = VramLru::with_policy(cap, CachePolicy::Lru);
        // decode ぶん 4,096 本 (12 GiB) を載せる。
        for i in 0..4_096u64 {
            let key = ExpertKey {
                layer: (i / 256) as u16,
                expert: (i % 256) as u16,
            };
            let ev = c.make_room(per).unwrap();
            drop(ev);
            c.insert(key, per, i);
        }
        let pinned_want = 1536usize << 20; // 1.5 GiB
        let mut used_after_first = None;
        for round in 0..100 {
            let ev = c.reserve_pinned(pinned_want).expect("予約できる");
            assert_eq!(c.pinned_bytes(), pinned_want, "round {round}: 予約量が違う");
            assert!(c.total_bytes() <= cap, "round {round}: 予算超過");
            assert_eq!(ev.len(), 0, "round {round}: 12+1.5 GiB は上限内");
            drop(ev);
            c.release_pinned(pinned_want);
            assert_eq!(c.pinned_bytes(), 0, "round {round}: 返却漏れ");
            assert_eq!(
                c.total_bytes(),
                c.used_bytes(),
                "round {round}: used と pinned の二重計上"
            );
            match used_after_first {
                None => used_after_first = Some(c.used_bytes()),
                Some(u) => assert_eq!(c.used_bytes(), u, "round {round}: 会計が動いた"),
            }
        }
        // 二重返却しても予算は増えない (pinned は 0 で止まる)。
        c.release_pinned(1 << 30);
        assert_eq!(c.pinned_bytes(), 0);
        assert_eq!(c.cap_bytes(), cap, "返却で上限が動いた");
    }

    // -----------------------------------------------------------------
    // task 1592: 追い出しの会計不変条件 (GPU 無しで回る範囲)
    // -----------------------------------------------------------------

    /// どの追い出し経路を通っても会計が崩れないことを、操作のたびに確かめる。
    ///
    /// 不変条件:
    /// - `used_bytes` = entries の bytes 合計 (会計と実体の一致)
    /// - `len` = entries.len()
    /// - `used + pinned <= cap`
    /// - `stats.evictions` = 実際に entries から消えた本数 (拒否は数えない)
    /// - `stats.misses` = insert 回数、`stats.hits` = get_mut が当たった回数
    #[test]
    fn task1592_eviction_accounting_is_exact_across_all_paths() {
        let cap = 4 * 1024usize;
        let per = 256usize;
        let mut c: VramLru<u16, usize> = VramLru::with_policy(cap, CachePolicy::TinyLfu);
        let mut inserted = 0u64;
        let mut evicted = 0u64;
        let mut hits = 0u64;

        fn check(
            c: &VramLru<u16, usize>,
            evicted: u64,
            inserted: u64,
            hits: u64,
            ctx: &str,
        ) {
            let real: usize = c.entries.values().map(|s| s.bytes).sum();
            assert_eq!(c.used_bytes(), real, "{ctx}: used_bytes が実体と違う");
            assert_eq!(c.len(), c.entries.len(), "{ctx}: len が実体と違う");
            assert!(
                c.total_bytes() <= c.cap_bytes(),
                "{ctx}: 予算超過 {} > {}",
                c.total_bytes(),
                c.cap_bytes()
            );
            assert_eq!(
                c.stats().evictions,
                evicted,
                "{ctx}: evictions が実削除と違う"
            );
            assert_eq!(
                c.stats().misses,
                inserted,
                "{ctx}: misses が insert 回数と違う"
            );
            assert_eq!(c.stats().hits, hits, "{ctx}: hits が当たり回数と違う");
        }

        // 16 本で満杯 (4096 B)。
        for i in 0..16u16 {
            let ev = c.make_room_for(&i, per).expect("満杯まで載る");
            assert!(ev.is_empty(), "満杯前なのに追い出した");
            drop(ev);
            c.insert(i, per, i as usize);
            inserted += 1;
        }
        check(&c, evicted, inserted, hits, "fill");

        // ヒットは最終使用だけ動かす。
        assert!(c.get_mut(&3).is_some());
        hits += 1;
        check(&c, evicted, inserted, hits, "hit");

        // make_room_for: 1 本追い出して載せる。
        let ev = c.make_room_for(&100, per).expect("1 本追い出して載る");
        assert_eq!(ev.len(), 1, "満杯で 1 本だけ追い出す");
        evicted += ev.len() as u64;
        drop(ev);
        c.insert(100, per, 100);
        inserted += 1;
        check(&c, evicted, inserted, hits, "make_room_for+insert");

        // remove は追い出しではない (evictions を増やさない)。
        assert!(c.remove(&5).is_some());
        check(&c, evicted, inserted, hits, "remove");

        // 外部予約は予算に収まるまで追い出す。
        let ev = c.reserve_pinned(512).expect("予約できる");
        evicted += ev.len() as u64;
        drop(ev);
        assert_eq!(c.pinned_bytes(), 512);
        check(&c, evicted, inserted, hits, "reserve_pinned");
        c.release_pinned(512);
        assert_eq!(c.pinned_bytes(), 0);
        check(&c, evicted, inserted, hits, "release_pinned");

        // 上限を下げて trim (冷たい順)。
        c.set_cap(2 * 1024);
        let ev = c.trim_to_cap();
        evicted += ev.len() as u64;
        drop(ev);
        check(&c, evicted, inserted, hits, "trim_to_cap");
        c.set_cap(cap);
        check(&c, evicted, inserted, hits, "set_cap back");

        // 実メモリ都合の全追い出しは必要量で止まる。
        let ev = c.evict_until_free(700);
        evicted += ev.len() as u64;
        drop(ev);
        check(&c, evicted, inserted, hits, "evict_until_free");

        // 頻度ゲートは断るか載せるかのどちらでも、会計は上の不変条件のまま。
        match c.make_room_for(&200, per) {
            Ok(ev) => {
                evicted += ev.len() as u64;
                drop(ev);
                c.insert(200, per, 200);
                inserted += 1;
            }
            Err(LruError::Rejected { .. }) => {
                assert_eq!(c.stats().admission_rejects, 1);
            }
            Err(e) => panic!("予算内の候補が TooBig になった: {e}"),
        }
        check(&c, evicted, inserted, hits, "admission decision");
    }

    /// 頻度ゲートが断った回は 1 バイトも動かない (載せ替え = thrash を起こさない)。
    ///
    /// 温かい 3 本に、初出の冷たい鍵を繰り返しぶつけても、entries・used・
    /// evictions は不変で、`admission_rejects` だけが増える。
    #[test]
    fn task1592_rejected_admission_never_evicts_or_moves_bytes() {
        let mut c: VramLru<u16, usize> = VramLru::with_policy(300, CachePolicy::TinyLfu);
        for i in 0..3u16 {
            let ev = c.make_room_for(&i, 100).expect("載る");
            assert!(ev.is_empty());
            drop(ev);
            c.insert(i, 100, i as usize);
        }
        for _ in 0..8 {
            assert!(c.get_mut(&0).is_some());
        }
        for _ in 0..5 {
            assert!(c.get_mut(&1).is_some());
        }
        for _ in 0..6 {
            assert!(c.get_mut(&2).is_some());
        }
        let before = (
            c.used_bytes(),
            c.len(),
            c.stats().evictions,
            c.lru_keys(),
            c.stats().admission_rejects,
        );
        let additions = c.freq_sketch().additions();

        for round in 0..50u16 {
            let err = c
                .make_room_for(&(100 + round), 100)
                .expect_err("冷たい候補は断られる");
            assert!(
                matches!(err, LruError::Rejected { key_freq, victim_freq } if key_freq < victim_freq),
                "round {round}: {err:?}"
            );
            assert_eq!(c.used_bytes(), before.0, "round {round}: used が動いた");
            assert_eq!(c.len(), before.1, "round {round}: 本数が動いた");
            assert_eq!(
                c.stats().evictions,
                before.2,
                "round {round}: 断ったのに追い出した"
            );
            assert_eq!(c.lru_keys(), before.3, "round {round}: 中身が入れ替わった");
        }
        assert_eq!(c.stats().admission_rejects, before.4 + 50);
        assert!(
            c.freq_sketch().additions() > additions,
            "候補の頻度を加算していない (ゲートが発火していない)"
        );
        for k in 0..3u16 {
            assert!(c.get_mut(&k).is_some(), "温かい {k} が消えた");
        }
    }

    /// 22 GiB 予算・1 本 3 MiB で、decode の温かい集合を埋めたあとに
    /// 「prefill / 長文で 1 回だけ引かれる冷たい expert」を全層ぶん流す。
    ///
    /// 既定の TinyLfu は cold 走査のほぼ全部を拒否する (実測 89/4,779 = 1.86%)。
    /// 切り戻しの LRU は同じトレースで温かい集合を総入れ替えする。両方を同じ
    /// テストで回して、「頻度ゲートが thrash を防いでいる」ことを evictions の差で示す。
    #[test]
    fn task1592_tinylfu_prevents_22gib_cold_scan_thrash() {
        const LAYERS: u16 = 48;
        const ALL: u16 = 256;
        // 22 GiB / 1 本 3 MiB = 7,509 本。48 層へ 157/156 本ずつ配ると
        // 21 x 157 + 27 x 156 = 7,509 本 = 22,527 MiB (空き 1 MiB < 1 本)。
        const HOT_LOW: u16 = 156;
        const HOT_HIGH_LAYERS: u16 = 21;
        let hot_of = |l: u16| {
            if l < HOT_HIGH_LAYERS {
                HOT_LOW + 1
            } else {
                HOT_LOW
            }
        };
        let cap = 22usize << 30;
        let per = 3 * 1024 * 1024;
        let total_hot: u16 = (0..LAYERS).map(hot_of).sum();
        let total_cold: u16 = (0..LAYERS).map(|l| ALL - hot_of(l)).sum();
        assert_eq!(total_hot, 7_509, "22 GiB / 3 MiB の本数");
        let hot_keys = |l: u16, e: u16| ExpertKey { layer: l, expert: e };

        // --- 既定 (TinyLfu) ---
        let mut c: VramLru<ExpertKey, ()> = VramLru::with_policy(cap, CachePolicy::TinyLfu);
        for l in 0..LAYERS {
            for e in 0..hot_of(l) {
                let k = hot_keys(l, e);
                let ev = c.make_room_for(&k, per).expect("温かい集合は載る");
                assert!(ev.is_empty(), "温かい集合の充填で追い出した");
                drop(ev);
                c.insert(k, per, ());
            }
        }
        assert_eq!(c.len() as u16, total_hot);
        assert!(c.total_bytes() <= cap);
        assert!(
            c.cap_bytes() - c.used_bytes() < per,
            "空きが 1 本ぶん以上あるとゲートが掛からない"
        );
        assert_eq!(c.stats().evictions, 0, "充填で追い出した");
        // 温める (8K の decode で何度も使われ、4 bit カウンタが飽和する想定)。
        for _ in 0..14 {
            for l in 0..LAYERS {
                for e in 0..hot_of(l) {
                    assert!(c.get_mut(&hot_keys(l, e)).is_some());
                }
            }
        }
        let used_before = c.used_bytes();

        // 冷たい 1 回読み (prefill の走査) を全層ぶん。
        //
        // 頻度 sketch は count-min なので、衝突で冷たい候補の推定値が温かい
        // 犠牲者と同点まで上がる回が少数出る (同点は「載せてよい」)。その回だけ
        // 1 本入れ替わる。thrash と言えるのは「走査のたびに温かい集合が総入れ替え」
        // の状態なので、ここでは入った本数が走査の 5% 以下 (実測 1.86%) である
        // ことを固定する。
        let mut rejected = 0u64;
        let mut admitted = 0u64;
        let mut evicted_hot = std::collections::HashSet::new();
        for l in 0..LAYERS {
            for e in hot_of(l)..ALL {
                let k = hot_keys(l, e);
                assert!(c.get_mut(&k).is_none(), "冷たい鍵が常駐していた");
                match c.make_room_for(&k, per) {
                    Err(LruError::Rejected { .. }) => rejected += 1,
                    Ok(ev) => {
                        assert_eq!(ev.len(), 1, "1 本ずつしか追い出さない");
                        evicted_hot.extend(ev.iter().map(|(k, _)| *k));
                        admitted += 1;
                        drop(ev);
                        c.insert(k, per, ());
                    }
                    Err(e) => panic!("予算内の候補が TooBig になった: {e}"),
                }
            }
        }
        assert_eq!(
            rejected + admitted,
            total_cold as u64,
            "冷たい走査の候補数が合わない"
        );
        assert_eq!(c.stats().evictions, admitted, "追い出し = 入った本数");
        assert_eq!(c.used_bytes(), used_before, "冷たい走査で used が動いた");
        assert_eq!(c.len() as u16, total_hot, "常駐数が予算の本数と違う");
        assert!(
            admitted * 20 <= total_cold as u64,
            "22 GiB で冷たい走査 {} 本のうち {admitted} 本が温かい expert を押し出した",
            total_cold
        );
        // 押し出されなかった温かい expert は全部ヒットする。
        let mut sampled = 0u64;
        for l in (0..LAYERS).step_by(7) {
            for e in (0..hot_of(l)).step_by(11) {
                let k = hot_keys(l, e);
                if evicted_hot.contains(&k) {
                    continue;
                }
                assert!(c.get_mut(&k).is_some(), "温かい ({l},{e}) が押し出された");
                sampled += 1;
            }
        }
        assert!(sampled > 0, "温かい集合のサンプルが 0 本");

        // --- 切り戻し (LRU): 同じトレースで追い出しが起きる ---
        let mut lru: VramLru<ExpertKey, ()> = VramLru::with_policy(cap, CachePolicy::Lru);
        for l in 0..LAYERS {
            for e in 0..hot_of(l) {
                let k = hot_keys(l, e);
                let ev = lru.make_room(per).expect("載る");
                assert!(ev.is_empty());
                drop(ev);
                lru.insert(k, per, ());
            }
        }
        for _ in 0..14 {
            for l in 0..LAYERS {
                for e in 0..hot_of(l) {
                    assert!(lru.get_mut(&hot_keys(l, e)).is_some());
                }
            }
        }
        let mut cold = 0u64;
        for l in 0..LAYERS {
            for e in hot_of(l)..ALL {
                let k = hot_keys(l, e);
                let ev = lru.make_room(per).expect("LRU は追い出して載せる");
                assert_eq!(ev.len(), 1, "1 本ずつしか追い出さない");
                drop(ev);
                lru.insert(k, per, ());
                cold += 1;
            }
        }
        assert_eq!(cold, total_cold as u64);
        assert_eq!(lru.stats().evictions, cold, "LRU の追い出し回数");
        assert!(
            admitted * 10 < cold,
            "TinyLfu の追い出し {admitted} が LRU {cold} に対して多すぎる"
        );
        assert!(
            lru.peek(&hot_keys(0, 0)).is_none(),
            "LRU が最初の温かい expert を押し出していない"
        );
        assert_eq!(
            lru.len() as u16,
            total_hot,
            "LRU の常駐数が予算の本数と違う"
        );
    }

    // -------------------------------------------------------------------
    // task 3867: 犠牲者の抽選 (`DENNO_DEC_LRU_SAMPLE`)
    // -------------------------------------------------------------------

    /// `sample == 0` は従来どおり全件走査で「頻度最小 -> 最古」の 1 本。
    #[test]
    fn victim_sample_zero_is_exact_scan() {
        let mut c: VramLru<u16, ()> = VramLru::with_policy_sample(1000, CachePolicy::TinyLfu, 0);
        assert_eq!(c.victim_sample(), 0);
        for k in 0..10u16 {
            c.make_room(100).unwrap();
            c.insert(k, 100, ());
        }
        // 3 を温める (頻度 5)。残りは頻度 1。
        for _ in 0..5 {
            c.get_mut(&3);
        }
        // 最古 = 0 が犠牲者 (頻度 1 の同点は last_use の小さい方)。
        assert_eq!(c.victim(), Some(0));
        assert_eq!(c.victim(), Some(0), "走査は状態を変えない (rng も動かさない)");
    }

    /// 抽選でも犠牲者は必ず常駐している 1 本で、同じ系列なら同じ結果になる。
    #[test]
    fn victim_sample_is_present_and_deterministic() {
        let build = || {
            let mut c: VramLru<u16, ()> =
                VramLru::with_policy_sample(10_000, CachePolicy::TinyLfu, 8);
            for k in 0..200u16 {
                c.make_room(10).unwrap();
                c.insert(k, 10, ());
            }
            c
        };
        let mut a = build();
        let mut b = build();
        for _ in 0..16 {
            let va = a.victim().expect("空でない");
            let vb = b.victim().expect("空でない");
            assert_eq!(va, vb, "同じ系列なら同じ犠牲者 (決定的)");
            assert!(a.peek(&va).is_some(), "犠牲者は常駐している");
        }
    }

    /// 抽選本数が常駐数以上なら全件走査と同じ 1 本になる。
    #[test]
    fn victim_sample_covers_all_matches_exact() {
        let mut exact: VramLru<u16, ()> = VramLru::with_policy_sample(1000, CachePolicy::TinyLfu, 0);
        let mut sampled: VramLru<u16, ()> =
            VramLru::with_policy_sample(1000, CachePolicy::TinyLfu, 64);
        for k in 0..20u16 {
            for c in [&mut exact, &mut sampled] {
                c.make_room(50).unwrap();
                c.insert(k, 50, ());
            }
        }
        for _ in 0..3 {
            exact.get_mut(&7);
            sampled.get_mut(&7);
        }
        assert_eq!(exact.victim(), sampled.victim(), "全件が母集団なら同じ");
    }

    /// 母集団は挿入で伸び、消えた鍵は飛ばし、実体の 2 倍 + 64 で組み直す。
    #[test]
    fn victim_ring_stays_bounded_and_skips_removed() {
        let mut c: VramLru<u16, ()> = VramLru::with_policy_sample(10_000, CachePolicy::Lru, 4);
        for k in 0..500u16 {
            c.make_room(10).unwrap();
            c.insert(k, 10, ());
        }
        assert!(c.ring.len() <= c.entries.len() * 2 + 64, "母集団が伸び続けない");
        // 前半を消す。抽選は消えた鍵を飛ばして常駐している 1 本を返す。
        for k in 0..250u16 {
            c.remove(&k);
        }
        for _ in 0..8 {
            let v = c.victim().expect("常駐は残っている");
            assert!(c.peek(&v).is_some(), "消えた鍵を犠牲者にしない");
        }
    }

    /// 抽選経路でも `make_room_for` は予算内に収め、追い出しを数える。
    #[test]
    fn make_room_for_with_sampling_evicts_and_fits() {
        let mut c: VramLru<u16, ()> = VramLru::with_policy_sample(1000, CachePolicy::Lru, 8);
        for k in 0..10u16 {
            let ev = c.make_room_for(&k, 100).expect("載る");
            assert!(ev.is_empty());
            c.insert(k, 100, ());
        }
        let ev = c.make_room_for(&99, 100).expect("追い出して載る");
        assert_eq!(ev.len(), 1, "1 本だけ追い出す");
        assert!(c.used_bytes() + 100 <= c.cap_bytes(), "予算内");
        c.insert(99, 100, ());
        assert_eq!(c.len(), 10);
        assert_eq!(c.stats().evictions, 1);
    }

    // ---- task 4420: DENNO_DEC_EXP_HIT2 (decode-hot の保護) ----------------

    /// ゲートの真理値表: 未設定・空は off、明示的な真値だけ on。
    #[test]
    fn dec_exp_hit2_gate_defaults_off() {
        assert!(!dec_exp_hit2_from_value(None));
        assert!(!dec_exp_hit2_from_value(Some("")));
        assert!(!dec_exp_hit2_from_value(Some("0")));
        assert!(!dec_exp_hit2_from_value(Some("off")));
        assert!(!dec_exp_hit2_from_value(Some("false")));
        assert!(!dec_exp_hit2_from_value(Some("no")));
        for v in ["1", "on", "true", "yes", " 1 "] {
            assert!(dec_exp_hit2_from_value(Some(v)), "{v:?} は on");
        }
        assert!(!DEFAULT_DEC_EXP_HIT2, "既定は off");
    }

    /// 保護 off では hot の印を 1 つも付けない (従来と 1 バイトも変わらない)。
    #[test]
    fn dec_hot_is_inert_when_protect_is_off() {
        let mut c: VramLru<u16, ()> = VramLru::with_policy_sample(300, CachePolicy::Lru, 0);
        assert!(!c.dec_protect());
        c.insert(1, 100, ());
        c.insert(2, 100, ());
        assert!(c.get_mut(&1).is_some());
        assert_eq!(c.hot_stats(), (0, 0, 0), "off では印を付けない");
        // 犠牲者は従来どおり最古 (2 を触っていないので 2 が最古)。
        assert_eq!(c.victim(), Some(2));
    }

    /// 保護 on: decode で触った 1 本は、あとから来た候補の追い出しで残る。
    #[test]
    fn dec_hot_survives_eviction_pressure() {
        let mut c: VramLru<u16, ()> =
            VramLru::with_policy_sample(300, CachePolicy::Lru, 0).with_dec_protect(true);
        assert!(c.dec_protect());
        c.insert(1, 100, ());
        c.insert(2, 100, ());
        c.insert(3, 100, ());
        // decode の insert も hot なので、まず印を落としてから触る
        // (守る集合を「decode が触った 1 本」に絞る)。
        c.clear_dec_hot();
        // decode が 2 を 3 回使った (hot の印は 1 回目だけ数える)。
        for _ in 0..3 {
            assert!(c.get_mut(&2).is_some());
        }
        let (hot_n, marked, _) = c.hot_stats();
        assert_eq!(hot_n, 1, "hot は 1 本");
        assert!(marked >= 1, "印を付けた回数が 0");
        // 新しい 1 本を載せるための犠牲者は hot でない 1 か 3。
        let ev = c.make_room_for(&9, 100).expect("追い出して載る");
        assert_eq!(ev.len(), 1);
        assert_ne!(ev[0].0, 2, "hot の 2 を追い出した: {ev:?}");
        c.insert(9, 100, ());
        assert!(c.peek(&2).is_some(), "hot の 2 は残る");
        // 新しい 9 も decode の insert なので hot (2 と 9 の 2 本)。
        assert_eq!(c.hot_stats().0, 2, "追い出しで hot の本数は減らない");
        assert_eq!(c.hot_stats().2, 0, "hot しか居ない状況ではない");
    }

    /// hot しか居なければ仕方なく hot を追い出し、`hot_fb` に数える。
    #[test]
    fn dec_hot_falls_back_when_everything_is_hot() {
        let mut c: VramLru<u16, ()> =
            VramLru::with_policy_sample(200, CachePolicy::Lru, 0).with_dec_protect(true);
        c.insert(1, 100, ());
        c.insert(2, 100, ());
        assert!(c.get_mut(&1).is_some());
        assert!(c.get_mut(&2).is_some());
        assert_eq!(c.hot_stats().0, 2);
        let ev = c.make_room_for(&9, 100).expect("追い出して載る");
        assert_eq!(ev.len(), 1, "hot でも 1 本は追い出す");
        assert_eq!(c.hot_stats().2, 1, "hot しか居なかった回数を数える");
        assert_eq!(c.hot_stats().0, 1, "追い出した 1 本ぶん減る");
    }

    /// prefill の入口で印を全消しし、prefill 中は新しい印を付けない。
    #[test]
    fn dec_hot_is_cleared_at_prefill_entry_and_not_marked_inside() {
        let mut c: VramLru<u16, ()> =
            VramLru::with_policy_sample(300, CachePolicy::Lru, 0).with_dec_protect(true);
        c.insert(1, 100, ());
        c.insert(2, 100, ());
        // decode の insert で 2 本とも hot。触っても増えないことを確かめる。
        assert_eq!(c.hot_stats().0, 2);
        assert!(c.get_mut(&1).is_some());
        assert_eq!(c.hot_stats().0, 2);
        {
            let _g = prefill_phase_guard();
            assert!(in_prefill_phase(), "prefill の中");
            // prefill 中に触っても印は付かない (prefill が作業集合を守らない)。
            assert!(c.get_mut(&2).is_some());
            assert_eq!(c.hot_stats().0, 2, "prefill 中は増えない");
        }
        assert!(!in_prefill_phase(), "出口で戻る");
        // 実経路ではガードが CACHE の印を消す。ここでは同じ操作を直接呼ぶ
        // (このテストの LRU は CACHE ではないため)。
        c.clear_dec_hot();
        assert_eq!(c.hot_stats().0, 0, "全消し");
        assert!(c.get_mut(&2).is_some());
        assert_eq!(c.hot_stats().0, 1, "decode に戻れば付く");
    }

    /// decode 中に載せた 1 本も hot (dec-up-w の上げ直しを守る)。
    #[test]
    fn dec_hot_marks_inserted_entries_during_decode() {
        let mut c: VramLru<u16, ()> =
            VramLru::with_policy_sample(300, CachePolicy::Lru, 0).with_dec_protect(true);
        c.insert(1, 100, ());
        assert_eq!(c.hot_stats(), (1, 1, 0), "decode の insert は hot");
        assert!(c.remove(&1).is_some());
        assert_eq!(c.hot_stats().0, 0, "取り除いたら減る");
    }
}
