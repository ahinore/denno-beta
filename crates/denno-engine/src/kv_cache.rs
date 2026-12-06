//! KVキャッシュ。層ごとに連続バッファを保持する (P17e: 需要ベース確保)。
//!
//! 旧実装は `[max_len, kv_dim]` をスロット作成時に全量確保していた
//! (1 スロット = ctx 全幅 × bytes_per_token。Qwen2.5-1.5B で ~1.9GB)。
//! P17e では**初期確保 0** で、書き込み量に応じて全層のバッファを
//! 倍々で成長させる (上限 max_len)。メモリレイアウトは「先頭 len 行が
//! 使用済みの連続バッファ」のままだので、attention を含む数値経路は
//! 旧実装と完全に同一 (ビット一致)。成長時の realloc コピーは既に
//! 書き済みの行を保存する (倍々なので償却 O(1))。
//!
//! A3 (Qwen3.8-27B スケール): GDN 状態スロットを持つ層 (Qwen3.5 の
//! linear_attention 層) は KV を書かないため、バッファ確保・
//! bytes_per_token・snapshot 対象から除外する。27B (64 層 = 48 GDN +
//! 16 full) では KV 実量が 1/4 になる (512KB→128KB B/token)。GDN スロット
//! の無いモデル (llama / gpt2) は従来動作のまま。

pub struct KvCache {
    n_layers: usize,
    kv_dim: usize,
    max_len: usize,
    len: usize,
    /// 確保済みトークン数 (全層共通・倍々成長)
    cap: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// GPU KV ミラー (P17g) のキー。プロセス内で一意 (Clone しないので衝突しない)
    id: u64,
    /// KV 行コンテンツの世代 (s41)。reset / restore で行内容 [0..len) が
    /// 別会話のもので上書きされるたびに加算される。GPU KV ミラーは同一 kv_id
    /// (スロット) を使い回すため、ミラー側が「行 [0..have) はホストと同一内容」
    /// を検証するのに使う (with_mirror_ext の epoch 不一致 → 全層 len/gdn_pos
    /// 無効化)。append (kv_bufs/advance) は内容を壊さないので加算しない。
    epoch: u64,
    /// GDN (Qwen3.5 linear_attention) 層の状態スロット。layer index → (conv, ssm)。
    /// attach_gdn_slot で作られ、reset でゼロに戻る。通常の full attention 層は None。
    gdn: Vec<Option<(Vec<f32>, Vec<f32>)>>,
}

/// task 4134: panic しない容量・長さ操作 (`try_*`) の失敗。
///
/// 厳格な既存 API (`kv_bufs` / `advance` / `truncate`) は従来どおり
/// 不変条件違反を panic で知らせる。0 容量・極小容量の設定や、prefix 復元の
/// 巻き戻し目標が現在長を超えるケースを呼び出し側が**例外にせず**扱えるよう、
/// 同じ検査を `Result` で返す経路を並置する (既定経路の数値・挙動は不変)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheError {
    /// 要求した系列長が `max_len` を超える。
    CapacityExceeded { need: usize, max_len: usize },
    /// `トークン数 × 次元` が `usize` で溢れる (異常な形状)。
    Overflow,
}

impl std::fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KvCacheError::CapacityExceeded { need, max_len } => {
                write!(f, "need {need} > max_len {max_len}")
            }
            KvCacheError::Overflow => write!(f, "トークン数 × 次元が usize で溢れる"),
        }
    }
}

impl std::error::Error for KvCacheError {}

/// task 4134: `try_truncate` の適用結果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncateOutcome {
    /// 指定長へ切り詰めた (`len == 現在長` の no-op を含む)。
    Applied(usize),
    /// 目標が現在長より長かったので現在長へクランプした (状態は無変更)。
    Clamped(usize),
}

/// task 4134: `try_truncate` の失敗。巻き戻し不能な再帰状態を表す。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncateError {
    /// GDN 状態スロットを持つキャッシュは位置を巻き戻せない。
    RewindUnsupported { current: usize, requested: usize },
}

impl std::fmt::Display for TruncateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TruncateError::RewindUnsupported { current, requested } => write!(
                f,
                "GDN 状態スロットを持つキャッシュは巻き戻せない (len {current} -> {requested})"
            ),
        }
    }
}

impl std::error::Error for TruncateError {}

/// KvCache インスタンス ID 採番 (P17g: GPU KV ミラーのキー)
static KV_ID_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl KvCache {
    pub fn new(n_layers: usize, kv_dim: usize, max_len: usize) -> Self {
        Self {
            n_layers,
            kv_dim,
            max_len,
            len: 0,
            cap: 0,
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
            id: KV_ID_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            epoch: 0,
            gdn: vec![None; n_layers],
        }
    }

    /// GDN 層の状態スロットを用意する (Qwen3.5 用)。conv_len = conv_dim*(d_conv-1)、
    /// ssm_len = n_v_heads*head_k_dim*head_v_dim。
    pub fn attach_gdn_slot(&mut self, layer: usize, conv_len: usize, ssm_len: usize) {
        assert!(layer < self.n_layers);
        self.gdn[layer] = Some((vec![0.0; conv_len], vec![0.0; ssm_len]));
        // s131: ホストの状態を差し替えた → デバイス正本は捨てる
        #[cfg(feature = "cuda")]
        crate::cuda::gdn_scan_state_invalidate();
    }

    /// GDN 層の状態 (conv バッファ, SSM 行列) への可変参照。
    /// s131: デバイス正本の GDN 状態をホストへ戻す。ホストの `gdn` を読む
    /// (スナップショット / reset / CPU フォールバック) 直前に必ず呼ぶ。
    pub fn flush_gdn_device_state(&mut self) {
        #[cfg(feature = "cuda")]
        {
            // s141 (Task B7): 受け皿は層ループの**外**で 1 回だけ作り、層ごとに
            // 使い回す (grow-only)。従来は層ごとに `to_vec` で 2 本確保していた。
            let mut stage = crate::cuda::GdnHostStage::new();
            for i in 0..self.gdn.len() {
                if self.gdn[i].is_none() {
                    continue;
                }
                if let Some((conv, ssm)) = crate::cuda::gdn_state_take(self.kv_id(), i, &mut stage)
                {
                    if let Some((hc, hs)) = self.gdn[i].as_mut() {
                        if hc.len() == conv.len() && hs.len() == ssm.len() {
                            hc.copy_from_slice(conv);
                            hs.copy_from_slice(ssm);
                        }
                    }
                }
            }
        }
    }

    pub fn gdn_state_mut(&mut self, layer: usize) -> Option<(&mut [f32], &mut [f32])> {
        match &mut self.gdn[layer] {
            Some((c, s)) => Some((c.as_mut_slice(), s.as_mut_slice())),
            None => None,
        }
    }

    /// GDN 状態スロットへの読み取り専用参照 (P2150: スロット分離の監査用)。
    /// クローンしないので、バッファの同一性 (別スロットとの非エイリアス) を
    /// ポインタで検査できる。状態スロットが無い層は `None`。
    pub fn gdn_state_ref(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        match &self.gdn[layer] {
            Some((c, s)) => Some((c.as_slice(), s.as_slice())),
            None => None,
        }
    }

    /// 層 `layer` が GDN 状態スロットを持つか (task 870: ディスクスナップ
    /// ショットのヘッダ検証用。確保・コピーをせずに判定する)。
    pub fn has_gdn_slot(&self, layer: usize) -> bool {
        self.gdn.get(layer).map(|g| g.is_some()).unwrap_or(false)
    }

    /// GDN 状態スロットの `(conv_len, ssm_len)`。スロットが無ければ `None`
    /// (task 870: スナップショットの形状検証用。クローンしない)。
    pub fn gdn_slot_len(&self, layer: usize) -> Option<(usize, usize)> {
        self.gdn
            .get(layer)
            .and_then(|g| g.as_ref().map(|(c, s)| (c.len(), s.len())))
    }

    /// GPU KV ミラーのキー (P17g)
    pub fn kv_id(&self) -> u64 {
        self.id
    }

    /// KV 行コンテンツの世代 (s41)。with_mirror に渡し、ミラーが前会話の
    /// 行を再利用しないための検証に使う。
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// 行内容を無効化する操作 (reset / restore) で epoch を進める。
    /// truncate は先頭行を保存するため対象外 (ミラーの len > t_total ガードが
    /// 収縮を検出する)。
    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.bump_epoch();
        self.flush_gdn_device_state();
        for g in self.gdn.iter_mut().flatten() {
            g.0.fill(0.0);
            g.1.fill(0.0);
        }
        // s90 (P1-1): ホストの GDN 状態が正に戻った → デバイス常駐の正本を捨てる
        // (`cuda` feature が無いときは常駐も無いので何もしない)。
        #[cfg(feature = "cuda")]
        crate::cuda::gdn_scan_state_invalidate();
        // P2150: スロット再利用の監査。`DENNO_SLOT_AUDIT=1` のときだけ、reset が
        // len と全 GDN 状態を零化し切ったことを検査する (既定 off では分岐 1 回)。
        // 違反は会話をまたぐ状態リークの兆候なので WARN を出す (reset は止めない)。
        if crate::kv_slot_audit::reset_audit_enabled() {
            crate::kv_slot_audit::note_reset_audit();
            if let Err(e) = crate::kv_slot_audit::audit_reset_complete(self) {
                tracing::warn!("[slot-audit] reset 不完全: {e}");
            }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// 層数 (P14: ビューアの層パネル用)。
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// バッファの最大トークン数 (コンテキスト長と一致する)
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// 現在確保済みのトークン数 (P17e: フットプリント計算用)
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// トークンあたりの KV メモリ (K + V、f32)。静的な値
    /// (レイアウトは先頭 len 行使用の連続バッファで不変)。
    /// GDN スロット層は KV を使わないため対象外 (A3)。
    pub fn bytes_per_token(&self) -> usize {
        let kv_layers = self
            .k
            .iter()
            .zip(self.gdn.iter())
            .filter(|(_, g)| g.is_none())
            .count();
        kv_layers
            .saturating_mul(self.kv_dim)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// 全層のバッファを need トークン分まで成長させる (倍々・上限 max_len)。
    /// 既に書き込んだ行は保存される。
    ///
    /// task 4134: 検査と成長を `Result` で返す実体。`ensure` はこれを panic に
    /// 変換するだけの薄いラッパにした (0 容量・極小容量でも `try_*` 経由なら
    /// panic しない)。`new_cap * kv_dim` は checked_mul で溢れを弾く
    /// (release のラップで短いバッファを確保し、len だけ進む事故を防ぐ)。
    fn try_ensure(&mut self, need: usize) -> Result<(), KvCacheError> {
        if need > self.max_len {
            return Err(KvCacheError::CapacityExceeded {
                need,
                max_len: self.max_len,
            });
        }
        if need <= self.cap {
            return Ok(());
        }
        let new_cap = self.max_len.min(need.max(self.cap.saturating_mul(2)));
        let elems = new_cap
            .checked_mul(self.kv_dim)
            .ok_or(KvCacheError::Overflow)?;
        // GDN スロット層は KV を書かないので確保しない (A3)。空 Vec のまま →
        // kv_bufs/kv_bufs_ref が GDN 層で呼ばれないのは呼び出し側契約
        // (qwen35.rs は full_attention 層にのみ書く)。
        for (buf, g) in self.k.iter_mut().zip(self.gdn.iter()) {
            if g.is_some() {
                continue;
            }
            buf.resize(elems, 0.0);
        }
        for (buf, g) in self.v.iter_mut().zip(self.gdn.iter()) {
            if g.is_some() {
                continue;
            }
            buf.resize(elems, 0.0);
        }
        self.cap = new_cap;
        Ok(())
    }

    fn ensure(&mut self, need: usize) {
        if let Err(e) = self.try_ensure(need) {
            panic!("KV cache overflow: {e}");
        }
    }

    /// 層 `layer` の K/V バッファ (分割借用)。続けて n トークン分を
    /// `len` 行目から書き込めるよう、事前に全層の容量を確保する (P17e)。
    pub fn kv_bufs(&mut self, layer: usize, n: usize) -> (&mut [f32], &mut [f32]) {
        self.ensure(self.len.saturating_add(n));
        (&mut self.k[layer], &mut self.v[layer])
    }

    /// task 4134: `kv_bufs` の panic しない版。0 容量・極小容量の設定でも
    /// 容量不足を [`KvCacheError`] として返す (バッファは返さない)。
    pub fn try_kv_bufs(
        &mut self,
        layer: usize,
        n: usize,
    ) -> Result<(&mut [f32], &mut [f32]), KvCacheError> {
        let need = self.len.checked_add(n).ok_or(KvCacheError::Overflow)?;
        self.try_ensure(need)?;
        Ok((&mut self.k[layer], &mut self.v[layer]))
    }

    /// 指定層の K/V バッファ (読み取り専用)。attention など並列タスクから
    /// 各セッションのキャッシュを共有読み込みする際に使う (P10)。
    pub fn kv_bufs_ref(&self, layer: usize) -> (&[f32], &[f32]) {
        (&self.k[layer], &self.v[layer])
    }

    /// 指定層の K バッファ全体 (使用済みは先頭 len 行)。n トークン追記分を確保。
    pub fn k_buf(&mut self, layer: usize, n: usize) -> &mut [f32] {
        self.ensure(self.len.saturating_add(n));
        &mut self.k[layer]
    }

    /// 指定層の V バッファ全体。n トークン追記分を確保。
    pub fn v_buf(&mut self, layer: usize, n: usize) -> &mut [f32] {
        self.ensure(self.len.saturating_add(n));
        &mut self.v[layer]
    }

    /// n トークン書き終わったら進める
    pub fn advance(&mut self, n: usize) {
        if let Err(e) = self.try_advance(n) {
            panic!("KV cache overflow: {e}");
        }
    }

    /// task 4134: `advance` の panic しない版。`max_len` 超過・加算溢れを
    /// [`KvCacheError`] として返し、状態は変えない。
    pub fn try_advance(&mut self, n: usize) -> Result<(), KvCacheError> {
        let need = self.len.checked_add(n).ok_or(KvCacheError::Overflow)?;
        if need > self.max_len {
            return Err(KvCacheError::CapacityExceeded {
                need,
                max_len: self.max_len,
            });
        }
        self.len = need;
        Ok(())
    }

    /// キャッシュを len トークンまで縮める (prefix cache 用)。
    /// 縮められた領域の行は stale になるが、attention は 0..len+n しか
    /// 参照しないため読まれることはない。次の forward で上書きされる。
    ///
    /// P3262: GDN 状態スロットを持つキャッシュ (= 再帰モデル) は巻き戻せない。
    /// GDN の conv/ssm 状態は位置スライスできず「取得時点の系列長」に紐づくので、
    /// KV 行だけ縮めると `len` と SSM 状態の位置が食い違う (以後の forward が
    /// 静かに別計算になる)。engine は recurrent モデルで truncate しない契約
    /// (`install_session` は純拡張のみ live 再利用) だが、API でも塞いでおく。
    /// 同じ長さへの truncate は no-op なので許す。
    pub fn truncate(&mut self, len: usize) {
        match self.try_truncate(len) {
            Ok(TruncateOutcome::Applied(_)) => {}
            Ok(TruncateOutcome::Clamped(current)) => {
                panic!("KV cache truncate: {len} > {current}");
            }
            Err(e) => panic!("KV cache truncate: {e}"),
        }
    }

    /// task 4134: `truncate` の panic しない版。
    ///
    /// - 目標が現在長より長い → 現在長へ**安全にクランプ**して
    ///   [`TruncateOutcome::Clamped`] を返す (状態は無変更。古い LCP から
    ///   巻き戻し目標を計算した場合でも OOB も panic もしない)
    /// - 目標 == 現在長 → no-op ([`TruncateOutcome::Applied`])
    /// - 目標 < 現在長で GDN スロットを持つ → 再帰状態は位置スライスできない
    ///   ため [`TruncateError::RewindUnsupported`] (状態は無変更)
    /// - それ以外 → 切り詰めて [`TruncateOutcome::Applied`]
    pub fn try_truncate(&mut self, len: usize) -> Result<TruncateOutcome, TruncateError> {
        if len > self.len {
            return Ok(TruncateOutcome::Clamped(self.len));
        }
        if len < self.len && self.gdn.iter().any(|g| g.is_some()) {
            return Err(TruncateError::RewindUnsupported {
                current: self.len,
                requested: len,
            });
        }
        self.len = len;
        Ok(TruncateOutcome::Applied(len))
    }

    /// 先頭 n 行 (トークン) のスナップショットを抽出する (マルチエントリ prefix cache 用)。
    /// 層ごとに [n * kv_dim] のベクタを返す。
    pub fn snapshot(&self, n: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        assert!(n <= self.len, "KV cache snapshot: {n} > {}", self.len);
        // P2447: len は確保済み容量の範囲内にあるのが不変条件 (kv_bufs/k_buf/
        // v_buf が先に ensure する)。advance を単独で呼んだ等で容量が足りない
        // 場合は slice 境界 panic ではなく明示的に落とす。KV 層が 1 つも無い
        // (全層 GDN) キャッシュは cap が 0 のまま len だけ進むのが正常なので
        // 対象外。
        if self.k.iter().zip(self.gdn.iter()).any(|(_, g)| g.is_none()) {
            assert!(
                n <= self.cap,
                "KV cache snapshot: capacity {} < {n}",
                self.cap
            );
        }
        // P4134: `n * kv_dim` は checked_mul で溢れを弾く。release のラップで
        // 短い take になり、スナップショットが silently 切り詰まる事故を防ぐ。
        let take = n
            .checked_mul(self.kv_dim)
            .expect("KV cache snapshot: n * kv_dim が usize で溢れる");
        // GDN スロット層は空ベクタ (KV 非保持)。restore 側も空なら skip する。
        let k = self
            .k
            .iter()
            .zip(self.gdn.iter())
            .map(|(buf, g)| {
                if g.is_some() {
                    Vec::new()
                } else {
                    buf[..take].to_vec()
                }
            })
            .collect();
        let v = self
            .v
            .iter()
            .zip(self.gdn.iter())
            .map(|(buf, g)| {
                if g.is_some() {
                    Vec::new()
                } else {
                    buf[..take].to_vec()
                }
            })
            .collect();
        (k, v)
    }

    /// スナップショットの先頭 n 行を復元し、len を n に設定する。
    /// prefix cache のエントリから共通接頭辞分だけ KV を戻すのに使う。
    /// 復元分の容量が無ければ成長させる (P17e)。
    pub fn restore(&mut self, k: &[Vec<f32>], v: &[Vec<f32>], n: usize) {
        assert!(
            n <= self.max_len,
            "KV cache restore: {n} > {}",
            self.max_len
        );
        assert_eq!(
            k.len(),
            self.k.len(),
            "KV cache restore: layer count mismatch"
        );
        assert_eq!(
            v.len(),
            self.v.len(),
            "KV cache restore: layer count mismatch"
        );
        // P4134: スナップショット側と同じく `n * kv_dim` の溢れを明示的に弾く
        // (ラップした take で短い接頭辞だけコピーし len=n にする事故を防ぐ)。
        let take = n
            .checked_mul(self.kv_dim)
            .expect("KV cache restore: n * kv_dim が usize で溢れる");
        // P2447: 検証を**全層ぶん先に**済ませる。旧実装は層ループの中で
        // 長さ・マスクを検査しながらコピーしていたため、途中の層で不正な
        // スナップショットに当たると、先行層のコピー・容量成長・epoch 加算が
        // 済んだ「部分復元」状態が残った。prefix cache は snapshot が作った
        // エントリしか渡さない前提だが、壊れたエントリ 1 本でスロットの
        // 行内容が半端に置き換わるのは避ける (失敗時は状態不変)。
        self.validate_restore_side(k, take, "K");
        self.validate_restore_side(v, take, "V");
        self.ensure(n);
        self.bump_epoch();
        // s90 (P1-1): prefix cache の復元でホスト側が正になる (GPU 常駐の
        // GDN 正本は前の会話のもの) → 捨てる。
        #[cfg(feature = "cuda")]
        crate::cuda::gdn_scan_state_invalidate();
        for (dst, src) in self.k.iter_mut().zip(k.iter()) {
            if src.is_empty() {
                continue; // GDN 層 (validate_restore_side で確認済み)
            }
            dst[..take].copy_from_slice(&src[..take]);
        }
        for (dst, src) in self.v.iter_mut().zip(v.iter()) {
            if src.is_empty() {
                continue;
            }
            dst[..take].copy_from_slice(&src[..take]);
        }
        self.len = n;
    }

    /// P2447: `restore` のスナップショット片側 (K または V) を、状態を一切
    /// 変えずに検証する。層数は呼び出し側で一致済み。
    /// - 空ベクタは GDN スロット層に限る (full attention 層は必ず `take` 要素以上)
    /// - 非空ベクタは KV 層に限る (GDN 層は KV を書かないのでスナップショットも空)
    /// - 非空ベクタは `take` 要素以上 (足りなければコピーできない)
    ///
    /// 旧実装はこの検査をコピーしながら行っていたため、(a) GDN 層に非空
    /// データが来ると `dst[..take]` の slice 境界 panic になり、(b) 手前の層が
    /// 既に書き換わっていた。マスク (full attention / SSM) の食い違いを
    /// 明示メッセージで弾き、失敗時にキャッシュを無変更に保つ。
    fn validate_restore_side(&self, srcs: &[Vec<f32>], take: usize, which: &str) {
        for (i, src) in srcs.iter().enumerate() {
            if src.is_empty() {
                // task 4669: `take == 0` (n == 0 のスナップショット) では
                // full attention 層のスナップショットも空になる。空 = GDN 層
                // という検査は take > 0 のときだけ成立する。
                if take > 0 {
                    assert!(
                        self.gdn[i].is_some(),
                        "KV cache restore: 空スナップショット層は GDN 層のみ ({which} layer {i})"
                    );
                }
            } else {
                assert!(
                    self.gdn[i].is_none(),
                    "KV cache restore: GDN 層 {i} のスナップショットは空でなければならない ({which})"
                );
                assert!(
                    src.len() >= take,
                    "KV cache restore: snapshot too short ({which} layer {i}: {} < {take})",
                    src.len()
                );
            }
        }
    }

    /// GDN スロット状態のスナップショット (A4・層 index 順)。
    /// GDN 層は `Some((conv, ssm))`・full attention 層は `None`。
    /// 状態は「スナップショット取得時点のシーケンス長」に強く紐づく
    /// (再帰状態は位置スライス不可) ので、取得位置との整合は呼び出し側契約
    /// (engine は prefill 直後 = prompt 境界で取得し、同じ位置で復元する)。
    pub fn gdn_snapshot(&self) -> Vec<Option<(Vec<f32>, Vec<f32>)>> {
        self.gdn
            .iter()
            .map(|g| g.as_ref().map(|(c, s)| (c.clone(), s.clone())))
            .collect()
    }

    /// `gdn_snapshot` の状態を GDN スロットへ復元する (A4)。
    /// 層数が一致しない場合・状態とスロットの形状が不一致の場合は panic
    /// (同一モデルのキャッシュ間の復元なので不一致はバグのみ)。
    ///
    /// P3262: 検証を**全層ぶん先に**済ませてからコピーする。旧実装は層ループの
    /// 中で assert しながら copy していたため、後方の層で不一致に当たると
    /// 先行層だけが復元済みという半端な状態が残った (KV 側 `restore` の P2447、
    /// `PrefixCache::restore_into` の P2632 と同じ穴)。失敗時は状態不変。
    pub fn gdn_restore(&mut self, states: &[Option<(Vec<f32>, Vec<f32>)>]) {
        assert_eq!(
            states.len(),
            self.gdn.len(),
            "GDN state restore: layer count mismatch"
        );
        for (i, st) in states.iter().enumerate() {
            // P2207: スロットがある層に状態が無い組み合わせを黙って据え置くと、
            // 前の会話の再帰状態がそのまま残る。`kv_snapshot::load` が同じ
            // 組み合わせを ShapeMismatch で拒否するのと揃えて、ここでも落とす
            // (同一モデルのキャッシュ間の復元なので不一致はバグのみ)。
            let Some((conv, ssm)) = st else {
                assert!(
                    self.gdn[i].is_none(),
                    "GDN state restore: layer {i} のスロットに状態が無い"
                );
                continue;
            };
            let slot = self.gdn[i]
                .as_ref()
                .unwrap_or_else(|| panic!("GDN state restore: layer {i} にスロットが無い"));
            assert_eq!(
                slot.0.len(),
                conv.len(),
                "GDN state restore: conv len mismatch (layer {i})"
            );
            assert_eq!(
                slot.1.len(),
                ssm.len(),
                "GDN state restore: ssm len mismatch (layer {i})"
            );
        }
        for (i, st) in states.iter().enumerate() {
            let Some((conv, ssm)) = st else { continue };
            let (hc, hs) = self.gdn[i]
                .as_mut()
                .expect("gdn_restore: 検証済みのスロットが消えた");
            hc.copy_from_slice(conv);
            hs.copy_from_slice(ssm);
        }
        // s90 (P1-1): ホストの GDN 状態が正に戻った (エントリ復元) → 常駐の正本を捨てる。
        #[cfg(feature = "cuda")]
        crate::cuda::gdn_scan_state_invalidate();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_cache_is_empty() {
        let c = KvCache::new(2, 8, 32);
        assert_eq!(c.len(), 0);
        assert!(c.is_empty());
        assert_eq!(c.kv_dim(), 8);
        // P17e: 初期確保は 0
        assert_eq!(c.capacity(), 0);
    }

    #[test]
    fn advance_increments_len() {
        let mut c = KvCache::new(1, 4, 16);
        c.advance(3);
        assert_eq!(c.len(), 3);
        c.advance(2);
        assert_eq!(c.len(), 5);
        assert!(!c.is_empty());
    }

    #[test]
    #[should_panic(expected = "KV cache overflow")]
    fn advance_overflow_panics() {
        let mut c = KvCache::new(1, 4, 4);
        c.advance(3);
        c.advance(2); // 3 + 2 > 4
    }

    #[test]
    fn reset_clears_len() {
        let mut c = KvCache::new(1, 4, 16);
        c.advance(5);
        c.reset();
        assert_eq!(c.len(), 0);
        assert!(c.is_empty());
        // reset 後も書き込みできる
        c.advance(2);
        assert_eq!(c.len(), 2);
    }

    /// P2150: `DENNO_SLOT_AUDIT` の分岐が実際に発火すること
    /// (緑は分岐が走った証拠ではない — 回数を数える)。
    #[test]
    fn reset_runs_slot_audit_branch_when_enabled() {
        use std::sync::atomic::Ordering;
        crate::kv_slot_audit::TEST_FORCE.store(true, Ordering::Relaxed);
        let before = crate::kv_slot_audit::AUDIT_CALLS.load(Ordering::Relaxed);
        let mut c = KvCache::new(2, 4, 8);
        c.attach_gdn_slot(0, 3, 5);
        c.reset();
        let after = crate::kv_slot_audit::AUDIT_CALLS.load(Ordering::Relaxed);
        crate::kv_slot_audit::TEST_FORCE.store(false, Ordering::Relaxed);
        assert!(
            after > before,
            "DENNO_SLOT_AUDIT=1 相当でも reset の監査分岐が発火していない"
        );
    }

    #[test]
    fn truncate_shrinks_len() {
        let mut c = KvCache::new(1, 4, 16);
        c.advance(10);
        c.truncate(4);
        assert_eq!(c.len(), 4);
        // 縮めた後も続きから書ける (prefix cache の再計算フロー)
        c.advance(3);
        assert_eq!(c.len(), 7);
        // 全体 truncate で空になる
        c.truncate(0);
        assert!(c.is_empty());
    }

    #[test]
    #[should_panic(expected = "truncate")]
    fn truncate_beyond_len_panics() {
        let mut c = KvCache::new(1, 4, 16);
        c.advance(5);
        c.truncate(6);
    }

    #[test]
    fn kv_bufs_are_per_layer_and_persist() {
        let mut c = KvCache::new(2, 4, 8);
        // レイヤ0に書き込み (kv_bufs が成長を担う)
        let (k, v) = c.kv_bufs(0, 1);
        k[0..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        v[0..4].copy_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        // レイヤ1には影響しない
        let (k1, v1) = c.kv_bufs(1, 0);
        assert_eq!(k1[0..4], [0.0; 4]);
        assert_eq!(v1[0..4], [0.0; 4]);
        // レイヤ0の値は保持されている
        let (k0, v0) = c.kv_bufs(0, 0);
        assert_eq!(k0[0..4], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(v0[0..4], [5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn kv_bufs_grows_on_demand_and_preserves_rows() {
        let mut c = KvCache::new(2, 2, 64);
        // 1 トークン書き込み → cap は最低 1
        {
            let (k, _) = c.kv_bufs(0, 1);
            k[0..2].copy_from_slice(&[7.0, 7.0]);
        }
        c.advance(1);
        assert_eq!(c.capacity(), 1);
        // 追記で倍々成長・既存行は保存される
        {
            let (k, _) = c.kv_bufs(0, 1);
            k[2..4].copy_from_slice(&[8.0, 8.0]);
        }
        c.advance(1);
        assert!(c.capacity() >= 2);
        let (k, _) = c.kv_bufs(0, 0);
        assert_eq!(k[0..4], [7.0, 7.0, 8.0, 8.0]);
    }

    #[test]
    #[should_panic(expected = "KV cache overflow")]
    fn kv_bufs_overflow_panics() {
        let mut c = KvCache::new(1, 4, 4);
        let _ = c.kv_bufs(0, 5);
    }

    /// s41: epoch は行内容を無効化する操作 (reset / restore) でのみ進む。
    /// append (kv_bufs + advance) と truncate (先頭行保存) は内容を壊さないため
    /// 不変。GPU KV ミラー (with_mirror_ext) はこの値で「行 [0..have) がホストと
    /// 同一内容か」を検証する (同一スロットで別会話を再 prefill した場合に
    /// 前会話の行を再利用しないための修正)。
    #[test]
    fn epoch_advances_only_on_content_invalidating_ops() {
        let mut c = KvCache::new(1, 4, 64);
        let e0 = c.epoch();
        {
            let (k, v) = c.kv_bufs(0, 4);
            k[..16].copy_from_slice(&[1.0; 16]);
            v[..16].copy_from_slice(&[2.0; 16]);
        }
        c.advance(4);
        assert_eq!(
            c.epoch(),
            e0,
            "append (kv_bufs/advance) は epoch を進めない"
        );
        c.truncate(2);
        assert_eq!(c.epoch(), e0, "truncate は先頭行を保存するため進めない");
        c.reset();
        assert_eq!(c.epoch(), e0 + 1, "reset は行内容を消すため進む");
        let k = vec![vec![0.0f32; 8]];
        let v = vec![vec![0.0f32; 8]];
        c.restore(&k, &v, 2);
        assert_eq!(
            c.epoch(),
            e0 + 2,
            "restore は行 [0..n) を上書きするため進む"
        );
    }

    #[test]
    fn k_buf_v_buf_grow_and_hold_capacity() {
        let layers = 3;
        let kv_dim = 4;
        let mut c = KvCache::new(layers, kv_dim, 10);
        for l in 0..layers {
            let kb = c.k_buf(l, 10);
            assert_eq!(kb.len(), 10 * kv_dim);
            let vb = c.v_buf(l, 10);
            assert_eq!(vb.len(), 10 * kv_dim);
        }
        assert_eq!(c.capacity(), 10);
    }

    #[test]
    fn max_len_reports_capacity() {
        let c = KvCache::new(2, 8, 32);
        assert_eq!(c.max_len(), 32);
    }

    #[test]
    fn bytes_per_token_is_static() {
        // P17e: 確保状態に依らず n_layers * kv_dim * 2 * 4
        let mut c = KvCache::new(3, 2, 16);
        assert_eq!(c.bytes_per_token(), 3 * 2 * 2 * 4);
        let _ = c.kv_bufs(0, 4);
        c.advance(4);
        assert_eq!(c.bytes_per_token(), 3 * 2 * 2 * 4);
    }

    #[test]
    fn snapshot_takes_first_n_rows() {
        let mut c = KvCache::new(2, 2, 8);
        {
            let (k, v) = c.kv_bufs(0, 3);
            k[0..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]); // 行0,1
            v[0..4].copy_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        }
        c.advance(3);
        let (sk, sv) = c.snapshot(2);
        assert_eq!(sk.len(), 2); // 層数
        assert_eq!(sk[0], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(sv[0], vec![5.0, 6.0, 7.0, 8.0]);
        // 層1は未書き込み (先頭4要素のみ検証、長さは n*kv_dim)
        assert_eq!(sk[1].len(), 4);
        assert_eq!(sk[1], vec![0.0; 4]);
    }

    #[test]
    #[should_panic(expected = "snapshot")]
    fn snapshot_beyond_len_panics() {
        let c = KvCache::new(1, 4, 16);
        let _ = c.snapshot(1); // len = 0
    }

    #[test]
    fn restore_sets_len_and_copies_rows() {
        let mut src = KvCache::new(1, 2, 8);
        {
            let (k, _) = src.kv_bufs(0, 2);
            k[0..4].copy_from_slice(&[9.0, 8.0, 7.0, 6.0]);
        }
        src.advance(2);
        let (sk, sv) = src.snapshot(2);

        let mut dst = KvCache::new(1, 2, 8);
        dst.advance(5); // 復元で len は上書きされる
        dst.restore(&sk, &sv, 2);
        assert_eq!(dst.len(), 2);
        let (k, _) = dst.kv_bufs(0, 0);
        assert_eq!(k[0..4], [9.0, 8.0, 7.0, 6.0]);
        // 復元後も続きから書ける (prefix 再計算フロー)
        dst.advance(1);
        assert_eq!(dst.len(), 3);
    }

    #[test]
    fn restore_grows_capacity_when_needed() {
        // P17e: 復元先が空 (未確保) でも成長して復元できる
        let mut src = KvCache::new(1, 2, 8);
        {
            let (k, _) = src.kv_bufs(0, 2);
            k[0..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        }
        src.advance(2);
        let (sk, sv) = src.snapshot(2);

        let mut dst = KvCache::new(1, 2, 8);
        assert_eq!(dst.capacity(), 0);
        dst.restore(&sk, &sv, 2);
        assert_eq!(dst.capacity(), 2);
        assert_eq!(dst.len(), 2);
        let (k, _) = dst.kv_bufs(0, 0);
        assert_eq!(k[0..4], [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn restore_only_copies_requested_rows() {
        let mut src = KvCache::new(1, 2, 8);
        {
            let (k, _) = src.kv_bufs(0, 4);
            k[0..8].copy_from_slice(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
        }
        src.advance(4);
        let (sk, sv) = src.snapshot(4);

        let mut dst = KvCache::new(1, 2, 8);
        // 先頭 1 行だけ復元 (LCP が 1 のとき)
        dst.restore(&sk, &sv, 1);
        assert_eq!(dst.len(), 1);
        let (k, _) = dst.kv_bufs(0, 1); // 2 行目まで成長させて stale 行を確認
        assert_eq!(k[0..2], [1.0, 1.0]);
        assert_eq!(k[2..4], [0.0, 0.0]); // 2行目以降は触られない
    }

    #[test]
    #[should_panic(expected = "layer count mismatch")]
    fn restore_layer_mismatch_panics() {
        let mut dst = KvCache::new(2, 2, 8);
        let k = vec![vec![0.0; 2]; 1];
        let v = vec![vec![0.0; 2]; 1];
        dst.restore(&k, &v, 1);
    }

    /// A3: GDN スロット層は KV バッファ確保・bytes_per_token・snapshot/restore
    /// の対象外になる (Qwen3.5 の 48 GDN + 16 full で KV 実量 1/4)。
    #[test]
    fn gdn_slot_layers_are_excluded_from_kv() {
        let mut c = KvCache::new(4, 2, 16);
        c.attach_gdn_slot(0, 3, 5);
        c.attach_gdn_slot(2, 3, 5);
        // bytes_per_token: KV 層 2 のみ (GDN 層 2 つは除外)
        assert_eq!(c.bytes_per_token(), 2 * 2 * 2 * 4);
        // 書き込みは GDN でない層経由 (kv_bufs(0,..) は成長トリガとしてだけ使う)
        {
            let (k, _) = c.kv_bufs(1, 2);
            k[0..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        }
        c.advance(2);
        assert_eq!(c.capacity(), 2);
        // GDN 層のバッファは空のまま (未確保)
        assert!(c.kv_bufs_ref(0).0.is_empty());
        assert!(c.kv_bufs_ref(2).1.is_empty());
        // KV 層は確保されている
        assert_eq!(c.kv_bufs_ref(1).0.len(), 2 * 2);
        // snapshot: GDN 層は空・KV 層は実データ
        let (sk, sv) = c.snapshot(2);
        assert!(sk[0].is_empty() && sk[2].is_empty());
        assert!(sv[0].is_empty() && sv[2].is_empty());
        assert_eq!(sk[1], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(sk[3].len(), 4);
        // restore: GDN 層は skip・KV 層は復元される
        let mut d = KvCache::new(4, 2, 16);
        d.attach_gdn_slot(0, 3, 5);
        d.attach_gdn_slot(2, 3, 5);
        d.restore(&sk, &sv, 2);
        assert_eq!(d.len(), 2);
        assert_eq!(d.kv_bufs_ref(1).0[0..4], [1.0, 2.0, 3.0, 4.0]);
        assert!(d.kv_bufs_ref(0).0.is_empty());
        // GDN スロットの無いキャッシュは従来動作 (全層が対象)
        #[allow(unused_mut)]
        let mut plain = KvCache::new(2, 2, 8);
        assert_eq!(plain.bytes_per_token(), 2 * 2 * 2 * 4);
    }

    /// A4: gdn_snapshot → gdn_restore で GDN 状態が bit 一致で復元される。
    /// full attention 層 (None) は触られない。
    #[test]
    fn gdn_snapshot_restore_roundtrip_is_bit_exact() {
        let mut c = KvCache::new(3, 2, 16);
        c.attach_gdn_slot(0, 3, 5); // conv_len 3 / ssm_len 5
        c.attach_gdn_slot(2, 3, 5);
        {
            let (_, s) = c.gdn_state_mut(0).unwrap();
            for (i, v) in s.iter_mut().enumerate() {
                *v = (i as f32 + 1.0) * 0.25;
            }
            let (cv, _) = c.gdn_state_mut(0).unwrap();
            cv.copy_from_slice(&[7.5, -2.25, 0.125]);
            let (_, s2) = c.gdn_state_mut(2).unwrap();
            s2[0] = -1.5;
        }
        let snap = c.gdn_snapshot();
        assert_eq!(snap.len(), 3);
        assert!(snap[1].is_none(), "full attention 層は None");
        let (c0, s0) = snap[0].as_ref().unwrap();
        assert_eq!(c0, &vec![7.5, -2.25, 0.125]);
        assert_eq!(s0[0], 0.25);
        assert_eq!(s0[4], 1.25);

        // 復元先 (ゼロ初期化) へ戻す → bit 一致
        let mut d = KvCache::new(3, 2, 16);
        d.attach_gdn_slot(0, 3, 5);
        d.attach_gdn_slot(2, 3, 5);
        d.gdn_restore(&snap);
        let snap2 = d.gdn_snapshot();
        let bits = |g: &Vec<Option<(Vec<f32>, Vec<f32>)>>| {
            g.iter()
                .map(|o| {
                    o.as_ref().map(|(a, b)| {
                        (
                            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        )
                    })
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&snap), bits(&snap2), "gdn restore が bit 一致しない");
    }

    #[test]
    #[should_panic(expected = "layer count mismatch")]
    fn gdn_restore_layer_count_mismatch_panics() {
        let mut c = KvCache::new(2, 2, 8);
        c.attach_gdn_slot(0, 2, 2);
        let snap = c.gdn_snapshot();
        let mut d = KvCache::new(3, 2, 8); // 層数が違う
        d.attach_gdn_slot(0, 2, 2);
        d.gdn_restore(&snap);
    }

    #[test]
    #[should_panic(expected = "conv len mismatch")]
    fn gdn_restore_shape_mismatch_panics() {
        let mut c = KvCache::new(1, 2, 8);
        c.attach_gdn_slot(0, 3, 2);
        let snap = c.gdn_snapshot();
        let mut d = KvCache::new(1, 2, 8);
        d.attach_gdn_slot(0, 4, 2); // conv_len が違う
        d.gdn_restore(&snap);
    }

    #[test]
    #[should_panic(expected = "スロットが無い")]
    fn gdn_restore_missing_slot_panics() {
        let mut d = KvCache::new(2, 2, 8);
        // d にはスロットを attach しない → layer 0 の Some を復元できず panic
        let snap = vec![Some((vec![1.0, 2.0], vec![0.0, 0.0])), None];
        d.gdn_restore(&snap);
    }
}
