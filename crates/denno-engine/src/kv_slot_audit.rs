//! P2150: 複数スロット (`DENNO_FLASH_MAX_BATCH` / マルチターン c2000/c8000) に
//! おける KV / GDN 状態の分離を監査する決定的な不変条件チェック。
//!
//! 目的:
//!
//! - 1 スロット = 1 `KvCache`。スロット間で KV 行・GDN 再帰状態 (conv/ssm) が
//!   共有されていると、ある会話の prefill/decode が別会話の状態を読んで出力が
//!   混ざる (ラボの `SCENARIO=repeat` で見えた状態リークと同じ形の事故)。
//!   ここは「状態は move でしか動かない」という既存契約を、ポインタ範囲の
//!   重なり (エイリアス) と `kv_id` の一意性で**読み取りだけ**で検査する。
//! - `KvCache::reset` は len を 0 にし GDN 状態をゼロ埋めする。スロットの使い回し
//!   では同じ `KvCache` が別会話に再利用されるので、reset が 1 層でも零化し
//!   損ねると前会話の状態が残る。ここは reset 直後の状態が「len=0・全 GDN 零」で
//!   あることを検査する。
//!
//! 数値経路には触れない。GPU も要らない (ホストの `KvCache` だけを見る)。
//! 実行時の呼び出しは `DENNO_SLOT_AUDIT=1` (既定 off) のときだけで、
//! 既定では分岐 1 回のみ。CUDA ミラー側のキー分離・世代無効化は
//! `cuda/tests.rs` のホスト側テストが固定する。

use crate::kv_cache::KvCache;

/// 監査対象のバッファ種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufKind {
    /// full attention 層の K。
    K,
    /// full attention 層の V。
    V,
    /// GDN 層の conv 履歴。
    GdnConv,
    /// GDN 層の SSM 再帰行列。
    GdnSsm,
}

impl BufKind {
    /// 人が読む短い名前 (エラーメッセージ用)。
    pub fn name(self) -> &'static str {
        match self {
            BufKind::K => "K",
            BufKind::V => "V",
            BufKind::GdnConv => "gdn.conv",
            BufKind::GdnSsm => "gdn.ssm",
        }
    }
}

/// 1 本のバッファが占める半開区間 `[start, end)` (バイト)。
///
/// `layer` は層 index、`kind` はバッファ種別。空バッファ (長さ 0) は
/// [`cache_buffer_ranges`] が積まないので、ここに来る範囲は必ず `start < end`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufRange {
    pub start: usize,
    pub end: usize,
    pub kind: BufKind,
    pub layer: usize,
}

impl BufRange {
    /// バイト長。
    pub fn bytes(&self) -> usize {
        self.end - self.start
    }

    /// エラーメッセージ用のラベル (`layer 3 K [0x... .. 0x...)`)。
    pub fn label(&self) -> String {
        format!(
            "layer {} {} [{:#x}..{:#x})",
            self.layer,
            self.kind.name(),
            self.start,
            self.end
        )
    }
}

/// 2 つの半開区間が重なるか。空区間 (`start == end`) は何とも重ならない。
///
/// 同一アドレスから始まる 0 バイトのバッファ (未確保の GDN 層など) を
/// 誤検出しないための規約。
pub fn ranges_overlap(a: BufRange, b: BufRange) -> bool {
    a.start < a.end && b.start < b.end && a.start < b.end && b.start < a.end
}

/// 範囲列の中から最初に見つかった重なり (i, j) を返す。無ければ `None`。
///
/// O(n^2)。n は 層数 × 4 程度 (64 層で 256) なので監査では十分速い。
pub fn find_overlap(ranges: &[BufRange]) -> Option<(usize, usize)> {
    for i in 0..ranges.len() {
        for j in (i + 1)..ranges.len() {
            if ranges_overlap(ranges[i], ranges[j]) {
                return Some((i, j));
            }
        }
    }
    None
}

/// 空でないバッファだけを範囲として積む。
fn push_range(out: &mut Vec<BufRange>, ptr: usize, bytes: usize, kind: BufKind, layer: usize) {
    if bytes == 0 {
        return;
    }
    out.push(BufRange {
        start: ptr,
        end: ptr + bytes,
        kind,
        layer,
    });
}

/// 1 つの `KvCache` が持つ全バッファの範囲を集める。
///
/// - full attention 層: K / V ([`KvCache::kv_bufs_ref`])。GDN 層は空なので積まない。
/// - GDN 層: conv / ssm ([`KvCache::gdn_state_ref`])。
///
/// ポインタは読み取り専用の参照から取る (クローンも GPU 転送もしない)。
pub fn cache_buffer_ranges(cache: &KvCache) -> Vec<BufRange> {
    let mut out = Vec::new();
    for layer in 0..cache.n_layers() {
        let (k, v) = cache.kv_bufs_ref(layer);
        push_range(
            &mut out,
            k.as_ptr() as usize,
            k.len() * 4,
            BufKind::K,
            layer,
        );
        push_range(
            &mut out,
            v.as_ptr() as usize,
            v.len() * 4,
            BufKind::V,
            layer,
        );
        if let Some((conv, ssm)) = cache.gdn_state_ref(layer) {
            push_range(
                &mut out,
                conv.as_ptr() as usize,
                conv.len() * 4,
                BufKind::GdnConv,
                layer,
            );
            push_range(
                &mut out,
                ssm.as_ptr() as usize,
                ssm.len() * 4,
                BufKind::GdnSsm,
                layer,
            );
        }
    }
    out
}

/// スロット列 (`&KvCache` の列) が互いに状態を共有していないことを検査する。
///
/// 契約:
/// 1. `kv_id` は全スロットで相異なる (CUDA ミラーは `kv_id` をキーにするので、
///    衝突すると別スロットのミラーを引く)。
/// 2. どの 2 本のバッファ範囲も重ならない (KV 行・GDN 状態のエイリアスが無い)。
///
/// 違反があれば理由を返す。1 スロットだけなら kv_id 検査は自明に通り、
/// 範囲の重なり (同一キャッシュ内の層・種別間) だけを検査する。
pub fn audit_no_alias(caches: &[&KvCache]) -> Result<(), String> {
    for i in 0..caches.len() {
        for j in (i + 1)..caches.len() {
            if caches[i].kv_id() == caches[j].kv_id() {
                return Err(format!(
                    "slot {i} と slot {j} が同じ kv_id {} を共有している",
                    caches[i].kv_id()
                ));
            }
        }
    }
    // 全スロットの範囲を 1 本の列にまとめ、ラベルにスロット番号を足す。
    let mut all: Vec<(usize, BufRange)> = Vec::new();
    for (si, c) in caches.iter().enumerate() {
        for r in cache_buffer_ranges(c) {
            all.push((si, r));
        }
    }
    for i in 0..all.len() {
        for j in (i + 1)..all.len() {
            let (sa, ra) = all[i];
            let (sb, rb) = all[j];
            if ranges_overlap(ra, rb) {
                return Err(format!(
                    "バッファが重なっている (エイリアス): slot {sa} {} と slot {sb} {}",
                    ra.label(),
                    rb.label()
                ));
            }
        }
    }
    Ok(())
}

/// `KvCache::reset` 直後の状態が完全に零化されていることを検査する。
///
/// - `len == 0`
/// - 全 GDN 層の conv / ssm がすべて 0.0
///
/// `-0.0` は `0.0` と等値なので零として扱う (`fill(0.0)` は `+0.0` を書く)。
pub fn audit_reset_complete(cache: &KvCache) -> Result<(), String> {
    if cache.len() != 0 {
        return Err(format!("reset 後なのに len={} (0 であるべき)", cache.len()));
    }
    for layer in 0..cache.n_layers() {
        if let Some((conv, ssm)) = cache.gdn_state_ref(layer) {
            if let Some(pos) = conv.iter().position(|x| *x != 0.0) {
                return Err(format!(
                    "reset 後なのに GDN conv が非零 (layer {layer} [{pos}]={})",
                    conv[pos]
                ));
            }
            if let Some(pos) = ssm.iter().position(|x| *x != 0.0) {
                return Err(format!(
                    "reset 後なのに GDN ssm が非零 (layer {layer} [{pos}]={})",
                    ssm[pos]
                ));
            }
        }
    }
    Ok(())
}

/// テスト専用: 実行時の監査呼び出しを env 無しで強制 on にする。
/// 「緑は分岐が発火した証拠ではない」ため、`KvCache::reset` の監査分岐が
/// 実際に走ったことを [`AUDIT_CALLS`] で数える。
#[cfg(test)]
pub(crate) static TEST_FORCE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// テスト専用: `KvCache::reset` の監査分岐が発火した回数。
#[cfg(test)]
pub(crate) static AUDIT_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `KvCache::reset` が監査分岐に入ったことを記録する (release では何もしない)。
#[inline]
pub fn note_reset_audit() {
    #[cfg(test)]
    AUDIT_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `DENNO_SLOT_AUDIT` が on か (既定 off)。
///
/// 実行時の監査呼び出しの門番。1 度だけ env を読み、以後は AtomicBool。
/// 既定 off では `KvCache::reset` が分岐 1 回だけになる。
pub fn reset_audit_enabled() -> bool {
    #[cfg(test)]
    if TEST_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0); // 0=未読, 1=off, 2=on
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = matches!(
                std::env::var("DENNO_SLOT_AUDIT").ok().as_deref(),
                Some("1") | Some("true") | Some("yes") | Some("on")
            );
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 重なり判定の基礎: 半開区間・隣接は非重複・空区間は常に非重複。
    #[test]
    fn overlap_truth_table() {
        let r = |start, end| BufRange {
            start,
            end,
            kind: BufKind::K,
            layer: 0,
        };
        assert!(ranges_overlap(r(0, 10), r(5, 15)));
        assert!(ranges_overlap(r(5, 15), r(0, 10)), "対称");
        assert!(ranges_overlap(r(0, 10), r(0, 10)), "同一範囲");
        assert!(!ranges_overlap(r(0, 10), r(10, 20)), "隣接は重ならない");
        assert!(!ranges_overlap(r(0, 10), r(11, 20)), "離れている");
        assert!(!ranges_overlap(r(3, 3), r(0, 10)), "空区間は重ならない");
        assert!(!ranges_overlap(r(0, 10), r(10, 10)), "末尾の空区間");
    }

    /// find_overlap は最初の重なりを拾い、無ければ None。
    #[test]
    fn find_overlap_detects_shared_region() {
        let mk = |start, end, layer| BufRange {
            start,
            end,
            kind: BufKind::V,
            layer,
        };
        // 3 本とも離れている → None
        assert_eq!(
            find_overlap(&[mk(0, 10, 0), mk(10, 20, 1), mk(20, 30, 2)]),
            None
        );
        // 1 本目と 3 本目が重なる
        assert_eq!(
            find_overlap(&[mk(0, 10, 0), mk(10, 20, 1), mk(5, 15, 2)]),
            Some((0, 2))
        );
        // 空列
        assert_eq!(find_overlap(&[]), None);
    }

    /// 1 スロット内: K/V と GDN conv/ssm は層をまたいでも重ならない。
    /// 実キャッシュ (Vec 確保) では各バッファが独立アロケーションなので、
    /// 範囲は必ず互いに素になる。
    #[test]
    fn single_cache_buffers_are_disjoint() {
        let mut c = KvCache::new(4, 8, 32);
        // 層 0,2 を GDN、層 1,3 を full attention にする
        c.attach_gdn_slot(0, 6, 10);
        c.attach_gdn_slot(2, 6, 10);
        // KV 層を実際に確保させる (kv_bufs が全 KV 層を成長させる)
        let _ = c.kv_bufs(1, 4);
        c.advance(4);
        let ranges = cache_buffer_ranges(&c);
        assert!(!ranges.is_empty());
        assert_eq!(
            find_overlap(&ranges),
            None,
            "同一キャッシュ内でバッファが重なった: {:?}",
            find_overlap(&ranges)
        );
        // GDN 層の KV は空なので範囲に現れない
        assert!(ranges
            .iter()
            .all(|r| !(r.layer == 0 && matches!(r.kind, BufKind::K | BufKind::V))));
        // 4 種のバッファがそろっている
        assert!(ranges.iter().any(|r| r.kind == BufKind::K));
        assert!(ranges.iter().any(|r| r.kind == BufKind::V));
        assert!(ranges.iter().any(|r| r.kind == BufKind::GdnConv));
        assert!(ranges.iter().any(|r| r.kind == BufKind::GdnSsm));
    }

    /// 2 スロット: kv_id が相異なり、バッファ範囲も互いに素。
    /// 片方への書き込みが他方へ漏れないことを値でも確認する。
    #[test]
    fn two_slots_are_isolated() {
        let mut a = KvCache::new(2, 4, 16);
        let mut b = KvCache::new(2, 4, 16);
        a.attach_gdn_slot(0, 3, 5);
        b.attach_gdn_slot(0, 3, 5);
        assert_ne!(a.kv_id(), b.kv_id(), "スロットごとに kv_id は一意");

        // a にだけ値を書く
        {
            let (k, v) = a.kv_bufs(1, 2);
            k[..8].copy_from_slice(&[1.0; 8]);
            v[..8].copy_from_slice(&[2.0; 8]);
        }
        a.advance(2);
        {
            let (cv, s) = a.gdn_state_mut(0).unwrap();
            cv.copy_from_slice(&[9.0, 8.0, 7.0]);
            s.fill(3.0);
        }

        // b はゼロのまま (aliasing していない)
        let (bk, bv) = b.kv_bufs_ref(1);
        assert!(
            bk.iter().all(|x| *x == 0.0),
            "b の K に a の書き込みが漏れた"
        );
        assert!(
            bv.iter().all(|x| *x == 0.0),
            "b の V に a の書き込みが漏れた"
        );
        let (bc, bs) = b.gdn_state_ref(0).unwrap();
        assert!(bc.iter().all(|x| *x == 0.0));
        assert!(bs.iter().all(|x| *x == 0.0));

        // 監査も通る
        audit_no_alias(&[&a, &b]).unwrap();
    }

    /// reset は len と全 GDN 状態を零化する。監査は零化前を弾く。
    #[test]
    fn reset_completeness_detects_stale_state() {
        let mut c = KvCache::new(3, 2, 16);
        c.attach_gdn_slot(0, 4, 6);
        c.attach_gdn_slot(2, 4, 6);
        let _ = c.kv_bufs(1, 3);
        c.advance(3);
        {
            let (cv, s) = c.gdn_state_mut(0).unwrap();
            cv.fill(1.5);
            s.fill(-2.0);
        }
        let (cv2, s2) = c.gdn_state_mut(2).unwrap();
        cv2.fill(0.25);
        s2.fill(7.0);

        // 零化前は len も GDN も非零 → 監査は失敗する
        assert!(
            audit_reset_complete(&c).is_err(),
            "零化前は通ってはいけない"
        );

        c.reset();
        // reset 後は必ず通る
        assert!(audit_reset_complete(&c).is_ok(), "reset 後の監査が落ちた");
        // 念のため値を直接確認 (層 0・2 の両方が零)
        for layer in [0usize, 2] {
            let (cv, s) = c.gdn_state_ref(layer).unwrap();
            assert!(cv.iter().all(|x| *x == 0.0));
            assert!(s.iter().all(|x| *x == 0.0));
        }
    }

    /// snapshot は所有コピー (キャッシュとバッファを共有しない)。
    /// 取得後にキャッシュを書き換えてもスナップショットは変わらない。
    #[test]
    fn snapshot_is_an_owned_copy() {
        let mut c = KvCache::new(1, 2, 8);
        {
            let (k, _) = c.kv_bufs(0, 2);
            k[..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        }
        c.advance(2);
        let (sk, _sv) = c.snapshot(2);
        // キャッシュを上書き
        {
            let (k, _) = c.kv_bufs(0, 0);
            k[..4].copy_from_slice(&[9.0, 9.0, 9.0, 9.0]);
        }
        assert_eq!(
            sk[0],
            vec![1.0, 2.0, 3.0, 4.0],
            "snapshot がキャッシュと共有された"
        );
    }

    /// 監査が実際にエイリアスを検出できること (検出器の陽性対照)。
    /// 同じ確保領域を 2 本の範囲として渡すと find_overlap が拾う。
    #[test]
    fn alias_detector_positive_control() {
        let v = vec![0.0f32; 16];
        let p = v.as_ptr() as usize;
        let bytes = v.len() * 4;
        let a = BufRange {
            start: p,
            end: p + bytes,
            kind: BufKind::K,
            layer: 0,
        };
        let b = BufRange {
            start: p + 4,
            end: p + bytes,
            kind: BufKind::V,
            layer: 1,
        };
        assert_eq!(
            find_overlap(&[a, b]),
            Some((0, 1)),
            "同一領域を重なりと判定できない"
        );
    }
}
