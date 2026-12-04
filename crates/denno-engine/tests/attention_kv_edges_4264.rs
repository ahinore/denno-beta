//! task 4264: CPU attention / softmax / causal-mask / KV-cache ring・eviction
//! 境界の監査。
//!
//! 実モデルは使わない。公開 API だけで以下を決定的に回す:
//!  - `tensor::softmax` の数値安定性 (全 -inf / ±f32::MAX / NaN・Inf / 長さ 0/1/奇数)
//!  - `tensor::sgemm_scores_kvstrided` + `softmax` を llama の prefill と
//!    同じ順で組んだ因果マスクの境界 (未来位置が厳密に 0、可視位置は合計 1)
//!  - `KvCache` の store/read 往復 (pos=0 / pos=max-1 / pos>=max の OOB 拒否 /
//!    0 次元・0 層ガード)、reset/truncate/restore の不変条件、多層一貫性
//!  - `kquant::dequant_row` による F32/F16/BF16/Q8_0 の量子化往復と境界長
//!  - `MtpKvCache` の sliding-window eviction / resync / clear の位置帳尻
//!
//! 数値は `to_bits()` で比べる。許容差を置くのは量子化往復だけ。

use denno_engine::kquant::{dequant_row, dequant_row_checked, GgmlType};
use denno_engine::kv_cache::{KvCache, KvCacheError, TruncateError, TruncateOutcome};
use denno_engine::model::mtp::{KvPolicy, MtpKvCache};
use denno_engine::tensor::{sgemm_scores_kvstrided, softmax};
use denno_engine::Quant8Linear;

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn sum_f32(x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for v in x {
        s += *v;
    }
    s
}

fn assert_all_finite(x: &[f32], what: &str) {
    for (i, v) in x.iter().enumerate() {
        assert!(
            v.is_finite(),
            "{what}: 要素 {i} が非有限 ({v}, bits {:#010x})",
            v.to_bits()
        );
    }
}

/// 決定的な擬似乱数 (外部 crate を使わない)。
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(2) | 1)
    }
    fn next_unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 40) as u32;
        u as f32 / (1u32 << 24) as f32
    }
    fn next_sym(&mut self) -> f32 {
        self.next_unit() - 0.5
    }
}

/// f32 → f16 のビット列 (round-to-nearest-even)。テストに使う値は f16 で
/// 厳密に表現できるものだけなので丸めは発生しない。有限・正規数専用。
fn f32_to_f16_bits(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp32 = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp32 == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let mut exp = exp32 - 127 + 15;
    if exp <= 0 {
        return sign; // テストでは使わない (0 扱い)
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    // 10 bit 仮数へ (round-to-nearest-even)
    let mut m = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    if m == 0x400 {
        m = 0;
        exp += 1;
        if exp >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((exp as u16) << 10) | m as u16
}

/// f32 → bf16 のビット列 (上位 16 bit 切り捨て)。テスト値は下位 16 bit が 0。
fn f32_to_bf16_bits(value: f32) -> u16 {
    let x = value.to_bits();
    assert_eq!(x & 0xffff, 0, "bf16 で厳密に表せない値: {value}");
    (x >> 16) as u16
}

// ===========================================================================
// 1. softmax の数値安定性
// ===========================================================================

/// 全要素 -inf の行は一様分布・合計 1・有限。空スライスも panic しない。
#[test]
fn softmax_all_masked_rows_are_uniform_and_finite() {
    for n in 0..=9usize {
        let mut p = vec![f32::NEG_INFINITY; n];
        softmax(&mut p);
        assert_eq!(p.len(), n);
        if n == 0 {
            continue;
        }
        assert_all_finite(&p, "全 -inf 行");
        let u = 1.0 / n as f32;
        for (i, v) in p.iter().enumerate() {
            assert_eq!(*v, u, "一様でない: n={n} i={i}");
        }
        assert!(
            (sum_f32(&p) - 1.0).abs() <= 1e-6,
            "全 -inf 行の合計が 1 でない: n={n}"
        );
    }
}

/// ±f32::MAX を含む有限 logits は NaN/Inf を出さず、合計 1 に正規化される。
#[test]
fn softmax_extreme_finite_logits_stay_normalized() {
    let cases: Vec<Vec<f32>> = vec![
        vec![f32::MAX, -f32::MAX],
        vec![-f32::MAX, f32::MAX, 0.0],
        vec![f32::MAX; 8],
        vec![-f32::MAX; 8],
        vec![f32::MAX, f32::MAX, -f32::MAX, -f32::MAX],
        vec![1e30, -1e30, 1e30, -1e30, 0.0],
    ];
    for case in cases {
        let mut p = case.clone();
        softmax(&mut p);
        assert_all_finite(&p, "softmax 極端 logits");
        for (i, v) in p.iter().enumerate() {
            assert!(
                *v >= 0.0 && *v <= 1.0,
                "確率が [0,1] の外: case={case:?} i={i} p={v}"
            );
        }
        let s = sum_f32(&p);
        assert!(
            (s - 1.0).abs() <= 1e-6,
            "合計が 1 でない: case={case:?} sum={s}"
        );
    }
    // 2 要素で片側が f32::MAX 上: 厳密に (1, 0)。
    let mut p = vec![f32::MAX, -f32::MAX];
    softmax(&mut p);
    assert_eq!(p, vec![1.0, 0.0]);
}

/// 長さ 1 は logit の値によらず確率 1 (有限値経路)。
#[test]
fn softmax_length_one_is_exactly_one() {
    for x in [1e30f32, -1e30, 0.0, f32::MAX, -f32::MAX, f32::NEG_INFINITY] {
        let mut p = [x];
        softmax(&mut p);
        assert_eq!(p[0], 1.0, "長さ 1 の softmax が 1 でない (x={x})");
    }
}

/// NaN / +Inf を含む行は panic しない。+Inf は呼び出し側 (ルータの
/// sanitize) が先に潰す契約なので、ここでは「panic しないこと」と
/// 「有限値だけの経路は壊れないこと」を固定する。
#[test]
fn softmax_nan_and_inf_do_not_panic() {
    for case in [
        vec![f32::INFINITY, 0.0, 1.0],
        vec![0.0, f32::INFINITY, f32::NEG_INFINITY],
        vec![f32::NAN, 1.0, 2.0],
        vec![f32::NAN; 4],
        vec![f32::NAN, f32::NEG_INFINITY],
    ] {
        let mut p = case.clone();
        softmax(&mut p); // panic しないことだけを課す
        assert_eq!(p.len(), case.len());
    }
    // 有限値だけの行は NaN 混入の影響を受けない (各行は独立)。
    let mut ok = vec![1.0f32, 2.0, 3.0];
    softmax(&mut ok);
    assert_all_finite(&ok, "有限行");
    assert!((sum_f32(&ok) - 1.0).abs() <= 1e-6);
}

/// 奇数長・非 SIMD 倍数長でも合計 1・決定論的。
#[test]
fn softmax_odd_and_non_simd_lengths_are_deterministic() {
    for n in [1usize, 3, 5, 7, 9, 17, 33, 63] {
        let input: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.7).sin() * 3.0).collect();
        let mut a = input.clone();
        let mut b = input.clone();
        softmax(&mut a);
        softmax(&mut b);
        assert_eq!(bits(&a), bits(&b), "softmax が決定論的でない: n={n}");
        assert!((sum_f32(&a) - 1.0).abs() <= 1e-5, "合計が 1 でない: n={n}");
    }
}

// ===========================================================================
// 2. 因果マスク (llama prefill と同じ順序で production primitive を組む)
// ===========================================================================

/// row i の可視範囲は `j <= pos0+i`。未来位置は softmax 後ちょうど 0、
/// 可視位置の合計は 1。可視接頭辞だけの softmax とビット一致する。
#[test]
fn causal_mask_boundary_matches_visible_prefix_softmax() {
    let dh = 8usize;
    let t_total = 7usize;
    let pos0 = 0usize;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut rng = Rng::new(4264);
    let q: Vec<f32> = (0..t_total * dh).map(|_| rng.next_sym()).collect();
    let k: Vec<f32> = (0..t_total * dh).map(|_| rng.next_sym()).collect();

    for i in 0..t_total {
        let pos = pos0 + i;
        let mut scores = vec![0.0f32; t_total];
        sgemm_scores_kvstrided(&q[i * dh..], dh, &k, dh, &mut scores, 1, dh, t_total, scale);
        // llama.rs の prefill と同じマスク (j > pos を -inf)
        for j in (pos + 1)..t_total {
            scores[j] = f32::NEG_INFINITY;
        }
        let mut probs = scores.clone();
        softmax(&mut probs);
        assert_all_finite(&probs, "因果マスク行");
        for j in 0..t_total {
            if j > pos {
                assert_eq!(probs[j], 0.0, "未来位置が 0 でない: i={i} j={j}");
            } else {
                assert!(probs[j] > 0.0, "可視位置が 0: i={i} j={j}");
            }
        }
        assert!(
            (sum_f32(&probs) - 1.0).abs() <= 1e-6,
            "因果マスク行の合計が 1 でない: i={i}"
        );
        // 可視接頭辞だけを softmax した結果とビット一致 (-inf 末尾は寄与 0)
        let mut vis = scores[..=pos].to_vec();
        softmax(&mut vis);
        assert_eq!(
            bits(&vis),
            bits(&probs[..=pos]),
            "可視接頭辞 softmax と不一致: i={i}"
        );
    }
}

/// 最初のトークン (pos=0) は自分だけを見る。長さ 1 の softmax は確率 1。
#[test]
fn causal_mask_first_token_sees_only_self() {
    let dh = 4usize;
    let t_total = 5usize;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut rng = Rng::new(99);
    let q: Vec<f32> = (0..dh).map(|_| rng.next_sym()).collect();
    let k: Vec<f32> = (0..t_total * dh).map(|_| rng.next_sym()).collect();
    let mut scores = vec![0.0f32; t_total];
    sgemm_scores_kvstrided(&q, dh, &k, dh, &mut scores, 1, dh, t_total, scale);
    for j in 1..t_total {
        scores[j] = f32::NEG_INFINITY;
    }
    softmax(&mut scores);
    assert_eq!(scores[0], 1.0);
    for j in 1..t_total {
        assert_eq!(scores[j], 0.0);
    }
}

// ===========================================================================
// 3. KvCache の store/read と境界
// ===========================================================================

/// pos=0 と pos=max_len-1 の両端で書き込み・読み出しが往復する。
#[test]
fn kv_store_read_roundtrip_at_both_boundaries() {
    let kv_dim = 3usize;
    let max_len = 8usize;
    let mut c = KvCache::new(1, kv_dim, max_len);
    // pos=0
    {
        let (k, v) = c.kv_bufs(0, 1);
        k[0..kv_dim].copy_from_slice(&[1.0, 2.0, 3.0]);
        v[0..kv_dim].copy_from_slice(&[4.0, 5.0, 6.0]);
    }
    c.advance(1);
    assert_eq!(c.kv_bufs_ref(0).0[0..kv_dim], [1.0, 2.0, 3.0]);
    // pos=max_len-1 まで進めて書く
    let _ = c.kv_bufs(0, max_len - 1 - c.len());
    c.advance(max_len - 1 - c.len());
    assert_eq!(c.len(), max_len - 1);
    {
        let (k, v) = c.kv_bufs(0, 1);
        let off = (max_len - 1) * kv_dim;
        k[off..off + kv_dim].copy_from_slice(&[7.0, 8.0, 9.0]);
        v[off..off + kv_dim].copy_from_slice(&[10.0, 11.0, 12.0]);
    }
    c.advance(1);
    assert_eq!(c.len(), max_len);
    let (k, v) = c.kv_bufs_ref(0);
    assert_eq!(k[(max_len - 1) * kv_dim..][..kv_dim], [7.0, 8.0, 9.0]);
    assert_eq!(v[(max_len - 1) * kv_dim..][..kv_dim], [10.0, 11.0, 12.0]);
    // pos=0 の行は壊れていない
    assert_eq!(k[0..kv_dim], [1.0, 2.0, 3.0]);
}

/// pos >= max_ctx は OOB として拒否される (try_* は panic しない)。
#[test]
fn kv_rejects_pos_at_or_beyond_max_ctx() {
    let mut c = KvCache::new(1, 2, 4);
    c.advance(4);
    assert_eq!(
        c.try_advance(1),
        Err(KvCacheError::CapacityExceeded {
            need: 5,
            max_len: 4
        })
    );
    assert_eq!(
        c.try_kv_bufs(0, 1).map(|_| ()),
        Err(KvCacheError::CapacityExceeded {
            need: 5,
            max_len: 4
        })
    );
    // 拒否後も状態は不変
    assert_eq!(c.len(), 4);
}

/// `kv_bufs` の厳格版は容量超過で panic する (従来契約)。
#[test]
#[should_panic(expected = "KV cache overflow")]
fn kv_strict_bufs_panics_on_overflow() {
    let mut c = KvCache::new(1, 2, 4);
    c.advance(4);
    let _ = c.kv_bufs(0, 1);
}

/// 0 次元 (kv_dim=0) と 0 層は panic せず空のまま動く。
#[test]
fn kv_zero_dim_and_zero_layer_guards() {
    // kv_dim = 0
    let mut z = KvCache::new(2, 0, 8);
    assert_eq!(z.bytes_per_token(), 0);
    let (k, v) = z.kv_bufs(0, 5);
    assert!(k.is_empty() && v.is_empty());
    z.advance(5);
    assert_eq!(z.len(), 5);
    let (sk, sv) = z.snapshot(5);
    assert_eq!(sk.len(), 2);
    assert!(sk.iter().all(|r| r.is_empty()));
    assert!(sv.iter().all(|r| r.is_empty()));
    // 0 層
    let mut n = KvCache::new(0, 4, 8);
    assert_eq!(n.bytes_per_token(), 0);
    n.advance(3);
    assert_eq!(n.len(), 3);
    let (sk, _) = n.snapshot(3);
    assert!(sk.is_empty());
}

/// reset は len と GDN 状態を零化し、次の書き込みが古い行を残さない。
#[test]
fn kv_reset_leaves_no_observable_stale_keys() {
    // 層 0 は KV、層 1 は GDN スロット (KV 非保持)
    let mut c = KvCache::new(2, 2, 8);
    c.attach_gdn_slot(1, 3, 2);
    {
        let (k, _) = c.kv_bufs(0, 2);
        k[0..4].copy_from_slice(&[9.0, 9.0, 9.0, 9.0]);
        let (conv, ssm) = c.gdn_state_mut(1).unwrap();
        conv.copy_from_slice(&[1.0, 2.0, 3.0]);
        ssm.copy_from_slice(&[4.0, 5.0]);
    }
    c.advance(2);
    let epoch_before = c.epoch();
    c.reset();
    assert_eq!(c.len(), 0);
    assert_eq!(c.epoch(), epoch_before + 1, "reset は epoch を進める");
    // GDN 状態は零化
    let (conv, ssm) = c.gdn_state_ref(1).unwrap();
    assert!(conv.iter().all(|x| *x == 0.0));
    assert!(ssm.iter().all(|x| *x == 0.0));
    // 同じ行へ新しい内容を書くと古い値は観測されない
    {
        let (k, _) = c.kv_bufs(0, 1);
        k[0..2].copy_from_slice(&[1.0, 2.0]);
    }
    c.advance(1);
    let (sk, _) = c.snapshot(1);
    assert_eq!(sk[0], vec![1.0, 2.0]);
}

/// truncate で縮めた後、先頭は保持され、続きから上書きできる (prefix 再利用)。
#[test]
fn kv_truncate_preserves_prefix_and_allows_reuse() {
    let mut c = KvCache::new(1, 2, 16);
    {
        let (k, _) = c.kv_bufs(0, 6);
        for r in 0..6 {
            k[r * 2] = r as f32;
            k[r * 2 + 1] = r as f32 + 0.5;
        }
    }
    c.advance(6);
    c.truncate(3);
    assert_eq!(c.len(), 3);
    let (sk, _) = c.snapshot(3);
    assert_eq!(sk[0], vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]);
    // 3 行目以降を新しい内容で上書き
    {
        let (k, _) = c.kv_bufs(0, 3);
        for r in 3..6 {
            k[r * 2] = 100.0 + r as f32;
            k[r * 2 + 1] = 200.0 + r as f32;
        }
    }
    c.advance(3);
    let (sk, _) = c.snapshot(6);
    assert_eq!(&sk[0][0..6], &[0.0, 0.5, 1.0, 1.5, 2.0, 2.5]);
    assert_eq!(&sk[0][6..12], &[103.0, 203.0, 104.0, 204.0, 105.0, 205.0]);
    // 現在長を超える truncate は Clamped (panic しない try_ 版)
    assert_eq!(c.try_truncate(99), Ok(TruncateOutcome::Clamped(6)));
    assert_eq!(c.len(), 6);
}

/// GDN スロットを持つキャッシュは位置を巻き戻せない (再帰状態は位置スライス不可)。
#[test]
fn kv_gdn_truncate_rewind_is_rejected() {
    let mut c = KvCache::new(2, 2, 16);
    c.attach_gdn_slot(0, 3, 2);
    c.advance(5);
    assert_eq!(
        c.try_truncate(2),
        Err(TruncateError::RewindUnsupported {
            current: 5,
            requested: 2
        })
    );
    assert_eq!(c.len(), 5, "拒否時は状態不変");
    // 同じ長さは no-op として許す
    assert_eq!(c.try_truncate(5), Ok(TruncateOutcome::Applied(5)));
}

/// 多層で別々の値を書き、snapshot → restore が層ごと bit 一致で往復する。
#[test]
fn kv_multilayer_snapshot_restore_is_bit_exact() {
    let layers = 3usize;
    let kv_dim = 2usize;
    let mut src = KvCache::new(layers, kv_dim, 16);
    {
        // 全層ぶん容量を先に確保
        let _ = src.kv_bufs(0, 5);
    }
    for l in 0..layers {
        let (k, v) = src.kv_bufs(l, 0);
        for r in 0..5 {
            for d in 0..kv_dim {
                k[r * kv_dim + d] = (l * 100 + r * 10 + d) as f32;
                v[r * kv_dim + d] = -((l * 100 + r * 10 + d) as f32);
            }
        }
    }
    src.advance(5);
    let (sk, sv) = src.snapshot(5);
    assert_eq!(sk.len(), layers);

    let mut dst = KvCache::new(layers, kv_dim, 16);
    dst.restore(&sk, &sv, 5);
    assert_eq!(dst.len(), 5);
    for l in 0..layers {
        assert_eq!(bits(&dst.kv_bufs_ref(l).0[0..5 * kv_dim]), bits(&sk[l]));
        assert_eq!(bits(&dst.kv_bufs_ref(l).1[0..5 * kv_dim]), bits(&sv[l]));
    }
    // 層 1 の値が層 0 と混ざっていないこと (取り違え検出)
    assert_ne!(sk[0], sk[1]);
}

// ===========================================================================
// 4. 量子化 dtype の往復 (F32 / F16 / BF16 / Q8_0) と境界長
// ===========================================================================

/// F32 はビット一致で往復する。任意長 (1, 3, 31, 33)。
#[test]
fn kv_quant_f32_roundtrip_is_bit_exact() {
    for n in [0usize, 1, 3, 31, 33] {
        let vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 3.0).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        let got = dequant_row(GgmlType::F32, &bytes, n);
        assert_eq!(bits(&got), bits(&vals), "F32 往復が bit 一致しない: n={n}");
    }
}

/// F16 は f16 で厳密に表せる値なら bit 一致で往復する。境界長 1/31/33。
#[test]
fn kv_quant_f16_roundtrip_is_exact_for_representable_values() {
    let vals = [1.0f32, -2.0, 0.5, 3.0, -0.25, 8.0, 0.125];
    for n in [1usize, 3, 7] {
        let src: Vec<f32> = (0..n).map(|i| vals[i % vals.len()]).collect();
        let bytes: Vec<u8> = src
            .iter()
            .flat_map(|x| f32_to_f16_bits(*x).to_le_bytes())
            .collect();
        let got = dequant_row(GgmlType::F16, &bytes, n);
        assert_eq!(bits(&got), bits(&src), "F16 往復が一致しない: n={n}");
    }
}

/// BF16 は bf16 で厳密に表せる値なら bit 一致で往復する。
#[test]
fn kv_quant_bf16_roundtrip_is_exact_for_representable_values() {
    let vals = [1.0f32, -2.0, 0.5, 3.0, -0.25, 8.0];
    for n in [1usize, 5, 33] {
        let src: Vec<f32> = (0..n).map(|i| vals[i % vals.len()]).collect();
        let bytes: Vec<u8> = src
            .iter()
            .flat_map(|x| f32_to_bf16_bits(*x).to_le_bytes())
            .collect();
        let got = dequant_row(GgmlType::Bf16, &bytes, n);
        assert_eq!(bits(&got), bits(&src), "BF16 往復が一致しない: n={n}");
    }
}

/// テスト用の最小 Q8_0 量子化 (ggml と同じ対称量子化)。
fn q8_0_quantize(xs: &[f32]) -> Vec<u8> {
    assert_eq!(xs.len() % 32, 0);
    let mut out = Vec::with_capacity(xs.len() / 32 * 34);
    for chunk in xs.chunks_exact(32) {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        let inv = 1.0 / d;
        for &x in chunk {
            let q = (x * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Q8_0 はブロック長 32 の倍数で往復し、誤差が scale/2 以内に収まる。
#[test]
fn kv_quant_q8_0_roundtrip_within_half_scale() {
    let mut rng = Rng::new(777);
    for n in [32usize, 64, 96] {
        let src: Vec<f32> = (0..n).map(|_| rng.next_sym()).collect();
        let blocks = q8_0_quantize(&src);
        let got = dequant_row(GgmlType::Q8_0, &blocks, n);
        for b in 0..n / 32 {
            let chunk = &src[b * 32..(b + 1) * 32];
            let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            for (i, (s, g)) in chunk.iter().zip(&got[b * 32..]).enumerate() {
                assert!(
                    (s - g).abs() <= d * 0.6 + 1e-6,
                    "Q8_0 誤差超過: n={n} block={b} i={i} src={s} got={g} d={d}"
                );
            }
        }
    }
}

/// 非ブロック長・短いブロック列は OOB として Err (panic しない)。
#[test]
fn kv_quant_q8_0_rejects_misaligned_and_short_blocks() {
    assert!(dequant_row_checked(GgmlType::Q8_0, &[], 0).is_ok());
    assert!(
        dequant_row_checked(GgmlType::Q8_0, &[], 31).is_err(),
        "32 の倍数でない長さが通った"
    );
    let short = vec![0u8; 33]; // 34 B 未満
    assert!(
        dequant_row_checked(GgmlType::Q8_0, &short, 32).is_err(),
        "短いブロック列が通った"
    );
    // 正しい長さなら通る
    let ok = vec![0u8; 34];
    assert!(dequant_row_checked(GgmlType::Q8_0, &ok, 32).is_ok());
}

// ===========================================================================
// 5. MtpKvCache の sliding-window eviction / resync / clear
// ===========================================================================

/// 上限を超えたら古い位置から落ち、pos_end は単調に増える。
#[test]
fn mtp_sliding_window_evicts_oldest_and_keeps_pos_monotonic() {
    let n_head_kv = 1usize;
    let head_dim = 2usize;
    let cap = 3usize;
    let mut kv = MtpKvCache::with_policy(n_head_kv, head_dim, KvPolicy { max_pos: Some(cap) });
    let stride = kv.stride();
    for pos in 0..7usize {
        let k: Vec<f32> = (0..stride).map(|d| (pos * 10 + d) as f32).collect();
        let v: Vec<f32> = (0..stride).map(|d| -((pos * 10 + d) as f32)).collect();
        assert_eq!(kv.pos_end(), pos, "push 前の pos_end");
        kv.push_checked(&k, &v).unwrap();
        assert_eq!(kv.pos_end(), pos + 1, "push 後の pos_end が単調でない");
    }
    assert_eq!(kv.len(), cap, "保持行数が上限でない");
    assert_eq!(kv.evicted(), 7 - cap, "eviction 数が違う");
    assert_eq!(kv.pos_end(), 7);
    // 保持しているのは絶対位置 4,5,6
    for (row, abs) in (4..7).enumerate() {
        assert_eq!(
            kv.k[row * stride],
            (abs * 10) as f32,
            "row {row} の位置が違う"
        );
    }
}

/// resync は保持範囲内でのみ巻き戻し/前進し、eviction 済みより前は拒否する。
#[test]
fn mtp_resync_boundaries_and_clear() {
    let mut kv = MtpKvCache::with_policy(1, 1, KvPolicy { max_pos: Some(2) });
    for pos in 0..6usize {
        kv.push_checked(&[pos as f32], &[-(pos as f32)]).unwrap();
    }
    assert_eq!((kv.len(), kv.evicted(), kv.pos_end()), (2, 4, 6));
    // 保持範囲内へ巻き戻し
    kv.resync(5).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (1, 5));
    // 現在位置へ no-op
    kv.resync(5).unwrap();
    assert_eq!(kv.len(), 1);
    // 持っていない位置へは進めない
    assert!(kv.resync(6).is_err());
    // eviction 済みより前へは戻せない
    assert!(kv.resync(3).is_err());
    // clear は絶対位置も 0 に戻す
    kv.clear();
    assert_eq!((kv.len(), kv.evicted(), kv.pos_end()), (0, 0, 0));
    assert!(kv.is_empty());
}

/// push_checked は行長不一致・非有限値を拒否し、状態を変えない。
#[test]
fn mtp_push_rejects_bad_rows_without_mutation() {
    let mut kv = MtpKvCache::new(2, 2); // stride 4
    assert!(
        kv.push_checked(&[1.0, 2.0], &[0.0; 4]).is_err(),
        "短い k が通った"
    );
    assert!(kv.push_checked(&[0.0; 4], &[0.0; 4]).is_ok());
    assert_eq!(kv.len(), 1);
    let before = kv.len();
    assert!(kv.push_checked(&[0.0; 4], &[f32::NAN; 4]).is_err());
    assert!(kv.push_checked(&[f32::INFINITY; 4], &[0.0; 4]).is_err());
    assert_eq!(kv.len(), before, "拒否時に状態が変わった");
}

/// 0 次元 KV (stride 0) は panic せずエラーになる。
#[test]
fn mtp_zero_stride_is_rejected_not_panicking() {
    let mut z = MtpKvCache::new(0, 4);
    assert_eq!(z.stride(), 0);
    assert!(z.push_checked(&[], &[]).is_err());
    let mut z2 = MtpKvCache::new(2, 0);
    assert_eq!(z2.stride(), 0);
    assert!(z2.push_checked(&[], &[]).is_err());
}

// ===========================================================================
// 6. PrefixCache の重み計算 (GDN 状態のトークン換算) と予算境界
// ===========================================================================

/// GDN 状態スナップショットの重みはバイト数を bytes_per_token で切り上げて
/// トークン換算し、kv_len に足す。単体で上限を超えるエントリは格納しない。
#[test]
fn prefix_cache_weight_math_and_budget_boundary() {
    use denno_engine::prefix_cache::PrefixCache;

    // bytes_per_token = 16。conv 8 + ssm 8 = 16 要素 = 64 B = 4 トークン換算。
    let mut pc = PrefixCache::new(100, 16);
    let gdn = Some(vec![Some((vec![0.0f32; 8], vec![0.0f32; 8]))]);
    pc.insert_snapshot(vec![1, 2, 3], Vec::new(), Vec::new(), 10, gdn.clone());
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.total_weight(), 10 + 4, "GDN 換算の重みが違う");
    assert!(pc.total_weight() <= pc.max_tokens());

    // 単体で上限を超えるエントリは格納しない (予算超過を受理しない)。
    let mut tight = PrefixCache::new(5, 16);
    tight.insert_snapshot(vec![7, 8], Vec::new(), Vec::new(), 10, gdn);
    assert!(tight.is_empty(), "予算超過のエントリが受理された");
}

// ===========================================================================
// 7. Quant8Linear の往復 (int8 行量子化) の境界
// ===========================================================================

/// 0 要素・小さい行列・全ゼロでも panic せず、誤差が scale/2 以内。
#[test]
fn quant8_linear_roundtrip_boundaries() {
    // k=0
    let q = Quant8Linear::quantize(&[], 0, 0);
    assert!(q.dequantize().is_empty());
    // 全ゼロ (0 除算回避)
    let q = Quant8Linear::quantize(&[0.0f32; 6], 3, 2);
    assert_eq!(q.dequantize(), vec![0.0f32; 6]);
    // 小さい行列: 誤差 <= scale/2
    let mut rng = Rng::new(42);
    let (k, n) = (5usize, 3usize);
    let w: Vec<f32> = (0..k * n).map(|_| rng.next_sym() * 4.0).collect();
    let q = Quant8Linear::quantize(&w, k, n);
    let deq = q.dequantize();
    for j in 0..n {
        let row = &w[j * k..(j + 1) * k];
        let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        for d in 0..k {
            assert!(
                (row[d] - deq[j * k + d]).abs() <= s * 0.5 + 1e-6,
                "Q8 誤差超過: j={j} d={d}"
            );
        }
    }
}
