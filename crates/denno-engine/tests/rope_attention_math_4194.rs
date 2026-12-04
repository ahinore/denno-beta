//! task 4194: RoPE の周波数・高位置数学、因果 attention マスク、GQA の head 割当を
//! CPU だけで固定する。GPU / docker / push は使わない。外部コードも読まない。
//!
//! 既存の `kv_rope_gdn_math_3959.rs` (pos = 0/1/512/4096/16384/65535 のノルム・
//! 相対位置) と `attn_softmax_bounds_3037.rs` (因果界・softmax) を補完する角度で、
//! 次を検査する:
//!
//! 1. `tensor::rope_row` / `tensor::rope_rows` (dense rotate_half) と
//!    `model::qwen4exp_attn::rope_neox_partial` (partial NeoX) のノルム保存を
//!    pos = 0, 1, 127, 4096, 65535、標準次元と部分回転次元の組で確認する。
//! 2. pos == 0 の恒等性と、中程度の p, d での相対位置加法性
//!    `dot(RoPE(q,p+d), RoPE(k,p)) == dot(RoPE(q,d), RoPE(k,0))`。
//! 3. 高位置 (65535, 131072) で有限・非 NaN・ノルム保存・潰れなし。
//! 4. 奇数/ゼロ回転次元・空行・`freq_base` の端値 (0/負/NaN/inf/1/huge) で
//!    パニックせず有限に留まること。
//! 5. 因果 attention: 未来 (j > i) の KV をゼロ化・巨大化しても行 i の出力が
//!    ビット不変であること。
//! 6. GQA: 全 query head h が `h / (n_head / n_head_kv)` にきれいに対応し、
//!    同じ kv head を共有する head が同じ出力になること。
//!
//! 実モデルは使わない。合成 GGUF に F32 の重みを置いた小さな full attention 層
//! (`AttnLayer`) を CPU で回す。数値は `to_bits()` で比べ、許容差を置くのは
//! f64 参照との比較だけ。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::Qwen4ExpParams;
use denno_engine::model::qwen4exp_attn::{rope_neox_partial, AttnCache, AttnLayer};
use denno_engine::tensor::{rope_row, rope_rows};

// ---------------------------------------------------------------------------
// 決定的な入力
// ---------------------------------------------------------------------------

/// 線形合同法 (プロセス外の状態を持たない)。
fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt()
}

/// head ごとのノルム保存 (相対差 <= 1e-5) と全要素有限を確認する。
fn assert_heads_norm_preserved(src: &[f32], got: &[f32], heads: usize, dh: usize, what: &str) {
    assert_eq!(src.len(), heads * dh, "{what}: 入力長");
    assert_eq!(got.len(), heads * dh, "{what}: 出力長");
    for (i, v) in got.iter().enumerate() {
        assert!(v.is_finite(), "{what}: 要素 {i} が非有限 ({v})");
    }
    for h in 0..heads {
        let base = h * dh;
        let n0 = norm(&src[base..base + dh]);
        let n1 = norm(&got[base..base + dh]);
        let rel = (n0 - n1).abs() / n0.max(1e-30);
        assert!(rel <= 1e-5, "{what}: head {h} のノルム相対差 {rel:.3e}");
    }
}

fn assert_all_finite(x: &[f32], what: &str) {
    for (i, v) in x.iter().enumerate() {
        assert!(v.is_finite(), "{what}: 要素 {i} が非有限 ({v})");
    }
}

fn assert_bits_eq(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: 長さが違う");
    for i in 0..got.len() {
        assert_eq!(
            got[i].to_bits(),
            want[i].to_bits(),
            "{what}: 要素 {i} が {} と {} で違う",
            got[i],
            want[i]
        );
    }
}

// ---------------------------------------------------------------------------
// 1. ノルム保存 (標準 / 部分回転次元)
// ---------------------------------------------------------------------------

const POSITIONS: [usize; 5] = [0, 1, 127, 4096, 65_535];
const THETAS: [f32; 3] = [10_000.0, 1.0e6, 1.0e7];

#[test]
fn dense_rope_preserves_norm_across_positions_and_dims() {
    for &theta in &THETAS {
        for &dh in &[8usize, 64, 128] {
            let heads = 4usize;
            let src = lcg_vec(heads * dh, 4194_10 + dh as u64);
            for &pos in &POSITIONS {
                let mut x = src.clone();
                rope_row(&mut x, heads, dh, pos, theta);
                assert_heads_norm_preserved(
                    &src,
                    &x,
                    heads,
                    dh,
                    &format!("dense theta={theta} dh={dh} pos={pos}"),
                );
            }
        }
    }
}

#[test]
fn partial_neox_rope_preserves_norm_across_positions_and_rotary_dims() {
    // (dh, n_rot) の組。n_rot < dh では残りが恒等、n_rot == dh は全回転。
    let shapes = [
        (64usize, 64usize),
        (64, 32),
        (64, 16),
        (64, 2),
        (128, 64),
        (8, 8),
        (8, 4),
    ];
    for &theta in &THETAS {
        for &(dh, n_rot) in &shapes {
            let heads = 4usize;
            let src = lcg_vec(heads * dh, 4194_20 + (dh * 7 + n_rot) as u64);
            for &pos in &POSITIONS {
                let mut x = src.clone();
                rope_neox_partial(&mut x, heads, dh, n_rot, pos, theta);
                assert_heads_norm_preserved(
                    &src,
                    &x,
                    heads,
                    dh,
                    &format!("neox theta={theta} dh={dh} n_rot={n_rot} pos={pos}"),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. pos == 0 の恒等性 / 相対位置加法性
// ---------------------------------------------------------------------------

#[test]
fn rope_at_position_zero_is_identity() {
    let heads = 3usize;
    let (dh, n_rot) = (32usize, 16usize);
    let src = lcg_vec(heads * dh, 4194_30);
    for &theta in &THETAS {
        let mut dense = src.clone();
        rope_row(&mut dense, heads, dh, 0, theta);
        // 角度 0 -> cos=1, sin=0 なのでビット恒等。
        assert_eq!(bits(&dense), bits(&src), "dense theta={theta} pos=0");

        let mut neox = src.clone();
        rope_neox_partial(&mut neox, heads, dh, n_rot, 0, theta);
        assert_eq!(bits(&neox), bits(&src), "neox theta={theta} pos=0");

        // 許容差 1e-6 でも当然通る。
        for (a, b) in dense.iter().zip(&src) {
            assert!((a - b).abs() <= 1e-6, "dense pos=0 が恒等でない");
        }
        for (a, b) in neox.iter().zip(&src) {
            assert!((a - b).abs() <= 1e-6, "neox pos=0 が恒等でない");
        }
    }
}

#[test]
fn relative_position_property_moderate_positions() {
    // dot(RoPE(q, p+d), RoPE(k, p)) == dot(RoPE(q, d), RoPE(k, 0))
    let heads = 2usize;
    let dh = 32usize;
    let width = heads * dh;
    let q = lcg_vec(width, 4194_31);
    let k = lcg_vec(width, 4194_32);
    let theta = 10_000.0f32;
    for &p in &[0usize, 1, 127] {
        for &d in &[1usize, 8, 127] {
            if p + d > 1024 {
                continue;
            }
            // dense
            let mut qpd = q.clone();
            rope_row(&mut qpd, heads, dh, p + d, theta);
            let mut kp = k.clone();
            rope_row(&mut kp, heads, dh, p, theta);
            let lhs = dot(&qpd, &kp);
            let mut qd = q.clone();
            rope_row(&mut qd, heads, dh, d, theta);
            let rhs = dot(&qd, &k);
            assert!(
                (lhs - rhs).abs() <= 1e-4,
                "dense p={p} d={d}: lhs={lhs:.9} rhs={rhs:.9} 差={:.3e}",
                (lhs - rhs).abs()
            );

            // partial NeoX (回転する先頭 n_rot 次元で同じ加法性)
            let n_rot = 16usize;
            let mut qpd = q.clone();
            rope_neox_partial(&mut qpd, heads, dh, n_rot, p + d, theta);
            let mut kp = k.clone();
            rope_neox_partial(&mut kp, heads, dh, n_rot, p, theta);
            let lhs = dot(&qpd, &kp);
            let mut qd = q.clone();
            rope_neox_partial(&mut qd, heads, dh, n_rot, d, theta);
            let rhs = dot(&qd, &k);
            assert!(
                (lhs - rhs).abs() <= 1e-4,
                "neox p={p} d={d}: lhs={lhs:.9} rhs={rhs:.9} 差={:.3e}",
                (lhs - rhs).abs()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 高位置の有限性・非潰れ
// ---------------------------------------------------------------------------

#[test]
fn high_positions_are_finite_and_not_collapsed() {
    let heads = 4usize;
    let (dh, n_rot) = (64usize, 32usize);
    let src = lcg_vec(heads * dh, 4194_40);
    for &theta in &[10_000.0f32, 1.0e7] {
        for &pos in &[65_535usize, 131_072] {
            let mut dense = src.clone();
            rope_row(&mut dense, heads, dh, pos, theta);
            assert_all_finite(&dense, &format!("dense theta={theta} pos={pos}"));
            assert_heads_norm_preserved(
                &src,
                &dense,
                heads,
                dh,
                &format!("dense theta={theta} pos={pos}"),
            );
            // 潰れ検出: 元の入力と少なくとも 1 要素は有意に違う。
            let moved = dense.iter().zip(&src).any(|(a, b)| (a - b).abs() > 1e-3);
            assert!(moved, "dense theta={theta} pos={pos}: 回転が潰れている");

            let mut neox = src.clone();
            rope_neox_partial(&mut neox, heads, dh, n_rot, pos, theta);
            assert_all_finite(&neox, &format!("neox theta={theta} pos={pos}"));
            assert_heads_norm_preserved(
                &src,
                &neox,
                heads,
                dh,
                &format!("neox theta={theta} pos={pos}"),
            );
            let moved = neox.iter().zip(&src).any(|(a, b)| (a - b).abs() > 1e-3);
            assert!(moved, "neox theta={theta} pos={pos}: 回転が潰れている");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 端形状・freq_base 端値 (パニックしない・有限)
// ---------------------------------------------------------------------------

#[test]
fn rope_edge_shapes_do_not_panic() {
    // 奇数 dh: 末尾 1 次元は回転されず恒等、ノルムは保存される。
    let (heads, dh) = (2usize, 7usize);
    let src = lcg_vec(heads * dh, 4194_50);
    let mut x = src.clone();
    rope_row(&mut x, heads, dh, 123, 10_000.0);
    assert_heads_norm_preserved(&src, &x, heads, dh, "dense dh=7 (奇数)");
    assert_eq!(x[6], src[6], "奇数 dh の末尾次元が動いた");

    // ゼロ次元・ゼロ head は no-op。
    let mut empty: Vec<f32> = Vec::new();
    rope_row(&mut empty, 0, 8, 5, 10_000.0);
    assert!(empty.is_empty());
    let mut z = vec![0.0f32; 0];
    rope_row(&mut z, 3, 0, 5, 10_000.0);
    assert!(z.is_empty());
    // 空行 (rows = 0)。
    let mut none = vec![1.0f32; 16];
    let before = none.clone();
    rope_rows(&mut none, 0, 2, 8, 5, 10_000.0);
    assert_eq!(bits(&none), bits(&before), "rows=0 が no-op でない");

    // 奇数 n_rot: 対の外側の次元は恒等、ノルム保存。
    let (dh, n_rot) = (8usize, 7usize);
    let src = lcg_vec(heads * dh, 4194_51);
    let mut x = src.clone();
    rope_neox_partial(&mut x, heads, dh, n_rot, 9, 10_000.0);
    assert_heads_norm_preserved(&src, &x, heads, dh, "neox n_rot=7 (奇数)");
    // n_rot=7 は対 (j, j+3) を j=0..3 で回す。次元 6,7 は触らない。
    for h in 0..heads {
        assert_eq!(
            x[h * dh + 6],
            src[h * dh + 6],
            "n_rot 奇数で次元 6 が動いた"
        );
        assert_eq!(
            x[h * dh + 7],
            src[h * dh + 7],
            "n_rot 奇数で次元 7 が動いた"
        );
    }

    // ゼロ回転次元は no-op。
    let mut x = src.clone();
    rope_neox_partial(&mut x, heads, dh, 0, 9, 10_000.0);
    assert_eq!(bits(&x), bits(&src), "n_rot=0 が no-op でない");

    // n_rot > dh (不正形状): 範囲外アクセスせず安全に有界に留まること。
    // 実形状では起きないが、helper 単体の堅牢性として固定する。
    let mut x = src.clone();
    rope_neox_partial(&mut x, heads, dh, 16, 9, 10_000.0);
    assert_all_finite(&x, "neox n_rot=16 > dh=8");
    assert_heads_norm_preserved(&src, &x, heads, dh, "neox n_rot>dh");
}

#[test]
fn rope_freq_base_edge_values_are_safe() {
    let (heads, dh, n_rot) = (2usize, 16usize, 8usize);
    let src = lcg_vec(heads * dh, 4194_60);
    // 0 / 負 / NaN は回転しない (恒等)、inf / 1.0 / 巨大は有限に回る。
    for &theta in &[0.0f32, -1.0, -1.0e6, f32::NAN, f32::INFINITY, 1.0, 1.0e30] {
        let mut dense = src.clone();
        rope_row(&mut dense, heads, dh, 4096, theta);
        assert_all_finite(&dense, &format!("dense freq_base={theta}"));

        let mut neox = src.clone();
        rope_neox_partial(&mut neox, heads, dh, n_rot, 4096, theta);
        assert_all_finite(&neox, &format!("neox freq_base={theta}"));

        // theta が 0 以下/NaN のときは恒等に倒す実装契約。
        if !(theta > 0.0) {
            assert_eq!(
                bits(&dense),
                bits(&src),
                "freq_base={theta} で dense が恒等でない"
            );
            assert_eq!(
                bits(&neox),
                bits(&src),
                "freq_base={theta} で neox が恒等でない"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 合成 GGUF -> AttnLayer (qwen4exp_attn_batch.rs / attn_softmax_bounds_3037.rs と
// 同じ最小構成。寸法だけ小さい)
// ---------------------------------------------------------------------------

const N_LAYER: usize = 4;
const N_EMBD: usize = 16;
const HEAD_DIM: usize = 8;
const N_ROT: usize = 4;
const ROPE_THETA: f32 = 1e4;
const RMS_EPS: f32 = 1e-6;
/// full attention は層 3 だけ ((3 + 1) % 4 == 0)。
const ATTN_LAYER: usize = 3;

const ALIGN: usize = 32;
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const TY_F32: u32 = 0;

enum Kv {
    U32(u32),
    Str(&'static str),
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::U32(v) => {
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Str(s) => {
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                push_str(b, s);
            }
        }
    }
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
}

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// 最小 GGUF (v3) を書き出す。データ部は 32 B 整列、テンソルは与えた順に並ぶ。
fn write_gguf(path: &Path, kvs: &[(&'static str, Kv)], tensors: &[TensorSpec]) {
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&((kvs.len() + 1) as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut head, k);
        v.write(&mut head);
    }
    push_str(&mut head, "general.alignment");
    Kv::U32(ALIGN as u32).write(&mut head);

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0usize;
    for t in tensors {
        offsets.push(cur);
        cur = align_up(cur + t.data.len(), ALIGN);
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        push_str(&mut head, &t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.to_le_bytes());
        head.extend_from_slice(&(*off as u64).to_le_bytes());
    }

    let mut out = head;
    out.resize(align_up(out.len(), ALIGN), 0);
    for t in tensors {
        out.extend_from_slice(&t.data);
        out.resize(align_up(out.len(), ALIGN), 0);
    }
    std::fs::write(path, out).expect("テスト GGUF の書き出し");
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "denno_rope_attn_math_4194_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(2) | 1)
    }
    fn next_sym(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 40) as u32;
        u as f32 / (1u32 << 24) as f32 - 0.5
    }
}

fn f32_data(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `k` 列 `n` 行 (GGUF は ne0 = 列が連続) の F32 行列を擬似乱数で埋める。
fn f32_matrix(k: usize, n: usize, rng: &mut Rng) -> Vec<u8> {
    let mut v = Vec::with_capacity(k * n);
    for _ in 0..k * n {
        v.push(rng.next_sym());
    }
    f32_data(&v)
}

fn params(n_head: usize, n_head_kv: usize, dh: usize) -> Qwen4ExpParams {
    Qwen4ExpParams {
        n_layer: N_LAYER,
        n_ctx: 64,
        n_embd: N_EMBD,
        n_head,
        n_head_kv,
        n_embd_head_k: dh,
        n_embd_head_v: dh,
        rms_eps: RMS_EPS,
        n_rot: N_ROT,
        rope_sections: [2, 2, 2, 0],
        rope_freq_base: ROPE_THETA,
        n_expert: 2,
        n_expert_used: 1,
        n_ff_exp: 8,
        n_ff_shexp: 8,
        ssm_d_conv: 4,
        ssm_d_state: 4,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 4,
        full_attn_interval: 4,
        n_hc: 2,
        hc_low_rank: 4,
        indexer_n_head: 1,
        indexer_head_size: 4,
        indexer_top_k: 8,
        compress_ratios: vec![0, 0, 0, 4],
        n_embd_per_layer: 0,
        ple_layers: Vec::new(),
        ple_ngram_size: 0,
        ple_heads_per_ngram: 0,
        ple_conv_kernel: 0,
        ple_eos_token_id: 0,
        ple_image_token_id: 0,
        ple_layer_multipliers: Vec::new(),
        ple_head_offsets: Vec::new(),
        ple_head_vocab_sizes: Vec::new(),
        n_vocab: 8,
    }
}

/// full attention 層 1 本ぶんのテンソル (全部 F32、値は擬似乱数)。
fn layer_tensors(n_head: usize, n_head_kv: usize, dh: usize, seed: u64) -> Vec<TensorSpec> {
    let n = |s: &str| format!("blk.{ATTN_LAYER}.{s}");
    let q_rows = 2 * n_head * dh;
    let kv_rows = n_head_kv * dh;
    let mut rng = Rng::new(seed);
    let spec = |name: String, dims: Vec<u64>, k: usize, rows: usize, rng: &mut Rng| TensorSpec {
        name,
        dims,
        ty: TY_F32,
        data: f32_matrix(k, rows, rng),
    };
    let q = spec(
        n("attn_q.weight"),
        vec![N_EMBD as u64, q_rows as u64],
        N_EMBD,
        q_rows,
        &mut rng,
    );
    let k = spec(
        n("attn_k.weight"),
        vec![N_EMBD as u64, kv_rows as u64],
        N_EMBD,
        kv_rows,
        &mut rng,
    );
    let v = spec(
        n("attn_v.weight"),
        vec![N_EMBD as u64, kv_rows as u64],
        N_EMBD,
        kv_rows,
        &mut rng,
    );
    let o = spec(
        n("attn_output.weight"),
        vec![(n_head * dh) as u64, N_EMBD as u64],
        n_head * dh,
        N_EMBD,
        &mut rng,
    );
    let qn: Vec<f32> = (0..dh).map(|_| 0.5 + rng.next_sym().abs()).collect();
    let kn: Vec<f32> = (0..dh).map(|_| 0.5 + rng.next_sym().abs()).collect();
    vec![
        q,
        k,
        v,
        o,
        TensorSpec {
            name: n("attn_q_norm.weight"),
            dims: vec![dh as u64],
            ty: TY_F32,
            data: f32_data(&qn),
        },
        TensorSpec {
            name: n("attn_k_norm.weight"),
            dims: vec![dh as u64],
            ty: TY_F32,
            data: f32_data(&kn),
        },
    ]
}

fn kvs() -> Vec<(&'static str, Kv)> {
    vec![("general.architecture", Kv::Str("qwen4exp"))]
}

fn build_layer(dir: &TempDir, n_head: usize, n_head_kv: usize, dh: usize) -> AttnLayer {
    let path = dir.path(&format!("nh{n_head}_kv{n_head_kv}_dh{dh}.gguf"));
    let seed = 3000 + (n_head * 31 + n_head_kv + dh) as u64;
    write_gguf(&path, &kvs(), &layer_tensors(n_head, n_head_kv, dh, seed));
    let f = GgufFile::open(&path).expect("合成 GGUF を開けない");
    let p = params(n_head, n_head_kv, dh);
    AttnLayer::from_gguf(&f, &p, ATTN_LAYER).expect("AttnLayer::from_gguf")
}

// ---------------------------------------------------------------------------
// 5. 因果 attention: 未来 (j > i) は行 i に影響しない
// ---------------------------------------------------------------------------

#[test]
fn causal_future_kv_has_zero_influence_on_row_i() {
    let dir = TempDir::new("causal");
    let layer = build_layer(&dir, 4, 2, HEAD_DIM);
    let (row, qd) = (layer.kv_dim(), layer.q_dim());
    let ntok = 6usize;
    let mut rng = Rng::new(4194_70);
    let ks: Vec<Vec<f32>> = (0..ntok)
        .map(|_| (0..row).map(|_| rng.next_sym()).collect())
        .collect();
    let vs: Vec<Vec<f32>> = (0..ntok)
        .map(|_| (0..row).map(|_| rng.next_sym()).collect())
        .collect();
    let qs: Vec<f32> = (0..ntok * qd).map(|_| rng.next_sym()).collect();

    let mut full = AttnCache::new(N_LAYER, 2, HEAD_DIM, 64).unwrap();
    for j in 0..ntok {
        full.push(ATTN_LAYER, &ks[j], &vs[j]).unwrap();
    }
    let before = layer.attend_batch(&qs, ntok, &full, ATTN_LAYER).unwrap();
    assert_all_finite(&before, "因果 attention の batch 出力");

    // 未来側 (4,5) をゼロ化したキャッシュ / 巨大値に差し替えたキャッシュ。
    for (tag, scale) in [("zero", 0.0f32), ("huge", 1.0e6)] {
        let mut cache = AttnCache::new(N_LAYER, 2, HEAD_DIM, 64).unwrap();
        for j in 0..ntok {
            if j < 4 {
                cache.push(ATTN_LAYER, &ks[j], &vs[j]).unwrap();
            } else {
                let k: Vec<f32> = ks[j].iter().map(|x| x * scale).collect();
                let v: Vec<f32> = vs[j].iter().map(|x| x * scale).collect();
                cache.push(ATTN_LAYER, &k, &v).unwrap();
            }
        }
        let after = layer.attend_batch(&qs, ntok, &cache, ATTN_LAYER).unwrap();
        // 行 i (i < 4) は j <= i しか見ないので未来の改変に不変。
        for i in 0..4 {
            assert_bits_eq(
                &after[i * qd..(i + 1) * qd],
                &before[i * qd..(i + 1) * qd],
                &format!("future={tag} の行 {i}"),
            );
        }
        // 改変が効いていること (空振り検出): 行 4 か 5 は変わる。
        let changed = (4..ntok)
            .any(|i| bits(&after[i * qd..(i + 1) * qd]) != bits(&before[i * qd..(i + 1) * qd]));
        assert!(
            changed,
            "future={tag}: 未来 KV を変えたのに末尾行が変わらない"
        );
    }

    // 各トークンは「先頭 i+1 行だけのキャッシュ」での 1 トークン版とビット一致。
    for i in 0..ntok {
        let mut prefix = AttnCache::new(N_LAYER, 2, HEAD_DIM, 64).unwrap();
        for j in 0..=i {
            prefix.push(ATTN_LAYER, &ks[j], &vs[j]).unwrap();
        }
        let one = layer
            .attend(&qs[i * qd..(i + 1) * qd], &prefix, ATTN_LAYER)
            .unwrap();
        assert_bits_eq(
            &before[i * qd..(i + 1) * qd],
            &one,
            &format!("batch 行 {i} と prefix 1 トークン版"),
        );
    }
}

// ---------------------------------------------------------------------------
// 6. GQA head 割当
// ---------------------------------------------------------------------------

#[test]
fn gqa_maps_every_query_head_to_h_div_group() {
    let dir = TempDir::new("gqa_map");
    for &(n_head, n_kv) in &[(8usize, 2usize), (6, 3), (4, 1), (4, 4), (12, 4)] {
        let layer = build_layer(&dir, n_head, n_kv, HEAD_DIM);
        let group = n_head / n_kv;
        let mut seen = vec![false; n_kv];
        for h in 0..n_head {
            let hk = layer.kv_head(h);
            assert_eq!(hk, h / group, "n_head={n_head} n_kv={n_kv} h={h}");
            assert!(
                hk < n_kv,
                "n_head={n_head} n_kv={n_kv} h={h}: {hk} が範囲外"
            );
            seen[hk] = true;
        }
        assert!(
            seen.iter().all(|s| *s),
            "n_head={n_head} n_kv={n_kv}: 使われない kv head がある"
        );
        // 末尾 head は最後の kv head を読む。
        assert_eq!(layer.kv_head(n_head - 1), n_kv - 1);
    }
}

#[test]
fn gqa_heads_sharing_a_kv_head_produce_identical_output() {
    let dir = TempDir::new("gqa_share");
    let layer = build_layer(&dir, 4, 2, HEAD_DIM);
    let (row, qd) = (layer.kv_dim(), layer.q_dim());
    let mut rng = Rng::new(4194_80);
    let ntok = 3usize;
    let mut cache = AttnCache::new(N_LAYER, 2, HEAD_DIM, 64).unwrap();
    for _ in 0..ntok {
        let k: Vec<f32> = (0..row).map(|_| rng.next_sym()).collect();
        let v: Vec<f32> = (0..row).map(|_| rng.next_sym()).collect();
        cache.push(ATTN_LAYER, &k, &v).unwrap();
    }

    // head 0 と head 1 に同じ q を、head 2 と head 3 に別の同じ q を置く。
    let dh = HEAD_DIM;
    let mut q = vec![0f32; qd];
    let q_a: Vec<f32> = (0..dh).map(|_| rng.next_sym()).collect();
    let q_b: Vec<f32> = (0..dh).map(|_| rng.next_sym()).collect();
    q[..dh].copy_from_slice(&q_a);
    q[dh..2 * dh].copy_from_slice(&q_a);
    q[2 * dh..3 * dh].copy_from_slice(&q_b);
    q[3 * dh..4 * dh].copy_from_slice(&q_b);

    let out = layer.attend(&q, &cache, ATTN_LAYER).unwrap();
    assert_all_finite(&out, "GQA attend 出力");
    assert_bits_eq(
        &out[..dh],
        &out[dh..2 * dh],
        "head 0/1 (同じ kv head 0) が違う",
    );
    assert_bits_eq(
        &out[2 * dh..3 * dh],
        &out[3 * dh..4 * dh],
        "head 2/3 (同じ kv head 1) が違う",
    );
    assert_ne!(
        bits(&out[..dh]),
        bits(&out[2 * dh..3 * dh]),
        "kv head が違うのに出力が同じ"
    );
}
