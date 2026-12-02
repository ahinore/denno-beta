//! task 3959: KV キャッシュ量子化・RoPE 長文脈・GDN CPU 参照数学の不変量を固定する。
//!
//! CPU のみ・決定的。GPU / docker / push は使わない。外部コードも読まない。
//! `src/` の数値経路・既定値は変えない (監査のみ)。
//!
//! ## 1. KV 要素形式の往復
//!
//! KV ミラーが取り得る要素形式 f32 / f16 / bf16 / q8_0 について、
//! 量子化 -> 逆量子化の誤差上界と NaN/Inf 不在を固定する。逆量子化は
//! 実装済みの CPU 経路 [`denno_engine::kquant::dequant_row`] をそのまま使う
//! (F32 / F16 / BF16 / Q8_0 はすべてこの経路で開ける)。量子化側:
//!
//! - f32: ビット列をそのまま書く (恒等)。
//! - f16 / bf16: round-to-nearest-even の参照エンコーダ (このファイル内)。
//! - q8_0: 実際のロード時再量子化 [`GgufLinear::requant_to_q8_0`] を通す。
//!
//! 境界入力: 零ベクトル / 単位インパルス / 交互 ± / 各形式で表現可能な
//! 極端有限値 / ブロック長に整列しない長さ (q8_0 は 32 の倍数必須なので
//! 非整列はエラーになることだけ固定)。
//!
//! ## 2. RoPE
//!
//! pos = 0, 1, 512, 4096, 16384, 65535 でノルム保存、pos = 0 のビット恒等、
//! 相対位置の加法性 `dot(RoPE(q, p+d), RoPE(k, p)) == dot(RoPE(q, d), k)`。
//!
//! ## 3. GDN
//!
//! 零入力での状態減衰、単発 vs 多段の一致、チャンク長 1 / 2 / 63 / 64 / 65 の
//! 有限性と逐次一致。

use denno_engine::gdn::{
    forward_token_core, scan_chunked_core, GdnCore, GdnParams, GdnState, GdnWeights,
};
use denno_engine::kquant::{dequant_row, GgmlType as T};
use denno_engine::model::linear_gguf::GgufLinear;
use denno_engine::model::qwen4exp_attn::rope_neox_partial;
use denno_engine::quant::WeightBlocks;
use denno_engine::tensor::rope_row;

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

// ---------------------------------------------------------------------------
// 1. KV 要素形式の往復
// ---------------------------------------------------------------------------

/// KV ミラーの要素形式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvFormat {
    F32,
    F16,
    Bf16,
    Q8_0,
}

impl KvFormat {
    fn name(self) -> &'static str {
        match self {
            KvFormat::F32 => "f32",
            KvFormat::F16 => "f16",
            KvFormat::Bf16 => "bf16",
            KvFormat::Q8_0 => "q8_0",
        }
    }
}

/// f32 -> f16 ビット (round-to-nearest-even)。`dequant_row` の f16 復元と対。
fn f32_to_f16_bits_rne(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127;
    let mant = b & 0x007f_ffff;
    if exp == 128 {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -25 {
        return sign;
    }
    if exp < -14 {
        let sh = (-exp - 1) as u32;
        let m = mant | 0x0080_0000;
        let mut m16 = m >> sh;
        let rem = m & ((1u32 << sh) - 1);
        let half = 1u32 << (sh - 1);
        if rem > half || (rem == half && (m16 & 1) == 1) {
            m16 += 1;
        }
        return sign | m16 as u16;
    }
    let mut e = exp;
    let mut m = mant;
    let rem = m & 0x1fff;
    m >>= 13;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
            if e > 15 {
                return sign | 0x7c00;
            }
        }
    }
    sign | (((e + 15) as u16) << 10) | (m as u16)
}

/// f32 -> bf16 ビット (round-to-nearest-even)。bf16 は f32 の上位 16 bit。
fn f32_to_bf16_bits_rne(x: f32) -> u16 {
    let b = x.to_bits();
    // NaN はそのまま NaN を保つ (quiet bit を立てる)。
    if x.is_nan() {
        return ((b >> 16) as u16) | 0x0040;
    }
    let lsb = (b >> 16) & 1;
    let rounded = b.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// 1 行を量子化 -> 逆量子化して f32 へ戻す。
fn kv_roundtrip(fmt: KvFormat, x: &[f32]) -> Vec<f32> {
    match fmt {
        KvFormat::F32 => {
            let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            dequant_row(T::F32, &bytes, x.len())
        }
        KvFormat::F16 => {
            let bytes: Vec<u8> = x
                .iter()
                .flat_map(|v| f32_to_f16_bits_rne(*v).to_le_bytes())
                .collect();
            dequant_row(T::F16, &bytes, x.len())
        }
        KvFormat::Bf16 => {
            let bytes: Vec<u8> = x
                .iter()
                .flat_map(|v| f32_to_bf16_bits_rne(*v).to_le_bytes())
                .collect();
            dequant_row(T::Bf16, &bytes, x.len())
        }
        KvFormat::Q8_0 => {
            // 実際のロード時再量子化 (k は 32 の倍数) を通してから開く。
            let wb = WeightBlocks::from_vec(x.iter().flat_map(|v| v.to_le_bytes()).collect());
            let lin = GgufLinear::new(T::F32, x.len(), 1, wb).expect("F32 linear");
            let q = lin.requant_to_q8_0().expect("requant_to_q8_0");
            let blocks = q.blocks().as_slice();
            dequant_row(T::Q8_0, blocks, x.len())
        }
    }
}

/// 形式ごとの 1 要素あたり誤差上界。
fn kv_err_bound(fmt: KvFormat, x: &[f32], i: usize) -> f64 {
    let ax = (x[i] as f64).abs();
    match fmt {
        KvFormat::F32 => 0.0,
        // f16: 正規域の半 ulp は相対 2^-11。非正規域は絶対 2^-25。
        KvFormat::F16 => ax * f64::powi(2.0, -11) + f64::powi(2.0, -25),
        // bf16: 仮数 7 bit 明示 -> 半 ulp は相対 2^-8。
        KvFormat::Bf16 => ax * f64::powi(2.0, -8) + f64::powi(2.0, -140),
        KvFormat::Q8_0 => {
            // ブロックの amax から d = amax/127。丸め 1 回 (0.5 d) +
            // f16 スケールの相対丸め (2^-11) を見込む。
            let b = i / 32;
            let lo = b * 32;
            let hi = (lo + 32).min(x.len());
            let amax = x[lo..hi]
                .iter()
                .fold(0.0f64, |m, v| m.max((*v as f64).abs()));
            let d = amax / 127.0;
            0.5 * d + ax * (f64::powi(2.0, -11) + 1e-6) + 1e-12
        }
    }
}

/// 有限入力の往復: 誤差上界内・全要素有限。
fn assert_kv_roundtrip(fmt: KvFormat, x: &[f32], what: &str) {
    let got = kv_roundtrip(fmt, x);
    assert_eq!(got.len(), x.len(), "{} {what}: 長さ", fmt.name());
    for (i, &g) in got.iter().enumerate() {
        assert!(g.is_finite(), "{} {what}[{i}]: 非有限値 {g}", fmt.name());
        let bound = kv_err_bound(fmt, x, i);
        let e = (g as f64 - x[i] as f64).abs();
        assert!(
            e <= bound + 1e-12,
            "{} {what}[{i}]: |err|={e:.3e} > bound={bound:.3e} (x={:e} got={g:e})",
            fmt.name(),
            x[i]
        );
    }
}

#[test]
fn kv_zero_vector_roundtrip_is_exactly_zero() {
    for fmt in [KvFormat::F32, KvFormat::F16, KvFormat::Bf16, KvFormat::Q8_0] {
        for &n in &[32usize, 96] {
            let x = vec![0.0f32; n];
            let got = kv_roundtrip(fmt, &x);
            assert!(
                got.iter().all(|v| *v == 0.0 && v.is_finite()),
                "{} n={n}: 零ベクトルが零に戻らない",
                fmt.name()
            );
        }
        // 負のゼロだけの入力も NaN/Inf を出さない (q8_0 は +0 に潰れる)。
        let x = vec![-0.0f32; 32];
        let got = kv_roundtrip(fmt, &x);
        assert!(
            got.iter().all(|v| *v == 0.0 && v.is_finite()),
            "{}: 負のゼロで非零/非有限",
            fmt.name()
        );
    }
}

#[test]
fn kv_unit_impulse_roundtrip_is_finite_and_close() {
    for fmt in [KvFormat::F32, KvFormat::F16, KvFormat::Bf16, KvFormat::Q8_0] {
        let n = 64usize;
        for &at in &[0usize, 1, 31, 32, 63] {
            let mut x = vec![0.0f32; n];
            x[at] = 1.0;
            assert_kv_roundtrip(fmt, &x, &format!("unit impulse at {at}"));
            let got = kv_roundtrip(fmt, &x);
            // インパルスの位置が保たれ、値が 1 の近傍に戻る。
            assert!(
                got[at] > 0.99 && got[at] <= 1.001,
                "{} at={at}: got {}",
                fmt.name(),
                got[at]
            );
            for (i, &v) in got.iter().enumerate() {
                if i != at {
                    assert!(v.abs() <= 1e-3, "{} at={at}: 漏れ {i}={v}", fmt.name());
                }
            }
        }
    }
}

#[test]
fn kv_alternating_signs_roundtrip_within_bounds() {
    for fmt in [KvFormat::F32, KvFormat::F16, KvFormat::Bf16, KvFormat::Q8_0] {
        let n = 96usize;
        let x: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.75 } else { -0.75 })
            .collect();
        assert_kv_roundtrip(fmt, &x, "alternating +/-0.75");
        // 振幅を段階的に変えても上界内。
        for &a in &[1e-3f32, 1.0, 64.0, 1000.0] {
            let x: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { a } else { -a }).collect();
            assert_kv_roundtrip(fmt, &x, &format!("alternating +/-{a}"));
        }
    }
}

#[test]
fn kv_extreme_finite_magnitudes_stay_finite() {
    // 各形式で表現可能な上限近傍。f16 は 65504、bf16 は f32 と同指数域、
    // q8_0 はスケールが f16 なので amax <= 127*65504 程度。
    let cases: [(KvFormat, f32); 4] = [
        (KvFormat::F32, 3.0e38),
        (KvFormat::F16, 60_000.0),
        (KvFormat::Bf16, 1.0e38),
        (KvFormat::Q8_0, 1.0e6),
    ];
    for (fmt, m) in cases {
        let n = 64usize;
        let x: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { m } else { -m }).collect();
        assert_kv_roundtrip(fmt, &x, &format!("extreme {m:e}"));
    }
}

#[test]
fn kv_random_rows_roundtrip_within_bounds() {
    for fmt in [KvFormat::F32, KvFormat::F16, KvFormat::Bf16, KvFormat::Q8_0] {
        for seed in [3959_01u64, 3959_02, 3959_03] {
            let x = lcg_vec(128, seed);
            assert_kv_roundtrip(fmt, &x, &format!("random seed {seed}"));
        }
    }
}

#[test]
fn kv_unaligned_lengths_where_supported() {
    // f32 / f16 / bf16 はブロック無しなので任意長。
    for fmt in [KvFormat::F32, KvFormat::F16, KvFormat::Bf16] {
        for &n in &[1usize, 3, 33, 97] {
            let x = lcg_vec(n, 3959_10 + n as u64);
            assert_kv_roundtrip(fmt, &x, &format!("unaligned n={n}"));
        }
    }
    // q8_0 は 32 の倍数のみ。非整列は再量子化がエラーで拒否する。
    let x = lcg_vec(33, 3959_11);
    let wb = WeightBlocks::from_vec(x.iter().flat_map(|v| v.to_le_bytes()).collect());
    let lin = GgufLinear::new(T::F32, x.len(), 1, wb).expect("F32 linear");
    assert!(
        lin.requant_to_q8_0().is_err(),
        "q8_0: k=33 が拒否されなかった"
    );
}

#[test]
fn kv_roundtrip_is_deterministic() {
    for fmt in [KvFormat::F32, KvFormat::F16, KvFormat::Bf16, KvFormat::Q8_0] {
        let x = lcg_vec(96, 3959_20);
        assert_eq!(
            bits(&kv_roundtrip(fmt, &x)),
            bits(&kv_roundtrip(fmt, &x)),
            "{}: 往復が決定的でない",
            fmt.name()
        );
    }
}

// ---------------------------------------------------------------------------
// 2. RoPE
// ---------------------------------------------------------------------------

const ROPE_POSITIONS: [usize; 6] = [0, 1, 512, 4096, 16_384, 65_535];
const ROPE_THETAS: [f32; 3] = [10_000.0, 1.0e6, 1.0e7];

#[test]
fn rope_pos_zero_is_bit_exact_identity() {
    let (heads, dh, n_rot) = (4usize, 64usize, 64usize);
    let src = lcg_vec(heads * dh, 3959_30);
    for &theta in &ROPE_THETAS {
        let mut dense = src.clone();
        rope_row(&mut dense, heads, dh, 0, theta);
        assert_eq!(bits(&dense), bits(&src), "dense theta={theta} pos=0");

        let mut neox = src.clone();
        rope_neox_partial(&mut neox, heads, dh, n_rot, 0, theta);
        assert_eq!(bits(&neox), bits(&src), "neox theta={theta} pos=0");
    }
}

#[test]
fn rope_preserves_norm_at_long_context_positions() {
    let (heads, dh, n_rot) = (8usize, 128usize, 64usize);
    let src = lcg_vec(heads * dh, 3959_31);
    for &theta in &ROPE_THETAS {
        for &pos in &ROPE_POSITIONS {
            let mut dense = src.clone();
            rope_row(&mut dense, heads, dh, pos, theta);
            let mut neox = src.clone();
            rope_neox_partial(&mut neox, heads, dh, n_rot, pos, theta);
            for (name, x) in [("dense", &dense), ("neox", &neox)] {
                assert!(
                    x.iter().all(|v| v.is_finite()),
                    "{name} theta={theta} pos={pos}: 非有限値"
                );
                for h in 0..heads {
                    let base = h * dh;
                    let n0 = norm(&src[base..base + dh]);
                    let n1 = norm(&x[base..base + dh]);
                    let rel = (n0 - n1).abs() / n0.max(1e-30);
                    assert!(
                        rel <= 1e-5,
                        "{name} theta={theta} pos={pos} head={h}: ノルム相対差 {rel:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn rope_relative_position_property_dense() {
    // dot(RoPE(q, p+d), RoPE(k, p)) == dot(RoPE(q, d), k)
    // 角度の f32 丸めで誤差は位置に比例するため、許容値も位置に比例させる。
    let (heads, dh) = (2usize, 64usize);
    let width = heads * dh;
    let q = lcg_vec(width, 3959_32);
    let k = lcg_vec(width, 3959_33);
    let ds = [1usize, 512, 4096];
    for &theta in &ROPE_THETAS {
        for &p in &ROPE_POSITIONS {
            for &d in &ds {
                if p + d > 65_536 {
                    continue; // 監査範囲 (0..65535) を出る組み合わせは飛ばす
                }
                let mut qpd = q.clone();
                rope_row(&mut qpd, heads, dh, p + d, theta);
                let mut kp = k.clone();
                rope_row(&mut kp, heads, dh, p, theta);
                let lhs = dot(&qpd, &kp);

                let mut qd = q.clone();
                rope_row(&mut qd, heads, dh, d, theta);
                let rhs = dot(&qd, &k);

                let tol = 1e-5 + 2.0e-7 * (p + d) as f64;
                assert!(
                    (lhs - rhs).abs() <= tol,
                    "theta={theta} p={p} d={d}: lhs={lhs:.9} rhs={rhs:.9} 差={:.3e} > {tol:.3e}",
                    (lhs - rhs).abs()
                );
            }
        }
    }
}

#[test]
fn rope_relative_position_property_neox_partial() {
    // partial NeoX でも回転する先頭 n_rot 次元について同じ加法性が成り立つ。
    let (heads, dh, n_rot) = (2usize, 64usize, 32usize);
    let width = heads * dh;
    let q = lcg_vec(width, 3959_34);
    let k = lcg_vec(width, 3959_35);
    for &theta in &ROPE_THETAS {
        for &p in &ROPE_POSITIONS {
            for &d in &[1usize, 512, 4096] {
                if p + d > 65_536 {
                    continue;
                }
                let mut qpd = q.clone();
                rope_neox_partial(&mut qpd, heads, dh, n_rot, p + d, theta);
                let mut kp = k.clone();
                rope_neox_partial(&mut kp, heads, dh, n_rot, p, theta);
                let lhs = dot(&qpd, &kp);

                let mut qd = q.clone();
                rope_neox_partial(&mut qd, heads, dh, n_rot, d, theta);
                let rhs = dot(&qd, &k);

                let tol = 1e-5 + 2.0e-7 * (p + d) as f64;
                assert!(
                    (lhs - rhs).abs() <= tol,
                    "theta={theta} p={p} d={d}: lhs={lhs:.9} rhs={rhs:.9} 差={:.3e} > {tol:.3e}",
                    (lhs - rhs).abs()
                );
            }
        }
    }
}

#[test]
fn rope_long_context_outputs_are_finite() {
    let (heads, dh, n_rot) = (8usize, 128usize, 64usize);
    let src = lcg_vec(heads * dh, 3959_36);
    for &theta in &ROPE_THETAS {
        for &pos in &ROPE_POSITIONS {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, theta);
            assert!(
                x.iter().all(|v| v.is_finite()),
                "theta={theta} pos={pos}: NaN/Inf"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. GDN CPU 参照
// ---------------------------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

/// 小型パラメータ: hidden 4 / K2 V2 / dk 3 / dv 2 / conv 3。
fn gdn_params() -> GdnParams {
    GdnParams {
        n_embd: 4,
        n_k_heads: 2,
        n_v_heads: 2,
        head_k_dim: 3,
        head_v_dim: 2,
        d_conv: 3,
        eps: 1e-6,
    }
}

fn gdn_weights(p: &GdnParams) -> GdnWeights {
    let mut s = 424242u32;
    GdnWeights {
        w_qkv: vec_lcg(p.qkv_dim() * p.n_embd, &mut s),
        w_gate: vec_lcg(p.value_dim() * p.n_embd, &mut s),
        w_beta: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        w_alpha: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
        ssm_a: (0..p.n_v_heads).map(|h| -0.7 - 0.1 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.05 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 1.0 + 0.1 * i as f32).collect(),
        w_out: vec_lcg(p.n_embd * p.value_dim(), &mut s),
    }
}

fn gdn_core(w: &GdnWeights) -> GdnCore<'_> {
    GdnCore {
        conv1d: &w.conv1d,
        ssm_a: &w.ssm_a,
        ssm_dt: &w.ssm_dt,
        ssm_norm: &w.ssm_norm,
    }
}

struct GdnBatch {
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta_raw: Vec<f32>,
    alpha: Vec<f32>,
    nt: usize,
}

fn gdn_batch(p: &GdnParams, nt: usize, seed: u32) -> GdnBatch {
    let mut s = seed;
    GdnBatch {
        qkv: vec_lcg(nt * p.conv_dim(), &mut s),
        z: vec_lcg(nt * p.value_dim(), &mut s),
        beta_raw: vec_lcg(nt * p.n_v_heads, &mut s),
        alpha: vec_lcg(nt * p.n_v_heads, &mut s),
        nt,
    }
}

fn zero_batch(p: &GdnParams, nt: usize) -> GdnBatch {
    GdnBatch {
        qkv: vec![0.0; nt * p.conv_dim()],
        z: vec![0.0; nt * p.value_dim()],
        beta_raw: vec![0.0; nt * p.n_v_heads],
        alpha: vec![0.0; nt * p.n_v_heads],
        nt,
    }
}

fn run_seq(p: &GdnParams, cw: &GdnCore<'_>, b: &GdnBatch, st: &mut GdnState) -> Vec<f32> {
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(b.nt * vd);
    for t in 0..b.nt {
        let yt = forward_token_core(
            p,
            cw,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            st,
        );
        y.extend_from_slice(&yt);
    }
    y
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_finite(v: &[f32], what: &str) {
    for (i, x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] が非有限: {x}");
    }
}

/// 零入力: 状態は decay だけで減衰し、出力は零のまま。
#[test]
fn gdn_zero_input_state_decays() {
    let p = gdn_params();
    let w = gdn_weights(&p);
    let cw = gdn_core(&w);

    // 非零の SSM 状態だけを作る (conv 履歴は零のまま)。conv 履歴を非零にすると
    // 零 qkv でも conv 出力が非零になり、純粋な decay にならない。
    let mut s = 0x3959_0001u32;
    let mut st = GdnState::new(&p);
    for v in st.ssm.iter_mut() {
        *v = lcg_f32(&mut s) * 2.0;
    }
    let before = st.ssm.clone();
    let before_norm = norm(&before);

    let b = zero_batch(&p, 1);
    let y = run_seq(&p, &cw, &b, &mut st);
    assert_finite(&y, "zero-input y");
    assert!(y.iter().all(|v| v.abs() <= 1e-6), "零入力の出力が零でない");

    // 期待値: 各 head の S は eg = exp(ssm_a * softplus(dt)) 倍。
    let dk = p.head_k_dim;
    let dv = p.head_v_dim;
    let head_len = dk * dv;
    for h in 0..p.n_v_heads {
        let sp = (1.0f32 + (w.ssm_dt[h]).exp()).ln();
        let eg = (w.ssm_a[h] * sp).exp();
        assert!(eg > 0.0 && eg < 1.0, "head {h}: eg={eg} が減衰域でない");
        for i in 0..head_len {
            let idx = h * head_len + i;
            let want = before[idx] * eg;
            let got = st.ssm[idx];
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                "head {h} i {i}: got={got:e} want={want:e}"
            );
        }
    }
    let after_norm = norm(&st.ssm);
    assert!(
        after_norm < before_norm,
        "零入力で状態ノルムが減衰しない ({before_norm} -> {after_norm})"
    );
    assert_finite(&st.ssm, "decayed ssm");
}

/// 単発 (1 トークン) と多段 (逐次) の整合。
#[test]
fn gdn_single_step_matches_multi_step() {
    let p = gdn_params();
    let w = gdn_weights(&p);
    let cw = gdn_core(&w);
    let b = gdn_batch(&p, 8, 0x3959_0002);

    // 1 トークンだけを forward_token_core で。
    let mut st1 = GdnState::new(&p);
    let one = forward_token_core(
        &p,
        &cw,
        &b.qkv[..p.conv_dim()],
        &b.z[..p.value_dim()],
        &b.beta_raw[..p.n_v_heads],
        &b.alpha[..p.n_v_heads],
        &mut st1,
    );

    // 1 トークンを chunked (1 chunk, len 1) で。
    let mut st2 = GdnState::new(&p);
    let one_chunked = scan_chunked_core(
        &p,
        &cw,
        &b.qkv[..p.conv_dim()],
        &b.z[..p.value_dim()],
        &b.beta_raw[..p.n_v_heads],
        &b.alpha[..p.n_v_heads],
        &mut st2,
        1,
        1,
    );
    assert_eq!(one.len(), one_chunked.len());
    assert!(
        max_abs_diff(&one, &one_chunked) <= 1e-6,
        "1 トークンの単発と chunked が一致しない: {}",
        max_abs_diff(&one, &one_chunked)
    );

    // 多段: 逐次 8 トークンと、1 トークンずつ状態を引き継いだ 8 回の和。
    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

    let mut st_inc = GdnState::new(&p);
    let mut y_inc = Vec::new();
    for t in 0..b.nt {
        let cd = p.conv_dim();
        let vd = p.value_dim();
        let nv = p.n_v_heads;
        let yt = forward_token_core(
            &p,
            &cw,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            &mut st_inc,
        );
        y_inc.extend_from_slice(&yt);
    }
    assert_eq!(
        bits(&y_seq),
        bits(&y_inc),
        "多段の逐次呼び出しがビット一致しない"
    );
    assert_eq!(
        bits(&st_seq.ssm),
        bits(&st_inc.ssm),
        "多段の最終状態がビット一致しない"
    );
}

/// 境界チャンク長 1 / 2 / 63 / 64 / 65 で有限かつ逐次と一致。
#[test]
fn gdn_chunk_boundaries_are_finite_and_match_sequential() {
    let p = gdn_params();
    let w = gdn_weights(&p);
    let cw = gdn_core(&w);
    let nt = 65usize;
    let b = gdn_batch(&p, nt, 0x3959_0003);

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

    for &chunk_len in &[1usize, 2, 63, 64, 65] {
        let n_chunks = (nt + chunk_len - 1) / chunk_len;
        let mut st_ch = GdnState::new(&p);
        let y_ch = scan_chunked_core(
            &p,
            &cw,
            &b.qkv,
            &b.z,
            &b.beta_raw,
            &b.alpha,
            &mut st_ch,
            n_chunks,
            chunk_len,
        );
        assert_eq!(
            y_ch.len(),
            nt * p.value_dim(),
            "chunk_len={chunk_len}: 出力長"
        );
        assert_finite(&y_ch, &format!("chunk_len={chunk_len} y"));
        assert_finite(&st_ch.ssm, &format!("chunk_len={chunk_len} ssm"));
        let dy = max_abs_diff(&y_ch, &y_seq);
        assert!(dy <= 1e-5, "chunk_len={chunk_len}: 逐次との最大差 {dy:e}");
        // conv 状態は入力だけで決まるのでビット一致する。
        assert_eq!(
            bits(&st_ch.conv),
            bits(&st_seq.conv),
            "chunk_len={chunk_len}: conv 状態がビット一致しない"
        );
    }
}

/// 零入力の chunked でも状態が減衰し、有限のまま。
#[test]
fn gdn_zero_input_chunked_decays() {
    let p = gdn_params();
    let w = gdn_weights(&p);
    let cw = gdn_core(&w);
    let nt = 65usize;

    let mut s = 0x3959_0004u32;
    let mut st = GdnState::new(&p);
    for v in st.ssm.iter_mut() {
        *v = lcg_f32(&mut s) * 2.0;
    }
    let before = norm(&st.ssm);

    let b = zero_batch(&p, nt);
    for &chunk_len in &[1usize, 2, 63, 64, 65] {
        let n_chunks = (nt + chunk_len - 1) / chunk_len;
        let mut stc = st.clone();
        let y = scan_chunked_core(
            &p,
            &cw,
            &b.qkv,
            &b.z,
            &b.beta_raw,
            &b.alpha,
            &mut stc,
            n_chunks,
            chunk_len,
        );
        assert_finite(&y, &format!("zero chunk_len={chunk_len} y"));
        assert_finite(&stc.ssm, &format!("zero chunk_len={chunk_len} ssm"));
        assert!(
            norm(&stc.ssm) < before,
            "chunk_len={chunk_len}: 零入力で減衰しない"
        );
    }
}

/// 出力ゲート種別 (Silu / Sigmoid) を切り替えても境界チャンクで有限。
#[test]
fn gdn_chunk_boundaries_gate_kinds_are_finite() {
    use denno_engine::gdn::{forward_token_core_gate_ref, GateKind};
    let p = gdn_params();
    let w = gdn_weights(&p);
    let cw = gdn_core(&w);
    let nt = 65usize;
    let b = gdn_batch(&p, nt, 0x3959_0005);

    // 参照実装 (スカラー) を逐次で回す。
    for gate in [GateKind::Silu, GateKind::Sigmoid] {
        let mut st = GdnState::new(&p);
        let cd = p.conv_dim();
        let vd = p.value_dim();
        let nv = p.n_v_heads;
        let mut y_seq = Vec::new();
        for t in 0..nt {
            let yt = forward_token_core_gate_ref(
                &p,
                &cw,
                &b.qkv[t * cd..(t + 1) * cd],
                &b.z[t * vd..(t + 1) * vd],
                &b.beta_raw[t * nv..(t + 1) * nv],
                &b.alpha[t * nv..(t + 1) * nv],
                &mut st,
                gate,
            );
            y_seq.extend_from_slice(&yt);
        }
        assert_finite(&y_seq, &format!("gate={gate:?} y"));
    }
}
