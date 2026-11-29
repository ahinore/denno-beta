//! task 3027: Q8_0 / Q8_K の量子化・逆量子化対称性と境界値の監査 (CPU のみ)。
//!
//! このリポジトリに ggml の `Q8_K` (256 要素 + bsums) 型は無い。ここで `Q8_K` と
//! 呼ぶのは `cuda::kv_q8` が使う定数 [`Q8_K`] (= 32) で、形式は ggml の Q8_0 と
//! 同じ (f16 スケール 2 B + i8 x 32 = 34 B)。監査対象は 3 つの Q8 経路:
//!
//! 1. **Q8_0 逆量子化** (`kquant::dequant_row` / `dequant_row_into` /
//!    `dequant_block_into`): 生バイト列 -> f32。
//! 2. **Q8_0 再量子化** (`GgufLinear::requant_to_q8_0`): 任意の型の f32 行 ->
//!    Q8_0 ブロック列。ロード時に既定で走る経路 (IQ4_XS などを Q8_0 へ作り直す)。
//! 3. **Q8 量子化 (ブロック無し)** (`Quant8Linear` / `tensor::quantize_row_i8`):
//!    行 (またはトークン) ごとの対称 int8。
//! 4. **Q8_K ブロック量子化** (`cuda::kv_q8::pack_row` / `dequant_row`):
//!    KV ミラーの 32 要素ブロック。
//!
//! 見る境界: 全ゼロ / 負のゼロ / f32 非正規数 / f16 非正規スケール /
//! f16 最大スケール / f32 最大付近 (near-FLT_MAX) / NaN・inf スケール /
//! ブロック長の倍数でない長さ。
//!
//! 数値の扱い: 監査であって最適化ではない。演算順・既定値・ゲートは変えていない。
//! 本体の変更は `cuda::kv_q8` の数値部を統合テストから見えるよう `pub` にした
//! ことだけ (可視性のみ、バイト列も値も不変)。
//!
//! 判定の物差し: 有限スケールでは「f64 で組んだ参照を f32 へ丸めた値」と
//! **ビット一致**することを要求する (Q8 は積 1 回なので丸めは 1 回で閉じる)。
//! 量子化誤差は「丸め 1 回 (0.5 d) + f16 スケールの相対丸め (2^-11)」で上界を
//! 書き、実測した最大比も記録する。

use denno_engine::kquant::{self, dequant_block_into, dequant_row, dequant_row_into, GgmlType as T};
use denno_engine::model::linear_gguf::GgufLinear;
use denno_engine::quant::{Quant8Linear, WeightBlocks};
use denno_engine::tensor::quantize_row_i8;

// ---------------------------------------------------------------------------
// f16 参照 (half クレートは統合テストの依存に無いので自前で書く)
// ---------------------------------------------------------------------------

/// f16 ビット -> f32。全 65536 パターンで `half::f16` と一致する式
/// (`cuda::kv_q8::f16_le_to_f32` と同じビット展開)。
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let man = (bits & 0x3ff) as u32;
    let out: u32 = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // 非正規: man * 2^-24 (man <= 1023 なので f32 で丸め無し)
            let v = (man as f32) * (2.0f32).powi(-24);
            (if sign == 1 { -v } else { v }).to_bits()
        }
    } else if exp == 0x1f {
        if man == 0 {
            (sign << 31) | 0x7f80_0000
        } else {
            0x7fc0_0000 | (sign << 31)
        }
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(out)
}

/// f32 -> f16 ビット (round-to-nearest-even)。`denno_telemetry::f32_to_f16_bits`
/// を仕様から書き直した独立参照 (自己検査 `f16_reference_encoder_is_exact_on_all_patterns`)。
fn f32_to_f16_bits_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp == 128 {
        return if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
    }
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -25 {
        return sign;
    }
    if exp < -14 {
        // 非正規域: 2^-24 刻みに丸める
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
    // 正規域: 仮数を 10 bit へ丸める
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

fn f16_at(block: &[u8]) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]))
}

fn bits_eq(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
}

// ---------------------------------------------------------------------------
// ブロック組み立て
// ---------------------------------------------------------------------------

fn q8_0_block(d_bits: u16, code: impl Fn(usize) -> i8) -> Vec<u8> {
    let mut b = vec![0u8; 34];
    b[..2].copy_from_slice(&d_bits.to_le_bytes());
    for i in 0..32 {
        b[2 + i] = code(i) as u8;
    }
    b
}

fn f32_bytes(v: &[f32]) -> WeightBlocks {
    WeightBlocks::from_vec(v.iter().flat_map(|x| x.to_le_bytes()).collect())
}

fn linear_f32(k: usize, n: usize, w: &[f32]) -> GgufLinear {
    GgufLinear::new(T::F32, k, n, f32_bytes(w)).expect("F32 linear")
}

/// 決定論的な擬似乱数 (テスト内で完結させる)。
struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        // [-1, 1) の f32 (仮数 24 bit を使う)
        ((v >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn panics<F: FnOnce()>(f: F) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err()
}

// ---------------------------------------------------------------------------
// 1. f16 参照の自己検査
// ---------------------------------------------------------------------------

#[test]
fn f16_reference_encoder_is_exact_on_all_patterns() {
    // 参照エンコーダが「表現可能な値はそのまま返す」ことを全 65536 で確かめる。
    // これが崩れると以下の期待値が信用できない。
    for h in 0..=0xffffu16 {
        let x = f16_bits_to_f32(h);
        let back = f32_to_f16_bits_rne(x);
        // NaN は quiet ビット付きで返るのでビット一致は要求しない
        let is_nan = (h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0;
        if is_nan {
            assert!((back & 0x7c00) == 0x7c00 && (back & 0x03ff) != 0, "h={h:#06x}");
        } else {
            assert_eq!(back, h, "h={h:#06x} x={x:e}");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Q8_0 逆量子化 (kquant)
// ---------------------------------------------------------------------------

#[test]
fn q8_0_dequant_matches_f64_reference_on_boundary_blocks() {
    // スケール: 0 / 負のゼロ / f16 最小非正規 / 最小正規 / 1 / -1 / f16 最大 / 負の最大
    let scales: [u16; 8] = [
        0x0000, // +0
        0x8000, // -0
        0x0001, // 2^-24
        0x0400, // 2^-14 (最小正規)
        0x3c00, // 1.0
        0xbc00, // -1.0
        0x7bff, // 65504 (f16 最大)
        0xfbff, // -65504
    ];
    let codes: [&dyn Fn(usize) -> i8; 6] = [
        &|_| 0,
        &|_| 127,
        &|_| -127,
        &|_| -128,
        &|i| (i as i32 - 16) as i8,
        &|i| if i % 3 == 0 { 127 } else { -128 },
    ];
    for &d_bits in &scales {
        let d = f16_bits_to_f32(d_bits);
        for mk in &codes {
            let blk = q8_0_block(d_bits, *mk);
            let mut got = [0f32; 32];
            dequant_block_into(T::Q8_0, &blk, &mut got);
            for (i, &g) in got.iter().enumerate() {
                let q = mk(i) as i8 as f64;
                let want = (q * d as f64) as f32;
                assert!(
                    bits_eq(g, want),
                    "d_bits={d_bits:#06x} i={i} q={} got={g:e} want={want:e}",
                    mk(i)
                );
            }
            // 行 API も同じバイト列から同じ値 (ビット一致)
            let row = dequant_row(T::Q8_0, &blk, 32);
            assert_eq!(row, got.to_vec(), "d_bits={d_bits:#06x}");
        }
    }
}

#[test]
fn q8_0_zero_and_negative_zero_scale_keep_ieee_signs() {
    // d = +0: 全コード 0 は +0、負コードは -0、正コードは +0
    let blk = q8_0_block(0x0000, |i| match i {
        0 => 5,
        1 => -5,
        _ => 0,
    });
    let y = dequant_row(T::Q8_0, &blk, 32);
    assert!(y[0] == 0.0 && y[0].is_sign_positive());
    assert!(y[1] == 0.0 && y[1].is_sign_negative());
    assert!(y[2] == 0.0 && y[2].is_sign_positive());

    // d = -0: 符号が反転する (正コード -> -0、負コード -> +0、0 -> -0)
    let blk = q8_0_block(0x8000, |i| match i {
        0 => 5,
        1 => -5,
        _ => 0,
    });
    let y = dequant_row(T::Q8_0, &blk, 32);
    assert!(y[0] == 0.0 && y[0].is_sign_negative());
    assert!(y[1] == 0.0 && y[1].is_sign_positive());
    assert!(y[2] == 0.0 && y[2].is_sign_negative());
}

#[test]
fn q8_0_subnormal_and_max_f16_scales_are_exact() {
    // f16 最小非正規 2^-24 と f16 最大 65504 はどちらも f32 で厳密。
    // 整数コード (±127) との積は仮数 7+11 bit 以内に収まるので丸め誤差 0。
    for &d_bits in &[0x0001u16, 0x7bff, 0x8001, 0xfbff] {
        let d = f16_bits_to_f32(d_bits);
        assert!(d.is_normal() || d == 0.0 || d.abs() >= 2.0f32.powi(-24));
        let blk = q8_0_block(d_bits, |i| ((i as i32 * 13) % 255 - 127) as i8);
        let y = dequant_row(T::Q8_0, &blk, 32);
        for (i, &v) in y.iter().enumerate() {
            let q = ((i as i32 * 13) % 255 - 127) as f64;
            assert!(bits_eq(v, (q * d as f64) as f32), "d_bits={d_bits:#06x} i={i}");
        }
        // 非正規スケールでも 0 に潰れていないこと
        if d_bits == 0x0001 {
            assert!(y.iter().any(|&v| v != 0.0));
        }
    }
}

#[test]
fn q8_0_nan_and_inf_scales_do_not_panic_and_propagate() {
    // NaN スケール: 全要素 NaN (0 * NaN も NaN)。inf には化けない。
    let blk = q8_0_block(0x7e00, |i| (i as i8).wrapping_mul(3));
    let y = dequant_row(T::Q8_0, &blk, 32);
    assert!(y.iter().all(|v| v.is_nan()));

    // +inf スケール: 非零コードは ±inf、コード 0 は NaN (0 * inf)。
    let blk = q8_0_block(0x7c00, |i| match i {
        0 => 0,
        1 => 3,
        2 => -3,
        _ => 0,
    });
    let y = dequant_row(T::Q8_0, &blk, 32);
    assert!(y[0].is_nan(), "0 * inf must be NaN");
    assert!(y[1].is_infinite() && y[1].is_sign_positive());
    assert!(y[2].is_infinite() && y[2].is_sign_negative());

    // -inf スケール: 符号が反転する
    let blk = q8_0_block(0xfc00, |i| if i == 0 { 3 } else { 0 });
    let y = dequant_row(T::Q8_0, &blk, 32);
    assert!(y[0].is_infinite() && y[0].is_sign_negative());
}

#[test]
fn q8_0_dequant_is_deterministic_and_caller_buffer_agnostic() {
    let mut rng = Rng(0x3027_0001);
    let blocks: Vec<u8> = (0..3 * 34)
        .map(|i| {
            if i % 34 < 2 {
                f32_to_f16_bits_rne(rng.next_f32() * 10.0).to_le_bytes()[i % 34]
            } else {
                (rng.next_f32() * 127.0) as i8 as u8
            }
        })
        .collect();
    let a = dequant_row(T::Q8_0, &blocks, 96);
    let b = dequant_row(T::Q8_0, &blocks, 96);
    assert_eq!(a, b);

    // 呼び出し側バッファを NaN で汚しても結果は同じ (out は全要素書かれる)
    let mut out = vec![f32::NAN; 96];
    dequant_row_into(T::Q8_0, &blocks, &mut out);
    assert_eq!(out, a);

    // 3 ブロック = ブロック単体の連結 (ビット一致)
    for bi in 0..3 {
        let mut one = [0f32; 32];
        dequant_block_into(T::Q8_0, &blocks[bi * 34..(bi + 1) * 34], &mut one);
        assert_eq!(&a[bi * 32..(bi + 1) * 32], &one[..], "block {bi}");
    }
}

#[test]
fn q8_0_non_multiple_block_length_is_rejected() {
    // n が 32 の倍数でない -> panic (release でも常時 assert)
    assert!(panics(|| {
        let _ = dequant_row(T::Q8_0, &[0u8; 34], 33);
    }));
    // バイト数が n/32*34 と違う -> panic
    assert!(panics(|| {
        let _ = dequant_row(T::Q8_0, &[0u8; 34], 64);
    }));
    // ブロック長が 34 でない -> panic
    assert!(panics(|| {
        let mut out = [0f32; 32];
        dequant_block_into(T::Q8_0, &[0u8; 33], &mut out);
    }));
    // n = 0 は「要素なし」の正当な形 (panic しない)
    assert!(dequant_row(T::Q8_0, &[], 0).is_empty());
    assert!(kquant::dequant_supported(T::Q8_0));
}

// ---------------------------------------------------------------------------
// 3. Q8_0 再量子化 (GgufLinear::requant_to_q8_0)
// ---------------------------------------------------------------------------

#[test]
fn requant_q8_0_layout_and_error_bound() {
    let k = 256usize;
    let n = 4usize;
    let mut rng = Rng(0x3027_0002);
    let w: Vec<f32> = (0..k * n).map(|_| rng.next_f32() * 3.0).collect();
    let q = linear_f32(k, n, &w).requant_to_q8_0().expect("requant");

    assert_eq!(q.ty(), T::Q8_0);
    assert_eq!((q.k(), q.n()), (k, n));
    assert_eq!(q.blocks().as_slice().len(), n * (k / 32) * 34);

    let rb = (k / 32) * 34;
    let mut worst_ratio = 0.0f32;
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let qrow = &q.blocks().as_slice()[r * rb..(r + 1) * rb];
        let deq = dequant_row(T::Q8_0, qrow, k);
        for b in 0..k / 32 {
            let src = &row[b * 32..(b + 1) * 32];
            let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d_bits = u16::from_le_bytes([qrow[b * 34], qrow[b * 34 + 1]]);
            let d = f16_bits_to_f32(d_bits);
            // スケールは amax/127 を f16 へ RNE した値
            assert_eq!(d_bits, f32_to_f16_bits_rne(amax / 127.0), "row {r} blk {b}");
            assert!(d.is_normal() && d > 0.0);
            // コードは i8 の範囲に収まる
            for i in 0..32 {
                let code = qrow[b * 34 + 2 + i] as i8;
                assert!((-127..=127).contains(&(code as i32)));
            }
            // 誤差上界: 丸め 1 回 (0.5 d) + f16 スケールの相対丸め (2^-11) + 1 ulp 余裕
            let d_exact = amax / 127.0;
            for i in 0..32 {
                let x = src[i];
                let e = (deq[b * 32 + i] - x).abs();
                let tol = 0.5 * d_exact + x.abs() * (2.0f32.powi(-11) + 1e-6) + 1e-12;
                assert!(
                    e <= tol,
                    "row {r} blk {b} i {i}: e={e:e} tol={tol:e} x={x:e} d={d:e}"
                );
                if d_exact > 0.0 {
                    worst_ratio = worst_ratio.max(e / d_exact);
                }
            }
            // 最大絶対値の要素は ±127 に写り、復元値は 0.5 d 以内で amax に一致する
            let imax = (0..32)
                .max_by(|&a, &c| src[a].abs().partial_cmp(&src[c].abs()).unwrap())
                .unwrap();
            assert_eq!(qrow[b * 34 + 2 + imax] as i8, if src[imax] >= 0.0 { 127 } else { -127 });
            assert!((deq[b * 32 + imax].abs() - amax).abs() <= 0.5 * d_exact + 1e-12);
        }
    }
    // 実測: 最悪でも 0.5 d + f16 丸め分 (理論 0.5621 d) に収まる
    println!("[q8-audit] requant Q8_0 worst |err|/d = {worst_ratio}");
    assert!(worst_ratio <= 0.5621, "worst_ratio={worst_ratio}");
    assert!(worst_ratio > 0.4, "sanity: quantization actually happened");
}

#[test]
fn requant_q8_0_is_exact_for_representable_values() {
    // d = 2^-7 は f16 で厳密。コードをその整数倍にすると往復はビット一致。
    let d = 2.0f32.powi(-7);
    let k = 64usize;
    let n = 2usize;
    let mut w = Vec::with_capacity(k * n);
    for r in 0..n {
        for i in 0..k {
            // 各 32 要素ブロックの先頭を ±127 にして、全ブロックで d = 2^-7 に固定する
            let code = if i % 32 == 0 {
                127
            } else {
                ((i as i32 * 7 + r as i32 * 11) % 253) - 126
            };
            w.push(code as f32 * d);
        }
    }
    let q = linear_f32(k, n, &w).requant_to_q8_0().expect("requant");
    let rb = (k / 32) * 34;
    for r in 0..n {
        let deq = dequant_row(T::Q8_0, &q.blocks().as_slice()[r * rb..(r + 1) * rb], k);
        for i in 0..k {
            assert!(bits_eq(deq[i], w[r * k + i]), "r={r} i={i} {} vs {}", deq[i], w[r * k + i]);
        }
    }
}

#[test]
fn requant_q8_0_zero_negative_zero_and_subnormal_rows() {
    let k = 64usize;
    let n = 3usize;
    let mut w = vec![0.0f32; k * n];
    // 行 1: 負のゼロだけ
    for i in 0..k {
        w[k + i] = -0.0;
    }
    // 行 2: f32 最小非正規
    for i in 0..k {
        w[2 * k + i] = f32::from_bits(1);
    }
    let q = linear_f32(k, n, &w).requant_to_q8_0().expect("requant");
    let rb = (k / 32) * 34;
    for r in 0..n {
        let qrow = &q.blocks().as_slice()[r * rb..(r + 1) * rb];
        let deq = dequant_row(T::Q8_0, qrow, k);
        for b in 0..k / 32 {
            // スケールは +0 (amax = 0 or 非正規の割り算が f32 で 0 に潰れる)
            assert_eq!(u16::from_le_bytes([qrow[b * 34], qrow[b * 34 + 1]]), 0, "r={r} b={b}");
            for i in 0..32 {
                assert_eq!(qrow[b * 34 + 2 + i], 0, "r={r} b={b} i={i}");
            }
        }
        // 復元は +0 (負のゼロと非正規は Q8_0 では区別できない)
        assert!(deq.iter().all(|&v| bits_eq(v, 0.0)), "r={r}");
    }
}

#[test]
fn requant_q8_0_near_flt_max_is_documented_cliff() {
    // amax が大きいと d = amax/127 が f16 の上限 (65504) を超え、スケールが inf に
    // なる。コードは有限の id で計算されるため非零コードは ±inf、零コードは
    // 0*inf = NaN になる。Q8_0 のスケールが f16 であることの構造的な限界で、
    // モデル重み (|w| < 1e2) では到達しない。ここでは「panic しない・有限値に
    // 化けない」ことだけ固定する。
    let k = 64usize;
    let mut w = vec![0.0f32; k];
    w[0] = f32::MAX;
    w[1] = -f32::MAX;
    let q = linear_f32(k, 1, &w).requant_to_q8_0().expect("requant");
    let qrow = &q.blocks().as_slice()[..(k / 32) * 34];
    assert_eq!(f16_at(qrow), f32::INFINITY);
    let deq = dequant_row(T::Q8_0, qrow, k);
    assert!(deq[0].is_infinite() && deq[0].is_sign_positive());
    assert!(deq[1].is_infinite() && deq[1].is_sign_negative());
    // 同じブロックの零要素は 0 * inf = NaN
    assert!(deq[2..32].iter().all(|v| v.is_nan()));
    // 全ゼロのブロックは amax = 0 なのでスケールも 0 (inf ではない) -> +0
    assert!(deq[32..].iter().all(|v| *v == 0.0 && v.is_sign_positive()));

    // 参考: f16 スケールの上限は 65504 なので amax が約 8.3e6 までならスケールは
    // 有限に収まり、誤差は通常の上界内。
    let w = vec![1e6f32; k];
    let q = linear_f32(k, 1, &w).requant_to_q8_0().expect("requant");
    let qrow = &q.blocks().as_slice()[..(k / 32) * 34];
    assert!(f16_at(qrow).is_finite());
    let deq = dequant_row(T::Q8_0, qrow, k);
    assert!(deq.iter().all(|v| v.is_finite()));
    for v in deq {
        assert!((v - 1e6).abs() / 1e6 <= 5e-3, "v={v:e}");
    }
}

#[test]
fn requant_q8_0_is_row_independent_and_deterministic() {
    let k = 128usize;
    let n = 5usize;
    let mut rng = Rng(0x3027_0003);
    let w: Vec<f32> = (0..k * n).map(|_| rng.next_f32() * 2.0).collect();
    let whole = linear_f32(k, n, &w).requant_to_q8_0().expect("requant");
    let whole2 = linear_f32(k, n, &w).requant_to_q8_0().expect("requant");
    assert_eq!(whole.blocks().as_slice(), whole2.blocks().as_slice());

    let rb = (k / 32) * 34;
    for r in 0..n {
        let one = linear_f32(k, 1, &w[r * k..(r + 1) * k])
            .requant_to_q8_0()
            .expect("requant row");
        assert_eq!(
            &whole.blocks().as_slice()[r * rb..(r + 1) * rb],
            one.blocks().as_slice(),
            "row {r} must be byte-identical"
        );
    }
}

#[test]
fn requant_q8_0_rejects_non_multiple_k_and_is_identity_on_q8_0() {
    // k が 32 の倍数でない F32 線形は作れるが、Q8_0 へは作り直せない。
    let w = vec![1.0f32; 33];
    let l = linear_f32(33, 1, &w);
    assert!(l.requant_to_q8_0().is_err());

    // 既に Q8_0 の線形はそのまま返る (バイト不変)
    let k = 64usize;
    let mut rng = Rng(0x3027_0004);
    let w: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
    let q1 = linear_f32(k, 1, &w).requant_to_q8_0().expect("requant");
    let before = q1.blocks().as_slice().to_vec();
    let q2 = q1.requant_to_q8_0().expect("identity");
    assert_eq!(q2.ty(), T::Q8_0);
    assert_eq!(q2.blocks().as_slice(), &before[..]);
}

// ---------------------------------------------------------------------------
// 4. 行単位 Q8 (Quant8Linear) と トークン単位 Q8 (quantize_row_i8)
// ---------------------------------------------------------------------------

#[test]
fn quant8_linear_zero_negative_zero_and_subnormal_vectors() {
    // 全ゼロ: scale は 1.0 にフォールバックし、復元は +0
    let q = Quant8Linear::quantize(&[0.0f32; 8], 8, 1);
    assert_eq!(q.scale, vec![1.0]);
    assert!(q.w.iter().all(|&v| v == 0));
    assert!(q.dequantize().iter().all(|&v| bits_eq(v, 0.0)));

    // 負のゼロだけ: maxabs = 0 なので同じ (符号は失われる)
    let q = Quant8Linear::quantize(&[-0.0f32; 8], 8, 1);
    assert_eq!(q.scale, vec![1.0]);
    assert!(q.dequantize().iter().all(|&v| bits_eq(v, 0.0)));

    // f32 最小非正規: scale = maxabs/127 が f32 で 0 に潰れ、復元も 0
    let sub = f32::from_bits(1);
    let q = Quant8Linear::quantize(&[sub; 8], 8, 1);
    assert_eq!(q.scale[0], 0.0);
    assert!(q.dequantize().iter().all(|&v| v == 0.0));

    // 非正規だがスケールが残る大きさ (1e-40): 0 には潰れないが、inv = 1/scale が
    // f32 の上限を超えて inf になり、コードは全部 ±127 に飽和する (tensor の
    // quantize_row_i8 と同じ挙動)。復元は ±amax で、最大要素は一致する。
    let tiny = 1e-40f32;
    let q = Quant8Linear::quantize(&[tiny, -tiny, tiny / 2.0, 0.0], 4, 1);
    assert!(q.scale[0] > 0.0);
    assert_eq!(q.w, vec![127, -127, 127, 0]);
    let deq = q.dequantize();
    assert!(deq.iter().any(|&v| v != 0.0));
    assert!((deq[0] - tiny).abs() <= 0.01 * tiny);

    // スケールが正規になる大きさ (1e-35) なら通常の丸め上界
    let tiny = 1e-35f32;
    let q = Quant8Linear::quantize(&[tiny, -tiny, tiny / 2.0, 0.0], 4, 1);
    assert!(q.scale[0].is_normal());
    let deq = q.dequantize();
    assert!((deq[2] - tiny / 2.0).abs() <= 0.5 * q.scale[0] + (tiny / 2.0) * 1e-6);
}

#[test]
fn quant8_linear_roundtrip_bound_on_non_multiple_k() {
    // k = 97 (32 の倍数でない) でも行単位 Q8 は成立する (ブロック制約なし)
    let k = 97usize;
    let n = 4usize;
    let mut rng = Rng(0x3027_0005);
    let w: Vec<f32> = (0..k * n).map(|_| rng.next_f32() * 5.0).collect();
    let q = Quant8Linear::quantize(&w, k, n);
    assert_eq!(q.scale.len(), n);
    let deq = q.dequantize();
    for r in 0..n {
        let s = q.scale[r];
        assert!(s > 0.0);
        for i in 0..k {
            let x = w[r * k + i];
            let e = (deq[r * k + i] - x).abs();
            assert!(e <= 0.5 * s + x.abs() * 1e-6 + 1e-12, "r={r} i={i} e={e:e} s={s:e}");
            let code = q.w[r * k + i];
            assert!((-127..=127).contains(&(code as i32)));
        }
        // 行の最大絶対値は ±127 に写る
        let imax = (0..k)
            .max_by(|&a, &c| w[r * k + a].abs().partial_cmp(&w[r * k + c].abs()).unwrap())
            .unwrap();
        assert_eq!(q.w[r * k + imax], if w[r * k + imax] >= 0.0 { 127 } else { -127 });
    }

    // 決定性と行チャンク不変 (quantize_rows_into を 2 回に分けても同じ)
    let q2 = Quant8Linear::quantize(&w, k, n);
    assert_eq!(q.w, q2.w);
    assert_eq!(q.scale, q2.scale);
    let mut q3 = Quant8Linear::zeros(k, n);
    q3.quantize_rows_into(0, &w[..k * 2]);
    q3.quantize_rows_into(2, &w[k * 2..]);
    assert_eq!(q.w, q3.w);
    assert_eq!(q.scale, q3.scale);
}

#[test]
fn quant8_linear_near_flt_max_stays_non_nan() {
    let k = 8usize;
    let mut w = vec![0.0f32; k];
    w[0] = f32::MAX;
    w[1] = -f32::MAX;
    let q = Quant8Linear::quantize(&w, k, 1);
    assert!(q.scale[0].is_finite() && q.scale[0] > 0.0);
    assert_eq!(q.w[0], 127);
    assert_eq!(q.w[1], -127);
    let deq = q.dequantize();
    assert!(deq.iter().all(|v| !v.is_nan()));
    assert!(deq[0].is_finite() || deq[0].is_infinite());
    if deq[0].is_finite() {
        assert!((deq[0] - f32::MAX).abs() / f32::MAX <= 1e-6);
    }
}

#[test]
fn quantize_row_i8_zero_negative_zero_subnormal_and_extremes() {
    // 全ゼロ / 負のゼロ: scale 1.0、コード 0、復元 +0
    for v in [0.0f32, -0.0f32] {
        let (q, s) = quantize_row_i8(&[v; 5]);
        assert_eq!(s, 1.0);
        assert!(q.iter().all(|&c| c == 0));
        assert!(q.iter().all(|&c| (c as f32) * s == 0.0));
    }

    // 非正規: scale = maxabs/127 が f32 で 0 に潰れる。inv = 1/0 = inf なので
    // コードは ±127 に張り付くが、復元は 0 * scale = 0 (数値としては無害)。
    let sub = f32::from_bits(1);
    let (q, s) = quantize_row_i8(&[sub; 4]);
    assert_eq!(s, 0.0);
    assert!(q.iter().all(|&c| c == 127));
    assert!(q.iter().all(|&c| (c as f32) * s == 0.0));

    // 1e-40: scale = amax/127 は f32 の非正規に残るが、inv = 1/scale が f32 の
    // 上限 (3.4e38) を超えて inf になる。すると全コードが ±127 に飽和し、復元は
    // ±amax になる (要素ごとの誤差は最大 amax まで)。0 に潰れるよりはましだが、
    // 相対 2% の分解能は無い。閾値は amax < 127 * (1/FLT_MAX) ≒ 3.7e-37。
    let (q, s) = quantize_row_i8(&[1e-40, -1e-40, 5e-41, 0.0]);
    assert!(s > 0.0);
    assert_eq!(q, vec![127, -127, 127, 0]);
    assert!(((q[0] as f32) * s - 1e-40).abs() <= 0.01 * 1e-40);

    // 3.7e-37 より大きければ inv は有限で、通常の丸め上界に収まる。
    let (q, s) = quantize_row_i8(&[1e-35, -1e-35, 5e-36, 0.0]);
    assert!(s > 0.0 && s.is_normal());
    assert_eq!(q, vec![127, -127, 63, 0]);
    assert!(((q[2] as f32) * s - 5e-36).abs() <= 0.5 * s + 5e-36 * 1e-6);

    // near-FLT_MAX: クランプは ±127 で、NaN は出ない
    let (q, s) = quantize_row_i8(&[f32::MAX, -f32::MAX, 0.0, 1.0]);
    assert_eq!((q[0], q[1], q[2]), (127, -127, 0));
    assert!(s.is_finite() && s > 0.0);
    assert!(!((q[0] as f32) * s).is_nan());

    // 長さ 7 (ブロック非依存) と 1 要素
    let a: Vec<f32> = (0..7).map(|i| i as f32 - 3.0).collect();
    let (q, s) = quantize_row_i8(&a);
    assert_eq!(q.len(), 7);
    for (i, &x) in a.iter().enumerate() {
        assert!(((q[i] as f32) * s - x).abs() <= 0.5 * s + 1e-6);
    }
    let (q, s) = quantize_row_i8(&[2.0]);
    assert_eq!(q, vec![127]);
    assert!(((q[0] as f32) * s - 2.0).abs() <= 0.5 * s);
}

// ---------------------------------------------------------------------------
// 5. Q8_K (cuda::kv_q8 の 32 要素 Q8_0 ブロック)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod kv_q8_audit {
    use super::*;
    use denno_engine::cuda::kv_q8::{
        dequant_row as kv_dequant_row, dequant_rows as kv_dequant_rows, pack_row as kv_pack_row,
        pack_rows as kv_pack_rows, row_bytes as kv_row_bytes, Q8_BLOCK_BYTES, Q8_K,
    };

    #[test]
    fn q8_k_constants_and_row_bytes_guard() {
        assert_eq!(Q8_K, 32);
        assert_eq!(Q8_BLOCK_BYTES, 34);
        assert_eq!(kv_row_bytes(0), None);
        assert_eq!(kv_row_bytes(31), None);
        assert_eq!(kv_row_bytes(33), None);
        assert_eq!(kv_row_bytes(32), Some(34));
        assert_eq!(kv_row_bytes(512), Some(544));
        assert_eq!(kv_row_bytes(2048), Some(2176));
    }

    #[test]
    fn q8_k_pack_layout_and_exact_roundtrip() {
        // d = 2^-7 は f16 で厳密。コードをその整数倍にすると往復はビット一致。
        let d = 2.0f32.powi(-7);
        let x: Vec<f32> = (0..32).map(|i| (((i as i32 * 9) % 255) - 127) as f32 * d).collect();
        let mut q = vec![0u8; 34];
        kv_pack_row(&x, &mut q);
        assert_eq!(u16::from_le_bytes([q[0], q[1]]), f32_to_f16_bits_rne(d));
        let mut y = vec![0f32; 32];
        kv_dequant_row(&q, &mut y);
        for i in 0..32 {
            assert!(bits_eq(y[i], x[i]), "i={i} {} vs {}", y[i], x[i]);
        }
        // 最大絶対値は ±127 に写る
        let imax = (0..32)
            .max_by(|&a, &c| x[a].abs().partial_cmp(&x[c].abs()).unwrap())
            .unwrap();
        assert_eq!(q[2 + imax] as i8, if x[imax] >= 0.0 { 127 } else { -127 });
    }

    #[test]
    fn q8_k_pack_error_bound_and_determinism() {
        let kv_dim = 96usize;
        let mut rng = Rng(0x3027_0006);
        let x: Vec<f32> = (0..kv_dim).map(|_| rng.next_f32() * 4.0).collect();
        let rb = kv_row_bytes(kv_dim).unwrap();
        let mut q = vec![0u8; rb];
        kv_pack_row(&x, &mut q);
        let mut q2 = vec![0u8; rb];
        kv_pack_row(&x, &mut q2);
        assert_eq!(q, q2, "pack must be deterministic");

        let mut y = vec![0f32; kv_dim];
        kv_dequant_row(&q, &mut y);
        for b in 0..kv_dim / Q8_K {
            let src = &x[b * Q8_K..(b + 1) * Q8_K];
            let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d_bits = u16::from_le_bytes([q[b * 34], q[b * 34 + 1]]);
            let d = f16_bits_to_f32(d_bits);
            // pack は f16 に丸めた d を量子化にも使う (kquant の再量子化と違う点)
            assert_eq!(d_bits, f32_to_f16_bits_rne(amax / 127.0), "blk {b}");
            assert!(d.is_normal() && d > 0.0);
            for i in 0..Q8_K {
                let e = (y[b * Q8_K + i] - src[i]).abs();
                // 丸め 1 回 (0.5 d) + 1 ulp 余裕 (量子化も復元も同じ d を使う)
                assert!(e <= 0.5 * d + 1e-12, "blk {b} i {i} e={e:e} d={d:e}");
            }
        }
    }

    #[test]
    fn q8_k_zero_negative_zero_and_subnormal_blocks() {
        // 全ゼロ
        let mut q = vec![0xffu8; 34];
        kv_pack_row(&[0.0f32; 32], &mut q);
        assert_eq!(&q[..2], &[0, 0]);
        assert!(q[2..].iter().all(|&b| b == 0));
        let mut y = vec![1f32; 32];
        kv_dequant_row(&q, &mut y);
        assert!(y.iter().all(|&v| bits_eq(v, 0.0)));

        // 負のゼロだけ: amax = 0 なので同じ (符号は失われる)
        let mut q = vec![0u8; 34];
        kv_pack_row(&[-0.0f32; 32], &mut q);
        assert_eq!(u16::from_le_bytes([q[0], q[1]]), 0);
        assert!(q[2..].iter().all(|&b| b == 0));
        let mut y = vec![0f32; 32];
        kv_dequant_row(&q, &mut y);
        assert!(y.iter().all(|&v| bits_eq(v, 0.0)));

        // f32 最小非正規: d = amax/127 が f32 で 0 に潰れ、全ゼロへ落ちる
        let mut q = vec![0u8; 34];
        kv_pack_row(&[f32::from_bits(1); 32], &mut q);
        assert_eq!(u16::from_le_bytes([q[0], q[1]]), 0);
        assert!(q[2..].iter().all(|&b| b == 0));
    }

    #[test]
    fn q8_k_near_flt_max_is_documented_cliff() {
        // d = FLT_MAX/127 は f16 の上限を超えて inf になる。pack は丸めた d (inf) を
        // 量子化にも使うので inv = 1/inf = 0、コードは全部 0。復元は 0 * inf = NaN。
        // KV の値域 (|v| < 1e3) では到達しない構造的な限界。panic しないことだけ固定。
        let mut q = vec![0u8; 34];
        kv_pack_row(&[f32::MAX; 32], &mut q);
        assert_eq!(f16_at(&q), f32::INFINITY);
        assert!(q[2..].iter().all(|&b| b == 0));
        let mut y = vec![0f32; 32];
        kv_dequant_row(&q, &mut y);
        assert!(y.iter().all(|v| v.is_nan()));

        // f16 スケールの上限は 65504 なので amax が約 8.3e6 までなら d は有限。
        let x = vec![1e6f32; 32];
        let mut q = vec![0u8; 34];
        kv_pack_row(&x, &mut q);
        assert!(f16_at(&q).is_finite());
        let mut y = vec![0f32; 32];
        kv_dequant_row(&q, &mut y);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn q8_k_pack_rows_is_row_independent() {
        let kv_dim = 64usize;
        let mut rng = Rng(0x3027_0007);
        let x: Vec<f32> = (0..kv_dim * 3).map(|_| rng.next_f32() * 2.0).collect();
        let rb = kv_row_bytes(kv_dim).unwrap();
        let mut all = vec![0u8; rb * 3];
        kv_pack_rows(&x, kv_dim, &mut all);
        for r in 0..3 {
            let mut one = vec![0u8; rb];
            kv_pack_row(&x[r * kv_dim..(r + 1) * kv_dim], &mut one);
            assert_eq!(&all[r * rb..(r + 1) * rb], &one[..], "row {r}");
        }
        let mut y = vec![0f32; kv_dim * 3];
        kv_dequant_rows(&all, kv_dim, &mut y);
        for r in 0..3 {
            let mut one = vec![0f32; kv_dim];
            kv_dequant_row(&all[r * rb..(r + 1) * rb], &mut one);
            assert_eq!(&y[r * kv_dim..(r + 1) * kv_dim], &one[..], "row {r}");
        }
    }
}
