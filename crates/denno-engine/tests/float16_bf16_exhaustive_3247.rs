//! Task 3247: denno-engine の f16 / bf16 <-> f32 変換ヘルパーの網羅監査。
//!
//! 対象 (すべて CPU 経路):
//!   * `denno_engine::kquant::dequant_row` / `dequant_block_into` の F16 / Bf16 分岐
//!   * `denno_engine::load::tensor_to_f32` の safetensors F16 / Bf16 取り込み
//!   * `denno_telemetry::f16_bits_to_f32` / `f32_to_f16_bits`
//!     (engine の telemetry と Q8 再量子化の f16 スケールが使う自己実装)
//!
//! f16 / bf16 はどちらも 16 bit なので、デコード方向は全 65,536 ビットパターンを
//! 総当たりする。エンコード方向 (f32 -> f16) は f32 が 2^32 通りあるため、
//!   - 全 f16 値を f32 経由で往復 (恒等)
//!   - 隣接 f16 値の中点 (全丸めタイ) を総当たり
//!   - 指数繰り上がり境界・非正規・オーバーフロー・符号付きゼロ・NaN/Inf の明示値
//!   - 決定論的 LCG による広域スイープ
//! で照合する。参照実装は `half` クレート (IEEE-754 RNE)。
//!
//! 監査で 1 件の実バグを発見した: `f32_to_f16_bits` の正規域で仮数が桁上がり
//! (0x3ff -> 0x400) したとき指数 +1 を `m16 == 0x800` (到達不能) でしか見ておらず、
//! 偶数指数では結果が半分になっていた (0x400 を OR すると指数フィールドの LSB と
//! 衝突するため)。本テストの `telemetry_f32_to_f16_carry_boundary` が回帰を捕まえる。

use denno_engine::kquant::{dequant_block_into, dequant_row, GgmlType};
use denno_telemetry::{f16_bits_to_f32, f32_to_f16_bits};

const N: usize = 65536;

// ---------------------------------------------------------------------------
// 参照実装 (half クレート = IEEE-754 binary16, round-to-nearest-even)
// ---------------------------------------------------------------------------

fn ref_f16_decode(h: u16) -> f32 {
    half::f16::from_bits(h).to_f32()
}

fn ref_bf16_decode(h: u16) -> f32 {
    // bf16 は f32 の上位 16 bit (丸め無しの切り詰め)。
    f32::from_bits((h as u32) << 16)
}

fn ref_f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

/// NaN は符号だけ、それ以外はビット完全一致で比べる。
/// (自己実装は NaN の payload を quiet 化するが、NaN であることと符号は保つ)
fn eq_f32_nan_aware(got: f32, want: f32) -> bool {
    if want.is_nan() {
        got.is_nan() && got.is_sign_negative() == want.is_sign_negative()
    } else {
        got.to_bits() == want.to_bits()
    }
}

fn eq_f16_bits_nan_aware(got: u16, want: u16) -> bool {
    if want & 0x7c00 == 0x7c00 && want & 0x03ff != 0 {
        // want は NaN: got も NaN (指数全 1・仮数非 0) で符号一致
        got & 0x7c00 == 0x7c00 && got & 0x03ff != 0 && (got & 0x8000) == (want & 0x8000)
    } else {
        got == want
    }
}

// ---------------------------------------------------------------------------
// f16 -> f32: 全 65,536 パターン
// ---------------------------------------------------------------------------

#[test]
fn telemetry_f16_decode_matches_half_all_patterns() {
    for h in 0..N as u32 {
        let h = h as u16;
        let got = f16_bits_to_f32(h);
        let want = ref_f16_decode(h);
        assert!(
            eq_f32_nan_aware(got, want),
            "f16_bits_to_f32({h:#06x}) = {:#010x}, want {:#010x}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

#[test]
fn kquant_f16_dequant_matches_half_all_patterns() {
    // 1 要素 = 1 ブロック (blck_size=1, type_size=2)。全 65,536 要素を 1 行で開く。
    let mut bytes = Vec::with_capacity(N * 2);
    for h in 0..N as u32 {
        bytes.extend_from_slice(&(h as u16).to_le_bytes());
    }
    let row = dequant_row(GgmlType::F16, &bytes, N);
    assert_eq!(row.len(), N);
    for (h, &got) in row.iter().enumerate() {
        let want = ref_f16_decode(h as u16);
        assert!(
            eq_f32_nan_aware(got, want),
            "dequant_row(F16) pattern {h:#06x} = {:#010x}, want {:#010x}",
            got.to_bits(),
            want.to_bits()
        );
    }
    // ブロック単位 API も同じビット列か (1 パターンずつ)
    for h in 0..N as u32 {
        let b = (h as u16).to_le_bytes();
        let mut out = [0f32; 1];
        dequant_block_into(GgmlType::F16, &b, &mut out);
        let want = ref_f16_decode(h as u16);
        assert!(
            eq_f32_nan_aware(out[0], want),
            "dequant_block_into(F16) {h:#06x}"
        );
    }
}

#[test]
fn load_f16_tensor_matches_half_all_patterns() {
    let mut data = Vec::with_capacity(N * 2);
    for h in 0..N as u32 {
        data.extend_from_slice(&(h as u16).to_le_bytes());
    }
    let header = format!(
        "{{\"x\":{{\"dtype\":\"F16\",\"shape\":[{N}],\"data_offsets\":[0,{}]}}}}",
        N * 2
    );
    let mut buf = Vec::new();
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    buf.extend_from_slice(&data);
    let st = safetensors::SafeTensors::deserialize(&buf).unwrap();
    let view = st.tensor("x").unwrap();
    let row = denno_engine::load::tensor_to_f32(&view).unwrap();
    assert_eq!(row.len(), N);
    for (h, &got) in row.iter().enumerate() {
        let want = ref_f16_decode(h as u16);
        assert!(
            eq_f32_nan_aware(got, want),
            "load F16 pattern {h:#06x} = {:#010x}, want {:#010x}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

// ---------------------------------------------------------------------------
// bf16 -> f32: 全 65,536 パターン (切り詰め = 上位 16 bit を左シフト)
// ---------------------------------------------------------------------------

#[test]
fn kquant_bf16_dequant_matches_shift_all_patterns() {
    let mut bytes = Vec::with_capacity(N * 2);
    for h in 0..N as u32 {
        bytes.extend_from_slice(&(h as u16).to_le_bytes());
    }
    let row = dequant_row(GgmlType::Bf16, &bytes, N);
    assert_eq!(row.len(), N);
    for (h, &got) in row.iter().enumerate() {
        let want = ref_bf16_decode(h as u16);
        // bf16 -> f32 はビット完全一致 (NaN payload・符号付きゼロも保持)
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "dequant_row(Bf16) pattern {h:#06x}"
        );
    }
    for h in 0..N as u32 {
        let b = (h as u16).to_le_bytes();
        let mut out = [0f32; 1];
        dequant_block_into(GgmlType::Bf16, &b, &mut out);
        assert_eq!(
            out[0].to_bits(),
            ref_bf16_decode(h as u16).to_bits(),
            "dequant_block_into(Bf16) {h:#06x}"
        );
    }
}

#[test]
fn load_bf16_tensor_matches_shift_all_patterns() {
    let mut data = Vec::with_capacity(N * 2);
    for h in 0..N as u32 {
        data.extend_from_slice(&(h as u16).to_le_bytes());
    }
    let header = format!(
        "{{\"x\":{{\"dtype\":\"BF16\",\"shape\":[{N}],\"data_offsets\":[0,{}]}}}}",
        N * 2
    );
    let mut buf = Vec::new();
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    buf.extend_from_slice(&data);
    let st = safetensors::SafeTensors::deserialize(&buf).unwrap();
    let view = st.tensor("x").unwrap();
    let row = denno_engine::load::tensor_to_f32(&view).unwrap();
    assert_eq!(row.len(), N);
    for (h, &got) in row.iter().enumerate() {
        assert_eq!(
            got.to_bits(),
            ref_bf16_decode(h as u16).to_bits(),
            "load BF16 pattern {h:#06x}"
        );
    }
}

// ---------------------------------------------------------------------------
// f32 -> f16: 全 f16 値の往復 (恒等)
// ---------------------------------------------------------------------------

#[test]
fn telemetry_f32_to_f16_roundtrips_all_f16_values() {
    for h in 0..N as u32 {
        let h = h as u16;
        let x = ref_f16_decode(h);
        let got = f32_to_f16_bits(x);
        let want = ref_f32_to_f16(x);
        if x.is_nan() {
            assert!(
                eq_f16_bits_nan_aware(got, want),
                "NaN 往復 h={h:#06x}: got {got:#06x} want {want:#06x}"
            );
        } else {
            // 表現可能な f16 値は丸め無しで同じビットへ戻る
            assert_eq!(got, h, "往復失敗 h={h:#06x}: got {got:#06x}");
        }
    }
}

// ---------------------------------------------------------------------------
// f32 -> f16: 全丸めタイ (隣接 f16 値の中点) — RNE の偶数丸め
// ---------------------------------------------------------------------------

#[test]
fn telemetry_f32_to_f16_rounding_ties_all_adjacent_pairs() {
    // 隣接する 2 つの有限 f16 値 (a, a+1) の中点は f32 で厳密に表せる
    // (f16 仮数 10 bit、中点は 11 bit → f32 の 23 bit に収まる)。
    // 正負それぞれで中点をエンコードし、half の RNE と一致することを見る。
    let mut pairs = 0usize;
    for a in 0u32..0x7bff {
        // a と a+1 はどちらも有限 (0x7c00 は Inf)
        let a = a as u16;
        let b = a + 1;
        let xa = ref_f16_decode(a) as f64;
        let xb = ref_f16_decode(b) as f64;
        let mid = ((xa + xb) / 2.0) as f32;
        for sign in [false, true] {
            let x = if sign { -mid } else { mid };
            let got = f32_to_f16_bits(x);
            let want = ref_f32_to_f16(x);
            assert_eq!(
                got, want,
                "タイ中点 {a:#06x}..{b:#06x} sign={sign}: got {got:#06x} want {want:#06x}"
            );
        }
        pairs += 1;
    }
    assert!(pairs > 30_000, "タイの総当たりが少なすぎる: {pairs}");
}

// ---------------------------------------------------------------------------
// f32 -> f16: 仮数の桁上がり境界 (今回の修正の回帰テスト)
// ---------------------------------------------------------------------------

#[test]
fn telemetry_f32_to_f16_carry_boundary() {
    // 各指数で、仮数が丸めで桁上がりする帯 (上位 10 bit が全 1 かつ
    // 下位 13 bit が 0x1000 以上) を総当たりする。修正前は偶数指数で
    // 結果が半分になっていた。
    let mut checked = 0usize;
    for e in -14i32..=15 {
        let ebits = (e + 127) as u32;
        // 桁上がりする最小の仮数 (0x7fe000) から最大 (0x7fffff) まで、
        // 端と中間を網羅。全 8192 通り。
        for m in 0x7fe000u32..=0x7fffff {
            let bits = (ebits << 23) | m;
            let x = f32::from_bits(bits);
            let got = f32_to_f16_bits(x);
            let want = ref_f32_to_f16(x);
            assert_eq!(
                got, want,
                "桁上がり exp={e} mant={m:#08x}: got {got:#06x} want {want:#06x}"
            );
            checked += 1;
        }
        // 桁上がりしない側の境界 (0x7fdfff) も確認
        let bits = (ebits << 23) | 0x7fdfff;
        let x = f32::from_bits(bits);
        assert_eq!(f32_to_f16_bits(x), ref_f32_to_f16(x), "非桁上がり exp={e}");
        checked += 1;
    }
    assert_eq!(checked, 30 * 8192 + 30); // e は -14..=15 の 30 個
}

// ---------------------------------------------------------------------------
// f32 -> f16: オーバーフロー・非正規・符号付きゼロ・NaN/Inf の明示値
// ---------------------------------------------------------------------------

#[test]
fn telemetry_f32_to_f16_edge_cases() {
    let max = ref_f16_decode(0x7bff); // 65504
    let edge = [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_0001), // NaN payload
        f32::from_bits(0x7f80_0001), // signaling NaN
        max,
        max.next_up(),               // 65504 の次 (RNE で 65504 か 65536?)
        max.next_down(),
        65520.0,                     // RNE で Inf になる境界
        65519.0,
        65519.996,
        1e10,
        -1e10,
        2f32.powi(-14),              // 最小正規
        2f32.powi(-14).next_down(),
        2f32.powi(-24),              // 最小非正規
        2f32.powi(-25),              // ちょうどタイ → 偶数 0
        -2f32.powi(-25),
        2f32.powi(-25).next_up(),
        2f32.powi(-26),
        1e-10,
        -1e-10,
        1.0,
        -1.0,
    ];
    for &x in &edge {
        let got = f32_to_f16_bits(x);
        let want = ref_f32_to_f16(x);
        assert_eq!(
            got, want,
            "edge {x:e} ({:#010x}): got {got:#06x} want {want:#06x}",
            x.to_bits()
        );
    }
    // 符号付きゼロは符号を保つ
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    // NaN は NaN のまま (Inf に化けない)
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    assert!(f16_bits_to_f32(f32_to_f16_bits(-f32::NAN)).is_nan());
}

// ---------------------------------------------------------------------------
// f32 -> f16: 決定論的スイープ (広域)
// ---------------------------------------------------------------------------

#[test]
fn telemetry_f32_to_f16_random_sweep_matches_half() {
    // xorshift64 で f32 のビット列を作る (NaN / Inf / 非正規も混ざる)。
    let mut state: u64 = 0x3247_2026_0bad_f00d;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let iters = 200_000;
    for i in 0..iters {
        let bits = next() as u32;
        let x = f32::from_bits(bits);
        let got = f32_to_f16_bits(x);
        let want = ref_f32_to_f16(x);
        // NaN の payload は実装依存 (自己実装は quiet 0x7e00 に畳む) なので、
        // NaN は「NaN のまま・符号一致」で比べる。非 NaN はビット完全一致。
        assert!(
            eq_f16_bits_nan_aware(got, want),
            "sweep i={i} x={x:e} ({bits:#010x}): got {got:#06x} want {want:#06x}"
        );
    }
}
