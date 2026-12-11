//! Pure-Rust GGUF quantized dequantization & WASM SIMD128 fused dot products.
//! Supports F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Bf16,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            30 => GgmlType::Bf16,
            _ => return None,
        })
    }

    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6,
            GgmlType::Q5_1 => 7,
            GgmlType::Q8_0 => 8,
            GgmlType::Q2K => 10,
            GgmlType::Q3K => 11,
            GgmlType::Q4K => 12,
            GgmlType::Q5K => 13,
            GgmlType::Q6K => 14,
            GgmlType::Bf16 => 30,
        }
    }

    pub fn blck_size(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 => {
                32
            }
            GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 | GgmlType::Bf16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q2K => 84,
            GgmlType::Q3K => 110,
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
        }
    }

    pub fn row_bytes(self, n: usize) -> Option<usize> {
        let bs = self.blck_size();
        if !n.is_multiple_of(bs) {
            return None;
        }
        (n / bs).checked_mul(self.type_size())
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion (zero external dependencies).
#[inline]
pub fn f16_to_f32_bits(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // subnormal
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f16_to_f32(b: &[u8]) -> f32 {
    f16_to_f32_bits(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
pub fn bf16_to_f32(b: &[u8]) -> f32 {
    let u = u16::from_le_bytes([b[0], b[1]]) as u32;
    f32::from_bits(u << 16)
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let frac = b & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (14 - e);
        return sign | (m as u16);
    }
    let round = (frac + 0x0000_1000) >> 13;
    if round >= 0x0400 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | (round as u16)
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Dequantize one row of length `out.len()` from raw GGUF bytes into f32.
///
/// Fail-closed on length mismatches: only whole blocks that are backed by both
/// `raw` and `out` are written, and any remaining output elements are zeroed.
/// A hostile/corrupted tensor descriptor therefore degrades to zeros instead of
/// panicking with an out-of-bounds slice.
pub fn dequant_row_into(ty: GgmlType, raw: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            let m = n.min(raw.len() / 4);
            for (i, o) in out[..m].iter_mut().enumerate() {
                *o = f32::from_bits(rd_u32(raw, i * 4));
            }
            out[m..].fill(0.0);
        }
        GgmlType::F16 => {
            let m = n.min(raw.len() / 2);
            for i in 0..m {
                out[i] = f16_to_f32(&raw[i * 2..i * 2 + 2]);
            }
            out[m..].fill(0.0);
        }
        GgmlType::Bf16 => {
            let m = n.min(raw.len() / 2);
            for i in 0..m {
                out[i] = bf16_to_f32(&raw[i * 2..i * 2 + 2]);
            }
            out[m..].fill(0.0);
        }
        _ => {
            let bs = ty.blck_size();
            let ts = ty.type_size();
            if bs == 0 || ts == 0 {
                out.fill(0.0);
                return;
            }
            let nblocks = (n / bs).min(raw.len() / ts);
            for bi in 0..nblocks {
                dequant_block(
                    ty,
                    &raw[bi * ts..(bi + 1) * ts],
                    &mut out[bi * bs..(bi + 1) * bs],
                );
            }
            out[nblocks * bs..].fill(0.0);
        }
    }
}

fn dequant_block(ty: GgmlType, x: &[u8], y: &mut [f32]) {
    match ty {
        GgmlType::Q4_0 => {
            let d = f16_to_f32(&x[0..2]);
            for j in 0..16 {
                y[j] = ((x[2 + j] & 0x0f) as i32 - 8) as f32 * d;
                y[j + 16] = ((x[2 + j] >> 4) as i32 - 8) as f32 * d;
            }
        }
        GgmlType::Q4_1 => {
            let d = f16_to_f32(&x[0..2]);
            let m = f16_to_f32(&x[2..4]);
            for j in 0..16 {
                y[j] = (x[4 + j] & 0x0f) as f32 * d + m;
                y[j + 16] = (x[4 + j] >> 4) as f32 * d + m;
            }
        }
        GgmlType::Q5_0 => {
            let d = f16_to_f32(&x[0..2]);
            let qh = rd_u32(x, 2);
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as i32;
                let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                y[j] = (((x[6 + j] & 0x0f) as i32 | xh0) - 16) as f32 * d;
                y[j + 16] = (((x[6 + j] >> 4) as i32 | xh1) - 16) as f32 * d;
            }
        }
        GgmlType::Q5_1 => {
            let d = f16_to_f32(&x[0..2]);
            let m = f16_to_f32(&x[2..4]);
            let qh = rd_u32(x, 4);
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as i32;
                let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                y[j] = ((x[8 + j] & 0x0f) as i32 | xh0) as f32 * d + m;
                y[j + 16] = ((x[8 + j] >> 4) as i32 | xh1) as f32 * d + m;
            }
        }
        GgmlType::Q8_0 => {
            let d = f16_to_f32(&x[0..2]);
            for j in 0..32 {
                y[j] = x[2 + j] as i8 as f32 * d;
            }
        }
        GgmlType::Q2K => {
            let d = f16_to_f32(&x[80..82]);
            let dmin = f16_to_f32(&x[82..84]);
            let mut yi = 0;
            let mut is = 0;
            for n in (0..256).step_by(128) {
                let q = &x[16 + n / 4..16 + n / 4 + 32];
                let mut shift = 0u32;
                for _ in 0..4 {
                    let sc = x[is];
                    is += 1;
                    let (dl, ml) = (d * (sc & 0x0f) as f32, dmin * (sc >> 4) as f32);
                    for &qb in &q[..16] {
                        y[yi] = dl * ((qb >> shift) & 3) as f32 - ml;
                        yi += 1;
                    }
                    let sc = x[is];
                    is += 1;
                    let (dl, ml) = (d * (sc & 0x0f) as f32, dmin * (sc >> 4) as f32);
                    for &qb in &q[16..32] {
                        y[yi] = dl * ((qb >> shift) & 3) as f32 - ml;
                        yi += 1;
                    }
                    shift += 2;
                }
            }
        }
        GgmlType::Q3K => {
            let d_all = f16_to_f32(&x[108..110]);
            let mut aux = [rd_u32(x, 96), rd_u32(x, 100), rd_u32(x, 104), 0u32];
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
            aux[0] = (aux[0] & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4);
            aux[1] = (aux[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
            let mut scales = [0i8; 16];
            for (i, a) in aux.iter().enumerate() {
                scales[i * 4] = *a as u8 as i8;
                scales[i * 4 + 1] = (*a >> 8) as u8 as i8;
                scales[i * 4 + 2] = (*a >> 16) as u8 as i8;
                scales[i * 4 + 3] = (*a >> 24) as u8 as i8;
            }
            let hm = &x[0..32];
            let mut yi = 0;
            let mut is = 0;
            let mut m: u8 = 1;
            for n in (0..256).step_by(128) {
                let q = &x[32 + n / 4..32 + n / 4 + 32];
                let mut shift = 0u32;
                for _ in 0..4 {
                    let dl = d_all * (scales[is] - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let v = ((q[l] >> shift) & 3) as i8 - if hm[l] & m != 0 { 0 } else { 4 };
                        y[yi] = dl * v as f32;
                        yi += 1;
                    }
                    let dl = d_all * (scales[is] - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let v = ((q[l + 16] >> shift) & 3) as i8
                            - if hm[l + 16] & m != 0 { 0 } else { 4 };
                        y[yi] = dl * v as f32;
                        yi += 1;
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        GgmlType::Q4K => {
            let d = f16_to_f32(&x[0..2]);
            let dmin = f16_to_f32(&x[2..4]);
            let mut yi = 0;
            let mut is = 0;
            for j in (0..256).step_by(64) {
                let q = &x[16 + j / 2..16 + j / 2 + 32];
                let (sc1, m1) = get_scale_min_k4(is, &x[4..16]);
                let (d1, dm1) = (d * sc1 as f32, dmin * m1 as f32);
                let (sc2, m2) = get_scale_min_k4(is + 1, &x[4..16]);
                let (d2, dm2) = (d * sc2 as f32, dmin * m2 as f32);
                for &qb in &q[..32] {
                    y[yi] = d1 * (qb & 0x0f) as f32 - dm1;
                    yi += 1;
                }
                for &qb in &q[..32] {
                    y[yi] = d2 * (qb >> 4) as f32 - dm2;
                    yi += 1;
                }
                is += 2;
            }
        }
        GgmlType::Q5K => {
            let d = f16_to_f32(&x[0..2]);
            let dmin = f16_to_f32(&x[2..4]);
            let qh = &x[16..48];
            let mut yi = 0;
            let mut is = 0;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            for j in (0..256).step_by(64) {
                let ql = &x[48 + j / 2..48 + j / 2 + 32];
                let (sc1, m1) = get_scale_min_k4(is, &x[4..16]);
                let (d1, dm1) = (d * sc1 as f32, dmin * m1 as f32);
                let (sc2, m2) = get_scale_min_k4(is + 1, &x[4..16]);
                let (d2, dm2) = (d * sc2 as f32, dmin * m2 as f32);
                for l in 0..32 {
                    let v = (ql[l] & 0x0f) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                    y[yi] = d1 * v as f32 - dm1;
                    yi += 1;
                }
                for l in 0..32 {
                    let v = (ql[l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[yi] = d2 * v as f32 - dm2;
                    yi += 1;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        GgmlType::Q6K => {
            let d = f16_to_f32(&x[208..210]);
            let mut yi = 0;
            for n in (0..256).step_by(128) {
                let ql = &x[n / 2..n / 2 + 64];
                let qh = &x[128 + n / 4..128 + n / 4 + 32];
                let sc = &x[192 + n / 16..192 + n / 16 + 8];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0x0f) as i32 | ((qh[l] & 3) as i32) << 4) - 32;
                    let q2 = ((ql[l + 32] & 0x0f) as i32 | (((qh[l] >> 2) & 3) as i32) << 4) - 32;
                    let q3 = ((ql[l] >> 4) as i32 | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
                    let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] >> 6) & 3) as i32) << 4) - 32;
                    y[yi + l] = d * sc[is] as i8 as f32 * q1 as f32;
                    y[yi + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                    y[yi + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                    y[yi + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                }
                yi += 128;
            }
        }
        GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => {}
    }
}

/// Pre-quantized activation vector (per-32-element Q8_0 blocks + exact f32 block sums)
/// shared across every row of a quantized matvec for high throughput in WASM SIMD128.
pub struct QuantAct {
    pub qs: Vec<i8>,
    pub ds: Vec<f32>,
    pub sums: Vec<f32>,
}

impl QuantAct {
    pub fn new(max_k: usize) -> Self {
        let nb = max_k.div_ceil(32);
        Self {
            qs: vec![0; nb * 32],
            ds: vec![0.0; nb],
            sums: vec![0.0; nb],
        }
    }

    pub fn quantize(&mut self, x: &[f32]) {
        let nb = x.len() / 32;
        if self.ds.len() < nb {
            self.qs.resize(nb * 32, 0);
            self.ds.resize(nb, 0.0);
            self.sums.resize(nb, 0.0);
        }
        for b in 0..nb {
            let xb = &x[b * 32..(b + 1) * 32];
            let amax = block_amax(xb);
            let mut sum = 0.0f32;
            for &v in xb {
                sum += v;
            }
            self.sums[b] = sum;
            let d = amax / 127.0;
            self.ds[b] = d;
            let dst = &mut self.qs[b * 32..(b + 1) * 32];
            if d > 0.0 {
                let id = 127.0 / amax;
                for i in 0..32 {
                    dst[i] = (xb[i] * id).round().clamp(-127.0, 127.0) as i8;
                }
            } else {
                dst.fill(0);
            }
        }
    }
}

/// Exact integer dot of two 32-element i8 vectors (used by the Q8_0 path).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_i8_i8_32(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    assert!(a.len() >= 32 && b.len() >= 32);
    // SAFETY: both slices hold >= 32 initialized i8 bytes (asserted above), so the
    // offset-0 and offset-16 unaligned `v128_load`s stay in bounds.
    unsafe {
        let a0 = v128_load(a.as_ptr() as *const v128);
        let a1 = v128_load(a.as_ptr().add(16) as *const v128);
        let b0 = v128_load(b.as_ptr() as *const v128);
        let b1 = v128_load(b.as_ptr().add(16) as *const v128);
        let p = i32x4_add(dot_i8x16_i8x16(a0, b0), dot_i8x16_i8x16(a1, b1));
        hsum_i32x4(p)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_i8_i8_32(a: &[i8], b: &[i8]) -> i32 {
    dot_i8_16(&a[0..16], &b[0..16]) + dot_i8_16(&a[16..32], &b[16..32])
}

// ---------------------------------------------------------------------------
// Fused sub-block dot products.
//
// The scalar and SIMD128 variants below compute *exactly* the same integer dot
// products (integer adds/multiplies do not reassociate under rounding), so the
// wasm SIMD path is bit-identical to the scalar reference for the same block.
// Only f32 accumulation order is shared between both paths.
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::v128;

/// Byte-lane logical shift right / left by an immediate (wraps the 2-arg wasm
/// intrinsics so the call sites stay readable).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
// SAFETY: SIMD128 intrinsics are available because this item is only compiled
// for wasm32 + simd128; an immediate shift touches no memory.
unsafe fn shr2(v: v128) -> v128 {
    core::arch::wasm32::u8x16_shr(v, 2)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
// SAFETY: see `shr2`; cfg-gated to wasm32 + simd128 and memory-free.
unsafe fn shr4(v: v128) -> v128 {
    core::arch::wasm32::u8x16_shr(v, 4)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
// SAFETY: see `shr2`; cfg-gated to wasm32 + simd128 and memory-free.
unsafe fn shr6(v: v128) -> v128 {
    core::arch::wasm32::u8x16_shr(v, 6)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
// SAFETY: see `shr2`; cfg-gated to wasm32 + simd128 and memory-free.
unsafe fn shl4(v: v128) -> v128 {
    core::arch::wasm32::i8x16_shl(v, 4)
}

/// Horizontal sum of an `i32x4`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
// SAFETY: `i32x4_extract_lane` operates on a register value, not memory; the
// cfg gate guarantees the intrinsic exists.
unsafe fn hsum_i32x4(v: v128) -> i32 {
    use core::arch::wasm32::*;
    i32x4_extract_lane::<0>(v)
        + i32x4_extract_lane::<1>(v)
        + i32x4_extract_lane::<2>(v)
        + i32x4_extract_lane::<3>(v)
}

/// `sum(u[l] * x[l])` over 16 lanes, as a 4-lane partial accumulator.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
// SAFETY: register-only SIMD128 dot product; cfg-gated to wasm32 + simd128.
unsafe fn dot_u8x16_i8x16(u: v128, x: v128) -> v128 {
    use core::arch::wasm32::*;
    i32x4_add(
        i32x4_dot_i16x8(i16x8_extend_low_u8x16(u), i16x8_extend_low_i8x16(x)),
        i32x4_dot_i16x8(i16x8_extend_high_u8x16(u), i16x8_extend_high_i8x16(x)),
    )
}

/// `sum(a[l] * x[l])` over 16 lanes, as a 4-lane partial accumulator.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
// SAFETY: register-only SIMD128 dot product; cfg-gated to wasm32 + simd128.
unsafe fn dot_i8x16_i8x16(a: v128, x: v128) -> v128 {
    use core::arch::wasm32::*;
    i32x4_add(
        i32x4_dot_i16x8(i16x8_extend_low_i8x16(a), i16x8_extend_low_i8x16(x)),
        i32x4_dot_i16x8(i16x8_extend_high_i8x16(a), i16x8_extend_high_i8x16(x)),
    )
}

/// Q4/Q4_K nibble pair: `(sum lo[l]*x_lo[l], sum hi[l]*x_hi[l])` over 32 elements.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_pair_q4(q: &[u8], x_lo: &[i8], x_hi: &[i8]) -> (i32, i32) {
    use core::arch::wasm32::*;
    assert!(q.len() >= 32 && x_lo.len() >= 32 && x_hi.len() >= 32);
    // SAFETY: all three slices hold >= 32 initialized bytes (asserted above).
    unsafe {
        let m = u8x16_splat(0x0f);
        let mut acc_lo = i32x4_splat(0);
        let mut acc_hi = i32x4_splat(0);
        for k in 0..2 {
            let v = v128_load(q.as_ptr().add(k * 16) as *const v128);
            let xl = v128_load(x_lo.as_ptr().add(k * 16) as *const v128);
            let xh = v128_load(x_hi.as_ptr().add(k * 16) as *const v128);
            acc_lo = i32x4_add(acc_lo, dot_u8x16_i8x16(v128_and(v, m), xl));
            acc_hi = i32x4_add(acc_hi, dot_u8x16_i8x16(shr4(v), xh));
        }
        (hsum_i32x4(acc_lo), hsum_i32x4(acc_hi))
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_pair_q4(q: &[u8], x_lo: &[i8], x_hi: &[i8]) -> (i32, i32) {
    let mut lo = 0i32;
    let mut hi = 0i32;
    for l in 0..32 {
        lo += (q[l] & 0x0f) as i32 * x_lo[l] as i32;
        hi += (q[l] >> 4) as i32 * x_hi[l] as i32;
    }
    (lo, hi)
}

/// Q5_K nibble pair with per-element high bit from `qh & u1` / `qh & u2`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_pair_q5(ql: &[u8], qh: &[u8], u1: u8, u2: u8, x_lo: &[i8], x_hi: &[i8]) -> (i32, i32) {
    use core::arch::wasm32::*;
    assert!(ql.len() >= 32 && qh.len() >= 32 && x_lo.len() >= 32 && x_hi.len() >= 32);
    // SAFETY: all four slices hold >= 32 initialized bytes (asserted above).
    unsafe {
        let m = u8x16_splat(0x0f);
        let bit = u8x16_splat(16);
        let zero = u8x16_splat(0);
        let mu1 = u8x16_splat(u1);
        let mu2 = u8x16_splat(u2);
        let mut acc_lo = i32x4_splat(0);
        let mut acc_hi = i32x4_splat(0);
        for k in 0..2 {
            let v = v128_load(ql.as_ptr().add(k * 16) as *const v128);
            let h = v128_load(qh.as_ptr().add(k * 16) as *const v128);
            let xl = v128_load(x_lo.as_ptr().add(k * 16) as *const v128);
            let xh = v128_load(x_hi.as_ptr().add(k * 16) as *const v128);
            let lo = v128_or(
                v128_and(v, m),
                v128_and(i8x16_ne(v128_and(h, mu1), zero), bit),
            );
            let hi = v128_or(
                shr4(v),
                v128_and(i8x16_ne(v128_and(h, mu2), zero), bit),
            );
            acc_lo = i32x4_add(acc_lo, dot_u8x16_i8x16(lo, xl));
            acc_hi = i32x4_add(acc_hi, dot_u8x16_i8x16(hi, xh));
        }
        (hsum_i32x4(acc_lo), hsum_i32x4(acc_hi))
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_pair_q5(ql: &[u8], qh: &[u8], u1: u8, u2: u8, x_lo: &[i8], x_hi: &[i8]) -> (i32, i32) {
    let mut lo = 0i32;
    let mut hi = 0i32;
    for l in 0..32 {
        let a = (ql[l] & 0x0f) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
        let b = (ql[l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
        lo += a * x_lo[l] as i32;
        hi += b * x_hi[l] as i32;
    }
    (lo, hi)
}

/// Q6_K: four 32-element signed quads from `ql` (64B) + `qh` (32B), dotted against
/// four consecutive 32-element activation blocks in `x` (128 i8). Returns the eight
/// 16-lane partial sums `[q1lo, q1hi, q2lo, q2hi, q3lo, q3hi, q4lo, q4hi]`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_quads_q6(ql: &[u8], qh: &[u8], x: &[i8]) -> [i32; 8] {
    use core::arch::wasm32::*;
    assert!(ql.len() >= 64 && qh.len() >= 32 && x.len() >= 128);
    let mut out = [0i32; 8];
    // SAFETY: ql/qh/x are long enough for every unaligned load below (asserted above).
    unsafe {
        let m15 = u8x16_splat(0x0f);
        let m3 = u8x16_splat(0x03);
        let c32 = i8x16_splat(32);
        for k in 0..2 {
            let a = v128_load(ql.as_ptr().add(k * 16) as *const v128);
            let b = v128_load(ql.as_ptr().add(32 + k * 16) as *const v128);
            let h = v128_load(qh.as_ptr().add(k * 16) as *const v128);
            let q1 = i8x16_sub(
                v128_or(v128_and(a, m15), shl4(v128_and(h, m3))),
                c32,
            );
            let q2 = i8x16_sub(
                v128_or(
                    v128_and(b, m15),
                    shl4(v128_and(shr2(h), m3)),
                ),
                c32,
            );
            let q3 = i8x16_sub(
                v128_or(
                    shr4(a),
                    shl4(v128_and(shr4(h), m3)),
                ),
                c32,
            );
            let q4 = i8x16_sub(
                v128_or(
                    shr4(b),
                    shl4(v128_and(shr6(h), m3)),
                ),
                c32,
            );
            let x0 = v128_load(x.as_ptr().add(k * 16) as *const v128);
            let x1 = v128_load(x.as_ptr().add(32 + k * 16) as *const v128);
            let x2 = v128_load(x.as_ptr().add(64 + k * 16) as *const v128);
            let x3 = v128_load(x.as_ptr().add(96 + k * 16) as *const v128);
            out[k] = hsum_i32x4(dot_i8x16_i8x16(q1, x0));
            out[2 + k] = hsum_i32x4(dot_i8x16_i8x16(q2, x1));
            out[4 + k] = hsum_i32x4(dot_i8x16_i8x16(q3, x2));
            out[6 + k] = hsum_i32x4(dot_i8x16_i8x16(q4, x3));
        }
    }
    out
}

/// 16-lane i8 dot with a fixed trip count (auto-vectorizes well on the host).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_i8_16(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..16 {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

/// Scalar Q6_K quads: unpack into four 32-lane i8 buffers, then dot 16 lanes at a
/// time (keeps the two per-16 scale groups separate and stays vectorizable).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_quads_q6(ql: &[u8], qh: &[u8], x: &[i8]) -> [i32; 8] {
    let mut q1 = [0i8; 32];
    let mut q2 = [0i8; 32];
    let mut q3 = [0i8; 32];
    let mut q4 = [0i8; 32];
    for l in 0..32 {
        q1[l] = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32 - 32) as i8;
        q2[l] = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as i8;
        q3[l] = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as i8;
        q4[l] = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as i8;
    }
    let mut out = [0i32; 8];
    for (j, q) in [&q1, &q2, &q3, &q4].into_iter().enumerate() {
        let xb = &x[j * 32..j * 32 + 32];
        out[2 * j] = dot_i8_16(&q[0..16], &xb[0..16]);
        out[2 * j + 1] = dot_i8_16(&q[16..32], &xb[16..32]);
    }
    out
}

/// Q4_0: 16 low nibbles -> lanes 0..16, 16 high nibbles -> lanes 16..32 (minus 8).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_q4_0_32(q16: &[u8], x: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    assert!(q16.len() >= 16 && x.len() >= 32);
    // SAFETY: q16 has >= 16 and x >= 32 initialized bytes (asserted above).
    unsafe {
        let v = v128_load(q16.as_ptr() as *const v128);
        let m = u8x16_splat(0x0f);
        let c8 = i8x16_splat(8);
        let lo = i8x16_sub(v128_and(v, m), c8);
        let hi = i8x16_sub(shr4(v), c8);
        let x0 = v128_load(x.as_ptr() as *const v128);
        let x1 = v128_load(x.as_ptr().add(16) as *const v128);
        hsum_i32x4(i32x4_add(dot_i8x16_i8x16(lo, x0), dot_i8x16_i8x16(hi, x1)))
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_q4_0_32(q16: &[u8], x: &[i8]) -> i32 {
    let mut s = 0i32;
    for j in 0..16 {
        s += ((q16[j] & 0x0f) as i32 - 8) * x[j] as i32;
        s += ((q16[j] >> 4) as i32 - 8) * x[j + 16] as i32;
    }
    s
}

/// Per-block `max(|x|)` (bit-exact under SIMD: max does not round) and f32 sum.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn block_amax(xb: &[f32]) -> f32 {
    use core::arch::wasm32::*;
    assert!(xb.len() >= 32);
    // SAFETY: `xb` holds >= 32 f32 values (asserted above).
    unsafe {
        let mut vmax = f32x4_splat(0.0);
        for k in 0..8 {
            let v = v128_load(xb.as_ptr().add(k * 4) as *const v128);
            vmax = f32x4_max(vmax, f32x4_abs(v));
        }
        f32x4_extract_lane::<0>(vmax)
            .max(f32x4_extract_lane::<1>(vmax))
            .max(f32x4_extract_lane::<2>(vmax))
            .max(f32x4_extract_lane::<3>(vmax))
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn block_amax(xb: &[f32]) -> f32 {
    let mut amax = 0.0f32;
    for &v in xb {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    amax
}

#[inline]
fn dot_q4k_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    let mut sb = 0usize;
    for blk in raw.as_chunks::<144>().0 {
        let d = f16_to_f32(&blk[0..2]);
        let dmin = f16_to_f32(&blk[2..4]);
        let scales = &blk[4..16];
        let mut is = 0usize;
        for j in 0..4 {
            let q = &blk[16 + j * 32..16 + (j + 1) * 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let (s1, s2) = dot_pair_q4(
                q,
                &qa.qs[sb * 32..(sb + 1) * 32],
                &qa.qs[(sb + 1) * 32..(sb + 2) * 32],
            );
            sum += d * (sc1 as f32) * qa.ds[sb] * (s1 as f32) - dmin * (m1 as f32) * qa.sums[sb];
            sb += 1;
            sum += d * (sc2 as f32) * qa.ds[sb] * (s2 as f32) - dmin * (m2 as f32) * qa.sums[sb];
            sb += 1;
            is += 2;
        }
    }
    sum
}

#[inline]
fn dot_q5k_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    let mut sb = 0usize;
    for blk in raw.as_chunks::<176>().0 {
        let d = f16_to_f32(&blk[0..2]);
        let dmin = f16_to_f32(&blk[2..4]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in 0..4 {
            let ql = &blk[48 + j * 32..48 + (j + 1) * 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let (s1, s2) = dot_pair_q5(
                ql,
                qh,
                u1,
                u2,
                &qa.qs[sb * 32..(sb + 1) * 32],
                &qa.qs[(sb + 1) * 32..(sb + 2) * 32],
            );
            sum += d * (sc1 as f32) * qa.ds[sb] * (s1 as f32) - dmin * (m1 as f32) * qa.sums[sb];
            sb += 1;
            sum += d * (sc2 as f32) * qa.ds[sb] * (s2 as f32) - dmin * (m2 as f32) * qa.sums[sb];
            sb += 1;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    sum
}

#[inline]
fn dot_q6k_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    let mut sb = 0usize;
    for blk in raw.as_chunks::<210>().0 {
        let d = f16_to_f32(&blk[208..210]);
        for n in 0..2 {
            let ql = &blk[n * 64..(n + 1) * 64];
            let qh = &blk[128 + n * 32..128 + (n + 1) * 32];
            let sc = &blk[192 + n * 8..192 + (n + 1) * 8];
            let s = dot_quads_q6(ql, qh, &qa.qs[sb * 32..sb * 32 + 128]);
            sum += d
                * qa.ds[sb]
                * (sc[0] as i8 as f32 * s[0] as f32 + sc[1] as i8 as f32 * s[1] as f32);
            sb += 1;
            sum += d
                * qa.ds[sb]
                * (sc[2] as i8 as f32 * s[2] as f32 + sc[3] as i8 as f32 * s[3] as f32);
            sb += 1;
            sum += d
                * qa.ds[sb]
                * (sc[4] as i8 as f32 * s[4] as f32 + sc[5] as i8 as f32 * s[5] as f32);
            sb += 1;
            sum += d
                * qa.ds[sb]
                * (sc[6] as i8 as f32 * s[6] as f32 + sc[7] as i8 as f32 * s[7] as f32);
            sb += 1;
        }
    }
    sum
}

#[inline]
fn dot_q8_0_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    for (sb, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
        let d = f16_to_f32(&blk[0..2]);
        // SAFETY: every Q8_0 block is 34 bytes, so `blk[2..34]` is 32 initialized bytes
        // reinterpreted as i8 (all bit patterns are valid i8 values). No copy is made.
        let w: &[i8] = unsafe { core::slice::from_raw_parts(blk.as_ptr().add(2) as *const i8, 32) };
        let s = dot_i8_i8_32(w, &qa.qs[sb * 32..(sb + 1) * 32]);
        sum += d * qa.ds[sb] * (s as f32);
    }
    sum
}

#[inline]
fn dot_q4_0_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    for (sb, blk) in raw.as_chunks::<18>().0.iter().enumerate() {
        let d = f16_to_f32(&blk[0..2]);
        let s = dot_q4_0_32(&blk[2..18], &qa.qs[sb * 32..(sb + 1) * 32]);
        sum += d * qa.ds[sb] * (s as f32);
    }
    sum
}

/// Matrix-vector multiply: `out[r] = dot(W[r], x)` directly from raw quantized GGUF bytes.
///
/// Fail-closed on inconsistent lengths: rows are only computed when `raw` actually
/// backs them, `out` can hold them and `x` covers the full row width `k`; the rest
/// of `out` is zeroed. This keeps a corrupted tensor descriptor from panicking with
/// an out-of-bounds slice while the GGUF parser's own bounds checks stay the primary
/// defence.
pub fn matvec_quant(
    ty: GgmlType,
    raw: &[u8],
    k: usize,
    n: usize,
    x: &[f32],
    qa: &mut QuantAct,
    out: &mut [f32],
) {
    let rows = n.min(out.len());
    let Some(row_b) = ty.row_bytes(k) else {
        out[..rows].fill(0.0);
        return;
    };
    if row_b == 0 || x.len() < k {
        out[..rows].fill(0.0);
        return;
    }
    let n = rows.min(raw.len() / row_b);
    match ty {
        GgmlType::Q4K => {
            qa.quantize(x);
            for r in 0..n {
                out[r] = dot_q4k_row(&raw[r * row_b..(r + 1) * row_b], qa);
            }
        }
        GgmlType::Q5K => {
            qa.quantize(x);
            for r in 0..n {
                out[r] = dot_q5k_row(&raw[r * row_b..(r + 1) * row_b], qa);
            }
        }
        GgmlType::Q6K => {
            qa.quantize(x);
            for r in 0..n {
                out[r] = dot_q6k_row(&raw[r * row_b..(r + 1) * row_b], qa);
            }
        }
        GgmlType::Q8_0 => {
            qa.quantize(x);
            for r in 0..n {
                out[r] = dot_q8_0_row(&raw[r * row_b..(r + 1) * row_b], qa);
            }
        }
        GgmlType::Q4_0 => {
            qa.quantize(x);
            for r in 0..n {
                out[r] = dot_q4_0_row(&raw[r * row_b..(r + 1) * row_b], qa);
            }
        }
        GgmlType::F32 => {
            for r in 0..n {
                let rr = &raw[r * row_b..(r + 1) * row_b];
                let mut acc = 0.0f32;
                for (i, &xv) in x[..k].iter().enumerate() {
                    acc += f32::from_bits(rd_u32(rr, i * 4)) * xv;
                }
                out[r] = acc;
            }
        }
        _ => {
            let mut tmp = vec![0.0f32; k];
            for r in 0..n {
                dequant_row_into(ty, &raw[r * row_b..(r + 1) * row_b], &mut tmp);
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += tmp[i] * x[i];
                }
                out[r] = acc;
            }
        }
    }
    out[n..rows].fill(0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            v.push((s >> 33) as u8);
        }
        v
    }

    fn lcg_i8(n: usize, seed: u64) -> Vec<i8> {
        lcg_bytes(n, seed).into_iter().map(|b| b as i8).collect()
    }

    fn lcg_f32(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32) / 16777216.0) - 0.5
            })
            .collect()
    }

    /// Overwrite the f16 scale fields of each block with a small finite value so the
    /// randomized payload cannot produce NaN/Inf scales.
    fn patch_scales(ty: GgmlType, raw: &mut [u8]) {
        let (ts, offs): (usize, &[usize]) = match ty {
            GgmlType::Q4K => (144, &[0, 2]),
            GgmlType::Q5K => (176, &[0, 2]),
            GgmlType::Q6K => (210, &[208]),
            GgmlType::Q8_0 => (34, &[0]),
            GgmlType::Q4_0 => (18, &[0]),
            _ => return,
        };
        let h = f32_to_f16_bits(0.02).to_le_bytes();
        for blk in raw.chunks_mut(ts) {
            for &o in offs {
                blk[o..o + 2].copy_from_slice(&h);
            }
        }
    }

    // --- fused sub-block dot helpers vs a straightforward reference -----------

    #[test]
    fn dot_pair_q4_matches_reference_for_all_nibbles() {
        let mut q = vec![0u8; 32];
        for (i, qb) in q.iter_mut().enumerate() {
            *qb = ((i * 7 + 3) & 0x0f) as u8 | (((15 - (i % 16)) & 0x0f) as u8) << 4;
        }
        let xl = lcg_i8(32, 0xA1);
        let xh = lcg_i8(32, 0xB2);
        let (lo, hi) = dot_pair_q4(&q, &xl, &xh);
        let mut rlo = 0i32;
        let mut rhi = 0i32;
        for l in 0..32 {
            rlo += (q[l] & 0x0f) as i32 * xl[l] as i32;
            rhi += (q[l] >> 4) as i32 * xh[l] as i32;
        }
        assert_eq!((lo, hi), (rlo, rhi));
    }

    #[test]
    fn dot_pair_q5_matches_reference_for_all_high_bit_masks() {
        let ql = lcg_bytes(32, 0xC3);
        let qh = lcg_bytes(32, 0xD4);
        let xl = lcg_i8(32, 0xE5);
        let xh = lcg_i8(32, 0xF6);
        for shift in 0..4u32 {
            let u1 = 1u8 << (2 * shift);
            let u2 = 2u8 << (2 * shift);
            let (lo, hi) = dot_pair_q5(&ql, &qh, u1, u2, &xl, &xh);
            let mut rlo = 0i32;
            let mut rhi = 0i32;
            for l in 0..32 {
                rlo += ((ql[l] & 0x0f) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 })
                    * xl[l] as i32;
                rhi += ((ql[l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 })
                    * xh[l] as i32;
            }
            assert_eq!((lo, hi), (rlo, rhi), "shift={shift}");
        }
    }

    #[test]
    fn dot_quads_q6_matches_reference() {
        let ql = lcg_bytes(64, 0x11);
        let qh = lcg_bytes(32, 0x22);
        let x = lcg_i8(128, 0x33);
        let got = dot_quads_q6(&ql, &qh, &x);
        let mut want = [0i32; 8];
        for l in 0..32 {
            let h = if l < 16 { 0 } else { 1 };
            let q1 = ((ql[l] & 0x0f) as i32 | ((qh[l] & 3) as i32) << 4) - 32;
            let q2 = ((ql[l + 32] & 0x0f) as i32 | (((qh[l] >> 2) & 3) as i32) << 4) - 32;
            let q3 = ((ql[l] >> 4) as i32 | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
            let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] >> 6) & 3) as i32) << 4) - 32;
            want[h] += q1 * x[l] as i32;
            want[2 + h] += q2 * x[32 + l] as i32;
            want[4 + h] += q3 * x[64 + l] as i32;
            want[6 + h] += q4 * x[96 + l] as i32;
        }
        assert_eq!(got, want);
    }

    #[test]
    fn dot_q4_0_32_and_q8_0_reference() {
        let q16 = lcg_bytes(16, 0x44);
        let x = lcg_i8(32, 0x55);
        let mut want = 0i32;
        for j in 0..16 {
            want += ((q16[j] & 0x0f) as i32 - 8) * x[j] as i32;
            want += ((q16[j] >> 4) as i32 - 8) * x[j + 16] as i32;
        }
        assert_eq!(dot_q4_0_32(&q16, &x), want);

        let a = lcg_i8(32, 0x66);
        let b = lcg_i8(32, 0x77);
        let mut want32 = 0i32;
        for i in 0..32 {
            want32 += a[i] as i32 * b[i] as i32;
        }
        assert_eq!(dot_i8_i8_32(&a, &b), want32);
    }

    // --- dequantization references -------------------------------------------

    #[test]
    fn dequant_q8_0_q4_0_exact_reference() {
        // Q8_0: d = 0.5, q[i] = i - 16
        let mut raw = vec![0u8; 34];
        raw[0..2].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
        for i in 0..32 {
            raw[2 + i] = ((i as i32 - 16) as i8) as u8;
        }
        let mut out = vec![0.0f32; 32];
        dequant_row_into(GgmlType::Q8_0, &raw, &mut out);
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, (i as f32 - 16.0) * 0.5, "q8_0 i={i}");
        }

        // Q4_0: d = 1.0, low nibble j -> j-8, high nibble j -> 15-j-8
        let mut raw4 = vec![0u8; 18];
        raw4[0..2].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        for j in 0..16 {
            raw4[2 + j] = (j as u8 & 0x0f) | (((15 - j) as u8 & 0x0f) << 4);
        }
        dequant_row_into(GgmlType::Q4_0, &raw4, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], j as f32 - 8.0, "q4_0 lo j={j}");
            assert_eq!(out[j + 16], (15 - j) as f32 - 8.0, "q4_0 hi j={j}");
        }
    }

    #[test]
    fn dequant_q6k_all_minus_32_with_unit_scale() {
        // ql = 0, qh = 0, sc = 1 -> every value = -32 * d (d = 0.25).
        let mut raw = vec![0u8; 210];
        raw[208..210].copy_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
        for b in raw.iter_mut().take(208).skip(192) {
            *b = 1;
        }
        let mut out = vec![0.0f32; 256];
        dequant_row_into(GgmlType::Q6K, &raw, &mut out);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, -8.0, "q6k i={i}");
        }
    }

    #[test]
    fn dequant_q4k_zero_quants_with_zero_scales_is_zero() {
        let mut raw = vec![0u8; 144];
        raw[0..2].copy_from_slice(&f32_to_f16_bits(0.1).to_le_bytes());
        raw[2..4].copy_from_slice(&f32_to_f16_bits(0.1).to_le_bytes());
        // scales/min bytes all zero -> d1 = dm1 = 0
        let mut out = vec![9.0f32; 256];
        dequant_row_into(GgmlType::Q4K, &raw, &mut out);
        assert!(out.iter().all(|v| *v == 0.0));
    }

    // --- row alignment contract ----------------------------------------------

    #[test]
    fn row_bytes_rejects_unaligned_k_and_accepts_aligned() {
        assert!(GgmlType::Q4K.row_bytes(255).is_none());
        assert!(GgmlType::Q4K.row_bytes(100).is_none());
        assert_eq!(GgmlType::Q4K.row_bytes(256), Some(144));
        assert_eq!(GgmlType::Q4K.row_bytes(768), Some(3 * 144));
        assert!(GgmlType::Q8_0.row_bytes(33).is_none());
        assert_eq!(GgmlType::Q8_0.row_bytes(96), Some(3 * 34));
    }

    // --- fused matvec vs dequant + naive f32 dot ------------------------------

    #[test]
    fn matvec_quant_matches_dequant_dot_for_hot_types() {
        let cases = [
            (GgmlType::Q4K, 256usize),
            (GgmlType::Q5K, 256),
            (GgmlType::Q6K, 256),
            (GgmlType::Q8_0, 32),
            (GgmlType::Q4_0, 32),
        ];
        for (ty, bs) in cases {
            for blocks in [1usize, 3] {
                let k = bs * blocks;
                let n = 3; // odd row count
                let row_b = ty.row_bytes(k).unwrap();
                let mut raw = lcg_bytes(row_b * n, 0x5EED ^ ty.id() as u64);
                patch_scales(ty, &mut raw);
                let x = lcg_f32(k, 0xC0FFEE ^ ty.id() as u64);
                let mut qa = QuantAct::new(k);
                let mut out = vec![0.0f32; n];
                matvec_quant(ty, &raw, k, n, &x, &mut qa, &mut out);
                for r in 0..n {
                    let mut deq = vec![0.0f32; k];
                    dequant_row_into(ty, &raw[r * row_b..(r + 1) * row_b], &mut deq);
                    let expect: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
                    // The activation is Q8_0-quantized once per matvec (<= 0.5/127 per
                    // element), so the error is bounded by ~0.4% of the L1 dot norm.
                    let l1: f32 = deq.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                    assert!(
                        (out[r] - expect).abs() <= 0.01 * l1 + 1e-3,
                        "ty={ty:?} blocks={blocks} r={r}: got {} expect {} (l1={})",
                        out[r],
                        expect,
                        l1
                    );
                }
            }
        }
    }

    #[test]
    fn quant_act_keeps_bit_exact_block_amax_and_sums() {
        let x = lcg_f32(96, 0x99);
        let mut qa = QuantAct::new(96);
        qa.quantize(&x);
        for b in 0..3 {
            let xb = &x[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            let mut sum = 0.0f32;
            for &v in xb {
                if v.abs() > amax {
                    amax = v.abs();
                }
                sum += v;
            }
            assert_eq!(qa.sums[b], sum, "sum b={b}");
            // ds = amax / 127.0, so ds * 127 must round-trip to amax.
            assert_eq!(qa.ds[b] * 127.0, amax, "amax b={b}");
            for i in 0..32 {
                let q = qa.qs[b * 32 + i] as i32;
                assert!((-127..=127).contains(&q), "q out of range b={b} i={i}");
            }
        }
    }

    #[test]
    fn quant_act_zero_block_produces_zero_quants() {
        let x = vec![0.0f32; 32];
        let mut qa = QuantAct::new(32);
        qa.quantize(&x);
        assert_eq!(qa.ds[0], 0.0);
        assert!(qa.qs[..32].iter().all(|q| *q == 0));
    }
}
