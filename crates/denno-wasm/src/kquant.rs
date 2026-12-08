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
        if n % bs != 0 {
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
pub fn dequant_row_into(ty: GgmlType, raw: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            for i in 0..n {
                out[i] = f32::from_bits(rd_u32(raw, i * 4));
            }
        }
        GgmlType::F16 => {
            for i in 0..n {
                out[i] = f16_to_f32(&raw[i * 2..i * 2 + 2]);
            }
        }
        GgmlType::Bf16 => {
            for i in 0..n {
                out[i] = bf16_to_f32(&raw[i * 2..i * 2 + 2]);
            }
        }
        _ => {
            let bs = ty.blck_size();
            let ts = ty.type_size();
            for (bi, blk) in raw.chunks_exact(ts).enumerate() {
                dequant_block(ty, blk, &mut out[bi * bs..(bi + 1) * bs]);
            }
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
                    for l in 0..16 {
                        y[yi] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                        yi += 1;
                    }
                    let sc = x[is];
                    is += 1;
                    let (dl, ml) = (d * (sc & 0x0f) as f32, dmin * (sc >> 4) as f32);
                    for l in 0..16 {
                        y[yi] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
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
                for l in 0..32 {
                    y[yi] = d1 * (q[l] & 0x0f) as f32 - dm1;
                    yi += 1;
                }
                for l in 0..32 {
                    y[yi] = d2 * (q[l] >> 4) as f32 - dm2;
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
                    let q1 = ((ql[l] & 0x0f) as i32 | (((qh[l] >> 0) & 3) as i32) << 4) - 32;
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
            let mut amax = 0.0f32;
            let mut sum = 0.0f32;
            for &v in xb {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_i8_i8_16(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    assert!(a.len() >= 16 && b.len() >= 16);
    // SAFETY: `a` and `b` have at least 16 initialized `i8` bytes (checked above),
    // and `v128_load` performs an unaligned 16-byte SIMD128 load on wasm32.
    unsafe {
        let va = v128_load(a.as_ptr() as *const v128);
        let vb = v128_load(b.as_ptr() as *const v128);
        let a_lo = i16x8_extend_low_i8x16(va);
        let a_hi = i16x8_extend_high_i8x16(va);
        let b_lo = i16x8_extend_low_i8x16(vb);
        let b_hi = i16x8_extend_high_i8x16(vb);
        let p = i32x4_add(i32x4_dot_i16x8(a_lo, b_lo), i32x4_dot_i16x8(a_hi, b_hi));
        i32x4_extract_lane::<0>(p)
            + i32x4_extract_lane::<1>(p)
            + i32x4_extract_lane::<2>(p)
            + i32x4_extract_lane::<3>(p)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_i8_i8_16(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..16 {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_u8_i8_32(u: &[u8], x: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    assert!(u.len() >= 32 && x.len() >= 32);
    // SAFETY: `u` and `x` have at least 32 initialized bytes (checked above),
    // so both offset-0 and offset-16 unaligned `v128_load` calls stay in bounds.
    unsafe {
        let u0 = v128_load(u.as_ptr() as *const v128);
        let x0 = v128_load(x.as_ptr() as *const v128);
        let u1 = v128_load(u.as_ptr().add(16) as *const v128);
        let x1 = v128_load(x.as_ptr().add(16) as *const v128);
        let p0 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(u0), i16x8_extend_low_i8x16(x0));
        let p1 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(u0), i16x8_extend_high_i8x16(x0));
        let p2 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(u1), i16x8_extend_low_i8x16(x1));
        let p3 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(u1), i16x8_extend_high_i8x16(x1));
        let p = i32x4_add(i32x4_add(p0, p1), i32x4_add(p2, p3));
        i32x4_extract_lane::<0>(p)
            + i32x4_extract_lane::<1>(p)
            + i32x4_extract_lane::<2>(p)
            + i32x4_extract_lane::<3>(p)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn dot_u8_i8_32(u: &[u8], x: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..32 {
        s += u[i] as i32 * x[i] as i32;
    }
    s
}

#[inline]
fn dot_q4k_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    let mut qlo = [0u8; 32];
    let mut qhi = [0u8; 32];
    let mut sb = 0usize;
    for blk in raw.chunks_exact(144) {
        let d = f16_to_f32(&blk[0..2]);
        let dmin = f16_to_f32(&blk[2..4]);
        let scales = &blk[4..16];
        let mut is = 0usize;
        for j in 0..4 {
            let q = &blk[16 + j * 32..16 + (j + 1) * 32];
            for l in 0..32 {
                qlo[l] = q[l] & 0x0f;
                qhi[l] = q[l] >> 4;
            }
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let s1 = dot_u8_i8_32(&qlo, &qa.qs[sb * 32..(sb + 1) * 32]);
            sum += d * (sc1 as f32) * qa.ds[sb] * (s1 as f32) - dmin * (m1 as f32) * qa.sums[sb];
            sb += 1;
            let s2 = dot_u8_i8_32(&qhi, &qa.qs[sb * 32..(sb + 1) * 32]);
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
    let mut qlo = [0u8; 32];
    let mut qhi = [0u8; 32];
    let mut sb = 0usize;
    for blk in raw.chunks_exact(176) {
        let d = f16_to_f32(&blk[0..2]);
        let dmin = f16_to_f32(&blk[2..4]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in 0..4 {
            let ql = &blk[48 + j * 32..48 + (j + 1) * 32];
            for l in 0..32 {
                qlo[l] = (ql[l] & 0x0f) | if qh[l] & u1 != 0 { 16 } else { 0 };
                qhi[l] = (ql[l] >> 4) | if qh[l] & u2 != 0 { 16 } else { 0 };
            }
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let s1 = dot_u8_i8_32(&qlo, &qa.qs[sb * 32..(sb + 1) * 32]);
            sum += d * (sc1 as f32) * qa.ds[sb] * (s1 as f32) - dmin * (m1 as f32) * qa.sums[sb];
            sb += 1;
            let s2 = dot_u8_i8_32(&qhi, &qa.qs[sb * 32..(sb + 1) * 32]);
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
    let mut q1 = [0i8; 32];
    let mut q2 = [0i8; 32];
    let mut q3 = [0i8; 32];
    let mut q4 = [0i8; 32];
    let mut sb = 0usize;
    for blk in raw.chunks_exact(210) {
        let d = f16_to_f32(&blk[208..210]);
        for n in 0..2 {
            let ql = &blk[n * 64..(n + 1) * 64];
            let qh = &blk[128 + n * 32..128 + (n + 1) * 32];
            let sc = &blk[192 + n * 8..192 + (n + 1) * 8];
            for l in 0..32 {
                q1[l] = (((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as i8;
                q2[l] = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as i8;
                q3[l] = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as i8;
                q4[l] = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as i8;
            }
            let x0 = &qa.qs[sb * 32..(sb + 1) * 32];
            let s0a = dot_i8_i8_16(&q1[0..16], &x0[0..16]);
            let s0b = dot_i8_i8_16(&q1[16..32], &x0[16..32]);
            sum += d
                * qa.ds[sb]
                * (sc[0] as i8 as f32 * s0a as f32 + sc[1] as i8 as f32 * s0b as f32);
            sb += 1;

            let x1 = &qa.qs[sb * 32..(sb + 1) * 32];
            let s1a = dot_i8_i8_16(&q2[0..16], &x1[0..16]);
            let s1b = dot_i8_i8_16(&q2[16..32], &x1[16..32]);
            sum += d
                * qa.ds[sb]
                * (sc[2] as i8 as f32 * s1a as f32 + sc[3] as i8 as f32 * s1b as f32);
            sb += 1;

            let x2 = &qa.qs[sb * 32..(sb + 1) * 32];
            let s2a = dot_i8_i8_16(&q3[0..16], &x2[0..16]);
            let s2b = dot_i8_i8_16(&q3[16..32], &x2[16..32]);
            sum += d
                * qa.ds[sb]
                * (sc[4] as i8 as f32 * s2a as f32 + sc[5] as i8 as f32 * s2b as f32);
            sb += 1;

            let x3 = &qa.qs[sb * 32..(sb + 1) * 32];
            let s3a = dot_i8_i8_16(&q4[0..16], &x3[0..16]);
            let s3b = dot_i8_i8_16(&q4[16..32], &x3[16..32]);
            sum += d
                * qa.ds[sb]
                * (sc[6] as i8 as f32 * s3a as f32 + sc[7] as i8 as f32 * s3b as f32);
            sb += 1;
        }
    }
    sum
}

#[inline]
fn dot_q8_0_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    let mut w = [0i8; 32];
    for (sb, blk) in raw.chunks_exact(34).enumerate() {
        let d = f16_to_f32(&blk[0..2]);
        for i in 0..32 {
            w[i] = blk[2 + i] as i8;
        }
        let xb = &qa.qs[sb * 32..(sb + 1) * 32];
        let s = dot_i8_i8_16(&w[0..16], &xb[0..16]) + dot_i8_i8_16(&w[16..32], &xb[16..32]);
        sum += d * qa.ds[sb] * (s as f32);
    }
    sum
}

#[inline]
fn dot_q4_0_row(raw: &[u8], qa: &QuantAct) -> f32 {
    let mut sum = 0.0f32;
    let mut w = [0i8; 32];
    for (sb, blk) in raw.chunks_exact(18).enumerate() {
        let d = f16_to_f32(&blk[0..2]);
        for j in 0..16 {
            w[j] = ((blk[2 + j] & 0x0f) as i32 - 8) as i8;
            w[j + 16] = ((blk[2 + j] >> 4) as i32 - 8) as i8;
        }
        let xb = &qa.qs[sb * 32..(sb + 1) * 32];
        let s = dot_i8_i8_16(&w[0..16], &xb[0..16]) + dot_i8_i8_16(&w[16..32], &xb[16..32]);
        sum += d * qa.ds[sb] * (s as f32);
    }
    sum
}

/// Matrix-vector multiply: `out[r] = dot(W[r], x)` directly from raw quantized GGUF bytes.
pub fn matvec_quant(
    ty: GgmlType,
    raw: &[u8],
    k: usize,
    n: usize,
    x: &[f32],
    qa: &mut QuantAct,
    out: &mut [f32],
) {
    let row_b = ty.row_bytes(k).expect("valid row_bytes");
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
                for i in 0..k {
                    acc += f32::from_bits(rd_u32(rr, i * 4)) * x[i];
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
}
