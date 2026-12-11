//! Zero-copy in-memory GGUF v2/v3 parser for WebAssembly.
//! All reads are strictly bounds-checked (fail-closed) with zero unsafe code.

use std::collections::HashMap;

use crate::kquant::GgmlType;

#[derive(Debug, Clone)]
pub enum GgufVal {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    U32Array(Vec<u32>),
    F32Array(Vec<f32>),
    SkippedArray(usize),
}

impl GgufVal {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufVal::U8(v) => Some(v as u64),
            GgufVal::U16(v) => Some(v as u64),
            GgufVal::U32(v) => Some(v as u64),
            GgufVal::U64(v) => Some(v),
            GgufVal::I32(v) if v >= 0 => Some(v as u64),
            GgufVal::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufVal::F32(v) => Some(v),
            GgufVal::F64(v) => Some(v as f32),
            GgufVal::U32(v) => Some(v as f32),
            GgufVal::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug)]
pub struct GgufIndex {
    pub kv: HashMap<String, GgufVal>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "gguf: offset overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "gguf: unexpected EOF at {} (need {} bytes, len {})",
                self.pos,
                n,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        let _ = self.take(n)?;
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.take(1)?[0] as i8)
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn i16(&mut self) -> Result<i16, String> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn i64(&mut self) -> Result<i64, String> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String, String> {
        let n_u64 = self.u64()?;
        if n_u64 > 64 * 1024 * 1024 {
            return Err(format!("gguf: string too long ({n_u64})"));
        }
        let b = self.take(n_u64 as usize)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn skip_string(&mut self) -> Result<(), String> {
        let n_u64 = self.u64()?;
        if n_u64 > 64 * 1024 * 1024 {
            return Err(format!("gguf: string too long ({n_u64})"));
        }
        self.skip(n_u64 as usize)
    }

    fn read_val(&mut self, key: &str, vtype: u32, depth: usize) -> Result<GgufVal, String> {
        if depth > 8 {
            return Err("gguf: nested array depth exceeded".to_string());
        }
        Ok(match vtype {
            0 => GgufVal::U8(self.u8()?),
            1 => GgufVal::I8(self.i8()?),
            2 => GgufVal::U16(self.u16()?),
            3 => GgufVal::I16(self.i16()?),
            4 => GgufVal::U32(self.u32()?),
            5 => GgufVal::I32(self.i32()?),
            6 => GgufVal::F32(self.f32()?),
            7 => GgufVal::Bool(self.u8()? != 0),
            8 => GgufVal::Str(self.string()?),
            10 => GgufVal::U64(self.u64()?),
            11 => GgufVal::I64(self.i64()?),
            12 => GgufVal::F64(self.f64()?),
            9 => {
                let et = self.u32()?;
                // 2026-12-10 (task 5379): validate the element type *before*
                // reading the count. Previously an unknown element type (e.g.
                // 13 / u32::MAX) with a declared count of 0 was silently
                // accepted, because the element loop never ran. The engine
                // rejects this even at count 0 (task 2437); match that
                // fail-closed behaviour. Known gguf type ids are 0..=12 (9 is a
                // nested array, handled by the recursive branch below).
                if et > 12 {
                    return Err(format!(
                        "gguf: unknown array element type {et} for key {key}"
                    ));
                }
                // 2026-12-11 (task 5539): GGUF の配列はネスト不可 (engine の
                // `is_scalar_value_ty` も 9 を拒否する)。旧実装は再帰で
                // `array<array<...>>` を深さ 8 まで受理し、要素数 0 なら 1 度も
                // 再帰せず黙って通していた。要素数に関係なく先に拒否する。
                if et == 9 {
                    return Err(format!("gguf: nested array element type for key {key}"));
                }
                let ln_u64 = self.u64()?;
                if ln_u64 > 4_000_000 {
                    return Err(format!("gguf: array too long ({ln_u64}) for key {key}"));
                }
                let ln = ln_u64 as usize;
                let keep_str = key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges";
                let keep_i32 = key == "tokenizer.ggml.token_type";
                let keep_small = ln <= 64;

                if et == 8 {
                    if keep_str || keep_small {
                        // Do not pre-reserve `ln` slots (up to 4M `String`s): a
                        // truncated file would otherwise trigger a ~100 MB
                        // allocation before the first element read fails.
                        let mut v = Vec::with_capacity(ln.min(1024));
                        for _ in 0..ln {
                            v.push(self.string()?);
                        }
                        GgufVal::StrArray(v)
                    } else {
                        for _ in 0..ln {
                            self.skip_string()?;
                        }
                        GgufVal::SkippedArray(ln)
                    }
                } else if et == 5 && (keep_i32 || keep_small) {
                    let mut v = Vec::with_capacity(ln.min(1024));
                    for _ in 0..ln {
                        v.push(self.i32()?);
                    }
                    GgufVal::I32Array(v)
                } else if et == 4 && keep_small {
                    let mut v = Vec::with_capacity(ln.min(1024));
                    for _ in 0..ln {
                        v.push(self.u32()?);
                    }
                    GgufVal::U32Array(v)
                } else if et == 6 && keep_small {
                    let mut v = Vec::with_capacity(ln.min(1024));
                    for _ in 0..ln {
                        v.push(self.f32()?);
                    }
                    GgufVal::F32Array(v)
                } else {
                    let elem_bytes = match et {
                        0 | 1 | 7 => Some(1usize),
                        2 | 3 => Some(2usize),
                        4..=6 => Some(4usize),
                        10..=12 => Some(8usize),
                        _ => None,
                    };
                    if let Some(eb) = elem_bytes {
                        let total = ln
                            .checked_mul(eb)
                            .ok_or_else(|| "gguf: array byte length overflow".to_string())?;
                        self.skip(total)?;
                    } else {
                        for _ in 0..ln {
                            let _ = self.read_val(key, et, depth + 1)?;
                        }
                    }
                    GgufVal::SkippedArray(ln)
                }
            }
            _ => return Err(format!("gguf: unknown value type {vtype} for key {key}")),
        })
    }
}

impl GgufIndex {
    /// Parse only the GGUF header — magic, version, the metadata KV table, the
    /// tensor descriptor table and the aligned `data_offset` — from a prefix that
    /// may be **shorter than the tensor bodies**.
    ///
    /// This backs the browser header-only WebGPU load (`denno_init_gpu_slim`):
    /// only the first `header_len` bytes of a checkpoint are staged in WASM linear
    /// memory, while the quantized tensor bodies are streamed straight from the
    /// OPFS file into VRAM. Every header read is still strictly bounds-checked;
    /// tensor descriptor arithmetic (`dims`, `byte_len`, `byte_offset`) is fully
    /// validated for overflow, duplicates and overlap, but a tensor whose body
    /// lies beyond `buf` is *not* an error here — the caller resolves it via the
    /// returned offsets. The header itself (up to `data_offset`) must be present.
    pub fn parse_header_only(buf: &[u8]) -> Result<Self, String> {
        Self::parse_inner(buf, false)
    }

    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        Self::parse_inner(buf, true)
    }

    fn parse_inner(buf: &[u8], require_body: bool) -> Result<Self, String> {
        let mut c = Cursor::new(buf);
        let magic = c.take(4)?;
        if magic != b"GGUF" {
            return Err("gguf: invalid magic (expected GGUF)".to_string());
        }
        let ver = c.u32()?;
        if ver != 2 && ver != 3 {
            return Err(format!("gguf: unsupported version {ver}"));
        }
        let n_tensors_u64 = c.u64()?;
        let n_kv_u64 = c.u64()?;
        if n_tensors_u64 > 100_000 || n_kv_u64 > 100_000 {
            return Err(format!(
                "gguf: excessive header counts (tensors={n_tensors_u64}, kv={n_kv_u64})"
            ));
        }

        // Counts are already capped at 100k, but a tiny truncated file can still
        // declare them, so only pre-reserve a small prefix and let the containers
        // grow with the data actually present.
        let mut kv = HashMap::with_capacity((n_kv_u64 as usize).min(1024));
        for _ in 0..n_kv_u64 {
            let key = c.string()?;
            let vtype = c.u32()?;
            let val = c.read_val(&key, vtype, 0)?;
            kv.insert(key, val);
        }

        let mut raw_tensors = Vec::with_capacity((n_tensors_u64 as usize).min(1024));
        for _ in 0..n_tensors_u64 {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            if nd == 0 || nd > 4 {
                return Err(format!("gguf: invalid tensor ndims {nd} for {name}"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let ty_id = c.u32()?;
            let ty = GgmlType::from_id(ty_id)
                .ok_or_else(|| format!("gguf: unsupported ggml dtype id {ty_id} on {name}"))?;
            let rel_off = c.u64()?;
            raw_tensors.push((name, dims, ty, rel_off));
        }

        // 2026-12-10 (task 5254): `general.alignment` は u64。`as usize` で先に
        // 切り捨てると、32-bit (wasm32) では 2^32+32 が 32 になり「2 の冪か」
        // 「上限以下か」の検査を素通りする。u64 のまま検査してから変換する。
        let alignment_u64 = kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        if alignment_u64 == 0 || !alignment_u64.is_power_of_two() || alignment_u64 > (1 << 30) {
            return Err(format!("gguf: invalid alignment {alignment_u64}"));
        }
        let alignment = alignment_u64 as usize;
        let data_offset = c
            .pos
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| "gguf: data offset overflow".to_string())?;
        if data_offset > buf.len() {
            return Err(format!(
                "gguf: data_offset {data_offset} exceeds file len {}",
                buf.len()
            ));
        }

        // 2026-12-10 (task 5254): テンソル名の重複は破損 (エンジン側と同じ規則)。
        // 従来は `HashMap::insert` が後勝ちで黙って上書きしていた。
        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        // 2026-12-10 (task 5254): テンソル範囲の重なり検査用 (start, end, name)。
        let mut spans: Vec<(usize, usize, String)> = Vec::with_capacity(raw_tensors.len());
        for (name, dims, ty, rel_off) in raw_tensors {
            if tensors.contains_key(&name) {
                return Err(format!("gguf: duplicate tensor name {name}"));
            }
            // 2026-12-10 (task 5254): 0 次元は GGUF 仕様で不正。従来は
            // row_bytes(0) == 0 となって byte_len 0 のテンソルを受理していた。
            if dims.contains(&0) {
                return Err(format!("gguf: zero tensor dim on {name}"));
            }
            // 2026-12-10 (task 5254): dims / offset は u64。wasm32 では `as usize` が
            // 黙って切り捨て、巨大次元が小さな行長に化けて範囲検査をすり抜ける。
            // 収まらない値は破損として落とす (64-bit では常に成功し挙動は変わらない)。
            let ne0 = usize::try_from(dims[0])
                .map_err(|_| format!("gguf: dim {} exceeds usize on {name}", dims[0]))?;
            let row_b = ty
                .row_bytes(ne0)
                .ok_or_else(|| format!("gguf: invalid row dims {ne0} for {ty:?} on {name}"))?;
            let mut n_rows: usize = 1;
            for &d in &dims[1..] {
                let du = usize::try_from(d)
                    .map_err(|_| format!("gguf: dim {d} exceeds usize on {name}"))?;
                n_rows = n_rows
                    .checked_mul(du)
                    .ok_or_else(|| format!("gguf: row count overflow on {name}"))?;
            }
            let byte_len = n_rows
                .checked_mul(row_b)
                .ok_or_else(|| format!("gguf: byte length overflow on {name}"))?;
            let rel = usize::try_from(rel_off)
                .map_err(|_| format!("gguf: tensor offset {rel_off} exceeds usize on {name}"))?;
            let byte_offset = data_offset
                .checked_add(rel)
                .ok_or_else(|| format!("gguf: tensor offset overflow on {name}"))?;
            let end = byte_offset
                .checked_add(byte_len)
                .ok_or_else(|| format!("gguf: tensor end overflow on {name}"))?;
            if require_body && end > buf.len() {
                return Err(format!(
                    "gguf: tensor {name} [{byte_offset}..{end}] exceeds file len {}",
                    buf.len()
                ));
            }
            spans.push((byte_offset, end, name.clone()));
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ty,
                    byte_offset,
                    byte_len,
                },
            );
        }

        // 2026-12-10 (task 5254): 範囲が重なるテンソル表は破損 (offset の取り違え・
        // 切り詰め)。重なったまま受理すると、あるテンソルを読むつもりで別の
        // テンソルのバイト列を読む (silent corruption) ことになる。
        spans.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        for w in spans.windows(2) {
            let (ea, na) = (w[0].1, &w[0].2);
            let (sb, nb) = (w[1].0, &w[1].2);
            if sb < ea {
                return Err(format!(
                    "gguf: tensors overlap: {na} [..{ea}) and {nb} [{sb}..)"
                ));
            }
        }

        Ok(Self {
            kv,
            tensors,
            data_offset,
        })
    }

    pub fn get_u64(&self, k: &str) -> Option<u64> {
        self.kv.get(k).and_then(|v| v.as_u64())
    }

    pub fn get_f32(&self, k: &str) -> Option<f32> {
        self.kv.get(k).and_then(|v| v.as_f32())
    }

    pub fn get_str(&self, k: &str) -> Option<&str> {
        self.kv.get(k).and_then(|v| v.as_str())
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("gguf: missing tensor {name}"))
    }
}

#[cfg(test)]
mod tests {
    //! Task 5559: adversarial / corrupted GGUF header coverage. Every malformed
    //! input must fail closed with a descriptive error and never panic. The
    //! nested-array case (element type 9) matches the JS `scanGgufHeaderPrefix`
    //! fail-closed rule so the browser prefix sizing and this parser agree.
    use super::*;

    struct Builder {
        b: Vec<u8>,
    }

    impl Builder {
        fn new(n_tensors: u64, n_kv: u64) -> Self {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            Self::u32_into(&mut b, 3);
            Self::u64_into(&mut b, n_tensors);
            Self::u64_into(&mut b, n_kv);
            Self { b }
        }
        fn u32_into(v: &mut Vec<u8>, x: u32) {
            v.extend_from_slice(&x.to_le_bytes());
        }
        fn u64_into(v: &mut Vec<u8>, x: u64) {
            v.extend_from_slice(&x.to_le_bytes());
        }
        fn u32(&mut self, x: u32) -> &mut Self {
            Self::u32_into(&mut self.b, x);
            self
        }
        fn u64(&mut self, x: u64) -> &mut Self {
            Self::u64_into(&mut self.b, x);
            self
        }
        fn str(&mut self, s: &str) -> &mut Self {
            self.u64(s.len() as u64);
            self.b.extend_from_slice(s.as_bytes());
            self
        }
        fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, rel_off: u64) -> &mut Self {
            self.str(name);
            self.u32(dims.len() as u32);
            for &d in dims {
                self.u64(d);
            }
            self.u32(ty);
            self.u64(rel_off);
            self
        }
        fn pad(&mut self, len: usize) -> &mut Self {
            while self.b.len() < len {
                self.b.push(0);
            }
            self
        }
    }

    /// One F32 tensor `w` with dims [4] (16 body bytes) at rel offset 0.
    fn one_tensor(extra_body: usize) -> Vec<u8> {
        let mut b = Builder::new(1, 0);
        b.tensor("w", &[4], 0, 0);
        let data_offset = (b.b.len() + 31) & !31;
        b.pad(data_offset + 16 + extra_body);
        b.b
    }

    #[test]
    fn valid_minimal_header_parses() {
        let mut b = Builder::new(0, 0);
        b.pad(32);
        let idx = GgufIndex::parse(&b.b).expect("empty header parses");
        assert!(idx.tensors.is_empty());
        assert_eq!(idx.data_offset, 32);
    }

    #[test]
    fn invalid_magic_is_rejected() {
        let bytes = vec![0xab; 64];
        let err = GgufIndex::parse(&bytes).unwrap_err();
        assert!(err.contains("invalid magic"), "{err}");
    }

    #[test]
    fn unsupported_version_is_rejected() {
        let mut b = Builder::new(0, 0);
        b.pad(32);
        b.b[4..8].copy_from_slice(&7u32.to_le_bytes());
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("unsupported version"), "{err}");
    }

    #[test]
    fn excessive_header_counts_are_rejected() {
        let b = Builder::new(100_001, 0);
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("excessive header counts"), "{err}");
    }

    #[test]
    fn unknown_value_type_is_rejected() {
        let mut b = Builder::new(0, 1);
        b.str("x").u32(99);
        b.pad(64);
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("unknown value type"), "{err}");
    }

    #[test]
    fn nested_array_element_type_is_rejected_even_at_count_zero() {
        // element type 9 (nested array), declared count 0.
        let mut b = Builder::new(0, 1);
        b.str("x").u32(9).u32(9).u64(0);
        b.pad(64);
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("nested array element type"), "{err}");
    }

    #[test]
    fn unknown_array_element_type_is_rejected_before_count() {
        let mut b = Builder::new(0, 1);
        b.str("x").u32(9).u32(13).u64(0);
        b.pad(64);
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("unknown array element type"), "{err}");
    }

    #[test]
    fn truncated_header_reports_eof() {
        let bytes = b"GGUF".to_vec();
        let err = GgufIndex::parse(&bytes).unwrap_err();
        assert!(err.contains("unexpected EOF"), "{err}");
    }

    #[test]
    fn duplicate_tensor_name_is_rejected() {
        let mut b = Builder::new(2, 0);
        b.tensor("w", &[4], 0, 0);
        b.tensor("w", &[4], 0, 16);
        b.pad(128);
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("duplicate tensor name"), "{err}");
    }

    #[test]
    fn zero_tensor_dim_is_rejected() {
        let mut b = Builder::new(1, 0);
        b.tensor("w", &[0], 0, 0);
        b.pad(64);
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("zero tensor dim"), "{err}");
    }

    #[test]
    fn overlapping_tensors_are_rejected() {
        let mut b = Builder::new(2, 0);
        b.tensor("a", &[4], 0, 0);
        b.tensor("b", &[4], 0, 8);
        b.pad(128);
        let err = GgufIndex::parse(&b.b).unwrap_err();
        assert!(err.contains("overlap"), "{err}");
    }

    #[test]
    fn header_only_accepts_a_missing_body_but_parse_does_not() {
        let full = one_tensor(0);
        let data_offset = GgufIndex::parse_header_only(&full).unwrap().data_offset;
        // A prefix that stops exactly at data_offset has the whole header but no
        // tensor body: header-only accepts, full parse rejects.
        let prefix = &full[..data_offset];
        let idx = GgufIndex::parse_header_only(prefix).expect("header-only ignores missing body");
        assert_eq!(idx.tensors.len(), 1);
        let err = GgufIndex::parse(prefix).unwrap_err();
        assert!(err.contains("exceeds file len"), "{err}");
    }
}
