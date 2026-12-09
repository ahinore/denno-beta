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
                        let mut v = Vec::with_capacity(ln);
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
                    let mut v = Vec::with_capacity(ln);
                    for _ in 0..ln {
                        v.push(self.i32()?);
                    }
                    GgufVal::I32Array(v)
                } else if et == 4 && keep_small {
                    let mut v = Vec::with_capacity(ln);
                    for _ in 0..ln {
                        v.push(self.u32()?);
                    }
                    GgufVal::U32Array(v)
                } else if et == 6 && keep_small {
                    let mut v = Vec::with_capacity(ln);
                    for _ in 0..ln {
                        v.push(self.f32()?);
                    }
                    GgufVal::F32Array(v)
                } else {
                    let elem_bytes = match et {
                        0 | 1 | 7 => Some(1usize),
                        2 | 3 => Some(2usize),
                        4 | 5 | 6 => Some(4usize),
                        10 | 11 | 12 => Some(8usize),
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
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        Self::parse_impl(buf, true)
    }

    /// Parse only the GGUF header (KV metadata + tensor descriptors) without
    /// requiring the tensor data payload to be present in `buf`. Used by
    /// `denno_init_gpu_slim` when re-instantiating a slim WASM instance after
    /// WebGPU upload so the browser can reclaim the full GGUF linear memory.
    pub fn parse_header_only(buf: &[u8]) -> Result<Self, String> {
        Self::parse_impl(buf, false)
    }

    fn parse_impl(buf: &[u8], check_payload_bounds: bool) -> Result<Self, String> {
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

        let mut kv = HashMap::with_capacity(n_kv_u64 as usize);
        for _ in 0..n_kv_u64 {
            let key = c.string()?;
            let vtype = c.u32()?;
            let val = c.read_val(&key, vtype, 0)?;
            kv.insert(key, val);
        }

        let mut raw_tensors = Vec::with_capacity(n_tensors_u64 as usize);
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

        let alignment = kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        if alignment == 0 || !alignment.is_power_of_two() || alignment > (1 << 30) {
            return Err(format!("gguf: invalid alignment {alignment}"));
        }
        let data_offset = c
            .pos
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| "gguf: data offset overflow".to_string())?;
        if check_payload_bounds && data_offset > buf.len() {
            return Err(format!(
                "gguf: data_offset {data_offset} exceeds file len {}",
                buf.len()
            ));
        }

        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        for (name, dims, ty, rel_off) in raw_tensors {
            let ne0 = dims[0] as usize;
            let row_b = ty
                .row_bytes(ne0)
                .ok_or_else(|| format!("gguf: invalid row dims {ne0} for {ty:?} on {name}"))?;
            let mut n_rows: usize = 1;
            for &d in &dims[1..] {
                n_rows = n_rows
                    .checked_mul(d as usize)
                    .ok_or_else(|| format!("gguf: row count overflow on {name}"))?;
            }
            let byte_len = n_rows
                .checked_mul(row_b)
                .ok_or_else(|| format!("gguf: byte length overflow on {name}"))?;
            let byte_offset = data_offset
                .checked_add(rel_off as usize)
                .ok_or_else(|| format!("gguf: tensor offset overflow on {name}"))?;
            let end = byte_offset
                .checked_add(byte_len)
                .ok_or_else(|| format!("gguf: tensor end overflow on {name}"))?;
            if check_payload_bounds && end > buf.len() {
                return Err(format!(
                    "gguf: tensor {name} [{byte_offset}..{end}] exceeds file len {}",
                    buf.len()
                ));
            }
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
