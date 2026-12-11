//! Pure-Rust GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
//! Zero external crate dependencies; supports Qwen3.5 ChatML special tokens & streaming UTF-8.

use std::collections::HashMap;

use crate::gguf::{GgufIndex, GgufVal};

pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub eos_id: u32,
    pub im_start_id: Option<u32>,
    pub im_end_id: Option<u32>,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xa1u8..=0xacu8 {
        bs.push(b);
    }
    for b in 0xaeu8..=0xffu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    for (&b, &code) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(code).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufIndex) -> Result<Self, String> {
        let vocab = match gguf.kv.get("tokenizer.ggml.tokens") {
            Some(GgufVal::StrArray(v)) if !v.is_empty() => v.clone(),
            _ => return Err("tokenizer: missing tokenizer.ggml.tokens".to_string()),
        };
        let token_types = match gguf.kv.get("tokenizer.ggml.token_type") {
            Some(GgufVal::I32Array(v)) => Some(v.as_slice()),
            _ => None,
        };
        let merge_list = match gguf.kv.get("tokenizer.ggml.merges") {
            Some(GgufVal::StrArray(v)) => v.as_slice(),
            _ => &[],
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            let is_special = token_types
                .and_then(|tt| tt.get(i).copied())
                .map(|t| t == 3 || t == 4)
                .unwrap_or(false)
                || (tok.starts_with("<|") && tok.ends_with("|>"))
                || tok == "<think>"
                || tok == "</think>";
            if is_special && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest special token first for greedy matching.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merge_list.len());
        for (rank, line) in merge_list.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let eos_id = gguf
            .get_u64("tokenizer.ggml.eos_token_id")
            .unwrap_or(248046) as u32;
        let im_start_id = token_to_id.get("<|im_start|>").copied();
        let im_end_id = token_to_id.get("<|im_end|>").copied();
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            eos_id,
            im_start_id,
            im_end_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn is_stop_id(&self, id: u32) -> bool {
        if id == self.eos_id {
            return true;
        }
        if let Some(im_end) = self.im_end_id {
            if id == im_end {
                return true;
            }
        }
        false
    }

    /// Encode text with special token recognition (e.g. `<|im_start|>`, `<|im_end|>`, `<think>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token match (longest wins on tie because special_tokens is sorted).
            let mut best: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(pos) = rest.find(sp.as_str()) {
                    let take = match best {
                        None => true,
                        Some((bp, bl, _)) => pos < bp || (pos == bp && sp.len() > bl),
                    };
                    if take {
                        best = Some((pos, sp.len(), *id));
                        if pos == 0 {
                            break;
                        }
                    }
                }
            }
            match best {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_plain(&rest[..pos], &mut out);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Split plain text into Qwen/GPT-2 style chunks (ASCII words/numbers/punct, CJK/Unicode runs,
    /// whitespace) and apply byte-level BPE to each chunk.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let chunks = pretokenize_chunks(text);
        for chunk in chunks {
            self.bpe_chunk(chunk, out);
        }
    }

    fn bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let mut symbols: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if symbols.len() == 1 {
            if let Some(&id) = self.token_to_id.get(&symbols[0]) {
                out.push(id);
            }
            return;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self
                    .merges
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", symbols[best_idx], symbols[best_idx + 1]);
            symbols[best_idx] = merged;
            symbols.remove(best_idx + 1);
            if symbols.len() <= 1 {
                break;
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Decode a single token ID into raw UTF-8 bytes (empty for control tokens).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.token_bytes_into(id, &mut bytes);
        bytes
    }

    /// Allocation-free variant of [`Self::token_bytes`] for the per-token decode
    /// hot path: `out` keeps its capacity across tokens.
    pub fn token_bytes_into(&self, id: u32, out: &mut Vec<u8>) {
        out.clear();
        let Some(tok) = self.vocab.get(id as usize) else {
            return;
        };
        if (tok.starts_with("<|") && tok.ends_with("|>")) || tok == " thinking" || tok == "</think>" {
            return;
        }
        out.reserve(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut tmp = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
    }

    pub fn decode_ids(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Simple, deterministic pre-tokenizer splitting ASCII letter/number runs, spaces, newlines,
/// and non-ASCII characters into small BPE-friendly chunks (avoids O(n^2) merges on long text).
fn pretokenize_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if ch == '\r' || ch == '\n' {
            let start = i;
            i += clen;
            while i < bytes.len() {
                let c2 = text[i..].chars().next().unwrap();
                if c2 == '\r' || c2 == '\n' {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch == ' ' {
            let start = i;
            i += clen;
            if i < bytes.len() {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_ascii_alphabetic() {
                    while i < bytes.len() {
                        let c3 = text[i..].chars().next().unwrap();
                        if c3.is_ascii_alphabetic() {
                            i += c3.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
            while i < bytes.len() {
                let c2 = text[i..].chars().next().unwrap();
                if c2 == ' ' {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch.is_ascii_alphabetic() {
            let start = i;
            i += clen;
            while i < bytes.len() {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_ascii_alphabetic() {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch.is_ascii_digit() {
            chunks.push(&text[i..i + clen]);
            i += clen;
        } else if !ch.is_ascii() {
            // Group short runs of CJK / Japanese up to 4 chars (keeps BPE fast & preserves multi-char merges).
            let start = i;
            i += clen;
            let mut count = 1usize;
            while i < bytes.len() && count < 6 {
                let c2 = text[i..].chars().next().unwrap();
                if !c2.is_ascii() && !is_jp_punct(c2) {
                    i += c2.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else {
            chunks.push(&text[i..i + clen]);
            i += clen;
        }
    }
    chunks
}

fn is_jp_punct(c: char) -> bool {
    matches!(
        c,
        '。' | '、' | '！' | '？' | '「' | '」' | '『' | '』' | '（' | '）' | '・' | '：' | '；' | '…' | '　'
    )
}

/// Streaming UTF-8 decoder with bounded incomplete-sequence holdback (max 3 trailing bytes).
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn clear(&mut self) {
        self.pending.clear();
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        let mut out = String::new();
        self.push_into(bytes, &mut out);
        out
    }

    /// Allocation-free variant of [`Self::push`]: appends the decoded text to `out`
    /// (caller clears it), reusing `out`'s capacity across tokens.
    pub fn push_into(&mut self, bytes: &[u8], out: &mut String) {
        self.pending.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(&String::from_utf8_lossy(&self.pending[..valid]));
                        self.pending.drain(..valid);
                        continue;
                    }
                    match e.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                        None => {
                            // Incomplete trailing UTF-8 sequence (1..=3 bytes): wait for next token.
                            if self.pending.len() > 4 {
                                out.push('\u{FFFD}');
                                self.pending.remove(0);
                                continue;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
