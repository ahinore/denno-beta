//! Pure-Rust GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
//! Zero external crate dependencies; supports Qwen3.5 ChatML special tokens & streaming UTF-8.

use std::collections::HashMap;

use crate::gguf::{GgufIndex, GgufVal};

pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    /// task 5394: `tokenizer.ggml.token_type` が control (3) / user_defined (4) の id。
    /// `decode` はこれらを空バイト列にする (llama.cpp と同じ契約)。文字列パターン
    /// (`<|...|>` / ` thinking`) だけでは `<s>` / `</s>` / `[PAD]` のような制御トークンが
    /// 本文にそのまま漏れるため、種別でも判定する。
    special_ids: Vec<bool>,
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
        let mut special_ids = vec![false; vocab.len()];
        for (i, tok) in vocab.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            let is_special = token_types
                .and_then(|tt| tt.get(i).copied())
                .map(|t| t == 3 || t == 4)
                .unwrap_or(false)
                || (tok.starts_with("<|") && tok.ends_with("|>"))
                || tok == " thinking"
                || tok == "</think>";
            if is_special {
                special_ids[i] = true;
                if !tok.is_empty() {
                    special_tokens.push((tok.clone(), id));
                }
            }
        }
        // Longest special token first for greedy matching.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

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
            special_ids,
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

    /// Encode text with special token recognition (e.g. `<|im_start|>`, `<|im_end|>`, `</think>`).
    ///
    /// task 5279: 以前は特殊トークンごとに `rest.find(...)` を呼び、1 個マッチする
    /// たびに残り全体を再走査していた。特殊文字列を大量に含む入力 (例: 100 KB の
    /// `<|im_end|>` の繰り返し) では O(N^2 * S) になり実用時間で終わらない。
    /// 位置を 1 度だけ前進させ、各位置で最長の特殊トークンを前方一致で見る
    /// O(N * S * L) に変更した。選ばれるマッチ (最左・同位置は最長) と出力 id 列は
    /// 旧実装と同一。
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut plain_start = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            let rest = &text[i..];
            let mut best: Option<(usize, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if rest.starts_with(sp.as_str())
                    && best.map(|(len, _)| sp.len() > len).unwrap_or(true)
                {
                    best = Some((sp.len(), *id));
                }
            }
            match best {
                Some((len, id)) => {
                    if plain_start < i {
                        self.encode_plain(&text[plain_start..i], &mut out);
                    }
                    out.push(id);
                    i += len;
                    plain_start = i;
                }
                None => {
                    // char 境界を保って 1 文字進める (空 special は from_gguf が除外する)。
                    i += rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                }
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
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
        let n = chunk.len();
        let mut symbols: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if n == 1 {
            if let Some(&id) = self.token_to_id.get(&symbols[0]) {
                out.push(id);
            }
            return;
        }

        // task 5279: 以前は「全隣接ペアを走査して最小 rank のペアを 1 個マージ」を
        // 繰り返す O(n^2) 実装 (しかも各比較で String を clone) だったため、
        // 100 KB の英字 run のような長い chunk では実用時間で終わらなかった。
        // 同じ規則 (最小 rank、同 rank は左のペア優先) を二分ヒープ + 双方向リストで
        // O(n log n) にする。マージ順序が同じなので出力 id 列は旧実装と同一。
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let mut next: Vec<usize> = (1..=n).collect();
        next[n - 1] = usize::MAX;
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        prev[0] = usize::MAX;
        let mut alive = vec![true; n];

        let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&rank) = self
                .merges
                .get(&(symbols[i].clone(), symbols[i + 1].clone()))
            {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((rank, i))) = heap.pop() {
            if !alive[i] {
                continue;
            }
            let j = next[i];
            if j == usize::MAX || !alive[j] {
                continue;
            }
            // 古いヒープ項目 (rank が変わった / 別ペア) を捨てる。
            match self.merges.get(&(symbols[i].clone(), symbols[j].clone())) {
                Some(&r) if r == rank => {}
                _ => continue,
            }
            let merged = format!("{}{}", symbols[i], symbols[j]);
            symbols[i] = merged;
            symbols[j] = String::new();
            alive[j] = false;
            let k = next[j];
            next[i] = k;
            if k != usize::MAX {
                prev[k] = i;
            }
            let p = prev[i];
            if p != usize::MAX {
                if let Some(&r) = self.merges.get(&(symbols[p].clone(), symbols[i].clone())) {
                    heap.push(Reverse((r, p)));
                }
            }
            if k != usize::MAX {
                if let Some(&r) = self.merges.get(&(symbols[i].clone(), symbols[k].clone())) {
                    heap.push(Reverse((r, i)));
                }
            }
        }

        let mut i = 0usize;
        while i != usize::MAX {
            let sym = std::mem::take(&mut symbols[i]);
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
            i = next[i];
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
        // task 5394: control / user_defined 種別のトークンは decode で空にする
        // (`<s>` / `</s>` / `[PAD]` 等が本文へ漏れない)。token_type を持たない
        // GGUF でも従来どおり `<|...|>` 形式と  thinking は空にする。
        if self.special_ids.get(id as usize).copied().unwrap_or(false)
            || (tok.starts_with("<|") && tok.ends_with("|>"))
            || tok == " thinking"
            || tok == " response"
        {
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
