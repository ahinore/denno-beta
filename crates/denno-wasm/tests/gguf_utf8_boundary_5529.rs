//! task 5529: CPU-only adversarial audit of the `crates/denno-wasm` boundary.
//!
//! Browser users drag an arbitrary local `.gguf` into the WASM worker, and the
//! worker/bridge hand it byte strings over `postMessage`. This test pins the
//! fail-closed contract for the malformed / empty GGUF and UTF-8 boundary cases
//! the WebGPU optimization audit named:
//!
//! - empty and 1..3-byte prefixes, "GGUF"-only, truncated header/version/counts;
//! - a well-formed but empty metadata string (zero length key AND value);
//! - invalid UTF-8 inside a metadata string and inside a tensor name: the parser
//!   is documented to be lossy (`String::from_utf8_lossy`) but must never panic
//!   and must still return a fully bounds-checked index;
//! - a header-only parse of a file whose tensor body is truncated (streaming
//!   WebGPU load) succeeds while the full parse rejects it;
//! - `Tokenizer::from_gguf` on an empty / missing token array, empty token
//!   strings, malformed merge lines, and out-of-range token ids: never panic,
//!   never index past the vocab;
//! - `Utf8Stream` splitting every multi-byte code point at every byte boundary,
//!   plus overlong / surrogate / truncated sequences.
//!
//! Everything here is deterministic and offline; no GPU or WASM runtime.

use denno_wasm::gguf::{GgufIndex, GgufVal};
use denno_wasm::tokenizer::{Tokenizer, Utf8Stream};
use std::collections::HashMap;

const GT_STRING: u32 = 8;
const GT_F32_TENSOR: u32 = 0;

fn header(ver: u32, n_tensors: u64, n_kv: u64) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&ver.to_le_bytes());
    b.extend_from_slice(&n_tensors.to_le_bytes());
    b.extend_from_slice(&n_kv.to_le_bytes());
    b
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_raw_str(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    while !buf.len().is_multiple_of(align) {
        buf.push(0);
    }
}

fn kv_str(key: &str, s: &str) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&GT_STRING.to_le_bytes());
    push_str(&mut b, s);
    b
}

fn kv_raw_str(key: &str, bytes: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&GT_STRING.to_le_bytes());
    push_raw_str(&mut b, bytes);
    b
}

fn tensor_raw(name_bytes: &[u8], dims: &[u64], ty: u32, rel: u64) -> Vec<u8> {
    let mut b = Vec::new();
    push_raw_str(&mut b, name_bytes);
    b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&ty.to_le_bytes());
    b.extend_from_slice(&rel.to_le_bytes());
    b
}

fn build(kvs: &[Vec<u8>], tensors: &[Vec<u8>], data: &[u8]) -> Vec<u8> {
    let mut b = header(3, tensors.len() as u64, kvs.len() as u64);
    for k in kvs {
        b.extend_from_slice(k);
    }
    for t in tensors {
        b.extend_from_slice(t);
    }
    pad_to(&mut b, 32);
    b.extend_from_slice(data);
    b
}

// ---------------------------------------------------------------------------
// 1. Empty / tiny / truncated headers fail closed.
// ---------------------------------------------------------------------------

#[test]
fn empty_and_tiny_buffers_fail_closed() {
    assert!(
        GgufIndex::parse(&[]).is_err(),
        "empty buffer must be rejected"
    );
    for cut in 0..4 {
        assert!(
            GgufIndex::parse(&b"GGUF"[..cut]).is_err(),
            "prefix of {cut} bytes must be rejected"
        );
    }
    // Magic only: version is missing.
    assert!(
        GgufIndex::parse(b"GGUF").is_err(),
        "GGUF magic alone must be rejected"
    );
    // Wrong magic of the same length.
    assert!(GgufIndex::parse(
        b"GGUX\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    )
    .is_err());
}

#[test]
fn unsupported_versions_are_rejected() {
    for ver in [0u32, 1, 4, 0xFFFF_FFFF] {
        let b = header(ver, 0, 0);
        let err = GgufIndex::parse(&b).expect_err("version must be rejected");
        assert!(
            err.contains("version"),
            "unexpected error for v{ver}: {err}"
        );
    }
}

#[test]
fn minimal_empty_file_parses_and_data_offset_is_aligned() {
    let b = header(3, 0, 0); // 24 bytes, no body
                             // Too short: data_offset (32) exceeds the 24-byte buffer.
    assert!(GgufIndex::parse(&b).is_err());
    let mut padded = b.clone();
    pad_to(&mut padded, 32);
    let idx = GgufIndex::parse(&padded).expect("32-byte empty v3 GGUF must parse");
    assert_eq!(idx.data_offset, 32);
    assert!(idx.tensors.is_empty());
    assert!(idx.kv.is_empty());
}

// ---------------------------------------------------------------------------
// 2. Empty metadata string (zero-length key and value) is preserved verbatim.
// ---------------------------------------------------------------------------

#[test]
fn empty_metadata_string_is_preserved_not_dropped() {
    let b = build(&[kv_str("", "")], &[], &[]);
    let idx = GgufIndex::parse(&b).expect("empty key/value string must parse");
    assert_eq!(
        idx.get_str(""),
        Some(""),
        "empty value must round-trip as Some(\"\")"
    );
}

// ---------------------------------------------------------------------------
// 3. Invalid UTF-8 is lossy but never panics, and the index stays valid.
// ---------------------------------------------------------------------------

#[test]
fn invalid_utf8_metadata_is_lossy_and_non_panicking() {
    // 0xFF 0xFE is never valid UTF-8.
    let b = build(&[kv_raw_str("general.name", &[0xFF, 0xFE])], &[], &[]);
    let idx = GgufIndex::parse(&b).expect("lossy metadata must still parse");
    let s = idx.get_str("general.name").expect("value present");
    assert!(
        s.contains('\u{FFFD}'),
        "invalid bytes must decode to U+FFFD, got {s:?}"
    );
}

#[test]
fn invalid_utf8_tensor_name_is_lossy_and_body_is_bounds_checked() {
    // Tensor name is a lone invalid byte; the 32 f32 body is present.
    let b = build(
        &[],
        &[tensor_raw(&[0xFF], &[32], GT_F32_TENSOR, 0)],
        &[0u8; 128],
    );
    let idx = GgufIndex::parse(&b).expect("lossy tensor name must parse");
    let name = "\u{FFFD}";
    let t = idx.tensor(name).expect("lossy tensor name is indexed");
    assert_eq!(t.byte_len, 128);
    // Full parse of the same header without the body must fail closed.
    let mut short = build(
        &[],
        &[tensor_raw(&[0xFF], &[32], GT_F32_TENSOR, 0)],
        &[0u8; 128],
    );
    short.truncate(short.len() - 1);
    assert!(
        GgufIndex::parse(&short).is_err(),
        "short tensor body must be rejected"
    );
}

#[test]
fn empty_tensor_name_is_accepted_without_panic() {
    let b = build(&[], &[tensor_raw(b"", &[8], GT_F32_TENSOR, 0)], &[0u8; 32]);
    let idx = GgufIndex::parse(&b).expect("empty tensor name must parse");
    assert!(idx.tensor("").is_ok(), "empty name is a legal key");
}

// ---------------------------------------------------------------------------
// 4. Header-only parse of a truncated body (streaming WebGPU load).
// ---------------------------------------------------------------------------

#[test]
fn header_only_parse_accepts_truncated_body_but_full_parse_does_not() {
    let full = build(
        &[kv_str("general.architecture", "qwen35")],
        &[tensor_raw(b"blk.0.weight", &[16], GT_F32_TENSOR, 0)],
        &[0u8; 64],
    );
    let header_len = full.len() - 64; // everything up to the tensor body
    let head = &full[..header_len];
    let idx = GgufIndex::parse_header_only(head).expect("header-only parse must succeed");
    assert_eq!(idx.tensor("blk.0.weight").unwrap().byte_len, 64);
    assert!(
        GgufIndex::parse(head).is_err(),
        "full parse must reject the missing body"
    );
}

// ---------------------------------------------------------------------------
// 5. Tokenizer boundary: empty / malformed metadata never panics.
// ---------------------------------------------------------------------------

fn gguf_index(tokens: &[&str], merges: &[&str], token_types: Option<&[i32]>) -> GgufIndex {
    let mut kv: HashMap<String, GgufVal> = HashMap::new();
    kv.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufVal::StrArray(tokens.iter().map(|s| s.to_string()).collect()),
    );
    kv.insert(
        "tokenizer.ggml.merges".to_string(),
        GgufVal::StrArray(merges.iter().map(|s| s.to_string()).collect()),
    );
    if let Some(tt) = token_types {
        kv.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufVal::I32Array(tt.to_vec()),
        );
    }
    GgufIndex {
        kv,
        tensors: HashMap::new(),
        data_offset: 0,
    }
}

#[test]
fn tokenizer_rejects_missing_or_empty_token_array() {
    // Missing entirely.
    let empty = GgufIndex {
        kv: HashMap::new(),
        tensors: HashMap::new(),
        data_offset: 0,
    };
    assert!(Tokenizer::from_gguf(&empty).is_err());

    // Present but zero-length.
    let zero = gguf_index(&[], &[], None);
    let err = match Tokenizer::from_gguf(&zero) {
        Ok(_) => panic!("empty vocab must be rejected"),
        Err(e) => e,
    };
    assert!(err.contains("tokens"), "unexpected error: {err}");
}

#[test]
fn tokenizer_handles_empty_tokens_and_malformed_merges() {
    // An empty token string plus control tokens and a normal token.
    let idx = gguf_index(
        &["", "<|im_end|>", "a"],
        &["", "a", "a b", "a  b", "  leading"],
        Some(&[3, 3, 1]),
    );
    let tok = Tokenizer::from_gguf(&idx).expect("vocab with an empty entry must build");
    assert_eq!(tok.vocab_size(), 3);
    // Empty input encodes to nothing.
    assert!(tok.encode("").is_empty());
    // The empty token is a control token: it must decode to zero bytes.
    assert_eq!(tok.decode_ids(&[0]), "");
    // Control token decodes to nothing; the plain token round-trips.
    assert_eq!(tok.decode_ids(&[1]), "");
    assert_eq!(tok.decode_ids(&[2]), "a");
    // Out-of-range ids are ignored, never indexed.
    assert_eq!(tok.decode_ids(&[3, 99, u32::MAX]), "");
    assert!(tok.token_bytes(u32::MAX).is_empty());
    // A malformed merge list must not stop encoding.
    assert_eq!(tok.encode("a"), vec![2]);
}

// ---------------------------------------------------------------------------
// 6. Byte-level vocab: UTF-8 encode/decode round-trips and stream splits.
// ---------------------------------------------------------------------------

fn byte_char(b: u8) -> char {
    let code = match b {
        33..=126 | 161..=172 | 174..=255 => b as u32,
        0..=32 => 256 + b as u32,
        127..=160 => 289 + (b as u32 - 127),
        173 => 323,
    };
    char::from_u32(code).unwrap()
}

fn byte_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = Vec::new();
    for b in 0u16..256 {
        tokens.push(byte_char(b as u8).to_string());
    }
    let refs: Vec<&str> = tokens.iter().map(|s| s.as_str()).collect();
    Tokenizer::from_gguf(&gguf_index(&refs, &[], None)).expect("byte tokenizer builds")
}

#[test]
fn byte_tokenizer_round_trips_multibyte_utf8() {
    let tok = byte_tokenizer();
    for text in ["", "a", "日本語", "😀", "mixed 日本 😀 text", "\u{FFFD}"] {
        let ids = tok.encode(text);
        assert_eq!(tok.decode_ids(&ids), text, "round-trip failed for {text:?}");
    }
}

#[test]
fn utf8_stream_holds_back_every_partial_sequence() {
    for text in ["é", "日", "😀"] {
        let bytes = text.as_bytes();
        for split in 0..=bytes.len() {
            let mut s = Utf8Stream::default();
            let mut out = String::new();
            s.push_into(&bytes[..split], &mut out);
            s.push_into(&bytes[split..], &mut out);
            assert_eq!(out, text, "split at {split} for {text:?}");
            assert_eq!(s.flush(), "", "no tail left after a complete sequence");
        }
        // Byte-at-a-time feeding.
        let mut s = Utf8Stream::default();
        let mut out = String::new();
        for &b in bytes {
            s.push_into(&[b], &mut out);
        }
        assert_eq!(out, text, "byte-at-a-time for {text:?}");
    }
}

#[test]
fn utf8_stream_replaces_invalid_and_truncated_sequences() {
    // Overlong 2-byte sequence.
    let mut s = Utf8Stream::default();
    assert!(s.push(&[0xC0, 0xAF]).contains('\u{FFFD}'));
    // UTF-16 surrogate encoded as 3-byte UTF-8 (0xED 0xA0 0x80).
    let mut s = Utf8Stream::default();
    assert!(s.push(&[0xED, 0xA0, 0x80]).contains('\u{FFFD}'));
    // Truncated 3-byte sequence held back, then flushed as a replacement.
    let mut s = Utf8Stream::default();
    assert_eq!(s.push(&[0xE3, 0x81]), "");
    assert!(s.flush().contains('\u{FFFD}'));
    // Empty pushes are no-ops.
    let mut s = Utf8Stream::default();
    assert_eq!(s.push(&[]), "");
    assert_eq!(s.flush(), "");
}
