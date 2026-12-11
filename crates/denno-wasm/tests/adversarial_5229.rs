//! task 5229: adversarial CPU audit of `crates/denno-wasm` for untrusted local `.gguf` files.
//!
//! Browser users can drag-and-drop an arbitrary local `.gguf` into the WASM worker, so
//! every metadata field and every tensor descriptor in the file is attacker-controlled.
//! These tests pin the fail-closed contract for the two classes of defect this audit
//! found:
//!
//! 1. Metadata-driven dimensions (`block_count`, `embedding_length`, `feed_forward_length`,
//!    head/SSM counts) are used to size scratch/state allocations *before* the tensors
//!    that would justify them are validated. Absurd values must produce a clean `Err`
//!    instead of a `Vec::with_capacity` capacity-overflow panic or a multi-GB allocation.
//! 2. Length/capacity mismatches in the dequantise/matvec/alloc helpers must clamp or
//!    fail closed instead of indexing out of bounds.

use denno_wasm::gguf::{GgufIndex, GgufVal, TensorInfo};
use denno_wasm::kquant::{dequant_row_into, matvec_quant, GgmlType, QuantAct};
use denno_wasm::qwen35::{ModelConfig, Qwen35Engine};
use denno_wasm::tokenizer::Tokenizer;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// GGUF file builder
// ---------------------------------------------------------------------------

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    while !buf.len().is_multiple_of(align) {
        buf.push(0);
    }
}

fn f32_tensor_len(dims: &[u64]) -> usize {
    let row_b = GgmlType::F32.row_bytes(dims[0] as usize).expect("f32 row");
    let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
    row_b * rows
}

/// Build a GGUF v3 file with `u64` metadata entries and zero-filled F32 tensors.
fn build_gguf(kv: &[(&str, u64)], tensors: &[(&str, &[u64])]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        push_str(&mut b, k);
        b.extend_from_slice(&10u32.to_le_bytes()); // U64
        b.extend_from_slice(&v.to_le_bytes());
    }
    let mut rel = 0u64;
    let mut total = 0usize;
    for (name, dims) in tensors {
        push_str(&mut b, name);
        b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&rel.to_le_bytes());
        let len = f32_tensor_len(dims);
        rel += len as u64;
        total += len;
    }
    pad_to(&mut b, 32);
    b.extend(std::iter::repeat_n(0u8, total));
    b
}

/// `ModelConfig` fixture (no file bytes needed: the config only reads metadata).
fn config_gguf(overrides: &[(&str, u64)]) -> GgufIndex {
    let mut kv: HashMap<String, GgufVal> = HashMap::new();
    kv.insert(
        "general.architecture".to_string(),
        GgufVal::Str("qwen35".to_string()),
    );
    for (k, v) in overrides {
        kv.insert((*k).to_string(), GgufVal::U64(*v));
    }
    let mut tensors = HashMap::new();
    tensors.insert(
        "token_embd.weight".to_string(),
        TensorInfo {
            name: "token_embd.weight".to_string(),
            dims: vec![1024, 248320],
            ty: GgmlType::F32,
            byte_offset: 0,
            byte_len: 0,
        },
    );
    GgufIndex {
        kv,
        tensors,
        data_offset: 0,
    }
}

// ---------------------------------------------------------------------------
// 1. Absurd metadata counts must fail closed (no capacity-overflow panic / OOM)
// ---------------------------------------------------------------------------

#[test]
fn model_config_rejects_absurd_metadata_counts() {
    let absurd: &[(&str, u64)] = &[
        ("qwen35.block_count", u64::MAX),
        ("qwen35.block_count", 1 << 40),
        ("qwen35.embedding_length", 1 << 40),
        ("qwen35.feed_forward_length", 1 << 40),
        ("qwen35.attention.head_count", 1 << 24),
        ("qwen35.attention.head_count_kv", 1 << 24),
        ("qwen35.attention.key_length", 1 << 24),
        ("qwen35.ssm.group_count", 1 << 24),
        ("qwen35.ssm.state_size", 1 << 24),
        ("qwen35.ssm.time_step_rank", 1 << 24),
        ("qwen35.ssm.inner_size", 1 << 40),
        ("qwen35.ssm.conv_kernel", 1 << 20),
    ];
    for (k, v) in absurd {
        let gguf = config_gguf(&[(k, *v)]);
        assert!(
            ModelConfig::from_gguf(&gguf).is_err(),
            "expected rejection for {k}={v}"
        );
    }
}

#[test]
fn engine_rejects_absurd_block_count_without_panic() {
    // `block_count` is metadata-only: no tensor has to exist for it. The engine
    // must not `Vec::with_capacity(block_count)` before validating the layers.
    let data = build_gguf(
        &[("qwen35.block_count", u64::MAX)],
        &[
            ("token_embd.weight", &[1024, 4]),
            ("output_norm.weight", &[1024]),
        ],
    );
    let gguf = GgufIndex::parse(&data).expect("parse minimal gguf");
    let err = Qwen35Engine::from_gguf_bytes(data, &gguf)
        .err()
        .expect("absurd block_count must fail closed");
    assert!(err.contains("block_count"), "unexpected error: {err}");
}

#[test]
fn engine_rejects_missing_layer_tensors() {
    let data = build_gguf(
        &[("qwen35.block_count", 1)],
        &[
            ("token_embd.weight", &[1024, 4]),
            ("output_norm.weight", &[1024]),
        ],
    );
    let gguf = GgufIndex::parse(&data).expect("parse minimal gguf");
    let err = Qwen35Engine::from_gguf_bytes(data, &gguf)
        .err()
        .expect("missing blk.0 tensors must fail closed");
    assert!(err.contains("missing tensor"), "unexpected error: {err}");
}

#[test]
fn engine_rejects_mismatched_embedding_shape() {
    // `token_embd.weight` rows must be exactly `embedding_length` wide.
    let data = build_gguf(
        &[],
        &[
            ("token_embd.weight", &[512, 4]),
            ("output_norm.weight", &[1024]),
        ],
    );
    let gguf = GgufIndex::parse(&data).expect("parse minimal gguf");
    let err = Qwen35Engine::from_gguf_bytes(data, &gguf)
        .err()
        .expect("mismatched embed shape must fail closed");
    assert!(err.contains("shape"), "unexpected error: {err}");
}

// ---------------------------------------------------------------------------
// 2. Length/capacity mismatches must clamp or fail closed (never index OOB)
// ---------------------------------------------------------------------------

#[test]
fn dequant_row_into_over_long_raw_is_clamped() {
    // Two Q4_0 blocks of raw bytes, room for only one block of output.
    let raw = vec![0u8; 18 * 2];
    let mut out = vec![7.0f32; 32];
    dequant_row_into(GgmlType::Q4_0, &raw, &mut out);
    assert!(out.iter().all(|v| v.is_finite()));

    // One f32 of raw bytes, four floats of output: the tail must be zeroed,
    // not read past the end of `raw`.
    let raw = 1.0f32.to_le_bytes().to_vec();
    let mut out = vec![7.0f32; 4];
    dequant_row_into(GgmlType::F32, &raw, &mut out);
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1..], [0.0, 0.0, 0.0]);

    // Short raw for a block type must leave the rest of the row zeroed.
    let raw = vec![0u8; 18];
    let mut out = vec![7.0f32; 64];
    dequant_row_into(GgmlType::Q4_0, &raw, &mut out);
    assert!(out[32..].iter().all(|v| *v == 0.0));
}

#[test]
fn matvec_quant_short_raw_or_activation_is_fail_closed() {
    let x = vec![0.5f32; 32];
    let mut qa = QuantAct::new(32);

    // One Q8_0 row of raw bytes but three rows requested.
    let raw = vec![0u8; 34];
    let mut out = vec![9.0f32; 3];
    matvec_quant(GgmlType::Q8_0, &raw, 32, 3, &x, &mut qa, &mut out);
    assert_eq!(out, [0.0, 0.0, 0.0]);

    // k = 64 but the activation vector only covers one 32-wide block.
    let raw = vec![0u8; 68];
    let mut out = vec![9.0f32; 1];
    matvec_quant(GgmlType::Q8_0, &raw, 64, 1, &x, &mut qa, &mut out);
    assert_eq!(out, [0.0]);

    // A row count larger than `out` must not write past the caller's buffer.
    let raw = vec![0u8; 68];
    let mut out = vec![9.0f32; 1];
    matvec_quant(GgmlType::Q8_0, &raw, 32, 2, &x, &mut qa, &mut out);
    assert_eq!(out, [0.0]);
}

// ---------------------------------------------------------------------------
// 3. C-ABI allocation entry points must fail closed on absurd sizes
// ---------------------------------------------------------------------------

#[test]
fn denno_alloc_absurd_size_returns_null() {
    assert!(
        denno_wasm::denno_alloc(usize::MAX).is_null(),
        "absurd denno_alloc must return null, not abort"
    );
    // A normal allocation still round-trips through dealloc.
    let ptr = denno_wasm::denno_alloc(64);
    assert!(!ptr.is_null());
    // SAFETY: `ptr` was just returned by `denno_alloc(64)` and is valid for 64 writable bytes.
    unsafe {
        std::ptr::write_bytes(ptr, 0xAB, 64);
        assert_eq!(*ptr, 0xAB);
        denno_wasm::denno_dealloc(ptr, 64);
    }
}

#[test]
fn denno_model_buf_absurd_sizes_fail_closed() {
    assert!(denno_wasm::denno_model_buf_alloc(usize::MAX).is_null());
    assert!(denno_wasm::denno_model_buf_grow(usize::MAX).is_null());
    assert_eq!(denno_wasm::denno_model_buf_truncate(usize::MAX), -1);
    denno_wasm::denno_destroy();
}

// ---------------------------------------------------------------------------
// 4. GGUF parser: truncated oversized arrays must not pre-reserve huge buffers
// ---------------------------------------------------------------------------

#[test]
fn gguf_truncated_oversized_token_array_fails_closed() {
    // Declares a 4M-entry `tokenizer.ggml.tokens` string array with no payload.
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // no tensors
    b.extend_from_slice(&1u64.to_le_bytes()); // one kv
    push_str(&mut b, "tokenizer.ggml.tokens");
    b.extend_from_slice(&9u32.to_le_bytes()); // array
    b.extend_from_slice(&8u32.to_le_bytes()); // of string
    b.extend_from_slice(&4_000_000u64.to_le_bytes());
    // No element payload at all.
    let err = GgufIndex::parse(&b).expect_err("truncated array must fail");
    assert!(err.contains("EOF"), "unexpected error: {err}");
}

// ---------------------------------------------------------------------------
// 5. Tokenizer: hostile vocabulary / merges / invalid UTF-8 tokens
// ---------------------------------------------------------------------------

#[test]
fn tokenizer_survives_hostile_vocab_and_invalid_utf8_tokens() {
    // tokens[3] carries bytes that are not valid UTF-8; merges reference a token
    // that does not exist; token_type is shorter than the vocabulary.
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&3u64.to_le_bytes()); // tokens, token_type, merges

    push_str(&mut b, "tokenizer.ggml.tokens");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    let tokens: [&[u8]; 5] = [b"a", b"b", b"ab", b"\xff\xfe", b"<|im_end|>"];
    b.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in tokens {
        b.extend_from_slice(&(t.len() as u64).to_le_bytes());
        b.extend_from_slice(t);
    }

    push_str(&mut b, "tokenizer.ggml.token_type");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&5u32.to_le_bytes()); // i32
    b.extend_from_slice(&2u64.to_le_bytes()); // shorter than the vocab
    b.extend_from_slice(&1i32.to_le_bytes());
    b.extend_from_slice(&1i32.to_le_bytes());

    push_str(&mut b, "tokenizer.ggml.merges");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&3u64.to_le_bytes());
    for m in ["a b", "zz qq", "a"] {
        b.extend_from_slice(&(m.len() as u64).to_le_bytes());
        b.extend_from_slice(m.as_bytes());
    }
    pad_to(&mut b, 32);

    let gguf = GgufIndex::parse(&b).expect("hostile vocab parses");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer builds");

    // "ab" merges to the vocab entry id 2.
    assert_eq!(tok.encode("ab"), vec![2]);
    // A merge naming a non-existent token is inert; "a" alone stays id 0.
    assert_eq!(tok.encode("a"), vec![0]);
    // Invalid-UTF-8 token bytes decode to replacement characters, never a panic.
    let _ = tok.decode_ids(&[3]);
    // Out-of-range ids decode to empty.
    assert_eq!(tok.decode_ids(&[99_999]), "");
    // The heuristic special token is still recognised.
    assert_eq!(tok.im_end_id, Some(4));
    assert!(tok.is_stop_id(4));
    // Empty input is a no-op.
    assert!(tok.encode("").is_empty());
}

#[test]
fn tokenizer_rejects_missing_tokens_metadata() {
    let gguf = GgufIndex {
        kv: HashMap::new(),
        tensors: HashMap::new(),
        data_offset: 0,
    };
    assert!(Tokenizer::from_gguf(&gguf).is_err());
}
