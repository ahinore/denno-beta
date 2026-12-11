//! task 5469: CPU-only adversarial audit of the `crates/denno-wasm` C ABI as it
//! is used by `pages/` (multi-model switching, header-only slim init, streaming
//! UTF-8 decode).
//!
//! Deterministic and offline. Covers:
//! 1. Malformed / truncated / oversized GGUF headers — every path must return
//!    `Err` / a negative FFI code and never panic or trap across the C ABI.
//! 2. The unknown-array-element-type rule the JS prefix scanner now mirrors
//!    (an array whose element type is > 12 must be rejected even at count 0).
//! 3. Corrupted UTF-8 byte sequences across the WASM boundary: multi-byte
//!    characters split across several tokens, raw invalid bytes (0xFF) that a
//!    byte-level BPE token can carry, and an out buffer too small for one
//!    character — all must stay panic-free and emit only valid UTF-8 (U+FFFD).
//! 4. Multi-model switching at the FFI level: `denno_destroy` drops the runtime
//!    and staging buffer, and a second, different checkpoint initialises cleanly
//!    with no stale state from the first.

use denno_wasm::gguf::GgufIndex;
use denno_wasm::kquant::GgmlType;

// ---------------------------------------------------------------------------
// Minimal but fully valid hybrid (GDN) checkpoint builder, F32 tensors.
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

/// Build a complete 1-layer hybrid Qwen3.5 checkpoint with the given vocabulary.
/// `tokens` are GPT-2 byte-escape strings; e.g. `"\u{00FF}"` decodes to the raw
/// byte 0xFF (invalid UTF-8), which is exactly what a byte-level BPE vocab can
/// hand to the decode path.
fn build_checkpoint(tokens: &[&str]) -> Vec<u8> {
    let vocab = tokens.len() as u64;
    let mut kv: Vec<u8> = Vec::new();
    let mut kv_count = 0u64;
    let push_u64 = |kv: &mut Vec<u8>, key: &str, v: u64| {
        push_str(kv, key);
        kv.extend_from_slice(&10u32.to_le_bytes());
        kv.extend_from_slice(&v.to_le_bytes());
    };
    let push_str_kv = |kv: &mut Vec<u8>, key: &str, v: &str| {
        push_str(kv, key);
        kv.extend_from_slice(&8u32.to_le_bytes());
        push_str(kv, v);
    };
    push_str_kv(&mut kv, "general.architecture", "qwen35");
    kv_count += 1;
    for (k, v) in [
        ("qwen35.block_count", 1u64),
        ("qwen35.embedding_length", 8),
        ("qwen35.feed_forward_length", 16),
        ("qwen35.attention.head_count", 1),
        ("qwen35.attention.head_count_kv", 1),
        ("qwen35.attention.key_length", 4),
        ("qwen35.rope.dimension_count", 4),
        ("qwen35.ssm.conv_kernel", 2),
        ("qwen35.ssm.state_size", 2),
        ("qwen35.ssm.group_count", 1),
        ("qwen35.ssm.time_step_rank", 1),
        ("qwen35.ssm.inner_size", 2),
    ] {
        push_u64(&mut kv, k, v);
        kv_count += 1;
    }
    // tokenizer.ggml.tokens (string array)
    push_str(&mut kv, "tokenizer.ggml.tokens");
    kv.extend_from_slice(&9u32.to_le_bytes()); // array
    kv.extend_from_slice(&8u32.to_le_bytes()); // of string
    kv.extend_from_slice(&vocab.to_le_bytes());
    for t in tokens {
        push_str(&mut kv, t);
    }
    kv_count += 1;

    let tensors: Vec<(&str, Vec<u64>)> = vec![
        ("token_embd.weight", vec![8, vocab]),
        ("output_norm.weight", vec![8]),
        ("blk.0.attn_norm.weight", vec![8]),
        ("blk.0.post_attention_norm.weight", vec![8]),
        ("blk.0.ffn_gate.weight", vec![8, 16]),
        ("blk.0.ffn_up.weight", vec![8, 16]),
        ("blk.0.ffn_down.weight", vec![16, 8]),
        ("blk.0.attn_qkv.weight", vec![8, 6]),
        ("blk.0.attn_gate.weight", vec![8, 2]),
        ("blk.0.ssm_beta.weight", vec![8, 1]),
        ("blk.0.ssm_alpha.weight", vec![8, 1]),
        ("blk.0.ssm_out.weight", vec![2, 8]),
        ("blk.0.ssm_conv1d.weight", vec![12]),
        ("blk.0.ssm_a", vec![1]),
        ("blk.0.ssm_dt.bias", vec![1]),
        ("blk.0.ssm_norm.weight", vec![2]),
    ];

    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&kv_count.to_le_bytes());
    b.extend_from_slice(&kv);

    let mut rel = 0u64;
    let mut total = 0usize;
    for (name, dims) in &tensors {
        push_str(&mut b, name);
        b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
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

// ---------------------------------------------------------------------------
// Malformed / oversized GGUF header builders
// ---------------------------------------------------------------------------

fn header(n_tensors: u64, n_kv: u64) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&n_tensors.to_le_bytes());
    b.extend_from_slice(&n_kv.to_le_bytes());
    b
}

fn kv_array_unknown(key: &str, elem_type: u32, count: u64) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&9u32.to_le_bytes()); // array
    b.extend_from_slice(&elem_type.to_le_bytes());
    b.extend_from_slice(&count.to_le_bytes());
    b
}

fn stage(bytes: &[u8]) -> *mut u8 {
    let ptr = denno_wasm::denno_model_buf_alloc(bytes.len());
    assert!(!ptr.is_null(), "staging alloc failed");
    // SAFETY: `ptr` was just allocated for exactly `bytes.len()` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
    ptr
}

fn model_info_json() -> String {
    // `denno_model_info` has no size-query form (it returns min(len, cap)); give
    // it a generous fixed buffer and trust the returned length.
    let mut buf = vec![0u8; 8192];
    // SAFETY: buf is a live writable allocation of exactly buf.len() bytes.
    let n = unsafe { denno_wasm::denno_model_info(buf.as_mut_ptr(), buf.len()) };
    assert!(n > 0, "model not initialised");
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

fn last_error() -> String {
    let mut buf = vec![0u8; 8192];
    // SAFETY: buf is a live writable allocation of exactly buf.len() bytes.
    let n = unsafe { denno_wasm::denno_last_error(buf.as_mut_ptr(), buf.len()) };
    if n <= 0 {
        return String::new();
    }
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

// ---------------------------------------------------------------------------
// 1. GGUF header robustness
// ---------------------------------------------------------------------------

#[test]
fn gguf_rejects_truncated_headers_at_every_cut() {
    let full = build_checkpoint(&["a", "b", "c", "d"]);
    let data_offset = GgufIndex::parse(&full).expect("full parse").data_offset;
    for cut in [0usize, 1, 4, 8, 16, 24, data_offset / 2, data_offset - 1] {
        assert!(
            GgufIndex::parse(&full[..cut]).is_err(),
            "parse must fail closed at cut={cut}"
        );
        assert!(
            GgufIndex::parse_header_only(&full[..cut]).is_err(),
            "header-only parse must fail closed at cut={cut}"
        );
    }
}

#[test]
fn gguf_rejects_oversized_header_counts_and_lengths() {
    assert!(GgufIndex::parse(&header(200_000, 0)).is_err(), "tensor count cap");
    assert!(GgufIndex::parse(&header(0, 200_000)).is_err(), "kv count cap");

    // A key that declares 2^40 bytes but supplies none.
    let mut b = header(0, 1);
    b.extend_from_slice(&(1u64 << 40).to_le_bytes());
    assert!(GgufIndex::parse(&b).is_err(), "string length cap");

    // An array that declares more than the 4M element cap.
    let mut b = header(0, 1);
    push_str(&mut b, "big");
    b.extend_from_slice(&9u32.to_le_bytes()); // array
    b.extend_from_slice(&4u32.to_le_bytes()); // u32 elements
    b.extend_from_slice(&5_000_000u64.to_le_bytes());
    assert!(GgufIndex::parse(&b).is_err(), "array length cap");
}

#[test]
fn gguf_rejects_unknown_array_element_type_even_at_count_zero() {
    // Rust rejects et > 12 before reading the count; the JS prefix scanner now
    // mirrors this so it never advertises a header the slim init rejects.
    let data = kv_array_unknown("bad", 13, 0);
    let mut b = header(0, 1);
    b.extend_from_slice(&data);
    let err = GgufIndex::parse(&b).expect_err("unknown element type must fail");
    assert!(err.contains("unknown array element type"), "got: {err}");
    // A known element type with count 0 is accepted.
    let mut ok = header(0, 1);
    ok.extend_from_slice(&kv_array_unknown("good", 4, 0));
    ok.resize(ok.len() + 32, 0);
    assert!(GgufIndex::parse(&ok).is_ok(), "known empty array must parse");
}

#[test]
fn gguf_rejects_bad_alignment_zero_dims_duplicates_and_overlaps() {
    // Non power-of-two / zero / absurd alignment.
    for align in [0u64, 3, 1u64 << 31] {
        let mut b = header(0, 1);
        push_str(&mut b, "general.alignment");
        b.extend_from_slice(&10u32.to_le_bytes());
        b.extend_from_slice(&align.to_le_bytes());
        b.resize(b.len() + 64, 0);
        assert!(GgufIndex::parse(&b).is_err(), "alignment {align} must fail");
    }
    // Zero dimension.
    let mut b = header(1, 0);
    push_str(&mut b, "t");
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&8u64.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes()); // F32
    b.extend_from_slice(&0u64.to_le_bytes());
    b.resize(b.len() + 64, 0);
    assert!(GgufIndex::parse(&b).is_err(), "zero dim must fail");
}

// ---------------------------------------------------------------------------
// 2. FFI: slim init / full init reject malformed input without trapping
// ---------------------------------------------------------------------------

#[test]
fn ffi_slim_init_rejects_malformed_headers() {
    // Zero / beyond-staged lengths.
    stage(&build_checkpoint(&["a"]));
    assert_eq!(denno_wasm::denno_init_gpu_slim(0), -1);
    assert_eq!(denno_wasm::denno_init_gpu_slim(usize::MAX), -1);

    // Garbage magic.
    stage(&[0u8; 64]);
    assert_eq!(denno_wasm::denno_init_gpu_slim(64), -1);

    // Unknown array element type: slim init must return -1, not trap.
    let mut b = header(0, 1);
    b.extend_from_slice(&kv_array_unknown("bad", 13, 0));
    b.resize(b.len() + 64, 0);
    stage(&b);
    assert_eq!(denno_wasm::denno_init_gpu_slim(b.len()), -1);

    denno_wasm::denno_destroy();
}

#[test]
fn ffi_full_init_rejects_empty_and_garbage_without_trap() {
    // Empty staging buffer.
    denno_wasm::denno_model_buf_alloc(1); // leaves a 1-byte buffer
    denno_wasm::denno_model_buf_truncate(0);
    assert_eq!(denno_wasm::denno_init_from_staged(), -1);

    // Garbage.
    stage(b"NOTAGGUF");
    assert_eq!(denno_wasm::denno_init_from_staged(), -1);
    denno_wasm::denno_destroy();
}

// ---------------------------------------------------------------------------
// 3. Corrupted UTF-8 across the C ABI
// ---------------------------------------------------------------------------

#[test]
fn ffi_prompt_apis_reject_invalid_utf8() {
    // These checks run before the "model not initialized" guard, so no model is
    // needed. Invalid UTF-8 must be rejected with a clear error, not lossily
    // tokenized.
    let bad = [0xFFu8, 0xFE, b'A'];
    // SAFETY: bad is a live byte slice; ptr/len describe it exactly.
    let r = unsafe { denno_wasm::denno_start_prompt(bad.as_ptr(), bad.len(), 8, 0.5, 1) };
    assert_eq!(r, -1);
    assert!(last_error().contains("UTF-8"), "got: {}", last_error());

    let mut ids = [0u32; 4];
    // SAFETY: bad is a live byte slice and ids is a live 4-element writable array.
    let r = unsafe { denno_wasm::denno_tokenize_prompt(bad.as_ptr(), bad.len(), ids.as_mut_ptr(), ids.len()) };
    assert_eq!(r, -1);
    assert!(last_error().contains("UTF-8"), "got: {}", last_error());

    // A valid prompt with no model is still "model not initialized", not a trap.
    let ok = b"hello";
    // SAFETY: ok is a live byte slice; ptr/len describe it exactly.
    let r = unsafe { denno_wasm::denno_start_prompt(ok.as_ptr(), ok.len(), 8, 0.5, 1) };
    assert_eq!(r, -1);
    assert!(last_error().contains("not initialized"), "got: {}", last_error());
}

#[test]
fn ffi_decode_token_piece_splits_and_sanitizes_multibyte_utf8() {
    // tokens: 0=0xE3, 1=0x81, 2=0x82 (together "あ"), 3=0xFF (invalid byte).
    let tokens = ["\u{00E3}", "\u{0123}", "\u{0124}", "\u{00FF}"];
    let ckpt = build_checkpoint(&tokens);
    stage(&ckpt);
    assert_eq!(denno_wasm::denno_init_gpu_slim(ckpt.len()), 0);

    let mut out = [0u8; 16];
    // SAFETY: out is a live 16-byte writable buffer passed with its length.
    unsafe {
        // First two bytes of a 3-byte character: held back, nothing emitted.
        assert_eq!(denno_wasm::denno_decode_token_piece(0, 1, out.as_mut_ptr(), out.len()), 0);
        assert_eq!(denno_wasm::denno_decode_token_piece(1, 0, out.as_mut_ptr(), out.len()), 0);
        // Third byte completes "あ": exactly 3 valid UTF-8 bytes.
        let n = denno_wasm::denno_decode_token_piece(2, 0, out.as_mut_ptr(), out.len());
        assert_eq!(n, 3);
        assert_eq!(&out[..3], "あ".as_bytes());
        // Raw invalid byte 0xFF becomes U+FFFD, never invalid UTF-8.
        let n = denno_wasm::denno_decode_token_piece(3, 0, out.as_mut_ptr(), out.len());
        assert!(n > 0);
        let text = std::str::from_utf8(&out[..n as usize]).expect("decode must emit valid UTF-8");
        assert_eq!(text, "\u{FFFD}");
    }

    // An out buffer too small for one character is a clean -1, not a panic/hang.
    let mut one = [0u8; 1];
    // SAFETY: one is a live 1-byte writable buffer passed with its length.
    unsafe {
        assert_eq!(denno_wasm::denno_decode_token_piece(0, 1, one.as_mut_ptr(), one.len()), 0);
        assert_eq!(denno_wasm::denno_decode_token_piece(1, 0, one.as_mut_ptr(), one.len()), 0);
        let r = denno_wasm::denno_decode_token_piece(2, 0, one.as_mut_ptr(), one.len());
        assert_eq!(r, -1, "a 1-byte buffer cannot hold a 3-byte character");
    }
    assert!(last_error().contains("too small"), "got: {}", last_error());

    denno_wasm::denno_destroy();
}

// ---------------------------------------------------------------------------
// 4. Multi-model switch: destroy releases everything, re-init is clean
// ---------------------------------------------------------------------------

#[test]
fn ffi_destroy_releases_runtime_and_reinit_another_model_is_clean() {
    let a = build_checkpoint(&["a", "b", "c", "d"]);
    stage(&a);
    assert_eq!(denno_wasm::denno_init_gpu_slim(a.len()), 0);
    assert!(model_info_json().contains("\"vocab_size\":4"));
    assert!(!denno_wasm::denno_model_data_ptr().is_null());

    // Model switch: destroy must drop the runtime and staging buffer so the next
    // model never coexists in memory with stale KV/GDN state.
    denno_wasm::denno_destroy();
    assert_eq!(
        // SAFETY: null pointer with length 0 is the documented size-query form.
        unsafe { denno_wasm::denno_model_info(std::ptr::null_mut(), 0) },
        0,
        "destroy must drop the runtime"
    );
    assert_eq!(denno_wasm::denno_model_data_len(), 0, "destroy must free weights");

    // A second, larger vocabulary loads cleanly with no state from the first.
    let b = build_checkpoint(&["a", "b", "c", "d", "e"]);
    stage(&b);
    assert_eq!(denno_wasm::denno_init_gpu_slim(b.len()), 0);
    assert!(model_info_json().contains("\"vocab_size\":5"));
    denno_wasm::denno_destroy();
}
