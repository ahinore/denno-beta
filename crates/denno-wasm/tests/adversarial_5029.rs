//! task 5029: adversarial CPU audit tests for `crates/denno-wasm`.
//!
//! Exercises malformed GGUF metadata/tensor bounds, k-quant dequantisation bounds,
//! degenerate logits in the sampler, UTF-8 stream edge cases, tokenizer behaviour
//! and C-ABI pointer/length safety. Every test asserts fail-closed behaviour
//! (an `Err`/sentinel, never a panic) where malformed input is supplied.

use std::collections::HashMap;

use denno_wasm::gguf::{GgufIndex, GgufVal, TensorInfo};
use denno_wasm::kquant::{
    bf16_to_f32, dequant_row_into, f16_to_f32_bits, f32_to_f16_bits, matvec_quant, GgmlType,
    QuantAct,
};
use denno_wasm::qwen35::ModelConfig;
use denno_wasm::sampler::Sampler;
use denno_wasm::tokenizer::{Tokenizer, Utf8Stream};

// ---------------------------------------------------------------------------
// GGUF builder helpers
// ---------------------------------------------------------------------------

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, v: u32) {
    push_str(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes()); // GgufVal type U32
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_u64(buf: &mut Vec<u8>, key: &str, v: u64) {
    push_str(buf, key);
    buf.extend_from_slice(&10u32.to_le_bytes()); // GgufVal type U64
    buf.extend_from_slice(&v.to_le_bytes());
}

fn header(ver: u32, n_tensors: u64, n_kv: u64) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&ver.to_le_bytes());
    b.extend_from_slice(&n_tensors.to_le_bytes());
    b.extend_from_slice(&n_kv.to_le_bytes());
    b
}

// ---------------------------------------------------------------------------
// GGUF parser: header / metadata robustness
// ---------------------------------------------------------------------------

#[test]
fn gguf_rejects_bad_magic_and_version() {
    assert!(GgufIndex::parse(b"NOPE\x02\x00\x00\x00").is_err());
    assert!(GgufIndex::parse(b"GGUF\x01\x00\x00\x00").is_err(), "v1 unsupported");
    assert!(GgufIndex::parse(b"GGUF\x09\x00\x00\x00").is_err(), "v9 unsupported");
    // Too short for magic.
    assert!(GgufIndex::parse(b"GG").is_err());
    // Empty.
    assert!(GgufIndex::parse(b"").is_err());
}

#[test]
fn gguf_rejects_excessive_header_counts() {
    let mut b = header(3, 200_000, 0);
    b.extend_from_slice(&[0u8; 8]);
    assert!(GgufIndex::parse(&b).is_err(), "tensor count cap");

    let mut b = header(3, 0, 200_000);
    b.extend_from_slice(&[0u8; 8]);
    assert!(GgufIndex::parse(&b).is_err(), "kv count cap");
}

#[test]
fn gguf_rejects_truncated_header_and_string() {
    // Header truncated mid n_kv.
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    assert!(GgufIndex::parse(&b).is_err());

    // kv string length claims 100 bytes but none present.
    let mut b = header(3, 0, 1);
    b.extend_from_slice(&100u64.to_le_bytes());
    assert!(GgufIndex::parse(&b).is_err());

    // String length beyond the 64 MiB cap must fail without allocating.
    let mut b = header(3, 0, 1);
    b.extend_from_slice(&(u64::MAX).to_le_bytes());
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("string too long"), "got {err}");
}

#[test]
fn gguf_rejects_unknown_value_type() {
    let mut b = header(3, 0, 1);
    push_str(&mut b, "k");
    b.extend_from_slice(&99u32.to_le_bytes()); // unknown vtype
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("unknown value type"), "got {err}");
}

#[test]
fn gguf_rejects_oversized_array_length() {
    let mut b = header(3, 0, 1);
    push_str(&mut b, "some.array");
    b.extend_from_slice(&9u32.to_le_bytes()); // array
    b.extend_from_slice(&8u32.to_le_bytes()); // element type string
    b.extend_from_slice(&5_000_000u64.to_le_bytes()); // > 4M cap
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("array too long"), "got {err}");
}

#[test]
fn gguf_rejects_zero_and_odd_and_huge_alignment() {
    for align in [0u32, 3u32, 7u32] {
        let mut b = header(3, 0, 1);
        push_kv_u32(&mut b, "general.alignment", align);
        let err = GgufIndex::parse(&b).unwrap_err();
        assert!(err.contains("invalid alignment"), "align={align} err={err}");
    }
    // Power-of-two but absurdly large (> 1<<30) must be rejected to avoid overflow.
    let mut b = header(3, 0, 1);
    push_kv_u64(&mut b, "general.alignment", 1u64 << 40);
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("invalid alignment"), "got {err}");
}

#[test]
fn gguf_rejects_invalid_tensor_ndims_and_dtype() {
    // nd = 0
    let mut b = header(3, 1, 0);
    push_str(&mut b, "t");
    b.extend_from_slice(&0u32.to_le_bytes()); // nd = 0
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("invalid tensor ndims"), "got {err}");

    // nd = 5 (> 4)
    let mut b = header(3, 1, 0);
    push_str(&mut b, "t");
    b.extend_from_slice(&5u32.to_le_bytes());
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("invalid tensor ndims"), "got {err}");

    // Unsupported dtype id 5 (Q4_2 style, not in our enum).
    let mut b = header(3, 1, 0);
    push_str(&mut b, "t");
    b.extend_from_slice(&1u32.to_le_bytes()); // nd = 1
    b.extend_from_slice(&32u64.to_le_bytes()); // dim0
    b.extend_from_slice(&5u32.to_le_bytes()); // ty id 5
    b.extend_from_slice(&0u64.to_le_bytes()); // rel offset
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("unsupported ggml dtype"), "got {err}");
}

#[test]
fn gguf_rejects_tensor_beyond_file_end() {
    // A single F32 tensor of 32 elems (128 bytes) with an empty data section.
    let mut b = header(3, 1, 0);
    push_str(&mut b, "t");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&32u64.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes()); // F32
    b.extend_from_slice(&0u64.to_le_bytes());
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(
        err.contains("exceeds file len") || err.contains("data_offset"),
        "got {err}"
    );
}

#[test]
fn gguf_rejects_bad_row_dims_for_quant_type() {
    // Q4_0 needs dim0.is_multiple_of(32); 33 must fail via row_bytes -> None.
    let mut b = header(3, 1, 0);
    push_str(&mut b, "t");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&33u64.to_le_bytes());
    b.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
    b.extend_from_slice(&0u64.to_le_bytes());
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    let err = GgufIndex::parse(&b).unwrap_err();
    assert!(err.contains("invalid row dims"), "got {err}");
}

#[test]
fn gguf_accepts_minimal_valid_empty_file() {
    // Version 3, no tensors, no kv, padded to the default 32-byte data alignment.
    let mut b = header(3, 0, 0);
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    let idx = GgufIndex::parse(&b).expect("minimal header parses");
    assert!(idx.tensors.is_empty());
    assert_eq!(idx.data_offset, 32);
    assert!(idx.tensor("missing").is_err());
    assert_eq!(idx.get_u64("nope"), None);
    assert_eq!(idx.get_f32("nope"), None);
    assert_eq!(idx.get_str("nope"), None);
}

// ---------------------------------------------------------------------------
// k-quant: f16 conversion + dequantisation of every block type must not panic
// ---------------------------------------------------------------------------

#[test]
fn f16_bit_conversion_edge_cases() {
    // Zero / negative zero.
    assert_eq!(f16_to_f32_bits(0x0000), 0.0);
    assert!(f16_to_f32_bits(0x8000).is_sign_negative());
    // Smallest positive subnormal.
    let sub = f16_to_f32_bits(0x0001);
    assert!(sub > 0.0 && sub < 1e-4);
    // +Inf / -Inf.
    assert!(f16_to_f32_bits(0x7c00).is_infinite());
    assert!(f16_to_f32_bits(0xfc00).is_infinite() && f16_to_f32_bits(0xfc00).is_sign_negative());
    // NaN stays NaN.
    assert!(f16_to_f32_bits(0x7e00).is_nan());
    // f32 -> f16 saturation to infinity for very large values.
    assert!(f16_to_f32_bits(f32_to_f16_bits(1.0e30)).is_infinite());
    // bf16 truncation of 1.0 == 0x3f80 << 16.
    assert_eq!(bf16_to_f32(&0x3f80u16.to_le_bytes()), 1.0);
}

#[test]
fn dequant_zero_block_never_panics_for_every_type() {
    let types = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ];
    for ty in types {
        let raw = vec![0u8; ty.type_size()];
        let mut out = vec![0.0f32; ty.blck_size()];
        dequant_row_into(ty, &raw, &mut out);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "type {ty:?} produced non-finite output"
        );
        // A zeroed block (d = 0) must dequantise to exact zeros for every type.
        assert!(
            out.iter().all(|v| *v == 0.0),
            "type {ty:?} non-zero from zero block: {out:?}"
        );
    }
}

#[test]
fn matvec_f32_matches_manual_dot() {
    let k = 8usize;
    let x: Vec<f32> = (0..k).map(|i| i as f32 * 0.5 - 1.0).collect();
    let mut raw = Vec::new();
    for i in 0..k {
        raw.extend_from_slice(&(i as f32 + 0.25).to_le_bytes());
    }
    let mut qa = QuantAct::new(k);
    let mut out = [0.0f32; 1];
    matvec_quant(GgmlType::F32, &raw, k, 1, &x, &mut qa, &mut out);
    let expected: f32 = (0..k).map(|i| (i as f32 + 0.25) * x[i]).sum();
    assert!((out[0] - expected).abs() < 1e-4, "{} vs {}", out[0], expected);
}

#[test]
fn matvec_q4k_zero_weights_is_zero() {
    let k = 256usize;
    let raw = vec![0u8; GgmlType::Q4K.type_size()]; // one zero block
    let x = vec![1.0f32; k];
    let mut qa = QuantAct::new(k);
    let mut out = [0.0f32; 1];
    matvec_quant(GgmlType::Q4K, &raw, k, 1, &x, &mut qa, &mut out);
    assert_eq!(out[0], 0.0);
}

#[test]
fn quant_act_handles_short_and_zero_vectors() {
    let mut qa = QuantAct::new(64);
    qa.quantize(&[]); // no panic on empty
    qa.quantize(&[1.0, -1.0, 0.5]); // < 32 elements: no block, no panic
    qa.quantize(&vec![0.0f32; 64]);
    assert!(qa.ds.iter().all(|d| d.is_finite()));
}

// ---------------------------------------------------------------------------
// Sampler: degenerate logits must never panic
// ---------------------------------------------------------------------------

#[test]
fn sampler_empty_and_all_nan_logits() {
    let mut s = Sampler::new(1);
    assert_eq!(s.sample(&mut [], &[], 1.0, 5, 0.9, 1.0), 0);

    let mut logits = vec![f32::NAN; 16];
    let t = s.sample(&mut logits, &[], 0.7, 5, 0.9, 1.0);
    assert!((t as usize) < 16, "sampled {t} out of range");

    // Infinities are ignored by the greedy path.
    let mut logits = vec![f32::INFINITY, 1.0, f32::NEG_INFINITY, 2.0];
    let t = s.sample(&mut logits, &[], 0.0, 1, 1.0, 1.0);
    assert_eq!(t, 3, "greedy must pick finite max (idx 3)");
}

#[test]
fn sampler_out_of_range_history_and_extreme_params() {
    let mut s = Sampler::new(42);
    let mut logits = vec![0.1f32, 0.2, 0.3, 0.4];
    // History token ids far beyond vocab must be ignored, not panic.
    let t = s.sample(&mut logits, &[9999, u32::MAX], 0.8, 0, 0.5, 5.0);
    assert!((t as usize) < 4);

    // NaN temperature falls back to greedy; NaN top_p uses default.
    let mut logits = vec![1.0f32, 5.0, 2.0];
    let t = s.sample(&mut logits, &[], f32::NAN, 32, f32::NAN, 1.0);
    assert_eq!(t, 1);

    // temperature just above threshold with huge top_k clamps internally.
    let mut logits = vec![1.0f32; 300];
    logits[7] = 100.0;
    let t = s.sample(&mut logits, &[], 0.5, 10_000, 0.9, 1.0);
    assert!((t as usize) < 300);
}

#[test]
fn sampler_is_deterministic_for_seed() {
    let mut a = Sampler::new(1234);
    let mut b = Sampler::new(1234);
    let mut la = vec![0.5f32; 64];
    let mut lb = vec![0.5f32; 64];
    for _ in 0..8 {
        assert_eq!(
            a.sample(&mut la, &[], 1.0, 16, 0.9, 1.0),
            b.sample(&mut lb, &[], 1.0, 16, 0.9, 1.0)
        );
    }
}

// ---------------------------------------------------------------------------
// Tokenizer: UTF-8 streaming + tiny-vocab BPE
// ---------------------------------------------------------------------------

#[test]
fn utf8_stream_splits_multibyte_across_every_boundary() {
    for text in ["念能力の秘密", "日本語テキスト", "aé漢🙂z"] {
        let bytes = text.as_bytes();
        for split in 0..=bytes.len() {
            let mut st = Utf8Stream::default();
            let mut acc = String::new();
            acc.push_str(&st.push(&bytes[..split]));
            acc.push_str(&st.push(&bytes[split..]));
            acc.push_str(&st.flush());
            assert_eq!(acc, text, "split at {split}");
        }
    }
}

#[test]
fn utf8_stream_handles_invalid_and_incomplete_bytes() {
    let mut st = Utf8Stream::default();
    let out = st.push(&[0xff, 0xfe, b'A']);
    assert!(out.ends_with('A'), "got {out:?}");
    assert!(out.contains('\u{FFFD}'), "invalid bytes replaced");

    // Incomplete 3-byte sequence held back, then completed.
    let mut st = Utf8Stream::default();
    let e = "€".as_bytes(); // 3 bytes
    let first = st.push(&e[..2]);
    assert!(first.is_empty(), "incomplete must be held back: {first:?}");
    let rest = st.push(&e[2..]);
    assert_eq!(rest, "€");

    // Flush of a dangling incomplete sequence yields a replacement, not a panic.
    let mut st = Utf8Stream::default();
    let _ = st.push(&[0xE2, 0x82]);
    let flushed = st.flush();
    assert!(!flushed.is_empty());

    // clear() resets pending state.
    let mut st = Utf8Stream::default();
    let _ = st.push(&[0xE2]);
    st.clear();
    assert_eq!(st.push(b"ok"), "ok");
}

fn tiny_tokenizer() -> Tokenizer {
    let mut kv: HashMap<String, GgufVal> = HashMap::new();
    kv.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufVal::StrArray(vec![
            "a".to_string(),
            "b".to_string(),
            "ab".to_string(),
            "<|im_end|>".to_string(),
        ]),
    );
    kv.insert(
        "tokenizer.ggml.merges".to_string(),
        GgufVal::StrArray(vec!["a b".to_string()]),
    );
    kv.insert(
        "tokenizer.ggml.eos_token_id".to_string(),
        GgufVal::U32(3),
    );
    let gguf = GgufIndex {
        kv,
        tensors: HashMap::new(),
        data_offset: 0,
    };
    Tokenizer::from_gguf(&gguf).expect("tiny tokenizer")
}

#[test]
fn tokenizer_requires_tokens_metadata() {
    let gguf = GgufIndex {
        kv: HashMap::new(),
        tensors: HashMap::new(),
        data_offset: 0,
    };
    assert!(Tokenizer::from_gguf(&gguf).is_err());
}

#[test]
fn tokenizer_bpe_and_special_tokens() {
    let tok = tiny_tokenizer();
    assert_eq!(tok.vocab_size(), 4);
    // "ab" merges into a single token id 2.
    assert_eq!(tok.encode("ab"), vec![2]);
    // Special token recognised verbatim.
    assert_eq!(tok.encode("<|im_end|>"), vec![3]);
    // Decode round-trips normal tokens; special tokens decode to nothing.
    assert_eq!(tok.decode_ids(&[2]), "ab");
    assert_eq!(tok.decode_ids(&[3]), "");
    // Unknown token id decodes to empty, not a panic.
    assert_eq!(tok.decode_ids(&[999]), "");
    assert!(tok.is_stop_id(3));
    assert!(!tok.is_stop_id(0));
    // Empty input encodes to empty.
    assert!(tok.encode("").is_empty());
}

// ---------------------------------------------------------------------------
// ModelConfig: degenerate metadata must fail closed (no div-by-zero / OOB)
// ---------------------------------------------------------------------------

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

#[test]
fn model_config_accepts_default_shape() {
    let cfg = ModelConfig::from_gguf(&config_gguf(&[])).expect("default config valid");
    assert_eq!(cfg.n_layer, 24);
    assert_eq!(cfg.n_embd, 1024);
    assert_eq!(cfg.n_head % cfg.n_kv_head, 0);
}

#[test]
fn model_config_rejects_degenerate_counts() {
    let bad: &[(&str, u64)] = &[
        ("qwen35.attention.head_count_kv", 0),
        ("qwen35.attention.head_count", 0),
        ("qwen35.attention.key_length", 0),
        ("qwen35.ssm.group_count", 0),
        ("qwen35.ssm.time_step_rank", 0),
        ("qwen35.ssm.state_size", 0),
        ("qwen35.ssm.conv_kernel", 0),
        ("qwen35.block_count", 0),
        ("qwen35.embedding_length", 0),
    ];
    for (k, v) in bad {
        let gguf = config_gguf(&[(k, *v)]);
        assert!(
            ModelConfig::from_gguf(&gguf).is_err(),
            "expected rejection for {k}={v}"
        );
    }
}

#[test]
fn model_config_rejects_indivisible_heads_and_bad_rope() {
    // n_head must be divisible by n_kv_head.
    let gguf = config_gguf(&[
        ("qwen35.attention.head_count", 8),
        ("qwen35.attention.head_count_kv", 3),
    ]);
    assert!(ModelConfig::from_gguf(&gguf).is_err());

    // rope dim must be even and <= head_dim.
    let gguf = config_gguf(&[("qwen35.rope.dimension_count", 63)]);
    assert!(ModelConfig::from_gguf(&gguf).is_err());
    let gguf = config_gguf(&[
        ("qwen35.attention.key_length", 64),
        ("qwen35.rope.dimension_count", 128),
    ]);
    assert!(ModelConfig::from_gguf(&gguf).is_err());
}

#[test]
fn model_config_rejects_unknown_architecture() {
    let mut kv: HashMap<String, GgufVal> = HashMap::new();
    kv.insert(
        "general.architecture".to_string(),
        GgufVal::Str("gpt2".to_string()),
    );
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
    let gguf = GgufIndex {
        kv,
        tensors,
        data_offset: 0,
    };
    assert!(ModelConfig::from_gguf(&gguf).is_err());
}

#[test]
fn model_config_accepts_standard_transformer_architectures() {
    // qwen2/llama/qwen3 are plain full-attention Transformers with NeoX RoPE;
    // qwen3 additionally carries per-head QK-norm. None have the qwen35 gate.
    for (arch, expect_qk_norm) in [("qwen2", false), ("llama", false), ("qwen3", true)] {
        let mut kv: HashMap<String, GgufVal> = HashMap::new();
        kv.insert(
            "general.architecture".to_string(),
            GgufVal::Str(arch.to_string()),
        );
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
        let gguf = GgufIndex {
            kv,
            tensors,
            data_offset: 0,
        };
        let cfg = ModelConfig::from_gguf(&gguf).unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert_eq!(cfg.arch, arch);
        assert!(!cfg.has_attn_gate, "{arch} must not have an attn output gate");
        assert_eq!(cfg.has_qk_norm, expect_qk_norm, "{arch} qk_norm flag");
        assert!(cfg.rope_neox, "{arch} must use NeoX split-half RoPE");
        // n_rot defaults to head_dim for NeoX families.
        assert_eq!(cfg.n_rot, cfg.head_dim, "{arch} n_rot default");
    }
}

#[test]
fn model_config_qwen35_keeps_gate_qknorm_and_interleaved_rope() {
    let cfg = ModelConfig::from_gguf(&config_gguf(&[])).expect("qwen35 default config");
    assert_eq!(cfg.arch, "qwen35");
    assert!(cfg.has_attn_gate);
    assert!(cfg.has_qk_norm);
    assert!(!cfg.rope_neox);
    assert_eq!(cfg.n_rot, 64);
}

// ---------------------------------------------------------------------------
// C-ABI: null pointers / uninitialised runtime must fail closed
// ---------------------------------------------------------------------------

#[test]
fn cabi_destroy_clears_runtime_and_staging() {
    // After dropping the runtime there is no model data and no engine state.
    denno_wasm::denno_destroy();
    assert_eq!(denno_wasm::denno_model_data_len(), 0);
    assert!(denno_wasm::denno_model_data_ptr().is_null());
    // Idempotent: a second destroy with nothing loaded must not panic.
    denno_wasm::denno_destroy();
}

#[test]
fn cabi_alloc_dealloc_roundtrip() {
    let ptr = denno_wasm::denno_alloc(64);
    assert!(!ptr.is_null());
    // SAFETY: `ptr` came from `denno_alloc(64)` and is freed exactly once here.
    unsafe { denno_wasm::denno_dealloc(ptr, 64) };
}

#[test]
fn cabi_functions_fail_closed_without_runtime() {
    // SAFETY: all pointers below are null and lengths are zero, which every export
    // explicitly guards against before dereferencing.
    unsafe {
        assert_eq!(denno_wasm::denno_start_prompt(std::ptr::null(), 0, 16, 0.5, 1), -1);
        assert_eq!(denno_wasm::denno_set_needles(std::ptr::null(), 0), -1);
        assert_eq!(denno_wasm::denno_read_layer_rms(std::ptr::null_mut(), 0), 0);
        assert_eq!(denno_wasm::denno_read_controls(std::ptr::null_mut(), 0), 0);
        assert_eq!(denno_wasm::denno_read_refusal_dirs(std::ptr::null_mut(), 0), 0);
        assert_eq!(denno_wasm::denno_model_info(std::ptr::null_mut(), 0), 0);
        assert_eq!(denno_wasm::denno_gpu_manifest(std::ptr::null_mut(), 0), -1);
        assert_eq!(denno_wasm::denno_embed_row(0, std::ptr::null_mut(), 0), -1);
        assert_eq!(denno_wasm::denno_tokenize_prompt(std::ptr::null(), 0, std::ptr::null_mut(), 0), 0);
        assert_eq!(denno_wasm::denno_decode_step(std::ptr::null_mut(), 0), -1);
        assert_eq!(denno_wasm::denno_decode_token_piece(0, 0, std::ptr::null_mut(), 0), -1);
        assert_eq!(denno_wasm::denno_prefill_step(4), -1);
    }
    assert_eq!(denno_wasm::denno_model_data_len(), 0);
    assert!(denno_wasm::denno_model_data_ptr().is_null());
}

#[test]
fn cabi_invalid_utf8_prompt_is_rejected() {
    let bad = [0xffu8, 0xfe, 0xfd];
    // SAFETY: `bad` is a valid readable 3-byte buffer passed with its true length.
    unsafe {
        assert_eq!(
            denno_wasm::denno_start_prompt(bad.as_ptr(), bad.len(), 8, 0.5, 1),
            -1
        );
        assert_eq!(
            denno_wasm::denno_tokenize_prompt(bad.as_ptr(), bad.len(), std::ptr::null_mut(), 0),
            -1
        );
    }
}

#[test]
fn cabi_last_error_reports_message() {
    // Trigger an error (empty staging -> init fails) and read it back.
    let _ = denno_wasm::denno_init_from_staged();
    let mut buf = [0u8; 128];
    // SAFETY: `buf` is a valid writable 128-byte buffer passed with its true length.
    let n = unsafe { denno_wasm::denno_last_error(buf.as_mut_ptr(), buf.len()) };
    assert!(n > 0);
    let msg = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
    assert!(msg.contains("empty"), "got {msg}");
}

#[test]
fn cabi_model_buf_alloc_zero_bytes_is_handled() {
    let ptr = denno_wasm::denno_model_buf_alloc(0);
    // Zero-length reservation must not be treated as a usable model buffer.
    let _ = ptr;
    assert_eq!(denno_wasm::denno_init_from_staged(), -1);
}

#[test]
fn cabi_model_buf_grow_preserves_prefix_across_reallocation() {
    // Streaming a model of unknown length: grow in doubling steps, keep the prefix.
    let p0 = denno_wasm::denno_model_buf_grow(1024);
    assert!(!p0.is_null());
    // SAFETY: `p0` points at >= 1024 writable bytes returned by the grow export.
    unsafe {
        for i in 0..1024 {
            *p0.add(i) = (i % 251) as u8;
        }
    }
    let p1 = denno_wasm::denno_model_buf_grow(8192);
    assert!(!p1.is_null());
    // SAFETY: `p1` points at >= 8192 readable bytes owned by the staging buffer.
    unsafe {
        for i in 0..1024 {
            assert_eq!(*p1.add(i), (i % 251) as u8, "prefix byte {i} lost on grow");
        }
        // The appended tail must be zero-initialised.
        for i in 1024..8192 {
            assert_eq!(*p1.add(i), 0, "tail byte {i} not zeroed");
        }
    }
    // A request smaller than the current length must not move or shrink the buffer.
    let p2 = denno_wasm::denno_model_buf_grow(64);
    assert_eq!(p2, p1);
}

#[test]
fn cabi_release_weights_for_gpu_without_runtime_frees_nothing() {
    // No runtime loaded: the release export must be a safe no-op (never panic),
    // and the CPU entry points must still fail closed with "not initialized".
    denno_wasm::denno_destroy();
    assert_eq!(denno_wasm::denno_release_weights_for_gpu(), 0);
    // SAFETY: null pointers with zero lengths are guarded by every export.
    unsafe {
        assert_eq!(denno_wasm::denno_start_prompt(std::ptr::null(), 0, 16, 0.5, 1), -1);
    }
    assert_eq!(denno_wasm::denno_prefill_step(1), -1);
    assert_eq!(denno_wasm::denno_model_data_len(), 0);
}

