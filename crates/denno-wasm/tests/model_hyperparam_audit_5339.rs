//! Task 5339: CPU-only adversarial audit of GGUF hyperparameter validation in
//! `denno-wasm` (`ModelConfig::from_gguf`).
//!
//! Browser users can load an arbitrary local `.gguf`, so every metadata field is
//! attacker-controlled. Zero heads / kv_heads / layers / vocab / head_dim, a
//! non-divisible GQA head count, an out-of-range RoPE width, and giant u64 values
//! (including ones that would truncate under a wasm32 `as usize`) must all fail
//! closed with a clean `Err` before any scratch allocation or division.

use denno_wasm::gguf::{GgufIndex, GgufVal, TensorInfo};
use denno_wasm::kquant::GgmlType;
use denno_wasm::qwen35::ModelConfig;
use std::collections::HashMap;

/// Build a metadata-only `GgufIndex` (no file bytes needed by `from_gguf`).
fn config_gguf(overrides: &[(&str, u64)], emb_dims: [u64; 2]) -> GgufIndex {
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
            dims: emb_dims.to_vec(),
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

fn default_gguf() -> GgufIndex {
    config_gguf(&[], [1024, 248320])
}

// ---------------------------------------------------------------------------
// 1. Healthy metadata still loads
// ---------------------------------------------------------------------------

#[test]
fn model_config_accepts_healthy_defaults() {
    let cfg = ModelConfig::from_gguf(&default_gguf()).expect("healthy config");
    assert_eq!(cfg.n_layer, 24);
    assert_eq!(cfg.n_embd, 1024);
    assert_eq!(cfg.n_head, 8);
    assert_eq!(cfg.n_kv_head, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.n_rot, 64);
    assert_eq!(cfg.vocab_size, 248320);
}

// ---------------------------------------------------------------------------
// 2. Zero dimensions: each divisor / stride fails closed
// ---------------------------------------------------------------------------

#[test]
fn model_config_rejects_each_zero_dimension() {
    let cases: &[(&str, u64)] = &[
        ("qwen35.block_count", 0),
        ("qwen35.embedding_length", 0),
        ("qwen35.feed_forward_length", 0),
        ("qwen35.attention.head_count", 0),
        ("qwen35.attention.head_count_kv", 0),
        ("qwen35.attention.key_length", 0),
        ("qwen35.rope.dimension_count", 0),
        ("qwen35.ssm.conv_kernel", 0),
        ("qwen35.ssm.state_size", 0),
        ("qwen35.ssm.group_count", 0),
        ("qwen35.ssm.time_step_rank", 0),
    ];
    for (k, v) in cases {
        let gguf = config_gguf(&[(k, *v)], [1024, 248320]);
        assert!(
            ModelConfig::from_gguf(&gguf).is_err(),
            "expected rejection for {k}={v}"
        );
    }

    // Zero vocabulary comes from the embedding tensor's second dim.
    let gguf = config_gguf(&[], [1024, 0]);
    assert!(
        ModelConfig::from_gguf(&gguf).is_err(),
        "zero vocab must be rejected"
    );
}

// ---------------------------------------------------------------------------
// 3. Misaligned GQA head counts
// ---------------------------------------------------------------------------

#[test]
fn model_config_rejects_non_divisible_gqa_heads() {
    for (heads, kv) in [(6u64, 4u64), (3, 2), (5, 2), (7, 4)] {
        let gguf = config_gguf(
            &[
                ("qwen35.attention.head_count", heads),
                ("qwen35.attention.head_count_kv", kv),
            ],
            [1024, 248320],
        );
        let err = ModelConfig::from_gguf(&gguf).expect_err("non-divisible GQA must fail");
        assert!(
            err.contains("not divisible"),
            "unexpected error for heads={heads} kv={kv}: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. RoPE width outside 1..=head_dim
// ---------------------------------------------------------------------------

#[test]
fn model_config_rejects_bad_rope_width() {
    // rope.dimension_count must be even and <= head_dim.
    for n_rot in [2u64, 4, 128, 130] {
        // head_dim defaults to 256, so 2/4/128 are valid and must pass the rope
        // check (the config may still fail later for an unrelated reason only if
        // metadata is otherwise broken, which it is not here).
        let gguf = config_gguf(&[("qwen35.rope.dimension_count", n_rot)], [1024, 248320]);
        let res = ModelConfig::from_gguf(&gguf);
        assert!(res.is_ok(), "n_rot={n_rot} should be accepted: {res:?}");
    }
    for n_rot in [1u64, 3, 255, 257, 1 << 20] {
        let gguf = config_gguf(&[("qwen35.rope.dimension_count", n_rot)], [1024, 248320]);
        let err = ModelConfig::from_gguf(&gguf).expect_err("bad rope width must fail");
        assert!(
            err.contains("rope.dimension_count") || err.contains("safety limit"),
            "unexpected error for n_rot={n_rot}: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Giant metadata (including u64 values that would truncate on wasm32)
// ---------------------------------------------------------------------------

#[test]
fn model_config_rejects_giant_metadata() {
    let giant: &[(&str, u64)] = &[
        ("qwen35.block_count", 1 << 40),
        ("qwen35.embedding_length", 1 << 40),
        ("qwen35.feed_forward_length", 1 << 40),
        ("qwen35.attention.head_count", 1 << 24),
        ("qwen35.attention.head_count_kv", 1 << 24),
        ("qwen35.attention.key_length", 1 << 24),
        ("qwen35.rope.dimension_count", 1 << 40),
        ("qwen35.ssm.conv_kernel", 1 << 20),
        ("qwen35.ssm.state_size", 1 << 24),
        ("qwen35.ssm.group_count", 1 << 24),
        ("qwen35.ssm.time_step_rank", 1 << 24),
        ("qwen35.ssm.inner_size", 1 << 40),
    ];
    for (k, v) in giant {
        let gguf = config_gguf(&[(k, *v)], [1024, 248320]);
        assert!(
            ModelConfig::from_gguf(&gguf).is_err(),
            "expected rejection for {k}={v}"
        );
    }

    // Values that do not fit usize at all (the wasm32 truncation class).
    for (k, v) in [
        ("qwen35.block_count", u64::MAX),
        ("qwen35.rope.dimension_count", u64::MAX),
        ("qwen35.attention.head_count", u64::MAX),
    ] {
        let gguf = config_gguf(&[(k, v)], [1024, 248320]);
        assert!(
            ModelConfig::from_gguf(&gguf).is_err(),
            "expected rejection for {k}={v}"
        );
    }
}

#[test]
fn model_config_rejects_giant_vocab_dim() {
    let gguf = config_gguf(&[], [1024, u64::MAX]);
    let err = ModelConfig::from_gguf(&gguf).expect_err("giant vocab dim must fail");
    assert!(
        err.contains("vocab") || err.contains("exceeds usize"),
        "unexpected error: {err}"
    );
}

#[test]
fn model_config_rejects_kv_cache_product_over_budget() {
    // Individually legal dims whose product with the fixed 1536-token context
    // would size a multi-GB KV mirror. heads == kv keeps GQA divisibility valid.
    let gguf = config_gguf(
        &[
            ("qwen35.attention.head_count", 4096),
            ("qwen35.attention.head_count_kv", 4096),
            ("qwen35.attention.key_length", 256),
        ],
        [1024, 248320],
    );
    let err = ModelConfig::from_gguf(&gguf).expect_err("giant KV product must fail");
    assert!(
        err.contains("kv cache dim"),
        "unexpected error: {err}"
    );
}
