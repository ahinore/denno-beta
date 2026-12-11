//! task 6635: header-only (`slim`) init for an UNTIED-embedding qwen2 layout
//! whose small resident f32 tensors are stored past the header prefix.
//!
//! On a real TinySwallow-1.5B / Qwen3.5-0.8B GGUF the norms / biases / conv1d
//! weights are frequently written near the END of the file, far beyond any
//! 16-64 MiB header prefix. The previous slim constructor returned
//! `NeedMore(end)` for those, and when `end` exceeded the worker's prefix cap the
//! JS side surfaced a bare "unknown wasm error". These tests pin the new
//! contract: header-only init always succeeds, the deferred f32 bodies are listed
//! in the manifest (`pending_f32`), and streaming them back in through
//! `fill_pending_f32` / `denno_stage_f32_tensor` restores the exact resident
//! constants.

use denno_wasm::gguf::GgufIndex;
use denno_wasm::kquant::GgmlType;
use denno_wasm::qwen35::Qwen35Engine;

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

enum Kv<'a> {
    U64(&'a str, u64),
    Str(&'a str, &'a str),
    StrArr(&'a str, &'a [&'a str]),
}

/// GGUF v3 with F32 tensors; `data_offset` is 32-byte aligned. A deterministic
/// non-zero fill byte pattern is written so a fill round-trip can be compared
/// against the resident vector exactly.
fn build_gguf(kv: &[Kv<'_>], tensors: &[(&str, &[u64])]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for entry in kv {
        match entry {
            Kv::U64(k, v) => {
                push_str(&mut b, k);
                b.extend_from_slice(&10u32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Str(k, s) => {
                push_str(&mut b, k);
                b.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut b, s);
            }
            Kv::StrArr(k, arr) => {
                push_str(&mut b, k);
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&8u32.to_le_bytes());
                b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in *arr {
                    push_str(&mut b, s);
                }
            }
        }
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
    // Deterministic f32 body: value i as f32 so a dequant round-trip is exact.
    for i in 0..total / 4 {
        b.extend_from_slice(&(i as f32).to_le_bytes());
    }
    b
}

/// A tiny UNTIED-embedding qwen2 checkpoint: one full-attention layer, separate
/// `output.weight` (lm_head) so `embed.off != lm_head.off`.
fn tiny_untied_qwen2() -> Vec<u8> {
    let kv: &[Kv<'_>] = &[
        Kv::Str("general.architecture", "qwen2"),
        Kv::U64("qwen2.block_count", 1),
        Kv::U64("qwen2.embedding_length", 8),
        Kv::U64("qwen2.feed_forward_length", 16),
        Kv::U64("qwen2.attention.head_count", 2),
        Kv::U64("qwen2.attention.head_count_kv", 1),
        Kv::U64("qwen2.attention.key_length", 4),
        Kv::U64("qwen2.rope.dimension_count", 4),
        Kv::StrArr("tokenizer.ggml.tokens", &["a", "b", "c", "d"]),
    ];
    let tensors: &[(&str, &[u64])] = &[
        ("token_embd.weight", &[8, 4]),
        ("output.weight", &[8, 4]),
        ("output_norm.weight", &[8]),
        ("blk.0.attn_norm.weight", &[8]),
        ("blk.0.ffn_norm.weight", &[8]),
        ("blk.0.attn_q.weight", &[8, 8]),
        ("blk.0.attn_k.weight", &[8, 4]),
        ("blk.0.attn_v.weight", &[8, 4]),
        ("blk.0.attn_output.weight", &[8, 8]),
        ("blk.0.ffn_gate.weight", &[8, 16]),
        ("blk.0.ffn_up.weight", &[8, 16]),
        ("blk.0.ffn_down.weight", &[16, 8]),
    ];
    build_gguf(kv, tensors)
}

#[test]
fn untied_qwen2_header_only_init_defers_and_fills_f32_bodies() {
    let full = tiny_untied_qwen2();
    let gguf = GgufIndex::parse(&full).expect("parse");
    let data_offset = gguf.data_offset;
    // Untied: embed and lm_head are distinct tensors.
    let emb = gguf.tensor("token_embd.weight").unwrap();
    let head = gguf.tensor("output.weight").unwrap();
    assert_ne!(emb.byte_offset, head.byte_offset, "test model must be untied");

    // Header prefix only: every f32 body lies past it.
    let mut engine = Qwen35Engine::new_gpu_slim(full[..data_offset].to_vec(), &gguf)
        .expect("untied header-only slim build must succeed");
    assert!(engine.slim_weights_only);
    assert!(
        !engine.pending_f32.is_empty(),
        "untied header-only init must defer the f32 bodies"
    );
    let manifest = engine.gpu_manifest_json();
    assert!(manifest.contains("\"kind\":\"full\""), "full layer missing: {manifest}");
    assert!(manifest.contains("\"pending_f32\":["), "pending list missing: {manifest}");

    // The raw embed body is NOT resident, so the CPU embed fallback fails closed
    // (this is exactly why the untied GPU path streams rows instead).
    let mut row = vec![0.0f32; 8];
    assert_eq!(engine.embed_row_into(0, &mut row), 0);

    // Stream every pending f32 body back in and verify the resident constants
    // match the deterministic on-disk values.
    let pending: Vec<(String, usize, usize)> = engine
        .pending_f32
        .iter()
        .map(|p| (p.name.clone(), p.off, p.len))
        .collect();
    for (name, off, len) in &pending {
        engine
            .fill_pending_f32(name, &full[*off..*off + *len])
            .expect("fill pending f32");
    }
    // `output_norm.weight` is the first f32 tensor body in file order; its
    // resident values must equal the deterministic on-disk f32s.
    let (name, off, len) = pending
        .iter()
        .find(|(n, _, _)| n == "output_norm.weight")
        .cloned()
        .expect("output_norm.weight must be pending");
    let expected: Vec<f32> = (0..len / 4)
        .map(|i| f32::from_le_bytes(full[off + i * 4..off + i * 4 + 4].try_into().unwrap()))
        .collect();
    // Read the resident vector back through the public manifest pointer.
    let ptr = pending_ptr(&engine.gpu_manifest_json(), &name).expect("ptr in manifest");
    // SAFETY: the manifest advertises a live f32 buffer owned by `engine`; reading
    // `expected.len()` elements from it is in bounds (that is the tensor's size).
    let got = unsafe { std::slice::from_raw_parts(ptr as *const f32, expected.len()) };
    assert_eq!(got, expected.as_slice(), "resident {name} must match on-disk bytes");
}

/// Extract the `ptr` for a named pending tensor from the manifest JSON.
fn pending_ptr(json: &str, name: &str) -> Option<usize> {
    let needle = format!("\"name\":\"{name}\"");
    let i = json.find(&needle)?;
    let tail = &json[i..];
    let k = "\"ptr\":";
    let p = tail.find(k)? + k.len();
    let rest = &tail[p..];
    let end = rest.find(|c: char| !c.is_ascii_digit())?;
    rest[..end].parse().ok()
}
