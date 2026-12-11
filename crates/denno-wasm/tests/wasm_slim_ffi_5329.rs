//! task 5329: adversarial CPU audit of the `crates/denno-wasm` header-only
//! (`slim`) WebGPU init path and the zero-panic WASM FFI boundary.
//!
//! The JS worker (task 6350) stages only a GGUF *header prefix* and calls
//! `denno_init_gpu_slim(header_len)`, which must parse the header without the
//! tensor bodies, keep the small resident f32 tensors, and report a positive
//! "stage at least N bytes" hint when a required tensor is not yet present.
//! None of this may panic/trap the WebAssembly instance: an unwinding panic in an
//! `extern "C"` export aborts the whole worker.
//!
//! These tests pin the contract for:
//! 1. `GgufIndex::parse_header_only` — full header validation without requiring
//!    tensor bodies, and clean `Err` (never panic) on truncated/garbage input.
//! 2. `Qwen35Engine::new_gpu_slim` — `NeedMore(end)` on a short prefix, a working
//!    manifest on the full buffer, fail-closed CPU forward, and out-of-range token
//!    ids that clamp instead of indexing OOB.
//! 3. `denno_init_gpu_slim` and the other FFI setters — invalid lengths, bad
//!    magic, `u32::MAX` token ids and NaN/Inf needle payloads all return an error
//!    code instead of trapping.

use denno_wasm::gguf::{GgufIndex, GgufVal};
use denno_wasm::kquant::GgmlType;
use denno_wasm::qwen35::{Qwen35Engine, SlimError};
use denno_wasm::tokenizer::Tokenizer;

// ---------------------------------------------------------------------------
// Minimal but fully valid Qwen3.5 hybrid (GDN) checkpoint builder, F32 tensors.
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

enum Kv<'a> {
    U64(&'a str, u64),
    Str(&'a str, &'a str),
    StrArr(&'a str, &'a [&'a str]),
}

/// Build a GGUF v3 file with F32 tensors. `data_offset` is 32-byte aligned.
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
                b.extend_from_slice(&9u32.to_le_bytes()); // array
                b.extend_from_slice(&8u32.to_le_bytes()); // of string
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
    b.extend(std::iter::repeat_n(0u8, total));
    b
}

/// A tiny but complete hybrid Qwen3.5 checkpoint (1 GDN layer, vocab 4).
fn tiny_checkpoint() -> Vec<u8> {
    let kv: &[Kv<'_>] = &[
        Kv::Str("general.architecture", "qwen35"),
        Kv::U64("qwen35.block_count", 1),
        Kv::U64("qwen35.embedding_length", 8),
        Kv::U64("qwen35.feed_forward_length", 16),
        Kv::U64("qwen35.attention.head_count", 1),
        Kv::U64("qwen35.attention.head_count_kv", 1),
        Kv::U64("qwen35.attention.key_length", 4),
        Kv::U64("qwen35.rope.dimension_count", 4),
        Kv::U64("qwen35.ssm.conv_kernel", 2),
        Kv::U64("qwen35.ssm.state_size", 2),
        Kv::U64("qwen35.ssm.group_count", 1),
        Kv::U64("qwen35.ssm.time_step_rank", 1),
        Kv::U64("qwen35.ssm.inner_size", 2),
        Kv::StrArr("tokenizer.ggml.tokens", &["a", "b", "c", "d"]),
    ];
    let tensors: &[(&str, &[u64])] = &[
        ("token_embd.weight", &[8, 4]),
        ("output_norm.weight", &[8]),
        ("blk.0.attn_norm.weight", &[8]),
        ("blk.0.post_attention_norm.weight", &[8]),
        ("blk.0.ffn_gate.weight", &[8, 16]),
        ("blk.0.ffn_up.weight", &[8, 16]),
        ("blk.0.ffn_down.weight", &[16, 8]),
        ("blk.0.attn_qkv.weight", &[8, 6]),
        ("blk.0.attn_gate.weight", &[8, 2]),
        ("blk.0.ssm_beta.weight", &[8, 1]),
        ("blk.0.ssm_alpha.weight", &[8, 1]),
        ("blk.0.ssm_out.weight", &[2, 8]),
        ("blk.0.ssm_conv1d.weight", &[12]),
        ("blk.0.ssm_a", &[1]),
        ("blk.0.ssm_dt.bias", &[1]),
        ("blk.0.ssm_norm.weight", &[2]),
    ];
    build_gguf(kv, tensors)
}

// ---------------------------------------------------------------------------
// 1. parse_header_only
// ---------------------------------------------------------------------------

#[test]
fn parse_header_only_accepts_header_without_bodies() {
    let full = tiny_checkpoint();
    let gguf_full = GgufIndex::parse(&full).expect("full parse");
    let data_offset = gguf_full.data_offset;
    assert!(data_offset < full.len());

    let header = GgufIndex::parse_header_only(&full[..data_offset]).expect("header parse");
    assert_eq!(header.data_offset, data_offset);
    assert_eq!(header.tensors.len(), gguf_full.tensors.len());
    for name in gguf_full.tensors.keys() {
        assert!(header.tensors.contains_key(name), "missing {name}");
    }
    // Offsets are absolute file offsets, valid even though the body is absent.
    let t = header.tensor("blk.0.ffn_gate.weight").unwrap();
    assert!(t.byte_offset >= data_offset);
}

#[test]
fn parse_header_only_rejects_truncated_header_without_panic() {
    let full = tiny_checkpoint();
    let data_offset = GgufIndex::parse(&full).unwrap().data_offset;
    for cut in [0usize, 4, 8, 24, data_offset / 2, data_offset - 1] {
        assert!(
            GgufIndex::parse_header_only(&full[..cut]).is_err(),
            "cut={cut} must fail closed"
        );
    }
}

#[test]
fn parse_header_only_rejects_garbage_magic() {
    let mut bad = vec![0u8; 64];
    bad[..4].copy_from_slice(b"NOPE");
    assert!(GgufIndex::parse_header_only(&bad).is_err());
}

// ---------------------------------------------------------------------------
// 2. new_gpu_slim
// ---------------------------------------------------------------------------

#[test]
fn new_gpu_slim_defers_f32_bodies_past_prefix_then_fills_them() {
    let full = tiny_checkpoint();
    let gguf = GgufIndex::parse(&full).expect("parse");
    let data_offset = gguf.data_offset;

    // Header prefix only: every f32 tensor body lies past it. The constructor no
    // longer fails with `NeedMore`; it allocates zeroed placeholders and records
    // the file offsets so the JS worker can stream the real bytes in afterwards.
    let mut engine = Qwen35Engine::new_gpu_slim(full[..data_offset].to_vec(), &gguf)
        .expect("header-only slim build must succeed with pending f32 tensors");
    assert!(engine.weights_released_for_gpu());
    assert!(engine.slim_weights_only);
    assert!(
        !engine.pending_f32.is_empty(),
        "header-only init must record the deferred f32 tensors"
    );
    // The manifest advertises the deferred tensors (absolute file offsets + ptr).
    let short_manifest = engine.gpu_manifest_json();
    assert!(
        short_manifest.contains("\"pending_f32\":["),
        "pending f32 list missing: {short_manifest}"
    );
    assert!(short_manifest.contains("\"output_norm.weight\""));

    // Stream every pending body from the "file" and fill it in, as the JS worker
    // would. After this the resident vectors hold the real bytes.
    let pending: Vec<(String, usize, usize)> = engine
        .pending_f32
        .iter()
        .map(|p| (p.name.clone(), p.off, p.len))
        .collect();
    assert!(!pending.is_empty());
    for (name, off, len) in &pending {
        engine
            .fill_pending_f32(name, &full[*off..*off + *len])
            .expect("fill pending f32");
    }
    assert!(
        engine.gpu_manifest_json().contains("\"pending_f32\":["),
        "pending list is static once created"
    );

    // Full buffer: builds with no pending tensors and a real manifest.
    let mut engine = Qwen35Engine::new_gpu_slim(full.clone(), &gguf).expect("slim build");
    assert!(engine.pending_f32.is_empty(), "full buffer has nothing pending");
    let manifest = engine.gpu_manifest_json();
    assert!(!manifest.contains("\"released\":true"), "slim manifest must not be released");
    assert!(!manifest.contains("\"pending_f32\":"), "full buffer has no pending list");
    assert!(manifest.contains("\"kind\":\"gdn\""), "gdn layer missing: {manifest}");
    assert!(manifest.contains("\"qkv\":"), "qkv weights missing");
    assert!(manifest.contains("\"embed\":"), "embed missing");
    assert!(manifest.contains("\"output_norm_ptr\":"), "norm pointers missing");

    // CPU forward fails closed (zeros), never reads the non-resident bodies.
    let logits = engine.step_token(0, true);
    assert!(logits.iter().all(|v| *v == 0.0), "slim CPU path must fail closed");

    // Out-of-range token ids clamp instead of indexing out of bounds.
    let mut out = vec![0.0f32; 8];
    assert_eq!(engine.embed_row_into(u32::MAX, &mut out), 8);
}

#[test]
fn fill_pending_f32_rejects_unknown_name_and_short_slice() {
    let full = tiny_checkpoint();
    let gguf = GgufIndex::parse(&full).expect("parse");
    let data_offset = gguf.data_offset;
    let mut engine =
        Qwen35Engine::new_gpu_slim(full[..data_offset].to_vec(), &gguf).expect("slim build");
    let (name, off, len) = {
        let p = &engine.pending_f32[0];
        (p.name.clone(), p.off, p.len)
    };
    assert!(engine.fill_pending_f32("does.not.exist", &full[off..off + len]).is_err());
    if len > 1 {
        assert!(engine.fill_pending_f32(&name, &full[off..off + len - 1]).is_err());
    }
    engine
        .fill_pending_f32(&name, &full[off..off + len])
        .expect("exact slice fills");
}

#[test]
fn new_gpu_slim_rejects_malformed_metadata() {
    // Wrong embedding width: the descriptor does not match the metadata.
    let kv: &[Kv<'_>] = &[
        Kv::Str("general.architecture", "qwen35"),
        Kv::U64("qwen35.block_count", 1),
        Kv::U64("qwen35.embedding_length", 8),
        Kv::StrArr("tokenizer.ggml.tokens", &["a", "b"]),
    ];
    let tensors: &[(&str, &[u64])] = &[("token_embd.weight", &[4, 2])];
    let data = build_gguf(kv, tensors);
    let gguf = GgufIndex::parse(&data).expect("parse");
    let err = match Qwen35Engine::new_gpu_slim(data, &gguf) {
        Ok(_) => panic!("shape mismatch must fail"),
        Err(e) => e,
    };
    assert!(matches!(err, SlimError::Msg(_)), "got {err:?}");
}

// ---------------------------------------------------------------------------
// 3. FFI boundary: no panic/trap, clean error codes
// ---------------------------------------------------------------------------

fn stage(bytes: &[u8]) -> *mut u8 {
    let ptr = denno_wasm::denno_model_buf_alloc(bytes.len());
    assert!(!ptr.is_null(), "staging alloc failed");
    // SAFETY: `ptr` was just allocated for exactly `bytes.len()` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
    ptr
}

#[test]
fn ffi_slim_init_header_only_succeeds_then_fills_pending_and_reinits_full() {
    let full = tiny_checkpoint();
    let data_offset = GgufIndex::parse(&full).unwrap().data_offset;

    // header_len = 0 and header_len > staged must error, not trap.
    stage(&full[..data_offset]);
    assert_eq!(denno_wasm::denno_init_gpu_slim(0), -1);
    assert_eq!(denno_wasm::denno_init_gpu_slim(data_offset + 1), -1);

    // Header prefix -> succeeds immediately with deferred f32 tensors (never a
    // bare positive "need more" hint, never an empty "unknown wasm error").
    assert_eq!(denno_wasm::denno_init_gpu_slim(data_offset), 0);

    // Manifest is readable, lists the deferred tensors, and every one can be
    // streamed in through the new export.
    // SAFETY: null pointer with length 0 is the documented size-query form.
    let cap = unsafe { denno_wasm::denno_gpu_manifest(std::ptr::null_mut(), 0) };
    assert!(cap > 0, "manifest length must be > 0");
    let mut buf = vec![0u8; cap as usize];
    // SAFETY: buf is a live writable allocation of exactly `buf.len()` bytes.
    let n = unsafe { denno_wasm::denno_gpu_manifest(buf.as_mut_ptr(), buf.len()) };
    assert_eq!(n, cap);
    let json = String::from_utf8_lossy(&buf[..n as usize]).to_string();
    assert!(json.contains("\"pending_f32\":["), "manifest: {json}");
    let pending = parse_pending_f32(&json);
    assert!(!pending.is_empty(), "pending list must be non-empty");
    for (name, off, len) in &pending {
        let name_bytes = name.as_bytes();
        let np = denno_wasm::denno_alloc(name_bytes.len());
        let sp = denno_wasm::denno_alloc(*len);
        assert!(!np.is_null() && !sp.is_null());
        // SAFETY: np/sp were just allocated for the exact lengths written.
        unsafe {
            std::ptr::copy_nonoverlapping(name_bytes.as_ptr(), np, name_bytes.len());
            std::ptr::copy_nonoverlapping(full[*off..*off + *len].as_ptr(), sp, *len);
        }
        // SAFETY: np/sp hold the exact byte ranges passed with their lengths.
        let rc = unsafe { denno_wasm::denno_stage_f32_tensor(np, name_bytes.len(), sp, *len) };
        assert_eq!(rc, 0, "stage {name} failed");
        // SAFETY: freeing with the identical (ptr, len) pair used to allocate.
        unsafe {
            denno_wasm::denno_dealloc(np, name_bytes.len());
            denno_wasm::denno_dealloc(sp, *len);
        }
    }

    // Stage the whole file and re-init -> success again (no pending tensors).
    stage(&full);
    assert_eq!(denno_wasm::denno_init_gpu_slim(full.len()), 0);

    // SAFETY: null pointer with cap 0 queries the manifest byte length without writing.
    let cap2 = unsafe { denno_wasm::denno_gpu_manifest(std::ptr::null_mut(), 0) };
    assert!(cap2 > 0);
    let mut buf2 = vec![0u8; cap2 as usize];
    // SAFETY: buf2 is a live writable allocation of buf2.len() bytes.
    let n2 = unsafe { denno_wasm::denno_gpu_manifest(buf2.as_mut_ptr(), buf2.len()) };
    let json2 = String::from_utf8_lossy(&buf2[..n2 as usize]).to_string();
    assert!(json2.contains("\"kind\":\"gdn\""), "manifest: {json2}");
    assert!(!json2.contains("\"pending_f32\":"), "full re-init has no pending list");

    // A bogus name / short body is rejected with a clear error, never a trap.
    let bogus = b"no.such.tensor";
    let bp = denno_wasm::denno_alloc(bogus.len());
    let sp = denno_wasm::denno_alloc(4);
    // SAFETY: bp was allocated with bogus.len() bytes and does not overlap bogus.
    unsafe {
        std::ptr::copy_nonoverlapping(bogus.as_ptr(), bp, bogus.len());
    }
    // SAFETY: bp and sp are live allocations of bogus.len() and 4 bytes respectively.
    let rc = unsafe { denno_wasm::denno_stage_f32_tensor(bp, bogus.len(), sp, 4) };
    assert_eq!(rc, -1, "unknown tensor name must fail");
    // SAFETY: bp and sp were allocated by denno_alloc with the matching sizes above.
    unsafe {
        denno_wasm::denno_dealloc(bp, bogus.len());
        denno_wasm::denno_dealloc(sp, 4);
    }

    // Out-of-range token ids never trap.
    let mut piece = [0u8; 32];
    // SAFETY: piece is a live 32-byte writable buffer passed with its length.
    let r = unsafe { denno_wasm::denno_decode_token_piece(u32::MAX, 1, piece.as_mut_ptr(), piece.len()) };
    assert!(r >= 0, "invalid token id must return 0, got {r}");
    let mut emb = vec![0.0f32; 8];
    // SAFETY: emb is a live f32 allocation passed with its element count.
    let r = unsafe { denno_wasm::denno_embed_row(u32::MAX, emb.as_mut_ptr(), emb.len()) };
    assert!(r >= 0, "invalid embed id must not trap, got {r}");

    // A hostile needle payload (NaN/Inf/huge) is coerced, never traps.
    let needles = [
        f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, 0.0, 1e30,
    ];
    // SAFETY: needles is a live array; count 1 stays within its bounds.
    let r = unsafe { denno_wasm::denno_set_needles(needles.as_ptr(), 1) };
    assert_eq!(r, 0, "NaN needle payload must be accepted and coerced");

    // CPU generation is fail-closed after a slim init.
    let prompt = b"hello";
    // SAFETY: prompt is a live byte slice; ptr/len describe it exactly.
    let r = unsafe {
        denno_wasm::denno_start_prompt(prompt.as_ptr(), prompt.len(), 8, 0.5, 1)
    };
    assert_eq!(r, -1, "CPU prompt after slim init must fail closed");

    denno_wasm::denno_destroy();
}

/// Minimal extraction of the `pending_f32` entries from the manifest JSON: the
/// manifest is a flat object with no nested `name`/`off`/`bytes` triples other
/// than the ones we emit, so a tiny scanner is enough for the test.
fn parse_pending_f32(json: &str) -> Vec<(String, usize, usize)> {
    let key = "\"pending_f32\":[";
    let start = match json.find(key) {
        Some(i) => i + key.len(),
        None => return Vec::new(),
    };
    let mut out = Vec::new();
    let rest = &json[start..];
    let mut rest = rest;
    while let Some(obj_rel) = rest.find('{') {
        let obj_start = obj_rel + 1;
        let obj_end = match rest[obj_start..].find('}') {
            Some(e) => obj_start + e,
            None => break,
        };
        let obj = &rest[obj_start..obj_end];
        let get = |field: &str| -> Option<String> {
            let k = format!("\"{field}\":");
            let i = obj.find(&k)? + k.len();
            let tail = &obj[i..];
            let end = tail
                .find(|c| c == ',' || c == '}')
                .unwrap_or(tail.len());
            let v = tail[..end].trim();
            Some(v.trim_matches('"').to_string())
        };
        let name = get("name").unwrap_or_default();
        let off = get("off").and_then(|v| v.parse().ok()).unwrap_or(0);
        let bytes = get("bytes").and_then(|v| v.parse().ok()).unwrap_or(0);
        out.push((name, off, bytes));
        rest = &rest[obj_end + 1..];
        if rest.trim_start().starts_with(']') {
            break;
        }
    }
    out
}

#[test]
fn ffi_slim_init_rejects_bad_magic_without_trap() {
    stage(&[0u8; 64]);
    assert_eq!(denno_wasm::denno_init_gpu_slim(64), -1);
    // Null needle pointer with a non-zero count is ignored, not dereferenced.
    // SAFETY: passing a null pointer with count 8 must be rejected by the FFI.
    let r = unsafe { denno_wasm::denno_set_needles(std::ptr::null(), 8) };
    assert!(r <= 0);
    denno_wasm::denno_destroy();
}

// ---------------------------------------------------------------------------
// Tokenizer decode of invalid ids is panic-free.
// ---------------------------------------------------------------------------

#[test]
fn tokenizer_invalid_ids_decode_to_empty_without_panic() {
    let full = tiny_checkpoint();
    let gguf = GgufIndex::parse(&full).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    assert!(tok.token_bytes(u32::MAX).is_empty());
    // Out-of-range ids contribute nothing; the valid id 0 still decodes.
    assert_eq!(tok.decode_ids(&[u32::MAX, 0, u32::MAX]), "a");
    // Sanity: a valid id still decodes.
    assert_eq!(tok.decode_ids(&[0]), "a");
    assert!(matches!(
        gguf.kv.get("general.architecture"),
        Some(GgufVal::Str(_))
    ));
}
