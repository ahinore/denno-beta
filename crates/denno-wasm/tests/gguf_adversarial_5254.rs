//! task 5254: adversarial CPU audit of the GGUF parser in `crates/denno-wasm`.
//!
//! Browser users drag an arbitrary local `.gguf` into the WASM worker, so every
//! header field, metadata value and tensor descriptor is attacker-controlled.
//! These tests pin the fail-closed contract for the defects this audit found:
//!
//! 1. `dims` / `rel_off` are `u64` on disk but were converted with `as usize`,
//!    which silently truncates on the real target (wasm32). A dimension of
//!    `2^32 + 32` became `32`, so the row/byte-length check passed on a file
//!    that does not back the declared tensor, and `rel_off = 2^32` aliased the
//!    first tensor. Both are now rejected.
//! 2. Tensor ranges were never checked for overlap: two descriptors pointing at
//!    the same bytes were accepted, so a "different" tensor silently read
//!    another tensor's data.
//! 3. Duplicate tensor names were silently overwritten by the `HashMap` insert.
//! 4. Zero dimensions were accepted (`row_bytes(0) == 0`), yielding a
//!    zero-length tensor.
//! 5. `general.alignment` was truncated to `usize` before validation.
//!
//! Everything else (truncated headers, giant KV/string/array counts, invalid
//! quant ids) is regression coverage: those paths must return `Err` and never
//! panic or allocate from an untrusted length prefix.

use denno_wasm::gguf::GgufIndex;

const GT_STRING: u32 = 8;
const GT_U32: u32 = 4;
const GT_U64: u32 = 10;
const GT_ARRAY: u32 = 9;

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

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    while !buf.len().is_multiple_of(align) {
        buf.push(0);
    }
}

fn kv_u64(key: &str, v: u64) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&GT_U64.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    b
}

fn kv_str(key: &str, s: &str) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&GT_STRING.to_le_bytes());
    push_str(&mut b, s);
    b
}

/// Declares a string of `declared` bytes but writes none of them.
fn kv_str_declared(key: &str, declared: u64) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&GT_STRING.to_le_bytes());
    b.extend_from_slice(&declared.to_le_bytes());
    b
}

/// Array with an arbitrary element type and a declared count that need not
/// match the payload actually written.
fn kv_array(key: &str, elem_ty: u32, count: u64, payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&GT_ARRAY.to_le_bytes());
    b.extend_from_slice(&elem_ty.to_le_bytes());
    b.extend_from_slice(&count.to_le_bytes());
    b.extend_from_slice(payload);
    b
}

fn tensor(name: &str, dims: &[u64], ty: u32, rel: u64) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, name);
    b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&ty.to_le_bytes());
    b.extend_from_slice(&rel.to_le_bytes());
    b
}

/// Assemble a v3 GGUF: header, metadata blobs, tensor blobs, 32-byte alignment
/// padding, then `data`.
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
// Baseline: a well-formed file still parses, adjacent tensors are accepted
// ---------------------------------------------------------------------------

#[test]
fn valid_minimal_file_parses_and_adjacent_tensors_are_accepted() {
    let b = build(
        &[
            kv_u64("general.alignment", 32),
            kv_str("general.architecture", "qwen35"),
        ],
        &[
            tensor("a.weight", &[32], 0, 0),   // F32, 128 B
            tensor("b.weight", &[16], 0, 128), // F32, 64 B, adjacent (not overlapping)
        ],
        &[0u8; 192],
    );
    let idx = GgufIndex::parse(&b).expect("well-formed file must parse");
    let a = idx.tensor("a.weight").expect("a");
    let bwt = idx.tensor("b.weight").expect("b");
    assert_eq!(a.byte_len, 128);
    assert_eq!(bwt.byte_len, 64);
    assert_eq!(bwt.byte_offset, a.byte_offset + 128, "adjacent is legal");
    assert_eq!(idx.get_str("general.architecture"), Some("qwen35"));
}

// ---------------------------------------------------------------------------
// 1. Truncated files
// ---------------------------------------------------------------------------

#[test]
fn every_truncation_prefix_fails_closed() {
    let full = build(
        &[
            kv_u64("general.alignment", 32),
            kv_str("general.architecture", "qwen35"),
            kv_u64("qwen35.block_count", 24),
            kv_array(
                "qwen35.token_type",
                GT_U32,
                3,
                &[1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
            ),
        ],
        &[
            tensor("a.weight", &[32], 0, 0),
            tensor("b.weight", &[16], 0, 128),
        ],
        &[0u8; 192],
    );
    assert!(GgufIndex::parse(&full).is_ok(), "fixture must be valid");
    for cut in 0..full.len() {
        let r = GgufIndex::parse(&full[..cut]);
        assert!(r.is_err(), "prefix of {cut} B parsed successfully");
    }
}

#[test]
fn truncated_metadata_string_fails_closed() {
    // Declares a 4096-byte string but only 3 bytes follow.
    let mut b = header(3, 0, 1);
    push_str(&mut b, "k");
    b.extend_from_slice(&GT_STRING.to_le_bytes());
    b.extend_from_slice(&4096u64.to_le_bytes());
    b.extend_from_slice(b"abc");
    pad_to(&mut b, 32);
    let err = GgufIndex::parse(&b).expect_err("short string must fail");
    assert!(err.contains("EOF"), "unexpected error: {err}");
}

// ---------------------------------------------------------------------------
// 2. Giant declared counts must not allocate
// ---------------------------------------------------------------------------

#[test]
fn giant_header_counts_fail_closed() {
    for (nt, nkv) in [
        (1u64 << 40, 0u64),
        (0, 1 << 40),
        (u64::MAX, u64::MAX),
        (100_001, 0),
        (0, 100_001),
    ] {
        let mut b = header(3, nt, nkv);
        b.extend_from_slice(&[0u8; 32]);
        let err = GgufIndex::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("counts ({nt},{nkv}) must be rejected"));
        assert!(
            err.contains("excessive") || err.contains("EOF"),
            "unexpected error for ({nt},{nkv}): {err}"
        );
    }
}

#[test]
fn giant_string_length_fails_closed() {
    for declared in [1u64 << 40, 64 * 1024 * 1024 + 1, u64::MAX] {
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_str_declared("k", declared));
        pad_to(&mut b, 32);
        let err = GgufIndex::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("string length {declared} must be rejected"));
        assert!(
            err.contains("too long") || err.contains("EOF"),
            "unexpected error for {declared}: {err}"
        );
    }
}

#[test]
fn giant_array_count_fails_closed() {
    for (elem_ty, count) in [
        (0u32, u64::MAX),       // u8: 1 B/elem, no payload
        (0, 1 << 40),           // u8: still absurd
        (GT_STRING, 4_000_001), // above the string-array cap
        (GT_U32, 1 << 30),      // 4 B/elem, payload missing
        (GT_U64, u64::MAX),     // 8 B/elem, would overflow the byte math
    ] {
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_array("k", elem_ty, count, &[0u8; 4]));
        pad_to(&mut b, 32);
        let err = GgufIndex::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("array (ty={elem_ty}, count={count}) must be rejected"));
        assert!(
            err.contains("array too long")
                || err.contains("EOF")
                || err.contains("overflow")
                || err.contains("unknown"),
            "unexpected error for ({elem_ty},{count}): {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Dimension / offset arithmetic
// ---------------------------------------------------------------------------

#[test]
fn overflowing_tensor_dims_fail_closed() {
    let dims: &[&[u64]] = &[
        &[u64::MAX],
        &[1 << 32, 1 << 32],
        &[u32::MAX as u64 + 1],  // truncates to 0 on wasm32
        &[u32::MAX as u64 + 32], // truncates to 32 on wasm32 (would alias a 32-elem row)
        &[32, u32::MAX as u64 + 1],
        &[u64::MAX, 2],
    ];
    for d in dims {
        let b = build(&[], &[tensor("t", d, 0, 0)], &[0u8; 128]);
        assert!(GgufIndex::parse(&b).is_err(), "dims {d:?} must be rejected");
    }
}

#[test]
fn zero_tensor_dims_fail_closed() {
    for d in [&[0u64][..], &[32, 0], &[0, 32]] {
        let b = build(&[], &[tensor("t", d, 0, 0)], &[0u8; 128]);
        let err = GgufIndex::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("dims {d:?} must be rejected"));
        assert!(err.contains("zero"), "unexpected error: {err}");
    }
}

#[test]
fn tensor_offset_beyond_file_fails_closed() {
    let b = build(&[], &[tensor("t", &[32], 0, 4096)], &[0u8; 128]);
    let err = GgufIndex::parse(&b).expect_err("offset past EOF must fail");
    assert!(err.contains("exceeds file len"), "unexpected error: {err}");
}

#[test]
fn huge_tensor_offset_is_not_truncated() {
    // On wasm32 `rel_off as usize` wraps 2^32 to 0 and aliases tensor "a".
    let b = build(
        &[],
        &[tensor("a", &[32], 0, 0), tensor("b", &[32], 0, 1u64 << 32)],
        &[0u8; 256],
    );
    let err = GgufIndex::parse(&b).expect_err("2^32 offset must not alias tensor a");
    assert!(
        err.contains("exceeds") || err.contains("exceeds file len") || err.contains("overlap"),
        "unexpected error: {err}"
    );
}

// ---------------------------------------------------------------------------
// 4. Overlapping / duplicate descriptors
// ---------------------------------------------------------------------------

#[test]
fn overlapping_tensor_ranges_fail_closed() {
    // Exact alias.
    let b = build(
        &[],
        &[tensor("a", &[32], 0, 0), tensor("b", &[32], 0, 0)],
        &[0u8; 256],
    );
    let err = GgufIndex::parse(&b).expect_err("aliased tensors must fail");
    assert!(err.contains("overlap"), "unexpected error: {err}");

    // Partial overlap: b starts inside a.
    let b = build(
        &[],
        &[tensor("a", &[32], 0, 0), tensor("b", &[32], 0, 64)],
        &[0u8; 256],
    );
    let err = GgufIndex::parse(&b).expect_err("partially overlapping tensors must fail");
    assert!(err.contains("overlap"), "unexpected error: {err}");

    // Misaligned start that still lands inside the previous tensor.
    let b = build(
        &[],
        &[tensor("a", &[32], 0, 0), tensor("b", &[32], 0, 1)],
        &[0u8; 256],
    );
    let err = GgufIndex::parse(&b).expect_err("misaligned overlap must fail");
    assert!(err.contains("overlap"), "unexpected error: {err}");
}

#[test]
fn duplicate_tensor_names_fail_closed() {
    let b = build(
        &[],
        &[tensor("same", &[32], 0, 0), tensor("same", &[16], 0, 128)],
        &[0u8; 256],
    );
    let err = GgufIndex::parse(&b).expect_err("duplicate tensor names must fail");
    assert!(err.contains("duplicate"), "unexpected error: {err}");
}

// ---------------------------------------------------------------------------
// 5. Unsupported quant ids and alignment
// ---------------------------------------------------------------------------

#[test]
fn invalid_quant_ids_fail_closed() {
    for ty in [4u32, 5, 9, 15, 99, u32::MAX] {
        let b = build(&[], &[tensor("t", &[32], ty, 0)], &[0u8; 128]);
        let err = GgufIndex::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("quant id {ty} must be rejected"));
        assert!(
            err.contains("unsupported ggml dtype"),
            "unexpected error for id {ty}: {err}"
        );
    }
}

#[test]
fn invalid_alignment_fails_closed() {
    for align in [0u64, 3, 6, 1 << 31, 1u64 << 40, u64::MAX, (1u64 << 32) + 32] {
        let b = build(
            &[kv_u64("general.alignment", align)],
            &[tensor("t", &[32], 0, 0)],
            &[0u8; 128],
        );
        let err = GgufIndex::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("alignment {align} must be rejected"));
        assert!(
            err.contains("invalid alignment"),
            "unexpected error for {align}: {err}"
        );
    }
}

#[test]
fn valid_alignment_values_are_accepted() {
    for align in [1u64, 8, 32, 64] {
        let b = build(
            &[kv_u64("general.alignment", align)],
            &[tensor("t", &[32], 0, 0)],
            &[0u8; 1024],
        );
        let idx = GgufIndex::parse(&b).unwrap_or_else(|e| panic!("alignment {align}: {e}"));
        assert_eq!(idx.tensor("t").expect("t").byte_len, 128);
    }
}

// ---------------------------------------------------------------------------
// 6. Random mutation sweep: never panic
// ---------------------------------------------------------------------------

#[test]
fn mutated_headers_never_panic() {
    let base = build(
        &[
            kv_u64("general.alignment", 32),
            kv_str("general.architecture", "qwen35"),
            kv_u64("qwen35.block_count", 24),
        ],
        &[tensor("a", &[32], 0, 0), tensor("b", &[16], 0, 128)],
        &[0u8; 192],
    );
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..2000 {
        let mut b = base.clone();
        let n = 1 + (next() % 4) as usize;
        for _ in 0..n {
            let i = (next() as usize) % b.len();
            b[i] = (next() & 0xff) as u8;
        }
        // Result is irrelevant; the contract is "no panic, no OOM".
        let _ = GgufIndex::parse(&b);
    }
}
