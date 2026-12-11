//! task 5379: adversarial CPU audit of the `denno-wasm` GGUF metadata decoder.
//!
//! The browser hands an arbitrary local `.gguf` to the WASM worker, so every
//! metadata value type / count is attacker-controlled. This file pins the one
//! fail-open defect found in this round:
//!
//! An array whose declared element type is unknown (anything outside the gguf
//! type-id range 0..=12, e.g. 13 / 99 / `u32::MAX`) was silently accepted when
//! the declared element count was 0, because the element-reading loop never
//! ran. The engine rejects this even at count 0 (task 2437); the wasm decoder
//! now matches that fail-closed behaviour by validating the element type before
//! reading the count.

use denno_wasm::gguf::GgufIndex;

const GT_U8: u32 = 0;
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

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

/// Array with an arbitrary element type and a declared count. The payload is
/// whatever bytes the caller supplies (it need not match the declared count).
fn kv_array(key: &str, elem_ty: u32, count: u64, payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&GT_ARRAY.to_le_bytes());
    b.extend_from_slice(&elem_ty.to_le_bytes());
    b.extend_from_slice(&count.to_le_bytes());
    b.extend_from_slice(payload);
    b
}

/// Assemble a v3 GGUF with no tensors and the given metadata blobs.
fn build(kvs: &[Vec<u8>]) -> Vec<u8> {
    let mut b = header(3, 0, kvs.len() as u64);
    for k in kvs {
        b.extend_from_slice(k);
    }
    pad_to(&mut b, 32);
    b
}

/// An unknown element type must be rejected even when the declared count is 0
/// (the element loop would otherwise never run).
#[test]
fn unknown_array_element_type_rejected_even_with_zero_count() {
    for elem_ty in [13u32, 14, 15, 99, 255, u32::MAX] {
        let b = build(&[kv_array("k", elem_ty, 0, &[])]);
        let err = GgufIndex::parse(&b).err().unwrap_or_else(|| {
            panic!("array<{elem_ty}> with count 0 must be rejected, not accepted")
        });
        assert!(
            err.contains("unknown array element type"),
            "unexpected error for elem_ty={elem_ty}: {err}"
        );
    }
}

/// An unknown element type with a non-zero count is also rejected (it already
/// errored inside the loop before this fix; keep it pinned).
#[test]
fn unknown_array_element_type_rejected_with_nonzero_count() {
    for elem_ty in [13u32, 99, u32::MAX] {
        let b = build(&[kv_array("k", elem_ty, 1, &[0u8; 8])]);
        let err = GgufIndex::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("array<{elem_ty}> count 1 must be rejected"));
        assert!(
            err.contains("unknown array element type"),
            "unexpected error for elem_ty={elem_ty}: {err}"
        );
    }
}

/// Every valid scalar element type with a declared count of 0 still parses
/// (the new guard must not reject well-formed empty arrays).
#[test]
fn valid_scalar_empty_arrays_still_parse() {
    for elem_ty in [
        GT_U8, 1, 2, 3, GT_U32, GT_I32, 6, 7, GT_STRING, GT_U64, 11, 12,
    ] {
        let b = build(&[kv_array("k", elem_ty, 0, &[])]);
        GgufIndex::parse(&b)
            .unwrap_or_else(|e| panic!("valid empty array<{elem_ty}> was rejected: {e}"));
    }
}

/// A well-formed scalar array with a real payload still parses and keeps its
/// values (regression guard for the reordered element-type check).
#[test]
fn valid_scalar_array_with_payload_still_parses() {
    let mut payload = Vec::new();
    for v in [7u32, 8, 9] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let b = build(&[kv_array("k", GT_U32, 3, &payload)]);
    let g = GgufIndex::parse(&b).expect("valid u32 array must parse");
    match g.kv.get("k") {
        Some(denno_wasm::gguf::GgufVal::U32Array(v)) => assert_eq!(v, &[7, 8, 9]),
        other => panic!("expected U32Array, got {other:?}"),
    }
}
