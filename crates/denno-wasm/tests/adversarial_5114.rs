//! task 5114: adversarial CPU audit tests for `crates/denno-wasm` GGUF metadata.
//!
//! Focuses on Unicode control / bidi override characters and non-UTF-8 bytes in
//! metadata and tensor names. The parser must never panic and must keep tensor
//! bounds exact regardless of the names it is given.

use denno_wasm::gguf::GgufIndex;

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

#[test]
fn gguf_metadata_invalid_utf8_value_is_lossy_not_panic() {
    // 1 kv entry, string value whose bytes are not valid UTF-8.
    let mut b = header(3, 0, 1);
    push_str(&mut b, "k");
    b.extend_from_slice(&8u32.to_le_bytes()); // GgufVal type: string
    b.extend_from_slice(&3u64.to_le_bytes());
    b.extend_from_slice(&[0xff, 0xfe, b'A']);
    pad_to(&mut b, 32);

    let idx = GgufIndex::parse(&b).expect("lossy metadata parses");
    let s = idx.get_str("k").expect("k present");
    assert!(s.ends_with('A'), "got {s:?}");
    assert!(!s.is_empty());
}

#[test]
fn gguf_tensor_name_with_bidi_override_keeps_exact_bounds() {
    // F32 tensor of 32 elems (128 bytes) named with a right-to-left override char.
    let name = "t\u{202e}evil";
    let mut b = header(3, 1, 0);
    push_str(&mut b, name);
    b.extend_from_slice(&1u32.to_le_bytes()); // nd
    b.extend_from_slice(&32u64.to_le_bytes()); // dim0
    b.extend_from_slice(&0u32.to_le_bytes()); // F32
    b.extend_from_slice(&0u64.to_le_bytes()); // rel offset
    pad_to(&mut b, 32);
    let data_off = b.len();
    b.extend_from_slice(&[0u8; 128]);

    let idx = GgufIndex::parse(&b).expect("bidi tensor name parses");
    let t = idx.tensor(name).expect("tensor found by exact name");
    assert_eq!(t.byte_len, 128);
    assert_eq!(t.byte_offset, data_off);
    // A name that differs only by the control char must not alias the tensor.
    assert!(idx.tensor("tevil").is_err());
}

#[test]
fn gguf_tensor_name_with_zero_width_joiner_is_distinct() {
    let name = "t\u{200d}x";
    let mut b = header(3, 1, 0);
    push_str(&mut b, name);
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&16u64.to_le_bytes()); // dim0
    b.extend_from_slice(&0u32.to_le_bytes()); // F32
    b.extend_from_slice(&0u64.to_le_bytes());
    pad_to(&mut b, 32);
    let data_off = b.len();
    b.extend_from_slice(&[0u8; 64]);

    let idx = GgufIndex::parse(&b).expect("zwj tensor name parses");
    let t = idx.tensor(name).expect("tensor found");
    assert_eq!(t.byte_offset, data_off);
    assert!(idx.tensor("tx").is_err());
}
