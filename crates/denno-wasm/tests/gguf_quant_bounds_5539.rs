//! task 5539: adversarial audit of the WASM-side GGUF parser and CPU dequant.
//!
//! The browser worker accepts an arbitrary local `.gguf`, so the metadata and
//! tensor tables are attacker-controlled. This file pins the fail-closed
//! contract for the edges this audit found, and adds regression coverage for the
//! rest of the task list (truncation, huge dims, duplicate names, overlap,
//! zero-extent dims, non-aligned offsets, unknown value/quant types).
//!
//! New defect fixed here: GGUF arrays are not nestable (the engine rejects
//! `array<array<..>>` even at count 0). The WASM parser used to recurse into
//! nested arrays and silently accept `count = 0`; it now rejects element type 9
//! before reading the count.

use denno_wasm::gguf::GgufIndex;
use denno_wasm::kquant::{dequant_row_into, matvec_quant, GgmlType, QuantAct};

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
    while buf.len() % align != 0 {
        buf.push(0);
    }
}

/// Array KV with an arbitrary element type / declared count.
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

fn parse_err(b: &[u8]) -> String {
    match GgufIndex::parse(b) {
        Ok(_) => panic!("corrupt GGUF parsed successfully"),
        Err(e) => e,
    }
}

// ===== baseline =====

#[test]
fn valid_minimal_file_still_parses() {
    let b = build(&[], &[tensor("t.weight", &[32, 2], 8, 0)], &vec![0u8; 68]);
    let idx = GgufIndex::parse(&b).expect("valid file");
    let t = idx.tensor("t.weight").expect("tensor");
    assert_eq!(t.byte_len, 68, "行ごとの row_bytes (2 行 x 34 B)");
    assert_eq!(t.byte_offset, idx.data_offset);
}

// ===== nested arrays (fixed here) =====

#[test]
fn nested_arrays_are_rejected_even_at_count_zero() {
    // count 0: 旧実装は要素ループが走らず、未知のネスト型を黙って受理していた。
    let b = build(&[kv_array("a", GT_ARRAY, 0, &[])], &[], &[]);
    let e = parse_err(&b);
    assert!(e.contains("nested array"), "{e}");

    // count 2 + 中身 (内側の型 u8, count 0) でも拒否。
    let mut inner = Vec::new();
    inner.extend_from_slice(&0u32.to_le_bytes()); // u8
    inner.extend_from_slice(&0u64.to_le_bytes()); // 0 elems
    let b = build(
        &[kv_array("a", GT_ARRAY, 2, &[inner.clone(), inner].concat())],
        &[],
        &[],
    );
    let e = parse_err(&b);
    assert!(e.contains("nested array"), "{e}");
}

#[test]
fn unknown_value_and_array_element_types_are_rejected() {
    // 未知の値型 (13)。
    let mut b = Vec::new();
    push_str(&mut b, "k");
    b.extend_from_slice(&13u32.to_le_bytes());
    let bytes = build(&[b], &[], &[]);
    let e = parse_err(&bytes);
    assert!(e.contains("unknown value type"), "{e}");

    // 未知の配列要素型 (13) は count 0 でも拒否 (task 5379 の回帰)。
    let bytes = build(&[kv_array("a", 13, 0, &[])], &[], &[]);
    let e = parse_err(&bytes);
    assert!(e.contains("unknown array element type"), "{e}");
}

// ===== tensor table edges =====

#[test]
fn duplicate_tensor_names_are_rejected() {
    let b = build(
        &[],
        &[tensor("dup", &[32], 8, 0), tensor("dup", &[32], 8, 34)],
        &vec![0u8; 68],
    );
    let e = parse_err(&b);
    assert!(e.contains("duplicate tensor name"), "{e}");
}

#[test]
fn overlapping_and_out_of_bounds_tensors_are_rejected() {
    // 重なり: 同じバイト列を指す 2 本。
    let b = build(
        &[],
        &[tensor("a", &[32], 8, 0), tensor("b", &[32], 8, 1)],
        &vec![0u8; 68],
    );
    let e = parse_err(&b);
    assert!(e.contains("overlap"), "{e}");

    // 範囲外: body がバッファ終端を超える (parse は require_body)。
    let b = build(&[], &[tensor("t", &[32], 8, 0)], &vec![0u8; 10]);
    let e = parse_err(&b);
    assert!(e.contains("exceeds file len"), "{e}");
}

#[test]
fn zero_and_non_block_multiple_dims_are_rejected() {
    for dims in [vec![0u64], vec![32, 0], vec![3u64], vec![33]] {
        let b = build(&[], &[tensor("t", &dims, 8, 0)], &vec![0u8; 4096]);
        let e = parse_err(&b);
        assert!(
            e.contains("zero tensor dim") || e.contains("invalid row dims"),
            "dims={dims:?}: {e}"
        );
    }
}

#[test]
fn huge_dims_are_rejected_without_overflow() {
    for dims in [
        vec![u64::MAX],
        vec![u64::MAX / 2, 4],
        vec![1u64 << 32, 1 << 32],
    ] {
        let b = build(&[], &[tensor("t", &dims, 8, 0)], &[]);
        let e = parse_err(&b);
        assert!(
            e.contains("overflow") || e.contains("exceeds usize") || e.contains("invalid row dims"),
            "dims={dims:?}: {e}"
        );
    }
}

#[test]
fn unknown_quant_ids_are_rejected() {
    for ty in [15u32, 24, 999, u32::MAX] {
        let b = build(&[], &[tensor("t", &[32], ty, 0)], &vec![0u8; 34]);
        let e = parse_err(&b);
        assert!(e.contains("unsupported ggml dtype"), "ty={ty}: {e}");
    }
}

#[test]
fn non_aligned_offset_reads_the_declared_bytes() {
    let mut data = vec![0u8; 1 + 34];
    data[1..].fill(0x5a);
    let b = build(&[], &[tensor("t", &[32], 8, 1)], &data);
    let idx = GgufIndex::parse(&b).expect("misaligned offset is allowed");
    let t = idx.tensor("t").expect("tensor");
    assert_eq!(t.byte_offset, idx.data_offset + 1);
    assert_eq!(t.byte_len, 34);
    assert_eq!(&b[t.byte_offset..t.byte_offset + t.byte_len], &data[1..]);
}

#[test]
fn truncated_prefixes_never_panic() {
    let b = build(&[], &[tensor("t.weight", &[32, 2], 8, 0)], &vec![0u8; 68]);
    for cut in 0..b.len() {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufIndex::parse(&b[..cut])))
        {
            Ok(_) => {}
            Err(_) => panic!("prefix {cut} panicked"),
        }
    }
    GgufIndex::parse(&b).expect("complete file");
}

// ===== dequant / dot edges (Q8_0, Q4_K, Q6_K are the K-quants WASM supports) =====

fn wasm_types() -> Vec<(GgmlType, usize, usize)> {
    vec![
        (GgmlType::Q8_0, 32, 34),
        (GgmlType::Q4K, 256, 144),
        (GgmlType::Q6K, 256, 210),
    ]
}

#[test]
fn dequant_row_zero_fills_on_truncated_or_odd_input() {
    for (ty, bs, ts) in wasm_types() {
        // 完全な 1 ブロックは書き込まれる。
        let mut out = vec![f32::NAN; bs];
        dequant_row_into(ty, &vec![0u8; ts], &mut out);
        assert!(out.iter().all(|&v| v == 0.0), "{ty:?}: ゼロスケール");

        // 途中で切れた raw は残りを 0 で埋める (panic しない)。
        let mut out = vec![1.0f32; bs];
        dequant_row_into(ty, &vec![0u8; ts / 2], &mut out);
        assert!(out.iter().all(|&v| v == 0.0), "{ty:?}: 切り詰め");

        // k がブロック長の倍数でない: 端数は 0 埋め。
        let mut out = vec![1.0f32; bs + 7];
        dequant_row_into(ty, &vec![0u8; ts + ts], &mut out);
        assert_eq!(out.len(), bs + 7);
        assert!(out[bs..].iter().all(|&v| v == 0.0), "{ty:?}: 端数");

        // k=0。
        let mut empty: [f32; 0] = [];
        dequant_row_into(ty, &[], &mut empty);

        // NaN / Inf / subnormal スケールで panic しない。
        for bits in [0x7e00u16, 0x7c00, 0x0001] {
            let off = if ty == GgmlType::Q6K { ts - 2 } else { 0 };
            let mut blk = vec![0u8; ts];
            blk[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            let mut out = vec![0.0f32; bs];
            dequant_row_into(ty, &blk, &mut out);
            assert_eq!(out.len(), bs);
        }
    }
}

#[test]
fn matvec_quant_fails_closed_on_bad_shapes() {
    for (ty, bs, ts) in wasm_types() {
        let mut qa = QuantAct::new(bs);
        let x = vec![0.5f32; bs];

        // 正常: 1 行 1 ブロック。
        let mut out = vec![f32::NAN; 1];
        matvec_quant(ty, &vec![0u8; ts], bs, 1, &x, &mut qa, &mut out);
        assert!(out[0].is_finite(), "{ty:?}: 正常系が非有限");

        // k がブロック長の倍数でない -> 出力は 0。
        let mut out = vec![1.0f32; 1];
        matvec_quant(ty, &vec![0u8; ts], bs - 1, 1, &x, &mut qa, &mut out);
        assert_eq!(out[0], 0.0, "{ty:?}: 非倍数 k が 0 でない");

        // raw が 1 行に満たない -> 出力は 0。
        let mut out = vec![1.0f32; 1];
        matvec_quant(ty, &vec![0u8; ts / 2], bs, 1, &x, &mut qa, &mut out);
        assert_eq!(out[0], 0.0, "{ty:?}: 切り詰め raw が 0 でない");

        // x が k に満たない -> 出力は 0。
        let mut out = vec![1.0f32; 1];
        matvec_quant(ty, &vec![0u8; ts], bs, 1, &x[..bs - 1], &mut qa, &mut out);
        assert_eq!(out[0], 0.0, "{ty:?}: 短い x が 0 でない");

        // out が 0 長でも panic しない。
        matvec_quant(ty, &vec![0u8; ts], bs, 1, &x, &mut qa, &mut []);
    }
}
