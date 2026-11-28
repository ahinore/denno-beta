//! Task 2617: `gguf.rs` のメタデータ層を GGUF v3 の全 13 値型
//! (u8/i8/u16/i16/u32/i32/f32/bool/string/array/u64/i64/f64) について監査し、
//! 空配列・ネスト配列の拒否・不正 UTF-8・途中で切れた値・alignment の型と境界を
//! 不変条件として固定する。
//!
//! 対象は公開 API (`GgufHeader::parse`) のみ。ファイル I/O なし・CPU のみ・決定的。
//!
//! 監査で確認した既存の挙動 (テストで固定する):
//! - 13 型すべてが `GgufValue` の対応する変種に入る (符号付きは 2 の補数解釈)
//! - 配列は要素型 12 種すべてを受け付け、要素数 0 でも要素型を検査する
//! - `array<array>` と未知の要素型 (13 以上) は要素数 0 でも `Err`
//! - 文字列 (キー・値・配列要素) の不正 UTF-8 は置換文字へ lossy 変換され、
//!   消費バイト数は宣言長のまま (後続の KV がずれない)
//! - 途中で切れた値はすべて `EOF` で始まる `Err` (パニックしない)
//! - 巨大な宣言要素数でも確保量はバッファ長で頭打ちになり、`EOF` で落ちる
//! - `general.alignment` は整数型 (符号付きを含む) なら受け付け、浮動小数・
//!   文字列は既定 32 に落ちる。0 / 非 2 の冪 / 2^24 超は `Err`
//! - `data_start` はヘッダ末尾を alignment に切り上げた値

use denno_engine::gguf::{GgufHeader, GgufValue};

const MAGIC: u32 = 0x4655_4747;
const VERSION: u32 = 3;

// gguf.h の enum gguf_type と同一
const GT_U8: u32 = 0;
const GT_I8: u32 = 1;
const GT_U16: u32 = 2;
const GT_I16: u32 = 3;
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_F32: u32 = 6;
const GT_BOOL: u32 = 7;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;
const GT_I64: u32 = 11;
const GT_F64: u32 = 12;

/// 配列要素として並べる 12 種 (GT_ARRAY を除く全型)。
const SCALAR_TYS: [u32; 12] = [
    GT_U8, GT_I8, GT_U16, GT_I16, GT_U32, GT_I32, GT_F32, GT_BOOL, GT_STRING, GT_U64, GT_I64,
    GT_F64,
];

// ggml type id (F32 は blck=1 / type_size=4)
const TY_F32: u32 = 0;

// ===== 合成 GGUF の組み立て =====

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// 文字列ペイロード (u64 長 + 生バイト)。不正 UTF-8 を渡せるよう `&[u8]`。
fn str_payload(b: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(8 + b.len());
    u64b(&mut v, b.len() as u64);
    v.extend_from_slice(b);
    v
}

fn v_str(s: &str) -> Vec<u8> {
    v_str_raw(s.as_bytes())
}

fn v_str_raw(b: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    u32b(&mut v, GT_STRING);
    v.extend_from_slice(&str_payload(b));
    v
}

/// 型 id + ペイロード。
fn v_scalar(ty: u32, payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    u32b(&mut v, ty);
    v.extend_from_slice(payload);
    v
}

/// 配列 (要素型 u32 + 件数 u64 + 要素ペイロード列)。要素は型 id を含めない。
fn v_arr(elem_ty: u32, elems: &[Vec<u8>]) -> Vec<u8> {
    let mut v = Vec::new();
    u32b(&mut v, GT_ARRAY);
    u32b(&mut v, elem_ty);
    u64b(&mut v, elems.len() as u64);
    for e in elems {
        v.extend_from_slice(e);
    }
    v
}

/// 宣言要素数だけを任意に書ける配列 (要素ペイロードは呼び出し側が用意)。
fn v_arr_count(elem_ty: u32, count: u64, elems: &[Vec<u8>]) -> Vec<u8> {
    let mut v = Vec::new();
    u32b(&mut v, GT_ARRAY);
    u32b(&mut v, elem_ty);
    u64b(&mut v, count);
    for e in elems {
        v.extend_from_slice(e);
    }
    v
}

struct T {
    name: &'static str,
    dims: &'static [u64],
    ty: u32,
    offset: u64,
}

/// ヘッダ + データ部を組み立てる。`pad` はデータ部先頭の切り上げ単位、
/// `data_len` はデータ部のバイト数 (0 埋め)。
fn gguf<K: AsRef<[u8]>>(
    kvs: &[(K, Vec<u8>)],
    tensors: &[T],
    pad: usize,
    data_len: usize,
) -> Vec<u8> {
    let mut b = Vec::new();
    u32b(&mut b, MAGIC);
    u32b(&mut b, VERSION);
    u64b(&mut b, tensors.len() as u64);
    u64b(&mut b, kvs.len() as u64);
    for (k, v) in kvs {
        b.extend_from_slice(&str_payload(k.as_ref()));
        b.extend_from_slice(v);
    }
    for t in tensors {
        b.extend_from_slice(&str_payload(t.name.as_bytes()));
        u32b(&mut b, t.dims.len() as u32);
        for d in t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    while b.len() % pad != 0 {
        b.push(0);
    }
    let n = b.len();
    b.resize(n + data_len, 0);
    b
}

/// KV 1 件だけのヘッダ (テンソル 0 個・データ部なし)。
fn one(key: &str, value: Vec<u8>) -> GgufValue {
    let b = gguf(&[(key.as_bytes(), value)], &[], 1, 0);
    let h = GgufHeader::parse(&b).expect("parse は成功するはず");
    h.get(key).expect("key が取れるはず").clone()
}

/// 失敗したパースの生メッセージ (`GgufError` の内側の文字列)。
/// `Display` は "gguf: " を前置するので、呼び出し側 (`inspect`) が
/// "EOF" 判定に使う生文字列の方を返す。
fn one_err(key: &str, value: Vec<u8>) -> String {
    let b = gguf(&[(key.as_bytes(), value)], &[], 1, 0);
    GgufHeader::parse(&b).expect_err("parse は失敗するはず").0
}

fn round_up(x: u64, align: u64) -> u64 {
    (x + align - 1) & !(align - 1)
}

// ===== 1. 13 型のスカラ =====

#[test]
fn t2617_scalar_all_13_types_exact() {
    let kvs: Vec<(&[u8], Vec<u8>)> = vec![
        (b"u8", v_scalar(GT_U8, &[255])),
        (b"i8", v_scalar(GT_I8, &[0x80])), // -128
        (b"u16", v_scalar(GT_U16, &0xffffu16.to_le_bytes())),
        (b"i16", v_scalar(GT_I16, &0x8000u16.to_le_bytes())), // -32768
        (b"u32", v_scalar(GT_U32, &u32::MAX.to_le_bytes())),
        (b"i32", v_scalar(GT_I32, &(i32::MIN as u32).to_le_bytes())),
        (b"f32", v_scalar(GT_F32, &1.5f32.to_bits().to_le_bytes())),
        (b"bool0", v_scalar(GT_BOOL, &[0])),
        (b"bool1", v_scalar(GT_BOOL, &[1])),
        (b"str", v_str("こんにちは")),
        (
            b"arr",
            v_arr(
                GT_U16,
                &[1u16.to_le_bytes().to_vec(), 2u16.to_le_bytes().to_vec()],
            ),
        ),
        (b"u64", v_scalar(GT_U64, &u64::MAX.to_le_bytes())),
        (b"i64", v_scalar(GT_I64, &(i64::MIN as u64).to_le_bytes())),
        (
            b"f64",
            v_scalar(GT_F64, &(-2.25f64).to_bits().to_le_bytes()),
        ),
    ];
    let b = gguf(&kvs, &[], 1, 0);
    let h = GgufHeader::parse(&b).expect("全 13 型のヘッダが読めるはず");
    assert_eq!(h.metadata.len(), kvs.len(), "全 KV が入る");

    assert!(matches!(h.get("u8"), Some(GgufValue::U8(255))));
    assert!(matches!(h.get("i8"), Some(GgufValue::I8(-128))));
    assert!(matches!(h.get("u16"), Some(GgufValue::U16(65535))));
    assert!(matches!(h.get("i16"), Some(GgufValue::I16(-32768))));
    assert!(matches!(h.get("u32"), Some(GgufValue::U32(u32::MAX))));
    assert!(matches!(h.get("i32"), Some(GgufValue::I32(i32::MIN))));
    match h.get("f32") {
        Some(GgufValue::F32(v)) => assert_eq!(v.to_bits(), 1.5f32.to_bits()),
        other => panic!("f32 が F32 でない: {other:?}"),
    }
    assert!(matches!(h.get("bool0"), Some(GgufValue::Bool(false))));
    assert!(matches!(h.get("bool1"), Some(GgufValue::Bool(true))));
    assert_eq!(h.get("str").and_then(|v| v.as_str()), Some("こんにちは"));
    assert_eq!(h.get("arr").and_then(|v| v.as_array_len()), Some(2));
    assert!(matches!(h.get("u64"), Some(GgufValue::U64(u64::MAX))));
    assert!(matches!(h.get("i64"), Some(GgufValue::I64(i64::MIN))));
    match h.get("f64") {
        Some(GgufValue::F64(v)) => assert_eq!(v.to_bits(), (-2.25f64).to_bits()),
        other => panic!("f64 が F64 でない: {other:?}"),
    }

    // アクセサの守備範囲: 整数 8 種は as_u64、浮動 2 種は as_f32、
    // bool / string / array は as_u64 / as_f32 で None。
    for k in ["u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64"] {
        assert!(h.get(k).and_then(|v| v.as_u64()).is_some(), "{k}: as_u64");
    }
    for k in ["f32", "f64"] {
        assert!(h.get(k).and_then(|v| v.as_f32()).is_some(), "{k}: as_f32");
        assert!(
            h.get(k).and_then(|v| v.as_u64()).is_none(),
            "{k}: as_u64 は None"
        );
    }
    for k in ["bool0", "bool1", "str", "arr"] {
        assert!(
            h.get(k).and_then(|v| v.as_u64()).is_none(),
            "{k}: as_u64 は None"
        );
        assert!(
            h.get(k).and_then(|v| v.as_f32()).is_none(),
            "{k}: as_f32 は None"
        );
    }
    // 負の符号付き整数は 2 の補数として u64 に写る (既存の as_u64 の意味)。
    assert_eq!(h.get("i8").and_then(|v| v.as_u64()), Some(u64::MAX - 127));
    assert_eq!(
        h.get("i16").and_then(|v| v.as_u64()),
        Some(u64::MAX - 32767)
    );
    assert_eq!(
        h.get("i32").and_then(|v| v.as_u64()),
        Some(u64::MAX - (i32::MAX as u64))
    );
    assert_eq!(h.get("i64").and_then(|v| v.as_u64()), Some(1u64 << 63));
}

// ===== 2. 全要素型の配列 =====

/// 要素型ごとの 3 要素ペイロード。
fn arr_payloads(elem_ty: u32) -> Vec<Vec<u8>> {
    match elem_ty {
        GT_U8 => vec![vec![0], vec![1], vec![255]],
        GT_I8 => vec![vec![0], vec![0x7f], vec![0x80]],
        GT_U16 => vec![
            0u16.to_le_bytes().to_vec(),
            1u16.to_le_bytes().to_vec(),
            u16::MAX.to_le_bytes().to_vec(),
        ],
        GT_I16 => vec![
            0u16.to_le_bytes().to_vec(),
            0x7fffu16.to_le_bytes().to_vec(),
            0x8000u16.to_le_bytes().to_vec(),
        ],
        GT_U32 => vec![
            0u32.to_le_bytes().to_vec(),
            1u32.to_le_bytes().to_vec(),
            u32::MAX.to_le_bytes().to_vec(),
        ],
        GT_I32 => vec![
            0u32.to_le_bytes().to_vec(),
            0x7fff_ffffu32.to_le_bytes().to_vec(),
            0x8000_0000u32.to_le_bytes().to_vec(),
        ],
        GT_F32 => vec![
            0.0f32.to_le_bytes().to_vec(),
            1.5f32.to_le_bytes().to_vec(),
            (-0.5f32).to_le_bytes().to_vec(),
        ],
        GT_BOOL => vec![vec![0], vec![1], vec![7]],
        GT_STRING => vec![
            str_payload(b""),
            str_payload(b"a"),
            str_payload("日本".as_bytes()),
        ],
        GT_U64 => vec![
            0u64.to_le_bytes().to_vec(),
            1u64.to_le_bytes().to_vec(),
            u64::MAX.to_le_bytes().to_vec(),
        ],
        GT_I64 => vec![
            0u64.to_le_bytes().to_vec(),
            1u64.to_le_bytes().to_vec(),
            (i64::MIN as u64).to_le_bytes().to_vec(),
        ],
        GT_F64 => vec![
            0.0f64.to_le_bytes().to_vec(),
            1.5f64.to_le_bytes().to_vec(),
            (-0.5f64).to_le_bytes().to_vec(),
        ],
        other => panic!("未定義の要素型 {other}"),
    }
}

fn elem_matches(elem_ty: u32, got: &GgufValue, idx: usize) -> bool {
    match (elem_ty, idx) {
        (GT_U8, 0) => matches!(got, GgufValue::U8(0)),
        (GT_U8, 1) => matches!(got, GgufValue::U8(1)),
        (GT_U8, 2) => matches!(got, GgufValue::U8(255)),
        (GT_I8, 0) => matches!(got, GgufValue::I8(0)),
        (GT_I8, 1) => matches!(got, GgufValue::I8(127)),
        (GT_I8, 2) => matches!(got, GgufValue::I8(-128)),
        (GT_U16, 0) => matches!(got, GgufValue::U16(0)),
        (GT_U16, 1) => matches!(got, GgufValue::U16(1)),
        (GT_U16, 2) => matches!(got, GgufValue::U16(u16::MAX)),
        (GT_I16, 0) => matches!(got, GgufValue::I16(0)),
        (GT_I16, 1) => matches!(got, GgufValue::I16(i16::MAX)),
        (GT_I16, 2) => matches!(got, GgufValue::I16(i16::MIN)),
        (GT_U32, 0) => matches!(got, GgufValue::U32(0)),
        (GT_U32, 1) => matches!(got, GgufValue::U32(1)),
        (GT_U32, 2) => matches!(got, GgufValue::U32(u32::MAX)),
        (GT_I32, 0) => matches!(got, GgufValue::I32(0)),
        (GT_I32, 1) => matches!(got, GgufValue::I32(i32::MAX)),
        (GT_I32, 2) => matches!(got, GgufValue::I32(i32::MIN)),
        (GT_F32, 0) => matches!(got, GgufValue::F32(v) if v.to_bits() == 0.0f32.to_bits()),
        (GT_F32, 1) => matches!(got, GgufValue::F32(v) if v.to_bits() == 1.5f32.to_bits()),
        (GT_F32, 2) => matches!(got, GgufValue::F32(v) if v.to_bits() == (-0.5f32).to_bits()),
        (GT_BOOL, 0) => matches!(got, GgufValue::Bool(false)),
        (GT_BOOL, 1) => matches!(got, GgufValue::Bool(true)),
        (GT_BOOL, 2) => matches!(got, GgufValue::Bool(true)), // 0 以外は true
        (GT_STRING, 0) => matches!(got, GgufValue::Str(s) if s.is_empty()),
        (GT_STRING, 1) => matches!(got, GgufValue::Str(s) if s == "a"),
        (GT_STRING, 2) => matches!(got, GgufValue::Str(s) if s == "日本"),
        (GT_U64, 0) => matches!(got, GgufValue::U64(0)),
        (GT_U64, 1) => matches!(got, GgufValue::U64(1)),
        (GT_U64, 2) => matches!(got, GgufValue::U64(u64::MAX)),
        (GT_I64, 0) => matches!(got, GgufValue::I64(0)),
        (GT_I64, 1) => matches!(got, GgufValue::I64(1)),
        (GT_I64, 2) => matches!(got, GgufValue::I64(i64::MIN)),
        (GT_F64, 0) => matches!(got, GgufValue::F64(v) if v.to_bits() == 0.0f64.to_bits()),
        (GT_F64, 1) => matches!(got, GgufValue::F64(v) if v.to_bits() == 1.5f64.to_bits()),
        (GT_F64, 2) => matches!(got, GgufValue::F64(v) if v.to_bits() == (-0.5f64).to_bits()),
        _ => false,
    }
}

#[test]
fn t2617_array_of_every_scalar_element_type() {
    for elem_ty in SCALAR_TYS {
        let payloads = arr_payloads(elem_ty);
        assert_eq!(payloads.len(), 3);
        let v = one("a", v_arr(elem_ty, &payloads));
        let GgufValue::Arr(items) = &v else {
            panic!("要素型 {elem_ty}: 配列でない: {v:?}");
        };
        assert_eq!(items.len(), 3, "要素型 {elem_ty}: 要素数");
        for (i, it) in items.iter().enumerate() {
            assert!(
                elem_matches(elem_ty, it, i),
                "要素型 {elem_ty}: 要素 {i} = {it:?}"
            );
        }
        // 配列自体は整数として読めない (要素は読める)。
        assert!(v.as_u64().is_none(), "要素型 {elem_ty}: 配列の as_u64");
        assert_eq!(v.as_array_len(), Some(3));
    }
}

// ===== 3. 空配列 (全要素型) =====

#[test]
fn t2617_empty_array_each_element_type() {
    for elem_ty in SCALAR_TYS {
        let v = one("empty", v_arr(elem_ty, &[]));
        let GgufValue::Arr(items) = &v else {
            panic!("要素型 {elem_ty}: 空配列が配列でない: {v:?}");
        };
        assert!(items.is_empty(), "要素型 {elem_ty}: 要素が 0 個でない");
        assert_eq!(v.as_array_len(), Some(0));
    }
    // 空配列でも要素型は検査される (task 2437 の不変条件を再固定)。
    for bad in [GT_ARRAY, 13, 14, 255, u32::MAX] {
        let msg = one_err("empty", v_arr(bad, &[]));
        assert!(
            msg.contains("未知の配列要素型"),
            "要素型 {bad}: 期待したメッセージでない: {msg}"
        );
    }
}

// ===== 4. ネスト配列の拒否 =====

#[test]
fn t2617_nested_arrays_rejected() {
    // array<array<u8>> (要素数 1)。内側の配列は型 id 9 + 要素型 + 件数 + 要素。
    let inner = {
        let mut v = Vec::new();
        u32b(&mut v, GT_ARRAY);
        u32b(&mut v, GT_U8);
        u64b(&mut v, 1);
        v.push(7);
        v
    };
    let msg = one_err("nested", v_arr(GT_ARRAY, &[inner.clone()]));
    assert!(msg.contains("未知の配列要素型 9"), "メッセージ: {msg}");

    // array<array<u8>> (要素数 0) も拒否。
    let msg = one_err("nested0", v_arr(GT_ARRAY, &[]));
    assert!(msg.contains("未知の配列要素型 9"), "メッセージ: {msg}");

    // 3 段ネストの宣言も同じ経路で落ちる。
    let msg = one_err("nested3", v_arr(GT_ARRAY, &[inner.clone(), inner]));
    assert!(msg.contains("未知の配列要素型 9"), "メッセージ: {msg}");
}

// ===== 5. 未知の値型 =====

#[test]
fn t2617_unknown_value_type_ids_rejected() {
    for ty in [13u32, 14, 100, u32::MAX] {
        let msg = one_err("k", v_scalar(ty, &[0, 0, 0, 0, 0, 0, 0, 0]));
        assert!(
            msg.contains("未知のメタデータ型"),
            "型 {ty}: メッセージ: {msg}"
        );
    }
    // 12 (f64) までが有効であることの対照。
    let b = gguf(
        &[(b"k", v_scalar(GT_F64, &0.0f64.to_le_bytes()))],
        &[],
        1,
        0,
    );
    assert!(GgufHeader::parse(&b).is_ok());
}

// ===== 6. 不正 UTF-8 =====

#[test]
fn t2617_malformed_utf8_is_lossy_and_does_not_desync() {
    // 値: "f" + 0x80 + "o" (不正 1 バイト)。置換文字 1 個になる。
    let v = one("bad", v_str_raw(&[b'f', 0x80, b'o']));
    let s = v.as_str().expect("文字列として読めるはず");
    assert_eq!(s, "f\u{FFFD}o");
    assert_eq!(s.chars().count(), 3);

    // 不正バイト列でも消費バイト数は宣言長のまま。後続の KV がずれない。
    let kvs: Vec<(&[u8], Vec<u8>)> = vec![
        (b"a", v_str_raw(&[0xff, 0xfe])),
        (b"b", v_scalar(GT_U32, &42u32.to_le_bytes())),
        (b"c", v_str_raw(&[0xe3, 0x81])), // 途中で切れた 3 バイト列
    ];
    let b = gguf(&kvs, &[], 1, 0);
    let h = GgufHeader::parse(&b).expect("不正 UTF-8 でもヘッダは読める");
    assert_eq!(
        h.get("a").and_then(|v| v.as_str()),
        Some("\u{FFFD}\u{FFFD}")
    );
    assert!(matches!(h.get("b"), Some(GgufValue::U32(42))));
    assert_eq!(h.get("c").and_then(|v| v.as_str()), Some("\u{FFFD}"));
    assert_eq!(h.metadata.len(), 3);

    // キー側も lossy (キーが不正でもヘッダは落ちない)。
    let b = gguf(&[(&[b'k', 0x80], v_scalar(GT_U8, &[7]))], &[], 1, 0);
    let h = GgufHeader::parse(&b).expect("不正 UTF-8 キーでも読める");
    assert!(matches!(h.get("k\u{FFFD}"), Some(GgufValue::U8(7))));

    // 配列要素の文字列も同じ規則。
    let v = one(
        "arr",
        v_arr(GT_STRING, &[str_payload(b"ok"), str_payload(&[0xc3])]),
    );
    let GgufValue::Arr(items) = &v else {
        panic!("配列でない")
    };
    assert_eq!(items[0].as_str(), Some("ok"));
    assert_eq!(items[1].as_str(), Some("\u{FFFD}"));

    // 埋め込み NUL はそのまま保持される (長さで切るので C 文字列扱いにならない)。
    let v = one("nul", v_str_raw(b"a\0b"));
    assert_eq!(v.as_str(), Some("a\u{0}b"));
}

// ===== 7. 途中で切れた値 =====

fn scalar_payload(ty: u32) -> Vec<u8> {
    match ty {
        GT_U8 | GT_I8 | GT_BOOL => vec![1],
        GT_U16 | GT_I16 => 1u16.to_le_bytes().to_vec(),
        GT_U32 | GT_I32 | GT_F32 => 1u32.to_le_bytes().to_vec(),
        GT_U64 | GT_I64 | GT_F64 => 1u64.to_le_bytes().to_vec(),
        GT_STRING => str_payload(b"abcd"),
        other => panic!("未定義の型 {other}"),
    }
}

#[test]
fn t2617_truncated_scalar_values_are_eof_errors() {
    for ty in SCALAR_TYS {
        let mut value = v_scalar(ty, &scalar_payload(ty));
        value.pop(); // 最後の 1 バイトを落とす
        let msg = one_err("k", value);
        assert!(msg.starts_with("EOF"), "型 {ty}: EOF で始まらない: {msg}");
    }
    // 型 id すら無い (値の先頭で切れている)。
    let msg = one_err("k", Vec::new());
    assert!(msg.starts_with("EOF"), "空の値: {msg}");

    // 文字列の宣言長が残りより大きい。
    let mut v = Vec::new();
    u32b(&mut v, GT_STRING);
    u64b(&mut v, 10);
    v.extend_from_slice(b"abc");
    let msg = one_err("k", v);
    assert!(msg.starts_with("EOF (string)"), "文字列: {msg}");
}

#[test]
fn t2617_truncated_array_elements_are_eof_errors() {
    // 3 宣言で 2 要素しかない。
    let msg = one_err(
        "a",
        v_arr_count(
            GT_U32,
            3,
            &[1u32.to_le_bytes().to_vec(), 2u32.to_le_bytes().to_vec()],
        ),
    );
    assert!(msg.starts_with("EOF (u32)"), "メッセージ: {msg}");

    // 要素型だけあって件数が無い。
    let mut v = Vec::new();
    u32b(&mut v, GT_ARRAY);
    u32b(&mut v, GT_U8);
    let msg = one_err("a", v);
    assert!(msg.starts_with("EOF"), "件数欠落: {msg}");

    // 要素型も無い。
    let mut v = Vec::new();
    u32b(&mut v, GT_ARRAY);
    let msg = one_err("a", v);
    assert!(msg.starts_with("EOF"), "要素型欠落: {msg}");

    // 文字列要素が途中で切れる。
    let mut payload = str_payload(b"abcdef");
    payload.pop();
    let msg = one_err("a", v_arr_count(GT_STRING, 1, &[payload]));
    assert!(msg.starts_with("EOF (string)"), "文字列要素: {msg}");
}

// ===== 8. 巨大な宣言要素数 =====

#[test]
fn t2617_huge_array_count_is_bounded_and_eof() {
    // u64::MAX 宣言 + 実要素 1 個: 確保はバッファ長で頭打ち、読み進めて EOF。
    let msg = one_err("a", v_arr_count(GT_U8, u64::MAX, &[vec![1], vec![2]]));
    assert!(msg.starts_with("EOF (u8)"), "u64::MAX: {msg}");

    // 2^32 宣言 (usize には収まる): 同じく EOF。
    let msg = one_err("a", v_arr_count(GT_U32, 1u64 << 32, &[vec![0, 0, 0, 0]]));
    assert!(msg.starts_with("EOF (u32)"), "2^32: {msg}");

    // 文字列要素でも同じ (8 B ずつ消費して必ず尽きる)。
    // 文字列要素は 1 個目を読んだ後、次の長さ (u64) で尽きる。
    let msg = one_err("a", v_arr_count(GT_STRING, u64::MAX, &[str_payload(b"x")]));
    assert!(msg.starts_with("EOF"), "文字列: {msg}");

    // ちょうど宣言数ぶん揃っていれば Ok (境界)。
    let v = one("a", v_arr_count(GT_U8, 3, &[vec![1], vec![2], vec![3]]));
    assert_eq!(v.as_array_len(), Some(3));
}

// ===== 9. alignment: 整数型はすべて受理 =====

#[test]
fn t2617_alignment_accepts_every_integer_type() {
    let tensors = [T {
        name: "w",
        dims: &[8],
        ty: TY_F32,
        offset: 0,
    }];
    let int_values: [Vec<u8>; 8] = [
        v_scalar(GT_U8, &[64]),
        v_scalar(GT_U16, &64u16.to_le_bytes()),
        v_scalar(GT_U32, &64u32.to_le_bytes()),
        v_scalar(GT_U64, &64u64.to_le_bytes()),
        v_scalar(GT_I8, &[64]),
        v_scalar(GT_I16, &64i16.to_le_bytes()),
        v_scalar(GT_I32, &64i32.to_le_bytes()),
        v_scalar(GT_I64, &64i64.to_le_bytes()),
    ];
    for (i, val) in int_values.iter().enumerate() {
        let kvs: Vec<(&[u8], Vec<u8>)> = vec![
            (b"general.alignment", val.clone()),
            (b"general.architecture", v_str("qwen3_5")),
        ];
        let header_end = gguf(&kvs, &tensors, 1, 0).len() as u64;
        let b = gguf(&kvs, &tensors, 64, 32);
        let h = GgufHeader::parse(&b).expect("整数型の alignment は通るはず");
        assert_eq!(h.alignment, 64, "整数型 {i}: alignment");
        assert_eq!(
            h.data_start,
            round_up(header_end, 64),
            "整数型 {i}: data_start"
        );
        assert_eq!(h.data_start % 64, 0, "整数型 {i}: 整列");
        assert_eq!(
            h.tensor_range("w").expect("範囲"),
            (h.data_start, h.data_start + 32)
        );
    }
}

#[test]
fn t2617_alignment_non_integer_types_fall_back_to_default() {
    // 浮動小数・文字列・bool・配列は as_u64 が None なので既定 32 に落ちる
    // (既存挙動の固定。壊れた alignment でデータ部を飛ばさない安全側の扱い)。
    for val in [
        v_scalar(GT_F32, &64.0f32.to_le_bytes()),
        v_scalar(GT_F64, &64.0f64.to_le_bytes()),
        v_str("64"),
        v_scalar(GT_BOOL, &[1]),
        v_arr(GT_U8, &[vec![64]]),
    ] {
        let v = one("general.alignment", val.clone());
        assert!(v.as_u64().is_none(), "as_u64 は None のはず: {v:?}");
        let b = gguf(&[(b"general.alignment", val)], &[], 1, 0);
        assert_eq!(
            GgufHeader::parse(&b).expect("通る").alignment,
            32,
            "既定は 32: {v:?}"
        );
    }
    // キーが無いときも 32。
    let b = gguf::<&[u8]>(&[], &[], 1, 0);
    assert_eq!(GgufHeader::parse(&b).expect("通る").alignment, 32);
}

// ===== 10. alignment: 境界 =====

#[test]
fn t2617_alignment_bounds() {
    let ok = [
        1u32,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        1024,
        1 << 16,
        1 << 20,
        1 << 24,
    ];
    for a in ok {
        let kvs: Vec<(&[u8], Vec<u8>)> =
            vec![(b"general.alignment", v_scalar(GT_U32, &a.to_le_bytes()))];
        let header_end = gguf(&kvs, &[], 1, 0).len() as u64;
        let b = gguf(&kvs, &[], 1, 0);
        let h = GgufHeader::parse(&b).unwrap_or_else(|e| panic!("alignment={a} が落ちた: {e}"));
        assert_eq!(h.alignment, a as u64, "alignment={a}");
        assert_eq!(
            h.data_start,
            round_up(header_end, a as u64),
            "alignment={a}: data_start"
        );
        assert_eq!(h.data_start % a as u64, 0, "alignment={a}: 整列");
    }
    let bad = [0u32, 3, 5, 24, 48, 100, (1 << 24) + 1, 1 << 25, u32::MAX];
    for a in bad {
        let kvs: Vec<(&[u8], Vec<u8>)> =
            vec![(b"general.alignment", v_scalar(GT_U32, &a.to_le_bytes()))];
        let b = gguf(&kvs, &[], 1, 0);
        let e = GgufHeader::parse(&b).expect_err(&format!("alignment={a} は落ちるはず"));
        let msg = e.0;
        assert!(
            msg.contains("2の冪") || msg.contains("大きすぎる"),
            "alignment={a}: メッセージ: {msg}"
        );
    }
    // alignment=1 はヘッダ末尾ちょうど。
    let kvs: Vec<(&[u8], Vec<u8>)> =
        vec![(b"general.alignment", v_scalar(GT_U32, &1u32.to_le_bytes()))];
    let b = gguf(&kvs, &[], 1, 0);
    let h = GgufHeader::parse(&b).expect("alignment=1");
    assert_eq!(h.data_start, b.len() as u64);
}

// ===== 11. data_start とテンソル範囲 =====

#[test]
fn t2617_data_start_rounds_up_and_tensor_range_matches() {
    let tensors = [
        T {
            name: "w0",
            dims: &[32],
            ty: TY_F32,
            offset: 0,
        },
        T {
            name: "w1",
            dims: &[32],
            ty: TY_F32,
            offset: 128,
        },
    ];
    // alignment 無し (既定 32) と 128 / 256 で同じテンソル表を読む。
    for align in [32usize, 128, 256] {
        let kvs: Vec<(&[u8], Vec<u8>)> = if align == 32 {
            vec![(b"general.architecture", v_str("qwen3_5"))]
        } else {
            vec![
                (
                    b"general.alignment",
                    v_scalar(GT_U32, &(align as u32).to_le_bytes()),
                ),
                (b"general.architecture", v_str("qwen3_5")),
            ]
        };
        let header_end = gguf(&kvs, &tensors, 1, 0).len() as u64;
        let b = gguf(&kvs, &tensors, align, 256);
        let h = GgufHeader::parse(&b).expect("ヘッダ");
        assert_eq!(h.alignment, align as u64, "align {align}");
        assert_eq!(
            h.data_start,
            round_up(header_end, align as u64),
            "align {align}"
        );
        assert!(
            h.data_start >= header_end,
            "align {align}: ヘッダを食っていない"
        );
        assert!(
            (h.data_start as usize) + 256 <= b.len(),
            "align {align}: データ部が収まる"
        );
        // nbytes = 32 要素 * 4 B (F32)
        assert_eq!(h.tensor("w0").expect("w0").nbytes, 128);
        assert_eq!(
            h.tensor_range("w0").expect("w0"),
            (h.data_start, h.data_start + 128)
        );
        assert_eq!(
            h.tensor_range("w1").expect("w1"),
            (h.data_start + 128, h.data_start + 256)
        );
        assert_eq!(h.tensor_order, vec!["w0".to_string(), "w1".to_string()]);
    }
}

// ===== 12. 13 型が同じヘッダに混在しても位置がずれない =====

#[test]
fn t2617_mixed_all_types_positions_stay_aligned() {
    // 全型を 1 つのヘッダに並べ、型ごとに番兵の U32 を後ろへ置いて、
    // どの型でも消費バイト数が正しい (後続の KV がずれない) ことを確かめる。
    // キーは型ごとに一意にする (重複キーは後勝ちで上書きされるため)。
    let mut kvs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for (i, ty) in SCALAR_TYS.iter().copied().enumerate() {
        kvs.push((
            format!("t.{i}.scalar").into_bytes(),
            v_scalar(ty, &scalar_payload(ty)),
        ));
        kvs.push((
            format!("s{i}").into_bytes(),
            v_scalar(GT_U32, &(0xDEAD_0000u32 + i as u32).to_le_bytes()),
        ));
        kvs.push((
            format!("t.{i}.arr").into_bytes(),
            v_arr(ty, &arr_payloads(ty)),
        ));
    }
    let b = gguf(&kvs, &[], 1, 0);
    let h = GgufHeader::parse(&b).expect("混在ヘッダ");
    assert_eq!(h.metadata.len(), kvs.len());
    for (i, ty) in SCALAR_TYS.iter().copied().enumerate() {
        let sentinel = format!("s{i}");
        assert_eq!(
            h.get(&sentinel).and_then(|v| v.as_u64()),
            Some(0xDEAD_0000 + i as u64),
            "要素型 {ty}: 番兵 {sentinel}"
        );
        let arr = h.get(&format!("t.{i}.arr")).expect("配列");
        assert_eq!(arr.as_array_len(), Some(3), "要素型 {ty}");
    }
}
