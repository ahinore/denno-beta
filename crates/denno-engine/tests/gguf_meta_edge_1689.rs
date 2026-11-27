//! Task 1689: GGUF メタデータ値型 (スカラ全種 / 配列 / UTF-8 / getter の型不一致) の境界テスト。
//!
//! `GgufHeader::parse` は先頭バッファだけでヘッダを読める公開 API なので、
//! ここではバイト列を組み立てて渡す (ファイル I/O なし・CPU のみ・決定的)。
//!
//! 対象:
//! - スカラ型 u8/i8/u16/i16/u32/i32/u64/i64/f32/f64/bool/string の往復
//!   (境界値・2 の補数・NaN/INF/-0.0 を含む)
//! - 空配列 / 各要素型のフラット配列 / ネスト配列の拒否
//! - UTF-8 文字列 (空・多バイト・4 バイト符号点・NUL/改行埋め込み・不正 UTF-8)
//! - getter (`as_u64` / `as_f32` / `as_str` / `as_bool` / `as_array_len`) の
//!   型不一致時の `None` 返却 (パニックしない)
//! - 途中で切れた値・宣言長がバッファを超える値が `Err("EOF...")` になる
//!
//! デバッグ出力は出さない。

use denno_engine::gguf::{GgufError, GgufHeader, GgufValue};

const MAGIC: u32 = 0x4655_4747;

// gguf.h の enum gguf_type と同一の値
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

// ===== ヘッダ組み立て =====

/// GGUF v3 ヘッダをメモリ上で組み立てる。テンソルは 0 個。
struct Header {
    kvs: Vec<u8>,
    kv_count: u64,
}

impl Header {
    fn new() -> Self {
        Header {
            kvs: Vec::new(),
            kv_count: 0,
        }
    }

    /// メタデータ KV を 1 件追加する。`val` は型タグを除いた値バイト列。
    fn kv_raw(&mut self, key: &[u8], ty: u32, val: &[u8]) -> &mut Self {
        self.kvs
            .extend_from_slice(&(key.len() as u64).to_le_bytes());
        self.kvs.extend_from_slice(key);
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.kvs.extend_from_slice(val);
        self.kv_count += 1;
        self
    }

    fn kv(&mut self, key: &str, ty: u32, val: &[u8]) -> &mut Self {
        self.kv_raw(key.as_bytes(), ty, val)
    }

    /// magic / version / 件数 / KV 列を連結した先頭バッファ。
    fn build(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&MAGIC.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&self.kv_count.to_le_bytes());
        b.extend_from_slice(&self.kvs);
        b
    }
}

fn parse(b: &[u8]) -> Result<GgufHeader, GgufError> {
    GgufHeader::parse(b)
}

/// KV 1 件だけのヘッダを組んで値を取り出す。
fn one(key: &str, ty: u32, val: &[u8]) -> GgufValue {
    let mut h = Header::new();
    h.kv(key, ty, val);
    let hdr = parse(&h.build()).expect("parse は成功するはず");
    hdr.get(key).expect("key が取れるはず").clone()
}

/// 文字列値バイト列 (u64 長 + UTF-8)。
fn sval(s: &str) -> Vec<u8> {
    let mut v = (s.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(s.as_bytes());
    v
}

/// 配列値バイト列 (要素型 u32 + 件数 u64 + 要素列)。
fn aval(elem_ty: u32, elems: &[Vec<u8>]) -> Vec<u8> {
    let mut v = elem_ty.to_le_bytes().to_vec();
    v.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    for e in elems {
        v.extend_from_slice(e);
    }
    v
}

// ===== スカラ型 =====

#[test]
fn scalar_u8_and_i8_full_range() {
    assert!(matches!(one("k", GT_U8, &[0u8]), GgufValue::U8(0)));
    assert!(matches!(one("k", GT_U8, &[255u8]), GgufValue::U8(255)));
    assert!(matches!(one("k", GT_I8, &[127u8]), GgufValue::I8(127)));
    assert!(matches!(one("k", GT_I8, &[128u8]), GgufValue::I8(-128)));
    assert!(matches!(one("k", GT_I8, &[255u8]), GgufValue::I8(-1)));

    // i8 は 2 の補数として解釈される
    assert_eq!(
        one("k", GT_I8, &[0x80u8]).as_u64(),
        Some(0xffff_ffff_ffff_ff80)
    );
    assert_eq!(one("k", GT_U8, &[0x80u8]).as_u64(), Some(0x80));
}

#[test]
fn scalar_u16_i16_u32_i32() {
    assert!(matches!(
        one("k", GT_U16, &0xffffu16.to_le_bytes()),
        GgufValue::U16(65535)
    ));
    assert!(matches!(
        one("k", GT_U16, &0u16.to_le_bytes()),
        GgufValue::U16(0)
    ));
    assert!(matches!(
        one("k", GT_I16, &0xffffu16.to_le_bytes()),
        GgufValue::I16(-1)
    ));
    assert!(matches!(
        one("k", GT_I16, &0x8000u16.to_le_bytes()),
        GgufValue::I16(i16::MIN)
    ));
    assert!(matches!(
        one("k", GT_U32, &u32::MAX.to_le_bytes()),
        GgufValue::U32(u32::MAX)
    ));
    assert!(matches!(
        one("k", GT_I32, &0xffff_fffeu32.to_le_bytes()),
        GgufValue::I32(-2)
    ));
    assert!(matches!(
        one("k", GT_I32, &0x8000_0000u32.to_le_bytes()),
        GgufValue::I32(i32::MIN)
    ));
}

#[test]
fn scalar_u64_i64_exact() {
    assert!(matches!(
        one("k", GT_U64, &u64::MAX.to_le_bytes()),
        GgufValue::U64(u64::MAX)
    ));
    assert!(matches!(
        one("k", GT_I64, &u64::MAX.to_le_bytes()),
        GgufValue::I64(-1)
    ));
    assert!(matches!(
        one("k", GT_I64, &(i64::MIN as u64).to_le_bytes()),
        GgufValue::I64(i64::MIN)
    ));
    // 2^63 を超える u64 はそのまま往復する (丸めない)
    let big = u64::MAX - 1;
    assert_eq!(one("k", GT_U64, &big.to_le_bytes()).as_u64(), Some(big));
}

#[test]
fn scalar_floats_include_nan_inf_and_neg_zero() {
    assert_eq!(one("k", GT_F32, &0.5f32.to_le_bytes()).as_f32(), Some(0.5));

    let neg_zero = one("k", GT_F32, &(-0.0f32).to_le_bytes());
    let got = neg_zero.as_f32().expect("f32");
    assert_eq!(got, 0.0);
    assert!(got.is_sign_negative(), "-0.0 の符号が落ちている");

    let nan = one("k", GT_F32, &f32::NAN.to_le_bytes());
    assert!(nan.as_f32().expect("f32").is_nan());
    assert_eq!(
        one("k", GT_F32, &f32::INFINITY.to_le_bytes()).as_f32(),
        Some(f32::INFINITY)
    );
    assert_eq!(
        one("k", GT_F32, &f32::NEG_INFINITY.to_le_bytes()).as_f32(),
        Some(f32::NEG_INFINITY)
    );

    // f64 は f32 へ落として読める (as_f32 が唯一の窓口)
    let third = 1.0f64 / 3.0;
    let v = one("k", GT_F64, &third.to_le_bytes());
    assert!(matches!(v, GgufValue::F64(_)));
    assert_eq!(v.as_f32(), Some(third as f32));
    assert_eq!(
        one("k", GT_F64, &f64::MAX.to_le_bytes()).as_f32(),
        Some(f32::INFINITY),
        "f64::MAX は f32 で INFINITY に飽和する"
    );
    let nz64 = one("k", GT_F64, &(-0.0f64).to_le_bytes());
    assert!(nz64.as_f32().expect("f64").is_sign_negative());
}

#[test]
fn scalar_bool_from_any_nonzero_byte() {
    assert!(matches!(one("k", GT_BOOL, &[0u8]), GgufValue::Bool(false)));
    assert!(matches!(one("k", GT_BOOL, &[1u8]), GgufValue::Bool(true)));
    // 仕様外の 2 以上も「非 0 = true」で受ける (拒否しない)
    assert!(matches!(one("k", GT_BOOL, &[2u8]), GgufValue::Bool(true)));
    assert!(matches!(one("k", GT_BOOL, &[255u8]), GgufValue::Bool(true)));
}

// ===== 文字列 / UTF-8 =====

#[test]
fn string_utf8_variants() {
    assert_eq!(one("k", GT_STRING, &sval("")).as_str(), Some(""));
    assert_eq!(
        one("k", GT_STRING, &sval("plain ascii")).as_str(),
        Some("plain ascii")
    );

    // 多バイト (3 バイト) と 4 バイト符号点
    let ja = "こんにちは世界";
    assert_eq!(one("k", GT_STRING, &sval(ja)).as_str(), Some(ja));
    let astral = "𝄞音";
    assert_eq!(astral.len(), 4 + 3);
    assert_eq!(one("k", GT_STRING, &sval(astral)).as_str(), Some(astral));

    // 長さはバイト数 (文字数ではない)
    let long = "あ".repeat(2048);
    let v = one("k", GT_STRING, &sval(&long));
    assert_eq!(v.as_str().map(str::len), Some(6144));

    // 制御文字 (NUL / 改行) はそのまま保持する
    let ctrl = "a\u{0}b\nc\t";
    assert_eq!(one("k", GT_STRING, &sval(ctrl)).as_str(), Some(ctrl));
}

#[test]
fn string_invalid_utf8_is_lossy_not_error() {
    // 不正 UTF-8 は from_utf8_lossy で置換文字になる (パニックしない)
    let mut val = 2u64.to_le_bytes().to_vec();
    val.extend_from_slice(&[0xff, 0xfe]);
    let v = one("k", GT_STRING, &val);
    let s = v.as_str().expect("Str として読める");
    assert_eq!(s.chars().count(), 2);
    assert!(s.chars().all(|c| c == '\u{fffd}'));
}

#[test]
fn string_key_with_invalid_utf8_is_lossy() {
    // キー側も同じ rd_string を通るので置換文字キーになる
    let mut h = Header::new();
    h.kv_raw(&[0x80], GT_U8, &[7u8]);
    let hdr = parse(&h.build()).expect("parse は成功する");
    assert_eq!(hdr.metadata.len(), 1);
    let v = hdr.get("\u{fffd}").expect("置換文字キーで引ける");
    assert_eq!(v.as_u64(), Some(7));
}

// ===== 配列 =====

#[test]
fn array_empty_is_some_zero_len() {
    let empty_u32 = one("k", GT_ARRAY, &aval(GT_U32, &[]));
    assert!(matches!(empty_u32, GgufValue::Arr(ref v) if v.is_empty()));
    assert_eq!(empty_u32.as_array_len(), Some(0));

    let empty_str = one("k", GT_ARRAY, &aval(GT_STRING, &[]));
    assert_eq!(empty_str.as_array_len(), Some(0));
    // 空配列でもスカラ getter は None
    assert_eq!(empty_str.as_str(), None);
    assert_eq!(empty_str.as_u64(), None);
}

#[test]
fn array_flat_of_each_element_type() {
    let u8s = one("k", GT_ARRAY, &aval(GT_U8, &[vec![1], vec![2], vec![255]]));
    if let GgufValue::Arr(v) = &u8s {
        let got: Vec<u64> = v.iter().map(|x| x.as_u64().unwrap()).collect();
        assert_eq!(got, vec![1, 2, 255]);
    } else {
        panic!("Arr でない");
    }
    assert_eq!(u8s.as_array_len(), Some(3));

    let i32s = one(
        "k",
        GT_ARRAY,
        &aval(
            GT_I32,
            &[(-1i32).to_le_bytes().to_vec(), 0i32.to_le_bytes().to_vec()],
        ),
    );
    if let GgufValue::Arr(v) = &i32s {
        assert!(matches!(v[0], GgufValue::I32(-1)));
        assert!(matches!(v[1], GgufValue::I32(0)));
    } else {
        panic!("Arr でない");
    }

    let f32s = one(
        "k",
        GT_ARRAY,
        &aval(
            GT_F32,
            &[
                0.25f32.to_le_bytes().to_vec(),
                (-2.5f32).to_le_bytes().to_vec(),
            ],
        ),
    );
    if let GgufValue::Arr(v) = &f32s {
        assert_eq!(v[0].as_f32(), Some(0.25));
        assert_eq!(v[1].as_f32(), Some(-2.5));
    } else {
        panic!("Arr でない");
    }

    let strs = one(
        "k",
        GT_ARRAY,
        &aval(GT_STRING, &[sval("a"), sval(""), sval("日本")]),
    );
    if let GgufValue::Arr(v) = &strs {
        assert_eq!(v[0].as_str(), Some("a"));
        assert_eq!(v[1].as_str(), Some(""));
        assert_eq!(v[2].as_str(), Some("日本"));
    } else {
        panic!("Arr でない");
    }

    let bools = one(
        "k",
        GT_ARRAY,
        &aval(GT_BOOL, &[vec![0u8], vec![1u8], vec![9u8]]),
    );
    if let GgufValue::Arr(v) = &bools {
        assert_eq!(
            v.iter().map(|x| x.as_bool()).collect::<Vec<_>>(),
            vec![Some(false), Some(true), Some(true)]
        );
    } else {
        panic!("Arr でない");
    }
}

#[test]
fn array_nested_is_rejected_without_panic() {
    // 要素型に ARRAY を指定したネスト配列は未対応 → Err (メッセージは要素型の未知扱い)
    let nested = aval(GT_ARRAY, &[aval(GT_U8, &[vec![1u8]])]);
    let mut h = Header::new();
    h.kv("k", GT_ARRAY, &nested);
    let e = parse(&h.build()).expect_err("ネスト配列は未対応のはず");
    assert!(
        e.0.contains("未知の配列要素型"),
        "想定外のメッセージ: {}",
        e.0
    );

    // 未知の要素型 (13) も同じ経路で Err (要素 1 個で読みにいく)
    let unknown = aval(13, &[vec![0u8]]);
    let mut h = Header::new();
    h.kv("k", GT_ARRAY, &unknown);
    let e = parse(&h.build()).expect_err("未知の要素型は Err のはず");
    assert!(e.0.contains("未知"), "想定外のメッセージ: {}", e.0);
}

// ===== getter の型不一致 =====

#[test]
fn getters_return_none_on_type_mismatch() {
    // 代表的な値を 1 つずつ用意し、全 getter の Some/None を表で確かめる。
    let cases: Vec<(&str, GgufValue)> = vec![
        ("u8", GgufValue::U8(9)),
        ("i8", GgufValue::I8(-9)),
        ("u16", GgufValue::U16(9)),
        ("i16", GgufValue::I16(-9)),
        ("u32", GgufValue::U32(9)),
        ("i32", GgufValue::I32(-9)),
        ("u64", GgufValue::U64(9)),
        ("i64", GgufValue::I64(-9)),
        ("f32", GgufValue::F32(9.5)),
        ("f64", GgufValue::F64(9.5)),
        ("bool", GgufValue::Bool(true)),
        ("str", GgufValue::Str("9".into())),
        ("arr", GgufValue::Arr(vec![GgufValue::U8(9)])),
    ];

    for (name, v) in &cases {
        let is_int = matches!(
            v,
            GgufValue::U8(_)
                | GgufValue::I8(_)
                | GgufValue::U16(_)
                | GgufValue::I16(_)
                | GgufValue::U32(_)
                | GgufValue::I32(_)
                | GgufValue::U64(_)
                | GgufValue::I64(_)
        );
        let is_float = matches!(v, GgufValue::F32(_) | GgufValue::F64(_));

        assert_eq!(v.as_u64().is_some(), is_int, "{name}: as_u64");
        assert_eq!(v.as_f32().is_some(), is_float, "{name}: as_f32");
        assert_eq!(
            v.as_str().is_some(),
            matches!(v, GgufValue::Str(_)),
            "{name}: as_str"
        );
        assert_eq!(
            v.as_bool().is_some(),
            matches!(v, GgufValue::Bool(_)),
            "{name}: as_bool"
        );
        assert_eq!(
            v.as_array_len().is_some(),
            matches!(v, GgufValue::Arr(_)),
            "{name}: as_array_len"
        );
    }

    // 浮動小数は整数 getter では読めない (切り捨てで黙って通さない)
    assert_eq!(GgufValue::F32(3.0).as_u64(), None);
    assert_eq!(GgufValue::F64(3.0).as_u64(), None);
    // 整数は浮動小数 getter では読めない
    assert_eq!(GgufValue::U32(3).as_f32(), None);
    assert_eq!(GgufValue::I64(3).as_f32(), None);
    // bool は数値として読めない
    assert_eq!(GgufValue::Bool(true).as_u64(), None);
    assert_eq!(GgufValue::Bool(false).as_f32(), None);
    // 配列の要素数は Some、スカラは None (空配列は Some(0))
    assert_eq!(GgufValue::Arr(Vec::new()).as_array_len(), Some(0));
    assert_eq!(GgufValue::Str("x".into()).as_array_len(), None);
}

// ===== 未知の型タグ =====

#[test]
fn unknown_metadata_type_is_rejected() {
    let mut h = Header::new();
    h.kv("k", 13, &[0u8]);
    let e = parse(&h.build()).expect_err("未知の型タグは Err のはず");
    assert!(e.0.contains("未知のメタデータ型 13"), "想定外: {}", e.0);

    let mut h = Header::new();
    h.kv("k", u32::MAX, &[]);
    let e = parse(&h.build()).expect_err("未知の型タグは Err のはず");
    assert!(e.0.contains("未知のメタデータ型"), "想定外: {}", e.0);
}

// ===== 切り詰め / 宣言長の過大 =====

#[test]
fn truncated_scalar_values_yield_eof() {
    // 各スカラ型: ちょうど値のバイト数を削ると EOF エラー (パニックしない)。
    let cases: Vec<(u32, usize)> = vec![
        (GT_U8, 1),
        (GT_I8, 1),
        (GT_U16, 2),
        (GT_I16, 2),
        (GT_U32, 4),
        (GT_I32, 4),
        (GT_F32, 4),
        (GT_BOOL, 1),
        (GT_U64, 8),
        (GT_I64, 8),
        (GT_F64, 8),
    ];
    for (ty, need) in cases {
        let mut h = Header::new();
        h.kv("k", ty, &vec![0u8; need]);
        let full = h.build();
        let cut = full.len() - need;
        let e = parse(&full[..cut]).expect_err("切り詰めは Err のはず");
        assert!(
            e.0.starts_with("EOF"),
            "type={ty}: 想定外のメッセージ {}",
            e.0
        );
    }
}

#[test]
fn string_declared_length_beyond_buffer_is_eof() {
    // 長さ 100 を宣言して 3 バイトしか無い → EOF (巨大確保もしない)
    let mut val = 100u64.to_le_bytes().to_vec();
    val.extend_from_slice(b"abc");
    let mut h = Header::new();
    h.kv("k", GT_STRING, &val);
    let e = parse(&h.build()).expect_err("宣言長の超過は Err のはず");
    assert!(e.0.starts_with("EOF"), "想定外: {}", e.0);

    // 長さが usize に収まらない極端値
    let mut val = u64::MAX.to_le_bytes().to_vec();
    val.extend_from_slice(b"abc");
    let mut h = Header::new();
    h.kv("k", GT_STRING, &val);
    let e = parse(&h.build()).expect_err("長すぎる文字列は Err のはず");
    assert!(e.0.starts_with("EOF"), "想定外: {}", e.0);
}

#[test]
fn array_declared_count_beyond_buffer_is_eof() {
    // 件数 5 を宣言して 2 バイトだけ → 3 個目で EOF
    let mut val = GT_U8.to_le_bytes().to_vec();
    val.extend_from_slice(&5u64.to_le_bytes());
    val.extend_from_slice(&[1u8, 2u8]);
    let mut h = Header::new();
    h.kv("k", GT_ARRAY, &val);
    let e = parse(&h.build()).expect_err("件数超過は Err のはず");
    assert!(e.0.starts_with("EOF"), "想定外: {}", e.0);

    // 件数が巨大 (1<<40) でも即 Err で、巨大な確保はしない
    let mut val = GT_U8.to_le_bytes().to_vec();
    val.extend_from_slice(&(1u64 << 40).to_le_bytes());
    let mut h = Header::new();
    h.kv("k", GT_ARRAY, &val);
    let e = parse(&h.build()).expect_err("巨大件数は Err のはず");
    assert!(e.0.starts_with("EOF"), "想定外: {}", e.0);

    // 途中で切れた要素 (u32 の 2 バイトのみ)
    let mut val = GT_U32.to_le_bytes().to_vec();
    val.extend_from_slice(&1u64.to_le_bytes());
    val.extend_from_slice(&[0x01u8, 0x02u8]);
    let mut h = Header::new();
    h.kv("k", GT_ARRAY, &val);
    let e = parse(&h.build()).expect_err("要素の切り詰めは Err のはず");
    assert!(e.0.starts_with("EOF"), "想定外: {}", e.0);
}

// ===== 全型同居 =====

#[test]
fn all_thirteen_value_types_in_one_header() {
    let mut h = Header::new();
    h.kv("t.u8", GT_U8, &[7u8]);
    h.kv("t.i8", GT_I8, &[0xffu8]);
    h.kv("t.u16", GT_U16, &0x0102u16.to_le_bytes());
    h.kv("t.i16", GT_I16, &0xfffeu16.to_le_bytes());
    h.kv("t.u32", GT_U32, &0x0102_0304u32.to_le_bytes());
    h.kv("t.i32", GT_I32, &0xffff_ff00u32.to_le_bytes());
    h.kv("t.f32", GT_F32, &1.5f32.to_le_bytes());
    h.kv("t.bool", GT_BOOL, &[1u8]);
    h.kv("t.str", GT_STRING, &sval("値"));
    h.kv(
        "t.arr",
        GT_ARRAY,
        &aval(GT_U16, &[1u16.to_le_bytes().to_vec()]),
    );
    h.kv("t.u64", GT_U64, &u64::MAX.to_le_bytes());
    h.kv("t.i64", GT_I64, &(i64::MIN as u64).to_le_bytes());
    h.kv("t.f64", GT_F64, &2.25f64.to_le_bytes());

    let hdr = parse(&h.build()).expect("13 型同居のヘッダは読める");
    assert_eq!(hdr.metadata.len(), 13);
    assert_eq!(hdr.version, 3);

    assert_eq!(hdr.get("t.u8").and_then(|v| v.as_u64()), Some(7));
    assert_eq!(
        hdr.get("t.i8").and_then(|v| v.as_u64()),
        Some(0xffff_ffff_ffff_ffff)
    );
    assert_eq!(hdr.get("t.u16").and_then(|v| v.as_u64()), Some(0x0102));
    assert_eq!(
        hdr.get("t.i16").and_then(|v| v.as_u64()),
        Some(0xffff_ffff_ffff_fffe)
    );
    assert_eq!(hdr.get("t.u32").and_then(|v| v.as_u64()), Some(0x0102_0304));
    assert_eq!(
        hdr.get("t.i32").and_then(|v| v.as_u64()),
        Some(0xffff_ffff_ffff_ff00)
    );
    assert_eq!(hdr.get("t.f32").and_then(|v| v.as_f32()), Some(1.5));
    assert_eq!(hdr.get("t.bool").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(hdr.get("t.str").and_then(|v| v.as_str()), Some("値"));
    assert_eq!(hdr.get("t.arr").and_then(|v| v.as_array_len()), Some(1));
    assert_eq!(hdr.get("t.u64").and_then(|v| v.as_u64()), Some(u64::MAX));
    assert_eq!(
        hdr.get("t.i64").and_then(|v| v.as_u64()),
        Some(i64::MIN as u64)
    );
    assert_eq!(hdr.get("t.f64").and_then(|v| v.as_f32()), Some(2.25));

    // 存在しないキーは None (パニックしない)
    assert!(hdr.get("t.missing").is_none());
    assert!(hdr.get("").is_none());

    // 0 テンソルのヘッダはデータ部を持たなくてよい
    assert!(hdr.tensors.is_empty());
    assert!(hdr.tensor_order.is_empty());
}

#[test]
fn same_value_parsed_twice_is_identical() {
    // 決定性: 同じバイト列からは同じ結果 (HashMap の順序には依存しない)
    let mut h = Header::new();
    h.kv("a", GT_U32, &42u32.to_le_bytes());
    h.kv("b", GT_STRING, &sval("x"));
    let bytes = h.build();
    let x = parse(&bytes).expect("1 回目");
    let y = parse(&bytes).expect("2 回目");
    assert_eq!(x.metadata.len(), y.metadata.len());
    for k in x.metadata.keys() {
        assert_eq!(
            format!("{:?}", x.get(k)),
            format!("{:?}", y.get(k)),
            "key {k} の値が一致しない"
        );
    }
    assert_eq!(x.alignment, y.alignment);
    assert_eq!(x.data_start, y.data_start);
}
