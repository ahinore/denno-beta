//! Task 4249: GGUF メタデータ KV の値型パーサファズ。
//!
//! 対象は公開 API (`GgufHeader::parse`) のみ。合成バイト列だけで、CPU のみ・
//! 外部モデルなし・乱数なし (完全に決定的)。GPU / ネットワーク / 実ファイルには
//! 触れない。
//!
//! 固定する契約:
//! 1. 全 13 値型 (u8/i8/u16/i16/u32/i32/f32/bool/string/array/u64/i64/f64) が
//!    境界値 (min/max/NaN/Inf/-0.0/空文字列/不正 UTF-8) で往復する。
//! 2. 敵対的ヘッダ (巨大文字列長 2^60 / 巨大配列数 2^50 / ネスト配列 /
//!    未知の型タグ 99・u32::MAX / 途中で切れたエントリ) は
//!    **大きな確保より前に** きれいな `Err` を返す (OOM 0 / パニック 0)。
//! 3. 配列の宣言数と残りバイト数の境界が off-by-one しない
//!    (各要素は最低 1 B を消費するので `count == remaining` は正当)。
//!
//! 確保量の計測はプロセス全体で共有なので、テストは `serial()` で直列化する。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufHeader, GgufValue};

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

/// 小さな入力から確保してよい量の上限 (パーサの通常の HashMap 確保は数 KB)。
const MAX_SMALL_GROWTH: usize = 64 * 1024;

// ===== 割り当て量の監視 =====

struct CountingAlloc;

static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn note_alloc(bytes: usize) {
    let now = CUR.fetch_add(bytes, Ordering::SeqCst) + bytes;
    PEAK.fetch_max(now, Ordering::SeqCst);
}

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = std::alloc::System.alloc(layout);
        if !p.is_null() {
            note_alloc(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        CUR.fetch_sub(layout.size(), Ordering::SeqCst);
        std::alloc::System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, old: std::alloc::Layout, new_size: usize) -> *mut u8 {
        let p = std::alloc::System.realloc(ptr, old, new_size);
        if !p.is_null() {
            CUR.fetch_sub(old.size(), Ordering::SeqCst);
            note_alloc(new_size);
        }
        p
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

/// `f` の実行中に増えた確保量のピーク (解放済みは差し引いた実効値)。
fn measure_peak_growth(f: impl FnOnce()) -> usize {
    let base = CUR.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    f();
    PEAK.swap(base, Ordering::SeqCst).saturating_sub(base)
}

fn serial() -> MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

// ===== 合成 GGUF の組み立て =====

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// 生バイトのキー / 名前 (不正 UTF-8 を作れるように `&[u8]` を受ける)。
fn raw_str(v: &mut Vec<u8>, s: &[u8]) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s);
}

enum Val<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(&'a [u8]),
    U64(u64),
    I64(i64),
    F64(f64),
    /// GT_ARRAY。`declared` は実データ長と一致しなくてよい。
    Arr {
        elem_ty: u32,
        declared: u64,
        payload: &'a [u8],
    },
    /// 型タグだけ書いて値を書かない (未知の型 / 途中終端の検査用)。
    RawTag(u32),
    /// GT_STRING を宣言し、長さだけ書いて中身を書かない。
    StrDeclared(u64),
}

impl Val<'_> {
    fn write(&self, v: &mut Vec<u8>) {
        match self {
            Val::U8(x) => {
                u32b(v, GT_U8);
                v.push(*x);
            }
            Val::I8(x) => {
                u32b(v, GT_I8);
                v.push(*x as u8);
            }
            Val::U16(x) => {
                u32b(v, GT_U16);
                v.extend_from_slice(&x.to_le_bytes());
            }
            Val::I16(x) => {
                u32b(v, GT_I16);
                v.extend_from_slice(&(*x as u16).to_le_bytes());
            }
            Val::U32(x) => {
                u32b(v, GT_U32);
                u32b(v, *x);
            }
            Val::I32(x) => {
                u32b(v, GT_I32);
                u32b(v, *x as u32);
            }
            Val::F32(x) => {
                u32b(v, GT_F32);
                u32b(v, x.to_bits());
            }
            Val::Bool(x) => {
                u32b(v, GT_BOOL);
                v.push(u8::from(*x));
            }
            Val::Str(s) => {
                u32b(v, GT_STRING);
                raw_str(v, s);
            }
            Val::U64(x) => {
                u32b(v, GT_U64);
                u64b(v, *x);
            }
            Val::I64(x) => {
                u32b(v, GT_I64);
                u64b(v, *x as u64);
            }
            Val::F64(x) => {
                u32b(v, GT_F64);
                u64b(v, x.to_bits());
            }
            Val::Arr {
                elem_ty,
                declared,
                payload,
            } => {
                u32b(v, GT_ARRAY);
                u32b(v, *elem_ty);
                u64b(v, *declared);
                v.extend_from_slice(payload);
            }
            Val::RawTag(ty) => u32b(v, *ty),
            Val::StrDeclared(n) => {
                u32b(v, GT_STRING);
                u64b(v, *n);
            }
        }
    }
}

/// ヘッダを組み立てる。返り値は `(32 B に整列したバイト列, ヘッダ末尾の位置)`。
/// テンソルは宣言しない (データ部も無し)。
fn synth(version: u32, kvs: &[(&[u8], Val)]) -> (Vec<u8>, usize) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, version);
    u64b(&mut b, 0); // tensor_count
    u64b(&mut b, kvs.len() as u64);
    for (k, v) in kvs {
        raw_str(&mut b, k);
        v.write(&mut b);
    }
    let header_end = b.len();
    while b.len() % 32 != 0 {
        b.push(0);
    }
    (b, header_end)
}

fn arr_of<'a>(h: &'a GgufHeader, key: &str) -> &'a [GgufValue] {
    match h.get(key) {
        Some(GgufValue::Arr(v)) => v,
        other => panic!("{key}: 配列でない: {other:?}"),
    }
}

// ===== 1. 全値型の往復と境界値 =====

#[test]
fn all_value_types_round_trip_at_boundaries() {
    let _g = serial();

    let f32_payload: Vec<u8> = [1.0f32, f32::NAN, f32::INFINITY, -0.0]
        .iter()
        .flat_map(|x| x.to_bits().to_le_bytes())
        .collect();
    let u64_payload: Vec<u8> = [0u64, u64::MAX]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let i8_payload = [0x80u8, 0x7f]; // -128, 127
    let str_payload: Vec<u8> = {
        let mut p = Vec::new();
        raw_str(&mut p, b"");
        raw_str(&mut p, b"x");
        p
    };
    let bool_payload = [0u8, 1, 2]; // false, true, true (非 0 は true)

    let (b, _) = synth(
        3,
        &[
            (b"u8.min", Val::U8(0)),
            (b"u8.max", Val::U8(255)),
            (b"i8.min", Val::I8(i8::MIN)),
            (b"i8.max", Val::I8(i8::MAX)),
            (b"u16.min", Val::U16(0)),
            (b"u16.max", Val::U16(u16::MAX)),
            (b"i16.min", Val::I16(i16::MIN)),
            (b"i16.max", Val::I16(i16::MAX)),
            (b"u32.min", Val::U32(0)),
            (b"u32.max", Val::U32(u32::MAX)),
            (b"i32.min", Val::I32(i32::MIN)),
            (b"i32.max", Val::I32(i32::MAX)),
            (b"f32.nan", Val::F32(f32::NAN)),
            (b"f32.inf", Val::F32(f32::INFINITY)),
            (b"f32.negzero", Val::F32(-0.0)),
            (b"f32.min", Val::F32(f32::MIN)),
            (b"f32.max", Val::F32(f32::MAX)),
            (b"bool.false", Val::Bool(false)),
            (b"bool.true", Val::Bool(true)),
            (b"str.empty", Val::Str(b"")),
            (b"str.utf8", Val::Str("こんにちは".as_bytes())),
            (b"str.invalid", Val::Str(b"a\xFFb")),
            (b"u64.min", Val::U64(0)),
            (b"u64.max", Val::U64(u64::MAX)),
            (b"i64.min", Val::I64(i64::MIN)),
            (b"i64.max", Val::I64(i64::MAX)),
            (b"f64.nan", Val::F64(f64::NAN)),
            (b"f64.inf", Val::F64(f64::NEG_INFINITY)),
            (
                b"arr.empty",
                Val::Arr {
                    elem_ty: GT_U8,
                    declared: 0,
                    payload: &[],
                },
            ),
            (
                b"arr.i8",
                Val::Arr {
                    elem_ty: GT_I8,
                    declared: 2,
                    payload: &i8_payload,
                },
            ),
            (
                b"arr.f32",
                Val::Arr {
                    elem_ty: GT_F32,
                    declared: 4,
                    payload: &f32_payload,
                },
            ),
            (
                b"arr.u64",
                Val::Arr {
                    elem_ty: GT_U64,
                    declared: 2,
                    payload: &u64_payload,
                },
            ),
            (
                b"arr.str",
                Val::Arr {
                    elem_ty: GT_STRING,
                    declared: 2,
                    payload: &str_payload,
                },
            ),
            (
                b"arr.bool",
                Val::Arr {
                    elem_ty: GT_BOOL,
                    declared: 3,
                    payload: &bool_payload,
                },
            ),
        ],
    );

    let h = GgufHeader::parse(&b).expect("全値型の正当なヘッダが落ちた");
    assert_eq!(h.version, 3);
    assert_eq!(h.metadata.len(), 34);

    assert_eq!(h.get("u8.min").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(h.get("u8.max").and_then(|v| v.as_u64()), Some(255));
    assert_eq!(
        h.get("i8.min").and_then(|v| v.as_u64()),
        Some((-128i64) as u64)
    );
    assert_eq!(h.get("i8.max").and_then(|v| v.as_u64()), Some(127));
    assert_eq!(h.get("u16.max").and_then(|v| v.as_u64()), Some(65535));
    assert_eq!(
        h.get("i16.min").and_then(|v| v.as_u64()),
        Some((-32768i64) as u64)
    );
    assert_eq!(
        h.get("u32.max").and_then(|v| v.as_u64()),
        Some(u32::MAX as u64)
    );
    assert_eq!(
        h.get("i32.min").and_then(|v| v.as_u64()),
        Some((-2147483648i64) as u64)
    );
    assert_eq!(h.get("u64.max").and_then(|v| v.as_u64()), Some(u64::MAX));
    assert_eq!(
        h.get("i64.min").and_then(|v| v.as_u64()),
        Some(i64::MIN as u64)
    );

    // 浮動小数はビット列で比較する (NaN は != なので)。
    let fbits = |k: &str| h.get(k).and_then(|v| v.as_f32()).map(f32::to_bits);
    assert_eq!(fbits("f32.nan"), Some(f32::NAN.to_bits()));
    assert_eq!(fbits("f32.inf"), Some(f32::INFINITY.to_bits()));
    assert_eq!(fbits("f32.negzero"), Some((-0.0f32).to_bits()));
    assert_eq!(fbits("f32.min"), Some(f32::MIN.to_bits()));
    assert_eq!(fbits("f32.max"), Some(f32::MAX.to_bits()));
    assert_eq!(
        h.get("f64.nan").and_then(|v| v.as_f32()).map(f32::to_bits),
        Some(f32::NAN.to_bits()),
        "f64 の NaN が f32 へ落ちない"
    );
    assert_eq!(
        h.get("f64.inf").and_then(|v| v.as_f32()),
        Some(f32::NEG_INFINITY)
    );

    assert_eq!(h.get("bool.false").and_then(|v| v.as_bool()), Some(false));
    assert_eq!(h.get("bool.true").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(h.get("str.empty").and_then(|v| v.as_str()), Some(""));
    assert_eq!(
        h.get("str.utf8").and_then(|v| v.as_str()),
        Some("こんにちは")
    );
    // 不正 UTF-8 は置換文字への lossy 変換で受理される (既存契約)。
    assert_eq!(
        h.get("str.invalid").and_then(|v| v.as_str()),
        Some("a\u{FFFD}b")
    );

    assert!(arr_of(&h, "arr.empty").is_empty());
    let a = arr_of(&h, "arr.i8");
    assert_eq!(a.len(), 2);
    assert!(matches!(a[0], GgufValue::I8(-128)));
    assert!(matches!(a[1], GgufValue::I8(127)));

    let a = arr_of(&h, "arr.f32");
    let bits: Vec<u32> = a
        .iter()
        .map(|v| match v {
            GgufValue::F32(x) => x.to_bits(),
            other => panic!("f32 でない: {other:?}"),
        })
        .collect();
    assert_eq!(
        bits,
        vec![
            1.0f32.to_bits(),
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            (-0.0f32).to_bits(),
        ]
    );

    let a = arr_of(&h, "arr.u64");
    assert!(matches!(a[0], GgufValue::U64(0)));
    assert!(matches!(a[1], GgufValue::U64(u64::MAX)));

    let a = arr_of(&h, "arr.str");
    assert_eq!(a[0].as_str(), Some(""));
    assert_eq!(a[1].as_str(), Some("x"));

    let a = arr_of(&h, "arr.bool");
    assert!(matches!(a[0], GgufValue::Bool(false)));
    assert!(matches!(a[1], GgufValue::Bool(true)));
    // 非 0/1 のバイトは true に正規化される (仕様どおりの bool 解釈)。
    assert!(matches!(a[2], GgufValue::Bool(true)));
}

#[test]
fn version_2_header_parses_the_same_kv_types() {
    let _g = serial();
    let (b, _) = synth(
        2,
        &[
            (b"u32", Val::U32(7)),
            (b"s", Val::Str(b"ok")),
            (
                b"a",
                Val::Arr {
                    elem_ty: GT_U16,
                    declared: 0,
                    payload: &[],
                },
            ),
        ],
    );
    let h = GgufHeader::parse(&b).expect("v2 ヘッダが落ちた");
    assert_eq!(h.version, 2);
    assert_eq!(h.get("u32").and_then(|v| v.as_u64()), Some(7));
    assert_eq!(h.get("s").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(h.get("a").and_then(|v| v.as_array_len()), Some(0));
}

// ===== 2. 巨大な宣言 (確保より前に Err) =====

#[test]
fn huge_declared_string_lengths_error_before_allocation() {
    let _g = serial();
    for len in [1u64 << 60, u64::MAX, u64::MAX - 7, 1u64 << 48] {
        let (b, _) = synth(3, &[(b"k", Val::StrDeclared(len))]);
        let mut res = None;
        let growth = measure_peak_growth(|| {
            res = Some(GgufHeader::parse(&b));
        });
        let e = res
            .unwrap()
            .err()
            .unwrap_or_else(|| panic!("len={len} の巨大文字列長が通った"));
        assert!(e.0.starts_with("EOF"), "len={len}: {}", e.0);
        assert!(
            growth < MAX_SMALL_GROWTH,
            "len={len}: 確保前に落ちていない ({growth} B)"
        );
    }

    // 配列要素の文字列長でも同じ (要素数 1)。
    for len in [1u64 << 60, u64::MAX] {
        let mut payload = Vec::new();
        u64b(&mut payload, len);
        let (b, _) = synth(
            3,
            &[(
                b"a",
                Val::Arr {
                    elem_ty: GT_STRING,
                    declared: 1,
                    payload: &payload,
                },
            )],
        );
        let mut res = None;
        let growth = measure_peak_growth(|| {
            res = Some(GgufHeader::parse(&b));
        });
        let e = res
            .unwrap()
            .err()
            .unwrap_or_else(|| panic!("要素文字列長 {len} が通った"));
        assert!(e.0.starts_with("EOF"), "elem len={len}: {}", e.0);
        assert!(growth < MAX_SMALL_GROWTH, "elem len={len}: {growth} B");
    }
}

#[test]
fn huge_array_counts_error_before_allocation() {
    let _g = serial();
    let scalar_types = [
        GT_U8, GT_I8, GT_U16, GT_I16, GT_U32, GT_I32, GT_F32, GT_BOOL, GT_STRING, GT_U64, GT_I64,
        GT_F64,
    ];
    for elem_ty in scalar_types {
        for declared in [1u64 << 50, u64::MAX, u64::MAX / 3, 1u64 << 40] {
            let (b, _) = synth(
                3,
                &[(
                    b"arr",
                    Val::Arr {
                        elem_ty,
                        declared,
                        payload: &[],
                    },
                )],
            );
            let mut res = None;
            let growth = measure_peak_growth(|| {
                res = Some(GgufHeader::parse(&b));
            });
            let e = res.unwrap().err().unwrap_or_else(|| {
                panic!("elem_ty={elem_ty} declared={declared} の巨大配列が通った")
            });
            assert!(
                e.0.starts_with("EOF"),
                "elem_ty={elem_ty} declared={declared}: {}",
                e.0
            );
            assert!(
                growth < MAX_SMALL_GROWTH,
                "elem_ty={elem_ty} declared={declared}: 確保前に落ちていない ({growth} B)"
            );
        }
    }

    // 64 KiB の実データを添えても、宣言数 (2^40) に比例した Vec を確保しない。
    let payload = vec![0u8; 64 * 1024];
    let (b, _) = synth(
        3,
        &[(
            b"arr",
            Val::Arr {
                elem_ty: GT_U8,
                declared: 1u64 << 40,
                payload: &payload,
            },
        )],
    );
    let mut res = None;
    let growth = measure_peak_growth(|| {
        res = Some(GgufHeader::parse(&b));
    });
    let e = res.unwrap().err().expect("2^40 宣言 + 64 KiB 入力が通った");
    assert!(e.0.starts_with("EOF"), "{}", e.0);
    assert!(
        growth < MAX_SMALL_GROWTH,
        "2^40 宣言 + 64 KiB 入力で {growth} B 確保した (宣言数比例の確保)"
    );
}

// ===== 3. ネスト配列 / 未知の型タグ =====

#[test]
fn nested_arrays_and_unknown_types_rejected() {
    let _g = serial();

    // 要素型そのものが不正 (ネスト配列 / 未知 / u32::MAX) なら要素数 0 でも Err。
    for elem_ty in [GT_ARRAY, 13u32, 14, 99, 255, u32::MAX] {
        for declared in [0u64, 1, 2, 1u64 << 40] {
            let (b, _) = synth(
                3,
                &[(
                    b"a",
                    Val::Arr {
                        elem_ty,
                        declared,
                        payload: &[],
                    },
                )],
            );
            let e = GgufHeader::parse(&b)
                .err()
                .unwrap_or_else(|| panic!("elem_ty={elem_ty} declared={declared} が通った"));
            assert!(
                e.0.contains("未知の配列要素型"),
                "elem_ty={elem_ty} declared={declared}: {}",
                e.0
            );
        }
    }

    // 3 段ネストを狙った実データ: 外側 ARRAY の要素型が ARRAY。
    let mut nested_payload = Vec::new();
    u32b(&mut nested_payload, GT_U8); // 内側の要素型
    u64b(&mut nested_payload, 1); // 内側の要素数
    nested_payload.push(7); // 内側の値
    let (b, _) = synth(
        3,
        &[(
            b"deep",
            Val::Arr {
                elem_ty: GT_ARRAY,
                declared: 1,
                payload: &nested_payload,
            },
        )],
    );
    let e = GgufHeader::parse(&b).err().expect("array<array> が通った");
    assert!(e.0.contains("未知の配列要素型"), "{}", e.0);

    // トップレベルの値型タグが未知 (99 / u32::MAX) なら型検査で Err。
    for ty in [13u32, 14, 50, 99, 255, 1000, u32::MAX] {
        let (b, _) = synth(3, &[(b"k", Val::RawTag(ty))]);
        let e = GgufHeader::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("未知の値型 {ty} が通った"));
        assert!(e.0.contains("未知のメタデータ型"), "ty={ty}: {}", e.0);
    }
}

// ===== 4. 途中で切れたエントリ =====

#[test]
fn truncated_entries_are_clean_eof_at_every_offset() {
    let _g = serial();
    let payload: Vec<u8> = [1u16, 2, 3].iter().flat_map(|x| x.to_le_bytes()).collect();
    let (b, header_end) = synth(
        3,
        &[
            (b"u8", Val::U8(1)),
            (b"f64", Val::F64(2.5)),
            (b"s", Val::Str(b"hello")),
            (
                b"arr",
                Val::Arr {
                    elem_ty: GT_U16,
                    declared: 3,
                    payload: &payload,
                },
            ),
            (b"last", Val::U64(u64::MAX)),
        ],
    );
    assert!(GgufHeader::parse(&b).is_ok(), "基準ヘッダが落ちた");

    // ヘッダ末尾より手前の全長で切る。どの長さでもパニックせず Err。
    for cut in 0..header_end {
        let r = GgufHeader::parse(&b[..cut]);
        assert!(
            r.is_err(),
            "cut={cut}/{header_end} が Ok になった (途中終端を通した)"
        );
    }
    // ヘッダ末尾ちょうど (と整列パディング込み) は Ok。
    assert!(GgufHeader::parse(&b[..header_end]).is_ok());
    assert!(GgufHeader::parse(&b).is_ok());

    // 途中終端で確保量が膨らまない (巨大宣言と組み合わせる)。
    let (hb, _) = synth(3, &[(b"k", Val::StrDeclared(1u64 << 60))]);
    let mut res = None;
    let growth = measure_peak_growth(|| {
        res = Some(GgufHeader::parse(&hb[..hb.len() - 4]));
    });
    assert!(res.unwrap().is_err());
    assert!(growth < MAX_SMALL_GROWTH, "{growth} B");
}

// ===== 5. 配列数と残りバイト数の境界 =====

#[test]
fn array_count_matches_remaining_bytes_exactly() {
    let _g = serial();
    // u8 4 個ぶんのデータ。宣言 4 は正当、5 は 1 個も読めないので Err。
    let payload = [1u8, 2, 3, 4];
    let (ok, ok_end) = synth(
        3,
        &[(
            b"a",
            Val::Arr {
                elem_ty: GT_U8,
                declared: 4,
                payload: &payload,
            },
        )],
    );
    // 整列パディングを除いた「ヘッダ末尾ちょうど」で解析する
    // (パディングの 0 バイトを配列要素として数えてしまわないように)。
    let h = GgufHeader::parse(&ok[..ok_end]).expect("count == 残りバイト数が落ちた (off-by-one)");
    assert_eq!(arr_of(&h, "a").len(), 4);

    let (bad, bad_end) = synth(
        3,
        &[(
            b"a",
            Val::Arr {
                elem_ty: GT_U8,
                declared: 5,
                payload: &payload,
            },
        )],
    );
    let e = GgufHeader::parse(&bad[..bad_end])
        .err()
        .expect("count > 残りバイト数が通った");
    assert!(e.0.starts_with("EOF"), "{}", e.0);

    // u16 2 個 (4 B) は正当。3 個 (6 B 必要) はループ内で EOF。
    let (ok16, ok16_end) = synth(
        3,
        &[(
            b"a",
            Val::Arr {
                elem_ty: GT_U16,
                declared: 2,
                payload: &payload,
            },
        )],
    );
    let h = GgufHeader::parse(&ok16[..ok16_end]).expect("u16 x2 が落ちた");
    assert_eq!(arr_of(&h, "a").len(), 2);

    let (bad16, bad16_end) = synth(
        3,
        &[(
            b"a",
            Val::Arr {
                elem_ty: GT_U16,
                declared: 3,
                payload: &payload,
            },
        )],
    );
    let e = GgufHeader::parse(&bad16[..bad16_end])
        .err()
        .expect("u16 x3 が通った");
    assert!(e.0.starts_with("EOF"), "{}", e.0);

    // 大きめの正当配列 (1000 個) は通る。
    let big = vec![0xABu8; 1000];
    let (okbig, okbig_end) = synth(
        3,
        &[(
            b"a",
            Val::Arr {
                elem_ty: GT_U8,
                declared: 1000,
                payload: &big,
            },
        )],
    );
    let h = GgufHeader::parse(&okbig[..okbig_end]).expect("1000 要素の配列が落ちた");
    assert_eq!(arr_of(&h, "a").len(), 1000);
}
