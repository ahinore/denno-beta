//! Task 3092: GGUF ヘッダ / メタデータ KV の敵対的入力ファズ監査。
//!
//! 対象は公開 API (`GgufHeader::parse` / `GgufFile::open`) のみ。合成バイト列と
//! 一時ファイルだけで、CPU のみ・外部モデルなし・決定的 (乱数は固定種の
//! xorshift)。GPU / ネットワーク / 実モデルには触れない。
//!
//! 固定する不変条件:
//! - どの入力でも **パニックしない** (プロセス abort もしない)
//! - 巨大な宣言 (配列要素数 / 文字列長 / kv_count / tensor_count) は `EOF` 系の
//!   `Err` になり、確保量は入力長と定数上限の積で抑えられる
//! - ネスト配列 (`array<array>`) と未知の要素型・未知の値型は要素数 0 でも `Err`
//! - 不正 UTF-8 のキー / 値は置換文字への lossy 変換で受理され、消費バイト数は
//!   宣言長のまま (後続 KV がずれない)。lossy 変換で衝突したキーは後勝ち
//! - メタデータキーの重複は後勝ち (型が違っても上書き)。テンソル名の重複は `Err`
//! - 正当なヘッダの全 prefix を切ってもパニックせず、`Err` → `Ok` の境界は
//!   単調 (一度 `Ok` になった長さより長い prefix は必ず `Ok`)
//! - 1 バイトずつの変異 (最大 4 箇所) 2,000 本とランダムゴミ 2,000 本で
//!   パニック 0、`Ok` になったものはパーサの不変条件 (alignment / data_start /
//!   テンソル表) を満たす
//!
//! テスト同士は `serial()` で直列化する (確保量の計測がプロセス全体で共有)。

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufError, GgufFile, GgufHeader};

// gguf.h の enum gguf_type と同一
const GT_U8: u32 = 0;
const GT_BOOL: u32 = 7;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;
const GT_U32: u32 = 4;
const GT_F64: u32 = 12;

// ggml type id
const TY_F32: u32 = 0;

/// 宣言数だけで確保しないことの絶対上限 (パーサの `count.min(1<<20)` 由来:
/// `GgufValue` 1 個は最大 32 B なので 32 MiB + 余裕)。
const MAX_ADVERSARIAL_GROWTH: usize = 40 * 1024 * 1024;
/// 小さな入力 (数 KB 以下) に対する上限。
const MAX_SMALL_GROWTH: usize = 1 * 1024 * 1024;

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

// ===== 一時ディレクトリ =====

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::AtomicU32;
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_3092_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("write gguf");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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
    U64(u64),
    Str(&'a [u8]),
    /// GT_STRING を宣言し、長さだけ書いて中身を書かない。
    StrDeclared(u64),
    /// GT_ARRAY。`declared` は実データ長と一致しなくてよい。
    Arr {
        elem_ty: u32,
        declared: u64,
        payload: &'a [u8],
    },
}

impl Val<'_> {
    fn write(&self, v: &mut Vec<u8>) {
        match self {
            Val::U8(x) => {
                u32b(v, GT_U8);
                v.push(*x);
            }
            Val::U64(x) => {
                u32b(v, GT_U64);
                u64b(v, *x);
            }
            Val::Str(s) => {
                u32b(v, GT_STRING);
                raw_str(v, s);
            }
            Val::StrDeclared(n) => {
                u32b(v, GT_STRING);
                u64b(v, *n);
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
        }
    }
}

struct Tensor<'a> {
    name: &'a [u8],
    dims: &'a [u64],
    ty: u32,
    offset: u64,
}

/// ヘッダを組み立てる。返り値は `(32 B に整列したバイト列, ヘッダ末尾の位置)`。
/// データ部は付けない (tensor を宣言してもデータは無い = レイアウト検証は既定 off)。
fn synth(kvs: &[(&[u8], Val)], tensors: &[Tensor]) -> (Vec<u8>, usize) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, tensors.len() as u64);
    u64b(&mut b, kvs.len() as u64);
    for (k, v) in kvs {
        raw_str(&mut b, k);
        v.write(&mut b);
    }
    for t in tensors {
        raw_str(&mut b, t.name);
        u32b(&mut b, t.dims.len() as u32);
        for d in t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    let header_end = b.len();
    while b.len() % 32 != 0 {
        b.push(0);
    }
    (b, header_end)
}

/// 妥当なヘッダ (メタデータ 2 件 + テンソル 2 本)。
fn valid_header() -> (Vec<u8>, usize) {
    let dims_a = [2u64, 2];
    let dims_b = [4u64];
    synth(
        &[(b"a", Val::U8(7)), (b"b", Val::Str(b"hello"))],
        &[
            Tensor {
                name: b"t1",
                dims: &dims_a,
                ty: TY_F32,
                offset: 0,
            },
            Tensor {
                name: b"t2",
                dims: &dims_b,
                ty: TY_F32,
                offset: 16,
            },
        ],
    )
}

/// `Ok` になったヘッダがパーサの不変条件を満たすことを確かめる。
fn assert_header_invariants(b: &[u8], h: &GgufHeader, ctx: &str) {
    assert!(
        h.alignment.is_power_of_two(),
        "{ctx}: alignment={} が 2 の冪でない",
        h.alignment
    );
    assert!(
        h.alignment <= (1 << 24),
        "{ctx}: alignment={} が上限を超える",
        h.alignment
    );
    assert_eq!(
        h.data_start % h.alignment,
        0,
        "{ctx}: data_start={} が alignment={} に整列していない",
        h.data_start,
        h.alignment
    );
    if !h.tensors.is_empty() {
        assert!(
            h.data_start <= b.len() as u64,
            "{ctx}: data_start={} がバッファ {} B を超える",
            h.data_start,
            b.len()
        );
    }
    assert_eq!(
        h.tensors.len(),
        h.tensor_order.len(),
        "{ctx}: テンソル表と順序表の件数が違う"
    );
    for name in &h.tensor_order {
        let t = h.tensors.get(name).expect("順序表にある名前が表に無い");
        assert_eq!(&t.name, name, "{ctx}: テンソル名が食い違う");
        assert!(
            t.dims.iter().all(|d| *d >= 1),
            "{ctx}: {name} に 0 次元がある"
        );
        // nbytes は dims と型から再計算した値と一致する。
        let ne: u64 = t
            .dims
            .iter()
            .try_fold(1u64, |acc, d| acc.checked_mul(*d))
            .expect("dims の積が桁溢れ");
        let blck = t.ty.blck_size() as u64;
        let tsz = t.ty.type_size() as u64;
        let expect = (ne / blck) * tsz + if ne % blck != 0 { tsz } else { 0 };
        assert_eq!(t.nbytes, expect, "{ctx}: {name} の nbytes が再計算と違う");
    }
}

// ===== 1. 巨大な宣言数 / 文字列長 =====

#[test]
fn huge_array_element_counts_error_with_bounded_allocation() {
    let _g = serial();
    // 要素数だけ巨大でデータが無い配列。要素型ごとに最初の要素読みで EOF になる。
    for (elem_ty, tag) in [
        (GT_U8, "u8"),
        (GT_BOOL, "bool"),
        (GT_U32, "u32"),
        (GT_U64, "u64"),
        (GT_F64, "f64"),
        (GT_STRING, "string"),
    ] {
        for declared in [u64::MAX, u64::MAX / 2, 1u64 << 40, 1u64 << 20] {
            let (b, _) = synth(
                &[(
                    b"arr",
                    Val::Arr {
                        elem_ty,
                        declared,
                        payload: &[],
                    },
                )],
                &[],
            );
            let mut res: Option<Result<GgufHeader, GgufError>> = None;
            let growth = measure_peak_growth(|| {
                res = Some(GgufHeader::parse(&b));
            });
            let e = res
                .unwrap()
                .err()
                .unwrap_or_else(|| panic!("{tag} declared={declared} の巨大配列が通った"))
                .0;
            assert!(e.starts_with("EOF"), "{tag} declared={declared}: {e}");
            assert!(
                growth < MAX_SMALL_GROWTH,
                "{tag} declared={declared}: {growth} B 確保した"
            );
        }
    }

    // 巨大バッファ (1 MiB) + 巨大宣言: 宣言数に比例した確保をしない。
    // 先頭 8 B が 0xFF 埋め = 最初の要素は「長さ u64::MAX の文字列」で EOF。
    let payload = vec![0xFFu8; 1 << 20];
    let (b, _) = synth(
        &[(
            b"arr",
            Val::Arr {
                elem_ty: GT_STRING,
                declared: 1u64 << 30,
                payload: &payload,
            },
        )],
        &[],
    );
    let mut res: Option<Result<GgufHeader, GgufError>> = None;
    let growth = measure_peak_growth(|| {
        res = Some(GgufHeader::parse(&b));
    });
    let e = res.unwrap().err().expect("巨大宣言 + 1 MiB 入力が通った").0;
    assert!(e.starts_with("EOF"), "{e}");
    assert!(
        growth < MAX_ADVERSARIAL_GROWTH,
        "1 MiB 入力 + 1<<30 宣言で {growth} B 確保した"
    );
}

#[test]
fn huge_declared_kv_and_tensor_counts_rejected() {
    let _g = serial();
    for (tensor_count, kv_count) in [
        (u64::MAX, u64::MAX),
        (u64::MAX, 0),
        (0, u64::MAX),
        (u64::MAX / 7, 0),
        (0, u64::MAX / 11),
    ] {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        u32b(&mut b, 3);
        u64b(&mut b, tensor_count);
        u64b(&mut b, kv_count);
        let mut is_err = false;
        let growth = measure_peak_growth(|| {
            is_err = GgufHeader::parse(&b).is_err();
        });
        assert!(is_err, "tensor={tensor_count} kv={kv_count} が通った");
        assert!(
            growth < MAX_SMALL_GROWTH,
            "tensor={tensor_count} kv={kv_count}: {growth} B 確保した"
        );
    }
}

// ===== 2. ネスト配列 / 未知の要素型 / 未知の値型 =====

#[test]
fn nested_and_unknown_array_element_types_rejected_at_all_counts() {
    let _g = serial();
    for elem_ty in [GT_ARRAY, 13u32, 14, 99, 255, u32::MAX] {
        for declared in [0u64, 1, 2, u64::MAX] {
            let (b, _) = synth(
                &[(
                    b"a",
                    Val::Arr {
                        elem_ty,
                        declared,
                        payload: &[],
                    },
                )],
                &[],
            );
            let e = GgufHeader::parse(&b)
                .err()
                .unwrap_or_else(|| panic!("elem_ty={elem_ty} declared={declared} が通った"))
                .0;
            assert!(
                e.contains("未知の配列要素型"),
                "elem_ty={elem_ty} declared={declared}: {e}"
            );
        }
    }

    // 3 段ネストを狙った形 (外側 ARRAY、要素型 ARRAY) も同じ規則で落ちる。
    let (b, _) = synth(
        &[(
            b"deep",
            Val::Arr {
                elem_ty: GT_ARRAY,
                declared: 0,
                payload: &[],
            },
        )],
        &[],
    );
    assert!(GgufHeader::parse(&b).is_err(), "array<array> が通った");
}

#[test]
fn unknown_metadata_value_types_rejected() {
    let _g = serial();
    for ty in [13u32, 14, 50, 255, 1000, u32::MAX] {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        u32b(&mut b, 3);
        u64b(&mut b, 0); // tensor_count
        u64b(&mut b, 1); // kv_count
        raw_str(&mut b, b"k");
        u32b(&mut b, ty);
        // 値のバイト列は書かない (型検査が先に走ることを確かめる)。
        let e = GgufHeader::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("未知の値型 {ty} が通った"))
            .0;
        assert!(e.contains("未知のメタデータ型"), "ty={ty}: {e}");
    }
}

// ===== 3. 不正 UTF-8 のキー / 値 =====

#[test]
fn non_utf8_keys_are_lossy_and_consumption_stays_aligned() {
    let _g = serial();
    let lossy_k = "k\u{FFFD}";
    // 0xFF (単独で不正) / 0x80 (孤立した継続バイト) / 0xC0 0x80 (overlong NUL)
    let (b, _) = synth(
        &[
            (b"k\xFF", Val::U64(1)),
            (b"c\x80", Val::Str(b"v\xFE")),
            (b"o\xC0\x80", Val::U8(3)),
            (b"after", Val::U8(4)),
        ],
        &[],
    );
    let mut h: Option<GgufHeader> = None;
    let growth = measure_peak_growth(|| {
        h = Some(GgufHeader::parse(&b).expect("不正 UTF-8 キーで parse が落ちた"));
    });
    let h = h.unwrap();
    assert!(
        growth < MAX_SMALL_GROWTH,
        "不正 UTF-8 キーで {growth} B 確保した"
    );
    assert_eq!(h.metadata.len(), 4, "4 件の KV が別キーとして残るはず");
    assert_eq!(
        h.get(lossy_k).and_then(|v| v.as_u64()),
        Some(1),
        "不正 UTF-8 キーが置換文字へ lossy 変換されていない"
    );
    assert_eq!(
        h.get("c\u{FFFD}").and_then(|v| v.as_str()),
        Some("v\u{FFFD}"),
        "不正 UTF-8 の値が lossy 変換されていない"
    );
    // 宣言長のまま消費しているので、後続の正当なキーがずれない。
    assert_eq!(h.get("after").and_then(|v| v.as_u64()), Some(4));
}

#[test]
fn lossy_colliding_keys_are_last_wins_not_panics() {
    let _g = serial();
    // 0xFF と 0xFE はどちらも単一の置換文字 1 個へ潰れる → 同じキーになる。
    let (b, _) = synth(&[(b"\xFF", Val::U64(1)), (b"\xFE", Val::U64(2))], &[]);
    let h = GgufHeader::parse(&b).expect("lossy 衝突で parse が落ちた");
    assert_eq!(h.metadata.len(), 1, "lossy 衝突キーが 2 件として残った");
    assert_eq!(h.get("\u{FFFD}").and_then(|v| v.as_u64()), Some(2));
}

// ===== 4. 重複キー =====

#[test]
fn duplicate_metadata_keys_are_deterministic_last_wins() {
    let _g = serial();
    // 同じキーを 3 回 (値はすべて同じ型) → 最後の値。
    let (b, _) = synth(
        &[
            (b"dup", Val::U64(1)),
            (b"dup", Val::U64(2)),
            (b"dup", Val::U64(3)),
        ],
        &[],
    );
    let h = GgufHeader::parse(&b).expect("重複キーで parse が落ちた");
    assert_eq!(h.metadata.len(), 1);
    assert_eq!(h.get("dup").and_then(|v| v.as_u64()), Some(3));

    // 型が変わっても後勝ち (前の型の値は消える)。
    let (b, _) = synth(&[(b"x", Val::U64(7)), (b"x", Val::Str(b"s"))], &[]);
    let h = GgufHeader::parse(&b).expect("型違いの重複キーで parse が落ちた");
    assert_eq!(h.metadata.len(), 1);
    assert!(h.get("x").and_then(|v| v.as_u64()).is_none());
    assert_eq!(h.get("x").and_then(|v| v.as_str()), Some("s"));
}

#[test]
fn duplicate_tensor_names_are_rejected() {
    let _g = serial();
    let d1 = [1u64];
    let d2 = [2u64];
    let (b, _) = synth(
        &[],
        &[
            Tensor {
                name: b"dup.weight",
                dims: &d1,
                ty: TY_F32,
                offset: 0,
            },
            Tensor {
                name: b"dup.weight",
                dims: &d2,
                ty: TY_F32,
                offset: 4,
            },
        ],
    );
    let e = GgufHeader::parse(&b)
        .err()
        .expect("テンソル名重複が通った")
        .0;
    assert!(e.contains("重複"), "{e}");
}

// ===== 5. 正当なヘッダの全 prefix (切り詰め) =====

#[test]
fn truncation_sweep_is_monotone_and_never_panics() {
    let _g = serial();
    let (mut raw, header_end) = valid_header();
    let full = GgufHeader::parse(&raw).expect("妥当なヘッダが parse できない");
    let data_start = full.data_start as usize;
    assert!(data_start >= header_end);
    // データ部の先頭を少し超えるまで伸ばしておく。
    raw.resize(raw.len() + 64, 0);

    let mut first_ok: Option<usize> = None;
    for len in 0..=raw.len() {
        let buf = &raw[..len];
        match GgufHeader::parse(buf) {
            Ok(h) => {
                if first_ok.is_none() {
                    first_ok = Some(len);
                }
                // 一度 Ok になったら以降ずっと Ok (単調性)。
                assert!(
                    len >= data_start,
                    "len={len} が data_start={data_start} 未満で Ok になった"
                );
                assert_header_invariants(buf, &h, &format!("prefix len={len}"));
                assert_eq!(h.metadata.len(), 2);
                assert_eq!(h.tensor_order.len(), 2);
            }
            Err(e) => {
                let msg = e.0;
                assert!(
                    first_ok.is_none(),
                    "len={len} で Ok の後に Err になった (単調でない): {msg}"
                );
                if len < header_end {
                    assert!(
                        msg.starts_with("EOF"),
                        "len={len} (< header_end={header_end}) のエラーが EOF でない: {msg}"
                    );
                } else {
                    assert!(
                        msg.contains("データ部がファイル終端"),
                        "len={len} (header_end={header_end}, data_start={data_start}) の\
                         エラーが想定外: {msg}"
                    );
                }
            }
        }
    }
    assert_eq!(
        first_ok,
        Some(data_start),
        "Ok になる最初の長さが data_start と一致しない"
    );
}

#[test]
fn truncated_files_via_open_never_panic() {
    let _g = serial();
    let dir = TempDir::new("trunc");
    let (raw, header_end) = valid_header();
    let full = GgufHeader::parse(&raw).expect("妥当なヘッダが parse できない");
    let data_start = full.data_start as usize;

    let mut lens: Vec<usize> = vec![0, 1, 3, 4, 5, 7, 8, 11, 12, 15, 16, 23, 24];
    for l in [
        header_end.saturating_sub(1),
        header_end,
        (header_end + data_start) / 2,
        data_start.saturating_sub(1),
    ] {
        if !lens.contains(&l) {
            lens.push(l);
        }
    }
    for (i, len) in lens.iter().copied().enumerate() {
        if len > raw.len() {
            continue;
        }
        let p = dir.write(&format!("t{i}.gguf"), &raw[..len]);
        assert!(
            GgufFile::open(&p).is_err(),
            "len={len} の切り詰めファイルが open できてしまった"
        );
    }

    // data_start ちょうど (テンソル宣言はあるがデータが無い) は既定の
    // レイアウト検証 off で開ける。開いた後に読むと Err (パニックしない)。
    let p = dir.write("ok.gguf", &raw[..data_start.min(raw.len())]);
    let f = GgufFile::open(&p).expect("data_start ちょうどのヘッダが開けない");
    assert_eq!(f.tensor_order.len(), 2);
    assert!(f.tensor_bytes("t1").is_err(), "データ無しで読めてしまった");
}

// ===== 6. 変異ファズ / ランダムゴミ =====

/// 決定的な xorshift64*。
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn byte_mutation_fuzz_never_panics_and_keeps_invariants() {
    let _g = serial();
    let (base, _) = valid_header();
    let mut rng = Rng(0x3092_0000_0000_0001);
    let mut ok = 0usize;
    let mut err = 0usize;
    for iter in 0..2000 {
        let mut b = base.clone();
        let n_mut = 1 + rng.below(4);
        for _ in 0..n_mut {
            let idx = rng.below(b.len());
            b[idx] = (rng.next() & 0xFF) as u8;
        }
        let mut res: Option<Result<GgufHeader, GgufError>> = None;
        let growth = measure_peak_growth(|| {
            res = Some(GgufHeader::parse(&b));
        });
        assert!(
            growth < MAX_SMALL_GROWTH,
            "iter={iter} (len={}): {growth} B 確保した",
            b.len()
        );
        match res.unwrap() {
            Ok(h) => {
                ok += 1;
                assert_header_invariants(&b, &h, &format!("mut iter={iter}"));
            }
            Err(e) => {
                err += 1;
                assert!(!e.0.is_empty(), "iter={iter}: 空のエラーメッセージ");
            }
        }
    }
    assert_eq!(ok + err, 2000);
    assert!(
        ok > 0,
        "変異 2000 本のうち Ok が 1 本も無い (テストが空回り)"
    );
}

#[test]
fn random_garbage_buffers_never_panic() {
    let _g = serial();
    let mut rng = Rng(0x3092_DEAD_BEEF_0002);
    for iter in 0..2000 {
        let len = rng.below(257);
        let mut b = vec![0u8; len];
        for x in b.iter_mut() {
            *x = (rng.next() & 0xFF) as u8;
        }
        let mut res: Option<Result<GgufHeader, GgufError>> = None;
        let growth = measure_peak_growth(|| {
            res = Some(GgufHeader::parse(&b));
        });
        assert!(
            growth < MAX_SMALL_GROWTH,
            "iter={iter} (len={len}): {growth} B 確保した"
        );
        match res.unwrap() {
            Ok(h) => assert_header_invariants(&b, &h, &format!("garbage iter={iter}")),
            Err(e) => assert!(!e.0.is_empty(), "iter={iter}: 空のエラーメッセージ"),
        }
    }
}

// ===== 7. 宣言長だけ巨大な文字列 / 配列要素 ====

#[test]
fn huge_declared_string_value_length_is_eof() {
    let _g = serial();
    for len in [u64::MAX, u64::MAX - 3, 1u64 << 48] {
        let (b, _) = synth(&[(b"k", Val::StrDeclared(len))], &[]);
        let e = GgufHeader::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("値の宣言長 {len} が通った"))
            .0;
        assert!(e.starts_with("EOF"), "len={len}: {e}");
    }
}

// ===== 7b. 配列要素の文字列が宣言長だけ巨大な場合 =====

#[test]
fn array_of_strings_with_huge_element_lengths_is_eof() {
    let _g = serial();
    for len in [u64::MAX, u64::MAX - 7, 1u64 << 48] {
        let mut payload = Vec::new();
        u64b(&mut payload, len); // 最初の要素の宣言長
        let (b, _) = synth(
            &[(
                b"a",
                Val::Arr {
                    elem_ty: GT_STRING,
                    declared: 3,
                    payload: &payload,
                },
            )],
            &[],
        );
        let e = GgufHeader::parse(&b)
            .err()
            .unwrap_or_else(|| panic!("要素長 {len} が通った"))
            .0;
        assert!(e.starts_with("EOF"), "len={len}: {e}");
    }
}

// ===== 8. 値の型が違っても getter はパニックしない =====

#[test]
fn getters_never_panic_on_unexpected_variants() {
    let _g = serial();
    // 同じキーに 2 型 (U8 → Str)。最後の Str だけが残る。
    let (b, _) = synth(&[(b"k", Val::U8(1)), (b"k", Val::Str(b"str"))], &[]);
    let h = GgufHeader::parse(&b).expect("型の重複で parse が落ちた");
    let v = h.get("k").expect("キーが無い");
    // どの getter を呼んでもパニックしない (型違いは None)。
    assert!(v.as_u64().is_none());
    assert!(v.as_f32().is_none());
    assert!(v.as_bool().is_none());
    assert!(v.as_array_len().is_none());
    assert_eq!(v.as_str(), Some("str"));
}
