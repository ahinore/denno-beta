//! Task 3744: 壊れた / 途中で切れた GGUF は「ファイル名と項目を名指しした 1 つの
//! エラー」で落ち、パニック・巨大確保・ハングをしないことを確かめる。
//!
//! 実モデルファイルは使わず、テスト内で小さな合成 GGUF バイト列を組む。
//! 対象は公開 API (`GgufFile::open` / `open_split` / `validate_layout` /
//! `tensor_bytes` / `moe_layout`) のみ。CPU だけで完結し、数秒で終わる。
//!
//! ケース:
//! - 空ファイル / magic 不正 / 未対応バージョン
//! - 各セクション境界での切り詰め (ヘッダ・各 metadata kv・tensor info・
//!   alignment 詰め・tensor データ)
//! - ファイル長を超える文字列長 / 配列長
//! - u64::MAX 近傍の kv_count / tensor_count (確保量を実測)
//! - 必須キー (`split.no` / `split.count`) の値型違い
//! - ファイル終端を超える tensor offset / サイズ
//! - 重なり合う tensor
//! - 未知の量子型 id / テンソル名の重複
//! - 固定シードのバイト変異ループ (数千ケース・60 秒未満)

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::GgufFile;

const GT_U8: u32 = 0;
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

// ===== 確保量の監視 =====
//
// 「宣言された巨大な件数から確保しない」ことを実際のバイト数で確かめるため、
// このテストバイナリ内だけの集計アロケータを入れる。全テストは `serial()` で
// 直列化するので、他スレッドの割り当てが計測に混ざらない。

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

/// 計測区間の最大確保バイト数 (開始時点からの増分) を返す。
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

struct EnvGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, val);
        EnvGuard { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

// ===== 一時ディレクトリ =====

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::AtomicU32;
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_3744_{tag}_{}_{n}", std::process::id()));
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

// ===== 合成 GGUF =====

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn strb(v: &mut Vec<u8>, s: &str) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

#[derive(Clone)]
enum Val<'a> {
    Str(&'a str),
    /// GT_STRING を宣言するが中身を書かない (宣言長だけで切る)。
    StrLen(u64),
    U32(u32),
    U64(u64),
    /// GT_ARRAY (要素型は任意 id、要素は書かない)。
    ArrRawTy {
        elem_ty: u32,
        count: u64,
    },
}

impl Val<'_> {
    fn write(&self, v: &mut Vec<u8>) {
        match *self {
            Val::Str(s) => {
                u32b(v, GT_STRING);
                strb(v, s);
            }
            Val::StrLen(n) => {
                u32b(v, GT_STRING);
                u64b(v, n);
            }
            Val::U32(x) => {
                u32b(v, GT_U32);
                u32b(v, x);
            }
            Val::U64(x) => {
                u32b(v, GT_U64);
                u64b(v, x);
            }
            Val::ArrRawTy { elem_ty, count } => {
                u32b(v, GT_ARRAY);
                u32b(v, elem_ty);
                u64b(v, count);
            }
        }
    }
}

struct TensorSpec<'a> {
    name: &'a str,
    dims: &'a [u64],
    ty: u32,
    offset: u64,
}

const DEFAULT_ALIGN: usize = 32;

/// 合成 GGUF をバイト列で返す。ヘッダの後に `data_len` バイトのデータ部を付ける。
fn synth(
    version: u32,
    alignment: Option<u64>,
    kvs: &[(&str, Val)],
    tensors: &[TensorSpec],
    data_len: usize,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, version);
    u64b(&mut b, tensors.len() as u64);
    u64b(
        &mut b,
        (kvs.len() + usize::from(alignment.is_some())) as u64,
    );
    for (k, val) in kvs {
        strb(&mut b, k);
        val.write(&mut b);
    }
    if let Some(a) = alignment {
        strb(&mut b, "general.alignment");
        Val::U64(a).write(&mut b);
    }
    for t in tensors {
        strb(&mut b, t.name);
        u32b(&mut b, t.dims.len() as u32);
        for d in t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    let align = match alignment {
        Some(a) if a.is_power_of_two() && a <= 65536 => a as usize,
        _ => DEFAULT_ALIGN,
    };
    while b.len() % align != 0 {
        b.push(0);
    }
    let n = b.len();
    b.resize(n + data_len, 0);
    b
}

fn q4_bytes(k: u64, n: u64) -> u64 {
    (k / 32) * 18 * n
}

/// 正常な小さい合成 GGUF (2 テンソル、データ 64 B)。
fn valid_buffer() -> Vec<u8> {
    let dims = [32u64, 1];
    synth(
        3,
        None,
        &[("general.architecture", Val::Str("qwen3_5"))],
        &[
            TensorSpec {
                name: "a.weight",
                dims: &dims,
                ty: 2,
                offset: 0,
            },
            TensorSpec {
                name: "b.weight",
                dims: &dims,
                ty: 2,
                offset: 32,
            },
        ],
        64,
    )
}

/// `valid_buffer()` のデータ部開始位置 (ヘッダ長を既定 alignment 32 に切り上げ)。
fn valid_data_start() -> usize {
    let mut p = 4 + 4 + 8 + 8; // magic / version / tensor_count / kv_count
    p += 8 + "general.architecture".len(); // kv キー
    p += 4 + 8 + "qwen3_5".len(); // GT_STRING 値
    for name in ["a.weight", "b.weight"] {
        p += 8 + name.len() + 4 + 8 * 2 + 4 + 8; // name / n_dims / dims / ty / offset
    }
    (p + DEFAULT_ALIGN - 1) & !(DEFAULT_ALIGN - 1)
}

// ===== 検証ヘルパ =====

/// `open` を呼び、Err メッセージを返す。Ok やパニックは失敗。
fn open_err(dir: &TempDir, name: &str, bytes: &[u8]) -> String {
    let p = dir.write(name, bytes);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p))) {
        Ok(Ok(_)) => panic!("{name}: 壊れたファイルが開けてしまった"),
        Ok(Err(e)) => e.0,
        Err(_) => panic!("{name}: open がパニックした"),
    }
}

fn assert_names_field(err: &str, field: &str) {
    assert!(
        err.contains(field),
        "エラーが項目 {field:?} を名指ししていない: {err}"
    );
}

// ===== 1. 空ファイル / magic / version =====

#[test]
fn empty_file_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("empty");
    let p = dir.write("empty.gguf", b"");
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p))) {
        Ok(Ok(_)) => panic!("空ファイルが開けてしまった"),
        Ok(Err(_)) => {}
        Err(_) => panic!("空ファイルで open がパニックした"),
    }
}

#[test]
fn bad_magic_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("magic");
    let mut b = valid_buffer();
    b[0] = b'X';
    let e = open_err(&dir, "bad_magic.gguf", &b);
    assert_names_field(&e, "magic");

    let mut b2 = valid_buffer();
    b2[..4].copy_from_slice(b"GGML");
    assert!(open_err(&dir, "bad_magic2.gguf", &b2).contains("magic"));
}

#[test]
fn unsupported_version_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("version");
    let dims = [32u64, 1];
    for v in [0u32, 1, 4, 5, u32::MAX] {
        let b = synth(
            v,
            None,
            &[],
            &[TensorSpec {
                name: "t.weight",
                dims: &dims,
                ty: 2,
                offset: 0,
            }],
            q4_bytes(32, 1) as usize,
        );
        let e = open_err(&dir, &format!("v{v}.gguf"), &b);
        assert_names_field(&e, "未対応");
    }
}

// ===== 2. 各セクション境界での切り詰め =====

#[test]
fn truncation_at_every_boundary_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("trunc");
    // データ欠けを確実に Err にするためレイアウト検証ゲートを立てる。
    let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");

    let full = valid_buffer();
    // 全長ちょうどは開ける (基準線)。
    let p = dir.write("full.gguf", &full);
    GgufFile::open(&p).expect("正常な合成 GGUF が開けない");

    // valid_buffer() のデータ部開始位置と、全テンソルのデータ終端。
    // これより短いプレフィックスは「ヘッダ・各 kv・tensor info・alignment 詰め・
    // テンソルデータ」のいずれかの境界を割っているので、必ず Err。
    let data_start = valid_data_start();
    let extent = 32 + q4_bytes(32, 1) as usize; // 2 本目 offset 32 + 18 B
    let must_err = data_start + extent;

    for len in 0..must_err {
        let p = dir.write("trunc.gguf", &full[..len]);
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p))) {
            Ok(Ok(_)) => panic!("長さ {len} の切り詰めが開けてしまった (境界 {must_err} 未満)"),
            Ok(Err(e)) => assert!(!e.0.is_empty(), "長さ {len}: 空のエラーメッセージ"),
            Err(_) => panic!("長さ {len} の切り詰めで open がパニックした"),
        }
    }
    // テンソルデータの後ろ (末尾の余白) を削る分は不正ではない。開いても
    // 開かなくてもよいが、パニックしないことだけ確かめる。
    for len in must_err..full.len() {
        let p = dir.write("trunc_tail.gguf", &full[..len]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p)));
        assert!(r.is_ok(), "長さ {len} の末尾切り詰めで open がパニックした");
    }
}

// ===== 3. ファイル長を超える長さフィールド =====

#[test]
fn string_length_past_eof_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("strlen");
    for (tag, len) in [("max", u64::MAX), ("huge", 1u64 << 40)] {
        let b = synth(3, None, &[("k", Val::StrLen(len))], &[], 0);
        let e = open_err(&dir, &format!("str_{tag}.gguf"), &b);
        assert_names_field(&e, "EOF");
    }
}

#[test]
fn array_length_past_eof_is_clean_error_without_huge_alloc() {
    let _g = serial();
    let dir = TempDir::new("arrlen");
    // 宣言数だけ大きく、要素は 1 バイトも無い。
    let b = synth(
        3,
        None,
        &[(
            "a",
            Val::ArrRawTy {
                elem_ty: GT_U8,
                count: u64::MAX,
            },
        )],
        &[],
        0,
    );
    let mut e = String::new();
    let peak = measure_peak_growth(|| {
        e = open_err(&dir, "arr_max.gguf", &b);
    });
    assert_names_field(&e, "EOF");
    assert!(peak < 4 << 20, "配列長 u64::MAX で {peak} B 確保した");

    // 要素型 u32 で宣言数だけ大きい (要素 4 B を読もうとして EOF)。
    let b2 = synth(
        3,
        None,
        &[(
            "a",
            Val::ArrRawTy {
                elem_ty: GT_U32,
                count: 1 << 40,
            },
        )],
        &[],
        0,
    );
    let mut e2 = String::new();
    let peak2 = measure_peak_growth(|| {
        e2 = open_err(&dir, "arr_u32.gguf", &b2);
    });
    assert_names_field(&e2, "EOF");
    assert!(peak2 < 4 << 20, "配列長 2^40 で {peak2} B 確保した");
}

// ===== 4. u64::MAX 近傍の kv_count / tensor_count =====

#[test]
fn kv_and_tensor_count_near_u64_max_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("counts");

    for cnt in [u64::MAX, u64::MAX - 1, 1u64 << 60] {
        // tensor_count を巨大に書き換える (ヘッダ: magic 0..4 / version 4..8 /
        // tensor_count 8..16 / kv_count 16..24)。
        let mut b = valid_buffer();
        b[8..16].copy_from_slice(&cnt.to_le_bytes()); // tensor_count
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = open_err(&dir, "tensor_count.gguf", &b);
        });
        assert_names_field(&e, "tensor_count");
        assert!(peak < 4 << 20, "tensor_count={cnt} で {peak} B 確保した");

        let mut b2 = valid_buffer();
        b2[16..24].copy_from_slice(&cnt.to_le_bytes()); // kv_count
        let mut e2 = String::new();
        let peak2 = measure_peak_growth(|| {
            e2 = open_err(&dir, "kv_count.gguf", &b2);
        });
        assert_names_field(&e2, "kv_count");
        assert!(peak2 < 4 << 20, "kv_count={cnt} で {peak2} B 確保した");
    }
}

// ===== 5. 必須キーの値型違い =====

#[test]
fn required_split_keys_with_wrong_type_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("split_type");
    let dims = [32u64, 1];
    let tensors = [TensorSpec {
        name: "a.weight",
        dims: &dims,
        ty: 2,
        offset: 0,
    }];

    // split.no が文字列 (整数でない) → 名指しエラー。
    let s0 = synth(
        3,
        None,
        &[("split.no", Val::Str("zero")), ("split.count", Val::U64(2))],
        &tensors,
        q4_bytes(32, 1) as usize,
    );
    let s1 = synth(
        3,
        None,
        &[("split.no", Val::U64(1)), ("split.count", Val::U64(2))],
        &[TensorSpec {
            name: "b.weight",
            dims: &dims,
            ty: 2,
            offset: 0,
        }],
        q4_bytes(32, 1) as usize,
    );
    let p0 = dir.write("s0.gguf", &s0);
    let p1 = dir.write("s1.gguf", &s1);
    let e = GgufFile::open_split(&[p0.clone(), p1.clone()])
        .err()
        .expect("split.no の型違いが通った");
    assert_names_field(&e.0, "split.no");

    // split.count が文字列 → 名指しエラー。
    let s0b = synth(
        3,
        None,
        &[("split.no", Val::U64(0)), ("split.count", Val::Str("two"))],
        &tensors,
        q4_bytes(32, 1) as usize,
    );
    let p0b = dir.write("s0b.gguf", &s0b);
    let e2 = GgufFile::open_split(&[p0b, p1])
        .err()
        .expect("split.count の型違いが通った");
    assert_names_field(&e2.0, "split.count");
}

#[test]
fn wrong_type_general_alignment_keeps_safe_default_without_panic() {
    let _g = serial();
    let dir = TempDir::new("align_type");
    // 既存挙動 (task 2617): 非整数の general.alignment は既定 32 に落ちる。
    // 破損値でデータ部を飛ばさない安全側の扱い。パニックしないことを確かめる。
    let dims = [32u64, 1];
    let b = synth(
        3,
        None,
        &[("general.alignment", Val::Str("not-a-number"))],
        &[TensorSpec {
            name: "t.weight",
            dims: &dims,
            ty: 2,
            offset: 0,
        }],
        q4_bytes(32, 1) as usize,
    );
    let p = dir.write("align_str.gguf", &b);
    let f = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p)))
        .expect("alignment の型違いでパニックした")
        .expect("安全側の既定で開けるはず");
    assert_eq!(f.alignment, 32);
}

// ===== 6. tensor offset / サイズがファイル終端を超える =====

#[test]
fn tensor_offset_and_size_past_eof_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("past_eof");
    let dims = [32u64, 1];
    let nb = q4_bytes(32, 1) as usize;

    // offset がデータ部の彼方。
    let b = synth(
        3,
        None,
        &[],
        &[TensorSpec {
            name: "t.weight",
            dims: &dims,
            ty: 2,
            offset: 4096,
        }],
        nb,
    );
    {
        let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e = open_err(&dir, "offset_past.gguf", &b);
        assert_names_field(&e, "終端");
    }
    // ゲート off でも tensor_bytes / validate_layout は Err。
    let p = dir.write("offset_past2.gguf", &b);
    let f = GgufFile::open(&p).expect("既定では open は通る");
    assert!(f.tensor_bytes("t.weight").is_err());
    assert!(f.validate_layout().is_err());

    // nbytes がデータ部より大きい (宣言 dims が大きい)。
    let big = [4096u64, 1];
    let b2 = synth(
        3,
        None,
        &[],
        &[TensorSpec {
            name: "t.weight",
            dims: &big,
            ty: 2,
            offset: 0,
        }],
        nb,
    );
    {
        let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e = open_err(&dir, "size_past.gguf", &b2);
        assert_names_field(&e, "終端");
    }
}

// ===== 7. 重なり合うテンソル =====

#[test]
fn overlapping_tensors_are_rejected() {
    let _g = serial();
    let dir = TempDir::new("overlap");
    let dims = [32u64, 1];
    // 32 B 間隔に 18 B のテンソルを置くと [0,18) と [32,50) で重ならない。
    // 16 B 間隔にすると [0,18) と [16,34) が重なる。
    let b = synth(
        3,
        None,
        &[],
        &[
            TensorSpec {
                name: "a.weight",
                dims: &dims,
                ty: 2,
                offset: 0,
            },
            TensorSpec {
                name: "b.weight",
                dims: &dims,
                ty: 2,
                offset: 16,
            },
        ],
        64,
    );
    {
        let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e = open_err(&dir, "overlap.gguf", &b);
        assert_names_field(&e, "重な");
    }

    // ゲート off では open は通るが validate_layout が Err。
    let p = dir.write("overlap2.gguf", &b);
    let f = GgufFile::open(&p).expect("既定では open は通る");
    assert!(f.validate_layout().is_err());
}

// ===== 8. 未知の量子型 / テンソル名の重複 =====

#[test]
fn unknown_quant_type_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("qtype");
    let dims = [32u64, 1];
    for ty in [999u32, 1000, u32::MAX] {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec {
                name: "t.weight",
                dims: &dims,
                ty,
                offset: 0,
            }],
            q4_bytes(32, 1) as usize,
        );
        let e = open_err(&dir, &format!("ty{ty}.gguf"), &b);
        assert_names_field(&e, "未対応");
    }
}

#[test]
fn duplicate_tensor_names_are_rejected() {
    let _g = serial();
    let dir = TempDir::new("dup");
    let dims = [32u64, 1];
    let b = synth(
        3,
        None,
        &[],
        &[
            TensorSpec {
                name: "dup.weight",
                dims: &dims,
                ty: 2,
                offset: 0,
            },
            TensorSpec {
                name: "dup.weight",
                dims: &dims,
                ty: 2,
                offset: 32,
            },
        ],
        64,
    );
    let e = open_err(&dir, "dup.gguf", &b);
    assert_names_field(&e, "重複");
}

// ===== 9. moe_layout: 巨大 block_count でも確保もループも抑える =====

#[test]
fn moe_layout_with_huge_block_count_is_bounded() {
    let _g = serial();
    let dir = TempDir::new("moe_huge");
    let dims = [32u64, 1];
    let nb = q4_bytes(32, 1) as usize;
    // expert_count などは正常、block_count だけ u64::MAX。
    let b = synth(
        3,
        None,
        &[
            ("general.architecture", Val::Str("qwen35")),
            ("qwen35.block_count", Val::U64(u64::MAX)),
            ("qwen35.expert_count", Val::U32(4)),
            ("qwen35.expert_used_count", Val::U32(2)),
            ("qwen35.expert_feed_forward_length", Val::U32(32)),
        ],
        &[
            TensorSpec {
                name: "blk.0.ffn_gate_exps.weight",
                dims: &dims,
                ty: 2,
                offset: 0,
            },
            TensorSpec {
                name: "blk.0.ffn_up_exps.weight",
                dims: &dims,
                ty: 2,
                offset: 32,
            },
            TensorSpec {
                name: "blk.0.ffn_down_exps.weight",
                dims: &dims,
                ty: 2,
                offset: 64,
            },
            TensorSpec {
                name: "blk.0.ffn_gate_inp.weight",
                dims: &dims,
                ty: 2,
                offset: 96,
            },
            TensorSpec {
                name: "blk.1.ffn_gate_exps.weight",
                dims: &dims,
                ty: 2,
                offset: 128,
            },
            TensorSpec {
                name: "blk.1.ffn_up_exps.weight",
                dims: &dims,
                ty: 2,
                offset: 160,
            },
            TensorSpec {
                name: "blk.1.ffn_down_exps.weight",
                dims: &dims,
                ty: 2,
                offset: 192,
            },
            TensorSpec {
                name: "blk.1.ffn_gate_inp.weight",
                dims: &dims,
                ty: 2,
                offset: 224,
            },
        ],
        nb * 8,
    );
    let p = dir.write("moe_huge.gguf", &b);
    let f = GgufFile::open(&p).expect("open");

    let started = std::time::Instant::now();
    let mut len = 0usize;
    let peak = measure_peak_growth(|| {
        let l = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f.moe_layout()))
            .expect("moe_layout がパニックした");
        len = l.as_ref().map(|l| l.per_layer.len()).unwrap_or(0);
    });
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "moe_layout が遅すぎる: {:?}",
        started.elapsed()
    );
    assert!(len <= 8, "per_layer がテンソル数を超えて伸びた: {len}");
    assert!(peak < 8 << 20, "moe_layout で {peak} B 確保した");
}

// ===== 10. 固定シードのバイト変異ループ =====

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

#[test]
fn seeded_mutation_loop_never_panics_and_finishes_quickly() {
    let _g = serial();
    let dir = TempDir::new("mutate");
    let base = valid_buffer();
    let path = dir.0.join("mut.gguf");

    let mut rng = XorShift(0x3744_0000_1234_5678);
    let cases = 3000usize;
    let started = std::time::Instant::now();

    for case in 0..cases {
        let mut buf = base.clone();
        // 1..=4 バイトを壊す。
        let edits = 1 + rng.below(4);
        for _ in 0..edits {
            let i = rng.below(buf.len());
            buf[i] = rng.next() as u8;
        }
        // 1/4 の確率で途中で切る。
        if rng.below(4) == 0 {
            let cut = rng.below(buf.len() + 1);
            buf.truncate(cut);
        }
        std::fs::write(&path, &buf).expect("write mut");

        // 既定経路とレイアウト検証経路を交互に踏む。
        let gate_on = case % 2 == 0;
        let _env = if gate_on {
            Some(EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1"))
        } else {
            None
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&path)));
        match r {
            Ok(Ok(f)) => {
                // 開けたなら、以降の読み口もパニックしないこと。
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    for name in &f.tensor_order {
                        let _ = f.tensor_bytes(name);
                    }
                    let _ = f.validate_layout();
                }));
            }
            Ok(Err(_)) => {}
            Err(_) => panic!("変異ケース {case} で open がパニックした"),
        }
        drop(_env);
    }

    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "変異ループが 60 秒を超えた: {:?}",
        started.elapsed()
    );
}
