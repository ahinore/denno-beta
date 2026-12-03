//! Task 4089: GGUF バイナリパーサの fuzz / 境界テスト。
//!
//! 目的: 信頼できない・壊れた GGUF (切り詰めヘッダ、magic/version 不正、
//! `u64::MAX` 級の件数、桁溢れする文字列長・次元積、ファイル外/桁溢れの
//! テンソル offset、未知の量子型) が、OOM abort・パニック・範囲外読みを
//! 起こさず、必ず `Err(...)` で落ちることを固定する。
//!
//! 対象は公開 API (`denno_engine::gguf::{GgufHeader, GgufFile}`) のみ。
//! 実モデルは使わず、テスト内で合成バイト列を組む。CPU のみ・ネットワーク
//! なし・固定シードで決定的。
//!
//! ケース:
//! - 空ファイル / 1..=23 バイトへの切り詰めヘッダ
//! - magic 不正 (`GGML` / `XXXX`) / 未対応バージョン (0, 1, 99, u32::MAX)
//! - `tensor_count` / `kv_count` = 1<<40, u64::MAX (Vec::with_capacity 前の拒否)
//! - KV の巨大文字列長 / 巨大配列長 (u64::MAX, 1<<35)
//! - KV の不正 UTF-8 キー・値 (既存仕様: lossy 受理、パニックしない)
//! - 未知の KV 値型タグ (99, u32::MAX) / ネスト配列型タグ
//! - テンソル `n_dims` = 0 / 4 超 / u32::MAX、次元積の桁溢れ
//! - 未知の `ggml_type` (999)、offset のファイル終端外 / 加算桁溢れ
//! - 重複キー (後勝ち・決定的) / 重複テンソル名 (Err)
//! - 固定シードのバイト変異スイープ (200 ケース、パニック・OOM ゼロ)
//!
//! テスト同士は `serial()` で直列化する (確保量の計測がプロセス全体で共有)。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufFile, GgufHeader};

const GT_U8: u32 = 0;
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

const TY_F32: u32 = 0;
const TY_Q4_0: u32 = 2;

const DEFAULT_ALIGN: usize = 32;

// ===== 確保量の監視 (OOM 相当の巨大確保を検出する) =====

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
        let p = std::env::temp_dir().join(format!("denno_4089_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("write file");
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

fn raw_str(v: &mut Vec<u8>, bytes: &[u8]) {
    u64b(v, bytes.len() as u64);
    v.extend_from_slice(bytes);
}

fn strb(v: &mut Vec<u8>, s: &str) {
    raw_str(v, s.as_bytes());
}

enum Val<'a> {
    Str(&'a str),
    /// GT_STRING を宣言するが中身を書かない (宣言長だけで切る)。
    StrLen(u64),
    U32(u32),
    U64(u64),
    /// 未知の値型タグ (値は書かない)。
    RawTy(u32),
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
            Val::RawTy(ty) => {
                u32b(v, ty);
            }
            Val::ArrRawTy { elem_ty, count } => {
                u32b(v, GT_ARRAY);
                u32b(v, elem_ty);
                u64b(v, count);
            }
        }
    }
}

struct TensorSpec {
    name: Vec<u8>,
    dims: Vec<u64>,
    /// 明示しない場合は dims.len()。
    n_dims: Option<u32>,
    ty: u32,
    offset: u64,
}

impl TensorSpec {
    fn new(name: &str, dims: &[u64], ty: u32, offset: u64) -> Self {
        TensorSpec {
            name: name.as_bytes().to_vec(),
            dims: dims.to_vec(),
            n_dims: None,
            ty,
            offset,
        }
    }

    fn with_n_dims(mut self, n: u32) -> Self {
        self.n_dims = Some(n);
        self
    }
}

/// 合成 GGUF。ヘッダの後に `data_len` バイトのデータ部を付ける。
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
        raw_str(&mut b, &t.name);
        u32b(&mut b, t.n_dims.unwrap_or(t.dims.len() as u32));
        for d in &t.dims {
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

/// Q4_0 の nbytes (32 要素あたり 18 B)。
fn q4_bytes(ne: u64) -> u64 {
    (ne / 32) * 18
}

/// 正常な小さい GGUF (1 テンソル、Q4_0 32 要素、データ 18 B)。
fn valid_gguf() -> Vec<u8> {
    synth(
        3,
        None,
        &[("general.architecture", Val::Str("qwen3_5"))],
        &[TensorSpec::new("t.weight", &[32], TY_Q4_0, 0)],
        q4_bytes(32) as usize,
    )
}

/// `GgufHeader::parse` を呼び、Err メッセージを返す。Ok やパニックは失敗。
fn parse_err(bytes: &[u8]) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(bytes))) {
        Ok(Ok(_)) => panic!("壊れたヘッダが parse で通ってしまった"),
        Ok(Err(e)) => e.0,
        Err(_) => panic!("parse がパニックした"),
    }
}

/// `GgufFile::open` を呼び、Err メッセージを返す。Ok やパニックは失敗。
fn open_err(dir: &TempDir, name: &str, bytes: &[u8]) -> String {
    let p = dir.write(name, bytes);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p))) {
        Ok(Ok(_)) => panic!("{name}: 壊れたファイルが開けてしまった"),
        Ok(Err(e)) => e.0,
        Err(_) => panic!("{name}: open がパニックした"),
    }
}

/// 開けたファイルの読み口を一通り呼び、パニックしないことだけ確かめる。
fn probe_read_paths(f: &GgufFile) {
    for name in &f.tensor_order {
        let _ = f.tensor_bytes(name);
        let _ = f.dequant_tensor(name);
        let _ = f.advise_tensor_read_hint(name);
    }
    let _ = f.validate_layout();
}

// ===========================================================================
// 1. 空ファイル / 1..=23 バイト切り詰めヘッダ
// ===========================================================================

#[test]
fn empty_and_truncated_headers_1_to_23_are_clean_errors() {
    let _g = serial();
    let full = valid_gguf();

    // 空バッファ。
    let e = parse_err(&[]);
    assert!(e.contains("EOF"), "空ヘッダのエラー: {e}");

    let peak = measure_peak_growth(|| {
        for len in 1..=23.min(full.len()) {
            let e = parse_err(&full[..len]);
            assert!(!e.is_empty(), "長さ {len}: 空のエラーメッセージ");
            assert!(e.contains("EOF"), "長さ {len}: EOF エラーでない: {e}");
        }
    });
    assert!(peak < 4 << 20, "23 B 切り詰めの検査で {peak} B 確保した");

    // 空ファイルを open してもパニックしない (mmap 失敗は Err)。
    let dir = TempDir::new("empty_open");
    let p = dir.write("empty.gguf", &[]);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p))) {
        Ok(Ok(_)) => panic!("空ファイルが開けてしまった"),
        Ok(Err(_)) => {}
        Err(_) => panic!("空ファイルの open がパニックした"),
    }
}

// ===========================================================================
// 1b. 正常な最小ヘッダは誤検出しない (回帰の基準)
// ===========================================================================

#[test]
fn minimal_valid_header_parses_without_false_positive() {
    let _g = serial();
    let b = synth(
        3,
        None,
        &[("x", Val::U32(7))],
        &[TensorSpec::new("t.weight", &[32], TY_Q4_0, 0)],
        q4_bytes(32) as usize,
    );
    let h = GgufHeader::parse(&b).expect("正常なヘッダが parse で落ちた");
    assert_eq!(h.get("x").and_then(|v| v.as_u64()), Some(7));
    assert!(h.tensor("t.weight").is_some());
}

// ===========================================================================
// 2. magic 不正 / 未対応バージョン
// ===========================================================================

#[test]
fn wrong_magic_is_clean_error() {
    let _g = serial();
    for magic in [b"GGML".as_slice(), b"XXXX".as_slice(), b"GGU\0".as_slice()] {
        let mut b = valid_gguf();
        b[..4].copy_from_slice(magic);
        let e = parse_err(&b);
        assert!(e.contains("magic"), "magic を名指ししていない: {e}");
    }
}

#[test]
fn unsupported_versions_are_clean_errors() {
    let _g = serial();
    for v in [0u32, 1, 99, u32::MAX] {
        let b = synth(
            v,
            None,
            &[],
            &[TensorSpec::new("t.weight", &[32], TY_Q4_0, 0)],
            q4_bytes(32) as usize,
        );
        let e = parse_err(&b);
        assert!(e.contains("未対応"), "v{v}: 未対応バージョンが通った: {e}");
    }
}

// ===========================================================================
// 3. 巨大な tensor_count / kv_count は確保前に拒否
// ===========================================================================

#[test]
fn huge_declared_counts_are_rejected_before_allocation() {
    let _g = serial();
    for cnt in [1u64 << 40, u64::MAX] {
        let mut b = valid_gguf();
        b[8..16].copy_from_slice(&cnt.to_le_bytes()); // tensor_count
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("tensor_count"), "tensor_count={cnt}: {e}");
        assert!(
            peak < 4 << 20,
            "tensor_count={cnt} の拒否で {peak} B 確保した (Vec::with_capacity 前)"
        );

        let mut b2 = valid_gguf();
        b2[16..24].copy_from_slice(&cnt.to_le_bytes()); // kv_count
        let mut e2 = String::new();
        let peak2 = measure_peak_growth(|| {
            e2 = parse_err(&b2);
        });
        assert!(e2.contains("kv_count"), "kv_count={cnt}: {e2}");
        assert!(
            peak2 < 4 << 20,
            "kv_count={cnt} の拒否で {peak2} B 確保した (Vec::with_capacity 前)"
        );
    }
}

// ===========================================================================
// 4. 巨大な文字列長 / 配列長
// ===========================================================================

#[test]
fn huge_string_and_array_lengths_are_clean_errors() {
    let _g = serial();
    for len in [u64::MAX, 1u64 << 35] {
        let b = synth(3, None, &[("k", Val::StrLen(len))], &[], 0);
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("EOF"), "文字列長 {len}: {e}");
        assert!(peak < 4 << 20, "文字列長 {len} で {peak} B 確保した");
    }

    for cnt in [u64::MAX, 1u64 << 35] {
        let b = synth(
            3,
            None,
            &[(
                "a",
                Val::ArrRawTy {
                    elem_ty: GT_U8,
                    count: cnt,
                },
            )],
            &[],
            0,
        );
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("EOF"), "配列長 {cnt}: {e}");
        assert!(peak < 4 << 20, "配列長 {cnt} で {peak} B 確保した");
    }
}

// ===========================================================================
// 5. 不正 UTF-8 キー / 値 (既存仕様: lossy 受理、パニックしない)
// ===========================================================================

#[test]
fn invalid_utf8_key_and_value_are_lossy_without_panic() {
    let _g = serial();
    // キー "k\xFF" と値 "\xFE\xFE" の両方が置換文字になる。
    // synth は &str キーしか受けないので手で組む。
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    u32b(&mut raw, 3);
    u64b(&mut raw, 0); // tensor_count
    u64b(&mut raw, 1); // kv_count
    raw_str(&mut raw, b"k\xFF");
    u32b(&mut raw, GT_STRING);
    raw_str(&mut raw, b"\xFE\xFE");

    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(&raw)));
    match r {
        Ok(Ok(h)) => {
            // lossy: 置換文字で引ける。
            assert!(
                h.get("k\u{FFFD}").is_some(),
                "不正 UTF-8 キーが lossy で引けない"
            );
        }
        Ok(Err(e)) => panic!("不正 UTF-8 で parse が Err になった (既存仕様は lossy): {e}"),
        Err(_) => panic!("不正 UTF-8 で parse がパニックした"),
    }
}

// ===========================================================================
// 6. 未知の KV 値型タグ / ネスト配列型タグ
// ===========================================================================

#[test]
fn unknown_value_type_tags_are_clean_errors() {
    let _g = serial();
    for ty in [99u32, u32::MAX] {
        let b = synth(3, None, &[("k", Val::RawTy(ty))], &[], 0);
        let e = parse_err(&b);
        assert!(e.contains("未知"), "値型タグ {ty}: {e}");
    }
}

#[test]
fn nested_array_type_tags_are_rejected() {
    let _g = serial();
    // 要素型に GT_ARRAY を宣言 (ネスト配列) — 要素数 0 でも先に拒否する。
    for count in [0u64, 1, u64::MAX] {
        let b = synth(
            3,
            None,
            &[(
                "a",
                Val::ArrRawTy {
                    elem_ty: GT_ARRAY,
                    count,
                },
            )],
            &[],
            0,
        );
        let e = parse_err(&b);
        assert!(
            e.contains("未知の配列要素型"),
            "ネスト配列 (count={count}): {e}"
        );
    }
    // 未知の要素型 id。
    let b = synth(
        3,
        None,
        &[(
            "a",
            Val::ArrRawTy {
                elem_ty: u32::MAX,
                count: 0,
            },
        )],
        &[],
        0,
    );
    let e = parse_err(&b);
    assert!(e.contains("未知の配列要素型"), "未知の要素型: {e}");
}

// ===========================================================================
// 7. テンソル n_dims / 次元積 / 未知の ggml_type
// ===========================================================================

#[test]
fn invalid_n_dims_are_clean_errors() {
    let _g = serial();
    for nd in [0u32, 5, 8, 9, u32::MAX] {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec::new("t.weight", &[2, 2, 2, 2], TY_F32, 0).with_n_dims(nd)],
            16,
        );
        let e = parse_err(&b);
        assert!(e.contains("n_dims"), "n_dims={nd}: {e}");
    }
}

#[test]
fn dimension_product_overflow_is_clean_error() {
    let _g = serial();
    let cases: &[(&str, &[u64], u32)] = &[
        ("u64max", &[u64::MAX], TY_F32),
        ("u64max_2", &[u64::MAX, 2], TY_F32),
        ("u64max_u64max", &[u64::MAX, u64::MAX], TY_F32),
        ("pow32", &[1 << 32, 1 << 32], TY_F32),
        ("pow40_q4", &[1 << 40, 1 << 40], TY_Q4_0),
        ("mixed", &[u64::MAX, 4, 4, 4], TY_Q4_0),
    ];
    for (tag, dims, ty) in cases {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec::new("huge.weight", dims, *ty, 0)],
            0,
        );
        let e = parse_err(&b);
        assert!(
            e.contains("次元") || e.contains("バイト数"),
            "{tag}: 桁溢れが Err にならない: {e}"
        );
    }
}

#[test]
fn unknown_ggml_type_is_clean_error() {
    let _g = serial();
    for ty in [999u32, u32::MAX] {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec::new("t.weight", &[32], ty, 0)],
            q4_bytes(32) as usize,
        );
        let e = parse_err(&b);
        assert!(e.contains("型"), "ggml_type={ty}: {e}");
    }
}

// ===========================================================================
// 8. tensor offset のファイル終端外 / 加算桁溢れ
// ===========================================================================

#[test]
fn out_of_range_and_overflowing_offsets_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("gguf_offsets_4089");

    // offset がファイル終端の彼方。
    let oob = synth(
        3,
        None,
        &[],
        &[TensorSpec::new("t.weight", &[32], TY_Q4_0, 4096)],
        q4_bytes(32) as usize,
    );
    // data_start + offset が u64 で溢れる。
    let overflow = synth(
        3,
        None,
        &[],
        &[TensorSpec::new("t.weight", &[32], TY_Q4_0, u64::MAX)],
        q4_bytes(32) as usize,
    );

    {
        let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e = open_err(&dir, "oob.gguf", &oob);
        assert!(e.contains("終端"), "終端外が Err にならない: {e}");
        let e = open_err(&dir, "overflow.gguf", &overflow);
        assert!(e.contains("桁溢れ"), "加算桁溢れが Err にならない: {e}");
    }

    // ゲート off (既定) でも、読み口は必ず Err でパニックしない。
    for (tag, bytes) in [("oob_off", oob), ("overflow_off", overflow)] {
        let p = dir.write(&format!("{tag}.gguf"), &bytes);
        let f = GgufFile::open(&p).expect("既定の open は通る");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (f.tensor_bytes("t.weight"), f.validate_layout())
        }));
        let (bytes_r, layout) = r.unwrap_or_else(|_| panic!("{tag}: 読み口がパニックした"));
        assert!(bytes_r.is_err(), "{tag}: tensor_bytes が Err でない");
        assert!(layout.is_err(), "{tag}: validate_layout が Err でない");
    }
}

// ===========================================================================
// 9. 重複キー (後勝ち・決定的) / 重複テンソル名 (Err)
// ===========================================================================

#[test]
fn duplicate_metadata_keys_are_deterministic_last_wins() {
    let _g = serial();
    // 既存仕様: メタデータキーの重複は後勝ち (task 3092)。パニックしないこと。
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, 0);
    u64b(&mut b, 3);
    for v in [1u64, 2, 3] {
        strb(&mut b, "dup");
        u32b(&mut b, GT_U64);
        u64b(&mut b, v);
    }
    let h = GgufHeader::parse(&b).expect("重複キーで parse が落ちた");
    assert_eq!(h.get("dup").and_then(|v| v.as_u64()), Some(3));
}

#[test]
fn duplicate_tensor_names_are_rejected() {
    let _g = serial();
    let b = synth(
        3,
        None,
        &[],
        &[
            TensorSpec::new("dup.weight", &[32], TY_Q4_0, 0),
            TensorSpec::new("dup.weight", &[32], TY_Q4_0, 32),
        ],
        64,
    );
    let e = parse_err(&b);
    assert!(e.contains("重複"), "重複名が Err にならない: {e}");
}

// ===========================================================================
// 10. 固定シードのバイト変異スイープ (200 ケース)
// ===========================================================================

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
fn seeded_mutation_sweep_200_cases_never_panics_or_ooms() {
    let _g = serial();
    let dir = TempDir::new("gguf_mutate_4089");
    let base = valid_gguf();
    let path = dir.path().join("mut.gguf");
    let mut rng = XorShift(0x4089_0000_dead_beef);
    let cases = 200usize;
    let started = std::time::Instant::now();

    let peak = measure_peak_growth(|| {
        for case in 0..cases {
            let mut buf = base.clone();
            let edits = 1 + rng.below(4);
            for _ in 0..edits {
                let i = rng.below(buf.len());
                buf[i] = rng.next() as u8;
            }
            if rng.below(4) == 0 {
                let cut = rng.below(buf.len() + 1);
                buf.truncate(cut);
            }

            // ヘッダ単体パーサ (パニックしないこと)。
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(&buf)))
            {
                Ok(Ok(_)) | Ok(Err(_)) => {}
                Err(_) => panic!("変異ケース {case}: GgufHeader::parse がパニックした"),
            }

            // ファイル経由 (mmap + 読み口) もパニックしないこと。
            std::fs::write(&path, &buf).expect("write mut");
            let gate_on = case % 2 == 0;
            let _env = if gate_on {
                Some(EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1"))
            } else {
                None
            };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&path))) {
                Ok(Ok(f)) => probe_read_paths(&f),
                Ok(Err(_)) => {}
                Err(_) => panic!("変異ケース {case}: GgufFile::open がパニックした"),
            }
        }
    });

    assert!(
        peak < 8 << 20,
        "変異スイープで {peak} B 確保した (OOM 相当)"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "変異スイープが 60 秒を超えた: {:?}",
        started.elapsed()
    );
}
