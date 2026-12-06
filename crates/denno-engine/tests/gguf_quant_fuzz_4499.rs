//! Task 4499: GGUF パーサ + 量子化ブロックデ量子化の破損/桁溢れ fuzz 境界テスト。
//!
//! 目的: 信頼できない・壊れた `.gguf` (magic/version 不正、`u64::MAX` 級の件数、
//! 桁溢れする文字列長・次元積、ファイル外/重複 offset、未知の `ggml_type`、
//! 途中で切れた量子化テンソル) と、破損した量子化ブロック (f16 の NaN/Inf/
//! 非正規スケール、全 0x00 / 全 0xFF、短い・整列しないバイト列) が、
//! OOM abort・パニック・範囲外読みを起こさず、必ず `Err(...)` か安全な値で
//! 落ちることを固定する。
//!
//! 対象は公開 API のみ:
//! - `denno_engine::gguf::{GgufHeader, GgufFile}`
//! - `denno_engine::kquant::{GgmlType, dequant_supported, dequant_row,
//!   dequant_row_checked, row_bytes_checked}`
//!
//! 実モデル・外部コード・ネットワークは使わず、テスト内で合成バイト列を組む。
//! CPU のみ・固定シードで決定的。テスト同士は `serial()` で直列化する
//! (確保量の計測がプロセス全体で共有されるため)。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufFile, GgufHeader};
use denno_engine::kquant::{
    dequant_row, dequant_row_checked, dequant_supported, row_bytes_checked, GgmlType,
};

const GT_U8: u32 = 0;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

const TY_F32: u32 = 0;
const TY_Q8_0: u32 = 8;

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
        let p = std::env::temp_dir().join(format!("denno_4499_{tag}_{}_{n}", std::process::id()));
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

/// Q8_0 の nbytes (32 要素あたり 34 B)。
fn q8_bytes(ne: u64) -> u64 {
    (ne / 32) * 34
}

/// 正常な最小 GGUF (1 テンソル、Q8_0 32 要素、データ 34 B)。
fn valid_gguf() -> Vec<u8> {
    synth(
        3,
        None,
        &[("general.architecture", Val::Str("qwen3_5"))],
        &[TensorSpec::new("t.weight", &[32], TY_Q8_0, 0)],
        q8_bytes(32) as usize,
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

/// dequant_supported な全型を列挙する (id → GgmlType)。
fn all_dequant_types() -> Vec<GgmlType> {
    let ids = [
        0u32, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 34, 39,
        42,
    ];
    let mut out = Vec::new();
    for id in ids {
        let ty = GgmlType::from_id(id).unwrap_or_else(|| panic!("型 id {id} が未登録"));
        assert!(
            dequant_supported(ty),
            "{} が dequant_supported でない",
            ty.name()
        );
        out.push(ty);
    }
    out
}

// ===========================================================================
// 0. 正常な最小 GGUF は誤検出せず、デ量子化まで通る (回帰の基準)
// ===========================================================================

#[test]
fn minimal_valid_gguf_parses_and_dequantizes() {
    let _g = serial();
    let b = valid_gguf();
    let h = GgufHeader::parse(&b).expect("正常なヘッダが parse で落ちた");
    assert_eq!(
        h.get("general.architecture").and_then(|v| v.as_str()),
        Some("qwen3_5")
    );
    assert!(h.tensor("t.weight").is_some());

    let dir = TempDir::new("minimal_valid");
    let p = dir.write("ok.gguf", &b);
    let f = GgufFile::open(&p).expect("正常な GGUF が開けない");
    let bytes = f.tensor_bytes("t.weight").expect("tensor_bytes");
    assert_eq!(bytes.len(), q8_bytes(32) as usize);
    let dq = f.dequant_tensor("t.weight").expect("dequant_tensor");
    assert_eq!(dq.len(), 32);
    assert!(
        dq.iter().all(|x| x.is_finite()),
        "ゼロ scale の Q8_0 が非有限値になった"
    );
}

// ===========================================================================
// 1. 空ファイル / 1..=23 バイト切り詰めヘッダ
// ===========================================================================

#[test]
fn empty_and_truncated_headers_1_to_23_are_clean_errors() {
    let _g = serial();
    let full = valid_gguf();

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

    let dir = TempDir::new("empty_open");
    let p = dir.write("empty.gguf", &[]);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p))) {
        Ok(Ok(_)) => panic!("空ファイルが開けてしまった"),
        Ok(Err(_)) => {}
        Err(_) => panic!("空ファイルの open がパニックした"),
    }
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
            &[TensorSpec::new("t.weight", &[32], TY_Q8_0, 0)],
            q8_bytes(32) as usize,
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
        let peak = measure_peak_growth(|| e = parse_err(&b));
        assert!(e.contains("tensor_count"), "tensor_count={cnt}: {e}");
        assert!(
            peak < 4 << 20,
            "tensor_count={cnt} の拒否で {peak} B 確保した"
        );

        let mut b2 = valid_gguf();
        b2[16..24].copy_from_slice(&cnt.to_le_bytes()); // kv_count
        let mut e2 = String::new();
        let peak2 = measure_peak_growth(|| e2 = parse_err(&b2));
        assert!(e2.contains("kv_count"), "kv_count={cnt}: {e2}");
        assert!(
            peak2 < 4 << 20,
            "kv_count={cnt} の拒否で {peak2} B 確保した"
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
        let peak = measure_peak_growth(|| e = parse_err(&b));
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
        let peak = measure_peak_growth(|| e = parse_err(&b));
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
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    u32b(&mut raw, 3);
    u64b(&mut raw, 0); // tensor_count
    u64b(&mut raw, 1); // kv_count
    raw_str(&mut raw, b"k\xFF");
    u32b(&mut raw, GT_STRING);
    raw_str(&mut raw, b"\xFE\xFE");

    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(&raw))) {
        Ok(Ok(h)) => {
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
        ("pow40_q8", &[1 << 40, 1 << 40], TY_Q8_0),
        ("mixed", &[u64::MAX, 4, 4, 4], TY_Q8_0),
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
    for ty in [999u32, u32::MAX, 4, 5, 15] {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec::new("t.weight", &[32], ty, 0)],
            q8_bytes(32) as usize,
        );
        let e = parse_err(&b);
        assert!(e.contains("型"), "ggml_type={ty}: {e}");
    }
}

// ===========================================================================
// 8. tensor offset のファイル終端外 / 加算桁溢れ / データ切り詰め
// ===========================================================================

#[test]
fn out_of_range_and_overflowing_offsets_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("gguf_offsets_4499");

    let oob = synth(
        3,
        None,
        &[],
        &[TensorSpec::new("t.weight", &[32], TY_Q8_0, 4096)],
        q8_bytes(32) as usize,
    );
    let overflow = synth(
        3,
        None,
        &[],
        &[TensorSpec::new("t.weight", &[32], TY_Q8_0, u64::MAX)],
        q8_bytes(32) as usize,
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
            (
                f.tensor_bytes("t.weight"),
                f.validate_layout(),
                f.dequant_tensor("t.weight"),
            )
        }));
        let (bytes_r, layout, dq) = r.unwrap_or_else(|_| panic!("{tag}: 読み口がパニックした"));
        assert!(bytes_r.is_err(), "{tag}: tensor_bytes が Err でない");
        assert!(layout.is_err(), "{tag}: validate_layout が Err でない");
        assert!(dq.is_err(), "{tag}: dequant_tensor が Err でない");
    }
}

#[test]
fn truncated_quantized_payload_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("gguf_trunc_payload_4499");
    // 32 要素の Q8_0 は 34 B 必要だが、データ部を 10 B しか書かない。
    let b = synth(
        3,
        None,
        &[],
        &[TensorSpec::new("t.weight", &[32], TY_Q8_0, 0)],
        10,
    );
    let p = dir.write("trunc.gguf", &b);
    let f = GgufFile::open(&p).expect("ヘッダは通る (遅延エラー)");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (
            f.tensor_bytes("t.weight"),
            f.dequant_tensor("t.weight"),
            f.validate_layout(),
        )
    }));
    let (bytes_r, dq, layout) = r.unwrap_or_else(|_| panic!("切り詰めペイロードでパニックした"));
    assert!(bytes_r.is_err(), "tensor_bytes が切り詰めを Err にしない");
    assert!(dq.is_err(), "dequant_tensor が切り詰めを Err にしない");
    assert!(layout.is_err(), "validate_layout が切り詰めを Err にしない");
}

#[test]
fn overlapping_tensor_payloads_are_rejected() {
    let _g = serial();
    let dir = TempDir::new("gguf_overlap_4499");
    // 2 本の Q8_0 (各 34 B) を offset 0 と 32 に置く (32..34 が重なる)。
    let b = synth(
        3,
        None,
        &[],
        &[
            TensorSpec::new("a.weight", &[32], TY_Q8_0, 0),
            TensorSpec::new("b.weight", &[32], TY_Q8_0, 32),
        ],
        66,
    );
    let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
    let e = open_err(&dir, "overlap.gguf", &b);
    assert!(
        e.contains("重な") || e.contains("offset") || e.contains("範囲"),
        "重複ペイロードが Err にならない: {e}"
    );
}

// ===========================================================================
// 9. 重複キー (後勝ち・決定的) / 重複テンソル名 (Err)
// ===========================================================================

#[test]
fn duplicate_metadata_keys_are_deterministic_last_wins() {
    let _g = serial();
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
            TensorSpec::new("dup.weight", &[32], TY_Q8_0, 0),
            TensorSpec::new("dup.weight", &[32], TY_Q8_0, 32),
        ],
        68,
    );
    let e = parse_err(&b);
    assert!(e.contains("重複"), "重複名が Err にならない: {e}");
}

// ===========================================================================
// 10. 量子化ブロック: 全 0x00 / 全 0xFF はパニックせず安全な値
// ===========================================================================

#[test]
fn all_zero_and_all_ff_blocks_are_safe_for_every_type() {
    let _g = serial();
    for ty in all_dequant_types() {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        assert!(ts > 0, "{}: type_size=0", ty.name());
        for fill in [0x00u8, 0xFFu8] {
            let blocks = vec![fill; ts];
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dequant_row_checked(ty, &blocks, bs)
            }));
            let out = match r {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => panic!("{} fill=0x{fill:02x}: 正常長ブロックが Err: {e}", ty.name()),
                Err(_) => panic!("{} fill=0x{fill:02x}: デ量子化がパニックした", ty.name()),
            };
            assert_eq!(out.len(), bs, "{} fill=0x{fill:02x}: 出力長", ty.name());
            // 全 0x00 はスケール 0 → 全て 0 (NaN を生まない)。
            if fill == 0x00 {
                assert!(
                    out.iter().all(|x| *x == 0.0),
                    "{}: 全 0 ブロックが 0 でない",
                    ty.name()
                );
            }
            // 全 0xFF は NaN/Inf スケールになり得るが、値は有限か ±Inf/NaN で
            // あってよく、パニックや範囲外参照は起きない (ここまで来れば十分)。
            let _ = out;
        }
    }
}

// ===========================================================================
// 11. f16 スケールの NaN / Inf / 非正規 (subnormal)
// ===========================================================================

#[test]
fn f16_nan_inf_subnormal_scales_do_not_panic() {
    let _g = serial();
    // (型, ブロック先頭からの f16 スケール offset)
    let cases: &[(GgmlType, usize)] = &[
        (GgmlType::F16, 0),
        (GgmlType::Q2_0, 0),
        (GgmlType::Q4_0, 0),
        (GgmlType::Q4_1, 0),
        (GgmlType::Q5_0, 0),
        (GgmlType::Q5_1, 0),
        (GgmlType::Q8_0, 0),
        (GgmlType::Q4K, 0),
        (GgmlType::Q6K, 208),
        (GgmlType::IQ2Xxs, 0),
        (GgmlType::IQ2Xs, 0),
        (GgmlType::IQ2S, 0),
        (GgmlType::IQ3Xxs, 0),
        (GgmlType::IQ1S, 0),
        (GgmlType::IQ4Nl, 0),
        (GgmlType::IQ4Xs, 0),
    ];
    // f16 ビット: NaN / +Inf / -Inf / 最小非正規 / 最大非正規。
    let scales: [u16; 5] = [0x7E00, 0x7C00, 0xFC00, 0x0001, 0x03FF];
    for (ty, off) in cases {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        assert!(
            *off + 2 <= ts,
            "{}: スケール offset がブロック外",
            ty.name()
        );
        for &bits in &scales {
            let mut blocks = vec![0x00u8; ts];
            blocks[*off..*off + 2].copy_from_slice(&bits.to_le_bytes());
            // データ部にも非ゼロを入れておく (全 0 の縮退を避ける)。
            for (i, b) in blocks.iter_mut().enumerate() {
                if i < *off || i >= *off + 2 {
                    *b = (i as u8).wrapping_mul(37).wrapping_add(11);
                }
            }
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dequant_row_checked(*ty, &blocks, bs)
            }));
            match r {
                Ok(Ok(v)) => assert_eq!(v.len(), bs, "{} bits=0x{bits:04x}: 出力長", ty.name()),
                Ok(Err(e)) => panic!("{} bits=0x{bits:04x}: 正常長が Err: {e}", ty.name()),
                Err(_) => panic!("{} bits=0x{bits:04x}: デ量子化がパニックした", ty.name()),
            }
        }
    }
}

// ===========================================================================
// 12. 短い / 整列しないブロック列は clean Err (dequant_row_checked)
// ===========================================================================

#[test]
fn short_and_misaligned_slices_are_clean_errors() {
    let _g = serial();
    for ty in all_dequant_types() {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        // 1 バイト短い。
        let short = vec![0u8; ts - 1];
        let e = dequant_row_checked(ty, &short, bs)
            .err()
            .unwrap_or_else(|| panic!("{}: 短いブロックが Err でない", ty.name()));
        assert!(
            e.contains("バイト数"),
            "{}: 短いブロックのエラー: {e}",
            ty.name()
        );

        // 1 バイト長い。
        let long = vec![0u8; ts + 1];
        assert!(
            dequant_row_checked(ty, &long, bs).is_err(),
            "{}: 長いブロックが Err でない",
            ty.name()
        );

        // n がブロック長の倍数でない。
        if bs > 1 {
            let blocks = vec![0u8; ts];
            let e = dequant_row_checked(ty, &blocks, bs - 1)
                .err()
                .unwrap_or_else(|| panic!("{}: 非倍数 n が Err でない", ty.name()));
            assert!(e.contains("倍数"), "{}: 非倍数 n のエラー: {e}", ty.name());
        }

        // n=0 + 空 blocks は Ok(空)。
        let empty = dequant_row_checked(ty, &[], 0).expect("n=0 が Err になった");
        assert!(empty.is_empty(), "{}: n=0 の出力が空でない", ty.name());
    }
}

#[test]
fn row_bytes_checked_overflow_is_none() {
    let _g = serial();
    for ty in all_dequant_types() {
        let bs = ty.blck_size();
        // 非倍数は None。
        if bs > 1 {
            assert_eq!(row_bytes_checked(ty, bs - 1), None, "{}: 非倍数", ty.name());
        }
        // 正しい倍数は Some(ts)。
        assert_eq!(
            row_bytes_checked(ty, bs),
            Some(ty.type_size()),
            "{}: bs",
            ty.name()
        );
        // 巨大な倍数: 期待バイト数が usize を溢れる型だけ None、それ以外は Some。
        // (ts < bs の型は n/bs*ts が usize に収まるため None にならない。)
        let n = (usize::MAX / bs) * bs;
        let expected = (n / bs).checked_mul(ty.type_size());
        assert_eq!(
            row_bytes_checked(ty, n),
            expected,
            "{}: 巨大 n の結果が式と違う",
            ty.name()
        );
    }
}

#[test]
fn checked_and_unchecked_dequant_agree_on_valid_blocks() {
    let _g = serial();
    let mut state = 0x4499_1234_5678_9abc_u64;
    for ty in all_dequant_types() {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for case in 0..4 {
            let mut blocks = vec![0u8; ts];
            for b in blocks.iter_mut() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *b = state as u8;
            }
            let a = dequant_row_checked(ty, &blocks, bs).expect("正常長が Err");
            let b = dequant_row(ty, &blocks, bs);
            assert_eq!(a.len(), b.len(), "{} case {case}: 長さ不一致", ty.name());
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{} case {case} idx {i}: checked と unchecked が不一致",
                    ty.name()
                );
            }
        }
    }
}

// ===========================================================================
// 13. 固定シードのバイト変異スイープ (>= 200 ケース、パニック・OOM ゼロ)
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
    let dir = TempDir::new("gguf_mutate_4499");
    let base = valid_gguf();
    let path = dir.path().join("mut.gguf");
    let mut rng = XorShift(0x4499_0000_dead_beef);
    let cases = 240usize; // >= 200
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

            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(&buf)))
            {
                Ok(Ok(_)) | Ok(Err(_)) => {}
                Err(_) => panic!("変異ケース {case}: GgufHeader::parse がパニックした"),
            }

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
        started.elapsed() < std::time::Duration::from_secs(120),
        "変異スイープが 120 秒を超えた: {:?}",
        started.elapsed()
    );
}
