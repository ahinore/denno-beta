//! Task 3874: 壊れた GGUF / Safetensors ヘッダは常に `Err` で落ち、
//! パニック・整数桁溢れ・無制限の確保をしないことを固定する。
//!
//! 対象は公開 API (`denno_engine::gguf::{GgufFile, GgufHeader}` と
//! `denno_engine::load::WeightStore`) のみ。実モデルは使わず、テスト内で
//! 合成バイト列を組む。CPU のみ・ネットワークなし・決定的。
//!
//! ケース:
//! - 0〜32 バイトへの切り詰め (両形式) と全境界での切り詰め (GGUF)
//! - magic 不正 / 未対応バージョン
//! - u64::MAX 級の宣言 tensor/kv 件数
//! - 重なり / ファイル終端外 / 加算桁溢れの tensor offset
//! - テンソル名の重複 (GGUF は parse、Safetensors はヘッダ JSON)
//! - 不正 UTF-8 のキー・名前 (GGUF は lossy で受理、Safetensors は Err)
//! - 0 次元・桁溢れする次元積
//! - Safetensors のヘッダ長・壊れた JSON・offset/shape 不整合
//! - 固定シードのバイト変異ループ (両形式)
//!
//! テスト同士は `serial()` で直列化する (確保量の計測がプロセス全体で共有)。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufFile, GgufHeader};
use denno_engine::load::WeightStore;

const GT_U8: u32 = 0;
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

const TY_F32: u32 = 0;
const TY_Q4_0: u32 = 2;

const DEFAULT_ALIGN: usize = 32;

// ===== 確保量の監視 =====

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
        let p = std::env::temp_dir().join(format!("denno_3874_{tag}_{}_{n}", std::process::id()));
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

    fn model(&self, bytes: &[u8]) -> PathBuf {
        self.write("model.safetensors", bytes)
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

    fn raw(name: &[u8], dims: &[u64], ty: u32, offset: u64) -> Self {
        TensorSpec {
            name: name.to_vec(),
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

fn valid_gguf_data_start() -> usize {
    let mut p = 4 + 4 + 8 + 8;
    p += 8 + "general.architecture".len();
    p += 4 + 8 + "qwen3_5".len();
    p += 8 + "t.weight".len() + 4 + 8 + 4 + 8;
    (p + DEFAULT_ALIGN - 1) & !(DEFAULT_ALIGN - 1)
}

/// `open` を呼び、Err メッセージを返す。Ok やパニックは失敗。
fn gguf_open_err(dir: &TempDir, name: &str, bytes: &[u8]) -> String {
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
    let _ = f.moe_layout();
}

// ===== 合成 Safetensors =====

/// 8-byte LE ヘッダ長 + JSON ヘッダ + データ本体。
fn st_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    st_bytes_raw(header.as_bytes(), data)
}

fn st_bytes_raw(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header);
    out.extend_from_slice(data);
    out
}

fn st_bytes_with_len(declared_len: u64, header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&declared_len.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn st_f32_header(shape: &str, start: usize, end: usize) -> String {
    format!(
        r#"{{"w":{{"dtype":"F32","shape":[{}],"data_offsets":[{},{}]}}}}"#,
        shape, start, end
    )
}

fn valid_st() -> Vec<u8> {
    st_bytes(&st_f32_header("2", 0, 8), &f32_bytes(&[1.0, 2.0]))
}

/// `WeightStore::open` を呼び、Err メッセージを返す。Ok やパニックは失敗。
fn st_open_err(dir: &TempDir, tag: &str, bytes: &[u8]) -> String {
    dir.model(bytes);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        WeightStore::open(dir.path())
    })) {
        Ok(Ok(_)) => panic!("{tag}: 壊れた safetensors が開けてしまった"),
        Ok(Err(e)) => format!("{e:#}"),
        Err(_) => panic!("{tag}: open がパニックした"),
    }
}

fn st_open_ok_or_err(dir: &TempDir, bytes: &[u8]) -> bool {
    dir.model(bytes);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        WeightStore::open(dir.path())
    })) {
        Ok(Ok(ws)) => {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = ws.get_f32("w");
                let _ = ws.get_f32_opt("w");
            }));
            true
        }
        Ok(Err(_)) => false,
        Err(_) => panic!("open がパニックした"),
    }
}

// ===========================================================================
// 1. GGUF: 0〜32 バイトの切り詰め
// ===========================================================================

#[test]
fn gguf_prefixes_0_to_32_bytes_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("gguf_short");
    let full = valid_gguf();
    let peak = measure_peak_growth(|| {
        for len in 0..=32.min(full.len()) {
            let e = gguf_open_err(&dir, &format!("short_{len}.gguf"), &full[..len]);
            assert!(!e.is_empty(), "長さ {len}: 空のエラーメッセージ");
        }
    });
    assert!(peak < 4 << 20, "32 B 切り詰めの検査で {peak} B 確保した");
}

#[test]
fn gguf_truncation_at_every_length_never_panics() {
    let _g = serial();
    let dir = TempDir::new("gguf_trunc");
    let full = valid_gguf();
    let path = dir.path().join("trunc.gguf");

    // ヘッダ + テンソルデータの終端までは必ず Err (レイアウト検証 on)。
    let must_err = valid_gguf_data_start() + q4_bytes(32) as usize;
    {
        let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        for len in 0..must_err {
            std::fs::write(&path, &full[..len]).expect("write trunc");
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&path))) {
                Ok(Ok(_)) => panic!("長さ {len} の切り詰めが開けてしまった (境界 {must_err} 未満)"),
                Ok(Err(_)) => {}
                Err(_) => panic!("長さ {len} の切り詰めで open がパニックした"),
            }
        }
    }

    // 全長に満たない任意の長さでパニックしないこと。開けたら読み口も安全。
    for len in 0..full.len() {
        std::fs::write(&path, &full[..len]).expect("write trunc");
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&path))) {
            Ok(Ok(f)) => probe_read_paths(&f),
            Ok(Err(_)) => {}
            Err(_) => panic!("長さ {len} で open がパニックした"),
        }
    }
    std::fs::write(&path, &full).expect("write full");
    let f = GgufFile::open(&path).expect("正常な GGUF が開けない");
    probe_read_paths(&f);
}

// ===========================================================================
// 2. GGUF: magic / version
// ===========================================================================

#[test]
fn gguf_invalid_magic_and_versions_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("gguf_magic");

    for (tag, magic) in [
        ("ggml", b"GGML".as_slice()),
        ("ggu", b"GGU\0".as_slice()),
        ("zero", b"\0\0\0\0".as_slice()),
        ("text", b"#!/x".as_slice()),
    ] {
        let mut b = valid_gguf();
        b[..4].copy_from_slice(magic);
        let e = gguf_open_err(&dir, &format!("magic_{tag}.gguf"), &b);
        assert!(e.contains("magic"), "{tag}: magic を名指ししていない: {e}");
    }

    for v in [0u32, 1, 4, 5, 100, u32::MAX] {
        let b = synth(
            v,
            None,
            &[],
            &[TensorSpec::new("t.weight", &[32], TY_Q4_0, 0)],
            q4_bytes(32) as usize,
        );
        let e = gguf_open_err(&dir, &format!("v{v}.gguf"), &b);
        assert!(e.contains("未対応"), "v{v}: 未対応バージョンが通った: {e}");
    }
}

// ===========================================================================
// 3. GGUF: u64::MAX 級の宣言件数
// ===========================================================================

#[test]
fn gguf_huge_declared_counts_are_rejected_without_allocation() {
    let _g = serial();
    let dir = TempDir::new("gguf_counts");

    for cnt in [u64::MAX, u64::MAX - 1, 1u64 << 40, 1u64 << 62] {
        let mut b = valid_gguf();
        b[8..16].copy_from_slice(&cnt.to_le_bytes()); // tensor_count
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = gguf_open_err(&dir, "tcount.gguf", &b);
        });
        assert!(e.contains("tensor_count"), "tensor_count={cnt}: {e}");
        assert!(peak < 4 << 20, "tensor_count={cnt} で {peak} B 確保した");

        let mut b2 = valid_gguf();
        b2[16..24].copy_from_slice(&cnt.to_le_bytes()); // kv_count
        let mut e2 = String::new();
        let peak2 = measure_peak_growth(|| {
            e2 = gguf_open_err(&dir, "kvcount.gguf", &b2);
        });
        assert!(e2.contains("kv_count"), "kv_count={cnt}: {e2}");
        assert!(peak2 < 4 << 20, "kv_count={cnt} で {peak2} B 確保した");
    }
}

// ===========================================================================
// 3b. GGUF: 壊れたメタデータ値 / 次元数
// ===========================================================================

#[test]
fn gguf_malformed_metadata_values_are_clean_errors_without_allocation() {
    let _g = serial();
    let dir = TempDir::new("gguf_meta");

    let cases: [(&str, Val); 3] = [
        ("strlen_max", Val::StrLen(u64::MAX)),
        ("strlen_huge", Val::StrLen(1 << 40)),
        (
            "arr_u8_max",
            Val::ArrRawTy {
                elem_ty: GT_U8,
                count: u64::MAX,
            },
        ),
    ];
    for (tag, val) in cases {
        let b = synth(3, None, &[("k", val)], &[], 0);
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = gguf_open_err(&dir, &format!("{tag}.gguf"), &b);
        });
        assert!(e.contains("EOF"), "{tag}: EOF エラーでない: {e}");
        assert!(peak < 4 << 20, "{tag}: {peak} B 確保した");
    }

    // 宣言数だけ大きく要素型が u32 の配列 (要素 4 B を読もうとして EOF)。
    let b = synth(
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
    let e = gguf_open_err(&dir, "arr_u32.gguf", &b);
    assert!(e.contains("EOF"), "配列長 2^40 のエラー: {e}");

    // n_dims が 0 / 4 超は仕様違反。
    for nd in [0u32, 5, 100, u32::MAX] {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec::new("t.weight", &[2, 2, 2, 2, 2], TY_F32, 0).with_n_dims(nd)],
            16,
        );
        let e = gguf_open_err(&dir, &format!("nd{nd}.gguf"), &b);
        assert!(e.contains("n_dims"), "n_dims={nd} のエラー: {e}");
    }

    // 生バイト名 (非 UTF-8) のテンソルは lossy で受理される (6 節と同じ規則)。
    let b = synth(
        3,
        None,
        &[],
        &[TensorSpec::raw(b"r\xFF.weight", &[1], TY_F32, 0)],
        4,
    );
    let p = dir.write("rawname.gguf", &b);
    let f = GgufFile::open(&p).expect("非 UTF-8 のテンソル名は lossy で受理");
    assert!(f.tensor("r\u{FFFD}.weight").is_some());

    // 正常な U32 値は引き続き受理される (誤検出しない)。
    let ok = synth(
        3,
        None,
        &[
            ("general.architecture", Val::Str("qwen3_5")),
            ("x", Val::U32(7)),
        ],
        &[],
        0,
    );
    let p = dir.write("ok_u32.gguf", &ok);
    let f = GgufFile::open(&p).expect("U32 メタデータで open が落ちた");
    assert_eq!(f.get("x").and_then(|v| v.as_u64()), Some(7));
}

// ===========================================================================
// 4. GGUF: offset の重なり / 終端外 / 加算桁溢れ
// ===========================================================================

#[test]
fn gguf_overlapping_and_out_of_range_offsets_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("gguf_offsets");

    // 18 B のテンソルを 16 B 間隔で置く = 重なり。
    let overlap = synth(
        3,
        None,
        &[],
        &[
            TensorSpec::new("a.weight", &[32], TY_Q4_0, 0),
            TensorSpec::new("b.weight", &[32], TY_Q4_0, 16),
        ],
        64,
    );
    // offset がファイル終端の彼方。
    let oob = synth(
        3,
        None,
        &[],
        &[TensorSpec::new("t.weight", &[32], TY_Q4_0, 4096)],
        18,
    );
    // data_start + offset が u64 で溢れる。
    let overflow = synth(
        3,
        None,
        &[],
        &[TensorSpec::new("t.weight", &[32], TY_Q4_0, u64::MAX)],
        18,
    );

    {
        let _env = EnvGuard::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e = gguf_open_err(&dir, "overlap.gguf", &overlap);
        assert!(e.contains("重な"), "重なりが Err にならない: {e}");
        let e = gguf_open_err(&dir, "oob.gguf", &oob);
        assert!(e.contains("終端"), "終端外が Err にならない: {e}");
        let e = gguf_open_err(&dir, "overflow.gguf", &overflow);
        assert!(e.contains("桁溢れ"), "加算桁溢れが Err にならない: {e}");
    }

    // ゲート off (既定) でも、読む口は必ず Err でパニックしない。
    for (tag, bytes) in [("overlap", overlap), ("oob", oob), ("overflow", overflow)] {
        let p = dir.write(&format!("{tag}_off.gguf"), &bytes);
        let f = GgufFile::open(&p).expect("既定の open は通る");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (
                f.tensor_bytes("a.weight")
                    .or_else(|_| f.tensor_bytes("b.weight")),
                f.tensor_bytes("t.weight"),
                f.validate_layout(),
            )
        }));
        let (_, _, layout) = r.unwrap_or_else(|_| panic!("{tag}: 読み口がパニックした"));
        assert!(layout.is_err(), "{tag}: validate_layout が Err でない");
    }
}

// ===========================================================================
// 5. GGUF: テンソル名の重複
// ===========================================================================

#[test]
fn gguf_duplicate_tensor_names_are_rejected() {
    let _g = serial();
    let dir = TempDir::new("gguf_dup");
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
    let e = gguf_open_err(&dir, "dup.gguf", &b);
    assert!(e.contains("重複"), "重複名が Err にならない: {e}");

    // ヘッダ単体の parse でも同じ規則。
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(&b)));
    let e = match r {
        Ok(Ok(_)) => panic!("重複名が parse で通った"),
        Ok(Err(e)) => e.0,
        Err(_) => panic!("parse がパニックした"),
    };
    assert!(e.contains("重複"), "parse の重複エラー: {e}");
}

// ===========================================================================
// 6. GGUF: 不正 UTF-8 (既存仕様: lossy で受理、パニックしない)
// ===========================================================================

#[test]
fn gguf_invalid_utf8_keys_and_names_are_lossy_without_panic() {
    let _g = serial();
    let dir = TempDir::new("gguf_utf8");
    // キー "k\xFF" とテンソル名 "t\xFE.weight"。どちらも置換文字になる。
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, 1); // tensor_count
    u64b(&mut b, 1); // kv_count
    raw_str(&mut b, b"k\xFF");
    u32b(&mut b, GT_U32);
    u32b(&mut b, 7);
    raw_str(&mut b, b"t\xFE.weight");
    u32b(&mut b, 1);
    u64b(&mut b, 32);
    u32b(&mut b, TY_Q4_0);
    u64b(&mut b, 0);
    while b.len() % DEFAULT_ALIGN != 0 {
        b.push(0);
    }
    b.resize(b.len() + q4_bytes(32) as usize, 0);

    let p = dir.write("utf8.gguf", &b);
    let f = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufFile::open(&p))) {
        Ok(Ok(f)) => f,
        Ok(Err(e)) => panic!("不正 UTF-8 で open が Err になった (既存仕様は lossy): {e}"),
        Err(_) => panic!("不正 UTF-8 で open がパニックした"),
    };
    assert_eq!(f.get("k\u{FFFD}").and_then(|v| v.as_u64()), Some(7));
    assert!(f.tensor("t\u{FFFD}.weight").is_some());
    probe_read_paths(&f);
}

// ===========================================================================
// 7. GGUF: 0 次元 / 桁溢れする次元積
// ===========================================================================

#[test]
fn gguf_zero_dimension_is_accepted_but_read_paths_return_err() {
    let _g = serial();
    let dir = TempDir::new("gguf_zero");

    // parse は 0 次元を 1 要素へ丸めて受理する (task 1979 の互換)。
    // ただし要素数 0 のままデ量子化へ渡すと panic していた (task 3874 で修正)。
    for (tag, dims, ty, nbytes) in [
        ("f32", vec![0u64], TY_F32, 4usize),
        ("q4", vec![0u64], TY_Q4_0, 18),
        ("mixed", vec![4, 0, 3], TY_F32, 4),
    ] {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec::new("z.weight", &dims, ty, 0)],
            nbytes,
        );
        let p = dir.write(&format!("zero_{tag}.gguf"), &b);
        let f = GgufFile::open(&p).expect("0 次元は parse では受理される");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f.dequant_tensor("z.weight")
        }));
        match r {
            Ok(Ok(v)) => panic!("{tag}: 0 次元のデ量子化が Ok({} 要素) になった", v.len()),
            Ok(Err(_)) => {}
            Err(_) => panic!("{tag}: 0 次元のデ量子化がパニックした"),
        }
        // 範囲・レイアウトは正常なので、そちらは Ok のまま。
        assert!(f.validate_layout().is_ok(), "{tag}: レイアウトが Err");
    }
}

#[test]
fn gguf_extreme_dimension_products_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("gguf_dims");
    let cases: [(&str, &[u64], u32); 6] = [
        ("u64max", &[u64::MAX], TY_F32),
        ("u64max_2", &[u64::MAX, 2], TY_F32),
        ("u64max_u64max", &[u64::MAX, u64::MAX], TY_F32),
        ("pow32", &[1 << 32, 1 << 32], TY_F32),
        ("pow40", &[1 << 40, 1 << 40], TY_Q4_0),
        ("mixed", &[u64::MAX, 4, 4, 4], TY_Q4_0),
    ];
    for (tag, dims, ty) in cases {
        let b = synth(
            3,
            None,
            &[],
            &[TensorSpec::new("huge.weight", dims, ty, 0)],
            0,
        );
        let e = gguf_open_err(&dir, &format!("dims_{tag}.gguf"), &b);
        assert!(
            e.contains("次元") || e.contains("バイト数"),
            "{tag}: 桁溢れが Err にならない: {e}"
        );
    }
}

// ===========================================================================
// 8. Safetensors: 0〜32 バイトの切り詰め
// ===========================================================================

#[test]
fn safetensors_prefixes_0_to_32_bytes_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("st_short");
    let full = valid_st();
    let peak = measure_peak_growth(|| {
        for len in 0..=32.min(full.len()) {
            let e = st_open_err(&dir, &format!("short_{len}"), &full[..len]);
            assert!(!e.is_empty(), "長さ {len}: 空のエラーメッセージ");
        }
    });
    assert!(peak < 4 << 20, "32 B 切り詰めの検査で {peak} B 確保した");
}

#[test]
fn safetensors_truncation_at_every_length_never_panics() {
    let _g = serial();
    let dir = TempDir::new("st_trunc");
    let full = valid_st();
    for len in 0..full.len() {
        // ヘッダの JSON は長さ 32 B より大きいので、データ部を含め全長未満は Err。
        let e = st_open_err(&dir, &format!("trunc_{len}"), &full[..len]);
        assert!(!e.is_empty(), "長さ {len}: 空のエラーメッセージ");
    }
    assert!(
        st_open_ok_or_err(&dir, &full),
        "正常な safetensors が開けない"
    );
}

// ===========================================================================
// 9. Safetensors: ヘッダ長 / 壊れた JSON
// ===========================================================================

#[test]
fn safetensors_bad_header_lengths_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("st_len");
    let body = st_f32_header("2", 0, 8);
    for (tag, declared) in [
        ("u64max", u64::MAX),
        ("usizemax", usize::MAX as u64),
        ("pow40", 1u64 << 40),
        ("over_cap", 100_000_001),
        ("one_over_file", (body.len() + 1) as u64),
        ("zero", 0u64),
    ] {
        let b = st_bytes_with_len(declared, &body, &f32_bytes(&[1.0, 2.0]));
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = st_open_err(&dir, tag, &b);
        });
        assert!(!e.is_empty(), "{tag}: 空のエラー");
        assert!(
            peak < 8 << 20,
            "{tag}: ヘッダ長 {declared} で {peak} B 確保した"
        );
    }
}

#[test]
fn safetensors_malformed_json_headers_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("st_json");
    let bad_headers: &[(&str, &str)] = &[
        ("empty", ""),
        ("brace", "{"),
        ("null", "null"),
        ("array", "[]"),
        ("empty_obj", "{}"),
        ("tensor_no_fields", r#"{"w":{}}"#),
        (
            "unknown_dtype",
            r#"{"w":{"dtype":"NOPE","shape":[1],"data_offsets":[0,1]}}"#,
        ),
        ("no_shape", r#"{"w":{"dtype":"F32","data_offsets":[0,4]}}"#),
        ("no_offsets", r#"{"w":{"dtype":"F32","shape":[1]}}"#),
        (
            "negative_offset",
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[-1,3]}}"#,
        ),
        (
            "string_shape",
            r#"{"w":{"dtype":"F32","shape":["1"],"data_offsets":[0,4]}}"#,
        ),
        (
            "shape_overflow",
            r#"{"w":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,4]}}"#,
        ),
    ];
    for (tag, hdr) in bad_headers {
        let b = st_bytes(hdr, &f32_bytes(&[1.0]));
        let e = st_open_err(&dir, tag, &b);
        assert!(!e.is_empty(), "{tag}: 空のエラー");
    }
}

#[test]
fn safetensors_bad_offsets_and_shapes_are_clean_errors() {
    let _g = serial();
    let dir = TempDir::new("st_offsets");
    let data = f32_bytes(&[1.0, 2.0]);

    let cases: &[(&str, String)] = &[
        // start > end
        ("start_gt_end", st_f32_header("2", 8, 0)),
        // データ部の外
        ("past_data", st_f32_header("2", 0, 16)),
        // shape とバイト長の不一致
        ("shape_mismatch", st_f32_header("3", 0, 8)),
        // 先頭が 0 でない (隙間)
        ("gap", st_f32_header("2", 4, 12)),
        // 0 バイト宣言で shape が 1 要素
        ("zero_len", st_f32_header("1", 0, 0)),
    ];
    for (tag, hdr) in cases {
        let b = st_bytes(hdr, &data);
        let e = st_open_err(&dir, tag, &b);
        assert!(!e.is_empty(), "{tag}: 空のエラー");
    }
}

// ===========================================================================
// 10. Safetensors: テンソル名の重複 / 不正 UTF-8 ヘッダ
// ===========================================================================

#[test]
fn safetensors_duplicate_tensor_names_are_rejected() {
    let _g = serial();
    let dir = TempDir::new("st_dup");
    // serde_json は重複キーを後勝ちで畳むため、素の deserialize では検出できない。
    // ヘッダのトップレベル重複は破損として拒否する (task 3874)。
    let hdr = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let b = st_bytes(hdr, &f32_bytes(&[1.0, 2.0]));
    let e = st_open_err(&dir, "dup", &b);
    assert!(e.contains("重複"), "重複名が Err にならない: {e}");

    // __metadata__ は重複してもテンソル名ではないので、通常の JSON として扱う
    // (serde_json の後勝ち)。少なくともパニックしないこと。
    let hdr_meta = r#"{"__metadata__":{"a":"1"},"__metadata__":{"b":"2"},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let b_meta = st_bytes(hdr_meta, &f32_bytes(&[1.0, 2.0]));
    let _ = st_open_ok_or_err(&dir, &b_meta);
}

#[test]
fn safetensors_invalid_utf8_header_is_clean_error() {
    let _g = serial();
    let dir = TempDir::new("st_utf8");
    let mut hdr =
        b"{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"k\":\"".to_vec();
    hdr.push(0xFF);
    hdr.extend_from_slice(b"\"}");
    let b = st_bytes_raw(&hdr, &f32_bytes(&[1.0]));
    let e = st_open_err(&dir, "utf8", &b);
    assert!(!e.is_empty(), "空のエラー");
}

// ===========================================================================
// 11. 固定シードのバイト変異ループ (両形式)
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
fn seeded_gguf_mutation_loop_never_panics() {
    let _g = serial();
    let dir = TempDir::new("gguf_mutate");
    let base = valid_gguf();
    let path = dir.path().join("mut.gguf");
    let mut rng = XorShift(0x3874_0000_aaaa_5555);
    let cases = 1500usize;
    let started = std::time::Instant::now();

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
            Err(_) => panic!("変異ケース {case} で open がパニックした"),
        }
    }

    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "GGUF 変異ループが 60 秒を超えた: {:?}",
        started.elapsed()
    );
}

#[test]
fn seeded_safetensors_mutation_loop_never_panics() {
    let _g = serial();
    let dir = TempDir::new("st_mutate");
    let base = valid_st();
    let mut rng = XorShift(0x3874_0000_bbbb_6666);
    let cases = 1500usize;
    let started = std::time::Instant::now();
    // ヘッダ長プレフィックスの直後から JSON ヘッダ末尾までを主に壊す。
    let json_start = 8usize;
    let json_end = base.len() - 8;

    for _case in 0..cases {
        let mut buf = base.clone();
        let edits = 1 + rng.below(4);
        for _ in 0..edits {
            let i = json_start + rng.below(json_end - json_start);
            buf[i] = rng.next() as u8;
        }
        if rng.below(5) == 0 {
            let cut = rng.below(buf.len() + 1);
            buf.truncate(cut);
        }
        let _ = st_open_ok_or_err(&dir, &buf);
    }

    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "Safetensors 変異ループが 60 秒を超えた: {:?}",
        started.elapsed()
    );
}
