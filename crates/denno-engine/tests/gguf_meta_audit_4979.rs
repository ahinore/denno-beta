//! Task 4979: GGUF メタデータ / テンソル整列 / 量子化型 / モデル config 境界の
//! 敵対的 CPU 監査。
//!
//! 対象は公開 API のみ:
//! - `GgufHeader::parse` / `GgufFile::open` / `GgufFile::tensor_bytes` /
//!   `GgufFile::validate_layout` (ヘッダ KV・整列・テンソル表・型 id)
//! - `Qwen4ExpParams::from_meta` (ハイパーパラメータ抽出)
//!
//! 合成バイト列だけで、CPU のみ・外部モデル無し・乱数無し (決定的)。
//! 目的は「壊れた入力が巨大確保・パニック・桁溢れ・0 除算に進まず、説明付きの
//! `Err` になる」ことを固定すること。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufFile, GgufHeader};
use denno_engine::model::qwen4exp::{Qwen4ExpError, Qwen4ExpParams};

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

const DEFAULT_ALIGN: u64 = 32;
const MAX_SMALL_GROWTH: usize = 64 * 1024;

// ===== 割り当て量の監視 (小さな入力から巨大確保しないこと) =====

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
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_4979_{tag}_{}_{n}", std::process::id()));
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

fn raw_str(v: &mut Vec<u8>, s: &[u8]) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s);
}

fn strb(v: &mut Vec<u8>, s: &str) {
    raw_str(v, s.as_bytes());
}

/// メタデータ KV の値 (生バイト列を書ける形)。
enum Val<'a> {
    U32(u32),
    U64(u64),
    I64(i64),
    F32(f32),
    Str(&'a [u8]),
    /// GT_ARRAY。`declared` は実データ長と一致しなくてよい。
    Arr {
        elem_ty: u32,
        declared: u64,
        payload: &'a [u8],
    },
    /// 型タグだけ書いて値を書かない (未知型 / 途中終端)。
    RawTag(u32),
    /// GT_STRING を宣言し長さだけ書く。
    StrDeclared(u64),
}

impl Val<'_> {
    fn write(&self, v: &mut Vec<u8>) {
        match self {
            Val::U32(x) => {
                u32b(v, GT_U32);
                u32b(v, *x);
            }
            Val::U64(x) => {
                u32b(v, GT_U64);
                u64b(v, *x);
            }
            Val::I64(x) => {
                u32b(v, GT_I64);
                u64b(v, *x as u64);
            }
            Val::F32(x) => {
                u32b(v, GT_F32);
                u32b(v, x.to_bits());
            }
            Val::Str(s) => {
                u32b(v, GT_STRING);
                raw_str(v, s);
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

/// ヘッダ + `data_len` バイトのデータ部を組み立てる。
fn synth_header(
    alignment: Option<u64>,
    declared_tensors: u64,
    kvs: &[(&[u8], Val)],
    tensors: &[TensorSpec],
    data_len: usize,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, declared_tensors);
    let kv_count = kvs.len() + usize::from(alignment.is_some());
    u64b(&mut b, kv_count as u64);
    if let Some(a) = alignment {
        strb(&mut b, "general.alignment");
        u32b(&mut b, GT_U64);
        u64b(&mut b, a);
    }
    for (k, v) in kvs {
        raw_str(&mut b, k);
        v.write(&mut b);
    }
    for t in tensors {
        push_tensor(&mut b, t);
    }
    let align = match alignment {
        Some(a) if a.is_power_of_two() && a <= 65536 => a,
        _ => DEFAULT_ALIGN,
    };
    while (b.len() as u64) % align != 0 {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0xAB);
    b
}

struct TensorSpec<'a> {
    name: &'a str,
    dims: &'a [u64],
    ty: u32,
    offset: u64,
    n_dims: Option<u32>,
}

impl<'a> TensorSpec<'a> {
    fn new(name: &'a str, dims: &'a [u64], ty: u32, offset: u64) -> Self {
        TensorSpec {
            name,
            dims,
            ty,
            offset,
            n_dims: None,
        }
    }

    fn with_n_dims(mut self, n: u32) -> Self {
        self.n_dims = Some(n);
        self
    }
}

fn push_tensor(b: &mut Vec<u8>, t: &TensorSpec) {
    strb(b, t.name);
    u32b(b, t.n_dims.unwrap_or(t.dims.len() as u32));
    for d in t.dims {
        u64b(b, *d);
    }
    u32b(b, t.ty);
    u64b(b, t.offset);
}

fn parse_err(bytes: &[u8]) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(bytes))) {
        Ok(Ok(_)) => panic!("敵対的ヘッダが受理された"),
        Ok(Err(e)) => e.0,
        Err(_) => panic!("parse がパニックした"),
    }
}

// =====================================================================
// 1. メタデータ KV の敵対入力
// =====================================================================

#[test]
fn huge_kv_and_tensor_counts_fail_before_allocation() {
    let _g = serial();
    for (tc, kc) in [
        (u64::MAX, 0u64),
        (0, u64::MAX),
        (u64::MAX, u64::MAX),
        (1u64 << 40, 0),
        (0, 1u64 << 40),
    ] {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        u32b(&mut b, 3);
        u64b(&mut b, tc);
        u64b(&mut b, kc);
        b.resize(DEFAULT_ALIGN as usize, 0);
        let mut e = String::new();
        let growth = measure_peak_growth(|| e = parse_err(&b));
        assert!(e.starts_with("EOF"), "tc={tc} kc={kc}: {e}");
        assert!(
            growth < MAX_SMALL_GROWTH,
            "tc={tc} kc={kc}: 確保前に落ちていない ({growth} B)"
        );
    }
}

#[test]
fn huge_string_and_array_lengths_fail_before_allocation() {
    let _g = serial();
    for len in [1u64 << 40, 1u64 << 60, u64::MAX, u64::MAX - 7] {
        let b = synth_header(None, 0, &[(b"k", Val::StrDeclared(len))], &[], 0);
        let mut e = String::new();
        let growth = measure_peak_growth(|| e = parse_err(&b));
        assert!(e.starts_with("EOF"), "str len={len}: {e}");
        assert!(growth < MAX_SMALL_GROWTH, "str len={len}: {growth} B");
    }
    for elem_ty in [GT_U8, GT_I8, GT_BOOL, GT_U64, GT_STRING] {
        for declared in [1u64 << 40, 1u64 << 50, u64::MAX] {
            let b = synth_header(
                None,
                0,
                &[(
                    b"a",
                    Val::Arr {
                        elem_ty,
                        declared,
                        payload: &[],
                    },
                )],
                &[],
                0,
            );
            let mut e = String::new();
            let growth = measure_peak_growth(|| e = parse_err(&b));
            assert!(e.starts_with("EOF"), "elem_ty={elem_ty} n={declared}: {e}");
            assert!(
                growth < MAX_SMALL_GROWTH,
                "elem_ty={elem_ty} n={declared}: {growth} B"
            );
        }
    }
}

#[test]
fn nested_arrays_and_unknown_value_types_are_rejected() {
    let _g = serial();
    // ネスト配列 (要素型が GT_ARRAY) は要素数 0 でも拒否。
    for declared in [0u64, 1, 1u64 << 40] {
        let b = synth_header(
            None,
            0,
            &[(
                b"a",
                Val::Arr {
                    elem_ty: GT_ARRAY,
                    declared,
                    payload: &[],
                },
            )],
            &[],
            0,
        );
        let e = parse_err(&b);
        assert!(e.contains("未知の配列要素型"), "declared={declared}: {e}");
    }
    // 未知の値型 / 未知の配列要素型。
    for ty in [13u32, 14, 99, 255, u32::MAX] {
        let b = synth_header(None, 0, &[(b"k", Val::RawTag(ty))], &[], 0);
        let e = parse_err(&b);
        assert!(e.contains("未知のメタデータ型"), "ty={ty}: {e}");

        let b = synth_header(
            None,
            0,
            &[(
                b"a",
                Val::Arr {
                    elem_ty: ty,
                    declared: 0,
                    payload: &[],
                },
            )],
            &[],
            0,
        );
        let e = parse_err(&b);
        assert!(e.contains("未知の配列要素型"), "elem ty={ty}: {e}");
    }
}

#[test]
fn duplicate_kv_keys_are_last_wins_not_panic() {
    let _g = serial();
    let b = synth_header(
        None,
        0,
        &[
            (b"qwen4exp.block_count", Val::U32(1)),
            (b"qwen4exp.block_count", Val::U32(2)),
        ],
        &[],
        0,
    );
    let h = GgufHeader::parse(&b).expect("重複キーは受理 (llama.cpp と同じ last-wins)");
    assert_eq!(h.metadata.len(), 1, "重複キーが別エントリとして残った");
    assert_eq!(
        h.get("qwen4exp.block_count").and_then(|v| v.as_u64()),
        Some(2),
        "重複キーの勝者が最後の値でない"
    );
}

#[test]
fn invalid_utf8_strings_are_lossy_not_panic() {
    let _g = serial();
    let b = synth_header(None, 0, &[(b"k", Val::Str(b"a\xFFb"))], &[], 0);
    let h = GgufHeader::parse(&b).expect("不正 UTF-8 は from_utf8_lossy で受理");
    let s = h.get("k").and_then(|v| v.as_str()).expect("文字列でない");
    assert!(
        s.starts_with('a') && s.ends_with('b'),
        "lossy 変換が崩れた: {s:?}"
    );
    assert!(s.contains('\u{FFFD}'), "置換文字が無い: {s:?}");
}

#[test]
fn truncated_kv_payload_is_eof() {
    let _g = serial();
    // キーは書くが、値の型タグの途中で切る。
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, 0);
    u64b(&mut b, 1);
    strb(&mut b, "k");
    b.extend_from_slice(&[GT_U32 as u8, 0]); // 4 B の型タグに満たない
    let e = parse_err(&b);
    assert!(e.starts_with("EOF"), "{e}");
}

// =====================================================================
// 2. 整列 / テンソル範囲 / 量子化型
// =====================================================================

#[test]
fn alignment_must_be_power_of_two_and_bounded() {
    let _g = serial();
    for a in [0u64, 3, 6, 12, 1000] {
        let b = synth_header(Some(a), 0, &[], &[], 0);
        let e = parse_err(&b);
        assert!(e.contains("2の冪"), "alignment={a}: {e}");
    }
    for a in [1u64 << 25, 1u64 << 63] {
        let b = synth_header(Some(a), 0, &[], &[], 0);
        let e = parse_err(&b);
        assert!(e.contains("大きすぎる"), "alignment={a}: {e}");
    }
    // 上限ちょうど (2^24) は通る。
    let b = synth_header(Some(1u64 << 24), 0, &[], &[], 0);
    GgufHeader::parse(&b).expect("alignment=2^24 は上限内");
    // 正当な整列は通り、data_start がその倍数になる。
    for a in [1u64, 2, 32, 64, 4096] {
        let b = synth_header(Some(a), 0, &[], &[], 0);
        let h = GgufHeader::parse(&b).unwrap_or_else(|e| panic!("alignment={a}: {}", e.0));
        assert_eq!(h.alignment, a);
        assert_eq!(
            h.data_start % a,
            0,
            "alignment={a}: data_start が整列していない"
        );
    }
}

#[test]
fn unsupported_ggml_type_ids_are_rejected() {
    let _g = serial();
    for ty in [4u32, 5, 9, 15, 24, 25, 99, u32::MAX] {
        let b = synth_header(
            None,
            1,
            &[],
            &[TensorSpec::new("t.weight", &[4], ty, 0)],
            16,
        );
        let e = parse_err(&b);
        assert!(e.contains("未対応の型"), "ty={ty}: {e}");
    }
}

#[test]
fn tensor_offset_overflow_and_past_eof_are_errors() {
    let _g = serial();
    // data_start + offset の桁溢れは tensor_range が Err。
    let b = synth_header(
        None,
        1,
        &[],
        &[TensorSpec::new("t.weight", &[4], 0, u64::MAX)],
        16,
    );
    let h = GgufHeader::parse(&b).expect("ヘッダ自体は通る");
    let e = h
        .tensor_range("t.weight")
        .err()
        .expect("offset 桁溢れが通った");
    assert!(e.0.contains("桁溢れ"), "{}", e.0);

    // ファイル終端を超えるデータは tensor_bytes / validate_layout が Err。
    let dir = TempDir::new("eof");
    let b = synth_header(
        None,
        1,
        &[],
        &[TensorSpec::new("t.weight", &[64], 0, 0)],
        16, // 256 B 必要だが 16 B しかない
    );
    let p = dir.write("eof.gguf", &b);
    let f = GgufFile::open(&p).expect("open は遅延検査");
    assert!(f.tensor_bytes("t.weight").is_err(), "終端超過が読めた");
    assert!(
        f.validate_layout().is_err(),
        "終端超過が validate_layout を通った"
    );
}

#[test]
fn overlapping_tensor_ranges_are_rejected_by_validate_layout() {
    let _g = serial();
    let dir = TempDir::new("overlap");
    // 2 本とも offset 0・4 要素 F32 (16 B)。同一範囲 = 重なり。
    let b = synth_header(
        None,
        2,
        &[],
        &[
            TensorSpec::new("a.weight", &[4], 0, 0),
            TensorSpec::new("b.weight", &[4], 0, 0),
        ],
        32,
    );
    let p = dir.write("overlap.gguf", &b);
    let f = GgufFile::open(&p).expect("open");
    let e = f.validate_layout().err().expect("重なりが通った");
    assert!(e.0.contains("重複"), "{}", e.0);

    // 隣接 (a: 0..16, b: 16..32) は重なりではない。
    let b = synth_header(
        None,
        2,
        &[],
        &[
            TensorSpec::new("a.weight", &[4], 0, 0),
            TensorSpec::new("b.weight", &[4], 0, 16),
        ],
        32,
    );
    let p = dir.write("adjacent.gguf", &b);
    let f = GgufFile::open(&p).expect("open");
    f.validate_layout().expect("隣接は受理されるべき");
}

#[test]
fn zero_rank_and_too_many_dims_are_rejected() {
    let _g = serial();
    for nd in [0u32, 5, 6, 100, u32::MAX] {
        let b = synth_header(
            None,
            1,
            &[],
            &[TensorSpec::new("t.weight", &[2, 2, 2, 2, 2], 0, 0).with_n_dims(nd)],
            16,
        );
        let e = parse_err(&b);
        assert!(e.contains("n_dims"), "n_dims={nd}: {e}");
    }
}

// =====================================================================
// 3. ハイパーパラメータ抽出 (Qwen4ExpParams::from_meta)
// =====================================================================

enum Kv {
    U32(u32),
    U64(u64),
    I64(i64),
    F32(f32),
    Str(String),
    ArrU32(Vec<u32>),
    ArrU64(Vec<u64>),
    ArrStr(Vec<String>),
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::U32(v) => {
                u32b(b, GT_U32);
                u32b(b, *v);
            }
            Kv::U64(v) => {
                u32b(b, GT_U64);
                u64b(b, *v);
            }
            Kv::I64(v) => {
                u32b(b, GT_I64);
                u64b(b, *v as u64);
            }
            Kv::F32(v) => {
                u32b(b, GT_F32);
                u32b(b, v.to_bits());
            }
            Kv::Str(s) => {
                u32b(b, GT_STRING);
                strb(b, s);
            }
            Kv::ArrU32(v) => {
                u32b(b, GT_ARRAY);
                u32b(b, GT_U32);
                u64b(b, v.len() as u64);
                for x in v {
                    u32b(b, *x);
                }
            }
            Kv::ArrU64(v) => {
                u32b(b, GT_ARRAY);
                u32b(b, GT_U64);
                u64b(b, v.len() as u64);
                for x in v {
                    u64b(b, *x);
                }
            }
            Kv::ArrStr(v) => {
                u32b(b, GT_ARRAY);
                u32b(b, GT_STRING);
                u64b(b, v.len() as u64);
                for s in v {
                    strb(b, s);
                }
            }
        }
    }
}

fn write_meta_gguf(path: &Path, kvs: &[(String, Kv)]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    u32b(&mut out, 3);
    u64b(&mut out, 0); // tensor_count
    u64b(&mut out, kvs.len() as u64);
    for (k, v) in kvs {
        strb(&mut out, k);
        v.write(&mut out);
    }
    while out.len() % DEFAULT_ALIGN as usize != 0 {
        out.push(0);
    }
    std::fs::write(path, out).expect("テスト GGUF の書き出し");
}

fn base_kvs() -> Vec<(String, Kv)> {
    vec![
        ("general.architecture".into(), Kv::Str("qwen4exp".into())),
        ("qwen4exp.block_count".into(), Kv::U32(2)),
        ("qwen4exp.context_length".into(), Kv::U32(1024)),
        ("qwen4exp.embedding_length".into(), Kv::U32(16)),
        ("qwen4exp.attention.head_count".into(), Kv::U32(2)),
        ("qwen4exp.attention.head_count_kv".into(), Kv::U32(1)),
        ("qwen4exp.attention.key_length".into(), Kv::U32(4)),
        ("qwen4exp.attention.value_length".into(), Kv::U32(4)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            Kv::F32(1e-6),
        ),
        ("qwen4exp.rope.dimension_count".into(), Kv::U32(4)),
        (
            "qwen4exp.rope.dimension_sections".into(),
            Kv::ArrU32(vec![1, 1, 1, 1]),
        ),
        ("qwen4exp.rope.freq_base".into(), Kv::F32(1e7)),
        ("qwen4exp.expert_count".into(), Kv::U32(4)),
        ("qwen4exp.expert_used_count".into(), Kv::U32(2)),
        ("qwen4exp.expert_feed_forward_length".into(), Kv::U32(16)),
        (
            "qwen4exp.expert_shared_feed_forward_length".into(),
            Kv::U32(16),
        ),
        ("qwen4exp.ssm.conv_kernel".into(), Kv::U32(4)),
        ("qwen4exp.ssm.state_size".into(), Kv::U32(8)),
        ("qwen4exp.ssm.group_count".into(), Kv::U32(1)),
        ("qwen4exp.ssm.time_step_rank".into(), Kv::U32(2)),
        ("qwen4exp.ssm.inner_size".into(), Kv::U32(16)),
        ("qwen4exp.full_attention_interval".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.count".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.low_rank".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.head_count".into(), Kv::U32(1)),
        ("qwen4exp.attention.indexer.key_length".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.top_k".into(), Kv::U32(8)),
        (
            "qwen4exp.attention.compress_ratios".into(),
            Kv::ArrU32(vec![0, 2]),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            Kv::ArrStr(vec!["a".into(), "b".into(), "c".into(), "d".into()]),
        ),
    ]
}

fn set(kvs: &mut Vec<(String, Kv)>, key: &str, v: Kv) {
    for (k, slot) in kvs.iter_mut() {
        if k == key {
            *slot = v;
            return;
        }
    }
    kvs.push((key.to_string(), v));
}

fn from_meta_err(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> String {
    let p = dir.0.join(name);
    write_meta_gguf(&p, kvs);
    let f = GgufFile::open(&p).expect("open 合成 GGUF");
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("エラーになるはずが通った: {name}"),
        Err(Qwen4ExpError(e)) => e.join("\n"),
    }
}

#[test]
fn zero_hyperparameters_are_rejected() {
    let _g = serial();
    let keys = [
        "qwen4exp.block_count",
        "qwen4exp.embedding_length",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
        "qwen4exp.attention.key_length",
        "qwen4exp.attention.value_length",
        "qwen4exp.expert_count",
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.expert_shared_feed_forward_length",
        "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",
        "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",
    ];
    for key in keys {
        let dir = TempDir::new("zero");
        let mut kvs = base_kvs();
        set(&mut kvs, key, Kv::U32(0));
        let m = from_meta_err(&dir, "zero.gguf", &kvs);
        assert!(m.contains(key), "{key}: キー名が無い: {m}");
        assert!(m.contains("0 は不正"), "{key}: 0 の説明が無い: {m}");
    }
}

#[test]
fn zero_vocab_and_expert_topk_are_rejected() {
    let _g = serial();
    let dir = TempDir::new("vocab");
    let mut kvs = base_kvs();
    set(&mut kvs, "tokenizer.ggml.tokens", Kv::ArrStr(Vec::new()));
    let m = from_meta_err(&dir, "v0.gguf", &kvs);
    assert!(m.contains("語彙が空"), "{m}");

    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.expert_used_count", Kv::U32(0));
    let m = from_meta_err(&dir, "topk0.gguf", &kvs);
    assert!(m.contains("expert_used_count"), "{m}");
    assert!(m.contains("0 は不正"), "{m}");

    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.expert_used_count", Kv::U32(5));
    let m = from_meta_err(&dir, "topk5.gguf", &kvs);
    assert!(m.contains("expert_count = 4 を超える"), "{m}");
}

#[test]
fn gqa_head_ratio_must_divide() {
    let _g = serial();
    let dir = TempDir::new("gqa");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.attention.head_count", Kv::U32(6));
    set(&mut kvs, "qwen4exp.attention.head_count_kv", Kv::U32(4));
    let m = from_meta_err(&dir, "gqa.gguf", &kvs);
    assert!(m.contains("整数倍でない"), "{m}");

    // kv_heads > heads も同じ規約違反。
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.attention.head_count", Kv::U32(2));
    set(&mut kvs, "qwen4exp.attention.head_count_kv", Kv::U32(4));
    let m = from_meta_err(&dir, "gqa2.gguf", &kvs);
    assert!(m.contains("整数倍でない"), "{m}");
}

/// PLE の `ngram_size * heads_per_ngram` は u64 由来。u64::MAX 級では
/// 乗算が桁溢れするので、wrap した値で配列長を誤判定せず明示 Err になること。
#[test]
fn ple_ngram_size_product_overflow_is_rejected() {
    let _g = serial();
    let dir = TempDir::new("ple");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.ple.layers", Kv::ArrU32(vec![0]));
    set(
        &mut kvs,
        "qwen4exp.embedding_length_per_layer_input",
        Kv::U32(4),
    );
    set(&mut kvs, "qwen4exp.ple.ngram_size", Kv::U64(u64::MAX));
    set(&mut kvs, "qwen4exp.ple.heads_per_ngram", Kv::U64(u64::MAX));
    set(&mut kvs, "qwen4exp.ple.conv_kernel", Kv::U32(2));
    set(&mut kvs, "qwen4exp.ple.eos_token_id", Kv::U32(3));
    set(
        &mut kvs,
        "qwen4exp.ple.layer_multipliers",
        Kv::ArrU64(vec![1]),
    );
    set(
        &mut kvs,
        "qwen4exp.ple.head_offsets",
        Kv::ArrU32(vec![0, 1]),
    );
    set(
        &mut kvs,
        "qwen4exp.ple.head_vocab_sizes",
        Kv::ArrU32(vec![1, 1]),
    );

    let m = from_meta_err(&dir, "ple.gguf", &kvs);
    assert!(
        m.contains("ngram_size * heads_per_ngram が usize を超える"),
        "桁溢れが明示エラーになっていない: {m}"
    );
}

/// 有効な基準メタデータは通り、抽出値が入力どおりであること (回帰防止)。
#[test]
fn valid_baseline_metadata_extracts_expected_hyperparameters() {
    let _g = serial();
    let dir = TempDir::new("ok");
    let p = dir.0.join("ok.gguf");
    write_meta_gguf(&p, &base_kvs());
    let f = GgufFile::open(&p).expect("open");
    let q = Qwen4ExpParams::from_meta(&f).expect("妥当なメタデータが落ちた");
    assert_eq!(q.n_layer, 2);
    assert_eq!(q.n_embd, 16);
    assert_eq!(q.n_head, 2);
    assert_eq!(q.n_head_kv, 1);
    assert_eq!(q.n_embd_head_k, 4);
    assert_eq!(q.n_expert, 4);
    assert_eq!(q.n_vocab, 4);
}
