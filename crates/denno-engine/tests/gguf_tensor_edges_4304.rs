//! Task 4304: GGUF テンソル情報表の敵対的境界 (形状・型・オフセット・件数) の監査。
//!
//! 対象は公開 API (`GgufHeader::parse` / `GgufFile::open` /
//! `GgufFile::tensor_bytes` / `GgufFile::validate_layout` /
//! `GgufFile::dequant_tensor`) のみ。合成バイト列だけで、CPU のみ・
//! ネットワーク/外部モデルなし・決定的。
//!
//! 固定する不変条件:
//! - 0 次元 (rank-0)・>4 次元・次元積/バイト数の u64 桁溢れは `Err`
//! - 次元に 0 を含むヘッダは既存互換で受理されるが、要素数 0 のデ量子化は `Err`
//! - 未知の `GgmlType` id は `Err`
//! - 非整列オフセットは読める (既存 fixture 互換)、終端外/桁溢れは読むときに `Err`
//! - テンソル名の重複は `Err`
//! - 巨大な `n_tensors` + 切り詰めた本体は、確保を入力長に比例させて `Err`
//! - 重なるテンソル範囲は `validate_layout` が `Err`、隣接は通す
//! - 過大な `general.alignment` は `Err`
//!
//! テスト同士は `serial()` で直列化する (確保量の計測がプロセス全体で共有)。
//!
//! 注意: 本ファイルは既存の `gguf_tensor_fuzz_2827.rs` / `gguf_corrupt_3744.rs`
//! を置き換えない。テンソル情報表に絞って境界を追加で固定する (重複は許容)。

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufFile, GgufHeader};

const GT_U64: u32 = 10;

// ggml type id (kquant::GgmlType::from_id)
const TY_F32: u32 = 0;
const TY_Q4_0: u32 = 2;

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
        let p = std::env::temp_dir().join(format!("denno_4304_{tag}_{}_{n}", std::process::id()));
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

struct TensorSpec<'a> {
    name: &'a str,
    dims: &'a [u64],
    ty: u32,
    offset: u64,
    /// `Some(n)` なら宣言する次元数を上書きする (0 次元 / 5 次元の作成用)。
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

const DEFAULT_ALIGN: u64 = 32;

fn push_tensor(b: &mut Vec<u8>, t: &TensorSpec) {
    strb(b, t.name);
    let nd = t.n_dims.unwrap_or(t.dims.len() as u32);
    u32b(b, nd);
    for d in t.dims {
        u64b(b, *d);
    }
    u32b(b, t.ty);
    u64b(b, t.offset);
}

/// ヘッダ + `data_len` バイトのデータ部。`declared` は tensor_count フィールド
/// (実際に書く `tensors` の本数と変えられる)。
fn synth(
    alignment: Option<u64>,
    declared: u64,
    tensors: &[TensorSpec],
    data_len: usize,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, declared);
    u64b(&mut b, u64::from(alignment.is_some()));
    if let Some(a) = alignment {
        strb(&mut b, "general.alignment");
        u32b(&mut b, GT_U64);
        u64b(&mut b, a);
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

fn parse_err(bytes: &[u8]) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GgufHeader::parse(bytes))) {
        Ok(Ok(_)) => panic!("敵対的ヘッダが受理された"),
        Ok(Err(e)) => e.0,
        Err(_) => panic!("parse がパニックした"),
    }
}

// ===== 1. 0 次元 (rank-0) =====

#[test]
fn zero_rank_tensor_header_is_rejected() {
    let _g = serial();
    let dir = TempDir::new("rank0");
    let b = synth(
        None,
        1,
        &[TensorSpec::new("rank0.weight", &[], TY_F32, 0).with_n_dims(0)],
        16,
    );
    let mut e = String::new();
    let growth = measure_peak_growth(|| {
        e = parse_err(&b);
    });
    assert!(e.contains("n_dims=0"), "予期しないエラー: {e}");
    assert!(growth < 64 * 1024, "0 次元の検査で {growth} B 確保した");

    let p = dir.write("rank0.gguf", &b);
    let err = GgufFile::open(&p)
        .err()
        .expect("n_dims=0 のファイルが開けた");
    assert!(err.0.contains("n_dims=0"), "予期しないエラー: {}", err.0);
}

// ===== 2. >4 次元 =====

#[test]
fn more_than_four_dims_rejected_without_oom() {
    let _g = serial();
    let dims = [2u64; 5];
    for nd in [5u32, 6, 100, u32::MAX] {
        let b = synth(
            None,
            1,
            &[TensorSpec::new("t.weight", &dims, TY_F32, 0).with_n_dims(nd)],
            16,
        );
        let mut e = String::new();
        let growth = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("n_dims"), "n_dims={nd}: {e}");
        assert!(growth < 64 * 1024, "n_dims={nd} で {growth} B 確保した");
    }
}

// ===== 3. 次元に 0 を含む形状 (既存互換: 受理されるがデ量子化は拒否) =====

#[test]
fn zero_extent_dimension_is_bounded_and_dequant_rejects() {
    let _g = serial();
    let dir = TempDir::new("zeroext");
    // dims=[0] は task 1979 の互換で 1 要素へ丸めて受理する。
    let b = synth(
        None,
        1,
        &[TensorSpec::new("z.weight", &[0u64], TY_F32, 0)],
        16,
    );
    let h = GgufHeader::parse(&b).expect("dims=[0] のヘッダが落ちた");
    let t = h.tensor("z.weight").expect("テンソルが無い");
    assert_eq!(t.nbytes, 4, "0 次元は 1 要素ぶんのバイト数に丸められる");
    assert_eq!(t.dims, [0, 1, 1, 1], "宣言した 0 は保持される");

    let p = dir.write("z.gguf", &b);
    let f = GgufFile::open(&p).expect("open");
    // 範囲は 1 要素ぶんで読める (パニックしない)。
    assert_eq!(f.tensor_bytes("z.weight").expect("bytes").len(), 4);
    // 要素数 0 のデ量子化は明示的に Err (dequant_row へ渡さない)。
    let e = f
        .dequant_tensor("z.weight")
        .err()
        .expect("要素数 0 のデ量子化が通った");
    assert!(e.0.contains("要素数が 0"), "予期しないエラー: {}", e.0);

    // 他の次元が巨大でも積は 0 のままなので桁溢れしない。
    let b2 = synth(
        None,
        1,
        &[TensorSpec::new("z2.weight", &[0u64, u64::MAX], TY_F32, 0)],
        16,
    );
    let h2 = GgufHeader::parse(&b2).expect("dims=[0, u64::MAX] が落ちた");
    assert_eq!(h2.tensor("z2.weight").unwrap().nbytes, 4);
}

// ===== 4. 次元積 / バイト数の u64 桁溢れ =====

#[test]
fn dimension_product_overflow_rejected() {
    let _g = serial();
    let cases: [&[u64]; 4] = [
        &[u64::MAX, 2],
        &[1 << 32, 1 << 32],
        &[u64::MAX / 2, 3],
        &[u64::MAX, u64::MAX, 2],
    ];
    for dims in cases {
        let b = synth(
            None,
            1,
            &[TensorSpec::new("huge.weight", dims, TY_F32, 0)],
            16,
        );
        let mut e = String::new();
        let growth = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("次元の積"), "dims={dims:?}: {e}");
        assert!(growth < 64 * 1024, "dims={dims:?} で {growth} B 確保した");
    }
}

#[test]
fn nbytes_overflow_rejected_for_scalar_types() {
    let _g = serial();
    // 積は収まるが、要素数 × 型サイズが u64 を超える。
    for (dims, ty) in [(&[u64::MAX][..], TY_F32), (&[u64::MAX][..], 1u32)] {
        let b = synth(None, 1, &[TensorSpec::new("nb.weight", dims, ty, 0)], 16);
        let e = parse_err(&b);
        assert!(e.contains("バイト数"), "dims={dims:?} ty={ty}: {e}");
    }
    // 32 要素の Q4_0 は通る (誤検出しない)。
    let b = synth(
        None,
        1,
        &[TensorSpec::new("ok.weight", &[32u64], TY_Q4_0, 0)],
        18,
    );
    let h = GgufHeader::parse(&b).expect("32 要素の Q4_0 が落ちた");
    assert_eq!(h.tensor("ok.weight").unwrap().nbytes, 18);
}

// ===== 5. 未知の GgmlType id =====

#[test]
fn unknown_ggml_type_ids_rejected() {
    let _g = serial();
    let dims = [32u64];
    for ty in [
        4u32,
        5,
        9,
        15,
        24,
        25,
        28,
        31,
        32,
        33,
        35,
        40,
        43,
        255,
        999,
        u32::MAX,
    ] {
        let b = synth(None, 1, &[TensorSpec::new("t.weight", &dims, ty, 0)], 18);
        let mut e = String::new();
        let growth = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("型"), "未知の型 id={ty}: {e}");
        assert!(growth < 64 * 1024, "型 id={ty} で {growth} B 確保した");
    }
    // 既知の id は通る (誤検出しない)。
    for ty in [TY_F32, 1, TY_Q4_0, 3, 6, 7, 8, 10, 12, 14, 18, 30, 42] {
        let b = synth(None, 1, &[TensorSpec::new("t.weight", &dims, ty, 0)], 256);
        GgufHeader::parse(&b).unwrap_or_else(|e| panic!("既知の型 id={ty} が落ちた: {}", e.0));
    }
}

// ===== 6. 非整列 / 終端外オフセット =====

#[test]
fn unaligned_offsets_are_readable_not_fatal() {
    let _g = serial();
    let dir = TempDir::new("unaligned");
    let dims = [4u64]; // F32 で 16 B
    let b = synth(
        None,
        1,
        &[TensorSpec::new("u.weight", &dims, TY_F32, 3)],
        64,
    );
    let p = dir.write("u.gguf", &b);
    let f = GgufFile::open(&p).expect("open");
    let bytes = f
        .tensor_bytes("u.weight")
        .expect("非整列 offset が読めない");
    assert_eq!(bytes.len(), 16);
    // 単一テンソルなので重なりもなく、レイアウト検査は通る。
    f.validate_layout()
        .expect("非整列 offset が validate_layout で落ちた");
}

#[test]
fn offsets_beyond_eof_rejected_on_access_without_panic() {
    let _g = serial();
    let dir = TempDir::new("oob");
    let dims = [4u64]; // 16 B
    let b = synth(
        None,
        3,
        &[
            TensorSpec::new("over1", &dims, TY_F32, 49),
            TensorSpec::new("at_end", &dims, TY_F32, 64),
            TensorSpec::new("far", &dims, TY_F32, 1 << 40),
        ],
        64,
    );
    let p = dir.write("oob.gguf", &b);
    let f = GgufFile::open(&p).expect("open");
    for name in ["over1", "at_end", "far"] {
        let e = f
            .tensor_bytes(name)
            .err()
            .unwrap_or_else(|| panic!("{name} の読みが通った"));
        assert!(e.0.contains("超過"), "{name}: {}", e.0);
    }
    let e = f.validate_layout().err().expect("validate_layout が通った");
    assert!(e.0.contains("超過"), "validate_layout: {}", e.0);

    // u64::MAX 近傍のオフセットは加算が桁溢れして Err。
    let b2 = synth(
        None,
        1,
        &[TensorSpec::new("max", &dims, TY_F32, u64::MAX - 8)],
        64,
    );
    let h = GgufHeader::parse(&b2).expect("ヘッダ解析が落ちた");
    let e = h
        .tensor_range("max")
        .err()
        .expect("u64::MAX 近傍の範囲加算が桁溢れしなかった");
    assert!(e.0.contains("桁溢れ"), "max: {}", e.0);
}

// ===== 7. テンソル名の重複 =====

#[test]
fn duplicate_tensor_names_rejected() {
    let _g = serial();
    let dims = [32u64];
    for tensors in [
        vec![
            TensorSpec::new("dup.weight", &dims, TY_Q4_0, 0),
            TensorSpec::new("dup.weight", &dims, TY_Q4_0, 32),
        ],
        vec![
            TensorSpec::new("a", &dims, TY_Q4_0, 0),
            TensorSpec::new("b", &dims, TY_Q4_0, 32),
            TensorSpec::new("a", &dims, TY_Q4_0, 64),
        ],
    ] {
        let b = synth(None, tensors.len() as u64, &tensors, 96);
        let e = parse_err(&b);
        assert!(e.contains("重複"), "{e}");
    }
}

// ===== 8. 巨大 n_tensors + 切り詰めた本体 =====

#[test]
fn huge_tensor_count_fails_fast_without_oom() {
    let _g = serial();
    // 24 B/本 の下限で、宣言だけで確保しないことを実測する。
    for cnt in [u64::MAX, u64::MAX - 1, 1u64 << 60] {
        let mut b = synth(None, 0, &[], 0);
        b[8..16].copy_from_slice(&cnt.to_le_bytes());
        let mut e = String::new();
        let peak = measure_peak_growth(|| {
            e = parse_err(&b);
        });
        assert!(e.contains("tensor_count"), "cnt={cnt}: {e}");
        assert!(peak < 4 << 20, "tensor_count={cnt} で {peak} B 確保した");
    }
}

#[test]
fn truncated_tensor_table_fails_without_oom() {
    let _g = serial();
    // 1000 本を宣言し、本体は 700 本ぶんだけ書いて残りを 0xFF で埋める。
    // 24 B/本 の下限は満たす (24,000 B) ので、事前の件数ガードは通る。
    // 701 本目の名前長が u64::MAX になり、ループ内で EOF に落ちる。
    const DECLARED: u64 = 1000;
    const WRITTEN: usize = 700;
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, DECLARED);
    u64b(&mut b, 0);
    let dims = [32u64];
    for i in 0..WRITTEN {
        let name = format!("t{i}.weight");
        push_tensor(
            &mut b,
            &TensorSpec::new(&name, &dims, TY_Q4_0, (i as u64) * 18),
        );
    }
    assert!((DECLARED * 24) as usize <= 24_000, "前提: 24 B/本");
    b.resize(24_000, 0xFF);

    let mut e = String::new();
    let peak = measure_peak_growth(|| {
        e = parse_err(&b);
    });
    assert!(e.contains("EOF"), "予期しないエラー: {e}");
    assert!(peak < 4 << 20, "切り詰め表で {peak} B 確保した");
}

// ===== 9. 重なり / 隣接する範囲 =====

#[test]
fn overlapping_tensor_ranges_detected_by_validate_layout() {
    let _g = serial();
    let dir = TempDir::new("overlap");
    let dims = [4u64]; // F32 で 16 B
    let b = synth(
        None,
        2,
        &[
            TensorSpec::new("a", &dims, TY_F32, 0),
            TensorSpec::new("b", &dims, TY_F32, 8), // a の [0,16) と重なる
        ],
        64,
    );
    let p = dir.write("overlap.gguf", &b);
    let f = GgufFile::open(&p).expect("open");
    // 生読みはそれぞれの範囲で成功する (読む時点では重なりを判定しない)。
    assert_eq!(f.tensor_bytes("a").expect("a").len(), 16);
    assert_eq!(f.tensor_bytes("b").expect("b").len(), 16);
    let e = f
        .validate_layout()
        .err()
        .expect("重なる範囲が validate_layout を通過した");
    assert!(e.0.contains("重複"), "予期しないエラー: {}", e.0);
}

#[test]
fn adjacent_tensor_ranges_accepted() {
    let _g = serial();
    let dir = TempDir::new("adjacent");
    let dims = [4u64]; // 16 B
    let b = synth(
        None,
        2,
        &[
            TensorSpec::new("a", &dims, TY_F32, 0),
            TensorSpec::new("b", &dims, TY_F32, 16), // 境界が接するだけ
        ],
        64,
    );
    let p = dir.write("adjacent.gguf", &b);
    let f = GgufFile::open(&p).expect("open");
    f.validate_layout().expect("隣接する範囲が重複扱いされた");
}

// ===== 10. 過大な alignment =====

#[test]
fn huge_alignment_rejected() {
    let _g = serial();
    let dims = [4u64];
    for a in [1u64 << 25, 1 << 40, 1 << 63] {
        let b = synth(
            Some(a),
            1,
            &[TensorSpec::new("t.weight", &dims, TY_F32, 0)],
            16,
        );
        let e = parse_err(&b);
        assert!(e.contains("大きすぎる"), "alignment={a}: {e}");
    }
    // 2 の冪でない値 / 0 は別のエラー。
    for a in [3u64, 0] {
        let b = synth(
            Some(a),
            1,
            &[TensorSpec::new("t.weight", &dims, TY_F32, 0)],
            16,
        );
        let e = parse_err(&b);
        assert!(e.contains("alignment"), "alignment={a}: {e}");
    }
}
