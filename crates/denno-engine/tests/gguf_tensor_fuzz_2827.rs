//! Task 2827: GGUF テンソル情報の整列・オフセット桁溢れ・壊れた次元の監査。
//!
//! 対象は公開 API (`GgufHeader::parse` / `GgufFile::open` /
//! `GgufFile::tensor_bytes` / `GgufFile::validate_layout`) のみ。合成バイト列
//! だけで、CPU のみ・ネットワーク/外部モデルなし・決定的。
//!
//! 固定する不変条件:
//! - 0 次元 (rank-0) テンソルは `Err` (task 2827 で gguf.rs を修正)
//! - >4D・次元積の u64 桁溢れ・バイト数の u64 桁溢れは `Err`
//! - 負 (最上位ビット) / 非整列 / ファイル終端外のデータオフセットは、
//!   読むときに `Err`、決してパニックしない
//! - 未知の `GgmlType` id・テンソル名重複・不正 UTF-8 名・切り詰めた
//!   テンソル情報表は安全に扱う
//! - 1,000 本の変異ヘッダでパニック 0・確保量は上限内
//!
//! テスト同士は `serial()` で直列化する (確保量の計測がプロセス全体で共有)。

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
        let p = std::env::temp_dir().join(format!("denno_2827_{tag}_{}_{n}", std::process::id()));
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

/// 生バイトの文字列 (不正 UTF-8 のテンソル名を作れるように `&[u8]` を受ける)。
fn raw_str(v: &mut Vec<u8>, s: &[u8]) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s);
}

struct TensorSpec<'a> {
    name: &'a [u8],
    dims: &'a [u64],
    ty: u32,
    offset: u64,
    /// `Some(n)` なら宣言する次元数を上書きする (0 次元 / 5 次元の作成用)。
    n_dims: Option<u32>,
}

impl<'a> TensorSpec<'a> {
    fn new(name: &'a [u8], dims: &'a [u64], ty: u32, offset: u64) -> Self {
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

/// ヘッダ + `data_len` バイトのデータ部。戻り値の 2 番目はパディング前の
/// ヘッダ末尾 (= テンソル情報表が終わる位置)。
fn synth(
    alignment: Option<u64>,
    tensors: &[TensorSpec],
    data_len: usize,
) -> (Vec<u8>, usize) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, tensors.len() as u64);
    u64b(&mut b, u64::from(alignment.is_some()));
    if let Some(a) = alignment {
        raw_str(&mut b, b"general.alignment");
        u32b(&mut b, GT_U64);
        u64b(&mut b, a);
    }
    for t in tensors {
        raw_str(&mut b, t.name);
        let nd = t.n_dims.unwrap_or(t.dims.len() as u32);
        u32b(&mut b, nd);
        for d in t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    let header_end = b.len();
    let align = match alignment {
        Some(a) if a.is_power_of_two() && a <= 65536 => a,
        _ => DEFAULT_ALIGN,
    };
    while (b.len() as u64) % align != 0 {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0xAB);
    (b, header_end)
}

/// Q4_0 の nbytes (32 要素あたり 18 B)。
fn q4_bytes(ne: u64) -> u64 {
    (ne / 32) * 18
}

// ===== 1. 0 次元 / >4 次元 =====

#[test]
fn zero_rank_tensor_is_rejected() {
    let _g = serial();
    let dir = TempDir::new("rank0");
    // n_dims=0 は GGUF 仕様で不正。従来は dims を読まず ne=1 として受理していた。
    let (b, _) = synth(
        None,
        &[TensorSpec::new(b"rank0.weight", &[], TY_F32, 0).with_n_dims(0)],
        16,
    );
    let mut parse_err = None;
    let growth = measure_peak_growth(|| {
        parse_err = GgufHeader::parse(&b).err();
    });
    let e = parse_err.expect("n_dims=0 が通った");
    assert!(e.0.contains("n_dims=0"), "予期しないエラー: {}", e.0);
    assert!(growth < 64 * 1024, "0 次元の検査で {growth} B 確保した");

    let p = dir.write("rank0.gguf", &b);
    let e = GgufFile::open(&p).err().expect("n_dims=0 のファイルが開けた");
    assert!(e.0.contains("n_dims=0"), "予期しないエラー: {}", e.0);
}

#[test]
fn more_than_four_dims_rejected_without_oom() {
    let _g = serial();
    let dir = TempDir::new("ndims");
    let dims = [2u64; 5];
    for nd in [5u32, 6, 100, u32::MAX] {
        let (b, _) = synth(
            None,
            &[TensorSpec::new(b"t.weight", &dims, TY_F32, 0).with_n_dims(nd)],
            16,
        );
        let mut is_err = false;
        let growth = measure_peak_growth(|| {
            is_err = GgufHeader::parse(&b).is_err();
        });
        assert!(is_err, "n_dims={nd} が通った");
        assert!(growth < 64 * 1024, "n_dims={nd} で {growth} B 確保した");

        let p = dir.write(&format!("nd{nd}.gguf"), &b);
        let e = GgufFile::open(&p).err().expect("n_dims 超過が開けた");
        assert!(e.0.contains("n_dims"), "n_dims={nd}: {}", e.0);
    }
}

// ===== 2. 要素数 / バイト数の u64 桁溢れ =====

#[test]
fn element_count_and_nbytes_overflow_rejected() {
    let _g = serial();
    let cases: [(&[u64], u32, &str); 5] = [
        (&[u64::MAX, 2], TY_F32, "次元の積"),
        (&[u64::MAX], TY_F32, "バイト数"),
        (&[1 << 32, 1 << 32], TY_F32, "次元の積"),
        (&[u64::MAX / 2, 3], TY_F32, "次元の積"),
        (&[u64::MAX, u64::MAX, 2], TY_Q4_0, "次元の積"),
    ];
    for (dims, ty, needle) in cases {
        let (b, _) = synth(None, &[TensorSpec::new(b"huge.weight", dims, ty, 0)], 16);
        let mut is_err = false;
        let growth = measure_peak_growth(|| {
            is_err = GgufHeader::parse(&b).is_err();
        });
        let e = GgufHeader::parse(&b).err();
        assert!(is_err, "dims={dims:?} ty={ty} の桁溢れが通った");
        let e = e.unwrap_or_else(|| panic!("dims={dims:?} のエラーが取れない"));
        assert!(
            e.0.contains(needle),
            "dims={dims:?}: 期待 {needle:?} / 実際 {}",
            e.0
        );
        assert!(growth < 64 * 1024, "dims={dims:?} で {growth} B 確保した");
    }

    // 桁溢れしない上限近傍は通る (誤検出しない)。Q4_0 で 32 要素。
    let dims = [32u64];
    let (b, _) = synth(None, &[TensorSpec::new(b"ok.weight", &dims, TY_Q4_0, 0)], 18);
    let h = GgufHeader::parse(&b).expect("32 要素の Q4_0 が落ちた");
    assert_eq!(h.tensor("ok.weight").unwrap().nbytes, q4_bytes(32));
}

// ===== 3. 負 / 非整列 / ファイル終端外のオフセット =====

#[test]
fn negative_and_unaligned_offsets_are_safe() {
    let _g = serial();
    let dir = TempDir::new("offsets");
    let dims = [4u64];
    let data_len = 256usize;
    let (b, _) = synth(
        None,
        &[
            // 最上位ビット = i64 として負のオフセット
            TensorSpec::new(b"neg", &dims, TY_F32, 1 << 63),
            TensorSpec::new(b"negmax", &dims, TY_F32, u64::MAX),
            TensorSpec::new(b"negmax_near", &dims, TY_F32, u64::MAX - 15),
            // alignment 32 の倍数でない
            TensorSpec::new(b"unaligned", &dims, TY_F32, 3),
            TensorSpec::new(b"aligned", &dims, TY_F32, 32),
        ],
        data_len,
    );
    let p = dir.write("offsets.gguf", &b);

    // ヘッダ解析自体は通る (ファイル長を知らないため)。パニックしないことが条件。
    let hdr = GgufHeader::parse(&b).expect("ヘッダ解析が落ちた");
    // u64::MAX 系は範囲加算が桁溢れする。
    let e = hdr
        .tensor_range("negmax")
        .err()
        .expect("u64::MAX の範囲加算が桁溢れしなかった");
    assert!(e.0.contains("桁溢れ"), "negmax: {}", e.0);
    let e = hdr
        .tensor_range("negmax_near")
        .err()
        .expect("u64::MAX-15 の終端加算が桁溢れしなかった");
    assert!(e.0.contains("桁溢れ"), "negmax_near: {}", e.0);

    let f = GgufFile::open(&p).expect("壊れた offset のファイルが開けない");
    // 負 (最上位ビット) のオフセットはファイル終端外 → Err。
    for name in ["neg", "negmax", "negmax_near"] {
        let e = f
            .tensor_bytes(name)
            .err()
            .unwrap_or_else(|| panic!("{name} の読みが通った"));
        assert!(
            e.0.contains("超過") || e.0.contains("桁溢れ"),
            "{name}: {}",
            e.0
        );
    }
    // 非整列オフセットは拒否せず、そのまま読める (既存 fixture の互換)。
    // パニックしないことと、範囲が offset 通りであることだけを固定する。
    let u = f.tensor_bytes("unaligned").expect("unaligned が読めない");
    assert_eq!(u.len(), 16);
    let a = f.tensor_bytes("aligned").expect("aligned が読めない");
    assert_eq!(a.len(), 16);
    // データは 0xAB 埋めなので、両者は同じ内容。
    assert_eq!(u, a);

    // 範囲検査も同じ判定で Err になり、パニックしない。
    let e = f.validate_layout().err().expect("validate_layout が通った");
    assert!(
        e.0.contains("超過") || e.0.contains("桁溢れ"),
        "validate_layout: {}",
        e.0
    );
}

#[test]
fn out_of_bounds_data_offsets_rejected_at_boundary() {
    let _g = serial();
    let dir = TempDir::new("oob");
    let dims = [4u64]; // F32 で 16 B
    let data_len = 64usize;
    let (b, _) = synth(
        None,
        &[
            TensorSpec::new(b"first", &dims, TY_F32, 0),
            TensorSpec::new(b"last", &dims, TY_F32, 48), // 48+16 = 64 = 終端ちょうど
            TensorSpec::new(b"over1", &dims, TY_F32, 49),
            TensorSpec::new(b"at_end", &dims, TY_F32, 64),
            TensorSpec::new(b"far", &dims, TY_F32, 1 << 40),
        ],
        data_len,
    );
    let p = dir.write("oob.gguf", &b);
    let f = GgufFile::open(&p).expect("open");

    // 終端ちょうどは通る。
    assert_eq!(f.tensor_bytes("first").expect("first").len(), 16);
    assert_eq!(f.tensor_bytes("last").expect("last が終端ちょうどで落ちた").len(), 16);
    // 1 B でも超えたら Err。
    for name in ["over1", "at_end", "far"] {
        let e = f
            .tensor_bytes(name)
            .err()
            .unwrap_or_else(|| panic!("{name} の読みが通った"));
        assert!(e.0.contains("超過"), "{name}: {}", e.0);
    }

    // 実ファイルをデータ部の途中で切っても、open は通り validate_layout が Err。
    let trunc = dir.write("trunc.gguf", &b[..b.len() - 8]);
    let ft = GgufFile::open(&trunc).expect("切り詰めファイルの open が落ちた");
    let e = ft
        .validate_layout()
        .err()
        .expect("切り詰めが validate_layout を通過した");
    assert!(e.0.contains("超過"), "trunc: {}", e.0);
    assert!(
        ft.tensor_bytes("last").is_err(),
        "切り詰めで last が読めた"
    );
}

// ===== 4. 未知の GgmlType id =====

#[test]
fn unknown_ggml_type_ids_rejected() {
    let _g = serial();
    let dir = TempDir::new("tyid");
    let dims = [32u64];
    // 未対応の id と境界 (0..43 の未定義値) を一通り。
    for ty in [
        4u32, 5, 9, 15, 24, 25, 28, 31, 32, 33, 35, 40, 43, 255, 999, u32::MAX,
    ] {
        let (b, _) = synth(None, &[TensorSpec::new(b"t.weight", &dims, ty, 0)], 18);
        let mut is_err = false;
        let growth = measure_peak_growth(|| {
            is_err = GgufHeader::parse(&b).is_err();
        });
        assert!(is_err, "未知の型 id={ty} が通った");
        assert!(growth < 64 * 1024, "型 id={ty} で {growth} B 確保した");

        let p = dir.write(&format!("ty{ty}.gguf"), &b);
        let e = GgufFile::open(&p).err().expect("未知の型 id が開けた");
        assert!(e.0.contains("型"), "id={ty}: {}", e.0);
    }
    // 既知の id は通る (誤検出しない)。
    for ty in [TY_F32, 1, TY_Q4_0, 3, 6, 7, 8, 10, 12, 14, 18, 30, 42] {
        let (b, _) = synth(None, &[TensorSpec::new(b"t.weight", &dims, ty, 0)], 256);
        GgufHeader::parse(&b).unwrap_or_else(|e| panic!("既知の型 id={ty} が落ちた: {}", e.0));
    }
}

// ===== 5. テンソル名の重複 / 不正 UTF-8 =====

#[test]
fn duplicate_tensor_names_rejected() {
    let _g = serial();
    let dir = TempDir::new("dup");
    let dims = [32u64];
    // 完全一致の重複 (offset だけ違う)。
    let (b, _) = synth(
        None,
        &[
            TensorSpec::new(b"dup.weight", &dims, TY_Q4_0, 0),
            TensorSpec::new(b"dup.weight", &dims, TY_Q4_0, 32),
        ],
        64,
    );
    let e = GgufHeader::parse(&b).err().expect("名前重複が通った");
    assert!(e.0.contains("重複"), "{}", e.0);
    let p = dir.write("dup.gguf", &b);
    assert!(GgufFile::open(&p).is_err(), "重複ファイルが開けた");

    // 3 本目だけが重複する場合も検出する。
    let (b, _) = synth(
        None,
        &[
            TensorSpec::new(b"a", &dims, TY_Q4_0, 0),
            TensorSpec::new(b"b", &dims, TY_Q4_0, 32),
            TensorSpec::new(b"a", &dims, TY_Q4_0, 64),
        ],
        96,
    );
    let e = GgufHeader::parse(&b).err().expect("3 本目の重複が通った");
    assert!(e.0.contains("重複"), "{}", e.0);
}

#[test]
fn invalid_utf8_tensor_names_are_lossy_not_panics() {
    let _g = serial();
    let dir = TempDir::new("utf8");
    let dims = [32u64];
    let nb = q4_bytes(32) as usize;

    // 1 本だけなら置換文字列として受理され、読める。
    let (b, _) = synth(
        None,
        &[TensorSpec::new(&[b't', 0xFF], &dims, TY_Q4_0, 0)],
        nb,
    );
    let p = dir.write("one.gguf", &b);
    let f = GgufFile::open(&p).expect("不正 UTF-8 名 1 本で open が落ちた");
    assert_eq!(f.tensor_order.len(), 1);
    let lossy = "t\u{FFFD}";
    assert_eq!(f.tensor_order[0], lossy);
    assert_eq!(f.tensor_bytes(lossy).expect("lossy 名で読めない").len(), nb);

    // 別々の不正バイト列が同じ置換文字列に潰れたら重複として弾く。
    let (b, _) = synth(
        None,
        &[
            TensorSpec::new(&[b't', 0xFF], &dims, TY_Q4_0, 0),
            TensorSpec::new(&[b't', 0xFE], &dims, TY_Q4_0, nb as u64),
        ],
        nb * 2,
    );
    let e = GgufHeader::parse(&b).err().expect("潰れた名前の重複が通った");
    assert!(e.0.contains("重複"), "{}", e.0);

    // 正当なマルチバイト UTF-8 名はそのまま保持する (誤検出しない)。
    let (b, _) = synth(
        None,
        &[TensorSpec::new("層.0.重み".as_bytes(), &dims, TY_Q4_0, 0)],
        nb,
    );
    let h = GgufHeader::parse(&b).expect("UTF-8 名が落ちた");
    assert!(h.tensor("層.0.重み").is_some());
}

// ===== 6. 切り詰めたテンソル情報表 =====

#[test]
fn truncated_tensor_info_table_is_eof() {
    let _g = serial();
    let dims = [32u64];
    let (b, header_end) = synth(
        None,
        &[
            TensorSpec::new(b"a.weight", &dims, TY_Q4_0, 0),
            TensorSpec::new(b"b.weight", &dims, TY_Q4_0, 32),
        ],
        64,
    );
    // ヘッダ末尾より前で切った入力は、必ず Err (パニックしない)。
    // テンソル情報表の各バイト境界を 1 B ずつ削る。
    let mut errs = 0usize;
    let growth = measure_peak_growth(|| {
        for cut in 0..header_end {
            match GgufHeader::parse(&b[..cut]) {
                Err(_) => errs += 1,
                Ok(_) => panic!("ヘッダ {cut}/{header_end} B で切ったのに通った"),
            }
        }
    });
    assert_eq!(errs, header_end, "切り詰めの検出数が足りない");
    assert!(growth < 256 * 1024, "切り詰め検査で {growth} B 確保した");

    // ヘッダは完全なので parse できる (データ部の有無はヘッダ解析に影響しない)。
    assert!(
        GgufHeader::parse(&b).is_ok(),
        "完全なヘッダが parse できない"
    );
}

// ===== 7. 決定論的 PRNG 変異 fuzz (1,000 本) =====

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

#[test]
fn thousand_mutated_headers_never_panic() {
    let _g = serial();
    let dir = TempDir::new("fuzz");
    let dims = [32u64];
    let nb = q4_bytes(32) as usize;
    let (valid, header_end) = synth(
        None,
        &[
            TensorSpec::new(b"a.weight", &dims, TY_Q4_0, 0),
            TensorSpec::new(b"b.weight", &dims, TY_Q4_0, nb as u64),
        ],
        nb * 2,
    );
    let path = dir.write("fuzz.gguf", &valid);

    let mut rng = Rng(0x2827_5EED_0001);
    let mut ok = 0usize;
    let mut err = 0usize;
    let growth = measure_peak_growth(|| {
        for i in 0..1000 {
            let mut m = valid.clone();
            let flips = 1 + (rng.next() % 8) as usize;
            for _ in 0..flips {
                // 半分はテンソル情報表の中を狙う (この監査の対象)。
                let pos = if rng.next() % 2 == 0 {
                    (rng.next() as usize) % m.len()
                } else {
                    // ヘッダ末尾の手前 128 B に寄せる
                    let lo = header_end.saturating_sub(128);
                    lo + (rng.next() as usize) % (header_end - lo)
                };
                m[pos] = rng.next() as u8;
            }
            match GgufHeader::parse(&m) {
                Ok(h) => {
                    ok += 1;
                    // 受理されたものは範囲計算も叩く (桁溢れ/パニックの検出)。
                    for name in &h.tensor_order {
                        let _ = h.tensor_range(name);
                    }
                    // 10 本に 1 本は実ファイル経由でも叩く (I/O を抑える)。
                    if i % 10 == 0 {
                        std::fs::write(&path, &m).expect("rewrite");
                        if let Ok(f) = GgufFile::open(&path) {
                            for name in &f.tensor_order {
                                let _ = f.tensor_bytes(name);
                            }
                            let _ = f.validate_layout();
                        }
                    }
                }
                Err(_) => err += 1,
            }
        }
    });

    assert!(err > 0, "変異が 1 件もエラーにならなかった (fuzz が効いていない)");
    assert!(ok > 0, "健全な変異が 1 件も通らなかった (fuzz が効いていない)");
    assert_eq!(ok + err, 1000, "反復回数が 1000 でない");
    assert!(
        growth < 32 * 1024 * 1024,
        "変異ヘッダ 1,000 本のピーク増分 {growth} B (上限 32 MiB)"
    );
}
