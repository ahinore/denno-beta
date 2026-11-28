//! task 2657: `denno_engine::ple` の行 gather の境界監査。
//!
//! 対象は公開 API (`PleTable` / `PleNgram`) だけで、GPU / CUDA / 推論経路は
//! 通さない (CPU-only・決定的)。実モデルに依存しないよう、このファイル内で
//! 最小 GGUF を書いて検証する。
//!
//! 縛るもの:
//! - 並列 gather (`gather_rows_par`) と逐次 (`gather_rows`) のビット一致:
//!   `parts` を 0 / 1 / 行数 / 行数超 / `usize::MAX` に振り、重複・逆行・
//!   長い連続区間・`max_read` が 1 行未満の形でも値が変わらないこと。
//!   RAM 常駐 (`load_ram`) 経路でも同じであること。
//! - 空の行リスト: 空 `rows` + 空 `out` は両経路で `Ok` (no-op)、
//!   片方だけ空なら `Err`。`gather_many` の窓 0 個は空ベクタ、窓の中の
//!   空スライスは `Err`。
//! - 出力バッファ長: 不足 (1 要素 / 1 行) も過剰 (1 要素 / 1 行 / 2 倍) も
//!   両経路が `Err`。`parts` が行数を割り切る形 (task 2037 で zip 打ち切りが
//!   起きた形) を明示的に含める。
//! - 行 index の範囲外は読み出し前に `Err` (逐次は `out` を 1 要素も書かない)。
//! - 0 行・0 次元の表は `open` で拒否され、桁溢れする形状は `open` で
//!   拒否される (panic しない)。
//!
//! `cargo test --release -p denno-engine --test ple_quant_bounds_audit_2657`。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::ple::{PleNgram, PleTable, DEFAULT_MAX_READ, PLE_TABLE_NAME};

const ALIGN: usize = 32;

// GGUF メタデータ型 id
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

// ggml_type id
const TY_IQ4_NL: u32 = 20;

const ARCH: &str = "qwen4exp";
const EOS: u32 = 5;
const BLOCK: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;

// ---- 最小 GGUF の書き出し ----------------------------------------------------

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

enum Kv {
    Str(&'static str),
    U32(u32),
    ArrU64(Vec<u64>),
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::Str(s) => {
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                push_str(b, s);
            }
            Kv::U32(v) => {
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::ArrU64(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_U64.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
}

struct TensorSpec {
    name: &'static str,
    dims: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
}

/// 最小 GGUF (v3) を書き出す。データ部は 32 B 整列、テンソルは与えた順に並ぶ。
fn write_gguf(path: &Path, kvs: &[(&'static str, Kv)], tensors: &[TensorSpec]) {
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&((kvs.len() + 1) as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut head, k);
        v.write(&mut head);
    }
    push_str(&mut head, "general.alignment");
    Kv::U32(ALIGN as u32).write(&mut head);

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0usize;
    for t in tensors {
        offsets.push(cur);
        cur = align_up(cur + t.data.len(), ALIGN);
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        push_str(&mut head, t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.to_le_bytes());
        head.extend_from_slice(&(*off as u64).to_le_bytes());
    }

    let mut out = head;
    out.resize(align_up(out.len(), ALIGN), 0);
    for t in tensors {
        out.extend_from_slice(&t.data);
        out.resize(align_up(out.len(), ALIGN), 0);
    }
    std::fs::write(path, out).expect("テスト GGUF の書き出し");
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "denno_ple_bounds_2657_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 決定的な擬似乱数 (xorshift32)。
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed | 1)
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

fn iq4_nbytes(dim: usize, rows: usize) -> usize {
    (dim / BLOCK) * IQ4_NL_BLOCK_BYTES * rows
}

/// 合成 IQ4_NL 表。スケールは有限の f16 (1.0 / 0.5 / 0.25 / 2.0)。
fn synth_rows(dim: usize, rows: usize, seed: u32) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let scales: [u16; 4] = [0x3C00, 0x3800, 0x3400, 0x4000];
    let blocks = dim / BLOCK;
    let mut out = Vec::with_capacity(rows * blocks * IQ4_NL_BLOCK_BYTES);
    for _ in 0..rows {
        for _ in 0..blocks {
            let d = scales[(rng.next_u32() & 3) as usize];
            out.extend_from_slice(&d.to_le_bytes());
            for _ in 0..16 {
                out.push((rng.next_u32() & 0xff) as u8);
            }
        }
    }
    assert_eq!(out.len(), iq4_nbytes(dim, rows));
    out
}

// ---- PLE メタデータと表 ------------------------------------------------------

struct Cfg {
    n_gram: u32,
    per_gram: u32,
    eos: u32,
    n_dim: u32,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    vocabs: Vec<u64>,
}

impl Cfg {
    /// n_gram = 3 / per_gram = 4 (n_heads = 8) / offset = 8h / vocab = 8。
    fn small(n_dim: u32) -> Self {
        Cfg {
            n_gram: 3,
            per_gram: 4,
            eos: EOS,
            n_dim,
            mult: vec![1, 2, 3],
            offsets: (0..8).map(|h| h * 8).collect(),
            vocabs: vec![8; 8],
        }
    }

    fn kvs(&self) -> Vec<(&'static str, Kv)> {
        vec![
            ("general.architecture", Kv::Str(ARCH)),
            ("qwen4exp.ple.layers", Kv::ArrU64(vec![1])),
            ("qwen4exp.ple.ngram_size", Kv::U32(self.n_gram)),
            ("qwen4exp.ple.heads_per_ngram", Kv::U32(self.per_gram)),
            ("qwen4exp.ple.eos_token_id", Kv::U32(self.eos)),
            (
                "qwen4exp.embedding_length_per_layer_input",
                Kv::U32(self.n_dim),
            ),
            (
                "qwen4exp.ple.layer_multipliers",
                Kv::ArrU64(self.mult.clone()),
            ),
            (
                "qwen4exp.ple.head_offsets",
                Kv::ArrU64(self.offsets.clone()),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                Kv::ArrU64(self.vocabs.clone()),
            ),
        ]
    }
}

/// メタデータ + 表テンソルを書いた GGUF を開く。
fn open_cfg(tag: &str, cfg: &Cfg, rows: usize, seed: u32) -> (TempDir, GgufFile) {
    let dir = TempDir::new(tag);
    let path = dir.path("ple.gguf");
    let data = synth_rows(cfg.n_dim as usize, rows, seed);
    write_gguf(
        &path,
        &cfg.kvs(),
        &[TensorSpec {
            name: PLE_TABLE_NAME,
            dims: vec![cfg.n_dim as u64, rows as u64],
            ty: TY_IQ4_NL,
            data,
        }],
    );
    let f = GgufFile::open(&path).expect("open gguf");
    (dir, f)
}

fn table_of(f: &GgufFile) -> PleTable {
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    PleTable::open(&tref, f).expect("PleTable::open")
}

fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さが違う");
    for i in 0..a.len() {
        assert_eq!(
            a[i].to_bits(),
            b[i].to_bits(),
            "{what}: 要素 {i} が違う ({} vs {})",
            a[i],
            b[i]
        );
    }
}

// ---- 1. 並列 / 逐次 / RAM のビット一致 --------------------------------------

/// `parts` をいくら振っても `gather_rows` とビット一致すること。
///
/// 行順は「重複・逆行・長い連続区間・単発」を混ぜる。連続区間は
/// `max_rows_per_read` の境界 (まとめ読みの分割) を通し、重複は run を切る。
#[test]
fn parallel_gather_matches_sequential_across_parts() {
    let dim = 160usize;
    let rows = 64usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f) = open_cfg("parts", &cfg, rows, 0x2657_0001);
    let table = table_of(&f);

    let mut long_run: Vec<u32> = (0..rows as u32).collect();
    long_run.extend(0..8); // 末尾の重複は run を切る
    let mut rng = Rng::new(0x2657_2657);
    let mut random: Vec<u32> = (0..96).map(|_| rng.next_u32() % rows as u32).collect();
    random.extend([0, 0, 63, 63, 63, 1, 2, 3]);

    let orders: Vec<(&str, Vec<u32>)> = vec![
        ("empty", Vec::new()),
        ("single", vec![7]),
        ("pair", vec![0, 63]),
        ("dup", vec![5, 5, 5, 5]),
        ("reverse", (0..rows as u32).rev().collect()),
        ("long_run", long_run),
        ("random", random),
    ];

    for (name, order) in &orders {
        let mut base = vec![0f32; order.len() * dim];
        table.gather_rows(order, &mut base).expect("gather_rows");

        for parts in [
            0usize,
            1,
            2,
            3,
            5,
            7,
            8,
            16,
            32,
            63,
            64,
            65,
            1000,
            usize::MAX,
        ] {
            let mut par = vec![f32::NAN; order.len() * dim];
            table
                .gather_rows_par(order, &mut par, parts)
                .unwrap_or_else(|e| panic!("{name}: parts={parts} がエラー: {e}"));
            assert_bits_eq(&base, &par, &format!("{name} parts={parts}"));
        }
    }
}

/// `max_read` が 1 行未満でも、並列 / 逐次が一致すること。
///
/// `max_rows_per_read` は `max(1)` なので 1 行だけは `row_bytes` を読む
/// (`gather_rows` のドキュメントの例外)。分割単位が変わっても値は不変。
#[test]
fn parallel_gather_matches_sequential_for_small_max_read() {
    let dim = 160usize;
    let rows = 32usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f) = open_cfg("maxread", &cfg, rows, 0x2657_0002);
    let row_bytes = table_of(&f).row_bytes();

    let order: Vec<u32> = vec![0, 1, 2, 3, 31, 30, 29, 7, 7, 15];
    let want = order.len() * dim;

    for limit in [
        1usize,
        2,
        row_bytes - 1,
        row_bytes,
        row_bytes + 1,
        2 * row_bytes + 1,
    ] {
        let mut seq_t = table_of(&f);
        seq_t.set_max_read(limit).expect("set_max_read");
        let mut base = vec![0f32; want];
        seq_t.gather_rows(&order, &mut base).expect("gather_rows");

        for parts in [2usize, 3, 8, 10, 1000] {
            let mut par_t = table_of(&f);
            par_t.set_max_read(limit).expect("set_max_read");
            let mut par = vec![f32::NAN; want];
            par_t
                .gather_rows_par(&order, &mut par, parts)
                .expect("gather_rows_par");
            assert_bits_eq(&base, &par, &format!("max_read={limit} parts={parts}"));
        }
    }

    // 既定の上限も壊していないこと。
    assert_eq!(table_of(&f).max_read(), DEFAULT_MAX_READ);
}

/// RAM 常駐経路 (`load_ram`) でも並列 / 逐次がビット一致すること。
#[test]
fn ram_resident_gather_matches_pread_in_parallel() {
    let dim = 160usize;
    let rows = 64usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f) = open_cfg("ram", &cfg, rows, 0x2657_0003);
    let mut ram = table_of(&f);
    let total = ram.nbytes();
    assert_eq!(ram.load_ram().expect("load_ram"), total);
    assert!(ram.has_ram(), "load_ram の後に RAM コピーが無い");

    let order: Vec<u32> = (0..rows as u32)
        .map(|i| (i * 37 + 11) % rows as u32)
        .collect();
    let want = order.len() * dim;

    let mut base = vec![0f32; want];
    ram.gather_rows(&order, &mut base)
        .expect("gather_rows (RAM)");
    for parts in [1usize, 2, 7, 16, 64, 1000] {
        let mut par = vec![f32::NAN; want];
        ram.gather_rows_par(&order, &mut par, parts)
            .expect("gather_rows_par (RAM)");
        assert_bits_eq(&base, &par, &format!("RAM parts={parts}"));
    }

    // pread 経路 (RAM を持たない表) と同じ値。
    let pread = table_of(&f);
    assert!(!pread.has_ram());
    let mut seq = vec![0f32; want];
    pread
        .gather_rows(&order, &mut seq)
        .expect("gather_rows (pread)");
    assert_bits_eq(&seq, &base, "RAM vs pread");
}

// ---- 2. 空の行リスト --------------------------------------------------------

/// 空 `rows` + 空 `out` は両経路で no-op、片方だけ空なら `Err`。
#[test]
fn empty_row_lists_are_noops_but_mismatch_is_rejected() {
    let dim = 160usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f) = open_cfg("empty", &cfg, 64, 0x2657_0004);
    let table = table_of(&f);

    // 空 + 空: parts をいくら振っても Ok (panic しない)。
    for parts in [0usize, 1, 2, 3, 16, 1000, usize::MAX] {
        table
            .gather_rows_par(&[], &mut [], parts)
            .unwrap_or_else(|e| panic!("空 gather_rows_par parts={parts} がエラー: {e}"));
    }
    table.gather_rows(&[], &mut []).expect("空 gather_rows");

    // 空 rows + 非空 out は Err。
    let mut one = vec![0f32; 1];
    let e = table
        .gather_rows(&[], &mut one)
        .expect_err("空 rows + 非空 out が通った");
    assert!(e.to_string().contains("一致しない"), "{e}");
    let e = table
        .gather_rows_par(&[], &mut one, 2)
        .expect_err("空 rows + 非空 out (par) が通った");
    assert!(e.to_string().contains("一致しない"), "{e}");

    // 非空 rows + 空 out は Err。
    let e = table
        .gather_rows(&[0], &mut [])
        .expect_err("非空 rows + 空 out が通った");
    assert!(e.to_string().contains("一致しない"), "{e}");
    let e = table
        .gather_rows_par(&[0], &mut [], 4)
        .expect_err("非空 rows + 空 out (par) が通った");
    assert!(e.to_string().contains("一致しない"), "{e}");

    // `gather_many`: 窓 0 個は空ベクタ、窓の中の空スライスは Err。
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let none: Vec<&[u32]> = Vec::new();
    let out = ng.gather_many(&table, &none).expect("窓 0 個");
    assert!(out.is_empty(), "窓 0 個の出力が空でない");

    let with_empty: Vec<&[u32]> = vec![&[1u32][..], &[][..]];
    let e = ng
        .gather_many(&table, &with_empty)
        .expect_err("空の窓が通った");
    assert!(e.to_string().contains("空"), "{e}");
}

// ---- 3. 出力バッファ長の過不足 ----------------------------------------------

/// 不足 / 過剰の `out` を両経路が拒否すること。
///
/// `parts` が行数を割り切る形 (2/2, 4/2, 4/4) は、task 2037 で
/// `par_chunks_mut` と `rows.par_chunks` の zip が短い側で打ち切られ、
/// 過剰な `out` を書かずに `Ok` を返していた形そのもの。
#[test]
fn output_buffer_size_guard_rejects_short_and_long() {
    let dim = 160usize;
    let rows = 64usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f) = open_cfg("olen", &cfg, rows, 0x2657_0005);
    let table = table_of(&f);

    for (n_rows, parts) in [(2usize, 2usize), (4, 2), (4, 4), (9, 3), (16, 1), (16, 5)] {
        let order: Vec<u32> = (0..n_rows as u32).collect();
        let want = n_rows * dim;

        // 正しい長さだけが通る。
        let mut ok = vec![0f32; want];
        table
            .gather_rows(&order, &mut ok)
            .expect("gather_rows (正)");
        table
            .gather_rows_par(&order, &mut ok, parts)
            .expect("gather_rows_par (正)");

        for bad_len in [want - 1, want - dim, want + 1, want + dim, 2 * want] {
            let mut out = vec![f32::NAN; bad_len];
            let e = table
                .gather_rows(&order, &mut out)
                .expect_err("gather_rows が長さ不一致を通した");
            assert!(e.to_string().contains("一致しない"), "{e}");

            let e = table
                .gather_rows_par(&order, &mut out, parts)
                .expect_err("gather_rows_par が長さ不一致を通した");
            assert!(e.to_string().contains("一致しない"), "{e}");

            // 拒否したのに書いていないこと (誤った部分書き込みを残さない)。
            assert!(
                out.iter().all(|v| v.is_nan()),
                "n_rows={n_rows} parts={parts} bad_len={bad_len}: Err なのに out を書いた"
            );
        }
    }
}

// ---- 4. 行 index の範囲外 ---------------------------------------------------

/// 範囲外 index は読み出し前に `Err`。逐次は `out` を 1 要素も書かない。
#[test]
fn out_of_range_rows_error_before_reading() {
    let dim = 160usize;
    let rows = 16usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f) = open_cfg("oor", &cfg, rows, 0x2657_0006);
    let table = table_of(&f);

    for bad in [rows as u32, rows as u32 + 1, u32::MAX] {
        for pos in [0usize, 1, rows - 1] {
            let mut order: Vec<u32> = (0..rows as u32).collect();
            order[pos] = bad;

            let mut out = vec![f32::NAN; rows * dim];
            let e = table
                .gather_rows(&order, &mut out)
                .expect_err("範囲外 index が通った");
            assert!(e.to_string().contains("範囲外"), "{e}");
            assert!(
                out.iter().all(|v| v.is_nan()),
                "bad={bad} pos={pos}: Err なのに out を書いた"
            );

            for parts in [1usize, 2, 4, 16, 1000] {
                let mut par = vec![f32::NAN; rows * dim];
                let e = table
                    .gather_rows_par(&order, &mut par, parts)
                    .expect_err("範囲外 index が並列版を通った");
                assert!(e.to_string().contains("範囲外"), "parts={parts}: {e}");
            }
        }
    }
}

// ---- 5. 0 行 / 0 次元 / 桁溢れの形状 ----------------------------------------

/// 0 行・0 次元の表は `open` で拒否され、桁溢れ形状も panic せず拒否される。
#[test]
fn zero_row_zero_dim_and_overflowing_shapes_are_rejected() {
    // 5a. 行数 0。
    {
        let dir = TempDir::new("rows0");
        let path = dir.path("m.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![160, 0],
                ty: TY_IQ4_NL,
                data: Vec::new(),
            }],
        );
        let f = GgufFile::open(&path).expect("open gguf");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("0 行の表が開けた");
        assert!(e.to_string().contains('0'), "{e}");
    }

    // 5b. 次元 0 (行数は非 0)。
    for dims in [vec![0u64, 4], vec![0, 0]] {
        let dir = TempDir::new("dim0");
        let path = dir.path("m.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims,
                ty: TY_IQ4_NL,
                data: Vec::new(),
            }],
        );
        match GgufFile::open(&path) {
            Err(_) => {}
            Ok(f) => {
                let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
                assert!(PleTable::open(&tref, &f).is_err(), "0 次元の表が開けた");
            }
        }
    }

    // 5c. `n_rows * row_bytes` が u64 を溢れる形状 ([32, u64::MAX])。
    //     `GgufFile::open` か `PleTable::open` のどちらかで必ず Err。
    {
        let dir = TempDir::new("ovf");
        let path = dir.path("m.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![32, u64::MAX],
                ty: TY_IQ4_NL,
                data: vec![0u8; iq4_nbytes(32, 1)],
            }],
        );
        match GgufFile::open(&path) {
            Err(_) => {}
            Ok(f) => {
                let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
                assert!(
                    PleTable::open(&tref, &f).is_err(),
                    "桁溢れする形状の表が開けた"
                );
            }
        }
    }

    // 5d. 宣言した行数よりデータが短い表 (行の会計が閉じない)。
    {
        let dir = TempDir::new("trunc");
        let path = dir.path("m.gguf");
        let data = synth_rows(160, 4, 0x2657_0007);
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![160, 64],
                ty: TY_IQ4_NL,
                data,
            }],
        );
        match GgufFile::open(&path) {
            Err(_) => {}
            Ok(f) => {
                let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
                assert!(PleTable::open(&tref, &f).is_err(), "データ不足の表が開けた");
            }
        }
    }

    // 5e. `set_max_read` の境界 (0 と 64 KiB 超は拒否、上限ちょうどは通る)。
    {
        let cfg = Cfg::small(160);
        let (_dir, f) = open_cfg("maxread_limits", &cfg, 8, 0x2657_0008);
        let mut t = table_of(&f);
        assert!(t.set_max_read(0).is_err(), "max_read=0 が通った");
        assert!(
            t.set_max_read(DEFAULT_MAX_READ + 1).is_err(),
            "max_read=64KiB+1 が通った"
        );
        t.set_max_read(DEFAULT_MAX_READ)
            .expect("max_read=64KiB は通るべき");
        assert_eq!(t.max_read(), DEFAULT_MAX_READ);
    }
}
