//! P1794: `denno_engine::ple` の境界・決定性エッジテスト (CPU のみ)。
//!
//! 実モデルに依存しないよう、このファイル内で最小 GGUF を書いて検証する。
//! GPU / CUDA / 推論経路は一切通さない。
//!
//! 対象は公開 API の `PleNgram` / `PleTable` だけで、`src/` は変更しない。
//! 既存の `ple_ngram.rs` / `ple_ssd.rs` が「実データの手計算ベクトル」「gather の
//! ビット一致」を見ているのに対し、ここでは次を固定する:
//!
//! - トークン ID の境界 (0 / eos 近傍 / 語彙外 / u32::MAX) と、トークン ID を
//!   検証しないという既存仕様 (行 index だけがヘッド範囲に丸められる)
//! - 空スライス・1 トークン・履歴不足の窓
//! - n-gram 長 / ヘッド数 / 次元 / アラインメントの上下限
//! - 零サイズ・壊れた設定が panic せず `Err` になること
//! - 繰り返し呼び出しの決定性と、通常入力で NaN/Inf が出ないこと
//!
//! 期待値は手計算 (乗数 [1, 2, 3]、offset = 4h、vocab = 4 の合成設定) を直書きする。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::kquant::{dequant_row, GgmlType};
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
const N_DIM: usize = 160;
const BLOCK: usize = 32;

// ---- 最小 GGUF の書き出し ----------------------------------------------------

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// メタデータ 1 個分。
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
        let p =
            std::env::temp_dir().join(format!("denno_ple_edge_{tag}_{}_{n}", std::process::id()));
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

/// 決定的な擬似乱数 (xorshift32)。外部クレートに依存しない。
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

/// GGUF 側の計算規則に合わせた IQ4_NL のバイト数。
///
/// 要素数が 0 のとき gguf は `ne.max(1)` を使うので 18 B になる。
fn iq4_nbytes(dim: usize, rows: usize) -> usize {
    let ne = (dim * rows).max(1);
    (ne / BLOCK) * 18 + if ne % BLOCK != 0 { 18 } else { 0 }
}

fn synth_rows(dim: usize, rows: usize, seed: u32) -> Vec<u8> {
    assert_eq!(dim % BLOCK, 0, "合成表の次元はブロック長の倍数");
    let row_bytes = (dim / BLOCK) * 18;
    let mut rng = Rng::new(seed);
    let scales: [u16; 4] = [0x3C00, 0x3800, 0x3400, 0x4000]; // 1.0, 0.5, 0.25, 2.0
    let mut out = Vec::with_capacity(rows * row_bytes);
    for _ in 0..rows {
        for _ in 0..(dim / BLOCK) {
            let d = scales[(rng.next_u32() & 3) as usize];
            out.extend_from_slice(&d.to_le_bytes());
            for _ in 0..16 {
                out.push((rng.next_u32() & 0xff) as u8);
            }
        }
    }
    assert_eq!(out.len(), rows * row_bytes);
    out
}

// ---- 設定の組み立て ----------------------------------------------------------

/// PLE の合成メタデータ。キーは実ファイルと同じ名前を使う。
struct PleCfg {
    n_gram: u32,
    per_gram: u32,
    eos: u32,
    n_dim: u32,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    vocabs: Vec<u64>,
}

impl PleCfg {
    /// 乗数 [1,2,3]、offset = 4h、vocab = 4 (n_heads = 16、最大行 63)。
    fn small() -> Self {
        PleCfg {
            n_gram: 3,
            per_gram: 8,
            eos: EOS,
            n_dim: N_DIM as u32,
            mult: vec![1, 2, 3],
            offsets: (0..16).map(|h| h * 4).collect(),
            vocabs: vec![4; 16],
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

fn set_kv(kvs: &mut [(&'static str, Kv)], key: &str, v: Kv) {
    for (k, slot) in kvs.iter_mut() {
        if *k == key {
            *slot = v;
            return;
        }
    }
    panic!("{key} が無い");
}

fn open_cfg(
    tag: &str,
    cfg: &PleCfg,
    rows: Option<usize>,
    seed: u32,
) -> (TempDir, GgufFile, Vec<u8>) {
    let dir = TempDir::new(tag);
    let path = dir.path("ple.gguf");
    let (tensors, data) = match rows {
        Some(r) => {
            let data = synth_rows(cfg.n_dim as usize, r, seed);
            (
                vec![TensorSpec {
                    name: PLE_TABLE_NAME,
                    dims: vec![cfg.n_dim as u64, r as u64],
                    ty: TY_IQ4_NL,
                    data: data.clone(),
                }],
                data,
            )
        }
        None => (Vec::new(), Vec::new()),
    };
    write_gguf(&path, &cfg.kvs(), &tensors);
    let f = GgufFile::open(&path).expect("open gguf");
    (dir, f, data)
}

fn table_of(f: &GgufFile) -> PleTable {
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    PleTable::open(&tref, f).expect("PleTable::open")
}

/// 乗数 [1,2,3]・offset 4h・vocab 4 の合成設定で、n=2 の mixed と n=3 の mixed から
/// 16 ヘッド分の行 index を手計算する。
fn expected_rows(mixed2: u64, mixed3: u64) -> Vec<i32> {
    let mut out = Vec::with_capacity(16);
    for h in 0..8u64 {
        out.push((mixed2 % 4 + h * 4) as i32);
    }
    for h in 8..16u64 {
        out.push((mixed3 % 4 + h * 4) as i32);
    }
    out
}

// ---- 1. トークン ID の境界 ----------------------------------------------------

/// トークン ID は検証されない (語彙外・u32::MAX も決定的にハッシュへ入る)。
///
/// 既存仕様: `indices` が見るのは eos の位置だけで、行 index は
/// `mixed % vocab[h] + offset[h]` でヘッド範囲へ丸められる。ここでは 0 /
/// eos 近傍 / u32::MAX を同じ設定で通し、手計算の行と一致することを固定する。
#[test]
fn token_id_boundaries_are_hashed_without_validation() {
    let cfg = PleCfg::small();
    let (_d, f, _data) = open_cfg("tok_bounds", &cfg, Some(64), 0x1111_2222);
    let ng = PleNgram::from_meta(&f).expect("from_meta");

    // ctx=[0]: c=[0,eos,eos]
    //   mixed2 = 0*1 ^ 5*2 = 10  -> 10%4 = 2
    //   mixed3 = 10 ^ 5*3 = 5    -> 5%4 = 1
    assert_eq!(
        ng.indices(&[0]).expect("indices"),
        expected_rows(10, 5),
        "トークン 0"
    );

    // ctx=[u32::MAX, 0]: c=[MAX,0,eos]
    //   mixed2 = MAX*1 ^ 0 = 4294967295 -> 3
    //   mixed3 = MAX ^ 5*3 = 4294967280 -> 0
    assert_eq!(
        ng.indices(&[u32::MAX, 0]).expect("indices"),
        expected_rows(4_294_967_295, 4_294_967_280),
        "語彙外 (u32::MAX) のトークン"
    );

    // ctx=[u32::MAX, u32::MAX]: c=[MAX,MAX,eos]
    //   mixed2 = MAX ^ (MAX*2) = 0x1_0000_0001 = 4294967297 -> 1
    //   mixed3 = 4294967297 ^ 15 = 4294967310 -> 2
    assert_eq!(
        ng.indices(&[u32::MAX, u32::MAX]).expect("indices"),
        expected_rows(4_294_967_297, 4_294_967_310),
        "全要素が語彙外でも決定的"
    );

    // eos の前後 (EOS-1 / EOS / EOS+1) は別の窓として通る。
    let before = ng.indices(&[EOS - 1]).expect("indices");
    let at = ng.indices(&[EOS]).expect("indices");
    let after = ng.indices(&[EOS + 1]).expect("indices");
    for v in [&before, &at, &after] {
        assert_eq!(v.len(), 16);
        for (h, &r) in v.iter().enumerate() {
            let lo = (h * 4) as i32;
            assert!(
                r >= lo && r < lo + 4,
                "ヘッド {h}: index {r} が [{lo}, {}) の外",
                lo + 4
            );
        }
    }
    assert_ne!(before, at, "eos は ctx[0] でも別のハッシュになる");
    assert_ne!(at, after);

    // 同じ入力の繰り返しは同じ結果 (決定性)。
    for _ in 0..8 {
        assert_eq!(
            ng.indices(&[u32::MAX, 0]).expect("indices"),
            ng.indices(&[u32::MAX, 0]).expect("indices")
        );
    }
}

// ---- 2. 空・1 トークン・履歴不足の窓 -----------------------------------------

#[test]
fn empty_single_and_short_windows() {
    let cfg = PleCfg::small();
    let (_d, f, _data) = open_cfg("windows", &cfg, Some(64), 0x3333_4444);
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let ple = table_of(&f);

    // 空の窓は panic せずエラー。
    let e = ng.indices(&[]).expect_err("空 ctx はエラー");
    assert!(e.to_string().contains("ctx"), "{e}");
    let e = ng.gather(&ple, &[]).expect_err("空 ctx の gather はエラー");
    assert!(e.to_string().contains("ctx"), "{e}");
    let e = ng
        .gather_many(&ple, &[&[7u32], &[]])
        .expect_err("空の窓を含むまとめ引きはエラー");
    assert!(e.to_string().contains("ctx"), "{e}");

    // 履歴不足の古い側は eos で埋められる。
    let one = ng.indices(&[7]).expect("indices");
    assert_eq!(one, ng.indices(&[7, EOS]).expect("indices"));
    assert_eq!(one, ng.indices(&[7, EOS, EOS]).expect("indices"));

    // 1 トークンの gather は 16 * n_dim を返し、有限値だけ。
    let g1 = ng.gather(&ple, &[7]).expect("gather");
    assert_eq!(g1.len(), 16 * N_DIM);
    assert!(g1.iter().all(|v| v.is_finite()), "1 トークンで非有限値");
    let g2 = ng.gather(&ple, &[7, EOS]).expect("gather");
    assert_eq!(g1.len(), g2.len());
    for i in 0..g1.len() {
        assert_eq!(g1[i].to_bits(), g2[i].to_bits(), "要素 {i}");
    }

    // ctx[0] が eos でもカットしない。n=2 の 8 個は [eos,2] と同じで、
    // n=3 の 8 個だけが [eos,2] (= c[2]=eos) と変わる。
    let a = ng.indices(&[EOS, 2]).expect("indices");
    let b = ng.indices(&[EOS, 2, 3]).expect("indices");
    assert_eq!(&a[..8], &b[..8], "ctx[0]=eos は n=2 ではカットされない");
    assert_ne!(&a[8..], &b[8..], "n=3 は 3 番目のトークンを見る");
}

// ---- 3. n-gram 長・ヘッド数の上下限 ------------------------------------------

#[test]
fn ngram_size_and_head_count_boundaries() {
    // n_gram = 2 (最小)。n_heads = per_gram = 4。
    let cfg = PleCfg {
        n_gram: 2,
        per_gram: 4,
        eos: EOS,
        n_dim: 32,
        mult: vec![1, 2],
        offsets: vec![0, 8, 16, 24],
        vocabs: vec![8; 4],
    };
    let (_d, f, data) = open_cfg("ng2", &cfg, Some(32), 0x5555_6666);
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    assert_eq!(ng.n_gram(), 2);
    assert_eq!(ng.n_heads(), 4);
    // ctx=[3,4]: mixed = 3 ^ 8 = 11 -> 11%8 = 3 -> 行 3, 11, 19, 27
    assert_eq!(ng.indices(&[3, 4]).expect("indices"), vec![3, 11, 19, 27]);
    let ple = table_of(&f);
    let out = ng.gather(&ple, &[3, 4]).expect("gather");
    assert_eq!(out.len(), 4 * 32);
    for (h, &r) in [3usize, 11, 19, 27].iter().enumerate() {
        let want = dequant_row(GgmlType::IQ4Nl, &data[r * 18..(r + 1) * 18], 32);
        for d in 0..32 {
            assert_eq!(
                out[h * 32 + d].to_bits(),
                want[d].to_bits(),
                "ヘッド {h} 次元 {d}"
            );
        }
    }

    // n_gram = 32 (上限)。per_gram = 1 なので n_heads = 31。
    let cfg32 = PleCfg {
        n_gram: 32,
        per_gram: 1,
        eos: EOS,
        n_dim: N_DIM as u32,
        mult: (1..=32).map(|x| x as u64).collect(),
        offsets: vec![0; 31],
        vocabs: vec![64; 31],
    };
    let (_d32, f32, _) = open_cfg("ng32", &cfg32, None, 0);
    let ng32 = PleNgram::from_meta(&f32).expect("from_meta (n_gram=32)");
    assert_eq!(ng32.n_heads(), 31);
    let idx = ng32.indices(&[1, 2, 3]).expect("indices");
    assert_eq!(idx.len(), 31);
    assert!(idx.iter().all(|&r| (0..64).contains(&r)));
    assert_eq!(idx, ng32.indices(&[1, 2, 3]).expect("indices"));

    // 上限外はエラー。
    let mut bad = cfg32.kvs();
    set_kv(&mut bad, "qwen4exp.ple.ngram_size", Kv::U32(33));
    let dir = TempDir::new("ng33");
    let path = dir.path("m.gguf");
    write_gguf(&path, &bad, &[]);
    let f = GgufFile::open(&path).expect("open");
    let e = PleNgram::from_meta(&f).expect_err("n_gram=33 はエラー");
    assert!(e.to_string().contains("上限"), "{e}");

    for ng_bad in [0u32, 1] {
        let mut kvs = PleCfg::small().kvs();
        set_kv(&mut kvs, "qwen4exp.ple.ngram_size", Kv::U32(ng_bad));
        let dir = TempDir::new("ng_small");
        let path = dir.path("m.gguf");
        write_gguf(&path, &kvs, &[]);
        let f = GgufFile::open(&path).expect("open");
        let e = PleNgram::from_meta(&f).expect_err("n_gram < 2 はエラー");
        assert!(e.to_string().contains("ngram_size"), "{e}");
    }

    // per_gram = 0 はエラー。
    let mut kvs = PleCfg::small().kvs();
    set_kv(&mut kvs, "qwen4exp.ple.heads_per_ngram", Kv::U32(0));
    let dir = TempDir::new("pg0");
    let path = dir.path("m.gguf");
    write_gguf(&path, &kvs, &[]);
    let f = GgufFile::open(&path).expect("open");
    let e = PleNgram::from_meta(&f).expect_err("per_gram=0 はエラー");
    assert!(e.to_string().contains("heads_per_ngram"), "{e}");

    // n_heads の上限 4096 ちょうどは通り、4098 は弾く。
    let max_cfg = PleCfg {
        n_gram: 3,
        per_gram: 2048,
        eos: EOS,
        n_dim: N_DIM as u32,
        mult: vec![1, 2, 3],
        offsets: vec![0; 4096],
        vocabs: vec![1; 4096],
    };
    let (_dm, fm, _) = open_cfg("heads_max", &max_cfg, None, 0);
    let ngm = PleNgram::from_meta(&fm).expect("n_heads=4096 は通る");
    assert_eq!(ngm.n_heads(), 4096);
    let all = ngm.indices(&[7, 8, 9]).expect("indices");
    assert_eq!(all.len(), 4096);
    assert!(
        all.iter().all(|&r| r == 0),
        "vocab=1, offset=0 なので全行 0"
    );

    let over_cfg = PleCfg {
        per_gram: 2049,
        offsets: Vec::new(),
        vocabs: Vec::new(),
        ..max_cfg
    };
    let (_do, fo, _) = open_cfg("heads_over", &over_cfg, None, 0);
    let e = PleNgram::from_meta(&fo).expect_err("n_heads=4098 はエラー");
    assert!(e.to_string().contains("n_heads"), "{e}");
}

// ---- 4. 次元・アラインメントの境界 --------------------------------------------

#[test]
fn dimension_alignment_boundaries() {
    // 最小の 1 ブロック (n_dim = 32, row_bytes = 18) は通り、値も一致する。
    let cfg32 = PleCfg {
        n_gram: 2,
        per_gram: 4,
        eos: EOS,
        n_dim: 32,
        mult: vec![1, 2],
        offsets: vec![0, 8, 16, 24],
        vocabs: vec![8; 4],
    };
    let (_d, f, _) = open_cfg("dim32", &cfg32, Some(32), 0x7777_8888);
    let ple = table_of(&f);
    assert_eq!(ple.n_dim(), 32);
    assert_eq!(ple.row_bytes(), 18);
    assert_eq!(ple.nbytes(), (32 * 18) as u64);

    // 2 ブロック (n_dim = 64, row_bytes = 36) も通る。
    let cfg64 = PleCfg {
        n_dim: 64,
        ..PleCfg::small()
    };
    let (_d64, f64, data64) = open_cfg("dim64", &cfg64, Some(64), 0x9999_aaaa);
    let ng64 = PleNgram::from_meta(&f64).expect("from_meta");
    let ple64 = table_of(&f64);
    assert_eq!(ple64.row_bytes(), 36);
    let idx = ng64.indices(&[7, 8, 9]).expect("indices");
    let out = ng64.gather(&ple64, &[7, 8, 9]).expect("gather");
    assert_eq!(out.len(), 16 * 64);
    for (h, &r) in idx.iter().enumerate() {
        let want = dequant_row(
            GgmlType::IQ4Nl,
            &data64[r as usize * 36..(r as usize + 1) * 36],
            64,
        );
        for d in 0..64 {
            assert_eq!(
                out[h * 64 + d].to_bits(),
                want[d].to_bits(),
                "ヘッド {h} 次元 {d}"
            );
        }
    }

    // ブロック長の倍数でない次元は PleTable::open が弾く (行境界がブロック境界に乗らない)。
    for dim in [31usize, 33] {
        let dir = TempDir::new("dim_odd");
        let path = dir.path("m.gguf");
        let rows = 2usize;
        let nbytes = iq4_nbytes(dim, rows);
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![dim as u64, rows as u64],
                ty: TY_IQ4_NL,
                data: vec![0u8; nbytes],
            }],
        );
        let f = GgufFile::open(&path).expect("open");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("次元が倍数でないのでエラー");
        assert!(e.to_string().contains("倍数"), "dim={dim}: {e}");
    }

    // n_dim = 0 はメタデータ段階で弾く。
    let zero_dim = PleCfg {
        n_dim: 0,
        ..PleCfg::small()
    };
    let (_dz, fz, _) = open_cfg("dim0", &zero_dim, None, 0);
    let e = PleNgram::from_meta(&fz).expect_err("n_dim=0 はエラー");
    assert!(
        e.to_string().contains("embedding_length_per_layer_input"),
        "{e}"
    );

    // 表の次元 0 も PleTable::open が弾く。
    let dir = TempDir::new("dim0_table");
    let path = dir.path("m.gguf");
    write_gguf(
        &path,
        &[("general.architecture", Kv::Str(ARCH))],
        &[TensorSpec {
            name: PLE_TABLE_NAME,
            dims: vec![0, 32],
            ty: TY_IQ4_NL,
            data: vec![0u8; iq4_nbytes(0, 32)],
        }],
    );
    let f = GgufFile::open(&path).expect("open");
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    let e = PleTable::open(&tref, &f).expect_err("次元 0 の表はエラー");
    assert!(e.to_string().contains("次元に 0"), "{e}");
}

// ---- 5. 零サイズ・壊れた設定は panic せず Err ---------------------------------

#[test]
fn zero_and_malformed_configs_error_without_panic() {
    let base = PleCfg::small();

    // layers が空。
    let mut kvs = base.kvs();
    set_kv(&mut kvs, "qwen4exp.ple.layers", Kv::ArrU64(Vec::new()));
    let dir = TempDir::new("layers_empty");
    let path = dir.path("m.gguf");
    write_gguf(&path, &kvs, &[]);
    let f = GgufFile::open(&path).expect("open");
    let e = PleNgram::from_meta(&f).expect_err("layers 空はエラー");
    assert!(e.to_string().contains("1 個だけ"), "{e}");

    // layer_multipliers が空 / 個数不一致。
    for mult in [Vec::new(), vec![1, 2]] {
        let cfg = PleCfg {
            mult,
            ..PleCfg::small()
        };
        let (_d, f, _) = open_cfg("mult_bad", &cfg, None, 0);
        let e = PleNgram::from_meta(&f).expect_err("mult の個数不一致はエラー");
        assert!(e.to_string().contains("layer_multipliers"), "{e}");
    }

    // head_offsets / head_vocab_sizes の個数不一致。
    let cfg = PleCfg {
        offsets: vec![0; 15],
        ..PleCfg::small()
    };
    let (_d, f, _) = open_cfg("off_bad", &cfg, None, 0);
    let e = PleNgram::from_meta(&f).expect_err("offsets の個数不一致はエラー");
    assert!(e.to_string().contains("head_offsets"), "{e}");

    let cfg = PleCfg {
        vocabs: vec![4; 17],
        ..PleCfg::small()
    };
    let (_d, f, _) = open_cfg("voc_bad", &cfg, None, 0);
    let e = PleNgram::from_meta(&f).expect_err("vocabs の個数不一致はエラー");
    assert!(e.to_string().contains("head_vocab_sizes"), "{e}");

    // vocab = 0 はそのヘッド番号付きで弾く。
    let mut vocabs = vec![4; 16];
    vocabs[0] = 0;
    let cfg = PleCfg {
        vocabs,
        ..PleCfg::small()
    };
    let (_d, f, _) = open_cfg("voc_zero", &cfg, None, 0);
    let e = PleNgram::from_meta(&f).expect_err("vocab=0 はエラー");
    assert!(e.to_string().contains("head_vocab_sizes[0]"), "{e}");

    // offset + vocab が i32 を超える。
    let mut offsets = vec![0u64; 16];
    offsets[0] = i32::MAX as u64;
    let cfg = PleCfg {
        offsets,
        ..PleCfg::small()
    };
    let (_d, f, _) = open_cfg("i32_over", &cfg, None, 0);
    let e = PleNgram::from_meta(&f).expect_err("i32 超過はエラー");
    assert!(e.to_string().contains("i32"), "{e}");

    // 表テンソルがある場合、ヘッド範囲の最大が行数を超えたら弾く。
    let (_d, f, _) = open_cfg("rows_short", &PleCfg::small(), Some(32), 0);
    let e = PleNgram::from_meta(&f).expect_err("行数不足はエラー");
    assert!(e.to_string().contains("行数"), "{e}");

    // 行数 0 の表は PleTable::open が弾く。
    let dir = TempDir::new("rows0");
    let path = dir.path("m.gguf");
    write_gguf(
        &path,
        &[("general.architecture", Kv::Str(ARCH))],
        &[TensorSpec {
            name: PLE_TABLE_NAME,
            dims: vec![N_DIM as u64, 0],
            ty: TY_IQ4_NL,
            data: vec![0u8; iq4_nbytes(N_DIM, 0)],
        }],
    );
    let f = GgufFile::open(&path).expect("open");
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    let e = PleTable::open(&tref, &f).expect_err("行数 0 はエラー");
    assert!(e.to_string().contains("次元に 0"), "{e}");

    // 参照のメタデータだけが食い違う場合は「一致しない」で弾く。
    let (_d, f, _) = open_cfg("ref_bad", &PleCfg::small(), Some(64), 0xabcd);
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    let mut bad_bytes = tref.clone();
    bad_bytes.info.nbytes += 18;
    let e = PleTable::open(&bad_bytes, &f).expect_err("nbytes 不一致はエラー");
    assert!(e.to_string().contains("一致しない"), "{e}");
    let mut bad_rows = tref.clone();
    bad_rows.info.dims = [N_DIM as u64, 63, 1, 1];
    assert!(PleTable::open(&bad_rows, &f).is_err());

    // 表が無い GGUF でもメタデータだけなら from_meta は通る (既存仕様)。
    let (_dn, fnone, _) = open_cfg("no_table", &PleCfg::small(), None, 0);
    assert!(PleNgram::from_meta(&fnone).is_ok());
}

// ---- 6. 繰り返しの決定性と NaN/Inf の不在 ------------------------------------

#[test]
fn repeated_calls_are_deterministic_and_finite() {
    let cfg = PleCfg::small();
    let (_d, f, _data) = open_cfg("determinism", &cfg, Some(64), 0x1357_9bdf);
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let ple = table_of(&f);
    let stride = ng.n_heads() * ple.n_dim();

    let mut rng = Rng::new(0xDEAD_BEEF);
    let mut ctxs: Vec<Vec<u32>> = Vec::new();
    for _ in 0..200 {
        let len = 1 + (rng.next_u32() % 4) as usize;
        let mut c = Vec::with_capacity(len);
        for _ in 0..len {
            // eos を混ぜてカット分岐も通す。
            let r = rng.next_u32();
            c.push(if r % 7 == 0 { EOS } else { r });
        }
        ctxs.push(c);
    }

    for (i, c) in ctxs.iter().enumerate() {
        let a = ng.indices(c).expect("indices");
        let b = ng.indices(c).expect("indices");
        assert_eq!(a, b, "窓 {i} ({c:?}) の索引が繰り返しで違う");

        let g1 = ng.gather(&ple, c).expect("gather");
        let g2 = ng.gather(&ple, c).expect("gather");
        assert_eq!(g1.len(), stride);
        for d in 0..stride {
            assert_eq!(
                g1[d].to_bits(),
                g2[d].to_bits(),
                "窓 {i} の gather が繰り返しで違う (要素 {d})"
            );
        }
        assert!(
            g1.iter().all(|v| v.is_finite()),
            "窓 {i} ({c:?}) に NaN/Inf が出た"
        );
    }

    // まとめ引きは窓ごとの gather とビット一致し、非有限値も出さない。
    let refs: Vec<&[u32]> = ctxs.iter().map(|c| c.as_slice()).collect();
    let flat = ng.gather_many(&ple, &refs).expect("gather_many");
    assert_eq!(flat.len(), ctxs.len() * stride);
    assert!(flat.iter().all(|v| v.is_finite()), "まとめ引きに NaN/Inf");
    for (i, c) in ctxs.iter().enumerate() {
        let one = ng.gather(&ple, c).expect("gather");
        for d in 0..stride {
            assert_eq!(
                flat[i * stride + d].to_bits(),
                one[d].to_bits(),
                "窓 {i} のまとめ引きが単発と違う (要素 {d})"
            );
        }
    }

    // 同じ窓を 2 回含むまとめ引きも、重複排除で値が変わらない。
    let twice = ng
        .gather_many(&ple, &[&ctxs[0], &ctxs[0]])
        .expect("gather_many (重複)");
    for d in 0..stride {
        assert_eq!(
            twice[d].to_bits(),
            twice[stride + d].to_bits(),
            "重複した窓の値が違う (要素 {d})"
        );
    }
}

// ---- 7. gather_rows の空入力・範囲・まとめ読み上限 ---------------------------

#[test]
fn gather_rows_empty_bounds_and_max_read() {
    let cfg = PleCfg::small();
    let (_d, f, data) = open_cfg("gather_rows", &cfg, Some(64), 0x2468_ace0);
    let ple = table_of(&f);

    // 空の rows / out は読みも書きもしないで Ok。
    let mut empty_out: Vec<f32> = Vec::new();
    ple.gather_rows(&[], &mut empty_out).expect("空 gather");
    assert!(empty_out.is_empty());

    // 長さ不一致はエラー。
    let mut nonempty = vec![0f32; N_DIM];
    let e = ple
        .gather_rows(&[], &mut nonempty)
        .expect_err("空 rows と非空 out はエラー");
    assert!(e.to_string().contains("一致しない"), "{e}");
    let mut short = vec![0f32; N_DIM - 1];
    assert!(ple.gather_rows(&[0], &mut short).is_err());

    // 先頭行と最終行は読め、値は dequant_row と一致する。
    let rows = [63u32, 0];
    let mut out = vec![0f32; rows.len() * N_DIM];
    ple.gather_rows(&rows, &mut out).expect("端の行");
    for (i, &r) in rows.iter().enumerate() {
        let want = dequant_row(
            GgmlType::IQ4Nl,
            &data[r as usize * 90..(r as usize + 1) * 90],
            N_DIM,
        );
        for d in 0..N_DIM {
            assert_eq!(
                out[i * N_DIM + d].to_bits(),
                want[d].to_bits(),
                "行 {r} 次元 {d}"
            );
        }
    }

    // 範囲外 (n_rows / u32::MAX) はエラーで、出力は書かれない。
    for bad in [64u32, u32::MAX] {
        let mut o = vec![0f32; N_DIM];
        let e = ple.gather_rows(&[bad], &mut o).expect_err("範囲外はエラー");
        assert!(e.to_string().contains("範囲外"), "{e}");
        assert_eq!(o[0].to_bits(), 0f32.to_bits());
    }

    // まとめ読み上限: 1 行ずつ / 1 B でも同じ値。0 と 64 KiB 超は拒否。
    let rows: Vec<u32> = (0..8).collect();
    let mut merged = vec![0f32; rows.len() * N_DIM];
    ple.gather_rows(&rows, &mut merged)
        .expect("gather (default)");

    for limit in [90usize, 1] {
        let mut p = table_of(&f);
        p.set_max_read(limit).expect("set_max_read");
        assert_eq!(p.max_read(), limit);
        let mut o = vec![0f32; rows.len() * N_DIM];
        p.gather_rows(&rows, &mut o).expect("gather (split)");
        for i in 0..o.len() {
            assert_eq!(
                merged[i].to_bits(),
                o[i].to_bits(),
                "limit={limit} 要素 {i}"
            );
        }
    }
    let mut p = table_of(&f);
    assert!(p.set_max_read(0).is_err());
    assert!(p.set_max_read(DEFAULT_MAX_READ + 1).is_err());
}
