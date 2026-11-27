//! task 2239: `denno_engine::ple` の次元検証・境界トークン ID・決定性エッジテスト。
//!
//! CPU のみ。実モデルに依存しないよう、このファイル内で最小 GGUF を書いて
//! 公開 API (`PleNgram` / `PleTable`) だけを検証する。GPU / CUDA / 推論経路は
//! 通さない。`src/` は変更しない。
//!
//! 縛るもの:
//! - トークン ID の境界: 0 / `u32::MAX - 1` / `u32::MAX` / EOS 近傍 / 語彙外。
//!   `indices` はトークン ID を検証せず、行 index だけをヘッド範囲へ丸める
//!   (既存仕様)。どの入力でも panic せず、行 index が `[offset, offset+vocab)`
//!   に収まり、gather が有限値を返すこと。
//! - 次元の検証: メタデータとテンソルの次元不一致、0 次元、ブロック長の
//!   非倍数、2 次元でないテンソル、nbytes 不一致を `Err` で弾くこと。
//! - 決定性: 繰り返し呼び出し・並列度 (`gather_rows_par`)・まとめ引き
//!   (`gather_many`) が `gather` とビット一致し、NaN/Inf を出さないこと。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::kquant::{dequant_row, GgmlType};
use denno_engine::ple::{PleNgram, PleTable, PLE_TABLE_NAME};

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
            "denno_ple_edge2239_{tag}_{}_{n}",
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
fn iq4_nbytes(dim: usize, rows: usize) -> usize {
    let ne = (dim * rows).max(1);
    (ne / BLOCK) * IQ4_NL_BLOCK_BYTES
        + if ne % BLOCK != 0 {
            IQ4_NL_BLOCK_BYTES
        } else {
            0
        }
}

fn synth_rows(dim: usize, rows: usize, seed: u32) -> Vec<u8> {
    assert_eq!(dim % BLOCK, 0, "合成表の次元はブロック長の倍数");
    let row_bytes = (dim / BLOCK) * IQ4_NL_BLOCK_BYTES;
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

/// 乗数 [1,2,3]、offset = 4h、vocab = 4 (n_heads = 16、行範囲 [0, 64))。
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

fn open_cfg(tag: &str, cfg: &PleCfg, rows: Option<usize>, seed: u32) -> (TempDir, GgufFile) {
    let dir = TempDir::new(tag);
    let path = dir.path("ple.gguf");
    let tensors = match rows {
        Some(r) => vec![TensorSpec {
            name: PLE_TABLE_NAME,
            dims: vec![cfg.n_dim as u64, r as u64],
            ty: TY_IQ4_NL,
            data: synth_rows(cfg.n_dim as usize, r, seed),
        }],
        None => Vec::new(),
    };
    write_gguf(&path, &cfg.kvs(), &tensors);
    let f = GgufFile::open(&path).expect("open gguf");
    (dir, f)
}

fn table_of(f: &GgufFile) -> PleTable {
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    PleTable::open(&tref, f).expect("PleTable::open")
}

/// 全ヘッドの行 index が `[offset, offset + vocab)` に収まっていること。
fn assert_rows_in_head_ranges(cfg: &PleCfg, idx: &[i32], what: &str) {
    assert_eq!(idx.len(), (cfg.n_gram as usize - 1) * cfg.per_gram as usize);
    for (h, &r) in idx.iter().enumerate() {
        let lo = cfg.offsets[h] as i32;
        let hi = lo + cfg.vocabs[h] as i32;
        assert!(
            r >= lo && r < hi,
            "{what}: ヘッド {h} の行 {r} が [{lo}, {hi}) の外"
        );
    }
}

// ---- 1. 境界トークン ID ------------------------------------------------------

/// 0 / u32::MAX-1 / u32::MAX / EOS 近傍 / 語彙外のトークンは、検証されずに
/// ハッシュへ入り、行 index はヘッド範囲へ丸められる。どの入力でも決定的。
#[test]
fn boundary_token_ids_hash_deterministically_within_head_ranges() {
    let cfg = PleCfg::small();
    let (_d, f) = open_cfg("tok_bounds", &cfg, Some(64), 0x1111_2222);
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let ple = table_of(&f);
    let stride = ng.n_heads() * ple.n_dim();

    let tokens = [
        0u32,
        1,
        EOS - 1,
        EOS,
        EOS + 1,
        u32::MAX - 1,
        u32::MAX,
        1 << 31,
    ];
    for &t in &tokens {
        // 単独窓と、境界トークンを先頭に置いた 2 トークン窓。
        for ctx in [vec![t], vec![t, 0], vec![t, u32::MAX - 1]] {
            let a = ng.indices(&ctx).expect("indices");
            let b = ng.indices(&ctx).expect("indices");
            assert_eq!(a, b, "トークン {t} ({ctx:?}) の索引が繰り返しで違う");
            assert_rows_in_head_ranges(&cfg, &a, &format!("token {t} ctx {ctx:?}"));

            let g1 = ng.gather(&ple, &ctx).expect("gather");
            let g2 = ng.gather(&ple, &ctx).expect("gather");
            assert_eq!(g1.len(), stride);
            assert!(
                g1.iter().all(|v| v.is_finite()),
                "トークン {t} ({ctx:?}) に NaN/Inf"
            );
            for d in 0..stride {
                assert_eq!(
                    g1[d].to_bits(),
                    g2[d].to_bits(),
                    "トークン {t} ({ctx:?}) の gather が繰り返しで違う (要素 {d})"
                );
            }
        }
    }

    // 0 と u32::MAX-1 と u32::MAX は別の窓として扱われる。
    let z = ng.indices(&[0]).expect("indices");
    let m1 = ng.indices(&[u32::MAX - 1]).expect("indices");
    let m = ng.indices(&[u32::MAX]).expect("indices");
    assert_ne!(z, m1, "トークン 0 と u32::MAX-1 が同じ索引");
    assert_ne!(m1, m, "トークン u32::MAX-1 と u32::MAX が同じ索引");
    assert_ne!(z, m, "トークン 0 と u32::MAX が同じ索引");

    // 末尾側の境界: u32::MAX-1 は 1 回だけラップせず決定的に扱われる。
    for _ in 0..16 {
        assert_eq!(
            ng.indices(&[u32::MAX - 1, u32::MAX]).expect("indices"),
            ng.indices(&[u32::MAX - 1, u32::MAX]).expect("indices")
        );
    }
}

// ---- 2. 次元の検証 ----------------------------------------------------------

/// メタデータの次元とテンソルの次元が食い違うと `from_meta` が弾く。
#[test]
fn metadata_and_tensor_dimension_mismatch_is_rejected() {
    let cfg = PleCfg::small();
    let dir = TempDir::new("dim_mismatch");
    let path = dir.path("m.gguf");
    // メタデータは n_dim=160、テンソルは 128 次元。
    write_gguf(
        &path,
        &cfg.kvs(),
        &[TensorSpec {
            name: PLE_TABLE_NAME,
            dims: vec![128, 64],
            ty: TY_IQ4_NL,
            data: synth_rows(128, 64, 0x3333_4444),
        }],
    );
    let f = GgufFile::open(&path).expect("open");
    let e = PleNgram::from_meta(&f).expect_err("次元不一致はエラー");
    assert!(e.to_string().contains("次元"), "{e}");

    // 行数がヘッド範囲の最大に足りない場合も弾く。
    let (_d, f) = open_cfg("rows_short", &cfg, Some(63), 0x5555_6666);
    let e = PleNgram::from_meta(&f).expect_err("行数不足はエラー");
    assert!(e.to_string().contains("行数"), "{e}");
}

/// 0 次元・ブロック長の非倍数・2 次元でないテンソルは `Err` になり、
/// panic しない。メタデータ側の 0 次元も弾く。
#[test]
fn zero_and_odd_dimensions_error_without_panic() {
    // メタデータの n_dim = 0。
    let cfg0 = PleCfg {
        n_dim: 0,
        ..PleCfg::small()
    };
    let (_d, f) = open_cfg("meta_dim0", &cfg0, None, 0);
    let e = PleNgram::from_meta(&f).expect_err("n_dim=0 はエラー");
    assert!(
        e.to_string().contains("embedding_length_per_layer_input"),
        "{e}"
    );

    // テンソルの次元 0。
    let dir = TempDir::new("tensor_dim0");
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

    // 行数 0 も同様。
    let dir = TempDir::new("tensor_rows0");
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
    let e = PleTable::open(&tref, &f).expect_err("行数 0 の表はエラー");
    assert!(e.to_string().contains("次元に 0"), "{e}");

    // ブロック長 (32) の倍数でない次元。
    for dim in [31usize, 33, 159] {
        let dir = TempDir::new("dim_odd");
        let path = dir.path("m.gguf");
        let rows = 2usize;
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![dim as u64, rows as u64],
                ty: TY_IQ4_NL,
                data: vec![0u8; iq4_nbytes(dim, rows)],
            }],
        );
        let f = GgufFile::open(&path).expect("open");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("非倍数の次元はエラー");
        assert!(e.to_string().contains("倍数"), "dim={dim}: {e}");
    }

    // 1 次元 / 3 次元のテンソルは「次元が 2 でない」で弾く。
    for dims in [vec![N_DIM as u64], vec![N_DIM as u64, 2, 2]] {
        let dir = TempDir::new("dim_rank");
        let path = dir.path("m.gguf");
        let elems: usize = dims.iter().map(|&d| d as usize).product();
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: dims.clone(),
                ty: TY_IQ4_NL,
                data: vec![0u8; iq4_nbytes(elems, 1)],
            }],
        );
        let f = GgufFile::open(&path).expect("open");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("2 次元でない表はエラー");
        assert!(
            e.to_string().contains("次元が 2 でない"),
            "dims={dims:?}: {e}"
        );
    }
}

/// テンソル参照の nbytes が実データと食い違うと `PleTable::open` が弾く。
#[test]
fn mismatched_tensor_nbytes_is_rejected() {
    let cfg = PleCfg::small();
    let (_d, f) = open_cfg("nbytes_bad", &cfg, Some(64), 0x7777_8888);
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");

    let mut bad = tref.clone();
    bad.info.nbytes += IQ4_NL_BLOCK_BYTES as u64;
    let e = PleTable::open(&bad, &f).expect_err("nbytes 不一致はエラー");
    assert!(e.to_string().contains("一致しない"), "{e}");

    // dims だけ書き換えても gguf 側と一致しないのでエラー。
    let mut bad_dims = tref.clone();
    bad_dims.info.dims = [N_DIM as u64, 63, 1, 1];
    assert!(PleTable::open(&bad_dims, &f).is_err());
}

// ---- 3. 決定性・有限性・並列度 ------------------------------------------------

/// 繰り返し・並列度・まとめ引きで値がビット一致し、有限値だけを返す。
#[test]
fn gather_is_deterministic_finite_and_parallel_invariant() {
    let cfg = PleCfg::small();
    let (_d, f) = open_cfg("determinism", &cfg, Some(64), 0x1357_9bdf);
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let ple = table_of(&f);
    let stride = ng.n_heads() * ple.n_dim();

    // 端のトークンを含む窓 (0 / EOS / u32::MAX-1 / u32::MAX)。
    let ctxs: Vec<Vec<u32>> = vec![
        vec![0],
        vec![0, 0],
        vec![u32::MAX - 1],
        vec![u32::MAX],
        vec![EOS],
        vec![EOS, EOS],
        vec![u32::MAX - 1, u32::MAX, 0],
        vec![7, 8, 9],
    ];

    let mut refs: Vec<&[u32]> = Vec::new();
    for (i, c) in ctxs.iter().enumerate() {
        refs.push(c.as_slice());
        let g1 = ng.gather(&ple, c).expect("gather");
        let g2 = ng.gather(&ple, c).expect("gather");
        assert_eq!(g1.len(), stride);
        assert!(g1.iter().all(|v| v.is_finite()), "窓 {i} に NaN/Inf");
        for d in 0..stride {
            assert_eq!(
                g1[d].to_bits(),
                g2[d].to_bits(),
                "窓 {i} の gather が繰り返しで違う (要素 {d})"
            );
        }
    }

    // gather_many は窓ごとの gather とビット一致する。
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

    // gather_rows と gather_rows_par は parts を変えてもビット一致する。
    let rows: Vec<u32> = (0..64).step_by(2).collect();
    let mut seq = vec![0f32; rows.len() * ple.n_dim()];
    ple.gather_rows(&rows, &mut seq).expect("gather_rows");
    assert!(seq.iter().all(|v| v.is_finite()));
    for parts in [1usize, 2, 4, 8, 16, 64] {
        let mut par = vec![0f32; rows.len() * ple.n_dim()];
        ple.gather_rows_par(&rows, &mut par, parts)
            .expect("gather_rows_par");
        for d in 0..seq.len() {
            assert_eq!(
                seq[d].to_bits(),
                par[d].to_bits(),
                "parts={parts} で値が違う (要素 {d})"
            );
        }
    }

    // 出力長の契約は両方の経路で検査される。
    let mut short = vec![0f32; rows.len() * ple.n_dim() - 1];
    assert!(ple.gather_rows(&rows, &mut short).is_err());
    assert!(ple.gather_rows_par(&rows, &mut short, 4).is_err());
    let mut long = vec![0f32; rows.len() * ple.n_dim() + 1];
    assert!(ple.gather_rows_par(&rows, &mut long, 4).is_err());

    // 表の端 (0 行目 / 最終行) と範囲外 (n_rows / u32::MAX)。
    let edges = [0u32, 63];
    let mut out = vec![0f32; edges.len() * ple.n_dim()];
    ple.gather_rows(&edges, &mut out).expect("端の行");
    for (i, &r) in edges.iter().enumerate() {
        let want = dequant_row(
            GgmlType::IQ4Nl,
            &synth_rows(N_DIM, 64, 0x1357_9bdf)[r as usize * 90..(r as usize + 1) * 90],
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
    for bad in [64u32, u32::MAX] {
        let mut o = vec![0f32; N_DIM];
        let e = ple.gather_rows(&[bad], &mut o).expect_err("範囲外はエラー");
        assert!(e.to_string().contains("範囲外"), "{e}");
        assert_eq!(o[0].to_bits(), 0f32.to_bits());
    }
}
