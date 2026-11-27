//! task 2037: `denno_engine::ple` (Per-Layer Embeddings) の監査。
//!
//! 対象は公開 API (`PleTable` / `PleNgram`) だけで、GPU / CUDA / 推論経路は
//! 通さない (CPU-only・決定的)。実モデルに依存しないよう、このファイル内で
//! 最小 GGUF を書いて検証する。
//!
//! 縛るもの:
//! - 量子化 lookup の精度: `gather_rows` の出力が、`kquant` を呼ばない独立実装
//!   (ggml の IQ4_NL 定義: `d`(f16) + `qs[16]`、4 ビット表) の f64 計算と
//!   絶対 1e-4 + 相対 1e-5 で一致し、有限であること。
//! - トークン ID の範囲外: 任意の `u32` (0 / EOS 近傍 / 語彙外 / `u32::MAX`) を
//!   渡しても、行 index は必ずヘッド範囲 `[offset, offset + vocab)` に収まり、
//!   gather が panic せず有限値を返すこと。
//! - 次元・形状の不一致: メタデータとテンソルの次元不一致、ブロック長非倍数、
//!   2 次元でない、`offset + vocab` が表の行数を超える、i32 を超える、などを
//!   `Err` で弾くこと (panic しない)。
//! - 出力長の契約: `gather_rows` と `gather_rows_par` の両方が
//!   `out.len() == rows.len() * n_dim` を検査すること (task 2037 で並列版に
//!   検査を足した。以前は長すぎる `out` で黙って `Ok` を返した)。
//! - 決定性: 繰り返し呼び出し・並列度・`gather_many` の重複排除で値が
//!   ビット一致すること。
//! - 常駐と作業域: 既定では RAM コピーを持たず (`has_ram() == false`)、
//!   `nbytes == n_rows * row_bytes` が保たれること。
//!
//! `cargo test --release -p denno-engine --test ple_audit_2037`。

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
const TY_F32: u32 = 0;
const TY_IQ4_NL: u32 = 20;

const ARCH: &str = "qwen4exp";
const EOS: u32 = 5;
const BLOCK: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;

/// ggml `kvalues_iq4nl` (ggml-quants.c / ggml-common.h)。
///
/// `kquant` の表を参照せず、独立した参照実装としてここに直書きする。
/// 値がずれたら量子化 lookup の監査が意味を失うので、テストで
/// `kquant::kvalues_iq4nl()` と一致することも確かめる。
const IQ4_NL_TABLE: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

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
        let p = std::env::temp_dir().join(format!("denno_ple_audit_{tag}_{}_{n}", std::process::id()));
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

/// 合成 IQ4_NL 表 (rows × row_bytes)。スケールは有限の f16 (1.0 / 0.5 / 0.25 / 2.0)。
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

// ---- 独立参照実装 (kquant を呼ばない) ---------------------------------------

/// IEEE 754 binary16 → f32 (参照実装)。
fn f16_to_f32_ref(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// IQ4_NL の 1 行を f64 で参照デコードする (ggml `dequantize_row_iq4_nl` の定義)。
fn ref_decode_row(bytes: &[u8], dim: usize) -> Vec<f64> {
    assert_eq!(bytes.len(), iq4_nbytes(dim, 1));
    let mut out = vec![0f64; dim];
    for b in 0..dim / BLOCK {
        let blk = &bytes[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
        let d = f16_to_f32_ref(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        for j in 0..16 {
            let lo = (blk[2 + j] & 0xf) as usize;
            let hi = (blk[2 + j] >> 4) as usize;
            out[b * BLOCK + j] = d * IQ4_NL_TABLE[lo] as f64;
            out[b * BLOCK + 16 + j] = d * IQ4_NL_TABLE[hi] as f64;
        }
    }
    out
}

/// 精度の標準 (絶対 1e-4 + 相対 1e-5) で比較する。
fn assert_close(got: f32, want: f64, what: &str) {
    assert!(got.is_finite(), "{what}: 有限でない ({got})");
    let diff = (got as f64 - want).abs();
    let tol = 1e-4 + 1e-5 * want.abs();
    assert!(
        diff <= tol,
        "{what}: got={got:e} want={want:e} diff={diff:e} tol={tol:e}"
    );
}

// ---- 設定とファイル生成 ------------------------------------------------------

/// PLE のメタデータ一式 (テーブルは別に与える)。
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

/// メタデータ + 表テンソルを書いた GGUF を返す。
fn open_cfg(
    tag: &str,
    cfg: &Cfg,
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

// ---- 1. 量子化 lookup の精度 ------------------------------------------------

/// `gather_rows` の出力が、独立参照実装 (f64) と精度標準の範囲で一致すること。
///
/// 対象次元は 1 ブロック (32) / 2 ブロック (64) / 実ファイルと同じ 5 ブロック
/// (160)。行は端・重複・飛びを含む順で引く (まとめ読みの分割を通す)。
#[test]
fn quantized_lookup_matches_independent_reference() {
    // 表の値そのものが参照表とずれていないこと (監査の前提)。
    assert_eq!(
        denno_engine::kquant::kvalues_iq4nl(),
        &IQ4_NL_TABLE,
        "IQ4_NL の 4 ビット表が ggml の定義と違う"
    );

    for dim in [BLOCK, 2 * BLOCK, 160usize] {
        let rows = 48usize;
        let cfg = Cfg::small(dim as u32);
        let (_dir, f, data) = open_cfg(&format!("ref{dim}"), &cfg, Some(rows), 0x51ce_0000 + dim as u32);
        let table = table_of(&f);

        assert_eq!(table.n_dim(), dim);
        assert_eq!(table.row_bytes(), iq4_nbytes(dim, 1));
        assert_eq!(table.nbytes(), (rows * iq4_nbytes(dim, 1)) as u64);

        let order: Vec<u32> = vec![0, 47, 13, 13, 31, 0, 46, 1, 24, 24, 47, 7];
        let mut out = vec![f32::NAN; order.len() * dim];
        table.gather_rows(&order, &mut out).expect("gather_rows");

        let rb = iq4_nbytes(dim, 1);
        for (i, &r) in order.iter().enumerate() {
            let want = ref_decode_row(&data[r as usize * rb..(r as usize + 1) * rb], dim);
            for d in 0..dim {
                assert_close(
                    out[i * dim + d],
                    want[d],
                    &format!("dim={dim} 行 {r} 次元 {d}"),
                );
            }
        }

        // 同じ値をモジュール内の `dequant_row` とも共有していること (ビット一致)。
        let single = &data[13 * rb..14 * rb];
        let want_bits = dequant_row(GgmlType::IQ4Nl, single, dim);
        let at = order.iter().position(|&x| x == 13).expect("13 が無い");
        for d in 0..dim {
            assert_eq!(
                out[at * dim + d].to_bits(),
                want_bits[d].to_bits(),
                "dim={dim} 行 13 次元 {d} が dequant_row と違う"
            );
        }
    }
}

// ---- 2. トークン ID の範囲外 ------------------------------------------------

/// 任意の `u32` トークン ID で、行 index がヘッド範囲に収まり gather が成功すること。
///
/// 既存仕様: トークン ID 自体は検証しない (語彙外も EOS も同じにハッシュする)。
/// 代わりに、行 index は `mixed % vocab + offset` で必ずヘッド範囲に落ちる。
/// ここが崩れると 3.2 億行の表から別の行を読むか、範囲外で `Err` になる。
#[test]
fn arbitrary_token_ids_never_escape_head_ranges() {
    let dim = 160usize;
    let rows = 64usize;
    let cfg = Cfg::small(dim as u32); // n_heads = 8, offset = 8h, vocab = 8
    let (_dir, f, _data) = open_cfg("tok", &cfg, Some(rows), 0x0bad_c0de);
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let table = table_of(&f);
    let n_heads = ng.n_heads();
    assert_eq!(n_heads, 8);

    let mut ids: Vec<u32> = vec![
        0,
        1,
        EOS - 1,
        EOS,
        EOS + 1,
        63,
        100,
        248_043,
        248_044,
        320_001_535,
        u32::MAX - 1,
        u32::MAX,
    ];
    let mut rng = Rng::new(0x2037_2037);
    for _ in 0..200 {
        ids.push(rng.next_u32());
    }

    for &id in &ids {
        // 1 トークン / 履歴 2 / 履歴 3 (EOS で切る) の 3 形。
        let ctxs: [Vec<u32>; 3] = [
            vec![id],
            vec![id, ids[(id as usize) % ids.len()]],
            vec![id, EOS, ids[(id as usize / 7) % ids.len()]],
        ];
        for ctx in &ctxs {
            let idx = ng.indices(ctx).expect("indices");
            assert_eq!(idx.len(), n_heads, "id={id} ctx={ctx:?}");
            for (h, &r) in idx.iter().enumerate() {
                assert!(r >= 0, "id={id} ヘッド {h} の行が負 ({r})");
                let r = r as u64;
                let (o, v) = (cfg.offsets[h], cfg.vocabs[h]);
                assert!(
                    r >= o && r < o + v,
                    "id={id} ヘッド {h} の行 {r} が範囲 {o}..{} の外",
                    o + v
                );
                assert!(r < rows as u64, "id={id} ヘッド {h} の行 {r} が表の行数 {rows} 以上");
            }
            let out = ng.gather(&table, ctx).expect("gather");
            assert_eq!(out.len(), n_heads * dim);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "id={id} ctx={ctx:?} に NaN/Inf がある"
            );
            // 同じ入力の 2 回目はビット一致。
            let again = ng.gather(&table, ctx).expect("gather (2 回目)");
            for i in 0..out.len() {
                assert_eq!(out[i].to_bits(), again[i].to_bits(), "id={id} 要素 {i}");
            }
        }
    }

    // EOS のカット: ctx[1] が EOS なら以降は EOS と同じ扱い。
    let a = ng.indices(&[9, EOS, 11]).expect("indices");
    let b = ng.indices(&[9, EOS, EOS]).expect("indices");
    assert_eq!(a, b, "EOS で切った履歴が EOS 埋めと一致しない");

    // 空の窓は panic せずエラー。
    assert!(ng.indices(&[]).is_err());
    assert!(ng.gather(&table, &[]).is_err());
}

// ---- 3. 決定性と並列度・重複排除 --------------------------------------------

/// 逐次 / 並列 / `gather_many` / 繰り返しで値がビット一致すること。
#[test]
fn lookups_are_deterministic_across_paths() {
    let dim = 160usize;
    let rows = 64usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f, _data) = open_cfg("det", &cfg, Some(rows), 0xdead_10cc);
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let table = table_of(&f);
    let n_heads = ng.n_heads();

    let ctxs: Vec<Vec<u32>> = vec![
        vec![0],
        vec![7, 8],
        vec![EOS, 1, 2],
        vec![u32::MAX, 3, 4],
        vec![5, 5, 5],
        vec![9, EOS, 9],
    ];
    let refs: Vec<&[u32]> = ctxs.iter().map(|c| c.as_slice()).collect();

    // 窓ごとの `gather` を基準にする。
    let mut seq: Vec<f32> = Vec::new();
    for c in &ctxs {
        seq.extend_from_slice(&ng.gather(&table, c).expect("gather"));
    }
    assert_eq!(seq.len(), ctxs.len() * n_heads * dim);

    // 3 回繰り返してもビット一致。
    for _ in 0..2 {
        let mut again = Vec::new();
        for c in &ctxs {
            again.extend_from_slice(&ng.gather(&table, c).expect("gather"));
        }
        for i in 0..seq.len() {
            assert_eq!(seq[i].to_bits(), again[i].to_bits(), "繰り返し 要素 {i}");
        }
    }

    // `gather_many` (重複排除 + 並列) は窓の順・重複の有無に依らず同じ値。
    let many = ng.gather_many(&table, &refs).expect("gather_many");
    assert_eq!(many.len(), seq.len());
    for i in 0..seq.len() {
        assert_eq!(seq[i].to_bits(), many[i].to_bits(), "gather_many 要素 {i}");
    }

    // 同じ窓を重ねても、各窓の値は 1 回だけ引いたときと同じ。
    let dup: Vec<&[u32]> = vec![ctxs[2].as_slice(), ctxs[2].as_slice(), ctxs[2].as_slice()];
    let dmany = ng.gather_many(&table, &dup).expect("gather_many (重複)");
    let one = ng.gather(&table, &ctxs[2]).expect("gather");
    for k in 0..3 {
        for d in 0..one.len() {
            assert_eq!(
                one[d].to_bits(),
                dmany[k * one.len() + d].to_bits(),
                "重複窓 {k} 要素 {d}"
            );
        }
    }

    // `gather_rows_par` は parts を振っても `gather_rows` とビット一致。
    let order: Vec<u32> = vec![0, 63, 1, 2, 31, 32, 63, 0, 17];
    let mut base = vec![0f32; order.len() * dim];
    table.gather_rows(&order, &mut base).expect("gather_rows");
    for parts in [1usize, 2, 3, 5, 8, 64] {
        let mut par = vec![0f32; order.len() * dim];
        table
            .gather_rows_par(&order, &mut par, parts)
            .expect("gather_rows_par");
        for i in 0..base.len() {
            assert_eq!(base[i].to_bits(), par[i].to_bits(), "parts={parts} 要素 {i}");
        }
    }
}

// ---- 4. 次元・形状の不一致 --------------------------------------------------

/// 壊れた形状・次元は panic せず `Err` になること。
#[test]
fn dimension_and_shape_mismatches_are_rejected() {
    // 4a. メタデータの n_dim と表テンソルの次元が違う。
    {
        let cfg = Cfg::small(160);
        let dir = TempDir::new("dim_mismatch");
        let path = dir.path("m.gguf");
        let data = synth_rows(128, 64, 0x1234);
        write_gguf(
            &path,
            &cfg.kvs(),
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![128, 64],
                ty: TY_IQ4_NL,
                data,
            }],
        );
        let f = GgufFile::open(&path).expect("open gguf");
        let e = PleNgram::from_meta(&f).expect_err("次元不一致はエラー");
        assert!(
            e.to_string().contains("embedding_length_per_layer_input"),
            "{e}"
        );
    }

    // 4b. 量子型が IQ4_NL でない。
    {
        let dir = TempDir::new("ty");
        let path = dir.path("m.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![160, 4],
                ty: TY_F32,
                data: vec![0u8; 160 * 4 * 4],
            }],
        );
        let f = GgufFile::open(&path).expect("open gguf");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("F32 はエラー");
        assert!(e.to_string().contains("量子型"), "{e}");
    }

    // 4c. n_dim がブロック長の倍数でない。
    {
        let dir = TempDir::new("dim_odd");
        let path = dir.path("m.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![33, 4],
                ty: TY_IQ4_NL,
                data: vec![0u8; iq4_nbytes(32, 4) + 4 * IQ4_NL_BLOCK_BYTES / 2],
            }],
        );
        let f = GgufFile::open(&path).expect("open gguf");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("倍数でない次元はエラー");
        assert!(e.to_string().contains("倍数"), "{e}");
    }

    // 4d. 3 次元のテンソル。
    {
        let dir = TempDir::new("dims3");
        let path = dir.path("m.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Kv::Str(ARCH))],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![160, 4, 2],
                ty: TY_IQ4_NL,
                data: vec![0u8; iq4_nbytes(160, 8)],
            }],
        );
        let f = GgufFile::open(&path).expect("open gguf");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("3 次元はエラー");
        assert!(e.to_string().contains("次元"), "{e}");
    }

    // 4e. 行数 0 のテンソル。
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
        let e = PleTable::open(&tref, &f).expect_err("行数 0 はエラー");
        assert!(e.to_string().contains('0'), "{e}");
    }

    // 4f. `offset + vocab` が表の行数を超える (メタデータ段階)。
    {
        let mut cfg = Cfg::small(160);
        cfg.offsets[7] = 60;
        cfg.vocabs[7] = 8; // 60 + 8 = 68 > 64 行
        let (_d, f, _) = open_cfg("oor_meta", &cfg, Some(64), 0x5555);
        let e = PleNgram::from_meta(&f).expect_err("行数超過はエラー");
        assert!(e.to_string().contains("行数"), "{e}");
    }

    // 4g. `offset + vocab` が i32 の行 index に収まらない (表テンソル無しで判定)。
    {
        let mut cfg = Cfg::small(160);
        cfg.offsets[7] = i32::MAX as u64;
        cfg.vocabs[7] = 2;
        let (_d, f, _) = open_cfg("i32", &cfg, None, 0);
        let e = PleNgram::from_meta(&f).expect_err("i32 超過はエラー");
        assert!(e.to_string().contains("i32"), "{e}");
    }

    // 4h. 配列長の不一致 (mult が n_gram 個でない)。
    {
        let mut cfg = Cfg::small(160);
        cfg.mult = vec![1, 2];
        let (_d, f, _) = open_cfg("mult_len", &cfg, None, 0);
        let e = PleNgram::from_meta(&f).expect_err("mult 長はエラー");
        assert!(e.to_string().contains("layer_multipliers"), "{e}");
    }

    // 4i. n_gram < 2 / per_gram = 0。
    {
        let mut cfg = Cfg::small(160);
        cfg.n_gram = 1;
        let (_d, f, _) = open_cfg("ngram1", &cfg, None, 0);
        assert!(PleNgram::from_meta(&f).is_err());

        let mut cfg = Cfg::small(160);
        cfg.per_gram = 0;
        let (_d, f, _) = open_cfg("pergram0", &cfg, None, 0);
        assert!(PleNgram::from_meta(&f).is_err());
    }

    // 4j. 宣言よりデータが短いテンソル (n_rows * row_bytes != 実ファイル長)。
    {
        let dir = TempDir::new("trunc");
        let path = dir.path("m.gguf");
        let data = synth_rows(160, 4, 0x77);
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
                assert!(
                    PleTable::open(&tref, &f).is_err(),
                    "データ不足の表が開けた"
                );
            }
        }
    }
}

// ---- 5. 出力長の契約 --------------------------------------------------------

/// `gather_rows` と `gather_rows_par` が `out` の長さ不一致を必ず拒否すること。
///
/// task 2037 の修正点: 並列版は `par_chunks_mut` と `rows.par_chunks` の zip で
/// 短い側に打ち切られるため、長すぎる `out` を渡すと未書き込みのまま `Ok` を
/// 返していた。ここで両方向 (短い / 長い) を固定する。
#[test]
fn gather_output_length_contract_is_enforced() {
    let dim = 160usize;
    let rows = 64usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f, _data) = open_cfg("olen", &cfg, Some(rows), 0xaaaa_0001);
    let table = table_of(&f);

    let order: Vec<u32> = vec![0, 1, 2];
    let want = order.len() * dim;

    // 正しい長さだけが通る。
    let mut ok = vec![0f32; want];
    table.gather_rows(&order, &mut ok).expect("gather_rows (正)");
    table
        .gather_rows_par(&order, &mut ok, 3)
        .expect("gather_rows_par (正)");

    // 短い / 長い out は両方エラー。
    for bad_len in [want - 1, want + 1, want + dim] {
        let mut out = vec![0f32; bad_len];
        let e = table
            .gather_rows(&order, &mut out)
            .expect_err("gather_rows が長さ不一致を通した");
        assert!(e.to_string().contains("一致しない"), "{e}");

        let e = table
            .gather_rows_par(&order, &mut out, 2)
            .expect_err("gather_rows_par が長さ不一致を通した");
        assert!(e.to_string().contains("一致しない"), "{e}");
    }

    // 空の行リストは空の out だけを受け付ける。
    table.gather_rows(&[], &mut []).expect("空 gather_rows");
    table.gather_rows_par(&[], &mut [], 4).expect("空 par");
    let mut one = vec![0f32; 1];
    assert!(table.gather_rows(&[], &mut one).is_err());
    assert!(table.gather_rows_par(&[], &mut one, 2).is_err());

    // 並列版の取りこぼし (task 2037 の修正点): `parts` が行数を割り切ると、
    // 長すぎる `out` でも `par_chunks_mut` と `rows.par_chunks` の zip が
    // 短い側 (行) で打ち切られ、残りを書かずに `Ok` を返していた。
    // out 側のチャンク数が行側より多い形を明示的に作る。
    for (n_rows, parts, extra) in [(2usize, 2usize, 1usize), (4, 2, 2), (4, 4, 1)] {
        let order: Vec<u32> = (0..n_rows as u32).collect();
        let mut out = vec![0f32; (n_rows + extra) * dim];
        let e = table
            .gather_rows_par(&order, &mut out, parts)
            .expect_err("長すぎる out が並列版を通った");
        assert!(e.to_string().contains("一致しない"), "{e}");
    }

    // `gather_many` の出力長は窓数 × n_heads × n_dim。
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let empty: Vec<&[u32]> = Vec::new();
    let out = ng.gather_many(&table, &empty).expect("空 gather_many");
    assert!(out.is_empty());

    let ctxs: Vec<Vec<u32>> = vec![vec![1], vec![2, 3], vec![4, 5, 6]];
    let refs: Vec<&[u32]> = ctxs.iter().map(|c| c.as_slice()).collect();
    let out = ng.gather_many(&table, &refs).expect("gather_many");
    assert_eq!(out.len(), ctxs.len() * ng.n_heads() * dim);

    // 窓の中に空スライスがあればエラー (黙って 0 埋めしない)。
    let with_empty: Vec<&[u32]> = vec![&[1u32][..], &[][..]];
    assert!(ng.gather_many(&table, &with_empty).is_err());
}

// ---- 6. 常駐と作業域 --------------------------------------------------------

/// 既定では表の RAM コピーを持たず、行長・バイト数の会計が閉じていること。
#[test]
fn table_has_no_resident_copy_and_sane_byte_accounting() {
    let dim = 160usize;
    let rows = 64usize;
    let cfg = Cfg::small(dim as u32);
    let (_dir, f, _data) = open_cfg("resid", &cfg, Some(rows), 0x1234_abcd);
    let table = table_of(&f);

    assert!(!table.has_ram(), "既定で RAM コピーを持っている");
    assert_eq!(table.max_read(), DEFAULT_MAX_READ);
    assert_eq!(table.n_rows(), rows);
    assert_eq!(table.n_dim(), dim);
    assert_eq!(table.row_bytes(), iq4_nbytes(dim, 1));
    assert_eq!(table.nbytes(), table.n_rows() as u64 * table.row_bytes() as u64);
    assert_eq!(table.ty(), GgmlType::IQ4Nl);
    assert!(table.path().is_file(), "開いたパートのパスが無い");

    // まとめ読み上限は 0 と 64 KiB 超を拒否し、row_bytes 未満でも値は同じ。
    let mut p = table_of(&f);
    assert!(p.set_max_read(0).is_err());
    assert!(p.set_max_read(DEFAULT_MAX_READ + 1).is_err());

    let order: Vec<u32> = (0..16).collect();
    let mut base = vec![0f32; order.len() * dim];
    p.gather_rows(&order, &mut base).expect("gather_rows (既定)");
    for limit in [1usize, table.row_bytes(), table.row_bytes() * 2 + 1] {
        let mut q = table_of(&f);
        q.set_max_read(limit).expect("set_max_read");
        let mut out = vec![0f32; order.len() * dim];
        q.gather_rows(&order, &mut out).expect("gather_rows (上限変更)");
        for i in 0..base.len() {
            assert_eq!(
                base[i].to_bits(),
                out[i].to_bits(),
                "max_read={limit} 要素 {i}"
            );
        }
    }
}
