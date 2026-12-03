//! Task 4004: GGUF architecture metadata の敵対的 KV に対する
//! `Qwen4ExpParams::from_meta` (model config 抽出) の不変条件監査。
//!
//! 構文的に正しい GGUF ヘッダでも、アーキテクチャ KV が壊れていれば
//! model config 抽出は panic / 0 除算 / overflow / 巨大確保に進んではならない。
//! ここではテンソル 0 本・メタデータだけの合成 GGUF を書き、公開 API
//! (`GgufFile::open` → `Qwen4ExpParams::from_meta`) だけで検証する。
//!
//! 対象:
//! - 未知アーキ名 / 必須キー欠落 / 数値キーの型違い
//! - 0 次元 (embedding_length / block_count / head_count / head_count_kv /
//!   feed_forward_length / context_length)
//! - head 比の不整合 (head_count_kv > head_count / 非整除)
//! - expert_used_count > expert_count
//! - rope_freq_base / layer_norm_rms_epsilon の 0・負・NaN・inf
//! - u32::MAX 級の block_count / expert_count / context_length
//!
//! `embedding_length % head_count == 0` はこのアーキの不変条件ではない
//! (実モデルは embedding_length=2560 / head_count=24 で非整除)。ここで
//! 拒否すると正しいモデルを落とすため、受理されることを対照テストで固定する。
//!
//! CPU のみ・実モデルは開かない・決定的。デバッグ出力なし。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{Qwen4ExpError, Qwen4ExpParams};

// gguf.h の enum gguf_type と同一の値
const GT_U32: u32 = 4;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

const ALIGN: usize = 32;

// ---------------------------------------------------------------------------
// 一時ディレクトリ
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("denno_ame4004_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// メタデータだけの合成 GGUF
// ---------------------------------------------------------------------------

enum Kv {
    U32(u32),
    F32(f32),
    Str(&'static str),
    ArrU32(Vec<u32>),
    ArrStr(Vec<String>),
}

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::U32(v) => {
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::F32(v) => {
                b.extend_from_slice(&GT_F32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Str(s) => {
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                push_str(b, s);
            }
            Kv::ArrU32(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            Kv::ArrStr(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for s in v {
                    push_str(b, s);
                }
            }
        }
    }
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// テンソル 0 本の GGUF v3 を書き出す (config 検証だけならメタデータで足りる)。
fn write_gguf(path: &Path, kvs: &[(String, Kv)]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut out, k);
        v.write(&mut out);
    }
    out.resize(align_up(out.len(), ALIGN), 0);
    std::fs::write(path, out).expect("テスト GGUF の書き出し");
}

// ---------------------------------------------------------------------------
// 有効な基準メタデータ (小さいが全キーが整合)
// ---------------------------------------------------------------------------

fn base_kvs() -> Vec<(String, Kv)> {
    let mut kvs: Vec<(String, Kv)> = vec![
        ("general.architecture".into(), Kv::Str("qwen4exp")),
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
        ("qwen4exp.ssm.state_size".into(), Kv::U32(4)),
        ("qwen4exp.ssm.group_count".into(), Kv::U32(2)),
        ("qwen4exp.ssm.time_step_rank".into(), Kv::U32(2)),
        ("qwen4exp.ssm.inner_size".into(), Kv::U32(8)), // state * rank
        ("qwen4exp.full_attention_interval".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.count".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.low_rank".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.head_count".into(), Kv::U32(2)),
        ("qwen4exp.attention.indexer.key_length".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.top_k".into(), Kv::U32(8)),
        (
            "qwen4exp.attention.compress_ratios".into(),
            Kv::ArrU32(vec![0, 2]),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            Kv::ArrStr(vec![String::new(); 8]),
        ),
    ];
    kvs.sort_by(|a, b| a.0.cmp(&b.0));
    kvs
}

fn set_kv(kvs: &mut [(String, Kv)], key: &str, v: Kv) {
    let full = format!("qwen4exp.{key}");
    let pos = kvs
        .iter()
        .position(|(k, _)| *k == full)
        .unwrap_or_else(|| panic!("テスト用 KV が無い: {full}"));
    kvs[pos].1 = v;
}

fn drop_kv(kvs: &mut Vec<(String, Kv)>, key: &str) {
    let full = format!("qwen4exp.{key}");
    let before = kvs.len();
    kvs.retain(|(k, _)| *k != full);
    assert_eq!(kvs.len(), before - 1, "テスト用 KV が無い: {full}");
}

fn open(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> GgufFile {
    let p = dir.path().join(name);
    write_gguf(&p, kvs);
    GgufFile::open(&p).expect("open 合成 GGUF")
}

fn err_text(e: Qwen4ExpError) -> String {
    e.0.join("\n")
}

/// `Err` を期待して全エラーメッセージを 1 本の文字列で返す。
fn expect_err(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> String {
    let f = open(dir, name, kvs);
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("{name}: エラーになるはずが通った"),
        Err(e) => err_text(e),
    }
}

fn expect_ok(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> Qwen4ExpParams {
    let f = open(dir, name, kvs);
    Qwen4ExpParams::from_meta(&f).unwrap_or_else(|e| panic!("{name}: {}", err_text(e)))
}

// ---------------------------------------------------------------------------
// 対照: 基準メタデータは通る
// ---------------------------------------------------------------------------

#[test]
fn valid_baseline_metadata_loads() {
    let dir = TempDir::new("base");
    let p = expect_ok(&dir, "base.gguf", &base_kvs());
    assert_eq!(p.n_layer, 2);
    assert_eq!(p.n_embd, 16);
    assert_eq!(p.n_head, 2);
    assert_eq!(p.n_expert, 4);
}

// ---------------------------------------------------------------------------
// アーキ名 / 必須キー / 型
// ---------------------------------------------------------------------------

#[test]
fn unknown_architecture_is_rejected() {
    let dir = TempDir::new("arch");
    let mut kvs = base_kvs();
    let pos = kvs
        .iter()
        .position(|(k, _)| k == "general.architecture")
        .expect("arch key");
    kvs[pos].1 = Kv::Str("llama");
    let m = expect_err(&dir, "arch.gguf", &kvs);
    assert!(m.contains("general.architecture"), "{m}");
    assert!(m.contains("qwen4exp"), "{m}");
}

#[test]
fn missing_architecture_key_is_rejected() {
    let dir = TempDir::new("arch_missing");
    let mut kvs = base_kvs();
    kvs.retain(|(k, _)| k != "general.architecture");
    let m = expect_err(&dir, "arch_missing.gguf", &kvs);
    assert!(m.contains("general.architecture"), "{m}");
}

#[test]
fn missing_required_numeric_keys_are_rejected() {
    for key in [
        "embedding_length",
        "block_count",
        "attention.head_count",
        "attention.head_count_kv",
        "expert_feed_forward_length",
        "context_length",
        "rope.freq_base",
        "attention.layer_norm_rms_epsilon",
    ] {
        let dir = TempDir::new("missing");
        let mut kvs = base_kvs();
        drop_kv(&mut kvs, key);
        let m = expect_err(&dir, "missing.gguf", &kvs);
        assert!(
            m.contains(&format!("qwen4exp.{key}: キーが無い")),
            "{key}: {m}"
        );
    }
}

#[test]
fn wrong_value_types_are_rejected() {
    let cases: [(&str, Kv); 3] = [
        ("embedding_length", Kv::Str("16")),
        ("block_count", Kv::F32(2.0)),
        ("context_length", Kv::Str("1024")),
    ];
    for (key, v) in cases {
        let dir = TempDir::new("type");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, key, v);
        let m = expect_err(&dir, "type.gguf", &kvs);
        assert!(
            m.contains(&format!("qwen4exp.{key}: 整数でない")),
            "{key}: {m}"
        );
    }
}

// ---------------------------------------------------------------------------
// 0 次元
// ---------------------------------------------------------------------------

#[test]
fn zero_dimensions_are_rejected() {
    for key in [
        "embedding_length",
        "block_count",
        "attention.head_count",
        "attention.head_count_kv",
        "expert_feed_forward_length",
        "context_length",
    ] {
        let dir = TempDir::new("zero");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, key, Kv::U32(0));
        let m = expect_err(&dir, "zero.gguf", &kvs);
        assert!(m.contains(&format!("qwen4exp.{key}")), "{key}: {m}");
        assert!(m.contains("0"), "{key}: {m}");
    }
}

// ---------------------------------------------------------------------------
// head 比 / expert 比
// ---------------------------------------------------------------------------

#[test]
fn head_count_kv_greater_than_head_count_is_rejected() {
    let dir = TempDir::new("kv_gt");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "attention.head_count", Kv::U32(2));
    set_kv(&mut kvs, "attention.head_count_kv", Kv::U32(4));
    let m = expect_err(&dir, "kv_gt.gguf", &kvs);
    assert!(m.contains("整数倍でない"), "{m}");
}

#[test]
fn head_count_not_divisible_by_head_count_kv_is_rejected() {
    let dir = TempDir::new("kv_nd");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "attention.head_count", Kv::U32(6));
    set_kv(&mut kvs, "attention.head_count_kv", Kv::U32(4));
    let m = expect_err(&dir, "kv_nd.gguf", &kvs);
    assert!(m.contains("整数倍でない"), "{m}");
}

#[test]
fn expert_used_count_over_expert_count_is_rejected() {
    let dir = TempDir::new("expert_over");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "expert_count", Kv::U32(4));
    set_kv(&mut kvs, "expert_used_count", Kv::U32(5));
    let m = expect_err(&dir, "expert_over.gguf", &kvs);
    assert!(m.contains("expert_count = 4 を超える"), "{m}");
}

// ---------------------------------------------------------------------------
// 病的な float
// ---------------------------------------------------------------------------

#[test]
fn rope_freq_base_must_be_positive_and_finite() {
    for bad in [
        0.0f32,
        -10_000.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let dir = TempDir::new("rope");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, "rope.freq_base", Kv::F32(bad));
        let m = expect_err(&dir, "rope.gguf", &kvs);
        assert!(m.contains("qwen4exp.rope.freq_base"), "{bad}: {m}");
        assert!(m.contains("正の有限値"), "{bad}: {m}");
    }
}

#[test]
fn rms_norm_epsilon_must_be_positive_and_finite() {
    for bad in [-1.0f32, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let dir = TempDir::new("eps");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, "attention.layer_norm_rms_epsilon", Kv::F32(bad));
        let m = expect_err(&dir, "eps.gguf", &kvs);
        assert!(
            m.contains("qwen4exp.attention.layer_norm_rms_epsilon"),
            "{bad}: {m}"
        );
        assert!(m.contains("正の有限値"), "{bad}: {m}");
    }
}

// ---------------------------------------------------------------------------
// u32::MAX 級の値
// ---------------------------------------------------------------------------

#[test]
fn u32_max_layer_expert_and_context_counts_are_rejected() {
    // block_count
    let dir = TempDir::new("max_layers");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "block_count", Kv::U32(u32::MAX));
    let m = expect_err(&dir, "max_layers.gguf", &kvs);
    assert!(m.contains("qwen4exp.block_count"), "{m}");
    assert!(m.contains("上限"), "{m}");

    // expert_count
    let dir = TempDir::new("max_experts");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "expert_count", Kv::U32(u32::MAX));
    let m = expect_err(&dir, "max_experts.gguf", &kvs);
    assert!(m.contains("qwen4exp.expert_count"), "{m}");
    assert!(m.contains("上限"), "{m}");

    // context_length
    let dir = TempDir::new("max_ctx");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "context_length", Kv::U32(u32::MAX));
    let m = expect_err(&dir, "max_ctx.gguf", &kvs);
    assert!(m.contains("qwen4exp.context_length"), "{m}");
    assert!(m.contains("上限"), "{m}");
}

// ---------------------------------------------------------------------------
// 対照: embedding_length % head_count はこのアーキでは要求しない
// ---------------------------------------------------------------------------

#[test]
fn embedding_length_need_not_be_divisible_by_head_count() {
    // 実モデル (embedding_length=2560 / head_count=24) は非整除。ここを拒否
    // すると正しいモデルが落ちるため、非整除でも通ることを固定する。
    assert_ne!(2560 % 24, 0, "実モデルの前提が変わった");
    let dir = TempDir::new("embd_head");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "embedding_length", Kv::U32(20)); // 20 % 6 != 0
    set_kv(&mut kvs, "attention.head_count", Kv::U32(6));
    set_kv(&mut kvs, "attention.head_count_kv", Kv::U32(2));
    let p = expect_ok(&dir, "embd_head.gguf", &kvs);
    assert_eq!(p.n_embd, 20);
    assert_eq!(p.n_head, 6);
}
