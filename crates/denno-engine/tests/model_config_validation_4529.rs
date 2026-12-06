//! task 4529: モデル config ローダと tensor 形状検証の CPU 境界監査。
//!
//! 実モデル / GPU / ネットワークは使わない。メタデータだけの合成 GGUF と
//! 一時 `config.json` を書き、次の公開 API を叩く:
//!
//! - `Qwen4ExpParams::from_meta` (GGUF メタデータ → 層数 / head / MoE / SSM 次元)
//! - `GgufFile::moe_layout` (MoE メタデータ抽出)
//! - `load_model` 経由の gpt2 / qwen2 / qwen3_5 config 検証
//! - `validate_attn_config` / `validate_hidden_matches_heads` (純関数)
//!
//! 目的は「壊れたメタデータが panic / 0 除算 / 巨大確保に進まず、説明付きの
//! `Err` になる」ことを固定すること。負の符号付き整数 (`i32` / `i64` の -1) は
//! 2 の補数で `u64::MAX` に化けると上限検査をすり抜けるため、個数・次元の
//! キーでは非負として読む (`GgufValue::as_u64_nonneg`)。
//!
//! CPU のみ・一時ディレクトリ内・決定的。デバッグ出力なし。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::model::load_model;
use denno_engine::model::qwen4exp::{Qwen4ExpError, Qwen4ExpParams};
use denno_engine::model::{validate_attn_config, validate_hidden_matches_heads};
use denno_engine::quant::QuantMode;

// gguf.h の enum gguf_type と同一の値
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_I64: u32 = 11;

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
            std::env::temp_dir().join(format!("denno_cfg4529_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write_config(&self, cfg: &serde_json::Value) -> PathBuf {
        let p = self.0.join("config.json");
        std::fs::write(&p, serde_json::to_vec(cfg).expect("json")).expect("config.json");
        p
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
    I32(i32),
    I64(i64),
    F32(f32),
    Str(String),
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
            Kv::I32(v) => {
                b.extend_from_slice(&GT_I32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::I64(v) => {
                b.extend_from_slice(&GT_I64.to_le_bytes());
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

/// テンソル 0 本の GGUF v3 を書き出す (メタデータだけ)。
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

fn open_gguf(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> GgufFile {
    let p = dir.path().join(name);
    write_gguf(&p, kvs);
    GgufFile::open(&p).expect("open 合成 GGUF")
}

fn params_ok(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> Qwen4ExpParams {
    let f = open_gguf(dir, name, kvs);
    Qwen4ExpParams::from_meta(&f).expect("妥当なメタデータは通るはず")
}

fn params_err(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> String {
    let f = open_gguf(dir, name, kvs);
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("エラーになるはずが通った: {name}"),
        Err(Qwen4ExpError(e)) => e.join("\n"),
    }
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

fn drop_kv(kvs: &mut Vec<(String, Kv)>, key: &str) {
    kvs.retain(|(k, _)| k != key);
}

// ---------------------------------------------------------------------------
// qwen4exp の妥当な基準値 (block_count=2・PLE 無し・小さい寸法)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 基準線
// ---------------------------------------------------------------------------

#[test]
fn valid_baseline_parses_cleanly() {
    let dir = TempDir::new("base");
    let p = params_ok(&dir, "base.gguf", &base_kvs());
    assert_eq!(p.n_layer, 2);
    assert_eq!(p.n_embd, 16);
    assert_eq!(p.n_head, 2);
    assert_eq!(p.n_head_kv, 1);
    assert_eq!(p.n_expert, 4);
    assert_eq!(p.n_expert_used, 2);
    assert_eq!(p.ssm_d_state, 8);
    assert_eq!(p.ssm_d_conv, 4);
    assert_eq!(p.full_attn_interval, 2);
    assert_eq!(p.n_vocab, 4);
}

// ---------------------------------------------------------------------------
// 0 / 退化した次元
// ---------------------------------------------------------------------------

#[test]
fn zero_dimensions_are_rejected() {
    let keys = [
        "qwen4exp.block_count",
        "qwen4exp.embedding_length",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
        "qwen4exp.attention.key_length",
        "qwen4exp.attention.value_length",
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.expert_shared_feed_forward_length",
        "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",
        "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",
        "qwen4exp.ssm.inner_size",
        "qwen4exp.hyper_connection.low_rank",
        "qwen4exp.attention.indexer.head_count",
        "qwen4exp.attention.indexer.key_length",
        "qwen4exp.attention.indexer.top_k",
    ];
    for key in keys {
        let dir = TempDir::new("zero");
        let mut kvs = base_kvs();
        set(&mut kvs, key, Kv::U32(0));
        let m = params_err(&dir, "zero.gguf", &kvs);
        assert!(m.contains(key), "{key}: キー名が無い: {m}");
        assert!(m.contains("0 は不正"), "{key}: 0 の説明が無い: {m}");
    }
}

#[test]
fn zero_vocab_is_rejected() {
    let dir = TempDir::new("vocab0");
    let mut kvs = base_kvs();
    set(&mut kvs, "tokenizer.ggml.tokens", Kv::ArrStr(Vec::new()));
    let m = params_err(&dir, "vocab0.gguf", &kvs);
    assert!(m.contains("語彙が空"), "{m}");
}

#[test]
fn zero_full_attention_interval_is_rejected() {
    let dir = TempDir::new("interval0");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.full_attention_interval", Kv::U32(0));
    let m = params_err(&dir, "interval0.gguf", &kvs);
    assert!(m.contains("qwen4exp.full_attention_interval"), "{m}");
    assert!(m.contains("0 は不正"), "{m}");
}

// ---------------------------------------------------------------------------
// 比の不整合
// ---------------------------------------------------------------------------

#[test]
fn inconsistent_ratios_are_rejected() {
    let dir = TempDir::new("ratios");

    // head_count_kv > head_count
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.attention.head_count", Kv::U32(2));
    set(&mut kvs, "qwen4exp.attention.head_count_kv", Kv::U32(4));
    let m = params_err(&dir, "kv_gt.gguf", &kvs);
    assert!(m.contains("整数倍でない"), "kv>heads: {m}");

    // head_count % head_count_kv != 0
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.attention.head_count", Kv::U32(6));
    set(&mut kvs, "qwen4exp.attention.head_count_kv", Kv::U32(4));
    let m = params_err(&dir, "kv_nd.gguf", &kvs);
    assert!(m.contains("整数倍でない"), "非整除: {m}");

    // expert_used_count > expert_count
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.expert_count", Kv::U32(4));
    set(&mut kvs, "qwen4exp.expert_used_count", Kv::U32(5));
    let m = params_err(&dir, "expert_over.gguf", &kvs);
    assert!(m.contains("expert_count = 4 を超える"), "{m}");

    // expert_count = 0 かつ expert_used_count > 0
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.expert_count", Kv::U32(0));
    set(&mut kvs, "qwen4exp.expert_used_count", Kv::U32(2));
    let m = params_err(&dir, "expert0.gguf", &kvs);
    assert!(m.contains("qwen4exp.expert_count: 0 は不正"), "{m}");
}

#[test]
fn embedding_length_not_divisible_by_head_count_is_rejected_by_dense_loaders() {
    // qwen4exp は hidden != heads*head_dim を許すが、gpt2 / llama は
    // head_dim を hidden/heads から導くため非整除は形状不整合になる。
    let dir = TempDir::new("embd_head");
    let cfg = serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": 10,
        "num_attention_heads": 3,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 1
    });
    dir.write_config(&cfg);
    let m = load_err_msg(dir.path());
    assert!(m.contains("と違う"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

// ---------------------------------------------------------------------------
// 負の符号付き整数 (2 の補数で u64::MAX に化ける値)
// ---------------------------------------------------------------------------

#[test]
fn negative_i32_counts_are_rejected() {
    let keys = [
        "qwen4exp.block_count",
        "qwen4exp.context_length",
        "qwen4exp.embedding_length",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
        "qwen4exp.attention.key_length",
        "qwen4exp.attention.value_length",
        "qwen4exp.rope.dimension_count",
        "qwen4exp.expert_count",
        "qwen4exp.expert_used_count",
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.expert_shared_feed_forward_length",
        "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",
        "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",
        "qwen4exp.ssm.inner_size",
        "qwen4exp.full_attention_interval",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank",
        "qwen4exp.attention.indexer.head_count",
        "qwen4exp.attention.indexer.key_length",
        "qwen4exp.attention.indexer.top_k",
    ];
    for key in keys {
        let dir = TempDir::new("neg");
        let mut kvs = base_kvs();
        set(&mut kvs, key, Kv::I32(-1));
        let m = params_err(&dir, "neg.gguf", &kvs);
        assert!(m.contains(key), "{key}: キー名が無い: {m}");
        assert!(m.contains("負の整数"), "{key}: 負値の説明が無い: {m}");
    }
}

#[test]
fn negative_i64_count_is_rejected() {
    let dir = TempDir::new("neg_i64");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.expert_count", Kv::I64(-1));
    let m = params_err(&dir, "neg_i64.gguf", &kvs);
    assert!(m.contains("負の整数"), "{m}");
}

#[test]
fn moe_layout_does_not_wrap_negative_counts() {
    // GgufFile::moe_layout も負の符号付き整数を巨大な個数として返さない。
    let dir = TempDir::new("moe_neg");
    let kvs = vec![
        ("general.architecture".into(), Kv::Str("qwen35".into())),
        ("qwen35.block_count".into(), Kv::U32(1)),
        ("qwen35.expert_count".into(), Kv::I32(-1)),
        ("qwen35.expert_used_count".into(), Kv::U32(1)),
        ("qwen35.expert_feed_forward_length".into(), Kv::U32(16)),
    ];
    let f = open_gguf(&dir, "moe_neg.gguf", &kvs);
    assert!(
        f.moe_layout().is_none(),
        "負の expert_count が MoE として通った"
    );
}

// ---------------------------------------------------------------------------
// 必須キー欠落 / 型違い / 未知アーキ
// ---------------------------------------------------------------------------

#[test]
fn missing_required_keys_are_rejected() {
    let keys = [
        "qwen4exp.block_count",
        "qwen4exp.context_length",
        "qwen4exp.embedding_length",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
        "qwen4exp.attention.key_length",
        "qwen4exp.attention.value_length",
        "qwen4exp.attention.layer_norm_rms_epsilon",
        "qwen4exp.rope.dimension_count",
        "qwen4exp.rope.dimension_sections",
        "qwen4exp.rope.freq_base",
        "qwen4exp.expert_count",
        "qwen4exp.expert_used_count",
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.expert_shared_feed_forward_length",
        "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",
        "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",
        "qwen4exp.ssm.inner_size",
        "qwen4exp.full_attention_interval",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank",
        "qwen4exp.attention.indexer.head_count",
        "qwen4exp.attention.indexer.key_length",
        "qwen4exp.attention.indexer.top_k",
        "qwen4exp.attention.compress_ratios",
        "tokenizer.ggml.tokens",
    ];
    for key in keys {
        let dir = TempDir::new("missing");
        let mut kvs = base_kvs();
        drop_kv(&mut kvs, key);
        let m = params_err(&dir, "missing.gguf", &kvs);
        assert!(m.contains("キーが無い"), "{key}: {m}");
        assert!(m.contains(key), "{key}: キー名が無い: {m}");
    }
}

#[test]
fn wrong_value_types_are_rejected() {
    let cases: [(&str, Kv); 5] = [
        ("qwen4exp.block_count", Kv::Str("2".into())),
        ("qwen4exp.attention.head_count", Kv::Str("2".into())),
        ("qwen4exp.expert_used_count", Kv::F32(2.0)),
        ("qwen4exp.ssm.state_size", Kv::ArrU32(vec![8])),
        ("qwen4exp.ssm.conv_kernel", Kv::Str("4".into())),
    ];
    for (key, v) in cases {
        let dir = TempDir::new("type");
        let mut kvs = base_kvs();
        set(&mut kvs, key, v);
        let m = params_err(&dir, "type.gguf", &kvs);
        assert!(m.contains(key), "{key}: キー名が無い: {m}");
        assert!(m.contains("整数でない"), "{key}: 型の説明が無い: {m}");
    }
}

#[test]
fn unknown_architecture_strings_are_rejected() {
    for arch in ["qwen35", "qwen3_5", "llama", "gpt2", "unknown", ""] {
        let dir = TempDir::new("arch");
        let mut kvs = base_kvs();
        set(&mut kvs, "general.architecture", Kv::Str(arch.into()));
        let m = params_err(&dir, "arch.gguf", &kvs);
        assert!(m.contains("期待 'qwen4exp' と違う"), "arch={arch:?}: {m}");
    }
}

// ---------------------------------------------------------------------------
// 巨大値
// ---------------------------------------------------------------------------

#[test]
fn huge_block_count_is_rejected_before_allocation() {
    for n in [1_000_000u32, u32::MAX] {
        let dir = TempDir::new("huge_layers");
        let mut kvs = base_kvs();
        set(&mut kvs, "qwen4exp.block_count", Kv::U32(n));
        let m = params_err(&dir, "huge.gguf", &kvs);
        assert!(m.contains("qwen4exp.block_count"), "n={n}: {m}");
        assert!(m.contains("上限"), "n={n}: {m}");
    }
}

#[test]
fn huge_vocab_and_layer_counts_fail_cleanly_in_dense_loaders() {
    // u32::MAX はトークン id 空間に収まる境界 (既存契約) なので、その +1 を
    // 「語彙が大きすぎる」の境界として固定する。
    let over = u32::MAX as u64 + 1;
    let dir = TempDir::new("huge_vocab");
    let cfg = serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": over,
        "num_hidden_layers": 1
    });
    dir.write_config(&cfg);
    let m = load_err_msg(dir.path());
    assert!(m.contains("トークン id (u32) の空間を超える"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");

    // u32::MAX 自体は表現可能 (境界)。panic / OOM せず Err まで進む。
    let dir = TempDir::new("max_vocab");
    let cfg = serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": u32::MAX as u64,
        "num_hidden_layers": 1
    });
    dir.write_config(&cfg);
    assert!(load_model(dir.path(), QuantMode::Fp32).is_err());

    // 100 万層の config も panic せず Err。
    let dir = TempDir::new("huge_layers_cfg");
    let cfg = serde_json::json!({
        "model_type": "gpt2",
        "n_embd": 8,
        "n_head": 2,
        "n_ctx": 8,
        "vocab_size": 8,
        "n_layer": 1_000_000u64
    });
    dir.write_config(&cfg);
    assert!(load_model(dir.path(), QuantMode::Fp32).is_err());
}

#[test]
fn validate_attn_config_boundary_matches_token_id_space() {
    validate_attn_config(8, 2, 1, 4, u32::MAX as usize, 16)
        .expect("vocab_size == u32::MAX はトークン id 空間に収まる");
    let e = validate_attn_config(8, 2, 1, 4, u32::MAX as usize + 1, 16)
        .expect_err("u32 空間を超える語彙は不正");
    assert!(e.to_string().contains("トークン id (u32) の空間を超える"));
    let e =
        validate_hidden_matches_heads(usize::MAX, usize::MAX, 2).expect_err("積が usize を超える");
    assert!(e.to_string().contains("usize を超える"));
}

// ---------------------------------------------------------------------------
// qwen3_5 (config.json) の退化 GDN / attention
// ---------------------------------------------------------------------------

fn qwen35_cfg() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4
    })
}

#[test]
fn qwen35_zero_gdn_dimensions_are_rejected_before_gguf() {
    for (key, want) in [
        ("linear_num_key_heads", "linear_num_key_heads"),
        ("linear_num_value_heads", "linear_num_value_heads"),
        ("linear_key_head_dim", "linear_key_head_dim"),
        ("linear_value_head_dim", "linear_value_head_dim"),
        ("linear_conv_kernel_dim", "linear_conv_kernel_dim"),
    ] {
        let dir = TempDir::new("q35_zero");
        let mut cfg = qwen35_cfg();
        cfg[key] = serde_json::json!(0);
        dir.write_config(&cfg);
        let m = load_err_msg(dir.path());
        assert!(m.contains(want), "{key}: {m}");
        assert!(
            !m.contains("GGUF ファイルが見つかりません"),
            "GGUF を開こうとした: {m}"
        );
    }
}

#[test]
fn qwen35_misaligned_gdn_head_repeat_is_rejected_before_gguf() {
    let dir = TempDir::new("q35_repeat");
    let mut cfg = qwen35_cfg();
    cfg["linear_num_key_heads"] = serde_json::json!(2);
    cfg["linear_num_value_heads"] = serde_json::json!(3); // 3 % 2 != 0
    dir.write_config(&cfg);
    let m = load_err_msg(dir.path());
    assert!(m.contains("整数倍ではありません"), "{m}");
    assert!(
        !m.contains("GGUF ファイルが見つかりません"),
        "GGUF を開こうとした: {m}"
    );
}

#[test]
fn qwen35_zero_attention_dimensions_are_rejected_before_gguf() {
    for (key, want) in [
        ("hidden_size", "hidden_size が 0"),
        ("num_attention_heads", "num_attention_heads が 0"),
        ("num_key_value_heads", "num_key_value_heads が 0"),
        ("head_dim", "head_dim が 0"),
        ("intermediate_size", "intermediate_size が 0"),
        ("vocab_size", "vocab_size が 0"),
    ] {
        let dir = TempDir::new("q35_attn");
        let mut cfg = qwen35_cfg();
        cfg[key] = serde_json::json!(0);
        dir.write_config(&cfg);
        let m = load_err_msg(dir.path());
        assert!(m.contains(want), "{key}: {m}");
        assert!(
            !m.contains("GGUF ファイルが見つかりません"),
            "GGUF を開こうとした: {m}"
        );
    }
}

#[test]
fn qwen35_zero_layers_is_rejected_after_gguf_open() {
    // qwen35 の層数は config を正とするが、読み取りは GGUF を開いた後。
    // 合成 GGUF を置いて、0 層が説明付き Err になることを固定する。
    let dir = TempDir::new("q35_layers");
    let mut cfg = qwen35_cfg();
    cfg["num_hidden_layers"] = serde_json::json!(0);
    dir.write_config(&cfg);
    write_gguf(
        &dir.path().join("model.gguf"),
        &[("general.architecture".into(), Kv::Str("qwen35".into()))],
    );
    let m = load_err_msg(dir.path());
    assert!(m.contains("num_hidden_layers が 0"), "{m}");
}

// ---------------------------------------------------------------------------
// 壊れた config.json
// ---------------------------------------------------------------------------

fn load_err_msg(dir: &Path) -> String {
    match load_model(dir, QuantMode::Fp32) {
        Ok(_) => panic!("ロードが成功してはいけない: {}", dir.display()),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn malformed_config_json_is_rejected() {
    let dir = TempDir::new("badjson");
    std::fs::write(dir.path().join("config.json"), b"{not json").expect("write");
    assert!(load_model(dir.path(), QuantMode::Fp32).is_err());

    let dir = TempDir::new("nokind");
    dir.write_config(&serde_json::json!({"n_embd": 8}));
    let m = load_err_msg(dir.path());
    assert!(m.contains("未対応の model_type"), "{m}");

    for ty in ["llama", "gemma", "qwen4exp", ""] {
        let dir = TempDir::new("unknown");
        dir.write_config(&serde_json::json!({"model_type": ty}));
        let m = load_err_msg(dir.path());
        assert!(m.contains("未対応の model_type"), "model_type={ty:?}: {m}");
    }

    let dir = TempDir::new("missing_key");
    let cfg = serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": 8
    });
    dir.write_config(&cfg);
    let m = load_err_msg(dir.path());
    assert!(m.contains("num_hidden_layers"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

// ---------------------------------------------------------------------------
// 決定的な境界スイープ (panic / 不変条件違反が無いこと)
// ---------------------------------------------------------------------------

#[test]
fn deterministic_boundary_sweep_never_panics() {
    let keys = [
        "qwen4exp.block_count",
        "qwen4exp.context_length",
        "qwen4exp.embedding_length",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
        "qwen4exp.attention.key_length",
        "qwen4exp.attention.value_length",
        "qwen4exp.rope.dimension_count",
        "qwen4exp.expert_count",
        "qwen4exp.expert_used_count",
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.expert_shared_feed_forward_length",
        "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",
        "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",
        "qwen4exp.ssm.inner_size",
        "qwen4exp.full_attention_interval",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank",
        "qwen4exp.attention.indexer.head_count",
        "qwen4exp.attention.indexer.key_length",
        "qwen4exp.attention.indexer.top_k",
    ];
    let values = [
        Kv::U32(0),
        Kv::U32(1),
        Kv::U32(u32::MAX),
        Kv::I32(-1),
        Kv::I64(-1),
    ];
    let dir = TempDir::new("sweep");
    let mut ok = 0usize;
    let mut err = 0usize;
    for key in keys {
        for v in &values {
            let mut kvs = base_kvs();
            let replacement = match v {
                Kv::U32(x) => Kv::U32(*x),
                Kv::I32(x) => Kv::I32(*x),
                Kv::I64(x) => Kv::I64(*x),
                _ => unreachable!(),
            };
            set(&mut kvs, key, replacement);
            let f = open_gguf(&dir, "sweep.gguf", &kvs);
            match Qwen4ExpParams::from_meta(&f) {
                Ok(p) => {
                    ok += 1;
                    assert!(p.n_layer > 0, "{key}: n_layer=0 が通った");
                    assert!(p.n_embd > 0, "{key}: n_embd=0 が通った");
                    assert!(p.n_head > 0, "{key}: n_head=0 が通った");
                    assert!(p.n_head_kv > 0, "{key}: n_head_kv=0 が通った");
                    assert_eq!(p.n_head % p.n_head_kv, 0, "{key}: GQA 非整除が通った");
                    assert!(p.n_expert_used > 0, "{key}: expert_used=0 が通った");
                    assert!(
                        p.n_expert_used <= p.n_expert,
                        "{key}: expert_used > expert_count が通った"
                    );
                    assert!(p.ssm_d_conv > 0, "{key}: conv_kernel=0 が通った");
                    assert!(p.ssm_d_state > 0, "{key}: state_size=0 が通った");
                    assert!(p.ssm_n_group > 0, "{key}: group_count=0 が通った");
                    assert!(p.ssm_dt_rank > 0, "{key}: time_step_rank=0 が通った");
                    assert!(p.full_attn_interval > 0, "{key}: interval=0 が通った");
                    assert!(p.n_hc > 1, "{key}: hc<=1 が通った");
                    assert!(p.n_vocab > 0, "{key}: vocab=0 が通った");
                }
                Err(_) => err += 1,
            }
        }
    }
    assert!(
        ok > 0,
        "健全な変異が 1 件も通らなかった (スイープが効いていない)"
    );
    assert!(err > 0, "壊れた変異が 1 件も落ちなかった");
    assert_eq!(ok + err, 23 * 5, "全ケースを評価していない");
}
