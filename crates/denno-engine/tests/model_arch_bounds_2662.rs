//! Task 2662: model/ の config 構築 (アーキ境界) の監査。
//!
//! 対象 (公開 API のみ):
//! - `validate_attn_config` / `validate_hidden_matches_heads` の 0 次元・
//!   head 数の非整除・乗算オーバーフローが panic ではなく説明付き Err になること
//! - `load_model` 経由の llama 系が `intermediate_size == 0` (潰れた MLP) と
//!   `heads * head_dim` のオーバーフローを**重みを開く前**に拒否すること
//! - `load_model` 経由の qwen3_5 が同じ 2 つに加え、GGUF の `block_count` と
//!   config の `num_hidden_layers` の不一致 (層数の食い違い) を拒否すること
//! - qwen4exp の `from_meta` が `compress_ratios` の要素数 (層数) と
//!   `ssm.inner_size` の整合 (state_size * time_step_rank) を拒否すること
//!
//! CPU のみ・実モデルは開かない (合成 GGUF と config.json だけの一時ディレクトリ)。
//! デバッグ出力なし。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{Qwen4ExpError, Qwen4ExpParams};
use denno_engine::model::{load_model, validate_attn_config, validate_hidden_matches_heads};
use denno_engine::quant::QuantMode;

// GGUF メタデータ型 id (gguf.h enum gguf_type)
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
            std::env::temp_dir().join(format!("denno_mab2662_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write_config(&self, cfg: &serde_json::Value) {
        let p = self.0.join("config.json");
        std::fs::write(&p, serde_json::to_vec(cfg).expect("json")).expect("config.json");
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

fn open_gguf(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> GgufFile {
    let p = dir.path().join(name);
    write_gguf(&p, kvs);
    GgufFile::open(&p).expect("open 合成 GGUF")
}

// ---------------------------------------------------------------------------
// config.json の形状検証 (純関数)
// ---------------------------------------------------------------------------

fn err_text(e: anyhow::Error) -> String {
    format!("{e:#}")
}

#[test]
fn shape_zero_dims_are_all_rejected() {
    // (hidden, heads, kv_heads, head_dim, vocab, ctx, 期待するメッセージ)
    let cases: [(usize, usize, usize, usize, usize, usize, &str); 6] = [
        (0, 2, 1, 4, 8, 16, "hidden_size が 0"),
        (8, 0, 1, 4, 8, 16, "num_attention_heads が 0"),
        (8, 2, 0, 4, 8, 16, "num_key_value_heads が 0"),
        (8, 2, 1, 0, 8, 16, "head_dim が 0"),
        (8, 2, 1, 4, 0, 16, "vocab_size が 0"),
        (8, 2, 1, 4, 8, 0, "max_position_embeddings が 0"),
    ];
    for (hidden, heads, kv, dh, vocab, ctx, want) in cases {
        let e = validate_attn_config(hidden, heads, kv, dh, vocab, ctx).expect_err(&format!(
            "({hidden},{heads},{kv},{dh},{vocab},{ctx}) は不正"
        ));
        let m = err_text(e);
        assert!(m.contains(want), "want={want:?} got={m:?}");
    }
}

#[test]
fn shape_rejects_non_divisible_heads_in_both_directions() {
    // kv_heads が heads を割り切れない
    let m = err_text(validate_attn_config(12, 3, 2, 4, 8, 16).unwrap_err());
    assert!(m.contains("整数倍でない"), "{m}");
    // kv_heads > heads も同じ規則で落ちる
    let m = err_text(validate_attn_config(8, 2, 4, 4, 8, 16).unwrap_err());
    assert!(m.contains("整数倍でない"), "{m}");
}

#[test]
fn hidden_mul_overflow_is_error_not_panic() {
    // heads * head_dim が usize を超える: checked_mul で Err にする (panic しない)
    let m = err_text(validate_hidden_matches_heads(usize::MAX, usize::MAX, 2).unwrap_err());
    assert!(m.contains("usize を超える"), "{m}");
    // 境界: ちょうど収まる組み合わせは通る
    validate_hidden_matches_heads(usize::MAX, 1, usize::MAX).expect("1 * usize::MAX は収まる");
}

// ---------------------------------------------------------------------------
// llama 系 (qwen2 / qwen3): 0 次元とオーバーフロー
// ---------------------------------------------------------------------------

fn llama_cfg(model_type: &str) -> serde_json::Value {
    serde_json::json!({
        "model_type": model_type,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 1,
    })
}

fn load_err(dir: &Path, tag: &str) -> anyhow::Error {
    match load_model(dir, QuantMode::Fp32) {
        Ok(_) => panic!("{tag}: ロードが成功してはいけない"),
        Err(e) => e,
    }
}

#[test]
fn llama_zero_intermediate_size_is_rejected_before_weights() {
    for ty in ["qwen2", "qwen3"] {
        let dir = TempDir::new("llama_ff0");
        let mut cfg = llama_cfg(ty);
        cfg["intermediate_size"] = serde_json::json!(0);
        dir.write_config(&cfg);
        let m = err_text(load_err(dir.path(), ty));
        assert!(m.contains("intermediate_size が 0"), "{ty}: {m}");
        assert!(
            !m.contains("重みファイル"),
            "{ty}: 形状検証より後に進んだ: {m}"
        );
    }
}

#[test]
fn llama_head_dim_overflow_is_rejected_before_weights() {
    let dir = TempDir::new("llama_dhover");
    let mut cfg = llama_cfg("qwen2");
    // heads(2) * head_dim(u64::MAX) が usize を超える
    cfg["head_dim"] = serde_json::json!(u64::MAX);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "dh_overflow"));
    assert!(m.contains("usize を超える"), "{m}");
    assert!(!m.contains("重みファイル"), "形状検証より後に進んだ: {m}");
}

// ---------------------------------------------------------------------------
// qwen3_5: 0 次元・オーバーフロー・GGUF 層数不一致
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
        "num_hidden_layers": 2,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
    })
}

#[test]
fn qwen35_zero_intermediate_size_is_rejected_before_gguf() {
    let dir = TempDir::new("q35_ff0");
    let mut cfg = qwen35_cfg();
    cfg["intermediate_size"] = serde_json::json!(0);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "q35_ff0"));
    assert!(m.contains("intermediate_size が 0"), "{m}");
    assert!(!m.contains("GGUF"), "形状検証より後に進んだ: {m}");
}

#[test]
fn qwen35_head_dim_overflow_is_rejected_before_gguf() {
    let dir = TempDir::new("q35_dhover");
    let mut cfg = qwen35_cfg();
    cfg["num_attention_heads"] = serde_json::json!(2);
    cfg["head_dim"] = serde_json::json!(u64::MAX);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "q35_dhover"));
    assert!(m.contains("usize を超える"), "{m}");
    assert!(!m.contains("GGUF"), "形状検証より後に進んだ: {m}");
}

fn qwen35_gguf_kvs(arch: &'static str, block_count: u32) -> Vec<(String, Kv)> {
    vec![
        ("general.architecture".into(), Kv::Str(arch)),
        (format!("{arch}.block_count"), Kv::U32(block_count)),
    ]
}

#[test]
fn qwen35_gguf_block_count_below_config_layers_is_rejected() {
    let dir = TempDir::new("q35_bc_low");
    dir.write_config(&qwen35_cfg()); // num_hidden_layers = 2
    let p = dir.path().join("model.gguf");
    write_gguf(&p, &qwen35_gguf_kvs("qwen35", 1));
    let m = err_text(load_err(dir.path(), "bc_low"));
    assert!(m.contains("block_count (1)"), "{m}");
    assert!(m.contains("超過"), "{m}");
}

#[test]
fn qwen35_gguf_extra_layers_without_nextn_are_rejected() {
    let dir = TempDir::new("q35_bc_high");
    dir.write_config(&qwen35_cfg()); // num_hidden_layers = 2
    let p = dir.path().join("model.gguf");
    // block_count = 3 だが nextn_predict_layers が無い = 構造ミスマッチ
    write_gguf(&p, &qwen35_gguf_kvs("qwen35", 3));
    let m = err_text(load_err(dir.path(), "bc_high"));
    assert!(m.contains("nextn_predict_layers (0)"), "{m}");
    assert!(m.contains("不一致"), "{m}");
}

// ---------------------------------------------------------------------------
// qwen4exp: 層数と ssm 形状の不一致
// ---------------------------------------------------------------------------

const LAYERS: usize = 4;
const N_EMBD: u32 = 16;
const HEAD: u32 = 4;

fn qwen4exp_kvs() -> Vec<(String, Kv)> {
    let mut kvs: Vec<(String, Kv)> = vec![
        ("general.architecture".into(), Kv::Str("qwen4exp")),
        ("qwen4exp.block_count".into(), Kv::U32(LAYERS as u32)),
        ("qwen4exp.context_length".into(), Kv::U32(1024)),
        ("qwen4exp.embedding_length".into(), Kv::U32(N_EMBD)),
        ("qwen4exp.attention.head_count".into(), Kv::U32(2)),
        ("qwen4exp.attention.head_count_kv".into(), Kv::U32(1)),
        ("qwen4exp.attention.key_length".into(), Kv::U32(HEAD)),
        ("qwen4exp.attention.value_length".into(), Kv::U32(HEAD)),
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
            Kv::ArrU32(vec![0, 2, 0, 2]),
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

fn params_err(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> String {
    let f = open_gguf(dir, name, kvs);
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("{name}: エラーになるはずが通った"),
        Err(Qwen4ExpError(errs)) => errs.join("\n"),
    }
}

#[test]
fn qwen4exp_compress_ratio_count_must_match_layers() {
    let dir = TempDir::new("q4_ratio_len");
    let mut kvs = qwen4exp_kvs();
    // block_count = 4 に対して 3 要素 (層数の食い違い)
    set_kv(
        &mut kvs,
        "attention.compress_ratios",
        Kv::ArrU32(vec![0, 2, 0]),
    );
    let m = params_err(&dir, "ratio_len.gguf", &kvs);
    assert!(m.contains("3 要素が block_count = 4 と違う"), "{m}");
}

#[test]
fn qwen4exp_ssm_inner_size_must_equal_state_times_rank() {
    let dir = TempDir::new("q4_inner");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "ssm.inner_size", Kv::U32(9)); // 4 * 2 = 8 と違う
    let m = params_err(&dir, "inner.gguf", &kvs);
    assert!(m.contains("ssm.inner_size: 9"), "{m}");
    assert!(m.contains("state_size * time_step_rank = 8"), "{m}");
}

#[test]
fn qwen4exp_valid_metadata_still_loads() {
    // 上の 2 テストが「常に Err」で空振りしていないことの対照。
    let dir = TempDir::new("q4_ok");
    let f = open_gguf(&dir, "ok.gguf", &qwen4exp_kvs());
    let p = Qwen4ExpParams::from_meta(&f).expect("有効なメタデータは通る");
    assert_eq!(p.n_layer, LAYERS);
    assert_eq!(p.n_embd, N_EMBD as usize);
}
