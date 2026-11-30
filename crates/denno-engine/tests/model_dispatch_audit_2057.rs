//! Task 2057: model/ の config 検証とハイブリッド層スケジュールの監査。
//!
//! 対象 (公開 API のみ):
//! - `validate_attn_config` / `validate_hidden_matches_heads` (config.json の形状)
//! - `load_model` 経由の各ローダが、壊れた config.json を**重みを開く前**に
//!   説明付き Err で拒否すること (panic・0 除算をしない)
//! - `Qwen4ExpParams::from_meta` が壊れた GGUF メタデータ (0 expert / top_k 超過 /
//!   KV ヘッドの除数不正 / 0 文脈長 / 空語彙 / RoPE の範囲外) を拒否すること
//! - 正常なハイブリッド構成の層スケジュールが決定的であること
//!
//! CPU のみ・実モデルは開かない (メタデータだけの合成 GGUF と config.json のみの
//! 一時ディレクトリ)。デバッグ出力なし。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{LayerKind, Qwen4ExpError, Qwen4ExpParams};
use denno_engine::model::{load_model, validate_attn_config, validate_hidden_matches_heads};
use denno_engine::quant::QuantMode;

// GGUF メタデータ型 id (gguf.h enum gguf_type)
const GT_U32: u32 = 4;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

const ALIGN: usize = 32;

// ---------------------------------------------------------------------------
// 一時ディレクトリ (テスト終了時に消す)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("denno_mda2057_{tag}_{}_{n}", std::process::id()));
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

/// テンソル 0 本の GGUF v3 を書き出す (`from_meta` はメタデータだけ読む)。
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
// 有効な qwen4exp メタデータ (小さい次元で実ファイルと同じ構造)
// ---------------------------------------------------------------------------

const LAYERS: usize = 8;
const N_EMBD: u32 = 16;
const N_HEAD: u32 = 4;
const N_HEAD_KV: u32 = 2;
const HEAD: u32 = 4;
const N_EXPERT: u32 = 4;
const N_EXPERT_USED: u32 = 2;
const N_FF: u32 = 16;
const SSM_CONV: u32 = 4;
const SSM_STATE: u32 = 4;
const SSM_GROUP: u32 = 2;
const SSM_DT: u32 = 2;
const SSM_INNER: u32 = 8; // state * dt
const INTERVAL: u32 = 4;
const N_VOCAB: u32 = 8;

fn qwen4exp_kvs() -> Vec<(String, Kv)> {
    let mut ratios = vec![0u32; LAYERS];
    for (il, r) in ratios.iter_mut().enumerate() {
        if (il + 1) % INTERVAL as usize == 0 {
            *r = 2;
        }
    }
    let mut kvs: Vec<(String, Kv)> = vec![
        ("general.architecture".into(), Kv::Str("qwen4exp")),
        ("qwen4exp.block_count".into(), Kv::U32(LAYERS as u32)),
        ("qwen4exp.context_length".into(), Kv::U32(1024)),
        ("qwen4exp.embedding_length".into(), Kv::U32(N_EMBD)),
        ("qwen4exp.attention.head_count".into(), Kv::U32(N_HEAD)),
        (
            "qwen4exp.attention.head_count_kv".into(),
            Kv::U32(N_HEAD_KV),
        ),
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
        ("qwen4exp.expert_count".into(), Kv::U32(N_EXPERT)),
        ("qwen4exp.expert_used_count".into(), Kv::U32(N_EXPERT_USED)),
        ("qwen4exp.expert_feed_forward_length".into(), Kv::U32(N_FF)),
        (
            "qwen4exp.expert_shared_feed_forward_length".into(),
            Kv::U32(N_FF),
        ),
        ("qwen4exp.ssm.conv_kernel".into(), Kv::U32(SSM_CONV)),
        ("qwen4exp.ssm.state_size".into(), Kv::U32(SSM_STATE)),
        ("qwen4exp.ssm.group_count".into(), Kv::U32(SSM_GROUP)),
        ("qwen4exp.ssm.time_step_rank".into(), Kv::U32(SSM_DT)),
        ("qwen4exp.ssm.inner_size".into(), Kv::U32(SSM_INNER)),
        ("qwen4exp.full_attention_interval".into(), Kv::U32(INTERVAL)),
        ("qwen4exp.hyper_connection.count".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.low_rank".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.head_count".into(), Kv::U32(2)),
        ("qwen4exp.attention.indexer.key_length".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.top_k".into(), Kv::U32(8)),
        (
            "qwen4exp.attention.compress_ratios".into(),
            Kv::ArrU32(ratios),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            Kv::ArrStr(vec![String::new(); N_VOCAB as usize]),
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

fn params_err(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> Vec<String> {
    let f = open_gguf(dir, name, kvs);
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("{name}: エラーになるはずが通った"),
        Err(Qwen4ExpError(errs)) => errs,
    }
}

fn joined(errs: &[String]) -> String {
    errs.join("\n")
}

// ---------------------------------------------------------------------------
// config.json の形状検証 (純関数)
// ---------------------------------------------------------------------------

#[test]
fn shape_validator_accepts_valid_shapes() {
    // Qwen2.5-0.5B 相当 / Qwen3-4B 相当 / 27B 相当 (heads*dh != hidden でも
    // 共通部は通る。hidden の一致はファミリー別の追加検査)。
    for (hidden, heads, kv, dh) in [
        (896usize, 14usize, 2usize, 64usize),
        (2560, 32, 8, 128),
        (5120, 24, 4, 256),
    ] {
        validate_attn_config(hidden, heads, kv, dh, 151_936, 32_768).expect("有効な形状");
    }
}

#[test]
fn shape_validator_rejects_zero_heads_without_panicking() {
    // head_dim 未指定 = hidden_size / heads が作れない → 0 として渡る
    let e = validate_attn_config(896, 0, 2, 0, 151_936, 32_768).unwrap_err();
    let m = format!("{e:#}");
    assert!(m.contains("num_attention_heads が 0"), "{m}");
    assert!(m.contains("head_dim が 0"), "{m}");
}

#[test]
fn shape_validator_rejects_kv_head_divisor() {
    let e = validate_attn_config(12, 3, 2, 4, 8, 16).unwrap_err();
    let m = format!("{e:#}");
    assert!(m.contains("整数倍でない"), "{m}");
    assert!(m.contains("num_key_value_heads(2)"), "{m}");
}

#[test]
fn shape_validator_rejects_zero_vocab_and_context() {
    let e = validate_attn_config(8, 2, 1, 4, 0, 0).unwrap_err();
    let m = format!("{e:#}");
    assert!(m.contains("vocab_size が 0"), "{m}");
    assert!(m.contains("max_position_embeddings が 0"), "{m}");
}

#[test]
fn hidden_must_equal_heads_times_head_dim() {
    validate_hidden_matches_heads(896, 14, 64).expect("896 = 14 * 64");
    let e = validate_hidden_matches_heads(896, 14, 63).unwrap_err();
    assert!(
        format!("{e:#}").contains("hidden_size(896) と違う"),
        "{e:#}"
    );
}

// ---------------------------------------------------------------------------
// load_model: 壊れた config.json は重みを開く前に Err
// ---------------------------------------------------------------------------

fn load_err(dir: &Path, tag: &str) -> anyhow::Error {
    match load_model(dir, QuantMode::Fp32) {
        Ok(_) => panic!("{tag}: ロードが成功してはいけない"),
        Err(e) => e,
    }
}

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

#[test]
fn llama_zero_heads_is_descriptive_error_not_div_by_zero() {
    for ty in ["qwen2", "qwen3"] {
        let dir = TempDir::new("llama_heads0");
        let mut cfg = llama_cfg(ty);
        cfg["num_attention_heads"] = serde_json::json!(0);
        cfg["num_key_value_heads"] = serde_json::json!(0);
        dir.write_config(&cfg);
        let m = format!("{:#}", load_err(dir.path(), ty));
        assert!(m.contains("num_attention_heads が 0"), "{ty}: {m}");
        assert!(
            !m.contains("重みファイル"),
            "{ty}: 形状検証より後に進んだ: {m}"
        );
    }
}

/// 2026-11-30: head_dim を config が明示するとき、heads*head_dim と hidden_size の
/// 不一致は正しい形 (Qwen3-0.6B は 16*128=2048 != 1024)。task 2057 はこれを拒否して
/// GitHub CI の exactness (Qwen3-0.6B のロード) を壊したので、形状検証は通し、
/// 先の重みファイルの段で止まることを固定する。
#[test]
fn llama_explicit_head_dim_may_differ_from_hidden() {
    let dir = TempDir::new("llama_dh");
    let mut cfg = llama_cfg("qwen3");
    cfg["head_dim"] = serde_json::json!(3); // 2 * 3 != hidden 8 だが明示なので正
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "dh"));
    assert!(!m.contains("hidden_size(8)"), "明示の head_dim を形状不正にした: {m}");
    assert!(m.contains("重みファイル"), "形状検証の先 (重み) で止まるはず: {m}");
}

#[test]
fn llama_kv_head_divisor_and_zero_ctx_vocab_are_rejected() {
    let dir = TempDir::new("llama_kv");
    let mut cfg = llama_cfg("qwen2");
    cfg["num_attention_heads"] = serde_json::json!(3);
    cfg["num_key_value_heads"] = serde_json::json!(2);
    cfg["head_dim"] = serde_json::json!(4); // 3 * 4 != 8 も同時に出る
    cfg["max_position_embeddings"] = serde_json::json!(0);
    cfg["vocab_size"] = serde_json::json!(0);
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "kv"));
    assert!(m.contains("整数倍でない"), "{m}");
    assert!(m.contains("vocab_size が 0"), "{m}");
    assert!(m.contains("max_position_embeddings が 0"), "{m}");
}

#[test]
fn llama_zero_layers_is_rejected() {
    let dir = TempDir::new("llama_layers0");
    let mut cfg = llama_cfg("qwen2");
    cfg["num_hidden_layers"] = serde_json::json!(0);
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "layers0"));
    assert!(m.contains("num_hidden_layers が 0"), "{m}");
}

#[test]
fn gpt2_zero_heads_and_indivisible_embed_are_rejected() {
    let dir = TempDir::new("gpt2_heads0");
    let cfg = serde_json::json!({
        "model_type": "gpt2",
        "n_embd": 8,
        "n_head": 0,
        "n_ctx": 16,
        "vocab_size": 8,
        "n_layer": 1,
    });
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "gpt2_heads0"));
    assert!(m.contains("num_attention_heads が 0"), "{m}");

    // n_embd が n_head で割り切れない = head_dim 不一致
    let dir = TempDir::new("gpt2_indiv");
    let cfg = serde_json::json!({
        "model_type": "gpt2",
        "n_embd": 10,
        "n_head": 3,
        "n_ctx": 16,
        "vocab_size": 8,
        "n_layer": 1,
    });
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "gpt2_indiv"));
    assert!(m.contains("hidden_size(10) と違う"), "{m}");
}

fn qwen35_cfg() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 8,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
    })
}

#[test]
fn qwen35_gdn_zero_key_heads_is_rejected_not_modulo_by_zero() {
    let dir = TempDir::new("q35_gdn0");
    let mut cfg = qwen35_cfg();
    cfg["linear_num_key_heads"] = serde_json::json!(0);
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "gdn0"));
    assert!(m.contains("linear_num_key_heads"), "{m}");
    assert!(!m.contains("GGUF"), "形状検証より後に進んだ: {m}");
}

#[test]
fn qwen35_zero_heads_and_bad_rope_span_are_rejected() {
    let dir = TempDir::new("q35_heads0");
    let mut cfg = qwen35_cfg();
    cfg["num_attention_heads"] = serde_json::json!(0);
    cfg["num_key_value_heads"] = serde_json::json!(0);
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "q35_heads0"));
    assert!(m.contains("num_attention_heads が 0"), "{m}");

    // partial_rotary_factor > 1 は n_rot > head_dim (隣の head を壊す)
    let dir = TempDir::new("q35_rot");
    let mut cfg = qwen35_cfg();
    cfg["rope_parameters"] = serde_json::json!({"partial_rotary_factor": 2.0});
    dir.write_config(&cfg);
    let m = format!("{:#}", load_err(dir.path(), "q35_rot"));
    assert!(m.contains("n_rot (8)"), "{m}");
    assert!(m.contains("head_dim (4)"), "{m}");
}

#[test]
fn qwen35_valid_config_reaches_weight_loading() {
    // 正常な config は形状検証を通り、重み (GGUF) が無い所で止まる。
    // = 検証が有効な構成を巻き込んでいないことの確認。
    let dir = TempDir::new("q35_ok");
    dir.write_config(&qwen35_cfg());
    let m = format!("{:#}", load_err(dir.path(), "q35_ok"));
    assert!(!m.contains("形状が不正"), "有効な config が拒否された: {m}");
    assert!(m.contains("GGUF"), "{m}");
}

// ---------------------------------------------------------------------------
// qwen4exp: 壊れたメタデータの拒否
// ---------------------------------------------------------------------------

#[test]
fn qwen4exp_zero_experts_is_rejected() {
    let dir = TempDir::new("q4_zero_expert");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "expert_count", Kv::U32(0));
    let errs = params_err(&dir, "zero_expert.gguf", &kvs);
    assert!(
        joined(&errs).contains("qwen4exp.expert_count: 0 は不正"),
        "{errs:?}"
    );
}

#[test]
fn qwen4exp_top_k_out_of_range_is_rejected() {
    let dir = TempDir::new("q4_topk0");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "expert_used_count", Kv::U32(0));
    let errs = params_err(&dir, "topk0.gguf", &kvs);
    assert!(
        joined(&errs).contains("qwen4exp.expert_used_count: 0 は不正"),
        "{errs:?}"
    );

    let dir = TempDir::new("q4_topk_over");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "expert_used_count", Kv::U32(N_EXPERT + 1));
    let errs = params_err(&dir, "topk_over.gguf", &kvs);
    let all = joined(&errs);
    assert!(all.contains("expert_used_count: 5"), "{all}");
    assert!(all.contains("expert_count = 4 を超える"), "{all}");
}

#[test]
fn qwen4exp_zero_kv_heads_and_bad_divisor_are_rejected() {
    let dir = TempDir::new("q4_kv0");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "attention.head_count_kv", Kv::U32(0));
    let errs = params_err(&dir, "kv0.gguf", &kvs);
    assert!(
        joined(&errs).contains("qwen4exp.attention.head_count_kv: 0 は不正"),
        "{errs:?}"
    );

    let dir = TempDir::new("q4_kvdiv");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "attention.head_count", Kv::U32(3));
    let errs = params_err(&dir, "kvdiv.gguf", &kvs);
    let all = joined(&errs);
    assert!(all.contains("head_count: 3"), "{all}");
    assert!(all.contains("整数倍でない"), "{all}");
}

#[test]
fn qwen4exp_zero_context_empty_vocab_and_bad_rope_are_rejected() {
    let dir = TempDir::new("q4_ctx0");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "context_length", Kv::U32(0));
    let errs = params_err(&dir, "ctx0.gguf", &kvs);
    assert!(
        joined(&errs).contains("qwen4exp.context_length: 0 は不正"),
        "{errs:?}"
    );

    let dir = TempDir::new("q4_vocab0");
    let mut kvs = qwen4exp_kvs();
    kvs.retain(|(k, _)| k != "tokenizer.ggml.tokens");
    kvs.push(("tokenizer.ggml.tokens".into(), Kv::ArrStr(Vec::new())));
    kvs.sort_by(|a, b| a.0.cmp(&b.0));
    let errs = params_err(&dir, "vocab0.gguf", &kvs);
    assert!(
        joined(&errs).contains("tokenizer.ggml.tokens: 0 件"),
        "{errs:?}"
    );

    let dir = TempDir::new("q4_rot");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "rope.dimension_count", Kv::U32(HEAD + 2));
    let errs = params_err(&dir, "rot.gguf", &kvs);
    assert!(
        joined(&errs).contains("rope.dimension_count: 6"),
        "{errs:?}"
    );

    let dir = TempDir::new("q4_rot_odd");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "rope.dimension_count", Kv::U32(3));
    let errs = params_err(&dir, "rot_odd.gguf", &kvs);
    assert!(
        joined(&errs).contains("rope.dimension_count: 3"),
        "{errs:?}"
    );
}

// ---------------------------------------------------------------------------
// 有効なハイブリッド構成の層スケジュール (決定的)
// ---------------------------------------------------------------------------

#[test]
fn qwen4exp_hybrid_schedule_is_deterministic() {
    let dir = TempDir::new("q4_sched");
    let f = open_gguf(&dir, "sched.gguf", &qwen4exp_kvs());
    let p = Qwen4ExpParams::from_meta(&f).expect("有効なメタデータ");
    let p2 = Qwen4ExpParams::from_meta(&f).expect("2 回目も同じ");
    assert_eq!(p, p2, "同じメタデータから同じ params");

    let kinds: Vec<LayerKind> = (0..LAYERS)
        .map(|il| p.layer_kind(il).expect("層種別"))
        .collect();
    let expected: Vec<LayerKind> = (0..LAYERS)
        .map(|il| {
            if (il + 1) % INTERVAL as usize == 0 {
                LayerKind::FullAttn
            } else {
                LayerKind::Ssm
            }
        })
        .collect();
    assert_eq!(kinds, expected, "層スケジュールが interval に従わない");
    assert_eq!(p.n_full_attn_layers(), 2);
    assert_eq!(p.n_ssm_layers(), LAYERS - 2);
    // 範囲外は Err (panic しない)
    assert!(p.layer_kind(LAYERS).is_err());
}

#[test]
fn qwen4exp_schedule_rejects_zero_interval() {
    let dir = TempDir::new("q4_int0");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "full_attention_interval", Kv::U32(0));
    let errs = params_err(&dir, "int0.gguf", &kvs);
    assert!(
        joined(&errs).contains("full_attention_interval: 0 は不正"),
        "{errs:?}"
    );
}
