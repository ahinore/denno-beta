//! Task 1699: モデル config / GGUF architecture 検出の境界テスト。
//!
//! 対象 (公開 API のみ。src/ は変更しない):
//! - `cfg_u64` の値域 (0 / u64::MAX は通り、負数・小数・文字列・bool・null は拒否)
//! - `load_model` の `model_type` ディスパッチ (gpt2 / qwen2 / qwen3 / qwen3_5 が
//!   重み読込まで進む = 未対応扱いにならない)
//! - 未対応 / 欠落 `model_type` のエラー
//! - 各ファミリーの必須キー欠落エラー (キー名がメッセージに入る)
//! - qwen4exp の GGUF `general.architecture` 検出 (qwen4exp 以外を拒否)
//! - qwen4exp の 0 ヘッド / 0 層 / 0 expert の拒否
//! - `GgufFile::moe_layout` の接頭辞が `general.architecture` に従うこと
//!
//! CPU のみ・ファイル I/O は一時ディレクトリ内・決定的。デバッグ出力なし。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::model::cfg_u64;
use denno_engine::model::load_model;
use denno_engine::model::qwen4exp::{Qwen4ExpError, Qwen4ExpParams};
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
            std::env::temp_dir().join(format!("denno_cfg1699_{tag}_{}_{n}", std::process::id()));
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
// 合成 GGUF (メタデータのみ)
// ---------------------------------------------------------------------------

enum Kv {
    U32(u32),
    F32(f32),
    Str(&'static str),
    ArrU32(Vec<u32>),
    ArrStr(Vec<&'static str>),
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

/// テンソル 0 本の GGUF v3 を書き出す。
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
// qwen4exp の有効なメタデータ
// ---------------------------------------------------------------------------

fn qwen4exp_kvs() -> Vec<(String, Kv)> {
    vec![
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
            Kv::ArrStr(vec!["a", "b", "c", "d"]),
        ),
    ]
}

/// qwen4exp の KV キーは短縮名で指定できる (`general.` / `tokenizer.` 以外は
/// `qwen4exp.` を補う)。
fn full_key(key: &str) -> String {
    if key.starts_with("general.") || key.starts_with("tokenizer.") || key.starts_with("qwen4exp.")
    {
        key.to_string()
    } else {
        format!("qwen4exp.{key}")
    }
}

fn set_kv(kvs: &mut Vec<(String, Kv)>, key: &str, v: Kv) {
    let full = full_key(key);
    let pos = kvs
        .iter()
        .position(|(k, _)| *k == full)
        .unwrap_or_else(|| panic!("テスト用 KV が無い: {full}"));
    kvs[pos].1 = v;
}

fn drop_kv(kvs: &mut Vec<(String, Kv)>, key: &str) {
    let full = full_key(key);
    kvs.retain(|(k, _)| *k != full);
}

fn qwen4exp_params(
    dir: &TempDir,
    name: &str,
    kvs: &[(String, Kv)],
) -> Result<Qwen4ExpParams, Qwen4ExpError> {
    let f = open_gguf(dir, name, kvs);
    Qwen4ExpParams::from_meta(&f)
}

fn err_text(e: &Qwen4ExpError) -> String {
    e.0.join("\n")
}

/// `load_model` は `Box<dyn Model>` を返すので `expect_err` が使えない
/// (Debug 未実装)。Err だけを取り出す。
fn load_err(dir: &Path, tag: &str) -> anyhow::Error {
    match load_model(dir, QuantMode::Fp32) {
        Ok(_) => panic!("{tag}: ロードが成功してはいけない"),
        Err(e) => e,
    }
}

// ---------------------------------------------------------------------------
// cfg_u64
// ---------------------------------------------------------------------------

#[test]
fn cfg_u64_accepts_zero_and_max() {
    let cfg = serde_json::json!({"zero": 0, "max": u64::MAX, "n": 7});
    assert_eq!(cfg_u64(&cfg, "zero").unwrap(), 0);
    assert_eq!(cfg_u64(&cfg, "max").unwrap(), u64::MAX);
    assert_eq!(cfg_u64(&cfg, "n").unwrap(), 7);
}

#[test]
fn cfg_u64_rejects_non_u64_shapes() {
    let cfg = serde_json::json!({
        "neg": -1,
        "float": 3.0,
        "frac": 1.5,
        "str": "8",
        "bool": true,
        "null": null,
        "arr": [1]
    });
    for key in [
        "neg", "float", "frac", "str", "bool", "null", "arr", "missing",
    ] {
        let e = cfg_u64(&cfg, key).expect_err(key);
        assert!(
            e.to_string().contains(key),
            "{key}: キー名がエラーに無い: {e}"
        );
    }
}

// ---------------------------------------------------------------------------
// load_model のディスパッチ
// ---------------------------------------------------------------------------

fn gpt2_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gpt2",
        "n_embd": 8,
        "n_head": 2,
        "n_ctx": 16,
        "vocab_size": 8,
        "n_layer": 1
    })
}

fn llama_config(model_type: &str) -> serde_json::Value {
    serde_json::json!({
        "model_type": model_type,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 1
    })
}

fn qwen35_config() -> serde_json::Value {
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
        "linear_conv_kernel_dim": 4
    })
}

#[test]
fn load_model_dispatches_known_model_types() {
    let cases: [(&str, serde_json::Value, &str); 4] = [
        ("gpt2", gpt2_config(), "重みファイルを開けません"),
        ("qwen2", llama_config("qwen2"), "重みファイルを開けません"),
        ("qwen3", llama_config("qwen3"), "重みファイルを開けません"),
        ("qwen3_5", qwen35_config(), "GGUF ファイルが見つかりません"),
    ];
    for (tag, cfg, expect) in cases {
        let dir = TempDir::new(tag);
        dir.write_config(&cfg);
        let e = load_err(dir.path(), tag);
        let msg = format!("{e:#}");
        assert!(
            !msg.contains("未対応の model_type"),
            "{tag}: 既知アーキが未対応扱いされた: {msg}"
        );
        assert!(msg.contains(expect), "{tag}: 想定外の失敗地点: {msg}");
    }
}

#[test]
fn load_model_rejects_unsupported_model_type() {
    // qwen4exp は config.json 経路では未対応 (GGUF 経路のみ) であることも固定する。
    for ty in ["llama", "gpt3", "qwen4exp", "Qwen2", ""] {
        let dir = TempDir::new("unsup");
        dir.write_config(&serde_json::json!({"model_type": ty}));
        let e = load_err(dir.path(), ty);
        let msg = format!("{e:#}");
        assert!(
            msg.contains("未対応の model_type"),
            "model_type={ty:?}: 想定外のエラー: {msg}"
        );
    }
}

#[test]
fn load_model_rejects_missing_or_broken_config() {
    // config.json が無い
    let dir = TempDir::new("nocfg");
    let e = load_err(dir.path(), "config 無し");
    assert!(format!("{e:#}").contains("config.json を開けません"));

    // model_type キーが無い
    let dir = TempDir::new("nokind");
    dir.write_config(&serde_json::json!({"n_embd": 8}));
    let e = load_err(dir.path(), "model_type 無し");
    assert!(format!("{e:#}").contains("未対応の model_type"));

    // JSON として壊れている
    let dir = TempDir::new("badjson");
    std::fs::write(dir.path().join("config.json"), b"{not json").expect("write");
    assert!(load_model(dir.path(), QuantMode::Fp32).is_err());
}

#[test]
fn load_model_reports_missing_required_keys() {
    let mut cases: Vec<(&str, serde_json::Value, &str)> = Vec::new();

    let mut c = gpt2_config();
    c.as_object_mut().unwrap().remove("n_head");
    cases.push(("gpt2_n_head", c, "n_head"));

    let mut c = gpt2_config();
    c.as_object_mut().unwrap().remove("n_layer");
    cases.push(("gpt2_n_layer", c, "n_layer"));

    let mut c = llama_config("qwen2");
    c.as_object_mut().unwrap().remove("hidden_size");
    cases.push(("qwen2_hidden", c, "hidden_size"));

    let mut c = llama_config("qwen3");
    c.as_object_mut().unwrap().remove("vocab_size");
    cases.push(("qwen3_vocab", c, "vocab_size"));

    let mut c = qwen35_config();
    c.as_object_mut().unwrap().remove("linear_num_key_heads");
    cases.push(("qwen35_kheads", c, "linear_num_key_heads"));

    for (tag, cfg, key) in cases {
        let dir = TempDir::new(tag);
        dir.write_config(&cfg);
        let e = load_err(dir.path(), tag);
        let msg = format!("{e:#}");
        assert!(
            msg.contains(key),
            "{tag}: 欠落キー {key} がメッセージに無い: {msg}"
        );
    }
}

// ---------------------------------------------------------------------------
// qwen4exp: GGUF architecture 検出
// ---------------------------------------------------------------------------

#[test]
fn qwen4exp_architecture_accepts_only_itself() {
    let dir = TempDir::new("arch_ok");
    let p = qwen4exp_params(&dir, "ok.gguf", &qwen4exp_kvs()).expect("qwen4exp は通る");
    assert_eq!(p.n_layer, 2);
    assert_eq!(p.n_head, 2);
    assert_eq!(p.n_expert, 4);
    assert_eq!(p.n_embd, 16);

    for arch in ["qwen35", "qwen3_5", "qwen2", "llama", "gpt2"] {
        let mut kvs = qwen4exp_kvs();
        set_kv(&mut kvs, "general.architecture", Kv::Str(arch));
        let dir = TempDir::new("arch_bad");
        let e = qwen4exp_params(&dir, "bad.gguf", &kvs).expect_err(arch);
        let msg = err_text(&e);
        assert!(
            msg.contains("期待 'qwen4exp' と違う"),
            "arch={arch}: 想定外のエラー: {msg}"
        );
    }
}

#[test]
fn qwen4exp_architecture_missing_is_reported() {
    let mut kvs = qwen4exp_kvs();
    drop_kv(&mut kvs, "general.architecture");
    let dir = TempDir::new("arch_none");
    let e = qwen4exp_params(&dir, "none.gguf", &kvs).expect_err("arch 無し");
    let msg = err_text(&e);
    assert!(
        msg.contains("general.architecture: '?' が期待 'qwen4exp' と違う"),
        "想定外: {msg}"
    );
}

// ---------------------------------------------------------------------------
// qwen4exp: 0 の拒否
// ---------------------------------------------------------------------------

#[test]
fn qwen4exp_rejects_zero_heads_and_layers() {
    let cases: [(&str, &str, u32); 6] = [
        ("qwen4exp.attention.head_count", "attention.head_count", 0),
        (
            "qwen4exp.attention.head_count_kv",
            "attention.head_count_kv",
            0,
        ),
        ("qwen4exp.attention.key_length", "attention.key_length", 0),
        (
            "qwen4exp.attention.value_length",
            "attention.value_length",
            0,
        ),
        ("qwen4exp.expert_count", "expert_count", 0),
        ("qwen4exp.ssm.group_count", "ssm.group_count", 0),
    ];
    for (tag, key, val) in cases {
        let mut kvs = qwen4exp_kvs();
        set_kv(&mut kvs, key, Kv::U32(val));
        let dir = TempDir::new("zero");
        let e = qwen4exp_params(&dir, "zero.gguf", &kvs).expect_err(tag);
        let msg = err_text(&e);
        assert!(
            msg.contains(&format!("{tag}: 0 は不正")),
            "{tag}: 想定外のエラー: {msg}"
        );
    }
}

#[test]
fn qwen4exp_rejects_zero_block_count() {
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "block_count", Kv::U32(0));
    // compress_ratios は「1 要素以上」を要求されるので 1 要素を残す
    // (block_count = 0 との不一致エラーも同時に出る)。
    set_kv(&mut kvs, "attention.compress_ratios", Kv::ArrU32(vec![0]));
    let dir = TempDir::new("zero_layers");
    let e = qwen4exp_params(&dir, "zero.gguf", &kvs).expect_err("block_count=0");
    let msg = err_text(&e);
    assert!(
        msg.contains("qwen4exp.block_count: 0 は不正"),
        "想定外: {msg}"
    );
}

#[test]
fn qwen4exp_rejects_hyper_connection_one() {
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "hyper_connection.count", Kv::U32(1));
    let dir = TempDir::new("hc1");
    let e = qwen4exp_params(&dir, "hc.gguf", &kvs).expect_err("hc=1");
    let msg = err_text(&e);
    assert!(
        msg.contains("hyper_connection.count: 1 以下は不正"),
        "想定外: {msg}"
    );
}

#[test]
fn qwen4exp_reports_missing_and_mistyped_keys() {
    let mut kvs = qwen4exp_kvs();
    drop_kv(&mut kvs, "context_length");
    let dir = TempDir::new("missing");
    let e = qwen4exp_params(&dir, "missing.gguf", &kvs).expect_err("context_length 無し");
    let msg = err_text(&e);
    assert!(
        msg.contains("qwen4exp.context_length: キーが無い"),
        "想定外: {msg}"
    );

    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "embedding_length", Kv::Str("16"));
    let dir = TempDir::new("mistype");
    let e = qwen4exp_params(&dir, "mistype.gguf", &kvs).expect_err("型違い");
    let msg = err_text(&e);
    assert!(
        msg.contains("qwen4exp.embedding_length: 整数でない"),
        "想定外: {msg}"
    );

    // 複数の欠落を 1 件で止めず全部集める
    let mut kvs = qwen4exp_kvs();
    drop_kv(&mut kvs, "context_length");
    drop_kv(&mut kvs, "rope.freq_base");
    let dir = TempDir::new("multi");
    let e = qwen4exp_params(&dir, "multi.gguf", &kvs).expect_err("複数欠落");
    let msg = err_text(&e);
    assert!(msg.contains("qwen4exp.context_length"), "想定外: {msg}");
    assert!(msg.contains("qwen4exp.rope.freq_base"), "想定外: {msg}");
}

#[test]
fn qwen4exp_rejects_inconsistent_ssm_and_ratio() {
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "ssm.inner_size", Kv::U32(15));
    let dir = TempDir::new("ssm");
    let e = qwen4exp_params(&dir, "ssm.gguf", &kvs).expect_err("inner_size 不整合");
    assert!(
        err_text(&e).contains("ssm.inner_size"),
        "想定外: {}",
        err_text(&e)
    );

    let mut kvs = qwen4exp_kvs();
    set_kv(
        &mut kvs,
        "attention.compress_ratios",
        Kv::ArrU32(vec![0, 2, 2]),
    );
    let dir = TempDir::new("ratio");
    let e = qwen4exp_params(&dir, "ratio.gguf", &kvs).expect_err("ratio 長不一致");
    assert!(
        err_text(&e).contains("compress_ratios"),
        "想定外: {}",
        err_text(&e)
    );
}

// ---------------------------------------------------------------------------
// GgufFile::moe_layout の arch 接頭辞
// ---------------------------------------------------------------------------

fn moe_kvs(arch: Option<&'static str>) -> Vec<(String, Kv)> {
    let mut kvs = Vec::new();
    if let Some(a) = arch {
        kvs.push(("general.architecture".into(), Kv::Str(a)));
    }
    // 両方の接頭辞を別値で置き、どちらが選ばれたかを値で判定する。
    kvs.push(("qwen4exp.block_count".into(), Kv::U32(2)));
    kvs.push(("qwen4exp.expert_count".into(), Kv::U32(4)));
    kvs.push(("qwen4exp.expert_used_count".into(), Kv::U32(2)));
    kvs.push(("qwen4exp.expert_feed_forward_length".into(), Kv::U32(16)));
    kvs.push(("qwen35.block_count".into(), Kv::U32(3)));
    kvs.push(("qwen35.expert_count".into(), Kv::U32(9)));
    kvs.push(("qwen35.expert_used_count".into(), Kv::U32(3)));
    kvs.push(("qwen35.expert_feed_forward_length".into(), Kv::U32(32)));
    kvs
}

#[test]
fn moe_layout_prefix_follows_architecture() {
    let dir = TempDir::new("moe_arch");

    let f = open_gguf(&dir, "q4.gguf", &moe_kvs(Some("qwen4exp")));
    let l = f.moe_layout().expect("qwen4exp の MoE メタデータ");
    assert_eq!((l.n_expert, l.n_expert_used, l.n_ffn), (4, 2, 16));
    assert_eq!(l.per_layer.len(), 2);

    let f = open_gguf(&dir, "q35.gguf", &moe_kvs(Some("qwen35")));
    let l = f.moe_layout().expect("qwen35 の MoE メタデータ");
    assert_eq!((l.n_expert, l.n_expert_used, l.n_ffn), (9, 3, 32));
    assert_eq!(l.per_layer.len(), 3);

    // architecture 無しは既定 qwen35
    let f = open_gguf(&dir, "none.gguf", &moe_kvs(None));
    let l = f.moe_layout().expect("既定接頭辞");
    assert_eq!((l.n_expert, l.n_expert_used, l.n_ffn), (9, 3, 32));
}

#[test]
fn moe_layout_is_none_without_expert_keys() {
    let dir = TempDir::new("moe_dense");
    let kvs = vec![
        ("general.architecture".to_string(), Kv::Str("qwen4exp")),
        ("qwen4exp.block_count".to_string(), Kv::U32(1)),
    ];
    let f = open_gguf(&dir, "dense.gguf", &kvs);
    assert!(f.moe_layout().is_none());
}
