//! Task 3097: モデルローダの不正ハイパーパラメータ拒否の監査。
//!
//! 対象 (公開 API のみ):
//! - `validate_attn_config` / `validate_hidden_matches_heads` が
//!   0 次元 (hidden / heads / kv_heads / head_dim / vocab / ctx)、
//!   `n_kv_heads > n_heads`、head 数の非整除、u32 トークン id 空間を超える
//!   `vocab_size` を説明付き Err にすること
//! - `load_model` のディスパッチが未対応アーキテクチャ (gemma / llama /
//!   mistral 等) を名前付きで拒否すること
//! - gpt2 / qwen2 / qwen3 (llama 系) のローダが、壊れた config を
//!   **重みを開く前** に拒否し、さらに config の vocab_size / n_ctx と
//!   実際の重み (wte / wpe / embed_tokens / lm_head) の行数不一致を
//!   ロード時に拒否すること (以前は forward の logits 確保・lookup まで
//!   持ち越して過大確保 / 範囲外参照になっていた)
//! - qwen3_5 が GGUF を開く前に 0 次元・kv>heads・巨大 vocab を拒否し、
//!   `heads * head_dim != hidden_size` (27B の 6144→5120) は正当として通すこと
//! - qwen4exp の `from_meta` が kv>heads・0 層・空語彙を拒否すること
//!
//! CPU のみ・実モデルは開かない (合成 safetensors / config.json / メタデータだけの
//! 合成 GGUF と一時ディレクトリ)。デバッグ出力なし。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{Qwen4ExpError, Qwen4ExpParams};
use denno_engine::model::{load_model, validate_attn_config, validate_hidden_matches_heads};
use denno_engine::quant::QuantMode;

// ---------------------------------------------------------------------------
// 一時ディレクトリ
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("denno_mhb3097_{tag}_{}_{n}", std::process::id()));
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

    /// 合成 safetensors を書く。tensors は (名前, shape, f32 値)。
    fn write_safetensors(&self, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, shape, vals) in tensors {
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hdr = serde_json::to_string(&serde_json::Value::Object(header)).expect("header json");
        let mut out = Vec::with_capacity(8 + hdr.len() + data.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(self.0.join("model.safetensors"), out).expect("model.safetensors");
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

const GT_U32: u32 = 4;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const ALIGN: usize = 32;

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

/// テンソル 0 本の GGUF v3 を書き出す (config / 層数検証だけならメタデータで足りる)。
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
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn err_text(e: anyhow::Error) -> String {
    format!("{e:#}")
}

fn load_err(dir: &Path, tag: &str) -> anyhow::Error {
    match load_model(dir, QuantMode::Fp32) {
        Ok(_) => panic!("{tag}: ロードが成功してはいけない"),
        Err(e) => e,
    }
}

fn small_vals(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.01 * ((i % 7) as f32) + 0.01).collect()
}

fn ones(n: usize) -> Vec<f32> {
    vec![1.0f32; n]
}

// ---------------------------------------------------------------------------
// 純関数: validate_attn_config / validate_hidden_matches_heads
// ---------------------------------------------------------------------------

#[test]
fn validate_zero_dims_all_rejected() {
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
fn validate_vocab_beyond_u32_token_space_rejected() {
    // トークン id は u32。語彙数がその空間を超える config はロード時に拒否する。
    let over = u32::MAX as usize + 1;
    let m = err_text(validate_attn_config(8, 2, 1, 4, over, 16).unwrap_err());
    assert!(m.contains("トークン id (u32) の空間を超える"), "{m}");
    // 境界: u32::MAX はトークン id 0..=u32::MAX を表現できるので通す。
    validate_attn_config(8, 2, 1, 4, u32::MAX as usize, 16)
        .expect("vocab_size == u32::MAX は収まる");
    // それ未満も当然通る。
    validate_attn_config(8, 2, 1, 4, 8, 16).expect("通常の形状");
}

#[test]
fn validate_kv_heads_greater_than_heads_rejected() {
    // n_kv_heads > n_heads は GQA の repeat 規約 (heads % kv_heads == 0) で落ちる。
    let m = err_text(validate_attn_config(8, 2, 4, 4, 8, 16).unwrap_err());
    assert!(m.contains("整数倍でない"), "{m}");
    // 非整除 (heads 3 / kv 2) も同じ規則。
    let m = err_text(validate_attn_config(12, 3, 2, 4, 8, 16).unwrap_err());
    assert!(m.contains("整数倍でない"), "{m}");
    // 整除の GQA (heads 4 / kv 2) は通る。
    validate_attn_config(16, 4, 2, 4, 8, 16).expect("GQA の正しい形状");
}

#[test]
fn validate_hidden_matches_heads_checked_mul() {
    // heads * head_dim が hidden と違う (非整除の head_dim) は拒否。
    let m = err_text(validate_hidden_matches_heads(10, 3, 3).unwrap_err());
    assert!(m.contains("と違う"), "{m}");
    // 乗算が usize を超える場合は panic せず Err。
    let m = err_text(validate_hidden_matches_heads(usize::MAX, usize::MAX, 2).unwrap_err());
    assert!(m.contains("usize を超える"), "{m}");
    // 境界: ちょうど収まる組み合わせは通る。
    validate_hidden_matches_heads(usize::MAX, 1, usize::MAX).expect("1 * usize::MAX は収まる");
}

// ---------------------------------------------------------------------------
// ディスパッチ: 未対応アーキテクチャ
// ---------------------------------------------------------------------------

#[test]
fn dispatch_rejects_unsupported_architectures() {
    // 本エンジンが実装しているのは gpt2 / qwen2 / qwen3 / qwen3_5 (+ qwen4exp は
    // GGUF 直読み)。gemma 等はローダが無いので、config.json の model_type 段階で
    // 名前付きで拒否する (重みを開かない)。
    for ty in ["gemma", "gemma2", "llama", "mistral", "phi3", ""] {
        let dir = TempDir::new("dispatch");
        let cfg = serde_json::json!({"model_type": ty});
        dir.write_config(&cfg);
        let m = err_text(load_err(dir.path(), ty));
        assert!(m.contains("未対応の model_type"), "{ty}: {m}");
        assert!(m.contains(ty), "{ty}: 名前が出ていない: {m}");
        assert!(!m.contains("重みファイル"), "{ty}: 重みを開こうとした: {m}");
    }
}

// ---------------------------------------------------------------------------
// gpt2
// ---------------------------------------------------------------------------

fn gpt2_cfg() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gpt2",
        "n_embd": 8,
        "n_head": 2,
        "n_ctx": 8,
        "vocab_size": 8,
        "n_layer": 1,
    })
}

#[test]
fn gpt2_zero_layer_rejected_before_weights() {
    let dir = TempDir::new("gpt2_l0");
    let mut cfg = gpt2_cfg();
    cfg["n_layer"] = serde_json::json!(0);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "gpt2_l0"));
    assert!(m.contains("n_layer が 0"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

#[test]
fn gpt2_zero_heads_ctx_vocab_rejected_before_weights() {
    for (key, value, want) in [
        ("n_head", 0u64, "num_attention_heads が 0"),
        ("n_ctx", 0u64, "max_position_embeddings が 0"),
        ("vocab_size", 0u64, "vocab_size が 0"),
        ("n_embd", 0u64, "hidden_size が 0"),
    ] {
        let dir = TempDir::new("gpt2_zero");
        let mut cfg = gpt2_cfg();
        cfg[key] = serde_json::json!(value);
        dir.write_config(&cfg);
        let m = err_text(load_err(dir.path(), key));
        assert!(m.contains(want), "{key}: want={want:?} got={m:?}");
        assert!(
            !m.contains("重みファイル"),
            "{key}: 重みを開こうとした: {m}"
        );
    }
}

#[test]
fn gpt2_non_divisible_hidden_by_heads_rejected() {
    // n_embd=10, n_head=3 → head_dim が整数にならず hidden と一致しない。
    let dir = TempDir::new("gpt2_div");
    let mut cfg = gpt2_cfg();
    cfg["n_embd"] = serde_json::json!(10);
    cfg["n_head"] = serde_json::json!(3);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "gpt2_div"));
    assert!(m.contains("と違う"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

#[test]
fn gpt2_huge_vocab_rejected_before_weights() {
    let dir = TempDir::new("gpt2_huge_vocab");
    let mut cfg = gpt2_cfg();
    cfg["vocab_size"] = serde_json::json!(u32::MAX as u64 + 1);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "gpt2_huge_vocab"));
    assert!(m.contains("トークン id (u32) の空間を超える"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

/// 1 層の極小 gpt2 重み一式。`wte_rows` / `wpe_rows` で行数を差し替えられる。
fn gpt2_tensors(wte_rows: usize, wpe_rows: usize) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    let e = 8usize;
    vec![
        ("wte.weight", vec![wte_rows, e], small_vals(wte_rows * e)),
        ("wpe.weight", vec![wpe_rows, e], small_vals(wpe_rows * e)),
        ("ln_f.weight", vec![e], ones(e)),
        ("ln_f.bias", vec![e], small_vals(e)),
        ("h.0.ln_1.weight", vec![e], ones(e)),
        ("h.0.ln_1.bias", vec![e], small_vals(e)),
        (
            "h.0.attn.c_attn.weight",
            vec![e, 3 * e],
            small_vals(e * 3 * e),
        ),
        ("h.0.attn.c_attn.bias", vec![3 * e], small_vals(3 * e)),
        ("h.0.attn.c_proj.weight", vec![e, e], small_vals(e * e)),
        ("h.0.attn.c_proj.bias", vec![e], small_vals(e)),
        ("h.0.ln_2.weight", vec![e], ones(e)),
        ("h.0.ln_2.bias", vec![e], small_vals(e)),
        ("h.0.mlp.c_fc.weight", vec![e, 4 * e], small_vals(e * 4 * e)),
        ("h.0.mlp.c_fc.bias", vec![4 * e], small_vals(4 * e)),
        (
            "h.0.mlp.c_proj.weight",
            vec![4 * e, e],
            small_vals(4 * e * e),
        ),
        ("h.0.mlp.c_proj.bias", vec![e], small_vals(e)),
    ]
}

#[test]
fn gpt2_wte_rows_mismatch_rejected_at_load() {
    let dir = TempDir::new("gpt2_wte_rows");
    let mut cfg = gpt2_cfg();
    cfg["vocab_size"] = serde_json::json!(16); // 重みは 8 行
    dir.write_config(&cfg);
    dir.write_safetensors(&gpt2_tensors(8, 8));
    let m = err_text(load_err(dir.path(), "gpt2_wte_rows"));
    assert!(m.contains("wte.weight の要素数 64"), "{m}");
    assert!(m.contains("vocab_size(16) * n_embd(8) = 128"), "{m}");
}

#[test]
fn gpt2_wpe_rows_mismatch_rejected_at_load() {
    let dir = TempDir::new("gpt2_wpe_rows");
    let mut cfg = gpt2_cfg();
    cfg["n_ctx"] = serde_json::json!(4); // 位置表は 8 行
    dir.write_config(&cfg);
    dir.write_safetensors(&gpt2_tensors(8, 8));
    let m = err_text(load_err(dir.path(), "gpt2_wpe_rows"));
    assert!(m.contains("wpe.weight の要素数 64"), "{m}");
    assert!(m.contains("n_ctx(4) * n_embd(8) = 32"), "{m}");
}

#[test]
fn gpt2_hidden_times_vocab_overflow_rejected_at_load() {
    // n_embd = usize::MAX, vocab_size = 2 → 語彙表の要素数が usize を超える。
    let dir = TempDir::new("gpt2_ovf");
    let cfg = serde_json::json!({
        "model_type": "gpt2",
        "n_embd": usize::MAX,
        "n_head": 1,
        "n_ctx": 8,
        "vocab_size": 2,
        "n_layer": 1,
    });
    dir.write_config(&cfg);
    dir.write_safetensors(&[("wte.weight", vec![1], vec![0.0])]);
    let m = err_text(load_err(dir.path(), "gpt2_ovf"));
    assert!(m.contains("usize を超える"), "{m}");
}

#[test]
fn gpt2_valid_tiny_checkpoint_loads_and_forwards() {
    // 上の不一致テストが「常に Err」で空振りしていないことの対照。
    let dir = TempDir::new("gpt2_ok");
    dir.write_config(&gpt2_cfg());
    dir.write_safetensors(&gpt2_tensors(8, 8));
    let mut m = load_model(dir.path(), QuantMode::Fp32).expect("有効な極小 gpt2 は通る");
    assert_eq!(m.context(), 8);
    let logits = m.forward(&[1, 2], &mut m.new_cache()).expect("forward");
    assert_eq!(logits.len(), 8);
}

// ---------------------------------------------------------------------------
// llama 系 (qwen2 / qwen3)
// ---------------------------------------------------------------------------

fn llama_cfg(model_type: &str) -> serde_json::Value {
    serde_json::json!({
        "model_type": model_type,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "tie_word_embeddings": true,
    })
}

#[test]
fn llama_zero_layer_rejected_before_weights() {
    for ty in ["qwen2", "qwen3"] {
        let dir = TempDir::new("llama_l0");
        let mut cfg = llama_cfg(ty);
        cfg["num_hidden_layers"] = serde_json::json!(0);
        dir.write_config(&cfg);
        let m = err_text(load_err(dir.path(), ty));
        assert!(m.contains("num_hidden_layers が 0"), "{ty}: {m}");
        assert!(!m.contains("重みファイル"), "{ty}: 重みを開こうとした: {m}");
    }
}

#[test]
fn llama_zero_dims_rejected_before_weights() {
    for (key, value, want) in [
        ("hidden_size", 0u64, "hidden_size が 0"),
        ("num_attention_heads", 0u64, "num_attention_heads が 0"),
        ("num_key_value_heads", 0u64, "num_key_value_heads が 0"),
        ("head_dim", 0u64, "head_dim が 0"),
        ("vocab_size", 0u64, "vocab_size が 0"),
        ("intermediate_size", 0u64, "intermediate_size が 0"),
    ] {
        let dir = TempDir::new("llama_zero");
        let mut cfg = llama_cfg("qwen2");
        cfg[key] = serde_json::json!(value);
        dir.write_config(&cfg);
        let m = err_text(load_err(dir.path(), key));
        assert!(m.contains(want), "{key}: want={want:?} got={m:?}");
        assert!(
            !m.contains("重みファイル"),
            "{key}: 重みを開こうとした: {m}"
        );
    }
}

#[test]
fn llama_kv_heads_greater_than_heads_rejected() {
    let dir = TempDir::new("llama_kvgt");
    let mut cfg = llama_cfg("qwen2");
    cfg["num_key_value_heads"] = serde_json::json!(4); // heads = 2
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "llama_kvgt"));
    assert!(m.contains("整数倍でない"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

#[test]
fn llama_non_divisible_hidden_by_heads_rejected() {
    // head_dim 未指定 → hidden_size / heads の切り捨てが hidden と一致しない。
    let dir = TempDir::new("llama_div");
    let mut cfg = llama_cfg("qwen3");
    cfg.as_object_mut().unwrap().remove("head_dim");
    cfg["hidden_size"] = serde_json::json!(10);
    cfg["num_attention_heads"] = serde_json::json!(3);
    cfg["num_key_value_heads"] = serde_json::json!(1);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "llama_div"));
    assert!(m.contains("と違う"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

#[test]
fn llama_huge_vocab_rejected_before_weights() {
    let dir = TempDir::new("llama_huge_vocab");
    let mut cfg = llama_cfg("qwen2");
    cfg["vocab_size"] = serde_json::json!(u64::MAX);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "llama_huge_vocab"));
    assert!(m.contains("トークン id (u32) の空間を超える"), "{m}");
    assert!(!m.contains("重みファイル"), "重みを開こうとした: {m}");
}

/// 1 層の極小 llama 重み一式 (bias / QK-Norm 無し)。tied のとき lm_head は持たない。
fn llama_tensors(
    embed_rows: usize,
    lm_head_rows: Option<usize>,
) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
    let e = 8usize;
    let heads = 2usize;
    let kv = 1usize;
    let dh = 4usize;
    let ff = 16usize;
    let mut v: Vec<(&'static str, Vec<usize>, Vec<f32>)> = vec![
        (
            "model.embed_tokens.weight",
            vec![embed_rows, e],
            small_vals(embed_rows * e),
        ),
        ("model.norm.weight", vec![e], ones(e)),
        ("model.layers.0.input_layernorm.weight", vec![e], ones(e)),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![heads * dh, e],
            small_vals(heads * dh * e),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            vec![kv * dh, e],
            small_vals(kv * dh * e),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            vec![kv * dh, e],
            small_vals(kv * dh * e),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            vec![e, heads * dh],
            small_vals(e * heads * dh),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![e],
            ones(e),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            vec![ff, e],
            small_vals(ff * e),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            vec![ff, e],
            small_vals(ff * e),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            vec![e, ff],
            small_vals(e * ff),
        ),
    ];
    if let Some(rows) = lm_head_rows {
        v.push(("lm_head.weight", vec![rows, e], small_vals(rows * e)));
    }
    v
}

#[test]
fn llama_embed_rows_mismatch_rejected_at_load() {
    let dir = TempDir::new("llama_embed_rows");
    let mut cfg = llama_cfg("qwen2");
    cfg["vocab_size"] = serde_json::json!(16); // 重みは 8 行
    dir.write_config(&cfg);
    dir.write_safetensors(&llama_tensors(8, None));
    let m = err_text(load_err(dir.path(), "llama_embed_rows"));
    assert!(m.contains("model.embed_tokens.weight の要素数 64"), "{m}");
    assert!(m.contains("vocab_size(16) * hidden_size(8) = 128"), "{m}");
}

#[test]
fn llama_untied_lm_head_rows_mismatch_rejected_at_load() {
    let dir = TempDir::new("llama_lmhead_rows");
    let mut cfg = llama_cfg("qwen2");
    cfg["tie_word_embeddings"] = serde_json::json!(false);
    dir.write_config(&cfg);
    dir.write_safetensors(&llama_tensors(8, Some(4))); // lm_head だけ 4 行
    let m = err_text(load_err(dir.path(), "llama_lmhead_rows"));
    assert!(m.contains("lm_head.weight の要素数 32"), "{m}");
    assert!(m.contains("vocab_size(8) * hidden_size(8) = 64"), "{m}");
}

#[test]
fn llama_hidden_times_vocab_overflow_rejected_at_load() {
    // hidden_size = usize::MAX, vocab_size = 2 → 語彙表の要素数が usize を超える。
    let dir = TempDir::new("llama_ovf");
    let mut cfg = llama_cfg("qwen2");
    cfg["hidden_size"] = serde_json::json!(usize::MAX);
    cfg["num_attention_heads"] = serde_json::json!(1);
    cfg["num_key_value_heads"] = serde_json::json!(1);
    cfg["head_dim"] = serde_json::json!(usize::MAX);
    cfg["vocab_size"] = serde_json::json!(2);
    dir.write_config(&cfg);
    dir.write_safetensors(&[("model.embed_tokens.weight", vec![1], vec![0.0])]);
    let m = err_text(load_err(dir.path(), "llama_ovf"));
    assert!(m.contains("usize を超える"), "{m}");
}

#[test]
fn llama_valid_tiny_checkpoint_loads_and_forwards() {
    // 対照: 正しい極小 checkpoint はロードでき、logits 長 = vocab_size。
    for (tag, tied) in [("tied", true), ("untied", false)] {
        let dir = TempDir::new(&format!("llama_ok_{tag}"));
        let mut cfg = llama_cfg("qwen2");
        cfg["tie_word_embeddings"] = serde_json::json!(tied);
        dir.write_config(&cfg);
        dir.write_safetensors(&llama_tensors(8, if tied { None } else { Some(8) }));
        let mut m = load_model(dir.path(), QuantMode::Fp32)
            .unwrap_or_else(|e| panic!("{tag}: 有効な極小 llama は通る: {e:#}"));
        assert_eq!(m.context(), 32768, "{tag}: 既定の文脈長");
        let logits = m.forward(&[1, 2], &mut m.new_cache()).expect("forward");
        assert_eq!(logits.len(), 8, "{tag}: logits 長");
    }
}

// ---------------------------------------------------------------------------
// qwen3_5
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
fn qwen35_zero_dims_rejected_before_gguf() {
    for (key, value, want) in [
        ("hidden_size", 0u64, "hidden_size が 0"),
        ("num_attention_heads", 0u64, "num_attention_heads が 0"),
        ("num_key_value_heads", 0u64, "num_key_value_heads が 0"),
        ("head_dim", 0u64, "head_dim が 0"),
        ("vocab_size", 0u64, "vocab_size が 0"),
        ("intermediate_size", 0u64, "intermediate_size が 0"),
        ("linear_num_key_heads", 0u64, "linear_num_key_heads"),
        ("linear_value_head_dim", 0u64, "linear_value_head_dim"),
        ("linear_conv_kernel_dim", 0u64, "linear_conv_kernel_dim"),
    ] {
        let dir = TempDir::new("q35_zero");
        let mut cfg = qwen35_cfg();
        cfg[key] = serde_json::json!(value);
        dir.write_config(&cfg);
        let m = err_text(load_err(dir.path(), key));
        assert!(m.contains(want), "{key}: want={want:?} got={m:?}");
        assert!(!m.contains("GGUF"), "{key}: GGUF を開こうとした: {m}");
    }
}

#[test]
fn qwen35_kv_heads_greater_than_heads_rejected() {
    let dir = TempDir::new("q35_kvgt");
    let mut cfg = qwen35_cfg();
    cfg["num_key_value_heads"] = serde_json::json!(4); // heads = 2
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "q35_kvgt"));
    assert!(m.contains("整数倍でない"), "{m}");
    assert!(!m.contains("GGUF"), "GGUF を開こうとした: {m}");
}

#[test]
fn qwen35_gdn_head_repeat_must_divide() {
    // GDN の v-head は k-head の整数倍 (タイル repeat 規約)。
    let dir = TempDir::new("q35_gdn");
    let mut cfg = qwen35_cfg();
    cfg["linear_num_key_heads"] = serde_json::json!(2);
    cfg["linear_num_value_heads"] = serde_json::json!(3); // 3 % 2 != 0
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "q35_gdn"));
    assert!(m.contains("整数倍ではありません"), "{m}");
    assert!(!m.contains("GGUF"), "GGUF を開こうとした: {m}");
}

#[test]
fn qwen35_huge_vocab_rejected_before_gguf() {
    let dir = TempDir::new("q35_huge_vocab");
    let mut cfg = qwen35_cfg();
    cfg["vocab_size"] = serde_json::json!(u64::MAX);
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "q35_huge_vocab"));
    assert!(m.contains("トークン id (u32) の空間を超える"), "{m}");
    assert!(!m.contains("GGUF"), "GGUF を開こうとした: {m}");
}

#[test]
fn qwen35_head_dim_not_dividing_hidden_is_allowed() {
    // Qwen3.5 は heads*head_dim != hidden_size が正 (27B: 6144→5120)。
    // 形状検証は通り、GGUF 探索まで進む (ここでは GGUF が無いのでそのエラー)。
    let dir = TempDir::new("q35_dh5");
    let mut cfg = qwen35_cfg();
    cfg["head_dim"] = serde_json::json!(5); // 2*5 = 10 != 8
    dir.write_config(&cfg);
    let m = err_text(load_err(dir.path(), "q35_dh5"));
    assert!(m.contains("GGUF ファイルが見つかりません"), "{m}");
    assert!(!m.contains("形状が不正"), "形状検証で落ちた: {m}");
}

#[test]
fn qwen35_zero_layers_rejected_with_gguf() {
    let dir = TempDir::new("q35_l0");
    let mut cfg = qwen35_cfg();
    cfg["num_hidden_layers"] = serde_json::json!(0);
    dir.write_config(&cfg);
    write_gguf(
        &dir.path().join("model.gguf"),
        &[("general.architecture".into(), Kv::Str("qwen35"))],
    );
    let m = err_text(load_err(dir.path(), "q35_l0"));
    assert!(m.contains("num_hidden_layers が 0"), "{m}");
}

// ---------------------------------------------------------------------------
// qwen4exp (GGUF メタデータ)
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
        ("qwen4exp.ssm.inner_size".into(), Kv::U32(8)),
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

fn qwen4exp_err(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> String {
    let p = dir.path().join(name);
    write_gguf(&p, kvs);
    let f = GgufFile::open(&p).expect("open 合成 GGUF");
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("{name}: エラーになるはずが通った"),
        Err(Qwen4ExpError(errs)) => errs.join("\n"),
    }
}

#[test]
fn qwen4exp_kv_heads_greater_than_heads_rejected() {
    let dir = TempDir::new("q4_kvgt");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "attention.head_count_kv", Kv::U32(4)); // head = 2
    let m = qwen4exp_err(&dir, "kvgt.gguf", &kvs);
    assert!(m.contains("整数倍でない"), "{m}");
}

#[test]
fn qwen4exp_zero_layer_and_zero_heads_rejected() {
    let dir = TempDir::new("q4_zero");
    let mut kvs = qwen4exp_kvs();
    set_kv(&mut kvs, "block_count", Kv::U32(0));
    set_kv(&mut kvs, "attention.head_count_kv", Kv::U32(0));
    let m = qwen4exp_err(&dir, "zero.gguf", &kvs);
    assert!(m.contains("block_count: 0 は不正"), "{m}");
    assert!(m.contains("attention.head_count_kv: 0 は不正"), "{m}");
}

#[test]
fn qwen4exp_empty_vocab_rejected() {
    // qwen4exp の語彙数は tokenizer.ggml.tokens の要素数そのものなので、
    // 巨大 vocab はファイル長で抑えられる。空語彙だけを拒否する。
    let dir = TempDir::new("q4_vocab0");
    let mut kvs = qwen4exp_kvs();
    let pos = kvs
        .iter()
        .position(|(k, _)| k == "tokenizer.ggml.tokens")
        .expect("tokens KV");
    kvs[pos].1 = Kv::ArrStr(Vec::new());
    let m = qwen4exp_err(&dir, "vocab0.gguf", &kvs);
    assert!(m.contains("0 件 (語彙が空)"), "{m}");
}

#[test]
fn qwen4exp_valid_metadata_still_loads() {
    // 上の拒否テストが空振りしていないことの対照。
    let dir = TempDir::new("q4_ok");
    let p = dir.path().join("ok.gguf");
    write_gguf(&p, &qwen4exp_kvs());
    let f = GgufFile::open(&p).expect("open 合成 GGUF");
    let p = Qwen4ExpParams::from_meta(&f).expect("有効なメタデータは通る");
    assert_eq!(p.n_layer, LAYERS);
    assert_eq!(p.n_embd, N_EMBD as usize);
}
