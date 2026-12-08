//! task 5094: モデルローダの数値ハイパーパラメータ (rms_norm_eps / rope_theta) の
//! 敵対的 CPU 監査。
//!
//! 背景: qwen4exp の `from_meta` は `attention.layer_norm_rms_epsilon` /
//! `rope.freq_base` を「正の有限値」に限って拒否していたが、config.json 系の
//! llama (qwen2 / qwen3) と qwen35 のローダは同じ値を無検査で受けていた。
//! 0 / 負 / NaN / inf の eps は `1/sqrt(var + eps)` を壊し (0 除算・NaN)、
//! 同じ theta は RoPE の角度計算 `theta^(-2j/n_rot)` を壊して、panic せず
//! 静かに NaN / inf の logits を生む。本タスクで共通関門
//! (`validate_rms_eps` / `validate_rope_theta`) を追加し、両ローダが重み / GGUF を
//! 開く前に拒否することを固定する。
//!
//! CPU のみ・一時ディレクトリ・決定的。実モデル / ネットワークは使わない。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::model::{load_model, validate_rms_eps, validate_rope_theta};
use denno_engine::quant::QuantMode;

// ---------------------------------------------------------------------------
// 一時ディレクトリ (Drop で必ず削除)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "denno_loader_num5094_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write_config(&self, cfg: &serde_json::Value) {
        std::fs::write(
            self.0.join("config.json"),
            serde_json::to_vec_pretty(cfg).expect("serialize config"),
        )
        .expect("write config.json");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn load_err_msg(dir: &Path) -> String {
    match load_model(dir, QuantMode::Fp32) {
        Ok(_) => panic!("ロードが成功してはいけない: {}", dir.display()),
        Err(e) => format!("{e:#}"),
    }
}

// ---------------------------------------------------------------------------
// 共通関門 (純関数) の境界
// ---------------------------------------------------------------------------

#[test]
fn validate_rms_eps_rejects_non_positive_and_non_finite() {
    // 0 / 負 / NaN / inf はすべて拒否
    for bad in [
        0.0f32,
        -1e-6,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let err = validate_rms_eps(bad, "rms_norm_eps").expect_err("拒否されるべき");
        let m = format!("{err}");
        assert!(m.contains("rms_norm_eps"), "キー名が無い: {m}");
        assert!(m.contains("正の有限値"), "説明が無い: {m}");
    }
    // 正の有限値は通る (実在モデルの既定値を含む)
    for good in [1e-6f32, 1e-5, 1e-3, 1.0] {
        validate_rms_eps(good, "rms_norm_eps").expect("正の有限値は通る");
    }
}

#[test]
fn validate_rope_theta_rejects_non_positive_and_non_finite() {
    for bad in [
        0.0f32,
        -10_000.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let err = validate_rope_theta(bad, "rope_theta").expect_err("拒否されるべき");
        let m = format!("{err}");
        assert!(m.contains("rope_theta"), "キー名が無い: {m}");
        assert!(m.contains("正の有限値"), "説明が無い: {m}");
    }
    for good in [10_000.0f32, 1_000_000.0, 1e7] {
        validate_rope_theta(good, "rope_theta").expect("正の有限値は通る");
    }
}

// ---------------------------------------------------------------------------
// llama (qwen2 / qwen3): config.json の eps / theta は重みを開く前に拒否
// ---------------------------------------------------------------------------

fn llama_cfg(model_type: &str) -> serde_json::Value {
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

fn assert_rejected_before_weights(cfg: &serde_json::Value, want: &str) {
    let dir = TempDir::new("llama_bad");
    dir.write_config(cfg);
    let m = load_err_msg(dir.path());
    assert!(m.contains(want), "期待したキー名が無い: {m}");
    assert!(m.contains("正の有限値"), "説明が無い: {m}");
    // 数値ゲートは WeightStore::open より前にあるので、重みを開こうとしていない。
    assert!(
        !m.contains("重みファイルを開けません"),
        "重みを開こうとした: {m}"
    );
}

#[test]
fn llama_rejects_zero_and_negative_rms_eps_before_weights() {
    for ty in ["qwen2", "qwen3"] {
        for bad in [serde_json::json!(0.0), serde_json::json!(-1e-6)] {
            let mut cfg = llama_cfg(ty);
            cfg["rms_norm_eps"] = bad;
            assert_rejected_before_weights(&cfg, "rms_norm_eps");
        }
    }
}

#[test]
fn llama_rejects_zero_and_negative_rope_theta_before_weights() {
    for ty in ["qwen2", "qwen3"] {
        for bad in [serde_json::json!(0.0), serde_json::json!(-10_000.0)] {
            let mut cfg = llama_cfg(ty);
            cfg["rope_theta"] = bad;
            assert_rejected_before_weights(&cfg, "rope_theta");
        }
    }
}

#[test]
fn llama_valid_eps_theta_pass_the_numeric_gate() {
    // 既定値 (キー無し) と明示の妥当値の両方が数値ゲートを通り、
    // 重み探索 (重みファイルを開けません) まで進むことを固定する。
    for cfg in [llama_cfg("qwen2"), {
        let mut c = llama_cfg("qwen2");
        c["rms_norm_eps"] = serde_json::json!(1e-5);
        c["rope_theta"] = serde_json::json!(1_000_000.0);
        c
    }] {
        let dir = TempDir::new("llama_ok");
        dir.write_config(&cfg);
        let m = load_err_msg(dir.path());
        assert!(
            m.contains("重みファイルを開けません"),
            "数値ゲートで止まった (重みまで進むべき): {m}"
        );
        assert!(!m.contains("正の有限値"), "誤って拒否した: {m}");
    }
}

// ---------------------------------------------------------------------------
// qwen35 (qwen3_5): config.json の eps / rope_theta は GGUF を開く前に拒否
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

fn assert_qwen35_rejected_before_gguf(cfg: &serde_json::Value, want: &str) {
    let dir = TempDir::new("q35_bad");
    dir.write_config(cfg);
    let m = load_err_msg(dir.path());
    assert!(m.contains(want), "期待したキー名が無い: {m}");
    assert!(m.contains("正の有限値"), "説明が無い: {m}");
    assert!(
        !m.contains("GGUF ファイルが見つかりません"),
        "GGUF を開こうとした: {m}"
    );
}

#[test]
fn qwen35_rejects_zero_and_negative_rms_eps_before_gguf() {
    for bad in [serde_json::json!(0.0), serde_json::json!(-1e-6)] {
        let mut cfg = qwen35_cfg();
        cfg["rms_norm_eps"] = bad;
        assert_qwen35_rejected_before_gguf(&cfg, "rms_norm_eps");
    }
}

#[test]
fn qwen35_rejects_zero_and_negative_rope_theta_before_gguf() {
    for bad in [serde_json::json!(0.0), serde_json::json!(-5_000_000.0)] {
        let mut cfg = qwen35_cfg();
        cfg["rope_parameters"] = serde_json::json!({ "rope_theta": bad });
        assert_qwen35_rejected_before_gguf(&cfg, "rope_parameters.rope_theta");
    }
}

#[test]
fn qwen35_valid_eps_theta_pass_the_numeric_gate() {
    let mut cfg = qwen35_cfg();
    cfg["rms_norm_eps"] = serde_json::json!(1e-6);
    cfg["rope_parameters"] = serde_json::json!({ "rope_theta": 5_000_000.0 });
    let dir = TempDir::new("q35_ok");
    dir.write_config(&cfg);
    let m = load_err_msg(dir.path());
    assert!(
        m.contains("GGUF ファイルが見つかりません"),
        "数値ゲートで止まった (GGUF 探索まで進むべき): {m}"
    );
    assert!(!m.contains("正の有限値"), "誤って拒否した: {m}");
}
