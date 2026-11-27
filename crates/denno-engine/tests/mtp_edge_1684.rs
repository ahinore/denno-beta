//! task 1684: MTP (nextn) head の**公開 API** 境界テスト。
//!
//! 対象は `denno_engine::model::mtp` の公開項目だけ
//! (`MtpConfig` / `expected_tensor_shapes` / `MtpModel::open_with_config` /
//! `MtpModel::draft` / `MtpModel::input_projection` / `MtpKvCache` / `KvPolicy` /
//! `matvec` / `dot` / `top_k` / `DType::name` / `MtpDraft::argmax`)。
//! 実モデルファイル (約 5.2 GB) は使わず、31 テンソルと同じ構成の小さな
//! safetensors を一時ディレクトリに書いて読む。CPU-only・決定的・高速。
//!
//! 観点:
//! - config の JSON 取り込みと検証の拒否メッセージ (境界値の両側)
//! - テンソル名/shape の期待値が config に比例すること
//! - ローダの過不足・shape 不一致の拒否
//! - draft の位置上限 (`indexer_top_k`) が**排他**であること
//! - KV の行長・絶対位置・eviction・resync の境界
//! - 独立に作った 2 つのモデルで出力がビット一致すること (決定性)

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;
use denno_engine::model::mtp::{
    dot, expected_tensor_shapes, matvec, top_k, DType, KvPolicy, MtpConfig, MtpDraft, MtpKvCache,
    MtpModel, MTP_KV_MAX_POS_ENV, MTP_KV_MB_ENV, MTP_PATH_ENV,
};

static SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// 一時ディレクトリ (外部クレートを足さない)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_mtp_edge_1684_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("一時ディレクトリを作れない");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// 小さな config と合成 safetensors
// ---------------------------------------------------------------------------

fn tiny_cfg() -> MtpConfig {
    MtpConfig {
        n_embd: 8,
        hc: 2,
        low_rank: 4,
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 4,
        n_rot: 2,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        n_expert: 4,
        n_expert_used: 2,
        n_ff_exp: 3,
        n_ff_shexp: 3,
        indexer_n_head: 2,
        indexer_head_dim: 2,
        indexer_top_k: 16,
    }
}

fn val(name: &str, i: usize) -> f32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in name.as_bytes() {
        h = h.wrapping_mul(0x100000001b3) ^ (*b as u64);
    }
    let x = (h.wrapping_add(i as u64).wrapping_mul(2654435761) % 1000) as f32 / 500.0 - 1.0;
    x
}

fn encode(v: f32, dtype: &str) -> Vec<u8> {
    match dtype {
        "F32" => v.to_le_bytes().to_vec(),
        "BF16" => ((v.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
        other => panic!("テストが書かない dtype: {other}"),
    }
}

/// `shapes` のとおりに safetensors を書く。ヘッダはオフセット昇順・隙間なし。
/// 書いたバイト数を返す。
fn write_st(path: &Path, shapes: &[(String, Vec<usize>)], dtype: &str) -> u64 {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape) in shapes {
        let n: usize = shape.iter().product();
        let start = data.len();
        for i in 0..n {
            data.extend_from_slice(&encode(val(name, i), dtype));
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let hb = serde_json::to_vec(&serde_json::Value::Object(header)).expect("header を JSON にできない");
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&data);
    fs::write(path, &out).expect("safetensors を書けない");
    out.len() as u64
}

fn model_file(dir: &Path, shapes: &[(String, Vec<usize>)], dtype: &str) -> PathBuf {
    let p = dir.join("mtp.safetensors");
    write_st(&p, shapes, dtype);
    p
}

fn tiny_model(tag: &str) -> (TempDir, MtpConfig, MtpModel) {
    let dir = TempDir::new(tag);
    let cfg = tiny_cfg();
    let shapes = expected_tensor_shapes(&cfg);
    let p = model_file(dir.path(), &shapes, "F32");
    let m = MtpModel::open_with_config(&p, cfg.clone()).expect("小さなモデルを開けない");
    (dir, cfg, m)
}

// ---------------------------------------------------------------------------
// config: JSON 取り込みと検証
// ---------------------------------------------------------------------------

fn tiny_json() -> serde_json::Value {
    serde_json::json!({
        "text_config": {
            "hidden_size": 8,
            "hc_count": 2,
            "hc_lowrank": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "rms_norm_eps": 1e-6,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 3,
            "shared_expert_intermediate_size": 3,
            "indexer_n_heads": 2,
            "indexer_head_dim": 2,
            "indexer_budget": 16,
            "mtp_num_hidden_layers": 1,
            "rope_theta": 10000.0,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000.0},
            "mtp": {
                "layer_types": ["full_attention"],
                "num_hidden_layers": 1,
                "rope_theta": 10000.0
            }
        }
    })
}

fn parse_err(mutate: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut v = tiny_json();
    mutate(&mut v);
    let err = MtpConfig::from_json_str(&v.to_string()).expect_err("不正な config が通った");
    err.to_string()
}

fn set(v: &mut serde_json::Value, ptr: &str, value: serde_json::Value) {
    *v.pointer_mut(ptr)
        .unwrap_or_else(|| panic!("JSON に {ptr} が無い")) = value;
}

#[test]
fn config_json_roundtrip_matches_tiny_config() {
    let cfg = MtpConfig::from_json_str(&tiny_json().to_string()).expect("正しい config が通らない");
    assert_eq!(cfg, tiny_cfg());
    assert_eq!(cfg.hc_dim(), cfg.hc * cfg.n_embd);
    assert_eq!(cfg.hc_dim(), 16);
    // 実形の config は 31 テンソル・hc_dim 10240
    let real = MtpConfig::qwen38_flash_next();
    assert_eq!(real.hc_dim(), 10240);
    assert_eq!(expected_tensor_shapes(&real).len(), 31);
}

#[test]
fn config_rejects_out_of_range_values() {
    let cases: Vec<(&str, Box<dyn Fn(&mut serde_json::Value)>, &str)> = vec![
        (
            "n_embd=0",
            Box::new(|v| set(v, "/text_config/hidden_size", serde_json::json!(0))),
            "n_embd / hc / low_rank",
        ),
        (
            "hc=0",
            Box::new(|v| set(v, "/text_config/hc_count", serde_json::json!(0))),
            "n_embd / hc / low_rank",
        ),
        (
            "low_rank=0",
            Box::new(|v| set(v, "/text_config/hc_lowrank", serde_json::json!(0))),
            "n_embd / hc / low_rank",
        ),
        (
            "head_dim=0",
            Box::new(|v| set(v, "/text_config/head_dim", serde_json::json!(0))),
            "head_dim / n_head / n_head_kv",
        ),
        (
            "n_head_kv=0",
            Box::new(|v| set(v, "/text_config/num_key_value_heads", serde_json::json!(0))),
            "head_dim / n_head / n_head_kv",
        ),
        (
            "n_head%n_head_kv!=0",
            Box::new(|v| {
                set(v, "/text_config/num_attention_heads", serde_json::json!(3));
                set(v, "/text_config/num_key_value_heads", serde_json::json!(2));
            }),
            "割り切れない",
        ),
        (
            "n_rot 奇数",
            Box::new(|v| {
                set(
                    v,
                    "/text_config/rope_parameters/partial_rotary_factor",
                    serde_json::json!(0.75),
                );
            }),
            "偶数",
        ),
        (
            "n_rot>head_dim",
            Box::new(|v| {
                set(
                    v,
                    "/text_config/rope_parameters/partial_rotary_factor",
                    serde_json::json!(2.0),
                );
            }),
            "以下",
        ),
        (
            "n_expert_used=0",
            Box::new(|v| set(v, "/text_config/num_experts_per_tok", serde_json::json!(0))),
            "1..=n_expert",
        ),
        (
            "n_expert_used>n_expert",
            Box::new(|v| set(v, "/text_config/num_experts_per_tok", serde_json::json!(5))),
            "1..=n_expert",
        ),
        (
            "n_ff_exp=0",
            Box::new(|v| set(v, "/text_config/moe_intermediate_size", serde_json::json!(0))),
            "n_ff_exp / n_ff_shexp",
        ),
        (
            "n_ff_shexp=0",
            Box::new(|v| {
                set(
                    v,
                    "/text_config/shared_expert_intermediate_size",
                    serde_json::json!(0),
                );
            }),
            "n_ff_exp / n_ff_shexp",
        ),
        (
            "indexer_n_head=0",
            Box::new(|v| set(v, "/text_config/indexer_n_heads", serde_json::json!(0))),
            "indexer_n_head / indexer_head_dim",
        ),
    ];
    for (tag, mutate, needle) in cases {
        let err = parse_err(mutate);
        assert!(err.contains(needle), "{tag}: needle={needle:?} err={err}");
    }
}

#[test]
fn config_rejects_unsupported_layer_count_and_types() {
    // n_layer=2 (layer_types を外して、validate の n_layer 検査に届かせる)
    let err = parse_err(|v| {
        set(v, "/text_config/mtp_num_hidden_layers", serde_json::json!(2));
        set(v, "/text_config/mtp/layer_types", serde_json::Value::Null);
    });
    assert!(err.contains("n_layer=2"), "err={err}");

    // full_attention 以外は未対応
    let err = parse_err(|v| {
        set(
            v,
            "/text_config/mtp/layer_types",
            serde_json::json!(["linear_attention"]),
        );
    });
    assert!(err.contains("full_attention"), "err={err}");

    // layer_types の要素数と n_layer の不一致
    let err = parse_err(|v| {
        set(
            v,
            "/text_config/mtp/layer_types",
            serde_json::json!(["full_attention", "full_attention"]),
        );
    });
    assert!(err.contains("要素数"), "err={err}");

    // 層が 1 より多い構成の shape は API としては返る (検証は open 時)
    let cfg = MtpConfig {
        n_layer: 2,
        ..tiny_cfg()
    };
    let shapes = expected_tensor_shapes(&cfg);
    assert_eq!(shapes.len(), 7 + 24 * 2);
    assert!(shapes.iter().any(|(n, _)| n.starts_with("mtp.layers.1.")));
    assert!(shapes.iter().all(|(_, s)| s.iter().all(|&d| d > 0)));
}

#[test]
fn config_reports_missing_keys_and_non_object_text_config() {
    let err = parse_err(|v| {
        v.pointer_mut("/text_config")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("num_experts");
    });
    assert!(err.contains("num_experts"), "err={err}");

    // text_config が object でない → root を見る → 最初に読む head_dim が無い
    let err = parse_err(|v| set(v, "/text_config", serde_json::json!("not-an-object")));
    assert!(err.contains("head_dim"), "err={err}");

    // JSON として壊れている
    let err = MtpConfig::from_json_str("{\"text_config\":").unwrap_err().to_string();
    assert!(err.contains("JSON"), "err={err}");

    // 存在しないファイル
    let err = MtpConfig::from_json_file(Path::new("/nonexistent/mtp-config-1684.json"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("mtp-config-1684.json"), "err={err}");
}

#[test]
fn config_rope_fields_fall_back_to_text_config() {
    let mut v = tiny_json();
    set(
        &mut v,
        "/text_config/rope_parameters/partial_rotary_factor",
        serde_json::Value::Null,
    );
    set(&mut v, "/text_config/rope_theta", serde_json::json!(5000.0));
    *v.pointer_mut("/text_config/mtp/rope_theta").unwrap() = serde_json::Value::Null;
    // null は as_f64 で None になるので、text_config 側へ落ちる
    let cfg = MtpConfig::from_json_str(&v.to_string()).expect("fallback が通らない");
    assert_eq!(cfg.n_rot, cfg.head_dim, "factor 未指定は head_dim");
    assert_eq!(cfg.rope_theta, 5000.0, "mtp.rope_theta 欠落時は text_config");

    // mtp.rope_theta があれば優先
    let mut v = tiny_json();
    set(&mut v, "/text_config/rope_theta", serde_json::json!(5000.0));
    set(&mut v, "/text_config/mtp/rope_theta", serde_json::json!(12345.0));
    let cfg = MtpConfig::from_json_str(&v.to_string()).unwrap();
    assert_eq!(cfg.rope_theta, 12345.0);
}

#[test]
fn expected_shapes_are_unique_and_complete_for_real_config() {
    let shapes = expected_tensor_shapes(&MtpConfig::qwen38_flash_next());
    let names: std::collections::BTreeSet<&str> =
        shapes.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.len(), shapes.len(), "テンソル名が重複している");
    for (name, shape) in &shapes {
        assert!(name.starts_with("mtp."), "名前空間が違う: {name}");
        assert!(shape.iter().all(|&d| d > 0), "{name}: 0 次元がある");
    }
    // 実ファイルの 31 テンソル (グローバル 7 + 層 24)
    assert_eq!(shapes.len(), 7 + 24);
}

// ---------------------------------------------------------------------------
// ローダ: 公開 API での検証
// ---------------------------------------------------------------------------

#[test]
fn open_accepts_f32_and_bf16_with_exact_host_bytes() {
    let cfg = tiny_cfg();
    let shapes = expected_tensor_shapes(&cfg);
    for dtype in ["F32", "BF16"] {
        let dir = TempDir::new(&format!("dtype_{dtype}"));
        let p = model_file(dir.path(), &shapes, dtype);
        let wrote = fs::metadata(&p).unwrap().len();
        let m = MtpModel::open_with_config(&p, cfg.clone()).expect("正当なファイルが開けない");
        assert_eq!(m.file_bytes(), wrote);
        assert_eq!(m.tensor_count(), shapes.len());
        assert_eq!(m.layers.len(), 1);
        assert_eq!(m.cfg, cfg);

        // host_f32_bytes は expert 2 枚 (gate_up / down) を除いた要素数 x 4。
        let expert: usize = shapes
            .iter()
            .filter(|(n, _)| {
                n.ends_with("mlp.experts.gate_up_proj") || n.ends_with("mlp.experts.down_proj")
            })
            .map(|(_, s)| s.iter().product::<usize>())
            .sum();
        let total: usize = shapes.iter().map(|(_, s)| s.iter().product::<usize>()).sum();
        assert_eq!(m.host_f32_bytes(), (total - expert) as u64 * 4);
        assert!(m.path() == p);
    }
}

#[test]
fn open_rejects_missing_extra_and_mismatched_tensors() {
    let cfg = tiny_cfg();

    // 欠落
    let dir = TempDir::new("missing");
    let mut shapes = expected_tensor_shapes(&cfg);
    let dropped = shapes.remove(5);
    let p = model_file(dir.path(), &shapes, "F32");
    let err = MtpModel::open_with_config(&p, cfg.clone())
        .unwrap_err()
        .to_string();
    assert!(err.contains(&dropped.0), "err={err}");
    assert!(err.contains("ファイルに無い"), "err={err}");

    // 余剰
    let dir = TempDir::new("extra");
    let mut shapes = expected_tensor_shapes(&cfg);
    shapes.push(("mtp.bogus.weight".into(), vec![2, 2]));
    let p = model_file(dir.path(), &shapes, "F32");
    let err = MtpModel::open_with_config(&p, cfg.clone())
        .unwrap_err()
        .to_string();
    assert!(err.contains("想定外"), "err={err}");
    assert!(err.contains("mtp.bogus.weight"), "err={err}");

    // shape 不一致 (1 要素だけずらす)
    let dir = TempDir::new("shape");
    let mut shapes = expected_tensor_shapes(&cfg);
    for (n, s) in shapes.iter_mut() {
        if n == "mtp.layers.0.self_attn.k_proj.weight" {
            s[0] += 1;
        }
    }
    let p = model_file(dir.path(), &shapes, "F32");
    let err = MtpModel::open_with_config(&p, cfg.clone())
        .unwrap_err()
        .to_string();
    assert!(err.contains("k_proj"), "err={err}");
    assert!(err.contains("shape"), "err={err}");
}

#[test]
fn open_rejects_invalid_config_before_touching_the_file() {
    let dir = TempDir::new("badcfg");
    let missing = dir.path().join("does-not-exist.safetensors");
    let cfg = MtpConfig {
        n_layer: 2,
        ..tiny_cfg()
    };
    let err = MtpModel::open_with_config(&missing, cfg)
        .unwrap_err()
        .to_string();
    assert!(err.contains("MtpConfig が不正"), "err={err}");
    assert!(err.contains("n_layer=2"), "err={err}");
}

#[test]
fn env_helper_names_are_stable_contract() {
    assert_eq!(MTP_PATH_ENV, "DENNO_MTP_PATH");
    assert_eq!(MTP_KV_MAX_POS_ENV, "DENNO_MTP_KV_MAX_POS");
    assert_eq!(MTP_KV_MB_ENV, "DENNO_MTP_KV_MB");
}

// ---------------------------------------------------------------------------
// draft: 位置境界と決定性
// ---------------------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn inputs(cfg: &MtpConfig, salt: f32) -> (Vec<f32>, Vec<f32>) {
    let h: Vec<f32> = (0..cfg.hc * cfg.n_embd)
        .map(|i| ((i as f32 + salt) * 0.11).sin())
        .collect();
    let e: Vec<f32> = (0..cfg.n_embd)
        .map(|i| ((i as f32 + salt) * 0.21).cos())
        .collect();
    (h, e)
}

fn lm_head(v: &[f32]) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; 5];
    for (i, &x) in v.iter().enumerate() {
        out[i % 5] += x * (1.0 + (i % 3) as f32 * 0.5);
    }
    Ok(out)
}

#[test]
fn draft_position_limit_is_exclusive() {
    // indexer_top_k = 3: pos 0,1,2 は通る。pos 3 は境界の外。
    let cfg = MtpConfig {
        indexer_top_k: 3,
        ..tiny_cfg()
    };
    let dir = TempDir::new("pos_bound");
    let shapes = expected_tensor_shapes(&cfg);
    let p = model_file(dir.path(), &shapes, "F32");
    let m = MtpModel::open_with_config(&p, cfg.clone()).unwrap();
    let (h, e) = inputs(&cfg, 0.0);
    let mut kv = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let mut lm = lm_head;
    for step in 0..3 {
        let d = m.draft(&h, &e, &mut kv, &mut lm).expect("上限内の step が失敗");
        assert_eq!(d.pos, step);
        assert_eq!(kv.pos_end(), step + 1);
    }
    assert_eq!(kv.len(), 3);
    let err = m.draft(&h, &e, &mut kv, &mut lm).unwrap_err().to_string();
    assert!(err.contains("indexer_budget"), "err={err}");
    assert!(err.contains("3"), "err={err}");
    // 拒否は KV を汚さない (pos も行数も動かない)
    assert_eq!(kv.len(), 3);
    assert_eq!(kv.pos_end(), 3);
}

#[test]
fn draft_with_zero_budget_rejects_first_step() {
    let cfg = MtpConfig {
        indexer_top_k: 0,
        ..tiny_cfg()
    };
    let dir = TempDir::new("budget0");
    let shapes = expected_tensor_shapes(&cfg);
    let p = model_file(dir.path(), &shapes, "F32");
    let m = MtpModel::open_with_config(&p, cfg.clone()).unwrap();
    let (h, e) = inputs(&cfg, 0.0);
    let mut kv = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let mut lm = lm_head;
    let err = m.draft(&h, &e, &mut kv, &mut lm).unwrap_err().to_string();
    assert!(err.contains("位置 0"), "err={err}");
    assert!(kv.is_empty());
}

#[test]
fn draft_outputs_are_bit_identical_across_independent_models() {
    let cfg = tiny_cfg();
    let shapes = expected_tensor_shapes(&cfg);
    // 同じ内容のファイルを別ディレクトリに 2 つ書く (パス非依存の決定性)
    let dir_a = TempDir::new("det_a");
    let dir_b = TempDir::new("det_b");
    let pa = model_file(dir_a.path(), &shapes, "F32");
    let pb = model_file(dir_b.path(), &shapes, "F32");
    let a = MtpModel::open_with_config(&pa, cfg.clone()).unwrap();
    let b = MtpModel::open_with_config(&pb, cfg.clone()).unwrap();
    assert_eq!(a.file_bytes(), b.file_bytes());

    let (h, e) = inputs(&cfg, 0.7);
    let mut kva = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let mut kvb = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let mut lma = lm_head;
    let mut lmb = lm_head;
    for step in 0..4 {
        let da = a.draft(&h, &e, &mut kva, &mut lma).unwrap();
        let db = b.draft(&h, &e, &mut kvb, &mut lmb).unwrap();
        assert_eq!(da.pos, step);
        assert_eq!(bits(&da.logits), bits(&db.logits), "step {step} logits");
        assert_eq!(bits(&da.hidden_next), bits(&db.hidden_next));
        assert_eq!(bits(&da.hidden_head), bits(&db.hidden_head));
        assert_eq!(kva.k, kvb.k, "step {step} k");
        assert_eq!(kva.v, kvb.v, "step {step} v");
    }
    assert_eq!(kva.len(), 4);
    assert!(kva.k.iter().all(|x| x.is_finite()));
    assert!(kva.v.iter().all(|x| x.is_finite()));
}

#[test]
fn draft_same_model_same_input_is_repeatable_and_input_sensitive() {
    let (_dir, cfg, m) = tiny_model("det_same");
    let (h1, e1) = inputs(&cfg, 0.0);
    let (h2, _) = inputs(&cfg, 1.3);

    let mut kv1 = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let mut kv2 = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let mut lm = lm_head;
    let r1 = m.draft(&h1, &e1, &mut kv1, &mut lm).unwrap();
    let r2 = m.draft(&h1, &e1, &mut kv2, &mut lm).unwrap();
    assert_eq!(bits(&r1.logits), bits(&r2.logits));
    assert_eq!(r1.hidden_next, r2.hidden_next);
    assert_eq!(kv1.k, kv2.k);

    // 入力が違えば出力も違う (定数関数でないことの確認)
    let mut kv3 = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let r3 = m.draft(&h2, &e1, &mut kv3, &mut lm).unwrap();
    assert_ne!(bits(&r1.logits), bits(&r3.logits));
    assert_eq!(r3.pos, 0);
}

#[test]
fn input_projection_length_checks_are_public_contract() {
    let (_dir, cfg, m) = tiny_model("proj_len");
    let good_h = vec![0.1f32; cfg.hc * cfg.n_embd];
    let good_e = vec![0.2f32; cfg.n_embd];
    let out = m.input_projection(&good_h, &good_e).unwrap();
    assert_eq!(out.len(), cfg.hc * cfg.n_embd);
    assert!(out.iter().all(|v| v.is_finite()));

    let err = m
        .input_projection(&good_h[..good_h.len() - 1], &good_e)
        .unwrap_err()
        .to_string();
    assert!(err.contains("h の長さ"), "err={err}");
    let err = m
        .input_projection(&good_h, &good_e[..good_e.len() - 1])
        .unwrap_err()
        .to_string();
    assert!(err.contains("埋め込みの長さ"), "err={err}");
}

#[test]
fn draft_rolls_back_kv_on_lm_head_failure() {
    let (_dir, cfg, m) = tiny_model("rollback");
    let (h, e) = inputs(&cfg, 0.4);
    let mut kv = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let mut boom = |_: &[f32]| -> Result<Vec<f32>> { anyhow::bail!("boom") };
    assert!(m.draft(&h, &e, &mut kv, &mut boom).is_err());
    assert!(kv.is_empty(), "失敗 step の行が残っている");
    assert_eq!(kv.pos_end(), 0);

    let mut lm = lm_head;
    let d = m.draft(&h, &e, &mut kv, &mut lm).unwrap();
    assert_eq!(d.pos, 0, "巻き戻し後の位置がずれた");
    assert_eq!(kv.len(), 1);
}

// ---------------------------------------------------------------------------
// KV: 行長・絶対位置・eviction・resync の境界
// ---------------------------------------------------------------------------

#[test]
fn kv_stride_and_position_accounting() {
    let mut kv = MtpKvCache::new(2, 3);
    assert_eq!(kv.stride(), 6);
    assert_eq!(kv.len(), 0);
    assert!(kv.is_empty());
    assert_eq!(kv.pos_end(), 0);
    assert_eq!(kv.evicted(), 0);
    assert_eq!(kv.max_pos(), None);

    let row = [1.0f32; 6];
    for _ in 0..4 {
        kv.push_checked(&row, &row).unwrap();
    }
    assert_eq!(kv.len(), 4);
    assert_eq!(kv.pos_end(), 4);
    kv.resync(2).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (2, 2));
    kv.clear();
    assert!(kv.is_empty());
    assert_eq!(kv.pos_end(), 0);
    assert_eq!(kv.evicted(), 0);
}

#[test]
fn kv_push_checked_rejects_bad_rows_and_zero_stride() {
    let mut kv = MtpKvCache::new(1, 4);
    assert!(kv.push_checked(&[0.0; 3], &[0.0; 4]).is_err());
    assert!(kv.push_checked(&[0.0; 4], &[0.0; 3]).is_err());
    assert!(kv.push_checked(&[0.0; 5], &[0.0; 5]).is_err());
    assert!(kv.is_empty());

    let mut k = [1.0f32; 4];
    k[2] = f32::NAN;
    assert!(kv.push_checked(&k, &[1.0; 4]).is_err());
    let mut v = [1.0f32; 4];
    v[0] = f32::NEG_INFINITY;
    assert!(kv.push_checked(&[1.0; 4], &v).is_err());
    assert!(kv.is_empty());

    // stride 0 は行長 0 でも拒否される
    let mut zero = MtpKvCache::new(0, 4);
    assert_eq!(zero.stride(), 0);
    assert_eq!(zero.len(), 0);
    let err = zero.push_checked(&[], &[]).unwrap_err().to_string();
    assert!(err.contains("0"), "err={err}");
}

#[test]
fn kv_resync_boundaries_are_inclusive_at_current_position() {
    let mut kv = MtpKvCache::new(1, 2);
    for i in 0..3u32 {
        kv.push(&[i as f32; 2], &[i as f32; 2]);
    }
    kv.resync(3).unwrap(); // 現在位置は no-op
    assert_eq!((kv.len(), kv.pos_end()), (3, 3));
    assert!(kv.resync(4).is_err(), "持っていない位置へ進めた");
    kv.resync(0).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (0, 0));
    assert_eq!(kv.k.len(), 0);
    assert_eq!(kv.v.len(), 0);
}

#[test]
fn kv_eviction_keeps_window_and_blocks_backward_resync() {
    let mut kv = MtpKvCache::with_policy(1, 2, KvPolicy { max_pos: Some(2) });
    assert_eq!(kv.max_pos(), Some(2));
    for i in 0..5u32 {
        kv.push(&[i as f32; 2], &[-(i as f32); 2]);
    }
    assert_eq!((kv.len(), kv.evicted(), kv.pos_end()), (2, 3, 5));
    // 残るのは最新 2 行
    assert_eq!(kv.k, vec![3.0, 3.0, 4.0, 4.0]);
    assert_eq!(kv.v, vec![-3.0, -3.0, -4.0, -4.0]);
    // eviction 済みの位置へは戻せない
    assert!(kv.resync(2).is_err());
    // まだ保持している位置へは戻せる (絶対位置で数える)
    kv.resync(4).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (1, 4));
    assert_eq!(kv.k, vec![3.0, 3.0]);
}

#[test]
fn kv_policy_parse_edges() {
    assert_eq!(KvPolicy::parse(None, None, 2048).unwrap(), KvPolicy::off());
    assert_eq!(KvPolicy::parse(Some("0"), None, 2048).unwrap(), KvPolicy::off());
    assert_eq!(KvPolicy::parse(None, Some("0"), 2048).unwrap(), KvPolicy::off());
    // 前後の空白は trim される
    assert_eq!(
        KvPolicy::parse(Some(" 7 "), None, 2048).unwrap().max_pos,
        Some(7)
    );
    // max_pos が mb より優先
    assert_eq!(
        KvPolicy::parse(Some("3"), Some("64"), 2048).unwrap().max_pos,
        Some(3)
    );
    // 1 MiB / 1024 B = 1024 位置 (端数切り捨て)
    assert_eq!(
        KvPolicy::parse(None, Some("1"), 1024).unwrap().max_pos,
        Some(1024)
    );
    // 予算が 1 行に満たない → 0 位置 → 無効
    assert_eq!(
        KvPolicy::parse(None, Some("1"), 1024 * 1024 + 1).unwrap(),
        KvPolicy::off()
    );
    // 行長 0 で mb 指定はエラー
    assert!(KvPolicy::parse(None, Some("1"), 0).is_err());
    // 整数でない値・負値はエラー (from_env 側で off に倒れる)
    assert!(KvPolicy::parse(Some("-1"), None, 2048).is_err());
    assert!(KvPolicy::parse(Some("1x"), None, 2048).is_err());
    assert!(KvPolicy::parse(None, Some("1.5"), 2048).is_err());
}

// ---------------------------------------------------------------------------
// 純ヘルパ API
// ---------------------------------------------------------------------------

#[test]
fn dot_and_matvec_follow_row_major_ascending_order() {
    // 添字昇順の逐次和 (f32)。同じ順序で書いた参照とビット一致する。
    let a = [0.5f32, -0.25, 1.5, 2.0];
    let b = [1.0f32, 2.0, -1.0, 0.5];
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    assert_eq!(bits(&[dot(&a, &b)]), bits(&[acc]));

    // 単位行列は恒等写像 (行優先 [rows][cols])
    let id = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let x = [0.25f32, -1.25, 3.5];
    assert_eq!(matvec(&id, &x, 3, 3), x);

    // 既知の 2x3
    let w = [1.0f32, 2.0, 3.0, -1.0, 0.0, 1.0];
    let got = matvec(&w, &[1.0, 1.0, 1.0], 2, 3);
    assert_eq!(got, vec![6.0, 0.0]);

    // 空行
    assert!(matvec(&[], &[], 0, 0).is_empty());
    assert_eq!(dot(&[], &[]), 0.0);
}

#[test]
fn top_k_handles_ties_k_above_len_and_empty() {
    let p = [0.4f32, 0.1, 0.4, 0.1];
    assert_eq!(top_k(&p, 2), vec![0, 2], "同値は小さい添字");
    assert_eq!(top_k(&p, 0), Vec::<usize>::new());
    assert_eq!(top_k(&p, 99), vec![0, 1, 2, 3], "k>len は全件");
    assert_eq!(top_k(&[], 3), Vec::<usize>::new());
    // 昇順の添字で返る
    let q = [0.0f32, 5.0, 1.0, 5.0];
    assert_eq!(top_k(&q, 3), vec![1, 2, 3]);
}

#[test]
fn dtype_names_are_the_safetensors_spelling() {
    assert_eq!(DType::F32.name(), "F32");
    assert_eq!(DType::F16.name(), "F16");
    assert_eq!(DType::BF16.name(), "BF16");
}

#[test]
fn argmax_prefers_smallest_index_on_ties() {
    let d = MtpDraft {
        logits: vec![-2.0, -2.0, -9.0],
        hidden_next: Vec::new(),
        hidden_head: Vec::new(),
        pos: 0,
    };
    assert_eq!(d.argmax(), 0);

    let d = MtpDraft {
        logits: vec![1.0, 3.0, 3.0, 0.5],
        hidden_next: Vec::new(),
        hidden_head: Vec::new(),
        pos: 7,
    };
    assert_eq!(d.argmax(), 1);

    let d = MtpDraft {
        logits: vec![-1.0],
        hidden_next: Vec::new(),
        hidden_head: Vec::new(),
        pos: 0,
    };
    assert_eq!(d.argmax(), 0);
}
