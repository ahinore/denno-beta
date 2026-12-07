//! task 4879: CPU 監査 — MTP (`model::mtp`) と n-gram 投機 (`spec_ngram`) の
//! 敵対的・境界入力。
//!
//! 見るのは公開 API だけ:
//!
//! - [`denno_engine::spec_ngram::NgramIndex`] / `offer_draft`
//! - [`denno_engine::model::mtp`] の `MtpModel` / `MtpConfig` / `MtpKvCache` /
//!   `MtpDraft`
//!
//! 不変条件:
//!
//! 1. `spec_ngram` は `max_suffix = 0 / usize::MAX`、空履歴、同一トークン反復、
//!    `max_draft = usize::MAX`、`k = 0 / usize::MAX`、`u32::MAX` のトークン ID、
//!    `min_p` の端 (`0` / 負 / `NaN` / `1.0` / `> 1.0`) で panic せず、draft 長が
//!    設定上限に収まる。
//! 2. `MtpConfig` の検証はゼロ次元・非対応層数・GQA 不整合・形状の桁あふれ・
//!    非有限/非正の `rope_theta` / `rms_eps` を fail-closed で弾く。
//! 3. `MtpModel::open_with_config` は shape 不一致・非有限重み・欠落テンソルで
//!    panic せず `Err` を返す (fail-closed)。
//! 4. `MtpKvCache` の `resync` は eviction 後も絶対位置 `pos_end` を保ち、
//!    オフバイワンのドリフトを残さない。`push_checked` は行長・非有限値を弾く。
//! 5. `MtpModel::draft` は入力長の不一致・空 logits (vocab 0 相当) でも panic
//!    しない。
//!
//! CPU のみ・ネットワーク無し・決定的。実モデルや実ファイルは開かない
//! (合成 safetensors を一時ディレクトリに書く)。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::Result;

use denno_engine::model::mtp::{
    expected_tensor_shapes, KvPolicy, MtpConfig, MtpDraft, MtpKvCache, MtpModel,
};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};

// ===========================================================================
// 一時ディレクトリ
// ===========================================================================

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "denno_mtp_spec_4879_{tag}_{}_{n}",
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

fn idx(max_suffix: usize, entries: usize, cand: usize, max_draft: usize) -> NgramIndex {
    NgramIndex::new(max_suffix, entries, cand, max_draft)
}

// ===========================================================================
// spec_ngram 境界
// ===========================================================================

#[test]
fn ngram_max_suffix_usize_max_is_bounded() {
    // suffix 長の上限が usize::MAX でも、登録は履歴長までに頭打ちする。
    let mut d = idx(usize::MAX, 100, 8, 4);
    let toks: Vec<u32> = (0..16).map(|i| (i % 3) as u32).collect();
    d.feed(&toks);
    let draft = d.draft(&toks, 4);
    assert!(draft.len() <= 4, "draft が max_draft を超えた: {draft:?}");
    // 末尾 [1,2,0] の継続は周期どおり。中身は問わず、長さと有限性だけ縛る。
    assert!(draft.iter().all(|&t| t < 3));
    assert!(d.draft(&toks, 0).is_empty(), "k=0 は常に空");
    assert!(
        d.draft(&toks, usize::MAX).len() <= 4,
        "k=usize::MAX でも max_draft で頭打ち"
    );
}

#[test]
fn ngram_max_draft_usize_max_is_bounded() {
    let mut d = idx(3, 100, 8, usize::MAX);
    d.feed(&[1, 2, 3, 4, 5, 1, 2, 3]);
    // キー [1,2,3] の継続は末尾まで。k で切られる。
    let draft = d.draft(&[1, 2, 3], 4);
    assert_eq!(draft, vec![4, 5, 1, 2]);
    // 2 回目の feed でも溢れない (差分経路の saturating 演算)。
    d.feed(&[1, 2, 3, 4, 5, 1, 2, 3]);
    assert_eq!(d.draft(&[1, 2, 3], 4), vec![4, 5, 1, 2]);
}

#[test]
fn ngram_empty_context_and_empty_feed() {
    let mut d = idx(3, 100, 8, 4);
    assert!(d.draft(&[], 4).is_empty());
    assert!(d.draft_after(&[], 0, 4).is_empty());
    d.feed(&[]);
    d.feed(&[]);
    assert_eq!(d.fed(), 0);
    assert_eq!(d.len(), 0);
    // 空の logits / NaN の logits でも offer_draft は panic しない。
    assert!(offer_draft(&d, &[], 0, 4, &[], 0.5).is_empty());
    assert!(offer_draft(&d, &[], 0, 4, &[f32::NAN], 0.5).is_empty());
}

#[test]
fn ngram_repeated_identical_tokens_stay_bounded() {
    let toks = vec![7u32; 32];
    let mut d = idx(3, 100, 8, 4);
    d.feed(&toks);
    let draft = d.draft(&toks, 4);
    assert!(!draft.is_empty());
    assert!(draft.len() <= 4);
    assert!(draft.iter().all(|&t| t == 7));
    // suffix 長 1..=3 の 3 キーだけ ([7], [7,7], [7,7,7])。
    assert!(d.len() <= 3, "エントリ数: {}", d.len());
}

#[test]
fn ngram_u32_max_tokens_are_handled() {
    let m = u32::MAX;
    let mut d = idx(3, 100, 8, 4);
    d.feed(&[m, 1, 2, m, 1, 2]);
    assert_eq!(d.draft(&[m, 1, 2], 3), vec![m, 1, 2]);
}

#[test]
fn ngram_min_p_extremes_never_panic() {
    let mut d = idx(3, 100, 8, 4);
    d.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
    let ctx = [1u32, 2, 3, 4, 1, 2, 3];
    let logits = [0.0f32; 8];
    let want = vec![1u32, 2, 3];
    // 0 / 負は無効 (フィルタしない)。
    assert_eq!(offer_draft(&d, &ctx, 4, 4, &logits, 0.0), want);
    assert_eq!(offer_draft(&d, &ctx, 4, 4, &logits, -1.0), want);
    // NaN は比較が false → フィルタしない。
    assert_eq!(offer_draft(&d, &ctx, 4, 4, &logits, f32::NAN), want);
    // > 1.0 は必ず落とす。
    assert!(offer_draft(&d, &ctx, 4, 4, &logits, 2.0).is_empty());
    // 語彙外の draft[0] でも panic しない (フィルタを飛ばして返す)。
    assert_eq!(offer_draft(&d, &ctx, 4, 4, &[0.0f32], 0.9), want);
}

// ===========================================================================
// MtpConfig 検証 (fail-closed)
// ===========================================================================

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
        indexer_top_k: 32,
    }
}

/// `MtpConfig::from_json_str` が読む最小の `text_config`。
fn valid_json() -> serde_json::Value {
    serde_json::json!({
        "text_config": {
            "hidden_size": 8,
            "hc_count": 2,
            "hc_lowrank": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 3,
            "shared_expert_intermediate_size": 3,
            "indexer_n_heads": 2,
            "indexer_head_dim": 2,
            "indexer_budget": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "mtp": { "num_hidden_layers": 1 }
        }
    })
}

fn cfg_from(v: &serde_json::Value) -> Result<MtpConfig> {
    MtpConfig::from_json_str(&serde_json::to_string(v).expect("json"))
}

#[test]
fn config_valid_json_is_accepted() {
    let cfg = cfg_from(&valid_json()).expect("正しい config は通る");
    assert_eq!(cfg.n_embd, 8);
    assert_eq!(cfg.rms_eps, 1e-6);
}

#[test]
fn config_rejects_zero_hidden_dim() {
    let mut v = valid_json();
    v["text_config"]["hidden_size"] = serde_json::json!(0);
    let e = cfg_from(&v).unwrap_err();
    assert!(format!("{e:#}").contains("MtpConfig が不正"), "{e:#}");
}

#[test]
fn config_rejects_zero_head_dim() {
    let mut v = valid_json();
    v["text_config"]["head_dim"] = serde_json::json!(0);
    let e = cfg_from(&v).unwrap_err();
    assert!(format!("{e:#}").contains("MtpConfig が不正"), "{e:#}");
}

#[test]
fn config_rejects_unsupported_layer_count() {
    let mut v = valid_json();
    v["text_config"]["mtp"]["num_hidden_layers"] = serde_json::json!(2);
    let e = cfg_from(&v).unwrap_err();
    assert!(format!("{e:#}").contains("n_layer"), "{e:#}");
}

#[test]
fn config_rejects_non_divisible_gqa() {
    let mut v = valid_json();
    v["text_config"]["num_attention_heads"] = serde_json::json!(3);
    v["text_config"]["num_key_value_heads"] = serde_json::json!(2);
    let e = cfg_from(&v).unwrap_err();
    assert!(format!("{e:#}").contains("割り切れ"), "{e:#}");
}

#[test]
fn config_rejects_overflowing_hcd() {
    let mut v = valid_json();
    // hidden_size * hc_count が usize を溢れる。64-bit 前提で usize::MAX を使う。
    v["text_config"]["hidden_size"] = serde_json::json!(usize::MAX as u64);
    v["text_config"]["hc_count"] = serde_json::json!(2);
    let e = cfg_from(&v).unwrap_err();
    let msg = format!("{e:#}");
    assert!(
        msg.contains("超える") || msg.contains("MtpConfig が不正"),
        "{msg}"
    );
}

#[test]
fn config_rejects_nonpositive_rope_theta() {
    for bad in [0.0f64, -5.0] {
        let mut v = valid_json();
        v["text_config"]["rope_theta"] = serde_json::json!(bad);
        let e = cfg_from(&v).unwrap_err();
        let msg = format!("{e:#}");
        assert!(msg.contains("rope_theta"), "rope_theta={bad}: {msg}");
    }
}

#[test]
fn config_rejects_nonpositive_rms_eps() {
    for bad in [0.0f64, -1e-6] {
        let mut v = valid_json();
        v["text_config"]["rms_norm_eps"] = serde_json::json!(bad);
        let e = cfg_from(&v).unwrap_err();
        let msg = format!("{e:#}");
        assert!(msg.contains("rms_eps"), "rms_eps={bad}: {msg}");
    }
}

// ===========================================================================
// 合成 safetensors (shape / 非有限重み)
// ===========================================================================

fn val(name: &str, i: usize) -> f32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in name.as_bytes() {
        h = h.wrapping_mul(0x100000001b3) ^ (*b as u64);
    }
    (h.wrapping_add(i as u64).wrapping_mul(2654435761) % 1000) as f32 / 500.0 - 1.0
}

fn valid_parts(
    cfg: &MtpConfig,
    fill: &dyn Fn(&str, usize) -> f32,
) -> (serde_json::Map<String, serde_json::Value>, Vec<u8>) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape) in expected_tensor_shapes(cfg) {
        let n: usize = shape.iter().product();
        let start = data.len();
        for i in 0..n {
            data.extend_from_slice(&fill(&name, i).to_le_bytes());
        }
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, data.len()],
            }),
        );
    }
    (header, data)
}

fn write_raw(path: &Path, header: &serde_json::Map<String, serde_json::Value>, data: &[u8]) {
    let hb = serde_json::to_vec(&serde_json::Value::Object(header.clone())).expect("header json");
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(data);
    std::fs::write(path, &out).expect("write safetensors");
}

fn write_valid(path: &Path, cfg: &MtpConfig) {
    let (header, data) = valid_parts(cfg, &val);
    write_raw(path, &header, &data);
}

#[test]
fn open_shape_mismatch_same_numel_is_err() {
    let dir = TempDir::new("shape");
    let p = dir.path("shape.safetensors");
    let cfg = tiny_cfg();
    let (mut header, data) = valid_parts(&cfg, &val);
    header["mtp.fc_embedding.weight"]["shape"] = serde_json::json!([4, 16]);
    write_raw(&p, &header, &data);
    let e = MtpModel::open_with_config(&p, cfg).unwrap_err();
    let msg = format!("{e:#}");
    assert!(msg.contains("shape") && msg.contains("違う"), "{msg}");
}

#[test]
fn open_missing_tensor_is_err() {
    let dir = TempDir::new("missing");
    let p = dir.path("missing.safetensors");
    let cfg = tiny_cfg();
    let (mut header, data) = valid_parts(&cfg, &val);
    header.remove("mtp.fc_embedding.weight").expect("あった");
    write_raw(&p, &header, &data);
    let e = MtpModel::open_with_config(&p, cfg).unwrap_err();
    let msg = format!("{e:#}");
    assert!(msg.contains("ファイルに無い"), "{msg}");
}

#[test]
fn open_nonfinite_weight_is_err() {
    let dir = TempDir::new("nan");
    let p = dir.path("nan.safetensors");
    let cfg = tiny_cfg();
    let (header, data) = valid_parts(&cfg, &|name, i| {
        if name == "mtp.fc_embedding.weight" && i == 0 {
            f32::NAN
        } else {
            val(name, i)
        }
    });
    write_raw(&p, &header, &data);
    let e = MtpModel::open_with_config(&p, cfg).unwrap_err();
    assert!(format!("{e:#}").contains("有限でない"), "{e:#}");
}

// ===========================================================================
// MtpKvCache の巻き戻し (オフバイワン無し) / push 検証
// ===========================================================================

#[test]
fn kv_resync_after_eviction_preserves_absolute_pos() {
    let mut kv = MtpKvCache::with_policy(1, 2, KvPolicy { max_pos: Some(2) });
    for i in 0..4u32 {
        kv.push(&[i as f32; 2], &[i as f32; 2]);
    }
    assert_eq!((kv.len(), kv.evicted(), kv.pos_end()), (2, 2, 4));
    // eviction 済みの位置へは戻せない。
    assert!(kv.resync(1).is_err());
    // 位置 3 へ巻き戻す: 保持は 1 行、絶対位置は 3 のまま (ドリフト無し)。
    kv.resync(3).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (1, 3));
    // さらに位置 2 へ。保持 0 行、pos_end=2。
    kv.resync(2).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (0, 2));
    // 同じ位置は no-op。
    kv.resync(2).unwrap();
    assert_eq!(kv.pos_end(), 2);
    // 持っていない位置へは進めない。
    assert!(kv.resync(9).is_err());
}

#[test]
fn kv_push_checked_rejects_bad_rows_without_mutation() {
    let mut kv = MtpKvCache::new(1, 2);
    kv.push_checked(&[0.0, 0.0], &[0.0, 0.0]).unwrap();
    assert_eq!(kv.len(), 1);
    // 行長違い。
    assert!(kv.push_checked(&[0.0], &[0.0, 0.0]).is_err());
    // 非有限値。
    assert!(kv.push_checked(&[f32::NAN, 0.0], &[0.0, 0.0]).is_err());
    assert!(kv.push_checked(&[0.0, 0.0], &[f32::INFINITY, 0.0]).is_err());
    // 失敗した push は行を増やさない。
    assert_eq!(kv.len(), 1);
    assert_eq!(kv.pos_end(), 1);
    // stride 0 は構築できても push は Err (panic しない)。
    let mut zero = MtpKvCache::new(0, 0);
    assert!(zero.push_checked(&[], &[]).is_err());
}

// ===========================================================================
// MtpModel::draft の入力境界 / 空 logits
// ===========================================================================

fn tiny_model(tag: &str) -> (TempDir, MtpConfig, MtpModel) {
    let dir = TempDir::new(tag);
    let p = dir.path("mtp.safetensors");
    let cfg = tiny_cfg();
    write_valid(&p, &cfg);
    let m = MtpModel::open_with_config(&p, cfg.clone()).expect("tiny model を開けない");
    (dir, cfg, m)
}

#[test]
fn draft_rejects_wrong_input_lengths() {
    let (_dir, cfg, m) = tiny_model("badlen");
    let e = cfg.n_embd;
    let good_h = vec![0.1f32; cfg.hc * e];
    let good_e = vec![0.2f32; e];
    let mut lm = |_v: &[f32]| -> Result<Vec<f32>> { Ok(vec![0.0f32; 4]) };
    // 正しい長さは通る (pos 0 < indexer_top_k)。
    let mut kv = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    m.draft(&good_h, &good_e, &mut kv, &mut lm).unwrap();
    // h が短い / 長い。
    let mut kv = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    assert!(m
        .draft(&good_h[..good_h.len() - 1], &good_e, &mut kv, &mut lm)
        .is_err());
    assert!(m
        .draft(
            &[good_h.clone(), vec![0.0]].concat(),
            &good_e,
            &mut kv,
            &mut lm
        )
        .is_err());
    // e_embd が短い。
    assert!(m
        .draft(&good_h, &good_e[..good_e.len() - 1], &mut kv, &mut lm)
        .is_err());
}

#[test]
fn draft_empty_logits_is_not_a_panic() {
    let (_dir, cfg, m) = tiny_model("emptylogits");
    let h: Vec<f32> = (0..cfg.hc * cfg.n_embd)
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let e: Vec<f32> = (0..cfg.n_embd).map(|i| (i as f32 * 0.17).cos()).collect();
    // vocab 0 相当: lm_head が空を返しても draft は panic しない。
    let mut lm = |_v: &[f32]| -> Result<Vec<f32>> { Ok(Vec::new()) };
    let mut kv = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
    let d = m.draft(&h, &e, &mut kv, &mut lm).expect("draft は成功する");
    assert!(d.logits.is_empty());
    // argmax は空でも panic せず 0 を返す (退化時のフォールバック)。
    assert_eq!(d.argmax(), 0);
    // KV は 1 位置進んでいる (成功 step なので巻き戻さない)。
    assert_eq!(kv.pos_end(), 1);
}

#[test]
fn draft_argmax_ties_and_nan_do_not_panic() {
    let mk = |logits: Vec<f32>| MtpDraft {
        logits,
        hidden_next: Vec::new(),
        hidden_head: Vec::new(),
        pos: 0,
    };
    assert_eq!(mk(vec![1.0, 3.0, 3.0, 0.5]).argmax(), 1, "同値は小さい添字");
    assert_eq!(mk(vec![-2.0, -2.0]).argmax(), 0);
    // NaN 混じりでも panic しない (結果は語彙内に収まる)。
    let t = mk(vec![f32::NAN, 1.0, 2.0]).argmax();
    assert!(t < 3, "argmax が語彙外: {t}");
}
