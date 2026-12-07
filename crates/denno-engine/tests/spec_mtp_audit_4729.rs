//! task 4729: CPU 監査 — `spec_ngram` と MTP モデルローダ (`MtpModel::open`) の
//! 敵対的・境界入力。
//!
//! 見るのは公開 API だけ:
//!
//! - [`denno_engine::spec_ngram::NgramIndex`] / `offer_draft`
//! - [`denno_engine::model::mtp`] の `MtpModel` / `MtpConfig` / `MtpKvCache`
//!
//! 不変条件:
//!
//! 1. `spec_ngram` は `n_gram_len == 0` / `n_gram_len > prompt.len()` /
//!    `max_draft == 0` / `max_draft == usize::MAX` / 空履歴 / 同一トークン反復 /
//!    `min_p` の端 (`0.0` / `1.0` / `NaN` / `-1.0`) / `u32::MAX` のトークン ID で
//!    panic せず、draft 長が設定上限に収まる。
//! 2. `MtpModel::open` は存在しないパス・空ファイル・切り詰め・ヘッダ不整合・
//!    想定外/欠落テンソル・次元不一致・非有限重みで panic せず `Err` を返す
//!    (fail-closed)。NaN / Inf の logits は `argmax` で panic しない。
//! 3. 桁あふれする shape / data_offsets は release / debug とも `Err` (checked
//!    演算で `panic` しない)。
//!
//! CPU のみ・ネットワーク無し・決定的。実モデルや実ファイルは開かない
//! (合成 safetensors を一時ディレクトリに書く)。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::Result;

use denno_engine::model::mtp::{expected_tensor_shapes, MtpConfig, MtpKvCache, MtpModel};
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
            "denno_spec_mtp_4729_{tag}_{}_{n}",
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

// ===========================================================================
// spec_ngram 境界
// ===========================================================================

fn idx(max_suffix: usize, entries: usize, cand: usize, max_draft: usize) -> NgramIndex {
    NgramIndex::new(max_suffix, entries, cand, max_draft)
}

#[test]
fn ngram_len_zero_never_drafts() {
    let mut d = idx(0, 100, 8, 4);
    d.feed(&[1, 2, 3, 4, 5]);
    assert_eq!(d.len(), 0, "max_suffix=0 は suffix を登録しない");
    assert!(d.draft(&[1, 2, 3, 4, 5], 4).is_empty());
    assert!(d.draft_after(&[1, 2, 3, 4], 5, 4).is_empty());
    // offer_draft も空のまま (min_p を掛けても panic しない)。
    let logits = [0.0f32; 4];
    assert!(offer_draft(&d, &[1, 2, 3], 4, 4, &logits, 0.5).is_empty());
}

#[test]
fn ngram_len_longer_than_prompt_is_safe() {
    // max_suffix(8) > 履歴長 (3)。登録できる suffix は min(8, i) まで。
    let mut d = idx(8, 100, 8, 4);
    d.feed(&[1, 2, 3]);
    assert!(d.draft(&[1, 2, 3], 4).is_empty(), "継続はまだ無い");
    d.feed(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(d.draft(&[1, 2, 3], 4), vec![4, 5, 6]);
    // 履歴より長い k を要求しても候補長で頭打ち。
    assert_eq!(d.draft(&[1, 2, 3], 1000), vec![4, 5, 6]);
}

#[test]
fn max_draft_zero_returns_empty() {
    let mut d = idx(3, 100, 8, 0);
    d.feed(&[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(d.draft(&[1, 2, 3], 4).is_empty());
    assert!(d.draft_after(&[1, 2], 3, 4).is_empty());
    let logits = [0.0f32; 4];
    assert!(offer_draft(&d, &[1, 2], 3, 4, &logits, 0.0).is_empty());
}

#[test]
fn huge_max_draft_does_not_overflow() {
    // max_draft = usize::MAX。feed の saturating_add が効き、debug でも溢れない。
    let mut d = idx(3, 100, 8, usize::MAX);
    d.feed(&[1, 2, 3, 4, 5, 1, 2, 3]);
    // キー [1,2,3] の継続は末尾まで = [4,5,1,2,3] (k=4 では先頭 4 個)。
    assert_eq!(d.draft(&[1, 2, 3], 4), vec![4, 5, 1, 2]);
    // 2 回目 feed でも同じ (差分経路の saturating_sub)。
    d.feed(&[1, 2, 3, 4, 5, 1, 2, 3]);
    assert_eq!(d.draft(&[1, 2, 3], 4), vec![4, 5, 1, 2]);
    assert_eq!(d.draft(&[1, 2, 3], usize::MAX), vec![4, 5, 1, 2, 3]);
}

#[test]
fn empty_history_and_empty_feed_never_panic() {
    let mut d = idx(3, 100, 8, 4);
    assert!(d.draft(&[], 4).is_empty());
    assert!(d.draft_after(&[], 0, 4).is_empty());
    d.feed(&[]);
    d.feed(&[]);
    assert_eq!(d.fed(), 0);
    assert!(d.draft(&[], 0).is_empty());
}

#[test]
fn repeated_single_token_loop_is_bounded() {
    // [5, 5, 5, ...]。draft は max_draft を超えず、全部 5。
    let toks = vec![5u32; 16];
    let mut d = idx(3, 100, 8, 4);
    d.feed(&toks);
    let draft = d.draft(&toks, 4);
    assert!(!draft.is_empty(), "反復列は継続を持つ");
    assert!(
        draft.len() <= 4,
        "draft 長は max_draft 以下: {}",
        draft.len()
    );
    assert!(draft.iter().all(|&t| t == 5), "draft は全部 5: {draft:?}");
    // k=0 は常に空。
    assert!(d.draft(&toks, 0).is_empty());
}

#[test]
fn min_p_boundary_values() {
    let mut d = idx(3, 100, 8, 4);
    d.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
    let ctx = [1u32, 2, 3, 4, 1, 2, 3];
    // 一様 8 要素: draft[0]=1 の確率はちょうど 1/8。
    let logits = [0.0f32; 8];
    let want = vec![1u32, 2, 3];
    // 0.0 は無効 (フィルタしない)。
    assert_eq!(offer_draft(&d, &ctx, 4, 4, &logits, 0.0), want);
    // 負も無効。
    assert_eq!(offer_draft(&d, &ctx, 4, 4, &logits, -1.0), want);
    // 1.0 は p=1/8 < 1.0 で落とす。
    assert!(offer_draft(&d, &ctx, 4, 4, &logits, 1.0).is_empty());
    // NaN は `min_p <= 0.0` も `p < min_p` も false → draft をそのまま返す。
    assert_eq!(offer_draft(&d, &ctx, 4, 4, &logits, f32::NAN), want);
    // 辞書状態は変わらない (フィルタは候補生成にだけ効く)。
    assert_eq!(d.draft(&ctx, 4), vec![4, 1, 2, 3]);
}

#[test]
fn u32_max_token_ids_are_handled() {
    let m = u32::MAX;
    let mut d = idx(3, 100, 8, 4);
    d.feed(&[m, 1, 2, m, 1, 2]);
    assert_eq!(d.draft(&[m, 1, 2], 3), vec![m, 1, 2]);
    // u32::MAX 単独でも suffix 引きが壊れない。
    let mut e = idx(1, 100, 8, 4);
    e.feed(&[m, 7, m, 9]);
    assert_eq!(e.draft(&[m], 1), vec![9]);
}

// ===========================================================================
// 合成 safetensors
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

fn val(name: &str, i: usize) -> f32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in name.as_bytes() {
        h = h.wrapping_mul(0x100000001b3) ^ (*b as u64);
    }
    (h.wrapping_add(i as u64).wrapping_mul(2654435761) % 1000) as f32 / 500.0 - 1.0
}

/// `expected_tensor_shapes` の形どおりに F32 のヘッダとデータを作る。
/// `fill` は (name, index) → 値。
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
    let hb = serde_json::to_vec(&serde_json::Value::Object(header.clone()))
        .expect("header を JSON にできない");
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(data);
    std::fs::write(path, &out).expect("safetensors を書けない");
}

fn write_valid(path: &Path, cfg: &MtpConfig) {
    let (header, data) = valid_parts(cfg, &val);
    write_raw(path, &header, &data);
}

// ===========================================================================
// MTP ローダ境界 (fail-closed Err)
// ===========================================================================

#[test]
fn open_nonexistent_path_is_err() {
    let dir = TempDir::new("nonexistent");
    let p = dir.path("does_not_exist.safetensors");
    let err = MtpModel::open_with_config(&p, tiny_cfg()).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("開けない") || msg.contains("No such file"),
        "存在しないパスは Err: {msg}"
    );
}

#[test]
fn open_empty_file_is_err() {
    let dir = TempDir::new("empty");
    let p = dir.path("empty.safetensors");
    std::fs::write(&p, b"").unwrap();
    let err = MtpModel::open_with_config(&p, tiny_cfg()).unwrap_err();
    assert!(format!("{err:#}").contains("短すぎる"), "{err:#}");
}

#[test]
fn open_header_len_beyond_file_is_err() {
    let dir = TempDir::new("badhlen");
    let p = dir.path("badhlen.safetensors");
    // 先頭 8 バイトのヘッダ長だけ大きく、実体が無い。
    let mut b = Vec::new();
    b.extend_from_slice(&(10_000u64).to_le_bytes());
    b.extend_from_slice(b"{}");
    std::fs::write(&p, &b).unwrap();
    let err = MtpModel::open_with_config(&p, tiny_cfg()).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("矛盾") || msg.contains("短すぎる"),
        "ヘッダ長 > ファイルは Err: {msg}"
    );
}

#[test]
fn open_truncated_data_is_err() {
    let dir = TempDir::new("trunc");
    let p = dir.path("trunc.safetensors");
    let cfg = tiny_cfg();
    let (header, data) = valid_parts(&cfg, &val);
    // データ末尾を 4 バイト削る → 最後のテンソルの data_offsets が領域外。
    let cut = &data[..data.len() - 4];
    write_raw(&p, &header, cut);
    let err = MtpModel::open_with_config(&p, cfg).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("データ領域") || msg.contains("外"),
        "切り詰めは Err: {msg}"
    );
}

#[test]
fn open_missing_tensor_is_err() {
    let dir = TempDir::new("missing");
    let p = dir.path("missing.safetensors");
    let cfg = tiny_cfg();
    let (mut header, data) = valid_parts(&cfg, &val);
    header.remove("mtp.fc_embedding.weight").expect("あった");
    write_raw(&p, &header, &data);
    let err = MtpModel::open_with_config(&p, cfg).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("ファイルに無い") || msg.contains("検証"),
        "欠落テンソルは Err: {msg}"
    );
}

#[test]
fn open_unexpected_tensor_is_err() {
    let dir = TempDir::new("extra");
    let p = dir.path("extra.safetensors");
    let cfg = tiny_cfg();
    let (mut header, mut data) = valid_parts(&cfg, &val);
    let start = data.len();
    data.extend_from_slice(&0.0f32.to_le_bytes());
    header.insert(
        "mtp.unexpected.weight".to_string(),
        serde_json::json!({
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [start, data.len()],
        }),
    );
    write_raw(&p, &header, &data);
    let err = MtpModel::open_with_config(&p, cfg).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("想定外"), "余剰テンソルは Err: {msg}");
}

#[test]
fn open_shape_mismatch_same_numel_is_err() {
    // [8,8] を同じ要素数の [4,16] と宣言 → バイト幅は合うが shape が違う。
    let dir = TempDir::new("shapemismatch");
    let p = dir.path("shape.safetensors");
    let cfg = tiny_cfg();
    let (mut header, data) = valid_parts(&cfg, &val);
    let e = header.get_mut("mtp.fc_embedding.weight").expect("あった");
    e["shape"] = serde_json::json!([4, 16]);
    write_raw(&p, &header, &data);
    let err = MtpModel::open_with_config(&p, cfg).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("shape") && msg.contains("違う"),
        "shape 不一致: {msg}"
    );
}

#[test]
fn open_hidden_dim_mismatch_is_err() {
    // ファイルは n_embd=8 で作る。n_embd=16 の config で開くと次元が合わない。
    let dir = TempDir::new("dim");
    let p = dir.path("dim.safetensors");
    let file_cfg = tiny_cfg();
    write_valid(&p, &file_cfg);
    let mut open_cfg = tiny_cfg();
    open_cfg.n_embd = 16;
    let err = MtpModel::open_with_config(&p, open_cfg).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("shape") || msg.contains("違う") || msg.contains("検証"),
        "次元不一致は Err: {msg}"
    );
}

#[test]
fn open_unsupported_dtype_is_err() {
    let dir = TempDir::new("dtype");
    let p = dir.path("dtype.safetensors");
    let cfg = tiny_cfg();
    let (mut header, data) = valid_parts(&cfg, &val);
    header["mtp.fc_embedding.weight"]["dtype"] = serde_json::json!("I8");
    write_raw(&p, &header, &data);
    let err = MtpModel::open_with_config(&p, cfg).unwrap_err();
    assert!(format!("{err:#}").contains("dtype"), "{err:#}");
}

#[test]
fn open_nonfinite_weights_is_err() {
    let dir = TempDir::new("nan");
    let cfg = tiny_cfg();
    for (tag, bad) in [("nan", f32::NAN), ("inf", f32::INFINITY)] {
        let p = dir.path(&format!("weights_{tag}.safetensors"));
        let (header, data) = valid_parts(&cfg, &|name, i| {
            if name == "mtp.fc_embedding.weight" && i == 0 {
                bad
            } else {
                val(name, i)
            }
        });
        write_raw(&p, &header, &data);
        let err = MtpModel::open_with_config(&p, cfg.clone()).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("有限でない"),
            "{tag} の重みは fail-closed Err: {msg}"
        );
    }
}

#[test]
fn open_overflowing_shape_is_err_without_panic() {
    // shape の要素積が usize を溢れる → checked_numel が None → Err (release/debug 共通)。
    let dir = TempDir::new("overflow");
    let p = dir.path("overflow.safetensors");
    let mut header = serde_json::Map::new();
    header.insert(
        "mtp.fc_embedding.weight".to_string(),
        serde_json::json!({
            "dtype": "F32",
            "shape": [u64::MAX, 2],
            "data_offsets": [0, 0],
        }),
    );
    write_raw(&p, &header, &[]);
    let err = MtpModel::open_with_config(&p, tiny_cfg()).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("桁あふれ") || msg.contains("収まらない"),
        "桁あふれ shape は Err: {msg}"
    );
}

#[test]
fn open_overlapping_offsets_is_err() {
    let dir = TempDir::new("overlap");
    let p = dir.path("overlap.safetensors");
    let mut header = serde_json::Map::new();
    header.insert(
        "a".to_string(),
        serde_json::json!({
            "dtype": "F32",
            "shape": [4],
            "data_offsets": [0, 16],
        }),
    );
    header.insert(
        "b".to_string(),
        serde_json::json!({
            "dtype": "F32",
            "shape": [4],
            "data_offsets": [8, 24],
        }),
    );
    write_raw(&p, &header, &[0u8; 24]);
    let err = MtpModel::open_with_config(&p, tiny_cfg()).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("重な"), "オフセット重複は Err: {msg}");
}

// ===========================================================================
// MTP forward: NaN / Inf logits でも panic しない
// ===========================================================================

#[test]
fn draft_nan_or_inf_logits_argmax_does_not_panic() {
    let dir = TempDir::new("logits");
    let p = dir.path("mtp.safetensors");
    let cfg = tiny_cfg();
    write_valid(&p, &cfg);
    let m = MtpModel::open_with_config(&p, cfg.clone()).expect("小さなモデルを開けない");
    let h: Vec<f32> = (0..cfg.hc * cfg.n_embd)
        .map(|i| (i as f32 * 0.11).sin() * 0.5)
        .collect();
    let e: Vec<f32> = (0..cfg.n_embd)
        .map(|i| (i as f32 * 0.21).cos() * 0.5)
        .collect();
    const VOCAB: usize = 5;
    for logits in [
        vec![f32::NAN; VOCAB],
        vec![f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0, 2.0],
        vec![f32::NEG_INFINITY; VOCAB],
    ] {
        let mut kv = MtpKvCache::new(cfg.n_head_kv, cfg.head_dim);
        let mut lm = |_v: &[f32]| -> Result<Vec<f32>> { Ok(logits.clone()) };
        let d = m.draft(&h, &e, &mut kv, &mut lm).expect("draft は成功する");
        let t = d.argmax();
        assert!((t as usize) < VOCAB, "argmax は語彙内: {t}");
    }
}
