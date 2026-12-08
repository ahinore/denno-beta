//! モデルファミリー抽象とディスパッチ

pub mod cache_policy;
pub mod dec_defwait;
pub mod dec_sync_audit;
pub mod dec_ud_sync;
pub mod dec_hit;
pub mod devprof;
pub mod exp_iq;
pub mod exp_pf;
pub mod exp_page_hint;
pub mod expert_batch;
pub mod expert_cache;
pub mod expert_ram;
pub mod expert_slab;
pub mod exp_kprof;
pub mod exp_markov;
pub mod exp_miss_up;
pub mod exp_prefetch;
pub mod exp_stats;
pub mod exp_up_worker;
pub mod expert_vram;
pub mod gemm_iq_kprof;
pub mod gpt2;
pub mod h2d_ring;
pub mod hyper;
pub mod indexer;
pub mod intervene;
pub mod llama;
pub mod linear_gguf;
pub mod moe;
pub mod moe_expert;
pub mod moe_grouped;
pub mod moe_grouped_gpu;
pub mod mtp;
pub mod pf_budget;
pub mod pf_host;
pub mod pf_m1;
pub mod pf_pool;
pub mod pop_init;
pub mod prekprof;
pub mod q4ledger;
pub mod qwen35;
pub mod qwen4exp;
pub mod qwen4exp_attn;
pub mod qwen4exp_decode;
pub mod qwen4exp_qsa;
pub mod qwen4exp_ssm;
pub mod seg_prof;
pub mod start_warm;
pub mod steer;

use anyhow::{bail, Result};
use std::path::Path;

use crate::kv_cache::KvCache;
use crate::quant::QuantMode;

pub trait Model: Send {
    /// コンテキスト長(prompt+生成 の上限)
    fn context(&self) -> usize;
    /// EOS トークンID(複数あり得る: Qwen2.5 は generation_config で2つ指定される)
    fn eos_ids(&self) -> &[u32];
    /// 再帰状態 (Qwen3.5 GDN の conv/SSM 状態) を持つモデルか。
    /// true の場合、KV の位置スライス再利用 (truncate / prefix entry 復元) は
    /// 状態を無効化するため、エンジンは拡張 (lcp == 現在長) の場合のみ再利用する。
    fn is_recurrent(&self) -> bool {
        false
    }
    /// tokens を forward し、最後の位置の logits を返す
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>>;
    /// P6: 複数セッションの decode 1 ステップ (各 1 トークン) を 1 forward に
    /// まとめて進める。toks[i] はセッション i の次トークン、caches[i] はその
    /// KV キャッシュ。戻り値は各セッションの logits。
    /// **exactness 契約**: 各セッションの logits は単独 forward とビット一致
    /// すること (デフォルト実装は単独 forward のループで満たす。バッチ化する
    /// 実装は演算順序を保つカーネルで満たす必要がある)。
    fn forward_batch(&mut self, toks: &[u32], caches: &mut [&mut KvCache]) -> Result<Vec<Vec<f32>>> {
        debug_assert_eq!(toks.len(), caches.len());
        let mut outs = Vec::with_capacity(toks.len());
        for (t, c) in toks.iter().zip(caches.iter_mut()) {
            outs.push(self.forward(&[*t], c)?);
        }
        Ok(outs)
    }
    /// 新しい KvCache を作る
    fn new_cache(&self) -> KvCache;
}

/// config.json から必須の整数値を取り出す
pub fn cfg_u64(cfg: &serde_json::Value, key: &str) -> Result<u64> {
    cfg.get(key)
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow::anyhow!("config.json に {} がありません", key))
}

/// config.json の `eos_token_id` (単一 or 配列) を、語彙数の範囲検査付きで読む。
///
/// - キーが無い / null: 従来の既定値 `default` をそのまま返す
///   (小さな合成 config では既定値が語彙外になり得るため、既定値は検査しない =
///   既存の既定挙動を変えない)。
/// - 明示された値: 0 以上の整数で、かつ `vocab` 未満であること。負数・小数・
///   文字列・範囲外は `.unwrap()` で panic せず、どのキーが悪いかを示す Err にする。
/// - 配列の空配列は従来どおり「EOS 無し」を表す空 Vec。
pub fn parse_eos_ids(
    cfg: &serde_json::Value,
    key: &str,
    vocab: usize,
    default: u32,
) -> Result<Vec<u32>> {
    match cfg.get(key) {
        None | Some(serde_json::Value::Null) => Ok(vec![default]),
        Some(serde_json::Value::Number(n)) => {
            let id = token_id_number(key, n, vocab)?;
            Ok(vec![id])
        }
        Some(serde_json::Value::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for (i, v) in a.iter().enumerate() {
                let name = format!("{key}[{i}]");
                let id = match v {
                    serde_json::Value::Number(n) => token_id_number(&name, n, vocab)?,
                    _ => bail!("config.json の {name} が整数ではありません: {v}"),
                };
                out.push(id);
            }
            Ok(out)
        }
        Some(other) => bail!("config.json の {key} が整数でも配列でもありません: {other}"),
    }
}

/// JSON 数値をトークン id (u32) として検証する。負数・小数・u32 超過・語彙外は Err。
fn token_id_number(name: &str, n: &serde_json::Number, vocab: usize) -> Result<u32> {
    let raw = n
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("config.json の {name} が 0 以上の整数ではありません: {n}"))?;
    if raw > u32::MAX as u64 {
        bail!("config.json の {name} = {raw} がトークン id (u32) の範囲外");
    }
    if raw as usize >= vocab {
        bail!("config.json の {name} = {raw} が vocab_size({vocab}) の範囲外");
    }
    Ok(raw as u32)
}

/// config.json の attention / 埋め込み形状の自己整合を検証する。
///
/// 壊れたメタデータ (0 ヘッド・0 の KV ヘッド・KV ヘッドの除数不正・
/// 0 の語彙/文脈長) を、ロード後の panic や 0 除算ではなく
/// **ロード時の説明付き Err** にするための共通関門。
/// `head_dim` は呼び出し側が決めた実効値 (未指定なら `hidden_size / heads`)。
pub fn validate_attn_config(
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    ctx: usize,
) -> Result<()> {
    let mut errs: Vec<String> = Vec::new();
    if hidden == 0 {
        errs.push("hidden_size が 0".to_string());
    }
    if heads == 0 {
        errs.push("num_attention_heads が 0 (head 分割の除数)".to_string());
    }
    if head_dim == 0 {
        errs.push("head_dim が 0".to_string());
    }
    if kv_heads == 0 {
        errs.push("num_key_value_heads が 0".to_string());
    }
    if heads != 0 && kv_heads != 0 && heads % kv_heads != 0 {
        errs.push(format!(
            "num_attention_heads({heads}) が num_key_value_heads({kv_heads}) の整数倍でない (GQA の repeat 規約)"
        ));
    }
    if vocab == 0 {
        errs.push("vocab_size が 0".to_string());
    }
    // トークン id は u32 (Model::forward の入力・eos_ids・サンプラ)。語彙数が
    // その空間を超える config は、どの id でも末尾の行に到達できず、logits の
    // 確保 (vec![0; vocab]) で過大確保になるため、ロード時に拒否する。
    // 32-bit 環境では u32::MAX as usize == usize::MAX なので発火しない
    // (語彙数が usize を超えて読めないため)。
    if vocab > u32::MAX as usize {
        errs.push(format!(
            "vocab_size({vocab}) がトークン id (u32) の空間を超える"
        ));
    }
    if ctx == 0 {
        errs.push("max_position_embeddings が 0".to_string());
    }
    if !errs.is_empty() {
        bail!("config.json の形状が不正: {}", errs.join(" / "));
    }
    Ok(())
}

/// forward 入口のトークン列検査 (embedding gather / lm_head の前提)。
///
/// 空列と語彙外 id を、`&embed[t * e..][..e]` の範囲外スライス panic ではなく
/// 説明付き `Err` にする。有効なトークン列の推論経路は 1 命令も変えない
/// (検査は先頭の線形走査のみ)。
pub fn validate_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if tokens.is_empty() {
        bail!("空のトークン列 (forward には 1 個以上のトークンが必要)");
    }
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} が vocab_size({vocab}) の範囲外");
    }
    Ok(())
}

/// RMSNorm の eps が正の有限値であることを要求する。
///
/// 0 / 負 / NaN / inf は `1/sqrt(var + eps)` を壊し (0 除算・NaN)、panic せず
/// 静かに NaN logits を生む。qwen4exp の `from_meta` と同じ規約を config.json
/// 系ローダ (llama / qwen35) にも適用するための共通関門。
pub fn validate_rms_eps(eps: f32, key: &str) -> Result<()> {
    if !(eps.is_finite() && eps > 0.0) {
        bail!("config.json の {key} = {eps} が正の有限値でない (RMSNorm の 0 除算・NaN を防ぐ)");
    }
    Ok(())
}

/// RoPE の底 (`rope_theta` / `rope.freq_base`) が正の有限値であることを要求する。
///
/// 0 / 負 / NaN / inf は角度計算 `theta^(-2j/n_rot)` を壊し、panic せず静かに
/// NaN / inf の logits を生む。
pub fn validate_rope_theta(theta: f32, key: &str) -> Result<()> {
    if !(theta.is_finite() && theta > 0.0) {
        bail!("config.json の {key} = {theta} が正の有限値でない (RoPE の角度計算を壊す)");
    }
    Ok(())
}

/// `hidden_size == num_attention_heads * head_dim` を要求するファミリー
/// (GPT-2 / Llama 系) 用の追加検査。Qwen3.5 は `heads*dh != hidden` が正
/// (27B: 6144→5120) なので呼ばない。
pub fn validate_hidden_matches_heads(hidden: usize, heads: usize, head_dim: usize) -> Result<()> {
    match heads.checked_mul(head_dim) {
        Some(h) if h == hidden => Ok(()),
        Some(h) => bail!(
            "config.json の形状が不正: num_attention_heads({heads}) * head_dim({head_dim}) = {h} が hidden_size({hidden}) と違う"
        ),
        None => bail!(
            "config.json の形状が不正: num_attention_heads({heads}) * head_dim({head_dim}) が usize を超える"
        ),
    }
}

/// config.json の model_type からファミリーを決めてロードする。
/// `mode` が Int8 の場合は線形層の重みをロード時に int8 へオフライン量子化する
/// (P3。デフォルトの Fp32 は従来動作を完全維持)。
pub fn load_model(dir: &Path, mode: QuantMode) -> Result<Box<dyn Model>> {
    let cfg_path = dir.join("config.json");
    let cfg: serde_json::Value = serde_json::from_reader(
        std::fs::File::open(&cfg_path)
            .map_err(|e| anyhow::anyhow!("config.json を開けません ({:?}): {}", cfg_path, e))?,
    )?;
    match cfg.get("model_type").and_then(|v| v.as_str()) {
        Some("gpt2") => Ok(Box::new(gpt2::Gpt2::load(dir, &cfg, mode)?)),
        Some("qwen2") => Ok(Box::new(llama::LlamaQwen2::load(dir, &cfg, mode)?)),
        // Qwen3: Qwen2 との差分は QK-Norm (q/k 投影直後の head_dim 単位 RMSNorm) のみ。
        // QKV bias なし / tied・untied は config.json に従い LlamaQwen2 が両対応。
        Some("qwen3") => Ok(Box::new(llama::LlamaQwen2::load(dir, &cfg, mode)?)),
        // Qwen3.5: ハイブリッド GDN + GatedAttention・GGUF ローダ (P19-B/C)
        Some("qwen3_5") => Ok(Box::new(qwen35::Qwen35::load(dir, &cfg, mode)?)),
        other => bail!("未対応の model_type: {:?}(gpt2 / qwen2 / qwen3 のみ対応)", other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfg_u64_reads_present_value() {
        let cfg: serde_json::Value = serde_json::json!({"num_layers": 24, "zero": 0});
        assert_eq!(cfg_u64(&cfg, "num_layers").unwrap(), 24);
        assert_eq!(cfg_u64(&cfg, "zero").unwrap(), 0);
    }

    #[test]
    fn cfg_u64_errors_on_missing_or_non_integer() {
        let cfg: serde_json::Value = serde_json::json!({"name": "gpt2", "f": 1.5});
        assert!(cfg_u64(&cfg, "missing").is_err());
        assert!(cfg_u64(&cfg, "name").is_err()); // 文字列
        assert!(cfg_u64(&cfg, "f").is_err()); // 小数 (as_u64 は None)
    }
}
