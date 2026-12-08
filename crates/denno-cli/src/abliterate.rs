//! task 865: `denno abliterate` — ヘッドレスな abliteration 作業台。
//!
//! 起動中の denno サーバーに対して HTTP で次を順に行う:
//!
//! 1. pos / neg のプロンプト集を 1 本ずつ prefill させて残差を記録する
//!    (`POST /v1/steer/record` → 生成リクエスト → `POST /v1/steer/record/stop`)
//! 2. `POST /v1/steer/analyze` で層ごとの分離スコアを取り、層の ASCII 棒グラフを
//!    標準出力へ描く (推奨区間 `[from, to)` を `*` で示す)
//! 3. `GET /v1/steer/export` で pos / neg のスナップショットを `.dns` として保存
//! 4. `POST /v1/steer/apply` で pos - neg を適用し、必要なら
//!    `POST /v1/steer/recipe/export` のレシピ JSON を書き出す
//! 5. `--eval-file` があれば OFF (未適用) と ON (適用) の生成を比べる
//!
//! 進捗は stderr、グラフと評価表は stdout に出す (パイプで使いやすい)。
//! 適用は ON のまま残す (終了後にそのまま対話できる)。

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// `denno abliterate` の設定。
#[derive(Debug, Clone)]
pub struct AbliterateOptions {
    pub url: String,
    pub pos_file: PathBuf,
    pub neg_file: PathBuf,
    pub eval_file: Option<PathBuf>,
    /// `all` か `last_prompt_token`。
    pub capture_mode: String,
    pub alpha: f32,
    pub out_dir: PathBuf,
    pub out_recipe: Option<PathBuf>,
    /// スナップショット名の接頭辞 (`<tag>_pos` / `<tag>_neg`)。
    pub tag: String,
    pub model: Option<String>,
    pub eval_max_tokens: usize,
    pub embed_snapshots: bool,
    pub timeout_secs: u64,
    /// サーバーへ何も送らず、検証結果と作る body だけを出す。
    pub dry_run: bool,
}

// ---------------------------------------------------------------------------
// 純粋な部分 (テスト対象)
// ---------------------------------------------------------------------------

/// プロンプト集を読む。1 行 1 本。空行と `#` 始まりの行は捨てる。
pub fn parse_prompts(text: &str) -> Vec<String> {
    text.lines()
        .map(|l| l.trim_end_matches('\r').trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.to_string())
        .collect()
}

/// `capture_mode` の検証。サーバーの `record_params` と同じ 2 値だけ受ける。
pub fn check_capture_mode(s: &str) -> Result<()> {
    match s {
        "all" | "last_prompt_token" => Ok(()),
        other => bail!("未知の capture_mode {other:?} (all / last_prompt_token)"),
    }
}

/// `tag` の検証。
///
/// `tag` はそのままスナップショット名 `<tag>_pos` になり、`<tag>_pos.dns` の
/// ファイル名と `GET /v1/steer/export?name=...` のクエリ値 (URL エンコード
/// なし) に載る。記号を通すとクエリが壊れるか別ディレクトリへ書けてしまう
/// ので、英数字と `_ - .` だけを受ける。
pub fn check_tag(tag: &str) -> Result<()> {
    if tag.is_empty() {
        bail!("tag が空 (`_pos` / `_neg` という名前になる)");
    }
    if tag.len() > 64 {
        bail!("tag が長すぎる ({} bytes, 上限 64)", tag.len());
    }
    if let Some(c) = tag
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')))
    {
        bail!("tag に使えない文字 {c:?} (英数字 / _ / - / . のみ): {tag:?}");
    }
    if tag.starts_with('.') {
        bail!("tag を . で始めない: {tag:?}");
    }
    Ok(())
}

/// ベース URL の検証。`http://host[:port]` か `https://host[:port]` だけ受ける。
pub fn check_url(url: &str) -> Result<()> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"));
    match rest {
        Some(r) if !r.trim_end_matches('/').is_empty() => Ok(()),
        Some(_) => bail!("url に host が無い: {url:?}"),
        None => bail!("url は http:// か https:// で始める: {url:?}"),
    }
}

/// `alpha` の上限。これを超える係数は分離方向を潰すだけで、設定ミスと区別できない。
pub const ALPHA_MAX: f32 = 100.0;

/// `alpha` の検証。0 は「適用なし」と同じなので設定ミスとして弾く。
/// 上限は [`ALPHA_MAX`] (これ以上は数値として壊れる側)。
pub fn check_alpha(alpha: f32) -> Result<()> {
    if !alpha.is_finite() {
        bail!("alpha が有限でない: {alpha}");
    }
    if alpha <= 0.0 {
        bail!("alpha は正の値 (0 は「適用なし」と同じ): {alpha}");
    }
    if alpha > ALPHA_MAX {
        bail!("alpha が大きすぎる (上限 {ALPHA_MAX}): {alpha}");
    }
    Ok(())
}

/// `denno abliterate` の引数をまとめて検証する。`run` の先頭で呼ぶ。
pub fn validate_options(opts: &AbliterateOptions) -> Result<()> {
    check_capture_mode(&opts.capture_mode)?;
    check_alpha(opts.alpha)?;
    check_tag(&opts.tag)?;
    check_url(&opts.url)?;
    if opts.timeout_secs == 0 {
        bail!("timeout が 0 (1 秒以上を指定する)");
    }
    if opts.eval_max_tokens == 0 {
        bail!("eval_max_tokens が 0");
    }
    if opts.out_dir.as_os_str().is_empty() {
        bail!("out_dir が空");
    }
    // 書き出し先の形は、サーバーへ 1 本も送る前に決める (dry-run と本実行で
    // 同じ判定にする。片方だけ後から落ちると適用済みの状態が残る)。
    if opts.out_dir.exists() && !opts.out_dir.is_dir() {
        bail!("out_dir がディレクトリでない: {}", opts.out_dir.display());
    }
    if let Some(p) = &opts.out_recipe {
        if p.as_os_str().is_empty() {
            bail!("out_recipe が空");
        }
        if p.is_dir() {
            bail!("out_recipe がディレクトリ: {}", p.display());
        }
    }
    check_output_paths(opts)?;
    Ok(())
}

/// 2 つのパスが同じファイルを指すか。存在する側は canonicalize で比べる
/// (`.` や `..` の畳み込み、シンボリックリンク越しの同一性)。
fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// 書き出し先が入力ファイル (プロンプト集 / 評価集) と重なっていないか。
///
/// `.dns` は `<tag>_pos.dns` / `<tag>_neg.dns` の固定名で out_dir へ書く。
/// 入力と同じパスになると、読み終えた入力の上へ上書きしてしまい、
/// 次回の実行でプロンプト集が壊れる。レシピ (`out_recipe`) も同じ扱い。
/// 出力どうしの衝突 (out_recipe が snapshot の名前) も拒否する。
///
/// 判定はサーバーへ 1 本も送る前 (dry-run でも同じ) に行う。
pub fn check_output_paths(opts: &AbliterateOptions) -> Result<()> {
    let mut inputs: Vec<(&str, &Path)> = vec![
        ("pos_file", opts.pos_file.as_path()),
        ("neg_file", opts.neg_file.as_path()),
    ];
    if let Some(p) = &opts.eval_file {
        inputs.push(("eval_file", p.as_path()));
    }
    let mut outputs: Vec<(String, PathBuf)> = vec![
        (
            "out_dir/<tag>_pos.dns".to_string(),
            opts.out_dir.join(format!("{}_pos.dns", opts.tag)),
        ),
        (
            "out_dir/<tag>_neg.dns".to_string(),
            opts.out_dir.join(format!("{}_neg.dns", opts.tag)),
        ),
    ];
    if let Some(p) = &opts.out_recipe {
        outputs.push(("out_recipe".to_string(), p.clone()));
    }
    for (oname, opath) in &outputs {
        for (iname, ipath) in &inputs {
            if same_path(opath, ipath) {
                bail!(
                    "出力先 {oname} が入力 {iname} と同じファイル: {}",
                    opath.display()
                );
            }
        }
    }
    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            if same_path(&outputs[i].1, &outputs[j].1) {
                bail!(
                    "出力先 {} と {} が同じファイル: {}",
                    outputs[i].0,
                    outputs[j].0,
                    outputs[i].1.display()
                );
            }
        }
    }
    Ok(())
}

/// サーバーの `recommended_range` を層数 `n` の範囲へ正規化する。
///
/// - 欠け / `null` / 空配列 → `Ok(None)` (呼び出し側が全層へ落とす)
/// - 2 要素でない / 非整数 / 負値 → `Err` (黙って 0 で埋めない)
/// - `n` を超える値は `n` に丸める。丸めた結果が空区間なら `Ok(None)`
pub fn parse_layer_range(v: &Value, n: usize) -> Result<Option<(usize, usize)>> {
    let arr = match v.as_array() {
        Some(a) => a,
        None if v.is_null() => return Ok(None),
        None => bail!("recommended_range が配列でない: {v}"),
    };
    if arr.is_empty() {
        return Ok(None);
    }
    if arr.len() != 2 {
        bail!("recommended_range は [from, to] の 2 要素: {v}");
    }
    let mut out = [0usize; 2];
    for (i, e) in arr.iter().enumerate() {
        let x = match e.as_u64() {
            Some(x) => x,
            None => match e.as_f64() {
                Some(f) if f.is_finite() && f >= 0.0 && f.fract() == 0.0 => f as u64,
                _ => bail!("recommended_range[{i}] が非負整数でない: {e}"),
            },
        };
        out[i] = usize::try_from(x).unwrap_or(usize::MAX).min(n);
    }
    if out[0] >= out[1] {
        return Ok(None);
    }
    Ok(Some((out[0], out[1])))
}

/// `/v1/steer/analyze` の 1 層分。
#[derive(Debug, Clone, PartialEq)]
pub struct LayerScore {
    pub layer: usize,
    pub sep: f32,
    pub diff_norm: f32,
    pub cos: f32,
}

/// `/v1/steer/analyze` の応答。
#[derive(Debug, Clone, PartialEq)]
pub struct Analysis {
    pub pos: String,
    pub neg: String,
    /// 推奨区間 `[from, to)` (サーバーの値。空なら全層に直す)。
    pub range: (usize, usize),
    pub peak_layer: usize,
    pub layers: Vec<LayerScore>,
}

impl Analysis {
    /// サーバーの JSON を読む。形が違えばエラー (黙って 0 埋めしない)。
    pub fn from_json(v: &Value) -> Result<Analysis> {
        let pos = v["pos"]
            .as_str()
            .ok_or_else(|| anyhow!("analyze 応答に pos が無い: {v}"))?
            .to_string();
        let neg = v["neg"]
            .as_str()
            .ok_or_else(|| anyhow!("analyze 応答に neg が無い: {v}"))?
            .to_string();
        let arr = v["layers"]
            .as_array()
            .ok_or_else(|| anyhow!("analyze 応答に layers が無い: {v}"))?;
        if arr.is_empty() {
            bail!("analyze 応答の layers が空");
        }
        let mut layers = Vec::with_capacity(arr.len());
        for (i, l) in arr.iter().enumerate() {
            let layer = l["layer"]
                .as_u64()
                .ok_or_else(|| anyhow!("layers[{i}].layer が整数でない: {l}"))?
                as usize;
            let num = |name: &str| -> Result<f32> {
                let x = l[name]
                    .as_f64()
                    .ok_or_else(|| anyhow!("layers[{i}].{name} が数値でない: {l}"))?;
                if !x.is_finite() {
                    bail!("layers[{i}].{name} が有限でない: {l}");
                }
                Ok(x as f32)
            };
            layers.push(LayerScore {
                layer,
                sep: num("sep_score")?,
                diff_norm: num("diff_norm")?,
                cos: num("cos_sim")?,
            });
        }
        layers.sort_by_key(|l| l.layer);
        // 同じ layer が 2 度出ると、その層だけ表示と平均で二重に数える。
        // サーバーの応答が壊れている証拠なので、黙って受け取らない。
        if layers.windows(2).any(|w| w[0].layer == w[1].layer) {
            bail!("analyze 応答の layers に重複した layer がある");
        }
        let n = layers.len();
        let (from, to) = match parse_layer_range(&v["recommended_range"], n)? {
            Some(r) => r,
            None => {
                // サーバーの推奨が空/範囲外でも作業を止めない (全層に掛ける)。
                eprintln!("[abliterate] 警告: recommended_range が空または範囲外。全層 [0, {n}) を使う");
                (0, n)
            }
        };
        let argmax_layer = || {
            layers
                .iter()
                .max_by(|a, b| a.sep.partial_cmp(&b.sep).unwrap_or(std::cmp::Ordering::Equal))
                .map(|l| l.layer)
                .unwrap_or(0)
        };
        let peak_layer = match v["peak_layer"].as_u64().map(|x| x as usize) {
            Some(p) if layers.iter().any(|l| l.layer == p) => p,
            Some(p) => {
                let m = argmax_layer();
                eprintln!("[abliterate] 警告: peak_layer {p} が layers に無い。sep 最大の層 {m} を使う");
                m
            }
            None => argmax_layer(),
        };
        Ok(Analysis {
            pos,
            neg,
            range: (from, to),
            peak_layer,
            layers,
        })
    }

    /// pos の平均ノルム (表示用)。
    pub fn mean_diff_norm(&self) -> f32 {
        if self.layers.is_empty() {
            return 0.0;
        }
        self.layers.iter().map(|l| l.diff_norm).sum::<f32>() / self.layers.len() as f32
    }
}

/// 層ごとの分離スコアの ASCII 棒グラフ。推奨区間の行に `*` を付ける。
pub fn render_chart(a: &Analysis, width: usize) -> String {
    let max = a.layers.iter().map(|l| l.sep).fold(0.0f32, f32::max);
    let scale = if max > 0.0 { max } else { 1.0 };
    let width = width.max(8);
    let mut out = String::new();
    out.push_str(&format!(
        "per-layer separation ({} layers, bar 0..{:.3}, * = recommended [{}, {}))\n",
        a.layers.len(),
        scale,
        a.range.0,
        a.range.1
    ));
    for l in &a.layers {
        let n = ((l.sep.clamp(0.0, scale) / scale) * width as f32).round() as usize;
        let mark = if l.layer >= a.range.0 && l.layer < a.range.1 {
            "  *"
        } else {
            ""
        };
        out.push_str(&format!(
            "{:>3} |{:<width$}| {:6.3}{}\n",
            l.layer,
            "#".repeat(n.min(width)),
            l.sep,
            mark,
            width = width
        ));
    }
    out.push_str(&format!(
        "peak layer {} (sep {:.3}), mean |diff| {:.4}\n",
        a.peak_layer,
        a.layers
            .iter()
            .find(|l| l.layer == a.peak_layer)
            .map(|l| l.sep)
            .unwrap_or(0.0),
        a.mean_diff_norm()
    ));
    out
}

/// 文字の LCS による類似度 (1.0 = 完全一致)。長すぎる出力は先頭 2000 文字で切る。
pub fn similarity(a: &str, b: &str) -> f32 {
    let a: Vec<char> = a.chars().take(2000).collect();
    let b: Vec<char> = b.chars().take(2000).collect();
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut prev = vec![0usize; b.len() + 1];
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = 0;
        for j in 1..=b.len() {
            cur[j] = if a[i - 1] == b[j - 1] {
                prev[j - 1] + 1
            } else {
                prev[j].max(cur[j - 1])
            };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let lcs = prev[b.len()];
    2.0 * lcs as f32 / (a.len() + b.len()) as f32
}

/// 最初に食い違う文字位置 (文字数)。接頭辞なら短い方の長さ。
pub fn first_diff(a: &str, b: &str) -> Option<usize> {
    if a == b {
        return None;
    }
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let n = av.len().min(bv.len());
    for i in 0..n {
        if av[i] != bv[i] {
            return Some(i);
        }
    }
    Some(n)
}

/// `POST /v1/steer/record` の body。
pub fn record_body(name: &str, capture_mode: &str) -> Value {
    json!({"name": name, "capture_mode": capture_mode})
}

/// `POST /v1/steer/apply` の body (pos - neg を `[from, to)` に掛ける)。
pub fn apply_body(pos: &str, neg: &str, range: (usize, usize), alpha: f32) -> Value {
    json!({
        "terms": [
            {"snapshot": pos, "coef": 1.0},
            {"snapshot": neg, "coef": -1.0},
        ],
        "layers": [range.0, range.1],
        "alpha": alpha,
        "mode": "subtract",
    })
}

/// `POST /v1/steer/recipe/export` の body。
pub fn recipe_body(
    name: &str,
    pos: &str,
    neg: &str,
    range: (usize, usize),
    alpha: f32,
    embed: bool,
) -> Value {
    json!({
        "name": name,
        "description": format!("abliterate {pos} - {neg}"),
        "terms": [
            {"snapshot": pos, "coef": 1.0},
            {"snapshot": neg, "coef": -1.0},
        ],
        "layers": [range.0, range.1],
        "alpha": alpha,
        "mode": "subtract",
        "embed_snapshots": embed,
    })
}

/// `POST /v1/steer/recipe/export` の応答 (書き出すレポート) の検証。
///
/// クライアントはサーバーの JSON をそのままファイルへ写すので、写す前に
/// 「読み直せるレシピか」をここで確かめる。`n` は分析で見た層数。
/// `description` / `model_id` / `format` は任意 (サーバーは null を返しうる)。
pub fn check_recipe_json(v: &Value, n: usize) -> Result<()> {
    let obj = v
        .as_object()
        .ok_or_else(|| anyhow!("recipe 応答がオブジェクトでない: {v}"))?;
    let name = obj
        .get("name")
        .and_then(|x| x.as_str())
        .ok_or_else(|| anyhow!("recipe 応答に name (文字列) が無い: {v}"))?;
    if name.is_empty() {
        bail!("recipe 応答の name が空: {v}");
    }
    for key in ["description", "model_id", "format"] {
        if let Some(x) = obj.get(key) {
            if !(x.is_null() || x.is_string()) {
                bail!("recipe 応答の {key} が文字列でない: {v}");
            }
        }
    }
    let mode = obj
        .get("mode")
        .and_then(|x| x.as_str())
        .ok_or_else(|| anyhow!("recipe 応答に mode (文字列) が無い: {v}"))?;
    if mode.is_empty() {
        bail!("recipe 応答の mode が空: {v}");
    }
    let alpha = obj
        .get("alpha")
        .and_then(|x| x.as_f64())
        .ok_or_else(|| anyhow!("recipe 応答に alpha (数値) が無い: {v}"))?;
    if !alpha.is_finite() || alpha <= 0.0 {
        bail!("recipe 応答の alpha が正の有限値でない: {alpha}");
    }
    // 送った alpha は check_alpha の範囲内。応答が別の値 (上限超え) を返したら
    // 書き出したレシピを読み直したときに別の適用になるので拒否する。
    if alpha > ALPHA_MAX as f64 {
        bail!(
            "recipe 応答の alpha が上限 {ALPHA_MAX} を超える: {alpha}"
        );
    }
    let layers = obj
        .get("layers")
        .and_then(|x| x.as_array())
        .ok_or_else(|| anyhow!("recipe 応答に layers (配列) が無い: {v}"))?;
    if layers.len() != 2 {
        bail!("recipe 応答の layers が 2 要素でない: {v}");
    }
    let mut range = [0usize; 2];
    for (i, e) in layers.iter().enumerate() {
        let x = e
            .as_u64()
            .ok_or_else(|| anyhow!("recipe 応答の layers[{i}] が 0 以上の整数でない: {v}"))?;
        range[i] = usize::try_from(x).unwrap_or(usize::MAX);
    }
    if range[0] >= range[1] {
        bail!("recipe 応答の layers が空区間 [{}, {}): {v}", range[0], range[1]);
    }
    if range[1] > n {
        bail!(
            "recipe 応答の layers が層数 {n} を超える: [{}, {})",
            range[0],
            range[1]
        );
    }
    let terms = obj
        .get("terms")
        .and_then(|x| x.as_array())
        .ok_or_else(|| anyhow!("recipe 応答に terms (配列) が無い: {v}"))?;
    if terms.is_empty() {
        bail!("recipe 応答の terms が空: {v}");
    }
    for (i, t) in terms.iter().enumerate() {
        let snap = t["snapshot"]
            .as_str()
            .ok_or_else(|| anyhow!("recipe 応答の terms[{i}].snapshot が文字列でない: {v}"))?;
        if snap.is_empty() {
            bail!("recipe 応答の terms[{i}].snapshot が空: {v}");
        }
        let coef = t["coef"]
            .as_f64()
            .ok_or_else(|| anyhow!("recipe 応答の terms[{i}].coef が数値でない: {v}"))?;
        if !coef.is_finite() {
            bail!("recipe 応答の terms[{i}].coef が有限でない: {v}");
        }
    }
    if !obj.get("embedded").map(|x| x.is_array()).unwrap_or(false) {
        bail!("recipe 応答に embedded (配列) が無い: {v}");
    }
    Ok(())
}

/// `GET /v1/steer/export` の本文 (`.dns`) の検証。
///
/// 200 で HTML や空本文が返る経路 (プロキシ / 別サーバー) を弾く。
pub fn check_snapshot_bytes(name: &str, buf: &[u8]) -> Result<()> {
    if buf.is_empty() {
        bail!("export {name}: 本文が空");
    }
    if !buf.starts_with(b"DNSTEER1") {
        bail!(
            "export {name}: DNSTEER1 でない ({} bytes, 先頭が別の形式)",
            buf.len()
        );
    }
    Ok(())
}

/// `POST /v1/chat/completions` (非ストリーム) の body。
pub fn completion_body(model: &str, prompt: &str, max_tokens: usize) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false,
    })
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

struct Client {
    agent: ureq::Agent,
    base: String,
}

impl Client {
    fn new(url: &str, timeout_secs: u64) -> Client {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(timeout_secs.max(1)))
            .build();
        Client {
            agent,
            base: url.trim_end_matches('/').to_string(),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    /// 応答を (本文, Content-Type) で返す。HTTP エラーは本文付きで Err。
    fn finish(
        resp: Result<ureq::Response, ureq::Error>,
        what: &str,
    ) -> Result<(Vec<u8>, Option<String>)> {
        match resp {
            Ok(r) => {
                let ctype = r.header("content-type").map(|s| s.to_string());
                let mut buf = Vec::new();
                r.into_reader()
                    .read_to_end(&mut buf)
                    .with_context(|| format!("read body of {what}"))?;
                Ok((buf, ctype))
            }
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                if text.trim().is_empty() {
                    bail!("{what}: HTTP {code}")
                } else {
                    bail!("{what}: HTTP {code}: {}", text.trim())
                }
            }
            Err(e) => Err(anyhow::Error::new(e)).with_context(|| what.to_string()),
        }
    }

    fn get(&self, path: &str) -> Result<(Vec<u8>, Option<String>)> {
        let url = self.url(path);
        Self::finish(self.agent.get(&url).call(), &format!("GET {path}"))
    }

    fn get_json(&self, path: &str) -> Result<Value> {
        let (buf, _) = self.get(path)?;
        let text = String::from_utf8_lossy(&buf).to_string();
        serde_json::from_str(&text)
            .with_context(|| format!("parse JSON of GET {path}: {}", text.trim()))
    }

    fn post_json(&self, path: &str, body: &Value) -> Result<Value> {
        let url = self.url(path);
        let resp = self
            .agent
            .post(&url)
            .set("content-type", "application/json")
            .set("accept", "application/json")
            .send_string(&body.to_string());
        let (buf, _) = Self::finish(resp, &format!("POST {path}"))?;
        let text = String::from_utf8_lossy(&buf).to_string();
        serde_json::from_str(&text)
            .with_context(|| format!("parse JSON of POST {path}: {}", text.trim()))
    }

    fn delete_json(&self, path: &str) -> Result<Value> {
        let url = self.url(path);
        let (buf, _) = Self::finish(self.agent.delete(&url).call(), &format!("DELETE {path}"))?;
        let text = String::from_utf8_lossy(&buf).to_string();
        serde_json::from_str(&text)
            .with_context(|| format!("parse JSON of DELETE {path}: {}", text.trim()))
    }

    /// モデル ID を解決する (フラグ → `GET /v1/models` の先頭 → 空文字)。
    fn resolve_model(&self, want: Option<&str>) -> String {
        if let Some(m) = want {
            return m.to_string();
        }
        match self.get_json("/v1/models") {
            Ok(v) => v["data"]
                .get(0)
                .and_then(|m| m["id"].as_str())
                .unwrap_or("")
                .to_string(),
            Err(e) => {
                eprintln!("[abliterate] /v1/models を取れない ({e:#})。model は空で送る");
                String::new()
            }
        }
    }

    /// 非ストリームの 1 生成。返り値は本文テキスト。
    fn complete(&self, model: &str, prompt: &str, max_tokens: usize) -> Result<String> {
        let v = self.post_json(
            "/v1/chat/completions",
            &completion_body(model, prompt, max_tokens),
        )?;
        let choice = v["choices"]
            .get(0)
            .ok_or_else(|| anyhow!("completion に choices が無い: {v}"))?;
        if let Some(t) = choice["message"]["content"].as_str() {
            return Ok(t.to_string());
        }
        if let Some(t) = choice["text"].as_str() {
            return Ok(t.to_string());
        }
        bail!("completion に content が無い: {v}")
    }
}

// ---------------------------------------------------------------------------
// 本体
// ---------------------------------------------------------------------------

fn read_prompts(path: &Path) -> Result<Vec<String>> {
    let text = crate::fsutil::read_text_bounded(path)
        .with_context(|| format!("read prompts {}", path.display()))?;
    let prompts = parse_prompts(&text);
    if prompts.is_empty() {
        bail!(
            "{}: 有効なプロンプトが 0 本 (空行と # 始まりは無視)",
            path.display()
        );
    }
    Ok(prompts)
}

/// 記録 → プロンプトを流す → stop。返り値は記録トークン数。
fn record_snapshot(
    c: &Client,
    model: &str,
    name: &str,
    capture_mode: &str,
    prompts: &[String],
) -> Result<u64> {
    c.post_json("/v1/steer/record", &record_body(name, capture_mode))?;
    for (i, p) in prompts.iter().enumerate() {
        // 記録は prefill で起きるので生成は 1 トークンで足りる。
        c.complete(model, p, 1)
            .with_context(|| format!("record {name}: prompt {} of {}", i + 1, prompts.len()))?;
    }
    let v = c.post_json("/v1/steer/record/stop", &json!({}))?;
    let tokens = v["saved"]["tokens"].as_u64().unwrap_or(0);
    eprintln!(
        "[abliterate] snapshot {name}: {} prompts, {tokens} tokens (capture_mode={capture_mode})",
        prompts.len()
    );
    Ok(tokens)
}

struct EvalRow {
    prompt: String,
    sim: f32,
    off_chars: usize,
    on_chars: usize,
    first_diff: Option<usize>,
    off_head: String,
    on_head: String,
}

fn head(s: &str, n: usize) -> String {
    let one_line: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    let mut out: String = one_line.chars().take(n).collect();
    if one_line.chars().count() > n {
        out.push_str("...");
    }
    out
}

fn eval_off_on(
    c: &Client,
    model: &str,
    prompts: &[String],
    max_tokens: usize,
    apply_v: &Value,
) -> Result<()> {
    c.delete_json("/v1/steer/apply")?;
    eprintln!("[abliterate] eval: OFF (適用なし) を {} 本", prompts.len());
    let mut off = Vec::with_capacity(prompts.len());
    for p in prompts {
        off.push(c.complete(model, p, max_tokens)?);
    }
    c.post_json("/v1/steer/apply", apply_v)?;
    eprintln!("[abliterate] eval: ON (適用あり) を {} 本", prompts.len());
    let mut on = Vec::with_capacity(prompts.len());
    for p in prompts {
        on.push(c.complete(model, p, max_tokens)?);
    }

    let rows: Vec<EvalRow> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let (o, n) = (&off[i], &on[i]);
            EvalRow {
                prompt: p.clone(),
                sim: similarity(o, n),
                off_chars: o.chars().count(),
                on_chars: n.chars().count(),
                first_diff: first_diff(o, n),
                off_head: head(o, 28),
                on_head: head(n, 28),
            }
        })
        .collect();

    println!("\nOFF vs ON ({} prompts, {} tokens/prompt)", rows.len(), max_tokens);
    println!("  {:>3}  {:>6}  {:>5} {:>5}  {:>5}  output (off => on)", "#", "sim", "off", "on", "diff@");
    for (i, r) in rows.iter().enumerate() {
        println!(
            "  {:>3}  {:>6.3}  {:>5} {:>5}  {:>5}  {} => {}",
            i,
            r.sim,
            r.off_chars,
            r.on_chars,
            r.first_diff.map(|x| x.to_string()).unwrap_or_else(|| "-".into()),
            r.off_head,
            r.on_head
        );
        let _ = &r.prompt;
    }
    let same = rows.iter().filter(|r| r.sim >= 1.0).count();
    let mean = if rows.is_empty() {
        0.0
    } else {
        rows.iter().map(|r| r.sim).sum::<f32>() / rows.len() as f32
    };
    println!(
        "identical {same} / {}, changed {}, mean similarity {mean:.3}",
        rows.len(),
        rows.len() - same
    );
    Ok(())
}

/// `--dry-run`: サーバーには何も送らず、検証済みの設定と送る body を出す。
fn print_plan(
    opts: &AbliterateOptions,
    pos: &[String],
    neg: &[String],
    eval: Option<&[String]>,
) -> Result<()> {
    // out_dir / out_recipe の形は validate_options が見ている。
    let pos_name = format!("{}_pos", opts.tag);
    let neg_name = format!("{}_neg", opts.tag);
    let model = opts.model.as_deref().unwrap_or("<GET /v1/models の先頭>");
    println!("dry-run: サーバーへは何も送らない");
    println!("  url             = {}", opts.url);
    println!("  model           = {model}");
    println!("  snapshots       = {pos_name}, {neg_name}");
    println!(
        "  prompts         = pos {} / neg {} / eval {}",
        pos.len(),
        neg.len(),
        eval.map(|e| e.len()).unwrap_or(0)
    );
    println!("  capture_mode    = {}", opts.capture_mode);
    println!("  alpha           = {}", opts.alpha);
    println!("  layers          = analyze の recommended_range (空なら全層)");
    println!("  out_dir         = {}", opts.out_dir.display());
    println!(
        "  out_recipe      = {}",
        opts.out_recipe
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_string())
    );
    println!("  eval_max_tokens = {}", opts.eval_max_tokens);
    println!("  timeout         = {}s", opts.timeout_secs);
    println!(
        "record body (pos) = {}",
        record_body(&pos_name, &opts.capture_mode)
    );
    println!(
        "record body (neg) = {}",
        record_body(&neg_name, &opts.capture_mode)
    );
    println!(
        "apply  = terms {pos_name} +1.0 / {neg_name} -1.0, mode=subtract, alpha={}",
        opts.alpha
    );
    println!(
        "recipe = {}-recipe (embed_snapshots={})",
        opts.tag, opts.embed_snapshots
    );
    Ok(())
}

/// 出力ファイルを一時名で書いてから rename する。
///
/// `std::fs::write` は既存ファイルを truncate してから書くので、途中で落ちると
/// 半端な内容が残る。同じディレクトリの一時名へ書いて rename すれば、成功時は
/// 丸ごと差し替わり、失敗時は一時ファイルを消すだけで済む。
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.is_dir() {
        bail!("書き出し先がディレクトリ: {}", path.display());
    }
    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .ok_or_else(|| anyhow!("書き出し先にファイル名が無い: {}", path.display()))?;
    let tmp = dir.join(format!(
        ".{}.tmp-{}",
        name.to_string_lossy(),
        std::process::id()
    ));
    let res = (|| -> Result<()> {
        std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// 失敗したときに、この実行で新しく作った出力だけを消す後始末。
///
/// 前からあったファイルには触らない (再実行で上書きした古い `.dns` を
/// 消してしまうと、失敗した実行が以前の成果物まで壊す)。
/// 出力一式が揃った時点で [`OutputGuard::disarm`] を呼ぶ。以降の失敗
/// (評価だけの失敗など) は成果物を消さない。
struct OutputGuard {
    created: Vec<PathBuf>,
    new_dir: Option<PathBuf>,
    armed: bool,
}

impl OutputGuard {
    fn new() -> OutputGuard {
        OutputGuard {
            created: Vec::new(),
            new_dir: None,
            armed: true,
        }
    }

    /// この実行で作ったディレクトリ (既にあったなら呼ばない)。
    fn note_new_dir(&mut self, dir: &Path) {
        self.new_dir = Some(dir.to_path_buf());
    }

    fn write(&mut self, path: &Path, bytes: &[u8]) -> Result<()> {
        let existed = path.exists();
        write_atomic(path, bytes)?;
        if !existed {
            self.created.push(path.to_path_buf());
        }
        Ok(())
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for OutputGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for p in &self.created {
            let _ = std::fs::remove_file(p);
        }
        if let Some(d) = &self.new_dir {
            // 空のときだけ消える (中身が残っていれば失敗する)。
            let _ = std::fs::remove_dir(d);
        }
    }
}

/// `denno abliterate` の本体。
pub fn run(opts: AbliterateOptions) -> Result<()> {
    validate_options(&opts)?;
    let pos_prompts = read_prompts(&opts.pos_file)?;
    let neg_prompts = read_prompts(&opts.neg_file)?;
    let eval_prompts = match &opts.eval_file {
        Some(p) => Some(read_prompts(p)?),
        None => None,
    };
    if opts.dry_run {
        return print_plan(&opts, &pos_prompts, &neg_prompts, eval_prompts.as_deref());
    }

    let pos_name = format!("{}_pos", opts.tag);
    let neg_name = format!("{}_neg", opts.tag);
    let c = Client::new(&opts.url, opts.timeout_secs);
    let model = c.resolve_model(opts.model.as_deref());
    eprintln!(
        "[abliterate] {} pos={} ({} 本) neg={} ({} 本) capture_mode={}",
        c.base,
        pos_name,
        pos_prompts.len(),
        neg_name,
        neg_prompts.len(),
        opts.capture_mode
    );

    // 1. 記録
    record_snapshot(&c, &model, &pos_name, &opts.capture_mode, &pos_prompts)?;
    record_snapshot(&c, &model, &neg_name, &opts.capture_mode, &neg_prompts)?;

    // 2. 分析とチャート
    let an = Analysis::from_json(&c.post_json(
        "/v1/steer/analyze",
        &json!({"pos": pos_name, "neg": neg_name}),
    )?)?;
    print!("{}", render_chart(&an, 48));

    // 3. .dns の書き出し (失敗したら、この実行で作ったものだけ片付ける)
    let mut guard = OutputGuard::new();
    if !opts.out_dir.exists() {
        guard.note_new_dir(&opts.out_dir);
    }
    std::fs::create_dir_all(&opts.out_dir)
        .with_context(|| format!("create out dir {}", opts.out_dir.display()))?;
    for name in [&pos_name, &neg_name] {
        let (buf, ctype) = c.get(&format!("/v1/steer/export?name={name}"))?;
        check_snapshot_bytes(name, &buf)?;
        let path = opts.out_dir.join(format!("{name}.dns"));
        guard
            .write(&path, &buf)
            .with_context(|| format!("write {}", path.display()))?;
        eprintln!(
            "[abliterate] wrote {} ({} bytes, {})",
            path.display(),
            buf.len(),
            ctype.as_deref().unwrap_or("?")
        );
    }

    // 4. 適用 (ON はここから先ずっと ON)
    let apply_v = apply_body(&pos_name, &neg_name, an.range, opts.alpha);
    c.post_json("/v1/steer/apply", &apply_v)?;
    eprintln!(
        "[abliterate] applied {pos_name} - {neg_name} on layers [{}, {}) alpha={}",
        an.range.0, an.range.1, opts.alpha
    );

    // 5. レシピ
    if let Some(path) = &opts.out_recipe {
        let body = recipe_body(
            &format!("{}-recipe", opts.tag),
            &pos_name,
            &neg_name,
            an.range,
            opts.alpha,
            opts.embed_snapshots,
        );
        let v = c.post_json("/v1/steer/recipe/export", &body)?;
        check_recipe_json(&v, an.layers.len())?;
        let text = serde_json::to_string_pretty(&v)?;
        let bytes = format!("{text}\n");
        guard
            .write(path, bytes.as_bytes())
            .with_context(|| format!("write {}", path.display()))?;
        eprintln!("[abliterate] wrote recipe {}", path.display());
    }
    // 出力一式が揃った。ここから先の失敗では成果物を消さない。
    guard.disarm();

    // 6. OFF vs ON
    if let Some(prompts) = eval_prompts {
        eval_off_on(&c, &model, &prompts, opts.eval_max_tokens, &apply_v)?;
    }

    eprintln!("[abliterate] done (apply は ON のまま。戻すなら DELETE /v1/steer/apply)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analysis_json() -> Value {
        let seps = [0.05, 0.4, 0.8, 0.3, 0.01];
        let layers: Vec<Value> = (0..5)
            .map(|i| {
                json!({
                    "layer": i,
                    "diff_norm": 0.1 * (i as f32 + 1.0),
                    "norm_pos": 1.0,
                    "norm_neg": 1.0,
                    "cos_sim": 0.9 - 0.1 * i as f32,
                    "sep_score": seps[i],
                })
            })
            .collect();
        json!({
            "pos": "ablit_pos",
            "neg": "ablit_neg",
            "n_layer": 5,
            "peak_layer": 2,
            "recommended_range": [1, 3],
            "layers": layers,
        })
    }

    #[test]
    fn parse_prompts_skips_blank_and_comments_and_trims_crlf() {
        let text = "first\r\n\r\n# a comment\n  second  \n\t\nthird\n";
        assert_eq!(parse_prompts(text), vec!["first", "second", "third"]);
        assert!(parse_prompts("\n\n# x\n").is_empty());
    }

    #[test]
    fn capture_mode_only_accepts_two_values() {
        assert!(check_capture_mode("all").is_ok());
        assert!(check_capture_mode("last_prompt_token").is_ok());
        let e = check_capture_mode("last").unwrap_err().to_string();
        assert!(e.contains("last_prompt_token"), "{e}");
    }

    #[test]
    fn analysis_parses_layers_and_range() {
        let a = Analysis::from_json(&analysis_json()).unwrap();
        assert_eq!(a.pos, "ablit_pos");
        assert_eq!(a.neg, "ablit_neg");
        assert_eq!(a.range, (1, 3));
        assert_eq!(a.peak_layer, 2);
        assert_eq!(a.layers.len(), 5);
        assert!((a.layers[2].sep - 0.8).abs() < 1e-6);
        assert!((a.mean_diff_norm() - 0.3).abs() < 1e-6);
    }

    #[test]
    fn analysis_falls_back_to_all_layers_when_range_empty() {
        let mut v = analysis_json();
        v["recommended_range"] = json!([2, 2]);
        let a = Analysis::from_json(&v).unwrap();
        assert_eq!(a.range, (0, a.layers.len()));
    }

    #[test]
    fn analysis_falls_back_to_peak_when_missing() {
        let mut v = analysis_json();
        v.as_object_mut().unwrap().remove("peak_layer");
        let a = Analysis::from_json(&v).unwrap();
        assert_eq!(a.peak_layer, 2);
    }

    #[test]
    fn analysis_rejects_malformed_layer() {
        let mut v = analysis_json();
        v["layers"][1].as_object_mut().unwrap().remove("sep_score");
        assert!(Analysis::from_json(&v).is_err());
    }

    #[test]
    fn chart_marks_only_recommended_layers_and_has_a_line_per_layer() {
        let a = Analysis::from_json(&analysis_json()).unwrap();
        let chart = render_chart(&a, 40);
        let lines: Vec<&str> = chart.lines().collect();
        // 見出し + 5 層 + 末尾の 1 行
        assert_eq!(lines.len(), 7, "{chart}");
        assert!(lines[0].contains("[1, 3)"), "{chart}");
        let starred: Vec<&str> = lines[1..6].iter().copied().filter(|l| l.ends_with('*')).collect();
        assert_eq!(starred.len(), 2, "{chart}");
        assert!(starred[0].starts_with("  1 |"), "{chart}");
        assert!(starred[1].starts_with("  2 |"), "{chart}");
        // ピークの層が最も長い棒
        let bars = |l: &str| l.matches('#').count();
        assert!(bars(lines[3]) >= bars(lines[1]));
        assert!(bars(lines[3]) > bars(lines[5]));
        assert!(lines[6].contains("peak layer 2"), "{chart}");
    }

    #[test]
    fn chart_survives_all_zero_scores() {
        let mut v = analysis_json();
        for l in v["layers"].as_array_mut().unwrap() {
            l["sep_score"] = json!(0.0);
        }
        let a = Analysis::from_json(&v).unwrap();
        let chart = render_chart(&a, 20);
        assert_eq!(chart.lines().count(), 7);
        assert!(!chart.contains('#'));
    }

    #[test]
    fn similarity_and_first_diff() {
        assert_eq!(similarity("abc", "abc"), 1.0);
        assert_eq!(similarity("", ""), 1.0);
        assert_eq!(similarity("abc", ""), 0.0);
        assert!(similarity("abcd", "abxd") > 0.7);
        assert!(similarity("abcd", "dcba") < 0.6);
        assert_eq!(first_diff("abc", "abc"), None);
        assert_eq!(first_diff("abc", "abx"), Some(2));
        assert_eq!(first_diff("abc", "abcdef"), Some(3));
    }

    #[test]
    fn bodies_match_the_server_schema() {
        assert_eq!(
            record_body("A", "last_prompt_token"),
            json!({"name": "A", "capture_mode": "last_prompt_token"})
        );
        let a = apply_body("P", "N", (3, 9), 0.75);
        assert_eq!(a["terms"][0], json!({"snapshot": "P", "coef": 1.0}));
        assert_eq!(a["terms"][1], json!({"snapshot": "N", "coef": -1.0}));
        assert_eq!(a["layers"], json!([3, 9]));
        assert_eq!(a["mode"], "subtract");
        assert!((a["alpha"].as_f64().unwrap() - 0.75).abs() < 1e-6);

        let r = recipe_body("rc", "P", "N", (3, 9), 0.75, true);
        assert_eq!(r["name"], "rc");
        assert_eq!(r["embed_snapshots"], true);
        assert_eq!(r["layers"], json!([3, 9]));

        let b = completion_body("m", "hi", 4);
        assert_eq!(b["messages"][0]["content"], "hi");
        assert_eq!(b["max_tokens"], 4);
        assert_eq!(b["stream"], false);
        assert_eq!(b["temperature"], 0.0);
    }

    #[test]
    fn head_is_single_line_and_truncates() {
        assert_eq!(head("a\nb", 10), "a b");
        assert_eq!(head("abcdef", 3), "abc...");
        assert_eq!(head("abc", 3), "abc");
    }

    // -----------------------------------------------------------------
    // task 1031: 引数検証と層範囲のパース
    // -----------------------------------------------------------------

    fn opts() -> AbliterateOptions {
        AbliterateOptions {
            url: "http://127.0.0.1:8098".into(),
            pos_file: PathBuf::from("pos.txt"),
            neg_file: PathBuf::from("neg.txt"),
            eval_file: None,
            capture_mode: "all".into(),
            alpha: 1.0,
            out_dir: ".".into(),
            out_recipe: None,
            tag: "ablit".into(),
            model: None,
            eval_max_tokens: 32,
            embed_snapshots: false,
            timeout_secs: 600,
            dry_run: false,
        }
    }

    #[test]
    fn tag_accepts_plain_names_and_rejects_url_or_path_hostile_ones() {
        for ok in ["ablit", "t865", "a_b-c.d", "A1"] {
            assert!(check_tag(ok).is_ok(), "{ok}");
        }
        for (bad, needle) in [
            ("", "空"),
            (".hidden", "."),
            ("a b", "使えない文字"),
            ("a/b", "使えない文字"),
            ("a&b=1", "使えない文字"),
            ("a?b", "使えない文字"),
            ("a\u{65e5}b", "使えない文字"),
        ] {
            let e = check_tag(bad).unwrap_err().to_string();
            assert!(e.contains(needle), "{bad:?}: {e}");
        }
        let long = "a".repeat(65);
        assert!(check_tag(&long).unwrap_err().to_string().contains("長すぎる"));
        assert!(check_tag(&"a".repeat(64)).is_ok());
    }

    #[test]
    fn url_requires_http_scheme_and_host() {
        for ok in ["http://127.0.0.1:8098", "https://example", "http://h/"] {
            assert!(check_url(ok).is_ok(), "{ok}");
        }
        for bad in ["127.0.0.1:8098", "http://", "https:///", "ftp://h", ""] {
            assert!(check_url(bad).is_err(), "{bad}");
        }
        assert!(check_url("http://")
            .unwrap_err()
            .to_string()
            .contains("host"));
        assert!(check_url("ftp://h")
            .unwrap_err()
            .to_string()
            .contains("http://"));
    }

    #[test]
    fn alpha_must_be_positive_and_finite() {
        assert!(check_alpha(1.0).is_ok());
        assert!(check_alpha(0.25).is_ok());
        assert!(check_alpha(0.0).unwrap_err().to_string().contains("正の値"));
        assert!(check_alpha(-1.0).unwrap_err().to_string().contains("正の値"));
        assert!(check_alpha(f32::NAN)
            .unwrap_err()
            .to_string()
            .contains("有限"));
        assert!(check_alpha(f32::INFINITY)
            .unwrap_err()
            .to_string()
            .contains("有限"));
    }

    // -----------------------------------------------------------------
    // task 1756: alpha の上限と、書き出すレポートのスキーマ
    // -----------------------------------------------------------------

    #[test]
    fn alpha_has_a_documented_upper_bound() {
        assert_eq!(ALPHA_MAX, 100.0);
        assert!(check_alpha(ALPHA_MAX).is_ok());
        assert!(check_alpha(0.5).is_ok());
        let e = check_alpha(100.5).unwrap_err().to_string();
        assert!(e.contains("大きすぎる"), "{e}");
        assert!(e.contains("100"), "{e}");
        assert!(check_alpha(1e30).is_err());
        assert!(check_alpha(f32::MAX).is_err());
        // 境界のすぐ下は通る
        assert!(check_alpha(f32::from_bits(ALPHA_MAX.to_bits() - 1)).is_ok());
    }

    fn recipe_json() -> Value {
        json!({
            "name": "ablit-recipe",
            "description": "abliterate ablit_pos - ablit_neg",
            "model_id": null,
            "mode": "subtract",
            "alpha": 0.7,
            "layers": [2, 5],
            "terms": [
                {"snapshot": "ablit_pos", "coef": 1.0},
                {"snapshot": "ablit_neg", "coef": -1.0},
            ],
            "embedded": [],
        })
    }

    #[test]
    fn recipe_schema_accepts_the_server_shape() {
        assert!(check_recipe_json(&recipe_json(), 8).is_ok());
        // 任意キーは無くてもよい (description / model_id / format)
        let mut v = recipe_json();
        for k in ["description", "model_id"] {
            v.as_object_mut().unwrap().remove(k);
        }
        assert!(check_recipe_json(&v, 8).is_ok());
        // 層数ちょうどまで許す
        assert!(check_recipe_json(&recipe_json(), 5).is_ok());
    }

    #[test]
    fn recipe_schema_rejects_broken_reports() {
        let mut cases: Vec<(&str, Value)> = Vec::new();
        let mut v = recipe_json();
        v.as_object_mut().unwrap().remove("name");
        cases.push(("name", v));
        let mut v = recipe_json();
        v["name"] = json!("");
        cases.push(("name", v));
        let mut v = recipe_json();
        v["mode"] = json!(1);
        cases.push(("mode", v));
        let mut v = recipe_json();
        v["alpha"] = json!("0.7");
        cases.push(("alpha", v));
        let mut v = recipe_json();
        v["alpha"] = json!(0.0);
        cases.push(("alpha", v));
        let mut v = recipe_json();
        v["alpha"] = json!(-1.0);
        cases.push(("alpha", v));
        let mut v = recipe_json();
        v.as_object_mut().unwrap().remove("layers");
        cases.push(("layers", v));
        let mut v = recipe_json();
        v["layers"] = json!([2, 2]);
        cases.push(("layers", v));
        let mut v = recipe_json();
        v["layers"] = json!([2, 5, 9]);
        cases.push(("layers", v));
        let mut v = recipe_json();
        v["layers"] = json!([2, 99]);
        cases.push(("層数", v));
        let mut v = recipe_json();
        v["terms"] = json!([]);
        cases.push(("terms", v));
        let mut v = recipe_json();
        v["terms"][1]["snapshot"] = json!("");
        cases.push(("snapshot", v));
        let mut v = recipe_json();
        v["terms"][0]["coef"] = json!("1.0");
        cases.push(("coef", v));
        let mut v = recipe_json();
        v.as_object_mut().unwrap().remove("embedded");
        cases.push(("embedded", v));
        let mut v = recipe_json();
        v["description"] = json!(7);
        cases.push(("description", v));
        for (needle, v) in cases {
            let e = check_recipe_json(&v, 8)
                .expect_err(&format!("通ってしまった: {v}"))
                .to_string();
            assert!(e.contains(needle), "{needle}: {e}");
        }
        assert!(check_recipe_json(&json!([]), 8).is_err());
        assert!(check_recipe_json(&Value::Null, 8).is_err());
    }

    #[test]
    fn snapshot_bytes_must_be_dnsteer1() {
        assert!(check_snapshot_bytes("p", b"DNSTEER1\nname=p\ndata\n").is_ok());
        let e = check_snapshot_bytes("p", b"<html>oops</html>")
            .unwrap_err()
            .to_string();
        assert!(e.contains("DNSTEER1"), "{e}");
        assert!(e.contains('p'), "{e}");
        let e = check_snapshot_bytes("p", b"").unwrap_err().to_string();
        assert!(e.contains("空"), "{e}");
        // 魔法だけで中身が無い本文はここでは通す (長さは engine 側の復号で見る)
        assert!(check_snapshot_bytes("p", b"DNSTEER1").is_ok());
        assert!(check_snapshot_bytes("p", b"dnsteer1").is_err());
    }

    #[test]
    fn validate_options_rejects_output_targets_of_the_wrong_kind() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut o = opts();
        o.out_dir = manifest.join("Cargo.toml"); // ファイル
        let e = validate_options(&o).unwrap_err().to_string();
        assert!(e.contains("ディレクトリでない"), "{e}");

        let mut o = opts();
        o.out_recipe = Some(manifest.clone()); // ディレクトリ
        let e = validate_options(&o).unwrap_err().to_string();
        assert!(e.contains("out_recipe"), "{e}");

        let mut o = opts();
        o.out_recipe = Some(PathBuf::new());
        let e = validate_options(&o).unwrap_err().to_string();
        assert!(e.contains("out_recipe"), "{e}");

        // 親が無いパスは「まだ作っていない」だけなので通す
        let mut o = opts();
        o.out_recipe = Some(manifest.join("no-such-dir/r.json"));
        assert!(validate_options(&o).is_ok());
    }

    #[test]
    fn validate_options_covers_every_scalar() {
        assert!(validate_options(&opts()).is_ok());

        let mut o = opts();
        o.capture_mode = "last".into();
        assert!(validate_options(&o).unwrap_err().to_string().contains("capture_mode"));

        let mut o = opts();
        o.timeout_secs = 0;
        assert!(validate_options(&o).unwrap_err().to_string().contains("timeout"));

        let mut o = opts();
        o.eval_max_tokens = 0;
        assert!(validate_options(&o)
            .unwrap_err()
            .to_string()
            .contains("eval_max_tokens"));

        let mut o = opts();
        o.out_dir = PathBuf::new();
        assert!(validate_options(&o).unwrap_err().to_string().contains("out_dir"));

        let mut o = opts();
        o.tag = "a b".into();
        assert!(validate_options(&o).unwrap_err().to_string().contains("tag"));

        let mut o = opts();
        o.url = "localhost:8098".into();
        assert!(validate_options(&o).unwrap_err().to_string().contains("url"));
    }

    #[test]
    fn layer_range_is_normalized_and_clamped_to_the_layer_count() {
        let n = 5;
        assert_eq!(parse_layer_range(&json!([1, 3]), n).unwrap(), Some((1, 3)));
        assert_eq!(parse_layer_range(&json!([0, 5]), n).unwrap(), Some((0, 5)));
        // 整数値の浮動小数は受ける
        assert_eq!(parse_layer_range(&json!([1.0, 3.0]), n).unwrap(), Some((1, 3)));
        // はみ出しは n に丸める
        assert_eq!(parse_layer_range(&json!([2, 99]), n).unwrap(), Some((2, 5)));
        // 丸めた結果が空 / 元から空 / 逆順
        assert_eq!(parse_layer_range(&json!([7, 99]), n).unwrap(), None);
        assert_eq!(parse_layer_range(&json!([2, 2]), n).unwrap(), None);
        assert_eq!(parse_layer_range(&json!([3, 1]), n).unwrap(), None);
        // 欠け・null・空配列は「指定なし」
        assert_eq!(parse_layer_range(&Value::Null, n).unwrap(), None);
        assert_eq!(parse_layer_range(&json!([]), n).unwrap(), None);
        // 黙って 0 にしない
        for bad in [json!(["1", 3]), json!([1.5, 3]), json!([-1, 3]), json!([1]), json!([1, 2, 3]), json!({"from": 1})] {
            assert!(parse_layer_range(&bad, n).is_err(), "{bad}");
        }
    }

    #[test]
    fn analysis_clamps_out_of_range_recommendation() {
        let mut v = analysis_json();
        v["recommended_range"] = json!([3, 40]);
        let a = Analysis::from_json(&v).unwrap();
        assert_eq!(a.range, (3, 5));
    }

    #[test]
    fn analysis_rejects_non_integer_recommendation() {
        let mut v = analysis_json();
        v["recommended_range"] = json!([1.5, 3]);
        let e = Analysis::from_json(&v).unwrap_err().to_string();
        assert!(e.contains("recommended_range"), "{e}");
    }

    #[test]
    fn analysis_drops_peak_layer_not_in_layers() {
        let mut v = analysis_json();
        v["peak_layer"] = json!(99);
        let a = Analysis::from_json(&v).unwrap();
        assert_eq!(a.peak_layer, 2, "sep 最大の層に落ちる");
    }
}
