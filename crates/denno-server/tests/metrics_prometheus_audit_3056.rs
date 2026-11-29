//! Task 3056: `/metrics` の Prometheus text exposition format 0.0.4 監査。
//!
//! 監査対象は `crates/denno-server/src/metrics.rs` の `render` / `esc` /
//! `fmt_f` と `lib.rs` の `metrics_endpoint`。固定する契約:
//!
//! 1. **文法** — HELP / TYPE は 1 ファミリ 1 回、HELP の直後が同じ名前の TYPE、
//!    サンプルは必ず自分のファミリの TYPE より後ろ。メトリクス名・ラベル名は
//!    `[A-Za-z_][A-Za-z0-9_]*`、ラベル値は引用と `\\` `\"` `\n` のエスケープのみ。
//!    値は指数表記でない 10 進数で、`NaN` / `Inf` / `+Inf` を値として出さない。
//!    本文は LF 終端で、CR・タブ・その他の制御文字・空行・末尾空白を含まない。
//! 2. **エスケープ** — モデル名は起動引数由来で任意の文字を含み得る。
//!    CR / タブ等の制御文字が生で出ると行指向のスクレイパが本文を捨てるので、
//!    1 行を壊さない形に落ちていること (改行は `\n`、その他の制御文字は空白)。
//! 3. **単調性** — 並行に完走・HTTP 記録・429 記録が走っても、counter と
//!    ヒストグラムはスクレイプ間で減らず、系列も消えない。比率ゲージは `[0, 1]`。
//! 4. **生成中の応答性** — エンジンの `Mutex` を保持したままでも `/metrics` は
//!    ロックを取らずに 200 を返す (`metrics_endpoint` は `state.engine` を触らない)。
//! 5. **漏洩なし** — API キー・モデルディレクトリ・ホストのパスが本文に出ない。
//! 6. **基数** — 敵対的なパス / クエリ / メソッドを送っても `endpoint` ラベルは
//!    既知の 13 ルート + `other` に留まり、`status` は 3 桁。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化し、期待値は絶対値ではなく差分 / 不変条件で見る。CPU のみ
//! (ダミーモデル / テスト用トークナイザ) で、実モデルは使わない。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::metrics::{self, CompletionSample};
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// ボディ上限 (byte)。このファイルでは上限超過を使わない。
const BODY_LIMIT: usize = 4096;

/// `normalize_endpoint` が返し得る endpoint ラベル値。
const ALLOWED_ENDPOINTS: &[&str] = &[
    "/health",
    "/ready",
    "/metrics",
    "/v1/models",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions",
    "/v1/completions",
    "/api/tags",
    "/api/version",
    "/api/chat",
    "/api/generate",
    "/v1/telemetry/ws",
    "other",
];

/// 1 endpoint あたりに現実にあり得る status の上限 (基数の天井)。
const MAX_STATUSES_PER_ENDPOINT: usize = 16;

/// `render` が必ず出すファミリ (実装から消えたら気付くための下限集合)。
const EXPECTED_FAMILIES: &[&str] = &[
    "denno_model_info",
    "denno_server_ready",
    "denno_server_draining",
    "denno_requests_in_flight",
    "denno_requests_queued",
    "denno_requests_completed_total",
    "denno_requests_aborted_total",
    "denno_prompt_tokens_total",
    "denno_completion_tokens_total",
    "denno_kv_cache_read_tokens_total",
    "denno_kv_reuse_ratio",
    "denno_prefix_cache_hits_total",
    "denno_prefix_cache_misses_total",
    "denno_prefix_cache_reused_tokens_total",
    "denno_prefix_cache_hit_rate",
    "denno_ratelimit_rejections_total",
    "denno_ttft_seconds",
    "denno_tpot_seconds",
    "denno_http_requests_total",
];

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

struct TestApp {
    router: Router,
    state: Arc<AppState>,
}

fn build_app(model_name: &str, api_key: Option<&str>, model_dir: &str) -> TestApp {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, model_name, None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = model_dir.to_string();
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: model_name.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    let router = denno_server::router_with_body_limit(
        state.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    );
    TestApp { router, state }
}

struct Resp {
    status: StatusCode,
    body: String,
}

async fn send(app: &Router, method: &str, uri: &str) -> Resp {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn scrape(app: &Router) -> Doc {
    let r = send(app, "GET", "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    parse_doc(&r.body)
}

// ---------------------------------------------------------------------------
// text format 0.0.4 の厳格パーサ (文法違反は panic)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    label_text: String,
    labels: Vec<(String, String)>,
    value: f64,
}

struct Doc {
    types: BTreeMap<String, String>,
    helps: BTreeSet<String>,
    samples: Vec<Sample>,
}

impl Doc {
    fn value(&self, name: &str, labels: &[(&str, &str)]) -> Option<f64> {
        self.samples
            .iter()
            .find(|s| {
                s.name == name
                    && s.labels.len() == labels.len()
                    && labels
                        .iter()
                        .all(|(k, v)| s.labels.iter().any(|(lk, lv)| lk == k && lv == v))
            })
            .map(|s| s.value)
    }
}

fn valid_metric_name(name: &str) -> bool {
    let mut it = name.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

/// 指数表記なしの 10 進数だけを許す (`NaN` / `Inf` / `1e-9` は拒否)。
fn valid_value_text(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0usize;
    if b.first() == Some(&b'-') {
        i = 1;
    }
    let int_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == int_start {
        return false;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    i == b.len()
}

fn parse_labels(s: &str) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = Vec::new();
    if s.is_empty() {
        return Ok(out);
    }
    if s.ends_with(',') {
        return Err("末尾にカンマがある".to_string());
    }
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == ':')
        {
            i += 1;
        }
        if i == start {
            return Err("ラベル名が不正".to_string());
        }
        let name: String = chars[start..i].iter().collect();
        if !valid_metric_name(&name) {
            return Err(format!("ラベル名が不正: {name:?}"));
        }
        if chars.get(i) != Some(&'=') {
            return Err(format!("ラベル {name} に = が無い"));
        }
        i += 1;
        if chars.get(i) != Some(&'"') {
            return Err(format!("ラベル {name} の値が引用されていない"));
        }
        i += 1;
        let mut val = String::new();
        loop {
            match chars.get(i) {
                None => return Err(format!("ラベル {name} の値が閉じていない")),
                Some('"') => {
                    i += 1;
                    break;
                }
                Some('\\') => {
                    i += 1;
                    match chars.get(i) {
                        Some('\\') => val.push('\\'),
                        Some('"') => val.push('"'),
                        Some('n') => val.push('\n'),
                        other => return Err(format!("ラベル {name} に不正なエスケープ: {other:?}")),
                    }
                    i += 1;
                }
                Some('\n') | Some('\r') | Some('\t') => {
                    return Err(format!("ラベル {name} の値に生の制御文字がある"))
                }
                Some(c) => {
                    val.push(*c);
                    i += 1;
                }
            }
        }
        if out.iter().any(|(k, _)| *k == name) {
            return Err(format!("ラベル {name} が重複している"));
        }
        out.push((name, val));
        if i == chars.len() {
            break;
        }
        if chars[i] != ',' {
            return Err(format!("ラベル間の区切りが不正: {:?}", chars[i]));
        }
        i += 1;
    }
    Ok(out)
}

fn parse_sample(line: &str) -> Result<Sample, String> {
    if line.contains('\t') {
        return Err("タブが混ざっている".to_string());
    }
    // ラベル値は空白を含み得る (モデル名) ので、区切りは最後の空白。
    let (series, value_text) = line
        .rsplit_once(' ')
        .ok_or_else(|| "名前と値の区切りが無い".to_string())?;
    if value_text.is_empty() || value_text.contains(' ') {
        return Err(format!("値の書式が不正: {value_text:?}"));
    }
    if !valid_value_text(value_text) {
        return Err(format!("値が 10 進数でない: {value_text:?}"));
    }
    let value: f64 = value_text
        .parse()
        .map_err(|_| format!("値が数値でない: {value_text:?}"))?;
    if !value.is_finite() {
        return Err(format!("値が有限でない: {value_text:?}"));
    }

    let (name, label_text, labels) = match series.find('{') {
        Some(open) => {
            if !series.ends_with('}') {
                return Err(format!("ラベル集合が }} で閉じていない: {series}"));
            }
            let name = &series[..open];
            let inner = &series[open + 1..series.len() - 1];
            (name.to_string(), inner.to_string(), parse_labels(inner)?)
        }
        None => {
            if series.contains('}') {
                return Err(format!("対応しない }}: {series}"));
            }
            (series.to_string(), String::new(), Vec::new())
        }
    };
    if !valid_metric_name(&name) {
        return Err(format!("メトリクス名が不正: {name:?}"));
    }
    Ok(Sample {
        name,
        label_text,
        labels,
        value,
    })
}

/// `_bucket` / `_sum` / `_count` を histogram ファミリへ寄せる。
fn family_of<'a>(name: &'a str, types: &'a BTreeMap<String, String>) -> &'a str {
    for suffix in ["_bucket", "_sum", "_count"] {
        if let Some(base) = name.strip_suffix(suffix) {
            if types.get(base).map(String::as_str) == Some("histogram") {
                return base;
            }
        }
    }
    name
}

fn parse_doc(body: &str) -> Doc {
    assert!(body.ends_with('\n'), "本文が改行で終わっていない");
    assert!(!body.contains('\r'), "CR が混ざっている");
    assert!(!body.contains('\t'), "タブが混ざっている");
    assert!(!body.contains("\n\n"), "空行 (二重改行) が混ざっている");
    for c in body.chars() {
        assert!(c == '\n' || !c.is_control(), "制御文字が混入している: {:?}", c);
    }

    let mut helps: BTreeSet<String> = BTreeSet::new();
    let mut types: BTreeMap<String, String> = BTreeMap::new();
    let mut samples: Vec<Sample> = Vec::new();
    let mut seen_series: BTreeSet<String> = BTreeSet::new();

    let lines: Vec<&str> = body.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        assert!(!line.is_empty(), "{idx} 行目が空行");
        assert_eq!(line.trim_end(), line, "{idx} 行目に末尾空白: {line:?}");

        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, help) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{idx} 行目: HELP に説明文が無い: {line}"));
            assert!(valid_metric_name(name), "{idx} 行目: HELP の名前が不正: {name}");
            assert!(!help.is_empty(), "{idx} 行目: HELP の説明が空");
            assert!(!help.contains('\n'), "{idx} 行目: HELP が複数行");
            assert!(helps.insert(name.to_string()), "{idx} 行目: HELP {name} が重複");
            let next = lines
                .get(idx + 1)
                .unwrap_or_else(|| panic!("{idx} 行目: HELP {name} の後に TYPE が無い"));
            assert!(
                next.starts_with(&format!("# TYPE {name} ")),
                "{idx} 行目: HELP {name} の直後が TYPE {name} でない: {next}"
            );
            idx += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, ty) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{idx} 行目: TYPE に型が無い: {line}"));
            assert!(valid_metric_name(name), "{idx} 行目: TYPE の名前が不正: {name}");
            assert!(
                matches!(ty, "counter" | "gauge" | "histogram" | "summary" | "untyped"),
                "{idx} 行目: 未知の型 {ty}"
            );
            assert!(
                types.insert(name.to_string(), ty.to_string()).is_none(),
                "{idx} 行目: TYPE {name} が重複"
            );
            assert!(helps.contains(name), "{idx} 行目: TYPE {name} に対応する HELP が無い");
            idx += 1;
            continue;
        }
        assert!(!line.starts_with('#'), "{idx} 行目: 未知のコメント行: {line}");

        let sample =
            parse_sample(line).unwrap_or_else(|e| panic!("{idx} 行目: サンプルが不正 ({e}): {line}"));
        let family = family_of(&sample.name, &types);
        assert!(
            types.contains_key(family),
            "{idx} 行目: {family} の TYPE がサンプルより後ろ / 欠落: {line}"
        );
        assert!(helps.contains(family), "{idx} 行目: {family} の HELP が無い: {line}");
        let key = format!("{}{{{}}}", sample.name, sample.label_text);
        assert!(seen_series.insert(key.clone()), "{idx} 行目: 系列が重複している: {key}");
        samples.push(sample);
        idx += 1;
    }

    Doc {
        types,
        helps,
        samples,
    }
}

// ---------------------------------------------------------------------------
// 値の検査
// ---------------------------------------------------------------------------

/// counter とバケットは非負整数、ヒストグラムの累積と +Inf / _count を検査する。
fn check_values(doc: &Doc) {
    for s in &doc.samples {
        assert!(s.value >= 0.0, "{} が負: {}", s.name, s.value);
        let family = family_of(&s.name, &doc.types);
        let ty = doc.types.get(family).map(String::as_str).unwrap_or("");
        if ty == "counter" || s.name.ends_with("_bucket") || s.name.ends_with("_count") {
            assert_eq!(s.value.fract(), 0.0, "整数でない: {} = {}", s.name, s.value);
        }
    }

    for (family, ty) in &doc.types {
        if ty != "histogram" {
            continue;
        }
        let mut buckets: Vec<(f64, f64)> = Vec::new();
        let mut count: Option<f64> = None;
        let mut sum: Option<f64> = None;
        for s in &doc.samples {
            match s.name.as_str() {
                n if n == format!("{family}_bucket") => {
                    let le = s
                        .labels
                        .iter()
                        .find(|(k, _)| k == "le")
                        .map(|(_, v)| v.clone())
                        .expect("le ラベルが無い");
                    let bound = if le == "+Inf" {
                        f64::INFINITY
                    } else {
                        le.parse::<f64>()
                            .unwrap_or_else(|_| panic!("le が数値でない: {le:?}"))
                    };
                    buckets.push((bound, s.value));
                }
                n if n == format!("{family}_count") => count = Some(s.value),
                n if n == format!("{family}_sum") => sum = Some(s.value),
                _ => {}
            }
        }
        let count = count.unwrap_or_else(|| panic!("{family}_count が無い"));
        let sum = sum.unwrap_or_else(|| panic!("{family}_sum が無い"));
        assert!(sum.is_finite() && sum >= 0.0, "{family}_sum が不正: {sum}");
        assert!(!buckets.is_empty(), "{family} のバケットが無い");
        assert_eq!(
            buckets.last().unwrap().0,
            f64::INFINITY,
            "{family} の最後のバケットが +Inf でない"
        );
        for w in buckets.windows(2) {
            assert!(w[0].0 < w[1].0, "{family} の le が昇順でない: {:?}", w);
            assert!(w[0].1 <= w[1].1, "{family} のバケットが累積でない: {:?}", w);
        }
        assert_eq!(
            buckets.last().unwrap().1, count,
            "{family}_bucket{{le=\"+Inf\"}} が _count と一致しない"
        );
    }
}

/// スクレイプ間の単調性 (値は減らない / 系列は消えない)。
fn assert_non_decreasing(prev: &BTreeMap<String, f64>, cur: &BTreeMap<String, f64>, ctx: &str) {
    for (key, before) in prev {
        let after = cur
            .get(key)
            .unwrap_or_else(|| panic!("{ctx}: 系列が消えた: {key}"));
        assert!(*after >= *before, "{ctx}: {key} が減った: {before} -> {after}");
    }
}

/// counter と histogram (`_bucket` / `_sum` / `_count`) の系列だけを抜く。
/// gauge は減り得るので単調性の対象にしない。
fn monotonic_map(doc: &Doc) -> BTreeMap<String, f64> {
    doc.samples
        .iter()
        .filter(|s| {
            let family = family_of(&s.name, &doc.types);
            matches!(
                doc.types.get(family).map(String::as_str),
                Some("counter") | Some("histogram")
            )
        })
        .map(|s| (format!("{}{{{}}}", s.name, s.label_text), s.value))
        .collect()
}

fn check_http_series(doc: &Doc) {
    let mut series = BTreeSet::new();
    for s in &doc.samples {
        if s.name != "denno_http_requests_total" {
            continue;
        }
        assert_eq!(doc.types.get("denno_http_requests_total").map(String::as_str), Some("counter"));
        let mut endpoint: Option<&str> = None;
        let mut status: Option<&str> = None;
        for (k, v) in &s.labels {
            match k.as_str() {
                "endpoint" => endpoint = Some(v),
                "status" => status = Some(v),
                other => panic!("denno_http_requests_total に未知のラベル {other:?}"),
            }
        }
        let endpoint = endpoint.expect("endpoint ラベルが無い");
        let status = status.expect("status ラベルが無い");
        assert!(
            ALLOWED_ENDPOINTS.contains(&endpoint),
            "未知の endpoint ラベル: {endpoint:?} (基数が漏れている)"
        );
        assert!(
            status.len() == 3 && status.bytes().all(|b| b.is_ascii_digit()),
            "status が 3 桁の数字でない: {status:?}"
        );
        series.insert((endpoint.to_string(), status.to_string()));
    }
    assert!(
        series.len() <= ALLOWED_ENDPOINTS.len() * MAX_STATUSES_PER_ENDPOINT,
        "HTTP 系列が天井を超えた: {}",
        series.len()
    );
}

// ---------------------------------------------------------------------------
// 1. 文法 / HELP / TYPE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn exposition_help_type_and_syntax_are_valid() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None, "qwen-test-dir");
    let doc = scrape(&app.router).await;
    check_values(&doc);
    check_http_series(&doc);

    // 下限集合は必ず出る。実装が増やしたファミリも denno_ 接頭辞なら許す。
    for family in EXPECTED_FAMILIES {
        assert!(doc.helps.contains(*family), "HELP {family} が無い");
        assert!(doc.types.contains_key(*family), "TYPE {family} が無い");
    }
    for family in &doc.helps {
        assert!(family.starts_with("denno_"), "denno_ 以外のファミリ: {family}");
    }
    for (family, ty) in &doc.types {
        if *ty == "histogram" {
            assert!(
                family == "denno_ttft_seconds" || family == "denno_tpot_seconds",
                "想定外の histogram: {family}"
            );
        }
        if *ty == "counter" {
            assert!(family.ends_with("_total"), "counter が _total で終わらない: {family}");
        }
    }

    // 2 回目も同じファミリ集合で、HELP/TYPE が増えない (スクレイプは状態を変えない)。
    let doc2 = scrape(&app.router).await;
    check_values(&doc2);
    assert_eq!(doc.helps, doc2.helps, "スクレイプで HELP 集合が変わった");
    assert_eq!(doc.types, doc2.types, "スクレイプで TYPE 集合が変わった");
    assert_non_decreasing(&monotonic_map(&doc), &monotonic_map(&doc2), "連続スクレイプ");
}

// ---------------------------------------------------------------------------
// 2. エスケープ (敵対的モデル名)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn adversarial_model_name_stays_on_one_escaped_line() {
    let _g = SERIAL.lock().await;
    let model = "a\rb\tc\"d\\e\nf\u{7}g";
    let app = build_app(model, None, "qwen-test-dir");
    let doc = scrape(&app.router).await;
    check_values(&doc);

    let label = doc
        .samples
        .iter()
        .find(|s| s.name == "denno_model_info")
        .and_then(|s| s.labels.iter().find(|(k, _)| k == "model"))
        .map(|(_, v)| v.clone())
        .expect("denno_model_info{model=...} が無い");
    // 改行は仕様どおり `\n`、CR / タブ / その他の制御文字は空白へ落ちる。
    assert_eq!(label, "a b c\"d\\e\nf g", "モデル名のエスケープが想定と違う");

    // 生の制御文字は本文に 1 つも残らない (parse_doc が \r / \t / 制御文字を拒否)。
    let raw = send(&app.router, "GET", "/metrics").await;
    assert!(!raw.body.contains('\r'));
    assert!(!raw.body.contains('\t'));

    // 直接 render でも同じ (ハンドラ経由に依存しない)。
    let text = metrics::render(model, 0, 0, &denno_server::RunStatsSnapshot::default(), true, false);
    let doc = parse_doc(&text);
    assert!(doc
        .samples
        .iter()
        .any(|s| s.name == "denno_model_info"
            && s.labels.iter().any(|(k, v)| k == "model" && v == "a b c\"d\\e\nf g")));
}

// ---------------------------------------------------------------------------
// 3. 壊れた観測 (NaN / Inf / 負値 / 巨大値) で _sum が減らない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_finite_observations_keep_histogram_sum_monotonic_and_finite() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None, "qwen-test-dir");
    let before = scrape(&app.router).await;
    let sum_before = before
        .value("denno_ttft_seconds_sum", &[])
        .expect("ttft _sum が無い");
    let count_before = before
        .value("denno_ttft_seconds_count", &[])
        .expect("ttft _count が無い");

    // +Inf を ns へキャストすると u64::MAX になり、fetch_add だと和が wrap して
    // 減る (旧実装の実バグ)。NaN / 負値 / 1e308 も同じ経路で壊さないこと。
    for v in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1.0, 1e308] {
        metrics::record_completion(&CompletionSample {
            input_tokens: 1,
            output_tokens: 1,
            cached_tokens: 0,
            ttft_secs: Some(v),
            tpot_secs: Some(v),
        });
    }

    let after = scrape(&app.router).await;
    check_values(&after);
    let sum_after = after
        .value("denno_ttft_seconds_sum", &[])
        .expect("ttft _sum が無い");
    let count_after = after
        .value("denno_ttft_seconds_count", &[])
        .expect("ttft _count が無い");
    assert!(sum_after.is_finite(), "_sum が有限でない: {sum_after}");
    assert!(
        sum_after >= sum_before,
        "_sum が壊れた観測で減った: {sum_before} -> {sum_after}"
    );
    // 観測そのものは数える (バケットと count は積む)。
    assert_eq!(count_after - count_before, 5.0, "_count の増分が違う");
    let inf_bucket = after
        .value("denno_ttft_seconds_bucket", &[("le", "+Inf")])
        .expect("+Inf バケットが無い");
    assert_eq!(inf_bucket, count_after, "+Inf バケットが _count と違う");
}

// ---------------------------------------------------------------------------
// 4. 並行書き込み下の単調性 / 比率の範囲
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn counters_and_histograms_are_monotonic_under_concurrent_writers() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None, "qwen-test-dir");

    let mut writers = Vec::new();
    for t in 0..6u64 {
        writers.push(std::thread::spawn(move || {
            for i in 0..300u64 {
                metrics::record_completion(&CompletionSample {
                    input_tokens: 10 + t,
                    output_tokens: 4 + (i % 7),
                    cached_tokens: (i % 5) + t,
                    ttft_secs: Some(0.01 * ((i % 9 + 1) as f64)),
                    tpot_secs: Some(0.001 * ((i % 9 + 1) as f64)),
                });
                metrics::record_http("/v1/messages", 200);
                metrics::record_http("other", 404);
                metrics::record_prefix_cache_reuse((i % 4) as usize);
                if i % 3 == 0 {
                    metrics::record_rate_limit_rejection();
                }
            }
        }));
    }

    let mut prev: Option<BTreeMap<String, f64>> = None;
    for round in 0..300 {
        let doc = scrape(&app.router).await;
        check_values(&doc);
        check_http_series(&doc);
        let cur = monotonic_map(&doc);
        if let Some(prev) = prev.as_ref() {
            assert_non_decreasing(prev, &cur, &format!("round {round}"));
        }
        // 比率ゲージは [0, 1]。cached と prompt の読み取りがずれても超えない。
        let ratio = doc.value("denno_kv_reuse_ratio", &[]).expect("ratio が無い");
        assert!((0.0..=1.0).contains(&ratio), "kv_reuse_ratio が範囲外: {ratio}");
        let hit_rate = doc.value("denno_prefix_cache_hit_rate", &[]).expect("hit_rate が無い");
        assert!((0.0..=1.0).contains(&hit_rate), "hit_rate が範囲外: {hit_rate}");
        prev = Some(cur);
    }

    for w in writers {
        w.join().expect("writer が panic");
    }

    let doc = scrape(&app.router).await;
    check_values(&doc);
    let total = doc.value("denno_requests_completed_total", &[]).expect("completed が無い");
    assert!(total >= 1800.0, "完走カウンタが並行書き込みを数えていない: {total}");
}

// ---------------------------------------------------------------------------
// 4. 生成中 (エンジンロック保持) の応答性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn scrape_is_fast_while_engine_lock_is_held() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None, "qwen-test-dir");

    let engine = app.state.engine.clone();
    let holder = std::thread::spawn(move || {
        let _guard = engine.lock().unwrap();
        std::thread::sleep(Duration::from_millis(1500));
    });
    // ロックが取られていることを確認してから測る。
    std::thread::sleep(Duration::from_millis(100));
    assert!(app.state.engine.try_lock().is_err(), "エンジンロックを保持できていない");

    for i in 0..10 {
        let started = Instant::now();
        let r = tokio::time::timeout(Duration::from_secs(2), send(&app.router, "GET", "/metrics"))
            .await
            .unwrap_or_else(|_| panic!("{i} 回目のスクレイプが 2s を超えた (ロック待ち)"));
        let elapsed = started.elapsed();
        assert_eq!(r.status, StatusCode::OK);
        assert!(
            elapsed < Duration::from_millis(500),
            "{i} 回目のスクレイプが遅い: {elapsed:?}"
        );
        check_values(&parse_doc(&r.body));
    }

    holder.join().expect("ロック保持スレッドが panic");
}

// ---------------------------------------------------------------------------
// 5. 秘密 / パスの漏洩なし
// ---------------------------------------------------------------------------

#[tokio::test]
async fn exposition_leaks_no_api_key_or_model_path() {
    let _g = SERIAL.lock().await;
    let key = "sk-live-3056-do-not-leak";
    let model_dir = "/srv/private/models/qwen-secret-3056";
    let app = build_app("denno-test", Some(key), model_dir);

    // 認証付きのルートを 1 回叩いて 401 を計上させる (エラー経路でも漏らさない)。
    let denied = send(&app.router, "GET", "/v1/models").await;
    assert_eq!(denied.status, StatusCode::UNAUTHORIZED);

    let r = send(&app.router, "GET", "/metrics").await;
    assert_eq!(r.status, StatusCode::OK);
    let doc = parse_doc(&r.body);
    check_values(&doc);
    for needle in [key, model_dir, "/srv/private", "qwen-secret-3056"] {
        assert!(
            !r.body.contains(needle),
            "/metrics に秘匿値が漏れている: {needle:?}"
        );
    }
    assert!(!r.body.contains("Bearer"), "/metrics に認証ヘッダが漏れている");
}

// ---------------------------------------------------------------------------
// 6. 基数 (敵対的パス / クエリ / メソッド)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn http_label_cardinality_is_bounded_under_adversarial_inputs() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None, "qwen-test-dir");
    // 基準: 1 回目は /metrics 自身の 200 がまだ計上されていないので 2 回目を基準にする。
    let _ = scrape(&app.router).await;
    let before = scrape(&app.router).await;
    check_http_series(&before);

    for i in 0..120usize {
        let path = format!("/v1/nonexistent/{i}/model-{i}?api_key=secret-{i}&q={i}");
        let r = send(&app.router, "GET", &path).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND);
        // メソッド違い (405) も混ぜる。
        let r = send(&app.router, "POST", "/health").await;
        assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED);
    }

    let after = scrape(&app.router).await;
    check_values(&after);
    check_http_series(&after);
    assert_non_decreasing(&monotonic_map(&before), &monotonic_map(&after), "敵対的入力後");

    // 増えた系列は「未知パス → other/404」と「POST /health → /health/405」の
    // 2 本だけ (パス・クエリ・モデル ID ごとに増えない)。
    let new_series: Vec<&Sample> = after
        .samples
        .iter()
        .filter(|s| s.name == "denno_http_requests_total")
        .filter(|s| {
            before
                .value(
                    &s.name,
                    &s.labels
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.as_str()))
                        .collect::<Vec<_>>(),
                )
                .is_none()
        })
        .collect();
    assert!(
        new_series.len() <= 2,
        "敵対的入力で HTTP 系列が想定より増えた: {}",
        new_series.len()
    );
    for s in new_series {
        let endpoint = s
            .labels
            .iter()
            .find(|(k, _)| k == "endpoint")
            .map(|(_, v)| v.as_str())
            .expect("endpoint ラベルが無い");
        let status = s
            .labels
            .iter()
            .find(|(k, _)| k == "status")
            .map(|(_, v)| v.as_str())
            .expect("status ラベルが無い");
        assert!(
            (endpoint == "other" && status == "404") || (endpoint == "/health" && status == "405"),
            "想定外の新しい系列: endpoint={endpoint:?} status={status:?}"
        );
    }
}
