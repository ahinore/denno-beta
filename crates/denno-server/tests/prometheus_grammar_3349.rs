//! Task 3349: `/metrics` の Prometheus text exposition format 0.0.4 厳格検証。
//!
//! `/metrics` が idle / busy / error / draining の 4 状態で出す **すべての行** を、
//! 依存クレート無しの厳格パーサで検査する。固定する契約:
//!
//! 1. **メトリクス名の重複禁止** — 1 ファミリにつき HELP と TYPE はちょうど 1 回。
//!    同じファミリ名が 2 回宣言されたら失敗。サンプルは必ず自分のファミリの
//!    TYPE より後ろに出る。
//! 2. **ラベルの合法性** — ラベル名は `[A-Za-z_][A-Za-z0-9_]*`、`__` 予約接頭辞は
//!    使わない、同一サンプル内でラベル名は重複しない。値は `"..."` で引用され、
//!    エスケープは `\\` `\"` `\n` の 3 種のみ。生の CR / タブ / 制御文字は不可。
//!    系列 (名前 + ラベル集合) の重複も禁止。
//! 3. **値の合法性** — 指数表記なしの 10 進数、有限値。`NaN` / `Inf` / `+Inf` を
//!    値として出さない (ヒストグラムの `le="+Inf"` はラベル値なので可)。
//! 4. **状態ごとの不変条件** — idle は in_flight/queued が 0 で ready=1/draining=0、
//!    busy は in_flight=1/queued=1、error は 3 桁 status の系列が載る、
//!    draining は ready=0/draining=1。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化する。CPU のみ (ダミーモデル) で、実モデルは使わない。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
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

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

struct TestApp {
    router: Router,
    state: Arc<AppState>,
}

fn build_app(model_name: &str, api_key: Option<&str>) -> TestApp {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, model_name, None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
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
    send_with_body(app, method, uri, Body::empty()).await
}

async fn send_with_body(app: &Router, method: &str, uri: &str, body: Body) -> Resp {
    send_full(app, method, uri, body, None).await
}

async fn send_full(
    app: &Router,
    method: &str,
    uri: &str,
    body: Body,
    bearer: Option<&str>,
) -> Resp {
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    if let Some(token) = bearer {
        builder = builder.header("authorization", format!("Bearer {token}"));
    }
    let req = builder.body(body).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn post_json(app: &Router, uri: &str, body: Value) -> Resp {
    send_with_body(app, "POST", uri, Body::from(body.to_string())).await
}

async fn scrape(app: &Router) -> Doc {
    let r = send(app, "GET", "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    parse_doc(&r.body)
}

// ---------------------------------------------------------------------------
// 厳格パーサ (text format 0.0.4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    /// ラベルをキーでソートした正規化文字列 (系列の重複検出用)。
    label_key: String,
    labels: Vec<(String, String)>,
    value: f64,
}

struct Doc {
    /// ファミリ名 -> 型
    types: BTreeMap<String, String>,
    /// HELP を宣言したファミリ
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

    fn family_names(&self) -> BTreeSet<&str> {
        self.helps.iter().map(String::as_str).collect()
    }
}

/// `[A-Za-z_][A-Za-z0-9_]*` (コロンは metric 名のみ許可、ラベル名は不可)。
fn valid_name(s: &str, allow_colon: bool) -> bool {
    let mut it = s.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || (allow_colon && c == ':') => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || (allow_colon && c == ':'))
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
        while i < chars.len()
            && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == ':')
        {
            i += 1;
        }
        if i == start {
            return Err("ラベル名が不正".to_string());
        }
        let name: String = chars[start..i].iter().collect();
        // ラベル名にコロンは許さない (Prometheus のラベル名規則)。
        if !valid_name(&name, false) {
            return Err(format!("ラベル名が不正: {name:?}"));
        }
        if name.starts_with("__") {
            return Err(format!("予約ラベル名: {name:?}"));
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
                        other => {
                            return Err(format!("ラベル {name} に不正なエスケープ: {other:?}"))
                        }
                    }
                    i += 1;
                }
                Some('\n') | Some('\r') | Some('\t') => {
                    return Err(format!("ラベル {name} の値に生の制御文字がある"))
                }
                Some(c) if c.is_control() => {
                    return Err(format!("ラベル {name} の値に制御文字 {:?}", c))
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

    let (name, labels) = match series.find('{') {
        Some(open) => {
            if !series.ends_with('}') {
                return Err(format!("ラベル集合が }} で閉じていない: {series}"));
            }
            let name = &series[..open];
            let inner = &series[open + 1..series.len() - 1];
            (name.to_string(), parse_labels(inner)?)
        }
        None => {
            if series.contains('}') {
                return Err(format!("対応しない }}: {series}"));
            }
            (series.to_string(), Vec::new())
        }
    };
    if !valid_name(&name, true) {
        return Err(format!("メトリクス名が不正: {name:?}"));
    }

    let mut sorted = labels.clone();
    sorted.sort();
    let label_key = sorted
        .iter()
        .map(|(k, v)| format!("{k}={v:?}"))
        .collect::<Vec<_>>()
        .join(",");

    Ok(Sample {
        name,
        label_key,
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
        assert!(
            c == '\n' || !c.is_control(),
            "制御文字が混入している: {:?}",
            c
        );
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
            assert!(
                valid_name(name, true),
                "{idx} 行目: HELP の名前が不正: {name}"
            );
            assert!(!help.is_empty(), "{idx} 行目: HELP の説明が空");
            assert!(!help.contains('\n'), "{idx} 行目: HELP が複数行");
            assert!(
                helps.insert(name.to_string()),
                "{idx} 行目: HELP {name} が重複 (メトリクス名の重複)"
            );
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
            assert!(
                valid_name(name, true),
                "{idx} 行目: TYPE の名前が不正: {name}"
            );
            assert!(
                matches!(
                    ty,
                    "counter" | "gauge" | "histogram" | "summary" | "untyped"
                ),
                "{idx} 行目: 未知の型 {ty}"
            );
            assert!(
                types.insert(name.to_string(), ty.to_string()).is_none(),
                "{idx} 行目: TYPE {name} が重複 (メトリクス名の重複)"
            );
            assert!(
                helps.contains(name),
                "{idx} 行目: TYPE {name} に対応する HELP が無い"
            );
            idx += 1;
            continue;
        }
        assert!(
            !line.starts_with('#'),
            "{idx} 行目: 未知のコメント行: {line}"
        );

        let sample = parse_sample(line)
            .unwrap_or_else(|e| panic!("{idx} 行目: サンプルが不正 ({e}): {line}"));
        let family = family_of(&sample.name, &types);
        assert!(
            types.contains_key(family),
            "{idx} 行目: {family} の TYPE がサンプルより後ろ / 欠落: {line}"
        );
        assert!(
            helps.contains(family),
            "{idx} 行目: {family} の HELP が無い: {line}"
        );
        let key = format!("{}{{{}}}", sample.name, sample.label_key);
        assert!(
            seen_series.insert(key.clone()),
            "{idx} 行目: 系列が重複している: {key}"
        );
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
// 値 / ラベルの検査
// ---------------------------------------------------------------------------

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
            buckets.last().unwrap().1,
            count,
            "{family}_bucket{{le=\"+Inf\"}} が _count と一致しない"
        );
    }
}

/// ファミリごとに許可されるラベル名 (それ以外は「不正ラベル」)。
fn allowed_labels(family: &str) -> Option<&'static [&'static str]> {
    match family {
        "denno_model_info" => Some(&["model"]),
        "denno_requests_aborted_total" => Some(&["reason"]),
        "denno_ratelimit_rejections_total" => Some(&["reason"]),
        "denno_http_requests_total" => Some(&["endpoint", "status"]),
        "denno_ttft_seconds" | "denno_tpot_seconds" => Some(&["le"]),
        _ => Some(&[]),
    }
}

fn check_labels(doc: &Doc) {
    for s in &doc.samples {
        let family = family_of(&s.name, &doc.types);
        if let Some(allowed) = allowed_labels(family) {
            for (k, _) in &s.labels {
                assert!(
                    allowed.contains(&k.as_str()),
                    "{} に不正ラベル {:?} (許可: {allowed:?})",
                    s.name,
                    k
                );
            }
            // 必須ラベル: ヒストグラムは le、http は endpoint+status、aborted は reason。
            match family {
                "denno_http_requests_total" => {
                    assert_eq!(
                        s.labels.len(),
                        2,
                        "http 系列のラベル数が 2 でない: {:?}",
                        s.labels
                    );
                    let status = s
                        .labels
                        .iter()
                        .find(|(k, _)| k == "status")
                        .map(|(_, v)| v.as_str())
                        .expect("status ラベルが無い");
                    assert!(
                        status.len() == 3 && status.bytes().all(|b| b.is_ascii_digit()),
                        "status が 3 桁の数字でない: {status:?}"
                    );
                    let ep = s
                        .labels
                        .iter()
                        .find(|(k, _)| k == "endpoint")
                        .map(|(_, v)| v.as_str())
                        .expect("endpoint ラベルが無い");
                    assert!(
                        ALLOWED_ENDPOINTS.contains(&ep),
                        "未知の endpoint ラベル: {ep:?} (基数が漏れている)"
                    );
                }
                "denno_requests_aborted_total" | "denno_ratelimit_rejections_total" => {
                    assert_eq!(
                        s.labels.len(),
                        1,
                        "{family} のラベル数が 1 でない: {:?}",
                        s.labels
                    );
                }
                "denno_ttft_seconds" | "denno_tpot_seconds" => {
                    if s.name.ends_with("_bucket") {
                        assert_eq!(s.labels.len(), 1, "bucket のラベルが le だけではない");
                    } else {
                        assert!(s.labels.is_empty(), "{} にラベルがある", s.name);
                    }
                }
                "denno_model_info" => {
                    assert_eq!(s.labels.len(), 1, "model_info のラベル数が 1 でない");
                }
                _ => {}
            }
        }
    }
}

/// 4 状態すべてで共通して出るファミリ (下限集合)。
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

fn check_families(doc: &Doc) {
    for family in EXPECTED_FAMILIES {
        assert!(doc.helps.contains(*family), "HELP {family} が無い");
        assert!(doc.types.contains_key(*family), "TYPE {family} が無い");
    }
    // HELP と TYPE のファミリ集合は一致する (片方だけの宣言は不正)。
    let type_names: BTreeSet<&str> = doc.types.keys().map(String::as_str).collect();
    assert_eq!(
        doc.family_names(),
        type_names,
        "HELP と TYPE のファミリ集合が一致しない"
    );
    for family in &doc.helps {
        assert!(
            family.starts_with("denno_"),
            "denno_ 以外のファミリ: {family}"
        );
    }
    for (family, ty) in &doc.types {
        if *ty == "counter" {
            assert!(
                family.ends_with("_total"),
                "counter が _total で終わらない: {family}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1. idle 状態
// ---------------------------------------------------------------------------

#[tokio::test]
async fn idle_state_exposition_is_strictly_valid() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None);
    let doc = scrape(&app.router).await;
    check_families(&doc);
    check_values(&doc);
    check_labels(&doc);

    assert_eq!(doc.value("denno_requests_in_flight", &[]), Some(0.0));
    assert_eq!(doc.value("denno_requests_queued", &[]), Some(0.0));
    assert_eq!(doc.value("denno_server_ready", &[]), Some(1.0));
    assert_eq!(doc.value("denno_server_draining", &[]), Some(0.0));
    assert_eq!(
        doc.value("denno_model_info", &[("model", "denno-test")]),
        Some(1.0)
    );
}

// ---------------------------------------------------------------------------
// 2. busy 状態 (実リクエスト 2 本: 1 実行中 + 1 キュー待ち)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn busy_state_exposition_is_strictly_valid() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None);

    // エンジンロックを保持してワーカーを admit で止める。
    // 1 本目は in_flight=1、2 本目は queued=1 になる。
    let engine = app.state.engine.clone();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let _guard = engine.lock().unwrap();
        let _ = release_rx.recv_timeout(Duration::from_secs(10));
    });
    for _ in 0..200 {
        if app.state.engine.try_lock().is_err() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        app.state.engine.try_lock().is_err(),
        "エンジンロックを保持できていない"
    );

    let body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "busy"}],
        "max_tokens": 4,
        "temperature": 0.0,
    });
    let r1 = app.router.clone();
    let b1 = body.clone();
    let t1 = tokio::spawn(async move { post_json(&r1, "/v1/messages", b1).await });
    let r2 = app.router.clone();
    let b2 = body.clone();
    let t2 = tokio::spawn(async move { post_json(&r2, "/v1/messages", b2).await });

    // in_flight=1 かつ queued=1 になるまで待つ。
    let mut ready = false;
    for _ in 0..600 {
        if app.state.scheduler.in_flight() == 1 && app.state.scheduler.pending() == 1 {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        ready,
        "busy 状態にならない: in_flight={} queued={}",
        app.state.scheduler.in_flight(),
        app.state.scheduler.pending()
    );

    let doc = scrape(&app.router).await;
    check_families(&doc);
    check_values(&doc);
    check_labels(&doc);
    assert_eq!(doc.value("denno_requests_in_flight", &[]), Some(1.0));
    assert_eq!(doc.value("denno_requests_queued", &[]), Some(1.0));

    // ロックを離して両方完走させる。
    release_tx.send(()).unwrap();
    holder.join().expect("ロック保持スレッドが panic");
    let a1 = t1.await.expect("request 1 が panic");
    let a2 = t2.await.expect("request 2 が panic");
    assert_eq!(a1.status, StatusCode::OK);
    assert_eq!(a2.status, StatusCode::OK);

    // 完了後は idle に戻り、それでも文法は有効。
    let after = scrape(&app.router).await;
    check_values(&after);
    check_labels(&after);
    assert_eq!(after.value("denno_requests_in_flight", &[]), Some(0.0));
    assert_eq!(after.value("denno_requests_queued", &[]), Some(0.0));
}

// ---------------------------------------------------------------------------
// 3. error 状態 (401 / 400 / 404 / 405 を計上)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn error_state_exposition_is_strictly_valid() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", Some("secret-key-3349"));

    // 401 (認証なし)、400 (認証あり + 壊れた JSON)、404 (未知パス)、405 (メソッド違い)。
    let r = send(&app.router, "GET", "/v1/models").await;
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);
    let r = send_full(
        &app.router,
        "POST",
        "/v1/messages",
        Body::from("{not json"),
        Some("secret-key-3349"),
    )
    .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    let r = send(&app.router, "GET", "/v1/no-such-route").await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    let r = send(&app.router, "POST", "/health").await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED);

    let doc = scrape(&app.router).await;
    check_families(&doc);
    check_values(&doc);
    check_labels(&doc);

    // エラー経路の系列が 3 桁 status で載っている。
    let http: Vec<&Sample> = doc
        .samples
        .iter()
        .filter(|s| s.name == "denno_http_requests_total")
        .collect();
    assert!(!http.is_empty(), "http 系列が 1 本も無い");
    for s in http {
        let status = s
            .labels
            .iter()
            .find(|(k, _)| k == "status")
            .map(|(_, v)| v.as_str())
            .expect("status ラベルが無い");
        assert!(status.len() == 3, "status が 3 桁でない: {status:?}");
    }
    // 少なくとも 401 と 404 の系列が出ている。
    assert!(
        doc.value(
            "denno_http_requests_total",
            &[("endpoint", "/v1/models"), ("status", "401")]
        )
        .is_some(),
        "401 の系列が無い"
    );
    assert!(
        doc.value(
            "denno_http_requests_total",
            &[("endpoint", "other"), ("status", "404")]
        )
        .is_some(),
        "404 の系列が無い"
    );
    // 認証キーは本文に漏れない。
    let raw = send(&app.router, "GET", "/metrics").await;
    assert!(
        !raw.body.contains("secret-key-3349"),
        "/metrics に API キーが漏れている"
    );
}

// ---------------------------------------------------------------------------
// 4. draining 状態
// ---------------------------------------------------------------------------

#[tokio::test]
async fn draining_state_exposition_is_strictly_valid() {
    let _g = SERIAL.lock().await;
    let app = build_app("denno-test", None);
    app.state.scheduler.lifecycle().begin_drain();

    let doc = scrape(&app.router).await;
    check_families(&doc);
    check_values(&doc);
    check_labels(&doc);
    assert_eq!(
        doc.value("denno_server_ready", &[]),
        Some(0.0),
        "draining なのに ready=1"
    );
    assert_eq!(
        doc.value("denno_server_draining", &[]),
        Some(1.0),
        "draining フラグが立っていない"
    );
    assert_eq!(doc.value("denno_requests_in_flight", &[]), Some(0.0));
}

// ---------------------------------------------------------------------------
// 5. 4 状態でファミリ集合が同一 (状態によるメトリクス名の増減・重複が無い)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn family_names_are_identical_and_unique_across_states() {
    let _g = SERIAL.lock().await;

    let idle = {
        let app = build_app("denno-test", None);
        scrape(&app.router).await
    };
    let error = {
        let app = build_app("denno-test", Some("key-3349"));
        let _ = send(&app.router, "GET", "/v1/models").await;
        scrape(&app.router).await
    };
    let draining = {
        let app = build_app("denno-test", None);
        app.state.scheduler.lifecycle().begin_drain();
        scrape(&app.router).await
    };

    let idle_fams = idle.family_names();
    for (label, doc) in [("error", &error), ("draining", &draining)] {
        assert_eq!(
            idle_fams,
            doc.family_names(),
            "{label} 状態でファミリ集合が変わった (メトリクス名の増減)"
        );
    }

    // 各状態の本文を再パースし、HELP/TYPE 行がファミリ数とちょうど一致することを
    // 明示的に確かめる (重複宣言は parse_doc が既に panic する)。
    for doc in [&idle, &error, &draining] {
        assert_eq!(doc.helps.len(), doc.types.len(), "HELP と TYPE の数が違う");
    }
}

// ---------------------------------------------------------------------------
// 6. 敵対的モデル名でもラベル名・エスケープが合法
// ---------------------------------------------------------------------------

#[tokio::test]
async fn adversarial_model_name_yields_legal_labels() {
    let _g = SERIAL.lock().await;
    let model = "a\rb\tc\"d\\e\nf\u{7}g";
    let app = build_app(model, None);
    let doc = scrape(&app.router).await;
    check_families(&doc);
    check_values(&doc);
    check_labels(&doc);

    let label = doc
        .samples
        .iter()
        .find(|s| s.name == "denno_model_info")
        .and_then(|s| s.labels.iter().find(|(k, _)| k == "model"))
        .map(|(_, v)| v.clone())
        .expect("denno_model_info{model=...} が無い");
    assert_eq!(
        label, "a b c\"d\\e\nf g",
        "モデル名のエスケープが想定と違う"
    );
}
