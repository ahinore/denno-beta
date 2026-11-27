//! Task 2256: `/metrics` のラベル基数が敵対的入力で増えないことの監査。
//!
//! 対象 (`crates/denno-server/src/metrics.rs` と `lib.rs` の `log_requests` /
//! `metrics_endpoint` を読んで確認した契約):
//!
//! - HTTP カウンタの `endpoint` は [`denno_server::metrics::normalize_endpoint`]
//!   が既知のルート名 (13 個) か `other` に丸める。クエリ・パス変数・モデル ID は
//!   ラベルに入らない。
//! - したがって、任意の 404 パス / 不正なモデル ID / 任意メソッドを何百件送っても
//!   `denno_http_requests_total` の系列は (既知 endpoint × 観測 status) を超えない。
//!   1 種類の入力につき増える系列は endpoint ごとに status 1 つぶんだけ。
//! - 出力は Prometheus text format 0.0.4 のまま (名前・値・エスケープ・重複系列)。
//! - スクレイプは計器をリセットしない (カウンタは単調、系列集合は縮まない)。
//! - 並行スクレイプと書き込みが重なっても 200 と妥当な本文を返す。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化し、期待値は絶対値ではなく差分で見る。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::metrics;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// `normalize_endpoint` が返し得る endpoint ラベル値 (13 既知 + `other`)。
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

/// 1 endpoint あたりに現実にあり得る status の上限 (絶対基数の天井)。
const MAX_STATUSES_PER_ENDPOINT: usize = 16;

/// ボディ上限 (byte)。このファイルでは上限超過を使わないので小さめでよい。
const BODY_LIMIT: usize = 4096;

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

struct Resp {
    status: StatusCode,
    content_type: Option<String>,
    body: String,
}

async fn send(app: &Router, method: &str, uri: &str, body: Option<String>) -> Resp {
    let payload = match body {
        Some(text) => Body::from(text),
        None => Body::empty(),
    };
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(payload)
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, None).await
}

/// 基準の系列集合。スクレイプ自身の `/metrics` 200 は応答後に記録されるため、
/// 1 回目には現れない。2 回目を基準にして「入力による増加」だけを見る。
async fn baseline(app: &Router) -> BTreeSet<(String, String)> {
    let _ = scrape(app).await;
    http_series(&scrape(app).await)
}

async fn scrape(app: &Router) -> Doc {
    let r = get(app, "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    assert_eq!(
        r.content_type.as_deref(),
        Some("text/plain; version=0.0.4; charset=utf-8"),
        "Content-Type が Prometheus text format と違う"
    );
    parse_doc(&r.body)
}

// ---------------------------------------------------------------------------
// format 0.0.4 のパーサ (文法違反は panic)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    labels: Vec<(String, String)>,
    label_text: String,
    value: f64,
}

struct Doc {
    types: BTreeMap<String, String>,
    samples: Vec<Sample>,
}

fn valid_metric_name(name: &str) -> bool {
    let mut it = name.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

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
                Some('\n') | Some('\r') => {
                    return Err(format!("ラベル {name} の値に生の改行がある"))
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
    let (series, value_text) = line
        .split_once(' ')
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
        labels,
        label_text,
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
                valid_metric_name(name),
                "{idx} 行目: HELP の名前が不正: {name}"
            );
            assert!(!help.is_empty(), "{idx} 行目: HELP の説明が空");
            assert!(
                helps.insert(name.to_string()),
                "{idx} 行目: HELP {name} が重複"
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
                valid_metric_name(name),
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
                "{idx} 行目: TYPE {name} が重複"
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
        let key = format!("{}{{{}}}", sample.name, sample.label_text);
        assert!(
            seen_series.insert(key.clone()),
            "{idx} 行目: 系列が重複している: {key}"
        );
        samples.push(sample);
        idx += 1;
    }

    Doc { types, samples }
}

// ---------------------------------------------------------------------------
// 基数の検査ヘルパ
// ---------------------------------------------------------------------------

/// `denno_http_requests_total` の `(endpoint, status)` 集合。
///
/// 未知の endpoint 値・3 桁でない status は即 panic (基数の漏れ)。
fn http_series(doc: &Doc) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    for s in &doc.samples {
        if s.name != "denno_http_requests_total" {
            continue;
        }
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
        out.insert((endpoint.to_string(), status.to_string()));
    }
    out
}

/// スクレイプ全体の絶対上限 (endpoint 数 × status 数の天井)。
fn assert_absolute_bound(doc: &Doc, series: &BTreeSet<(String, String)>) {
    let cap = ALLOWED_ENDPOINTS.len() * MAX_STATUSES_PER_ENDPOINT;
    assert!(
        series.len() <= cap,
        "HTTP 系列が絶対上限 {cap} を超えた: {}",
        series.len()
    );
    // 1 endpoint あたりの status 数も天井以下。
    let mut per_endpoint: BTreeMap<&str, usize> = BTreeMap::new();
    for (ep, _) in series {
        *per_endpoint.entry(ep.as_str()).or_insert(0) += 1;
    }
    for (ep, n) in per_endpoint {
        assert!(
            n <= MAX_STATUSES_PER_ENDPOINT,
            "endpoint {ep:?} の status が {n} 種 (上限 {MAX_STATUSES_PER_ENDPOINT})"
        );
    }
    // モデルラベルは設定値 1 つだけ。
    for s in &doc.samples {
        if s.name != "denno_model_info" {
            continue;
        }
        let models: Vec<&str> = s
            .labels
            .iter()
            .filter(|(k, _)| k == "model")
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(models, vec!["denno-test"], "model ラベルが設定値以外");
    }
}

/// カウンタ系列の `name{labels} -> value` (単調性の比較用)。
fn counter_values(doc: &Doc) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for s in &doc.samples {
        let family = family_of(&s.name, &doc.types);
        if doc.types.get(family).map(String::as_str) == Some("counter") {
            out.insert(format!("{}{{{}}}", s.name, s.label_text), s.value);
        }
    }
    out
}

fn new_series<'a>(
    before: &BTreeSet<(String, String)>,
    after: &'a BTreeSet<(String, String)>,
) -> Vec<&'a (String, String)> {
    after.iter().filter(|k| !before.contains(*k)).collect()
}

// ---------------------------------------------------------------------------
// 1. 任意の未知パス (404) は基数を増やさない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_paths_do_not_grow_label_cardinality() {
    let _g = SERIAL.lock().await;
    let app = app();
    let before = baseline(&app).await;

    // 400 件のユニークなパス (深さ・セグメント数・末尾をばらす)。
    for i in 0..400u32 {
        let uri = match i % 4 {
            0 => format!("/probe2256/{i}"),
            1 => format!("/v1/unknown{i}/segment/{i}"),
            2 => format!("/probe2256/{i}/a/b/c"),
            _ => format!("/{}x{}", "deep/", i),
        };
        // 正規化が `other` に落ちることを直接確かめる。
        assert_eq!(
            metrics::normalize_endpoint(&uri),
            "other",
            "未知パスが other に丸まらない: {uri}"
        );
        let r = get(&app, &uri).await;
        assert_eq!(
            r.status,
            StatusCode::NOT_FOUND,
            "未知パスが 404 でない: {uri}"
        );
    }

    let after_doc = scrape(&app).await;
    let after = http_series(&after_doc);
    assert_absolute_bound(&after_doc, &after);

    let added = new_series(&before, &after);
    assert!(
        added.len() <= 1,
        "未知パス 400 件で系列が {} 個増えた: {:?}",
        added.len(),
        added
    );
    for (ep, _) in &added {
        assert_eq!(ep, "other", "未知パスの系列が other 以外になった: {ep:?}");
    }
    assert!(
        after.contains(&("other".to_string(), "404".to_string())),
        "other/404 の系列が無い"
    );
}

// ---------------------------------------------------------------------------
// 2. 不正なモデル ID は基数を増やさない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_model_ids_do_not_grow_label_cardinality() {
    let _g = SERIAL.lock().await;
    let app = app();
    let before = baseline(&app).await;

    for i in 0..200u32 {
        let model = format!("ghost-model-2256-{i}");
        // 生成 API のボディ内 model (未知 → 4xx)。
        let body = format!(
            concat!(
                r#"{{"model":"{}","max_tokens":1,"temperature":0.0,"stream":false,"#,
                r#""messages":[{{"role":"user","content":"t0"}}]}}"#
            ),
            model
        );
        let r = send(&app, "POST", "/v1/messages", Some(body)).await;
        assert!(
            r.status.is_client_error(),
            "未知モデルの生成要求が 4xx でない: {} ({})",
            r.status,
            model
        );
        // モデル一覧のパス変数 (未知 → 404)。
        let r = get(&app, &format!("/v1/models/{model}")).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "未知モデルが 404 でない");
    }

    let after_doc = scrape(&app).await;
    let after = http_series(&after_doc);
    assert_absolute_bound(&after_doc, &after);

    let added = new_series(&before, &after);
    assert!(
        added.len() <= 2,
        "不正モデル 200 件で系列が {} 個増えた: {:?}",
        added.len(),
        added
    );
    for (ep, _) in &added {
        assert!(
            ep == "/v1/messages" || ep == "other",
            "不正モデル ID が endpoint ラベルに漏れた: {ep:?}"
        );
    }
    // モデル ID の文字列が本文のどこにも出ない (ラベル汚染なし)。
    for s in &after_doc.samples {
        for (k, v) in &s.labels {
            assert!(
                !v.contains("ghost-model-2256"),
                "モデル ID がラベル {k} に漏れている: {v:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 任意メソッド (405/404) は基数を増やさない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn arbitrary_methods_do_not_grow_label_cardinality() {
    let _g = SERIAL.lock().await;
    let app = app();
    let before = baseline(&app).await;

    let methods = [
        "GET",
        "POST",
        "PUT",
        "DELETE",
        "PATCH",
        "OPTIONS",
        "HEAD",
        "TRACE",
        "PURGE2256",
        "FROBNICATE",
    ];
    let paths = [
        "/v1/messages",
        "/v1/models",
        "/health",
        "/api/tags",
        "/unknown-method-probe-2256",
    ];
    for m in methods {
        for p in paths {
            let r = send(&app, m, p, None).await;
            // どのメソッドでも 2xx/4xx の範囲で、5xx に落ちない。
            assert!(!r.status.is_server_error(), "{m} {p} が 5xx: {}", r.status);
        }
    }

    let after_doc = scrape(&app).await;
    let after = http_series(&after_doc);
    assert_absolute_bound(&after_doc, &after);

    let added = new_series(&before, &after);
    // 既知 endpoint ごとに status 1 種まで + other。
    assert!(
        added.len() <= ALLOWED_ENDPOINTS.len(),
        "任意メソッドで系列が {} 個増えた (endpoint 数 {} を超える): {:?}",
        added.len(),
        ALLOWED_ENDPOINTS.len(),
        added
    );
    for (ep, _) in &added {
        assert!(
            ALLOWED_ENDPOINTS.contains(&ep.as_str()),
            "任意メソッドが endpoint ラベルに漏れた: {ep:?}"
        );
    }
    // 405 分岐が実際に発火した証拠 (既知ルートへの未対応メソッド)。
    assert!(
        after.iter().any(|(_, status)| status == "405"),
        "未対応メソッドの 405 系列が無い (分岐が発火していない)"
    );
}

// ---------------------------------------------------------------------------
// 4. スクレイプは計器をリセットしない / 並行スクレイプでも妥当な本文
// ---------------------------------------------------------------------------

#[tokio::test]
async fn concurrent_scrapes_are_valid_and_do_not_reset() {
    let _g = SERIAL.lock().await;
    let app = app();

    // 書き込み (未知パス 120 件) とスクレイプ 6 本を並行に走らせる。
    let writer = {
        let app = app.clone();
        tokio::spawn(async move {
            for i in 0..120u32 {
                let r = get(&app, &format!("/concurrent2256/{i}")).await;
                assert_eq!(r.status, StatusCode::NOT_FOUND);
            }
        })
    };
    let scrapers: Vec<_> = (0..6)
        .map(|_| {
            let app = app.clone();
            tokio::spawn(async move {
                let mut counts = Vec::new();
                for _ in 0..4 {
                    let doc = scrape(&app).await;
                    let series = http_series(&doc);
                    assert_absolute_bound(&doc, &series);
                    counts.push(series.len());
                }
                counts
            })
        })
        .collect();
    writer.await.unwrap();
    for h in scrapers {
        let counts = h.await.unwrap();
        assert!(
            counts.windows(2).all(|w| w[0] <= w[1]),
            "並行スクレイプで系列数が減った: {counts:?}"
        );
    }

    // リセット安全性: 連続スクレイプでカウンタは単調、系列集合は縮まない。
    let first = scrape(&app).await;
    let second = scrape(&app).await;
    let first_http = http_series(&first);
    let second_http = http_series(&second);
    assert!(
        first_http.is_subset(&second_http),
        "2 回目のスクレイプで HTTP 系列が消えた"
    );
    let first_counters = counter_values(&first);
    let second_counters = counter_values(&second);
    for (k, v1) in &first_counters {
        let v2 = second_counters
            .get(k)
            .unwrap_or_else(|| panic!("2 回目のスクレイプでカウンタ {k} が消えた"));
        assert!(
            *v2 >= *v1,
            "スクレイプでカウンタ {k} がリセットされた: {v1} -> {v2}"
        );
    }
    assert_absolute_bound(&second, &second_http);
}
