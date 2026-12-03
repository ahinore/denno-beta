//! Task 3984: Prometheus `/metrics` exposition syntax, monotonic counters and
//! label-cardinality invariants.
//!
//! The operational surface is the `/metrics` endpoint rendered by
//! `denno_server::metrics::render`. This file pins, in-process and CPU-only
//! (`tower::oneshot`, dummy tokenizer + `ScriptModel`, no sockets, no model
//! files):
//!
//! 1. **Startup scrape** (before any inference): HTTP 200, `text/plain;
//!    version=0.0.4`, a strictly valid text exposition: `# HELP` before
//!    `# TYPE`, known types, metric/label names matching
//!    `[a-zA-Z_:][a-zA-Z0-9_:]*`, quoted label values, finite sample values
//!    (no `NaN` / `Inf`), no duplicate series, single trailing newline and no
//!    carriage returns. Counters read 0 before work happens.
//! 2. **After a successful non-streaming inference** request and a successful
//!    streaming request: every counter series is non-decreasing, the completed
//!    counter advances, and prompt/completion token counters reflect the work.
//! 3. **After 4xx error requests**: counters stay non-decreasing, the
//!    `(endpoint, status)` HTTP counter advances, and completed work does not.
//! 4. **No unbounded user-supplied strings** (prompt / path / request model
//!    canaries) leak into any label value.
//! 5. **Histogram buckets** are monotonically non-decreasing and the `+Inf`
//!    bucket equals `_count`; `_sum` is finite.
//!
//! The counters are process-global, so the whole sequence runs in one test
//! (this test binary contains no other stateful test) and scrapes are compared
//! by delta.

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, ScriptModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const MESSAGES: &str = "/v1/messages";

/// Unique canaries that must never appear in the exposition body.
const CANARY_PROMPT: &str = "CANARY_PROMPT_3984_zq";
const CANARY_MODEL: &str = "CANARY_MODEL_3984_zq";
const CANARY_PATH: &str = "canary-path-3984-zq";

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

fn app() -> Router {
    // t5, t6 then EOS(12): two generated tokens per request.
    let script = vec![5, 6, 12];
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, 0)),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    );
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

async fn get(app: &Router, uri: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn scrape(app: &Router) -> String {
    let req = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "/metrics did not return 200");
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        ctype.starts_with("text/plain; version=0.0.4"),
        "/metrics content-type is not Prometheus text 0.0.4: {ctype:?}"
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).to_string()
}

/// POST a raw body string (so malformed JSON can be exercised).
async fn post_raw(app: &Router, uri: &str, raw: &str) -> StatusCode {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(raw.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    // Drain the body so the middleware finishes and records the request.
    let _ = resp.into_body().collect().await.unwrap().to_bytes();
    status
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> StatusCode {
    post_raw(app, uri, &body.to_string()).await
}

// ---------------------------------------------------------------------------
// strict exposition parser / validator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    /// Full series text: `name` or `name{label="v",...}`.
    series: String,
    value: f64,
}

fn valid_metric_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

fn valid_label_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Split the series part (`name{...}`) into name + label pairs.
fn parse_series(series: &str) -> (String, Vec<(String, String)>) {
    match series.split_once('{') {
        None => {
            assert!(valid_metric_name(series), "invalid metric name: {series}");
            (series.to_string(), Vec::new())
        }
        Some((name, rest)) => {
            assert!(valid_metric_name(name), "invalid metric name: {name}");
            assert!(
                rest.ends_with('}'),
                "label block does not close with '}}': {series}"
            );
            let inner = &rest[..rest.len() - 1];
            let mut labels = Vec::new();
            let mut chars = inner.chars().peekable();
            loop {
                // label name up to '='
                let mut key = String::new();
                while let Some(&c) = chars.peek() {
                    if c == '=' {
                        break;
                    }
                    key.push(c);
                    chars.next();
                }
                assert!(!key.is_empty(), "empty label name in {series}");
                assert!(valid_label_name(&key), "invalid label name: {key}");
                assert_eq!(chars.next(), Some('='), "missing '=' after {key}");
                assert_eq!(chars.next(), Some('"'), "label value not quoted: {key}");
                let mut val = String::new();
                loop {
                    match chars.next() {
                        Some('\\') => match chars.next() {
                            Some('\\') => val.push('\\'),
                            Some('"') => val.push('"'),
                            Some('n') => val.push('\n'),
                            other => panic!("bad escape {:?} in {series}", other),
                        },
                        Some('"') => break,
                        Some(c) => {
                            assert!(
                                !c.is_control(),
                                "raw control char in label value of {series}"
                            );
                            val.push(c);
                        }
                        None => panic!("unterminated label value in {series}"),
                    }
                }
                labels.push((key, val));
                match chars.next() {
                    Some(',') => continue,
                    None => break,
                    Some(c) => panic!("unexpected {c:?} in label block of {series}"),
                }
            }
            (name.to_string(), labels)
        }
    }
}

/// Validate the whole body as text exposition 0.0.4 and return samples.
fn parse_exposition(body: &str) -> Vec<Sample> {
    assert!(body.ends_with('\n'), "body must end with a newline");
    assert!(!body.ends_with("\n\n"), "body must not end with a blank line");
    assert!(!body.contains('\r'), "body must not contain carriage returns");

    let mut helps = std::collections::BTreeSet::new();
    let mut types = std::collections::BTreeMap::<String, String>::new();
    let mut series_seen = std::collections::BTreeSet::new();
    let mut samples = Vec::new();

    for line in body.lines() {
        assert!(!line.is_empty(), "unexpected empty line in exposition");
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let name = rest.split_once(' ').map(|(n, _)| n).unwrap_or(rest);
            assert!(valid_metric_name(name), "invalid HELP name: {name}");
            assert!(helps.insert(name.to_string()), "duplicate HELP for {name}");
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, ty) = rest.split_once(' ').expect("TYPE line must have a type");
            assert!(valid_metric_name(name), "invalid TYPE name: {name}");
            assert!(
                matches!(ty, "counter" | "gauge" | "histogram" | "summary" | "untyped"),
                "unknown metric type {ty} for {name}"
            );
            assert!(helps.contains(name), "TYPE {name} has no preceding HELP");
            assert!(
                types.insert(name.to_string(), ty.to_string()).is_none(),
                "duplicate TYPE for {name}"
            );
            continue;
        }
        assert!(
            !line.starts_with('#'),
            "unexpected comment line in exposition: {line}"
        );

        let (series, value) = line
            .split_once(' ')
            .unwrap_or_else(|| panic!("sample line without a value: {line}"));
        assert!(
            series_seen.insert(series.to_string()),
            "duplicate series in one scrape: {series}"
        );
        let (name, _labels) = parse_series(series);
        let value: f64 = value
            .parse()
            .unwrap_or_else(|_| panic!("non-numeric sample value: {line}"));
        assert!(
            value.is_finite(),
            "non-finite sample value (NaN/Inf): {line}"
        );
        assert!(value >= 0.0, "negative sample value: {line}");
        samples.push(Sample {
            name,
            series: series.to_string(),
            value,
        });
    }
    samples
}

/// Base metric name for histogram component series.
fn histogram_base(name: &str) -> Option<&str> {
    for suffix in ["_bucket", "_sum", "_count"] {
        if let Some(base) = name.strip_suffix(suffix) {
            return Some(base);
        }
    }
    None
}

fn value_of(samples: &[Sample], name: &str, label_substr: &str) -> f64 {
    samples
        .iter()
        .filter(|s| s.name == name)
        .find(|s| label_substr.is_empty() || s.series.contains(label_substr))
        .map(|s| s.value)
        .unwrap_or(0.0)
}

/// Assert every counter (and histogram bucket/sum/count) series is
/// non-decreasing between two scrapes. Gauges are allowed to move either way.
fn assert_counters_non_decreasing(before: &[Sample], after: &[Sample], stage: &str) {
    for a in after {
        let is_counter = histogram_base(&a.name).is_some()
            || a.name.ends_with("_total")
            || a.name == "denno_requests_completed_total";
        if !is_counter {
            continue;
        }
        if let Some(b) = before.iter().find(|b| b.series == a.series) {
            assert!(
                a.value >= b.value,
                "{stage}: counter decreased for {} ({} -> {})",
                a.series,
                b.value,
                a.value
            );
        }
    }
}

fn assert_histograms_well_formed(samples: &[Sample], types: &[(String, String)]) {
    for (name, ty) in types {
        if ty != "histogram" {
            continue;
        }
        let mut buckets: Vec<(f64, f64)> = samples
            .iter()
            .filter(|s| s.name == format!("{name}_bucket"))
            .map(|s| {
                let le = s
                    .series
                    .split("le=\"")
                    .nth(1)
                    .and_then(|r| r.split('"').next())
                    .expect("bucket without le label");
                let le = if le == "+Inf" {
                    f64::INFINITY
                } else {
                    le.parse::<f64>().expect("non-numeric le")
                };
                (le, s.value)
            })
            .collect();
        assert!(!buckets.is_empty(), "histogram {name} has no buckets");
        buckets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for w in buckets.windows(2) {
            assert!(
                w[0].1 <= w[1].1,
                "histogram {name} buckets not cumulative: {:?} -> {:?}",
                w[0],
                w[1]
            );
        }
        let count = value_of(samples, &format!("{name}_count"), "");
        let inf = buckets
            .iter()
            .find(|(le, _)| le.is_infinite())
            .map(|(_, v)| *v)
            .expect("histogram missing +Inf bucket");
        assert_eq!(inf, count, "histogram {name}: +Inf bucket != _count");
        let sum = value_of(samples, &format!("{name}_sum"), "");
        assert!(sum.is_finite(), "histogram {name}: _sum is not finite");
    }
}

/// TYPE declarations as (name, type) pairs, recovered from the body.
fn types_of(body: &str) -> Vec<(String, String)> {
    body.lines()
        .filter_map(|l| l.strip_prefix("# TYPE "))
        .map(|rest| {
            let (n, t) = rest.split_once(' ').unwrap();
            (n.to_string(), t.to_string())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// the contract
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_exposition_syntax_and_counter_invariants() {
    let app = app();

    // ---- 1. startup, before any inference ---------------------------------
    let startup_body = scrape(&app).await;
    let startup = parse_exposition(&startup_body);
    assert_histograms_well_formed(&startup, &types_of(&startup_body));
    assert_eq!(
        value_of(&startup, "denno_requests_completed_total", ""),
        0.0,
        "completed counter must be 0 before any inference"
    );
    assert_eq!(
        value_of(&startup, "denno_prompt_tokens_total", ""),
        0.0,
        "prompt token counter must be 0 before any inference"
    );
    assert_eq!(
        value_of(&startup, "denno_completion_tokens_total", ""),
        0.0,
        "completion token counter must be 0 before any inference"
    );
    // The content type is pinned by the handler; sanity-check the body shape.
    assert!(startup_body.contains("# TYPE denno_http_requests_total counter"));

    // ---- 2a. successful non-streaming inference ---------------------------
    let body = json!({
        "model": MODEL,
        "max_tokens": 2,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let status = post_json(&app, MESSAGES, &body).await;
    assert_eq!(status, StatusCode::OK, "non-streaming inference failed");

    let after_nonstream_body = scrape(&app).await;
    let after_nonstream = parse_exposition(&after_nonstream_body);
    assert_histograms_well_formed(&after_nonstream, &types_of(&after_nonstream_body));
    assert_counters_non_decreasing(&startup, &after_nonstream, "after non-stream");

    let completed_1 = value_of(&after_nonstream, "denno_requests_completed_total", "");
    assert!(
        completed_1 >= 1.0,
        "completed counter did not advance after inference: {completed_1}"
    );
    assert!(
        value_of(&after_nonstream, "denno_prompt_tokens_total", "") > 0.0,
        "prompt tokens were not counted"
    );
    assert!(
        value_of(&after_nonstream, "denno_completion_tokens_total", "") > 0.0,
        "completion tokens were not counted"
    );

    // ---- 2b. successful streaming inference -------------------------------
    let stream_body = json!({
        "model": MODEL,
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": true,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let status = post_json(&app, MESSAGES, &stream_body).await;
    assert_eq!(status, StatusCode::OK, "streaming inference failed");

    let after_stream_body = scrape(&app).await;
    let after_stream = parse_exposition(&after_stream_body);
    assert_histograms_well_formed(&after_stream, &types_of(&after_stream_body));
    assert_counters_non_decreasing(&after_nonstream, &after_stream, "after stream");

    let completed_2 = value_of(&after_stream, "denno_requests_completed_total", "");
    assert!(
        completed_2 > completed_1,
        "completed counter did not advance after streaming: {completed_1} -> {completed_2}"
    );

    // ---- 3. 4xx error requests -------------------------------------------
    let bad_400 = post_raw(&app, MESSAGES, "{ this is not json").await;
    assert_eq!(bad_400, StatusCode::BAD_REQUEST, "malformed JSON was not 400");

    let after_error_body = scrape(&app).await;
    let after_error = parse_exposition(&after_error_body);
    assert_counters_non_decreasing(&after_stream, &after_error, "after 4xx");

    // The completed counter must not move on a rejected request.
    assert_eq!(
        value_of(&after_error, "denno_requests_completed_total", ""),
        completed_2,
        "a 4xx request must not count as completed work"
    );
    // The (endpoint, status) HTTP counter advanced for the 400.
    let http_400_before = value_of(
        &after_stream,
        "denno_http_requests_total",
        "endpoint=\"/v1/messages\",status=\"400\"",
    );
    let http_400_after = value_of(
        &after_error,
        "denno_http_requests_total",
        "endpoint=\"/v1/messages\",status=\"400\"",
    );
    assert_eq!(
        http_400_after - http_400_before,
        1.0,
        "the 400 HTTP counter did not advance exactly once"
    );

    // ---- 4. no user-supplied string leaks into a label -------------------
    let canary_body = json!({
        "model": CANARY_MODEL,
        "max_tokens": 1,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": CANARY_PROMPT}],
    });
    let _ = post_json(&app, MESSAGES, &canary_body).await;
    let (status, _) = get(&app, &format!("/{CANARY_PATH}")).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "unknown path was not 404");

    let canary_scrape_body = scrape(&app).await;
    let canary_scrape = parse_exposition(&canary_scrape_body);
    assert_counters_non_decreasing(&after_error, &canary_scrape, "after canary");
    for canary in [CANARY_PROMPT, CANARY_MODEL, CANARY_PATH] {
        assert!(
            !canary_scrape_body.contains(canary),
            "user-supplied canary leaked into /metrics: {canary}"
        );
    }
    // The unknown path was folded into the bounded `other` endpoint label.
    assert!(
        canary_scrape_body.contains("endpoint=\"other\""),
        "unknown path was not normalized to the `other` endpoint"
    );

    // ---- 5. histograms after real observations ---------------------------
    // TTFT is observed for the completed requests; assert its bucket sum is
    // sane and the +Inf bucket still equals _count.
    assert_histograms_well_formed(&canary_scrape, &types_of(&canary_scrape_body));
    let ttft_count = value_of(&canary_scrape, "denno_ttft_seconds_count", "");
    assert!(
        ttft_count >= 2.0,
        "TTFT histogram did not observe completed requests: {ttft_count}"
    );
}
