//! Task 1691: `/metrics` のプロトコル横断 (OpenAI / Anthropic / Ollama)
//! リクエスト・エラーカウンタのパリティ監査。
//!
//! 対象 (`crates/denno-server/src/metrics.rs` と `lib.rs` の
//! `log_requests` / `rate_limit_middleware` を読んで確認した契約):
//!
//! - `denno_http_requests_total{endpoint,status}` は 1 リクエストにつき
//!   ちょうど 1 増える。endpoint は正規化済みの既知ルート名。
//! - 200 / 400 / 401 / 413 / 429 / 503 のどの終端でも同じように数える
//!   (成功だけでなく、ボディ上限・認証・レート制限・drain の拒否も含む)。
//! - エラー終端は完走カウンタ (`denno_requests_completed_total` /
//!   `denno_prompt_tokens_total` / `denno_completion_tokens_total`) を動かさない。
//! - 200 の完走は上記の完走カウンタと TTFT / TPOT ヒストグラムを 1 本ぶん増やす。
//! - ヒストグラムのバケットは有限の整数で累積し、`+Inf` は `_count` と一致する。
//! - 本文は Prometheus text exposition format 0.0.4 として厳密に妥当
//!   (HELP/TYPE の対応、重複系列なし、指数表記・NaN・Inf なし)。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化し、期待値は絶対値ではなく開始時点からの差分で見る。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::metrics::{self, CompletionSample};
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// ボディ上限テストで使う上限 (byte)。封筒にこの値が載る。
const BODY_LIMIT: usize = 4096;

/// このテストが監査するステータス。
const STATUSES: [u16; 6] = [200, 400, 401, 413, 429, 503];

/// ラベル名の許可集合 (`metrics.rs` が出し得るものだけ)。
const ALLOWED_LABELS: &[&str] = &["model", "reason", "endpoint", "status", "le"];

// ---------------------------------------------------------------------------
// プロトコル定義
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

const PROTOCOLS: [Proto; 3] = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];

impl Proto {
    fn uri(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    /// 各経路の最小の有効リクエスト (ダミーモデルで完走する設定)。
    fn valid_body(self) -> Value {
        match self {
            Proto::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0},
            }),
        }
    }

    /// ボディ上限を超える、構文としては有効なリクエスト。
    fn oversized_body(self) -> Vec<u8> {
        let pad = "a".repeat(BODY_LIMIT * 2);
        let body = match self {
            Proto::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": 2,
                "messages": [{"role": "user", "content": "t0"}],
                "zz_pad_1691": pad,
            }),
            Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": 2,
                "messages": [{"role": "user", "content": "t0"}],
                "zz_pad_1691": pad,
            }),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "zz_pad_1691": pad,
            }),
        };
        serde_json::to_vec(&body).unwrap()
    }
}

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

/// env に依存しないルーター (レート制限とボディ上限を明示)。
fn app_with(state: Arc<AppState>, limiter: RateLimiter) -> Router {
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        limiter,
        BODY_LIMIT,
    )
}

async fn send(
    app: &Router,
    uri: &str,
    headers_in: &[(&str, &str)],
    body: Vec<u8>,
) -> (StatusCode, String) {
    let mut b = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    for (k, v) in headers_in {
        b = b.header(*k, *v);
    }
    let req = b.body(Body::from(body)).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn post_json(app: &Router, uri: &str, body: &[u8]) -> StatusCode {
    send(app, uri, &[], body.to_vec()).await.0
}

async fn get_metrics(app: &Router) -> String {
    let req = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "/metrics が 200 でない");
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert_eq!(
        ct, "text/plain; version=0.0.4; charset=utf-8",
        "/metrics の Content-Type が違う"
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).to_string()
}

async fn scrape(app: &Router) -> Doc {
    parse_doc(&get_metrics(app).await)
}

// ---------------------------------------------------------------------------
// exposition format 0.0.4 の厳密な検証器
// ---------------------------------------------------------------------------

/// メトリクス名: `[a-zA-Z_:][a-zA-Z0-9_:]*`
fn valid_metric_name(name: &str) -> bool {
    let mut it = name.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

/// サンプル値の書式: `-`? 10 進数のみ (指数表記・`+`・空白を許さない)。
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

/// ラベル集合 `k="v",k2="v2"` を読み、値をアンエスケープして返す。
/// 許されるエスケープは `\\` / `\"` / `\n` のみ (format 0.0.4)。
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

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    labels: Vec<(String, String)>,
    label_text: String,
    value: f64,
    value_text: String,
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
    if value_text.contains('e') || value_text.contains('E') {
        return Err(format!("値が指数表記: {value_text:?}"));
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
        value_text: value_text.to_string(),
    })
}

/// 本文全体を format 0.0.4 として検証した結果 (系列キー -> 値)。
struct Doc {
    samples: BTreeMap<String, f64>,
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

/// 本文全体を検証する。文法違反・非有限値・重複系列は panic。
fn parse_doc(body: &str) -> Doc {
    assert!(body.ends_with('\n'), "本文が改行で終わっていない");
    assert!(!body.contains('\r'), "CR が混ざっている");
    assert!(!body.contains("\n\n"), "空行 (二重改行) が混ざっている");

    let mut helps: BTreeMap<String, String> = BTreeMap::new();
    let mut types: BTreeMap<String, String> = BTreeMap::new();
    let mut samples: BTreeMap<String, f64> = BTreeMap::new();
    let mut all: Vec<Sample> = Vec::new();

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
            assert!(
                helps.insert(name.to_string(), help.to_string()).is_none(),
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
            assert!(valid_metric_name(name), "{idx} 行目: TYPE の名前が不正: {name}");
            assert!(
                matches!(ty, "counter" | "gauge" | "histogram" | "summary" | "untyped"),
                "{idx} 行目: 未知の型 {ty}"
            );
            assert!(
                types.insert(name.to_string(), ty.to_string()).is_none(),
                "{idx} 行目: TYPE {name} が重複"
            );
            assert!(
                helps.contains_key(name),
                "{idx} 行目: TYPE {name} に対応する HELP が無い"
            );
            idx += 1;
            continue;
        }
        assert!(!line.starts_with('#'), "{idx} 行目: 未知のコメント行: {line}");

        let s = parse_sample(line)
            .unwrap_or_else(|e| panic!("{idx} 行目: サンプルが不正 ({e}): {line}"));
        for (k, _) in &s.labels {
            assert!(
                ALLOWED_LABELS.contains(&k.as_str()),
                "{idx} 行目: 未知のラベル {k:?}"
            );
        }
        let family = family_of(&s.name, &types).to_string();
        assert!(
            types.contains_key(&family),
            "{idx} 行目: {family} の TYPE がサンプルより後ろ / 欠落: {line}"
        );
        assert!(
            helps.contains_key(&family),
            "{idx} 行目: {family} の HELP が無い: {line}"
        );
        let key = format!("{}{{{}}}", s.name, s.label_text);
        assert!(
            samples.insert(key.clone(), s.value).is_none(),
            "{idx} 行目: 系列が重複している: {key}"
        );
        all.push(s);
        idx += 1;
    }

    // HELP と TYPE は同じファミリ集合 (片方だけの宣言を残さない)。
    assert_eq!(
        helps.keys().collect::<BTreeSet<_>>(),
        types.keys().collect::<BTreeSet<_>>(),
        "HELP と TYPE のファミリ集合が不一致"
    );

    // TYPE を宣言したファミリはサンプルを持つ (空の http ファミリだけ例外)。
    let with_samples: BTreeSet<String> = all
        .iter()
        .map(|s| family_of(&s.name, &types).to_string())
        .collect();
    for name in types.keys() {
        if name == "denno_http_requests_total" {
            continue;
        }
        assert!(
            with_samples.contains(name),
            "TYPE {name} はあるがサンプルが 1 行も無い"
        );
    }

    // ヒストグラム: 3 種の系列、有限の整数バケット、累積、+Inf == _count。
    for (name, ty) in &types {
        if ty != "histogram" {
            continue;
        }
        let mut suffixes: BTreeSet<String> = BTreeSet::new();
        for s in &all {
            if let Some(rest) = s.name.strip_prefix(name.as_str()) {
                suffixes.insert(rest.to_string());
            }
        }
        assert_eq!(
            suffixes,
            BTreeSet::from([
                "_bucket".to_string(),
                "_sum".to_string(),
                "_count".to_string()
            ]),
            "{name} のヒストグラム系列が不正"
        );

        let mut buckets: Vec<(String, f64)> = Vec::new();
        for s in &all {
            if s.name == format!("{name}_bucket") {
                let le = s
                    .labels
                    .iter()
                    .find(|(k, _)| k == "le")
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| panic!("{name}_bucket に le が無い"));
                assert!(
                    s.value >= 0.0 && s.value == s.value.trunc(),
                    "{name}_bucket の値が非負整数でない: {}",
                    s.value_text
                );
                buckets.push((le, s.value));
            }
        }
        assert!(!buckets.is_empty(), "{name}_bucket が無い");
        assert_eq!(
            buckets.last().map(|(le, _)| le.as_str()),
            Some("+Inf"),
            "{name} の最後が +Inf でない"
        );
        let mut prev_le = f64::NEG_INFINITY;
        let mut prev = 0.0;
        for (i, (le, v)) in buckets.iter().enumerate() {
            assert!(*v >= prev, "{name} のバケットが累積でない (le={le})");
            prev = *v;
            if le == "+Inf" {
                assert_eq!(i, buckets.len() - 1, "{name} の +Inf が途中にある");
            } else {
                let lev: f64 = le
                    .parse()
                    .unwrap_or_else(|_| panic!("{name} の le が数値でない: {le:?}"));
                assert!(lev.is_finite(), "{name} の le が有限でない: {le:?}");
                assert!(lev > prev_le, "{name} の le が昇順でない: {le:?}");
                prev_le = lev;
            }
        }
        let count = sample_value(&samples, &format!("{name}_count"), "");
        let sum = sample_value(&samples, &format!("{name}_sum"), "");
        assert_eq!(prev, count, "{name} の +Inf と _count が不一致");
        assert!(sum.is_finite() && sum >= 0.0, "{name} の _sum が不正");
    }

    // ラベル無しのカウンタ / ゲージはすべて有限で非負。
    for (name, ty) in &types {
        if ty == "histogram" {
            continue;
        }
        if samples.contains_key(&format!("{name}{{}}")) {
            let v = sample_value(&samples, name, "");
            assert!(v.is_finite() && v >= 0.0, "{name} の値が不正: {v}");
        }
    }

    Doc { samples }
}

// ---------------------------------------------------------------------------
// 値の取り出し / 差分の検証
// ---------------------------------------------------------------------------

fn key(name: &str, labels: &str) -> String {
    if labels.is_empty() {
        format!("{name}{{}}")
    } else {
        format!("{name}{{{labels}}}")
    }
}

fn sample_value(samples: &BTreeMap<String, f64>, name: &str, labels: &str) -> f64 {
    samples.get(&key(name, labels)).copied().unwrap_or(0.0)
}

fn value(doc: &Doc, name: &str, labels: &str) -> f64 {
    sample_value(&doc.samples, name, labels)
}

fn http_value(doc: &Doc, endpoint: &str, status: u16) -> f64 {
    value(
        doc,
        "denno_http_requests_total",
        &format!("endpoint=\"{endpoint}\",status=\"{status}\""),
    )
}

fn assert_http_delta(before: &Doc, after: &Doc, endpoint: &str, status: u16, expected: f64) {
    let got = http_value(after, endpoint, status) - http_value(before, endpoint, status);
    assert_eq!(
        got, expected,
        "{endpoint} / {status} のカウンタ差分が {expected} でない: {got}"
    );
}

/// 対象ステータスだけが 1 増え、他の 5 ステータスは動いていないことを確認する。
fn assert_status_parity(before: &Doc, after: &Doc, status: u16) {
    for p in PROTOCOLS {
        for st in STATUSES {
            let expected = if st == status { 1.0 } else { 0.0 };
            assert_http_delta(before, after, p.uri(), st, expected);
        }
    }
}

/// 完走系の計器が動いていないことを確認する (エラー終端のテスト用)。
fn assert_no_completion(before: &Doc, after: &Doc, label: &str) {
    for name in [
        "denno_requests_completed_total",
        "denno_prompt_tokens_total",
        "denno_completion_tokens_total",
        "denno_ttft_seconds_count",
        "denno_tpot_seconds_count",
    ] {
        let got = value(after, name, "") - value(before, name, "");
        assert_eq!(got, 0.0, "{label}: {name} が動いた: {got}");
    }
}

// ---------------------------------------------------------------------------
// 1. 200: 3 プロトコルとも 1 リクエスト = 1 カウント + 1 完走
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_200_counts_once_per_protocol_and_records_completion() {
    let _g = SERIAL.lock().await;
    let app = app_with(state(None), RateLimiter::disabled());

    let before = scrape(&app).await;
    for p in PROTOCOLS {
        let body = serde_json::to_vec(&p.valid_body()).unwrap();
        let (status, text) = send(&app, p.uri(), &[], body).await;
        assert_eq!(status, StatusCode::OK, "{:?}: {text}", p);
    }
    let after = scrape(&app).await;

    assert_status_parity(&before, &after, 200);

    // 3 本ぶんの完走が記録され、トークンも増える。
    assert_eq!(
        value(&after, "denno_requests_completed_total", "")
            - value(&before, "denno_requests_completed_total", ""),
        3.0,
        "completed_total が 3 増えていない"
    );
    assert!(
        value(&after, "denno_prompt_tokens_total", "")
            > value(&before, "denno_prompt_tokens_total", ""),
        "prompt_tokens が増えていない"
    );
    assert!(
        value(&after, "denno_completion_tokens_total", "")
            > value(&before, "denno_completion_tokens_total", ""),
        "completion_tokens が増えていない"
    );
    // TTFT はトークンを 1 個以上出した全リクエストで 1 回。
    assert_eq!(
        value(&after, "denno_ttft_seconds_count", "")
            - value(&before, "denno_ttft_seconds_count", ""),
        3.0,
        "ttft のサンプル数が 3 でない"
    );
    let tpot_delta = value(&after, "denno_tpot_seconds_count", "")
        - value(&before, "denno_tpot_seconds_count", "");
    assert!(
        (0.0..=3.0).contains(&tpot_delta),
        "tpot のサンプル数が 0..=3 の外: {tpot_delta}"
    );
}

// ---------------------------------------------------------------------------
// 2. 400: JSON 構文エラー
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_400_counts_once_per_protocol_without_completion() {
    let _g = SERIAL.lock().await;
    let app = app_with(state(None), RateLimiter::disabled());

    let before = scrape(&app).await;
    for p in PROTOCOLS {
        let status = post_json(&app, p.uri(), b"{not json").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{:?}", p);
    }
    let after = scrape(&app).await;

    assert_status_parity(&before, &after, 400);
    assert_no_completion(&before, &after, "400");
}

// ---------------------------------------------------------------------------
// 3. 401: 認証失敗
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_401_counts_once_per_protocol_without_completion() {
    let _g = SERIAL.lock().await;
    let api_key = format!("{}{}", "probe", "1691key");
    let app = app_with(state(Some(&api_key)), RateLimiter::disabled());

    let before = scrape(&app).await;
    for p in PROTOCOLS {
        let body = serde_json::to_vec(&p.valid_body()).unwrap();
        let (status, text) = send(&app, p.uri(), &[], body).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{:?}: {text}", p);
    }
    let after = scrape(&app).await;

    assert_status_parity(&before, &after, 401);
    assert_no_completion(&before, &after, "401");
    // キーは本文に漏れない。
    assert!(!get_metrics(&app).await.contains(&api_key), "API キーが漏れた");
}

// ---------------------------------------------------------------------------
// 4. 413: ボディ上限超過 (共通ミドルウェア)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_413_counts_once_per_protocol_without_completion() {
    let _g = SERIAL.lock().await;
    let app = app_with(state(None), RateLimiter::disabled());

    let before = scrape(&app).await;
    for p in PROTOCOLS {
        let status = post_json(&app, p.uri(), &p.oversized_body()).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{:?}", p);
    }
    let after = scrape(&app).await;

    assert_status_parity(&before, &after, 413);
    assert_no_completion(&before, &after, "413");
}

// ---------------------------------------------------------------------------
// 5. 429: レート制限 (バケットは全推論パスで共有)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_429_counts_once_per_protocol_and_rejection_counter() {
    let _g = SERIAL.lock().await;
    // rpm = 1 / burst = 1: 数 ms では回復しないので 2 本目以降は必ず 429。
    let limiter = RateLimiter::from_config(RateLimitConfig::new(1, Some(1)));
    let app = app_with(state(None), limiter);

    // 先に 1 本通してバケットを使い切る (この 1 本は基準値の前に完了する)。
    let openai = serde_json::to_vec(&Proto::OpenAi.valid_body()).unwrap();
    let (drain, text) = send(&app, Proto::OpenAi.uri(), &[], openai).await;
    assert_ne!(drain, StatusCode::TOO_MANY_REQUESTS, "{text}");

    let before = scrape(&app).await;
    let rl_before = value(
        &before,
        "denno_ratelimit_rejections_total",
        "reason=\"token_bucket\"",
    );

    for p in PROTOCOLS {
        let body = serde_json::to_vec(&p.valid_body()).unwrap();
        let (status, text) = send(&app, p.uri(), &[], body).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{:?}: {text}", p);
    }
    let after = scrape(&app).await;

    assert_status_parity(&before, &after, 429);
    assert_eq!(
        value(
            &after,
            "denno_ratelimit_rejections_total",
            "reason=\"token_bucket\""
        ) - rl_before,
        3.0,
        "token_bucket 拒否カウンタが 3 増えていない"
    );
    assert_no_completion(&before, &after, "429");
}

// ---------------------------------------------------------------------------
// 6. 503: drain 中の新規要求
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_503_counts_once_per_protocol_without_completion() {
    let _g = SERIAL.lock().await;
    let state = state(None);
    let app = app_with(state.clone(), RateLimiter::disabled());

    let before = scrape(&app).await;
    state.scheduler.lifecycle().begin_drain();

    for p in PROTOCOLS {
        let body = serde_json::to_vec(&p.valid_body()).unwrap();
        let (status, text) = send(&app, p.uri(), &[], body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{:?}: {text}", p);
    }
    let after = scrape(&app).await;

    assert_status_parity(&before, &after, 503);
    assert_no_completion(&before, &after, "503");
}

// ---------------------------------------------------------------------------
// 7. ヒストグラムの有限性 (範囲外サンプルも +Inf に落ちる)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn histogram_buckets_are_finite_cumulative_and_overflow_to_inf() {
    let _g = SERIAL.lock().await;
    let app = app_with(state(None), RateLimiter::disabled());
    let before = scrape(&app).await;

    // TTFT 4 本 (最後の 1 本は最大の有限バケット 60s を超える)、
    // TPOT 3 本 (最後の 1 本は最大の有限バケット 2s を超える)。
    let samples = [
        (0.001, Some(0.001)),
        (0.02, Some(0.3)),
        (5.0, Some(10.0)),
        (120.0, None),
    ];
    for (ttft, tpot) in samples {
        metrics::record_completion(&CompletionSample {
            input_tokens: 0,
            output_tokens: 1,
            cached_tokens: 0,
            ttft_secs: Some(ttft),
            tpot_secs: tpot,
        });
    }
    let after = scrape(&app).await;

    assert_eq!(
        value(&after, "denno_ttft_seconds_count", "")
            - value(&before, "denno_ttft_seconds_count", ""),
        4.0,
        "ttft のサンプル数が 4 でない"
    );
    assert_eq!(
        value(&after, "denno_tpot_seconds_count", "")
            - value(&before, "denno_tpot_seconds_count", ""),
        3.0,
        "tpot のサンプル数が 3 でない"
    );

    // 60s を超える TTFT は最後の有限バケットに入らず +Inf だけが受ける。
    let ttft_60 = value(
        &after,
        "denno_ttft_seconds_bucket",
        "le=\"60\"",
    ) - value(&before, "denno_ttft_seconds_bucket", "le=\"60\"");
    assert_eq!(ttft_60, 3.0, "TTFT の 60s バケットが 3 でない");
    let ttft_inf = value(&after, "denno_ttft_seconds_bucket", "le=\"+Inf\"")
        - value(&before, "denno_ttft_seconds_bucket", "le=\"+Inf\"");
    assert_eq!(ttft_inf, 4.0, "TTFT の +Inf バケットが 4 でない");

    // TPOT の 2s 超も同様。
    let tpot_2 = value(&after, "denno_tpot_seconds_bucket", "le=\"2\"")
        - value(&before, "denno_tpot_seconds_bucket", "le=\"2\"");
    assert_eq!(tpot_2, 2.0, "TPOT の 2s バケットが 2 でない");
    let tpot_inf = value(&after, "denno_tpot_seconds_bucket", "le=\"+Inf\"")
        - value(&before, "denno_tpot_seconds_bucket", "le=\"+Inf\"");
    assert_eq!(tpot_inf, 3.0, "TPOT の +Inf バケットが 3 でない");

    // _sum は有限で、記録した値の合計と一致する (ns 丸めで 1e-6 秒以内)。
    let ttft_sum = value(&after, "denno_ttft_seconds_sum", "")
        - value(&before, "denno_ttft_seconds_sum", "");
    assert!(
        (ttft_sum - (0.001 + 0.02 + 5.0 + 120.0)).abs() < 1e-5,
        "ttft の _sum が合計と違う: {ttft_sum}"
    );
    let tpot_sum = value(&after, "denno_tpot_seconds_sum", "")
        - value(&before, "denno_tpot_seconds_sum", "");
    assert!(
        (tpot_sum - (0.001 + 0.3 + 10.0)).abs() < 1e-5,
        "tpot の _sum が合計と違う: {tpot_sum}"
    );
}
