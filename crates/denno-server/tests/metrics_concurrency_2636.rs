//! Task 2636: `/metrics` の並行スクレイプ監査 (実トラフィック・認証失敗・429 と同時)。
//!
//! 監査する不変条件 (実装は `src/metrics.rs` / `src/lib.rs` の `log_requests` /
//! `rate_limit_middleware` / `metrics_endpoint`):
//!
//! 1. **妥当な Prometheus text**: スクレイプ中の本文は text exposition format 0.0.4
//!    として常に妥当 (HELP/TYPE の対応・系列の重複なし・値は有限の 10 進数・
//!    制御文字 / CR / 空行なし・ヒストグラムの累積単調)。
//! 2. **ゼロ panic / ゼロ 5xx**: 3 プロトコルの推論・認証失敗 (401)・レート制限
//!    (429) を並行に流しながらスクレイプしても、どのタスクも panic せず、
//!    応答は 4xx までに収まる (スクレイプ自体は常に 200)。
//! 3. **カウンタの単調性**: 連続スクレイプで counter / histogram の系列値は
//!    決して減らず、系列そのものも消えない (スクレイプは計器をリセットしない)。
//! 4. **429 の計上が一致**: `denno_ratelimit_rejections_total{reason="token_bucket"}`
//!    の増分は、同時に観測された HTTP 429 系列の増分と厳密に一致する。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化し、期待値は絶対値ではなく差分で見る。すべて CPU のみ
//! (ダミーモデル / テスト用トークナイザ) で、実モデルは使わない。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// 認証ありアプリの API キー。誤キーとの比較にだけ使う。
const API_KEY: &str = "key-2636";
/// 認証失敗を作るための誤キー。
const WRONG_KEY: &str = "wrong-2636";

/// ボディ上限 (byte)。このファイルのリクエストは小さい。
const BODY_LIMIT: usize = 64 * 1024;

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

// ---------------------------------------------------------------------------
// モデル: EOS を出さず max_tokens で必ず止まる (短い遅延で並行性を作る)
// ---------------------------------------------------------------------------

struct TrafficModel {
    delay: Duration,
}

impl Model for TrafficModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        // EOS (DUMMY_EOS) を避けた決定的なピーク。
        let peak = 1 + (last % 10);
        logits[peak] = 5.0;
        logits[(peak + 1) % 10] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn build_app(api_key: Option<&str>, limiter: RateLimiter) -> Router {
    let model = TrafficModel {
        delay: Duration::from_millis(1),
    };
    let engine = Engine::from_parts(
        Box::new(model),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    );
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 64);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router_with_body_limit(state, CorsConfig::default(), limiter, BODY_LIMIT)
}

struct Resp {
    status: StatusCode,
    content_type: String,
    body: String,
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
    api_key: Option<&str>,
) -> Resp {
    let payload = match body {
        Some(v) => Body::from(v.to_string()),
        None => Body::empty(),
    };
    let mut builder = Request::builder().method(method).uri(uri);
    if api_key.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    if let Some(k) = api_key {
        builder = builder.header("x-api-key", k);
    }
    let req = builder.body(payload).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, None, None).await
}

async fn scrape(app: &Router) -> Doc {
    let r = get(app, "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    assert_eq!(
        r.content_type, "text/plain; version=0.0.4; charset=utf-8",
        "Content-Type が Prometheus text format と違う"
    );
    parse_doc(&r.body)
}

/// 有効な推論リクエスト (3 プロトコル x stream / 非 stream)。
fn valid_request(i: usize) -> (&'static str, &'static str, Value) {
    let stream = i % 2 == 1;
    match i % 3 {
        0 => (
            "POST",
            "/v1/messages",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": stream,
            }),
        ),
        1 => (
            "POST",
            "/v1/chat/completions",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": stream,
            }),
        ),
        _ => (
            "POST",
            "/api/chat",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": 4},
                "stream": stream,
            }),
        ),
    }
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
// 検査ヘルパ
// ---------------------------------------------------------------------------

/// 単調であるべき値 (counter と histogram の構成要素) の `系列 -> 値`。
/// ゲージ (`in_flight` / `queued` / 比率 / `ready`) は減り得るので除く。
fn monotone_values(doc: &Doc) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for s in &doc.samples {
        let family = family_of(&s.name, &doc.types);
        match doc.types.get(family).map(String::as_str) {
            Some("counter") | Some("histogram") => {
                out.insert(format!("{}{{{}}}", s.name, s.label_text), s.value);
            }
            _ => {}
        }
    }
    out
}

/// `prev` の全系列が `cur` に存在し、値が減っていないこと。
fn assert_non_decreasing(prev: &BTreeMap<String, f64>, cur: &BTreeMap<String, f64>, ctx: &str) {
    for (k, v1) in prev {
        let v2 = cur
            .get(k)
            .unwrap_or_else(|| panic!("{ctx}: 系列 {k} が消えた (スクレイプでリセット)"));
        assert!(
            *v2 >= *v1,
            "{ctx}: カウンタ {k} が減った (単調性の破れ): {v1} -> {v2}"
        );
    }
}

/// `denno_http_requests_total` のうち指定 status の値の合計。
fn http_status_count(doc: &Doc, want: &str) -> f64 {
    let mut total = 0.0;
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
        assert!(s.value >= 0.0, "カウンタが負: {} {}", s.name, s.value);
        if status == want {
            total += s.value;
        }
    }
    total
}

/// `denno_http_requests_total{endpoint=...,status=...}` の値の合計。
fn http_count_for(doc: &Doc, want_endpoint: &str, want_status: &str) -> f64 {
    let mut total = 0.0;
    for s in &doc.samples {
        if s.name != "denno_http_requests_total" {
            continue;
        }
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
        if endpoint == want_endpoint && status == want_status {
            total += s.value;
        }
    }
    total
}

/// `denno_ratelimit_rejections_total{reason="token_bucket"}` の値。
fn rejection_count(doc: &Doc) -> f64 {
    let mut total = 0.0;
    for s in &doc.samples {
        if s.name != "denno_ratelimit_rejections_total" {
            continue;
        }
        assert_eq!(
            s.labels,
            vec![("reason".to_string(), "token_bucket".to_string())],
            "レート制限カウンタのラベルが想定と違う"
        );
        total += s.value;
    }
    total
}

/// ヒストグラムの構造検査: 累積単調 / +Inf == _count / 各バケット <= _count。
fn check_histograms(doc: &Doc) {
    let mut families: BTreeSet<String> = BTreeSet::new();
    for (name, ty) in &doc.types {
        if ty == "histogram" {
            families.insert(name.clone());
        }
    }
    for fam in families {
        let mut buckets: Vec<(String, f64)> = Vec::new();
        let mut sum: Option<f64> = None;
        let mut count: Option<f64> = None;
        for s in &doc.samples {
            if s.name == format!("{fam}_bucket") {
                let le = s
                    .labels
                    .iter()
                    .find(|(k, _)| k == "le")
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| panic!("{fam}_bucket に le ラベルが無い"));
                buckets.push((le, s.value));
            } else if s.name == format!("{fam}_sum") {
                sum = Some(s.value);
            } else if s.name == format!("{fam}_count") {
                count = Some(s.value);
            }
        }
        let count = count.unwrap_or_else(|| panic!("{fam}_count が無い"));
        let sum = sum.unwrap_or_else(|| panic!("{fam}_sum が無い"));
        assert!(
            count >= 0.0 && count.fract() == 0.0,
            "{fam}_count が整数でない: {count}"
        );
        assert!(sum >= 0.0 && sum.is_finite(), "{fam}_sum が不正: {sum}");

        let mut prev: Option<f64> = None;
        let mut last_le: Option<f64> = None;
        for (le, v) in &buckets {
            if le == "+Inf" {
                assert_eq!(*v, count, "{fam}: +Inf バケットが _count と違う");
                last_le = Some(f64::INFINITY);
                continue;
            }
            let bound: f64 = le
                .parse()
                .unwrap_or_else(|_| panic!("{fam}: le が数値でない: {le:?}"));
            if let Some(p) = last_le {
                assert!(bound > p, "{fam}: le が昇順でない: {bound} <= {p}");
            }
            last_le = Some(bound);
            if let Some(p) = prev {
                assert!(*v >= p, "{fam}: バケットが累積単調でない: {p} -> {v}");
            }
            assert!(*v <= count, "{fam}: バケット {le} が _count を超える");
            prev = Some(*v);
        }
        assert_eq!(last_le, Some(f64::INFINITY), "{fam}: +Inf バケットが無い");
    }
}

async fn scrape_and_check(app: &Router) -> Doc {
    let doc = scrape(app).await;
    check_histograms(&doc);
    doc
}

// ---------------------------------------------------------------------------
// 1. 実トラフィック + 401 + 429 と同時の並行スクレイプ
// ---------------------------------------------------------------------------

/// 推論 (200)・認証失敗 (401)・レート制限 (429) の 3 種の負荷を 3 つのアプリで
/// 同時に流し、その間に 4 本のスクレイパが 3 つのアプリを交互にスクレイプする。
///
/// - 各スクレイパの連続スクレイプは counter / histogram について単調。
/// - すべてのスクレイプが 200 で、本文は妥当な text format。
/// - 401 と 429 の系列が実際に現れ、429 系列の増分とレート制限カウンタの
///   増分が厳密に一致する。
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn concurrent_scrape_under_mixed_traffic_is_valid_and_monotonic() {
    let _g = SERIAL.lock().await;

    let open = build_app(None, RateLimiter::disabled());
    let auth = build_app(Some(API_KEY), RateLimiter::disabled());
    // burst 4 / rpm 60: 先頭 4 件だけ通り、残りは 429 (テスト中に回復するのは高々数件)。
    let limited = build_app(
        None,
        RateLimiter::from_config(RateLimitConfig::new(60, Some(4))),
    );

    let base_doc = scrape_and_check(&open).await;
    let base = monotone_values(&base_doc);
    let base_401 = http_status_count(&base_doc, "401");
    let base_429 = http_status_count(&base_doc, "429");
    let base_rej = rejection_count(&base_doc);

    // --- 3 種の負荷 (並行) -------------------------------------------------
    let valid_handle = tokio::spawn({
        let app = open.clone();
        async move {
            for i in 0..12usize {
                let (m, uri, body) = valid_request(i);
                let r = send(&app, m, uri, Some(body), None).await;
                assert_eq!(
                    r.status,
                    StatusCode::OK,
                    "推論 {i} ({uri}) が 200 でない: {} {:?}",
                    r.status,
                    r.body
                );
            }
        }
    });
    let auth_handle = tokio::spawn({
        let app = auth.clone();
        async move {
            for i in 0..24usize {
                let (m, uri, body) = valid_request(i);
                let r = send(&app, m, uri, Some(body), Some(WRONG_KEY)).await;
                assert_eq!(
                    r.status,
                    StatusCode::UNAUTHORIZED,
                    "誤キー {i} ({uri}) が 401 でない: {} {:?}",
                    r.status,
                    r.body
                );
            }
        }
    });
    let limit_handle = tokio::spawn({
        let app = limited.clone();
        async move {
            let mut denied = 0usize;
            let mut allowed = 0usize;
            for _ in 0..24usize {
                let (m, uri, body) = valid_request(1); // /v1/chat/completions
                let r = send(&app, m, uri, Some(body), None).await;
                match r.status {
                    StatusCode::OK => allowed += 1,
                    StatusCode::TOO_MANY_REQUESTS => denied += 1,
                    other => panic!("レート制限下で 200/429 以外: {other} {:?}", r.body),
                }
            }
            (allowed, denied)
        }
    });

    // --- 並行スクレイパ (3 アプリを交互に) ---------------------------------
    let mut scrapers = Vec::new();
    for s in 0..4usize {
        let app = match s % 3 {
            0 => open.clone(),
            1 => auth.clone(),
            _ => limited.clone(),
        };
        scrapers.push(tokio::spawn(async move {
            let mut prev = monotone_values(&scrape_and_check(&app).await);
            let mut observed_growth = false;
            for step in 1..8usize {
                tokio::time::sleep(Duration::from_millis(3)).await;
                let doc = scrape_and_check(&app).await;
                let cur = monotone_values(&doc);
                assert_non_decreasing(&prev, &cur, &format!("scraper{s} step{step}"));
                if cur != prev {
                    observed_growth = true;
                }
                // スクレイプ自体の 200 も系列として現れる (計器を汚さない)。
                let _ = http_status_count(&doc, "200");
                prev = cur;
            }
            observed_growth
        }));
    }

    valid_handle.await.expect("推論タスクが panic した");
    auth_handle.await.expect("認証失敗タスクが panic した");
    let (allowed, denied) = limit_handle.await.expect("レート制限タスクが panic した");
    assert!(
        denied >= 18,
        "429 が十分に出ていない (burst 4 / 24 件): denied={denied}"
    );
    assert!(allowed <= 6, "レート制限が効いていない: allowed={allowed}");
    let mut any_growth = false;
    for h in scrapers {
        any_growth |= h.await.expect("スクレイパが panic した");
    }
    assert!(
        any_growth,
        "スクレイプ中にカウンタの増加が観測できない (負荷と重なっていない)"
    );

    // --- 最終スクレイプでの監査 --------------------------------------------
    let final_doc = scrape_and_check(&open).await;
    let final_map = monotone_values(&final_doc);
    assert_non_decreasing(&base, &final_map, "base -> final");

    let http_401 = http_status_count(&final_doc, "401") - base_401;
    let http_429 = http_status_count(&final_doc, "429") - base_429;
    let rej = rejection_count(&final_doc) - base_rej;
    assert!(
        http_401 >= 24.0,
        "401 系列が認証失敗 24 件を数えていない: {http_401}"
    );
    assert!(
        http_429 >= denied as f64,
        "429 系列 ({http_429}) が観測した拒否数 ({denied}) より少ない"
    );
    assert_eq!(
        rej, http_429,
        "レート制限カウンタ {rej} と HTTP 429 系列 {http_429} が一致しない"
    );

    // スクレイプは認証・レート制限の対象外 (401/429 の負荷中でも常に 200)。
    for app in [&open, &auth, &limited] {
        let r = get(app, "/metrics").await;
        assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    }
}

// ---------------------------------------------------------------------------
// 2. 429 の計上が厳密に一致し、スクレイプでリセットされない
// ---------------------------------------------------------------------------

/// rpm 1 / burst 5: 5 件だけ通り、以降は回復しない (テスト中に 1 分は経たない)。
/// 429 の系列増分と `denno_ratelimit_rejections_total` の増分が毎回一致することを
/// 固定し、スクレイプを挟んでもカウンタが減らないことを確認する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rejection_counter_tracks_429_exactly_and_never_decreases() {
    let _g = SERIAL.lock().await;
    let app = build_app(
        None,
        RateLimiter::from_config(RateLimitConfig::new(1, Some(5))),
    );

    let d0 = scrape_and_check(&app).await;
    let mut prev = monotone_values(&d0);
    // `/metrics` 自身の 200 を混ぜないよう、推論エンドポイントだけを数える。
    const EP: &str = "/v1/chat/completions";
    let base_200 = http_count_for(&d0, EP, "200");
    let base_429 = http_count_for(&d0, EP, "429");
    let base_rej = rejection_count(&d0);

    // burst 5 を消費する (すべて 200)。
    for _ in 0..5usize {
        let (m, uri, body) = valid_request(1);
        let r = send(&app, m, uri, Some(body), None).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "burst 内の要求が 200 でない: {}",
            r.status
        );
    }
    let d1 = scrape_and_check(&app).await;
    let m1 = monotone_values(&d1);
    assert_non_decreasing(&prev, &m1, "burst -> d1");
    assert_eq!(
        http_count_for(&d1, EP, "200") - base_200,
        5.0,
        "burst 内 5 件の 200 が計上されていない"
    );
    assert_eq!(
        http_count_for(&d1, EP, "429") - base_429,
        0.0,
        "burst 内で 429 が出た (バケットが 5 未満)"
    );
    assert_eq!(
        rejection_count(&d1) - base_rej,
        0.0,
        "burst 内で拒否カウンタが動いた"
    );
    prev = m1;

    // 以降は 429。スクレイプを挟みながら、増分が毎回一致することを見る。
    let mut seen_429 = 0.0f64;
    for round in 0..3usize {
        for _ in 0..5usize {
            let (m, uri, body) = valid_request(1);
            let r = send(&app, m, uri, Some(body), None).await;
            assert_eq!(
                r.status,
                StatusCode::TOO_MANY_REQUESTS,
                "burst 枯渇後の要求が 429 でない (round {round}): {}",
                r.status
            );
        }
        seen_429 += 5.0;
        let doc = scrape_and_check(&app).await;
        let cur = monotone_values(&doc);
        assert_non_decreasing(&prev, &cur, &format!("round {round}"));
        let http_429 = http_count_for(&doc, EP, "429") - base_429;
        let rej = rejection_count(&doc) - base_rej;
        assert_eq!(
            http_429, seen_429,
            "round {round}: 429 系列の増分が送信件数と違う"
        );
        assert_eq!(
            rej, http_429,
            "round {round}: 拒否カウンタ {rej} と 429 系列 {http_429} が一致しない"
        );
        prev = cur;
    }

    // 連続スクレイプでリセットされない (最後の 2 回を比較)。
    let last = scrape_and_check(&app).await;
    let again = scrape_and_check(&app).await;
    assert_non_decreasing(
        &monotone_values(&last),
        &monotone_values(&again),
        "last -> again",
    );
    assert_eq!(
        rejection_count(&again),
        rejection_count(&last),
        "スクレイプだけで拒否カウンタが動いた"
    );
}
