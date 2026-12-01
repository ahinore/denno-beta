//! Task 3326: `/health` / `/ready` / `/metrics` の同時ポーリング監査。
//!
//! 32 本のポーラを並行に走らせ、その最中に生成を流し、drain 遷移も跨ぐ。
//! 各応答について次を固定する (実装は `src/lib.rs` の `health` / `ready` /
//! `metrics_endpoint` / `header_hygiene` / `log_requests` と `src/metrics.rs`):
//!
//! - `/health`: 常に 200 `{"status":"ok"}`。`content-type` は
//!   `application/json; charset=utf-8`、`x-content-type-options: nosniff`、
//!   `cache-control` なし、`x-request-id` 非空。
//! - `/ready`: 200 は `application/json; charset=utf-8`、503 は
//!   `application/json` (charset なし)。`cache-control` なし。本文のキー集合は
//!   状態によらず一定で、`ready` は `status == "ready"` と一致する。
//! - `/metrics`: 常に 200、`text/plain; version=0.0.4; charset=utf-8`、
//!   `cache-control: no-store`、`nosniff`。本文は exposition format 0.0.4 として
//!   妥当 (HELP/TYPE の対応・系列の重複なし・値は有限の 10 進数・CR/空行なし)。
//! - 32 並行時も各ポーリングは 1 秒未満で返る。
//! - 生成中でも counter 系列はポーラ自身の連続スクレイプで単調非減少。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化する。すべて CPU のみ (ダミーモデル / テスト用トークナイザ) で、
//! 実モデル・GPU・ソケットは使わない。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// 同時ポーラ数 (タスク指示の 32)。
const POLLERS: usize = 32;
/// ポーラ 1 本あたりの固定回数ループ (生成中の監査)。
const POLLS_PER_POLLER: usize = 20;
/// drain 遷移を跨がせる同時生成の本数 (MAX_ACTIVE_SESSIONS と同数)。
const GENS: usize = 4;
/// ポーリング 1 回の上限。sub-second を固定する。
const LATENCY_LIMIT: Duration = Duration::from_secs(1);

/// `/ready` 本文のトップレベルキー (状態によらず一定)。
const READY_KEYS: &[&str] = &[
    "status",
    "ready",
    "draining",
    "model_loaded",
    "worker_alive",
    "model",
    "context_length",
    "pending",
    "in_flight",
    "aborts",
    "limits",
];
const ABORT_KEYS: &[&str] = &["completed", "timeout", "disconnected", "error"];
const LIMIT_KEYS: &[&str] = &["max_queue_depth", "request_timeout_secs"];

// ---------------------------------------------------------------------------
// モデル: EOS を出さず max_tokens で必ず止まる (forward に遅延を入れて
// 「生成中」の窓を作る)。
// ---------------------------------------------------------------------------

struct SlowModel {
    delay: Duration,
}

impl Model for SlowModel {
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
        // EOS (DUMMY_EOS = 12) を避けた決定的なピーク。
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
// app / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn build_app(delay: Duration, ready: bool) -> (Router, Arc<AppState>) {
    let engine = Engine::from_parts(
        Box::new(SlowModel { delay }),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    );
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 64)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 64)
    };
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
    (denno_server::router(state.clone()), state)
}

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: String,
    latency: Duration,
}

impl Resp {
    fn hdr(&self, name: &str) -> Option<String> {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }
}

async fn send(app: &Router, method: &str, uri: &str, body: Option<Value>) -> Resp {
    let has_body = body.is_some();
    let payload = match body {
        Some(v) => Body::from(v.to_string()),
        None => Body::empty(),
    };
    let mut builder = Request::builder().method(method).uri(uri);
    if has_body {
        builder = builder.header("content-type", "application/json");
    }
    let req = builder.body(payload).unwrap();
    let started = Instant::now();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
        latency: started.elapsed(),
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, None).await
}

fn generation_body(max_tokens: u32) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    })
}

// ---------------------------------------------------------------------------
// 契約検査 (ヘッダ + スキーマ)
// ---------------------------------------------------------------------------

fn assert_common_headers(r: &Resp, what: &str) {
    assert!(
        r.latency < LATENCY_LIMIT,
        "{what}: 1 秒以上かかった ({:?})",
        r.latency
    );
    assert_eq!(
        r.hdr("x-content-type-options").as_deref(),
        Some("nosniff"),
        "{what}: x-content-type-options"
    );
    let rid = r.hdr("x-request-id").unwrap_or_default();
    assert!(!rid.is_empty(), "{what}: x-request-id が空");
    assert!(
        rid.is_ascii() && !rid.chars().any(char::is_control),
        "{what}: x-request-id が不正: {rid:?}"
    );
    assert_eq!(
        r.hdr("x-accel-buffering"),
        None,
        "{what}: x-accel-buffering が付いた"
    );
    assert_eq!(r.hdr("retry-after"), None, "{what}: retry-after が付いた");
}

fn assert_health(r: &Resp) {
    let what = "GET /health";
    assert_eq!(r.status, StatusCode::OK, "{what}: {}", r.body);
    assert_common_headers(r, what);
    assert_eq!(
        r.hdr("content-type").as_deref(),
        Some("application/json; charset=utf-8"),
        "{what}: content-type"
    );
    assert_eq!(
        r.hdr("cache-control"),
        None,
        "{what}: cache-control は付けない"
    );
    let v = r.json();
    assert_eq!(v, json!({"status": "ok"}), "{what}: 本文: {}", r.body);
}

fn assert_ready(r: &Resp, allow: &[StatusCode]) {
    let what = "GET /ready";
    assert!(
        allow.contains(&r.status),
        "{what}: 想定外のコード {} (本文: {})",
        r.status,
        r.body
    );
    assert_common_headers(r, what);
    let want_ct = if r.status.is_success() {
        "application/json; charset=utf-8"
    } else {
        "application/json"
    };
    assert_eq!(r.hdr("content-type").as_deref(), Some(want_ct), "{what}: content-type");
    assert_eq!(
        r.hdr("cache-control"),
        None,
        "{what}: cache-control は付けない"
    );

    let v = r.json();
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("{what}: 本文が object でない: {}", r.body));
    let keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    let want: BTreeSet<&str> = READY_KEYS.iter().copied().collect();
    assert_eq!(keys, want, "{what}: キー集合: {}", r.body);

    let status = v["status"].as_str().unwrap_or("");
    assert!(
        matches!(status, "ready" | "loading" | "draining"),
        "{what}: status={status:?}"
    );
    for k in ["ready", "draining", "model_loaded", "worker_alive"] {
        assert!(v[k].is_boolean(), "{what}: {k} が bool でない: {}", r.body);
    }
    assert_eq!(
        v["ready"].as_bool(),
        Some(status == "ready"),
        "{what}: ready と status が不一致: {}",
        r.body
    );
    assert_eq!(
        v["draining"].as_bool(),
        Some(status == "draining"),
        "{what}: draining と status が不一致: {}",
        r.body
    );
    if r.status == StatusCode::SERVICE_UNAVAILABLE {
        assert_eq!(v["ready"].as_bool(), Some(false), "{what}: 503 で ready=true");
        assert!(
            status == "draining" || status == "loading",
            "{what}: 503 の理由が不明: {status}"
        );
    } else {
        assert_eq!(status, "ready", "{what}: 200 なのに status={status}");
        assert_eq!(v["draining"].as_bool(), Some(false), "{what}: 200 で draining");
    }
    assert_eq!(v["model"], "denno-test", "{what}: model: {}", r.body);
    assert!(
        v["context_length"].as_u64().unwrap_or(0) > 0,
        "{what}: context_length: {}",
        r.body
    );
    for k in ["pending", "in_flight"] {
        assert!(v[k].as_u64().is_some(), "{what}: {k} が u64 でない: {}", r.body);
    }
    let aborts = v["aborts"].as_object().unwrap_or_else(|| panic!("{what}: aborts が object でない"));
    let ak: BTreeSet<&str> = aborts.keys().map(String::as_str).collect();
    assert_eq!(ak, ABORT_KEYS.iter().copied().collect(), "{what}: aborts のキー");
    for k in ABORT_KEYS {
        assert!(aborts[*k].as_u64().is_some(), "{what}: aborts.{k}: {}", r.body);
    }
    let limits = v["limits"].as_object().unwrap_or_else(|| panic!("{what}: limits が object でない"));
    let lk: BTreeSet<&str> = limits.keys().map(String::as_str).collect();
    assert_eq!(lk, LIMIT_KEYS.iter().copied().collect(), "{what}: limits のキー");
    assert_eq!(limits["max_queue_depth"].as_u64(), Some(64), "{what}: max_queue_depth");
    assert!(limits["request_timeout_secs"].as_u64().is_some(), "{what}: request_timeout_secs");
}

/// Prometheus text exposition format 0.0.4 の厳しめの検査。
/// 系列キー (`name{labels}`) -> 値 を返す。
fn assert_metrics(r: &Resp) -> BTreeMap<String, f64> {
    let what = "GET /metrics";
    assert_eq!(r.status, StatusCode::OK, "{what}: 200 でない: {}", r.body);
    assert_common_headers(r, what);
    assert_eq!(
        r.hdr("content-type").as_deref(),
        Some("text/plain; version=0.0.4; charset=utf-8"),
        "{what}: content-type"
    );
    assert_eq!(
        r.hdr("cache-control").as_deref(),
        Some("no-store"),
        "{what}: cache-control"
    );

    let body = &r.body;
    assert!(body.ends_with('\n'), "{what}: 末尾が改行でない");
    assert!(!body.contains('\r'), "{what}: CR が混ざっている");
    assert!(!body.contains("\n\n"), "{what}: 空行が混ざっている");
    for c in body.chars() {
        assert!(c == '\n' || !c.is_control(), "{what}: 制御文字 {c:?}");
    }

    let mut helps: BTreeSet<String> = BTreeSet::new();
    let mut types: BTreeMap<String, String> = BTreeMap::new();
    let mut series: BTreeMap<String, f64> = BTreeMap::new();
    let mut labels_seen: BTreeSet<String> = BTreeSet::new();
    let lines: Vec<&str> = body.lines().collect();

    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        assert!(!line.is_empty(), "{what}: {i} 行目が空行");
        assert_eq!(line.trim_end(), line, "{what}: {i} 行目に末尾空白");
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, help) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{what}: {i} 行目: HELP に説明文が無い: {line}"));
            assert!(valid_metric_name(name), "{what}: {i} 行目: HELP 名が不正: {name}");
            assert!(!help.is_empty(), "{what}: {i} 行目: HELP が空");
            assert!(helps.insert(name.to_string()), "{what}: {i} 行目: HELP {name} が重複");
            let next = lines
                .get(i + 1)
                .unwrap_or_else(|| panic!("{what}: {i} 行目: HELP {name} の後に TYPE が無い"));
            assert!(
                next.starts_with(&format!("# TYPE {name} ")),
                "{what}: {i} 行目: HELP {name} の直後が TYPE でない: {next}"
            );
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, ty) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{what}: {i} 行目: TYPE に型が無い: {line}"));
            assert!(valid_metric_name(name), "{what}: {i} 行目: TYPE 名が不正: {name}");
            assert!(
                matches!(ty, "counter" | "gauge" | "histogram" | "summary" | "untyped"),
                "{what}: {i} 行目: 未知の型 {ty}"
            );
            assert!(types.insert(name.to_string(), ty.to_string()).is_none(), "{what}: {i} 行目: TYPE {name} が重複");
            assert!(helps.contains(name), "{what}: {i} 行目: TYPE {name} に対応する HELP が無い");
            i += 1;
            continue;
        }
        assert!(!line.starts_with('#'), "{what}: {i} 行目: 未知のコメント: {line}");

        let (name, label_text, value) = parse_sample(line)
            .unwrap_or_else(|e| panic!("{what}: {i} 行目: サンプルが不正 ({e}): {line}"));
        let family = family_of(&name, &types);
        assert!(
            types.contains_key(family),
            "{what}: {i} 行目: {family} の TYPE が無い / 後置: {line}"
        );
        assert!(helps.contains(family), "{what}: {i} 行目: {family} の HELP が無い: {line}");
        let key = if label_text.is_empty() {
            name.clone()
        } else {
            format!("{name}{{{label_text}}}")
        };
        assert!(labels_seen.insert(key.clone()), "{what}: {i} 行目: 系列 {key} が重複");
        assert!(series.insert(key, value).is_none(), "{what}: {i} 行目: 系列の値が重複");
        i += 1;
    }

    // 必須ファミリが HELP/TYPE/サンプルの三揃いで存在する。
    for fam in [
        "denno_model_info",
        "denno_server_ready",
        "denno_server_draining",
        "denno_requests_in_flight",
        "denno_requests_queued",
        "denno_requests_completed_total",
        "denno_http_requests_total",
        "denno_ttft_seconds",
        "denno_tpot_seconds",
    ] {
        assert!(helps.contains(fam), "{what}: HELP {fam} が無い");
        assert!(types.contains_key(fam), "{what}: TYPE {fam} が無い");
    }
    let info = series
        .get("denno_model_info{model=\"denno-test\"}")
        .copied()
        .unwrap_or_else(|| panic!("{what}: denno_model_info{{model=\"denno-test\"}} が無い"));
    assert_eq!(info, 1.0, "{what}: denno_model_info");
    for g in ["denno_server_ready", "denno_server_draining"] {
        let v = series
            .get(g)
            .copied()
            .unwrap_or_else(|| panic!("{what}: {g} が無い"));
        assert!(v == 0.0 || v == 1.0, "{what}: {g}={v} は 0/1 でない");
    }
    series
}

fn valid_metric_name(name: &str) -> bool {
    let mut it = name.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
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

fn parse_sample(line: &str) -> Result<(String, String, f64), String> {
    let (head, value_text) = line
        .split_once(' ')
        .ok_or_else(|| "名前と値の区切りが無い".to_string())?;
    if value_text.is_empty() || value_text.contains(' ') {
        return Err(format!("値の書式が不正: {value_text:?}"));
    }
    if !valid_value_text(value_text) {
        return Err(format!("値が 10 進数でない: {value_text:?}"));
    }
    let value: f64 = value_text.parse().map_err(|_| "値が数値でない".to_string())?;
    if !value.is_finite() {
        return Err("値が有限でない".to_string());
    }
    let (name, label_text) = match head.find('{') {
        Some(open) => {
            if !head.ends_with('}') {
                return Err("ラベルが } で閉じていない".to_string());
            }
            let name = &head[..open];
            let inner = &head[open + 1..head.len() - 1];
            parse_labels(inner)?;
            (name.to_string(), inner.to_string())
        }
        None => {
            if head.contains('}') {
                return Err("対応しない }".to_string());
            }
            (head.to_string(), String::new())
        }
    };
    if !valid_metric_name(&name) {
        return Err(format!("メトリクス名が不正: {name:?}"));
    }
    Ok((name, label_text, value))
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

fn parse_labels(s: &str) -> Result<(), String> {
    if s.is_empty() {
        return Ok(());
    }
    if s.ends_with(',') {
        return Err("末尾にカンマ".to_string());
    }
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    let mut seen: BTreeSet<String> = BTreeSet::new();
    while i < chars.len() {
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == ':') {
            i += 1;
        }
        if i == start {
            return Err("ラベル名が不正".to_string());
        }
        let name: String = chars[start..i].iter().collect();
        if !seen.insert(name.clone()) {
            return Err(format!("ラベル {name} が重複"));
        }
        if chars.get(i) != Some(&'=') {
            return Err(format!("ラベル {name} に = が無い"));
        }
        i += 1;
        if chars.get(i) != Some(&'"') {
            return Err(format!("ラベル {name} の値が引用されていない"));
        }
        i += 1;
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
                        Some('\\') | Some('"') | Some('n') => i += 1,
                        other => return Err(format!("ラベル {name} に不正なエスケープ: {other:?}")),
                    }
                }
                Some('\n') | Some('\r') => return Err("ラベル値に生の改行".to_string()),
                Some(_) => i += 1,
            }
        }
        if i == chars.len() {
            break;
        }
        if chars[i] != ',' {
            return Err("ラベル間の区切りが不正".to_string());
        }
        i += 1;
    }
    Ok(())
}

/// counter / histogram の単調性をポーラ自身の連続スクレイプで見る。
fn assert_monotonic(prev: &BTreeMap<String, f64>, cur: &BTreeMap<String, f64>, what: &str) {
    for (k, v) in cur {
        let name = k.split('{').next().unwrap_or(k);
        let monotonic = name.ends_with("_total") || name.ends_with("_count") || name.ends_with("_sum");
        if !monotonic {
            continue;
        }
        if let Some(old) = prev.get(k) {
            assert!(
                *v >= *old,
                "{what}: {k} が減った ({old} -> {v})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 状態ごとのヘッダ / スキーマ (loading / ready / draining)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn contract_is_exact_across_loading_ready_and_draining() {
    let _g = SERIAL.lock().await;

    // --- loading (起動途中) ---
    let (app, state) = build_app(Duration::ZERO, false);
    let h = get(&app, "/health").await;
    assert_health(&h);
    let r = get(&app, "/ready").await;
    assert_ready(&r, &[StatusCode::SERVICE_UNAVAILABLE]);
    assert_eq!(r.json()["status"], "loading");
    let m = assert_metrics(&get(&app, "/metrics").await);
    assert_eq!(m["denno_server_ready"], 0.0, "loading: ready gauge");
    assert_eq!(m["denno_server_draining"], 0.0, "loading: draining gauge");

    // --- ready ---
    state.scheduler.lifecycle().set_ready(true);
    let h = get(&app, "/health").await;
    assert_health(&h);
    let r = get(&app, "/ready").await;
    assert_ready(&r, &[StatusCode::OK]);
    assert_eq!(r.json()["status"], "ready");
    let m = assert_metrics(&get(&app, "/metrics").await);
    assert_eq!(m["denno_server_ready"], 1.0, "ready: ready gauge");
    assert_eq!(m["denno_server_draining"], 0.0, "ready: draining gauge");

    // --- draining ---
    state.scheduler.lifecycle().begin_drain();
    let h = get(&app, "/health").await;
    assert_health(&h);
    let r = get(&app, "/ready").await;
    assert_ready(&r, &[StatusCode::SERVICE_UNAVAILABLE]);
    assert_eq!(r.json()["status"], "draining");
    let m = assert_metrics(&get(&app, "/metrics").await);
    assert_eq!(m["denno_server_ready"], 0.0, "draining: ready gauge");
    assert_eq!(m["denno_server_draining"], 1.0, "draining: draining gauge");
}

// ---------------------------------------------------------------------------
// 2. 生成中の 32 並行ポーリング
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn thirty_two_pollers_under_active_generation_keep_contract() {
    let _g = SERIAL.lock().await;
    let (app, state) = build_app(Duration::from_millis(4), true);

    // 生成を先に流す (4ms x 24 tokens x 6 本 = 生成中の窓を作る)。
    let mut gens = Vec::new();
    for _ in 0..6 {
        let a = app.clone();
        gens.push(tokio::spawn(async move {
            let r = send(&a, "POST", "/v1/messages", Some(generation_body(24))).await;
            assert_eq!(r.status, StatusCode::OK, "生成が失敗: {}", r.body);
        }));
    }

    // task 3709: 生成が実際に in_flight になったことを観測してからポーラを
    // 起動する。旧実装は「ポーラの最初の /ready が生成中の窓にたまたま当たる」
    // ことに頼っていたため、負荷でポーラの起動が遅れると max_active が 0 の
    // ままになることがあった。窓の長さ (MAX_ACTIVE_SESSIONS 本 x 24 token x
    // 4ms) に依存しない、観測可能な状態を待つ。
    let gen_start = Instant::now();
    while state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
        assert!(
            gen_start.elapsed() < Duration::from_secs(5),
            "生成がキューにも実行にも入らない"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    let mut pollers = Vec::new();
    for p in 0..POLLERS {
        let a = app.clone();
        pollers.push(tokio::spawn(async move {
            let mut prev = BTreeMap::new();
            let mut max_active = 0u64;
            let mut health = 0usize;
            let mut ready = 0usize;
            let mut metrics = 0usize;
            for i in 0..POLLS_PER_POLLER {
                match (p + i) % 3 {
                    0 => {
                        let r = get(&a, "/health").await;
                        assert_health(&r);
                        health += 1;
                    }
                    1 => {
                        let r = get(&a, "/ready").await;
                        // 生成中は drain していないので常に 200。
                        assert_ready(&r, &[StatusCode::OK]);
                        let v = r.json();
                        let active = v["pending"].as_u64().unwrap_or(0)
                            + v["in_flight"].as_u64().unwrap_or(0);
                        max_active = max_active.max(active);
                        ready += 1;
                    }
                    _ => {
                        let r = get(&a, "/metrics").await;
                        let cur = assert_metrics(&r);
                        assert_monotonic(&prev, &cur, &format!("poller {p}"));
                        prev = cur;
                        metrics += 1;
                    }
                }
                tokio::task::yield_now().await;
            }
            (max_active, health, ready, metrics)
        }));
    }

    let mut max_active = 0u64;
    let (mut total_health, mut total_ready, mut total_metrics) = (0usize, 0usize, 0usize);
    for t in pollers {
        let (a, h, r, m) = t.await.expect("poller が panic");
        max_active = max_active.max(a);
        total_health += h;
        total_ready += r;
        total_metrics += m;
    }
    assert!(
        max_active > 0,
        "生成中を観測できなかった (pending + in_flight が常に 0)"
    );
    assert_eq!(total_health + total_ready + total_metrics, POLLERS * POLLS_PER_POLLER);
    assert!(total_health > 0 && total_ready > 0 && total_metrics > 0);

    for t in gens {
        t.await.expect("生成タスクが panic");
    }
    // 生成が終われば ready は pending 0 / in_flight 0 に戻る。
    let r = get(&app, "/ready").await;
    assert_ready(&r, &[StatusCode::OK]);
    assert_eq!(r.json()["pending"], 0);
    assert_eq!(r.json()["in_flight"], 0);
}

// ---------------------------------------------------------------------------
// 3. drain 遷移を跨ぐ 32 並行ポーリング
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn thirty_two_pollers_observe_drain_transition() {
    let _g = SERIAL.lock().await;
    let (app, state) = build_app(Duration::from_millis(4), true);

    // 受付済みの生成 (drain 開始後も完走する)。
    let mut gens = Vec::new();
    for _ in 0..GENS {
        let a = app.clone();
        gens.push(tokio::spawn(async move {
            let r = send(&a, "POST", "/v1/messages", Some(generation_body(24))).await;
            assert_eq!(r.status, StatusCode::OK, "受付済み生成が打ち切られた: {}", r.body);
        }));
    }

    let stop = Arc::new(AtomicBool::new(false));
    let ready_ok = Arc::new(AtomicUsize::new(0));
    let ready_503 = Arc::new(AtomicUsize::new(0));
    let health_ok = Arc::new(AtomicUsize::new(0));
    let metrics_ok = Arc::new(AtomicUsize::new(0));

    let mut pollers = Vec::new();
    for p in 0..POLLERS {
        let a = app.clone();
        let stop = stop.clone();
        let ready_ok = ready_ok.clone();
        let ready_503 = ready_503.clone();
        let health_ok = health_ok.clone();
        let metrics_ok = metrics_ok.clone();
        pollers.push(tokio::spawn(async move {
            let mut i = 0usize;
            let mut extra_after_stop = 0usize;
            loop {
                if stop.load(Ordering::SeqCst) {
                    // stop 後も固定回数は drain 状態を観測する。
                    if extra_after_stop >= 8 {
                        break;
                    }
                    extra_after_stop += 1;
                }
                match (p + i) % 3 {
                    0 => {
                        let r = get(&a, "/health").await;
                        assert_health(&r);
                        health_ok.fetch_add(1, Ordering::Relaxed);
                    }
                    1 => {
                        let r = get(&a, "/ready").await;
                        // 遷移中は 200 (ready) と 503 (draining) の両方があり得る。
                        assert_ready(&r, &[StatusCode::OK, StatusCode::SERVICE_UNAVAILABLE]);
                        if r.status == StatusCode::OK {
                            ready_ok.fetch_add(1, Ordering::Relaxed);
                        } else {
                            ready_503.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    _ => {
                        let r = get(&a, "/metrics").await;
                        assert_metrics(&r);
                        metrics_ok.fetch_add(1, Ordering::Relaxed);
                    }
                }
                i += 1;
                assert!(i < 10_000, "ポーラが停止フラグを見ない");
                tokio::task::yield_now().await;
            }
        }));
    }

    // ポーラが ready を観測するまで待つ (生成中でも ready は 200)。
    let wait_start = Instant::now();
    while ready_ok.load(Ordering::Relaxed) == 0 {
        assert!(
            wait_start.elapsed() < Duration::from_secs(10),
            "ready 200 を観測できない"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    // task 3709: spawn しただけでは「受付済み」ではない。tokio のワーカーが
    // handler に届く前に drain を始めると reject_if_draining が 503 を返し、
    // 「受付済みの生成」が打ち切られる (負荷時にだけ出た)。スケジューラの
    // 計数が GENS 本すべてを観測できるまで待ってから drain する。
    let admit_start = Instant::now();
    while state.scheduler.pending() + state.scheduler.in_flight() < GENS {
        assert!(
            admit_start.elapsed() < Duration::from_secs(10),
            "生成が受付されない (pending={}, in_flight={})",
            state.scheduler.pending(),
            state.scheduler.in_flight()
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // 遷移: drain 開始 → ポーラを止める。
    state.scheduler.lifecycle().begin_drain();
    stop.store(true, Ordering::SeqCst);

    for t in pollers {
        t.await.expect("poller が panic");
    }

    assert!(ready_ok.load(Ordering::Relaxed) > 0, "drain 前の ready 200 を観測できなかった");
    assert!(ready_503.load(Ordering::Relaxed) > 0, "drain 中の ready 503 を観測できなかった");
    assert!(health_ok.load(Ordering::Relaxed) > 0, "/health の観測が無い");
    assert!(metrics_ok.load(Ordering::Relaxed) > 0, "/metrics の観測が無い");

    // drain 後: /health は 200 のまま、/ready は 503 draining、/metrics は 200。
    let h = get(&app, "/health").await;
    assert_health(&h);
    let r = get(&app, "/ready").await;
    assert_ready(&r, &[StatusCode::SERVICE_UNAVAILABLE]);
    assert_eq!(r.json()["status"], "draining");
    let m = assert_metrics(&get(&app, "/metrics").await);
    assert_eq!(m["denno_server_draining"], 1.0, "drain 後: draining gauge");

    for t in gens {
        t.await.expect("受付済み生成タスクが panic");
    }
}
