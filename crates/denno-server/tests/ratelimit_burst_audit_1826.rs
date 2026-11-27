//! task 1826: レート制限のバースト / 補充の単調性、並行時の公平性、
//! 429 が推論スロットを消費しないこと、監視系パスの素通し契約を固定する。
//!
//! 時刻は [`Instant`] を注入できるので、バケット単体の検査は実時間に依存しない。
//! ルータ経由の検査は rpm を小さくして (1 rpm = 1/60 token/sec) テスト中の
//! 補充を無視できる条件で行う。sleep は使わない。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{
    Decision, RateLimitConfig, RateLimiter, TokenBucket, RATE_LIMIT_BURST_ENV,
    RATE_LIMIT_ERROR_CODE, RATE_LIMIT_ERROR_TYPE, RATE_LIMIT_INFERENCE_PATHS, RATE_LIMIT_RPM_ENV,
};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app_and_state(rpm: u32, burst: Option<u32>) -> (Router, Arc<AppState>) {
    let st = state();
    let limiter = RateLimiter::from_config(RateLimitConfig::new(rpm, burst));
    let app = denno_server::router_with_rate_limit(st.clone(), CorsConfig::default(), limiter);
    (app, st)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn post_json(uri: &str, body: Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn chat_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 2,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn retry_after(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.parse::<u64>().expect("Retry-After は整数秒"))
}

/// グローバルな拒否カウンタを読むテストは直列化する。
static METRICS_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---------------------------------------------------------------------------
// バケット単体: バースト境界と負の残高
// ---------------------------------------------------------------------------

#[test]
fn burst_boundary_is_exact_without_overshoot_or_negative_balance() {
    let t0 = Instant::now();
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(5)), t0).expect("有効な設定");

    // ちょうどバースト数だけ通り、その次の 1 個で 429。
    for i in 0..5u32 {
        assert!(b.try_acquire_at(t0).is_ok(), "{i} 個目は通る");
    }
    assert!(
        b.available_tokens(t0).abs() < 1e-12,
        "使い切りはちょうど 0 (負にしない)"
    );

    // 何度拒否しても残高は 0 のまま、Retry-After も同じ。
    for _ in 0..20 {
        assert_eq!(b.try_acquire_at(t0), Err(1), "バースト超過は拒否");
        let left = b.available_tokens(t0);
        assert!(left >= 0.0, "残高が負になった: {left}");
        assert!(left.abs() < 1e-12, "拒否は残高を動かさない: {left}");
    }

    // 1 秒で 1 token 回復 → 1 個だけ通る (2 個目は拒否)。
    let t1 = t0 + Duration::from_secs(1);
    assert!(b.try_acquire_at(t1).is_ok(), "補充 1 token で通る");
    assert_eq!(b.try_acquire_at(t1), Err(1), "同じ瞬間の 2 個目は拒否");
}

#[test]
fn refill_is_monotonic_and_capped_at_burst() {
    let t0 = Instant::now();
    // 120 rpm = 2 token/sec、バースト 4。
    let b = TokenBucket::new_at(RateLimitConfig::new(120, Some(4)), t0).expect("有効な設定");
    for _ in 0..4 {
        assert!(b.try_acquire_at(t0).is_ok());
    }

    // 100ms 刻みで残高は単調増加し、容量を超えない。
    let mut prev = 0.0f64;
    for step in 1..=10u32 {
        let now = t0 + Duration::from_millis(100 * step as u64);
        let tokens = b.available_tokens(now);
        assert!(tokens >= prev - 1e-12, "残高が減った: {prev} -> {tokens}");
        assert!(tokens <= 4.0 + 1e-12, "容量を超えた: {tokens}");
        prev = tokens;
    }

    // 長時間放置しても容量で頭打ち。
    let full = b.available_tokens(t0 + Duration::from_secs(3600));
    assert!((full - 4.0).abs() < 1e-9, "頭打ちはバースト数: {full}");
}

#[test]
fn retry_after_shrinks_as_tokens_refill_and_is_stable_at_one_instant() {
    let t0 = Instant::now();
    // 30 rpm = 0.5 token/sec、バースト 1。
    let b = TokenBucket::new_at(RateLimitConfig::new(30, Some(1)), t0).expect("有効な設定");
    assert!(b.try_acquire_at(t0).is_ok());

    let mut prev = u64::MAX;
    for step in 0..=4u32 {
        let now = t0 + Duration::from_millis(200 * step as u64);
        let secs = match b.try_acquire_at(now) {
            Ok(()) => panic!("step {step}: 不足中に通した"),
            Err(s) => s,
        };
        assert!(secs >= 1, "Retry-After は 0 にしない: {secs}");
        assert!(secs <= prev, "補充で Retry-After が増えた: {prev} -> {secs}");
        prev = secs;
    }

    // 同じ瞬間の連続拒否は同じ秒数を返し、状態を動かさない。
    let t1 = t0 + Duration::from_millis(900);
    let first = b.try_acquire_at(t1);
    let second = b.try_acquire_at(t1);
    assert_eq!(first, second, "同一時刻の拒否は同じ答え");
}

// ---------------------------------------------------------------------------
// 並行時の公平性
// ---------------------------------------------------------------------------

#[test]
fn concurrent_acquires_allow_exactly_burst_tokens() {
    const BURST: u32 = 7;
    const THREADS: usize = 32;
    let t0 = Instant::now();
    let bucket =
        Arc::new(TokenBucket::new_at(RateLimitConfig::new(1, Some(BURST)), t0).expect("有効"));
    let barrier = Arc::new(Barrier::new(THREADS));
    let allowed = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|s| {
        for _ in 0..THREADS {
            let bucket = bucket.clone();
            let barrier = barrier.clone();
            let allowed = allowed.clone();
            s.spawn(move || {
                barrier.wait();
                if bucket.try_acquire_at(t0).is_ok() {
                    allowed.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });

    assert_eq!(
        allowed.load(Ordering::Relaxed),
        BURST as usize,
        "並行でも通るのはちょうどバースト数"
    );
    let left = bucket.available_tokens(t0);
    assert!(left.abs() < 1e-12, "使い切りはちょうど 0: {left}");
    assert!(left >= 0.0, "負の残高: {left}");
}

#[test]
fn concurrent_mixed_paths_share_one_bucket_fairly() {
    const BURST: u32 = 5;
    const THREADS: usize = 40;
    let t0 = Instant::now();
    let limiter = Arc::new(RateLimiter::from_config_at(
        RateLimitConfig::new(1, Some(BURST)),
        t0,
    ));
    let barrier = Arc::new(Barrier::new(THREADS));
    let allowed = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|s| {
        for i in 0..THREADS {
            let limiter = limiter.clone();
            let barrier = barrier.clone();
            let allowed = allowed.clone();
            s.spawn(move || {
                // 推論 3 プロトコル + 素通しパスを混ぜる。
                let path = match i % 5 {
                    0 => "/v1/messages",
                    1 => "/v1/chat/completions",
                    2 => "/api/chat",
                    3 => "/health",
                    _ => "/metrics",
                };
                barrier.wait();
                match limiter.check_at(path, t0) {
                    Decision::Allow => {
                        if denno_server::ratelimit::is_inference_path(path) {
                            allowed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Decision::Deny { retry_after_secs } => {
                        assert!(retry_after_secs >= 1, "Retry-After は 1 以上");
                    }
                }
            });
        }
    });

    assert_eq!(
        allowed.load(Ordering::Relaxed),
        BURST as usize,
        "パスが違ってもバケットは 1 個。通る推論はちょうどバースト数"
    );
}

// ---------------------------------------------------------------------------
// ルータ: 429 は推論スロットを消費しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn rejected_requests_never_touch_inference_slots_or_counters() {
    let _g = METRICS_SERIAL.lock().await;
    let before = denno_server::metrics::rate_limit_rejections();
    let (app, st) = app_and_state(1, Some(1));

    let (s, _, text) = send(&app, post_json("/v1/chat/completions", chat_body())).await;
    assert_eq!(s, StatusCode::OK, "バースト内は通る: {text}");
    assert_eq!(st.scheduler.in_flight(), 0, "完走後はスロットが空く");
    assert_eq!(st.scheduler.pending(), 0, "完走後は待ち行列が空く");

    for i in 0..6 {
        let (s, h, text) = send(&app, post_json("/v1/chat/completions", chat_body())).await;
        assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{i} 個目は 429: {text}");
        assert!(retry_after(&h).is_some(), "429 に Retry-After が無い");
        // 拒否はルートより手前で返るので、スケジューラに触らない。
        assert_eq!(st.scheduler.in_flight(), 0, "429 がスロットを掴んだ");
        assert_eq!(st.scheduler.pending(), 0, "429 が待ち行列に入った");
    }

    let after = denno_server::metrics::rate_limit_rejections();
    assert!(
        after >= before + 6,
        "拒否カウンタが増えない: {before} -> {after}"
    );

    // /metrics の系列にも同じ数が出る (ラベル付き counter)。
    let (s, _, text) = send(&app, get("/metrics")).await;
    assert_eq!(s, StatusCode::OK, "/metrics は素通し");
    let line = text
        .lines()
        .find(|l| l.starts_with("denno_ratelimit_rejections_total{reason=\"token_bucket\"}"))
        .unwrap_or_else(|| panic!("/metrics に拒否カウンタの系列が無い"));
    let value: u64 = line.rsplit(' ').next().unwrap().parse().expect("数値");
    assert!(
        value >= after,
        "metrics の値がカウンタより小さい: {value} < {after}"
    );
}

// ---------------------------------------------------------------------------
// ルータ: 監視系の素通し契約
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ops_paths_bypass_the_limiter_and_never_consume_tokens() {
    let (app, _st) = app_and_state(1, Some(1));
    // バケットを使い切る。
    let (s, _, _) = send(&app, post_json("/v1/messages", chat_body())).await;
    assert_eq!(s, StatusCode::OK);
    let (s, _, _) = send(&app, post_json("/v1/messages", chat_body())).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);

    // 素通しパス (末尾スラッシュ違いも同じ) は 429 にならず Retry-After も無い。
    for uri in ["/health", "/ready", "/metrics", "/health/", "/metrics/"] {
        let (s, h, text) = send(&app, get(uri)).await;
        assert_ne!(s, StatusCode::TOO_MANY_REQUESTS, "{uri} が 429: {text}");
        assert!(retry_after(&h).is_none(), "{uri} に Retry-After");
    }

    // 存在しない監視エイリアスも推論扱いしない (429 にしない)。
    for uri in ["/healthz", "/readyz"] {
        let (s, h, _) = send(&app, get(uri)).await;
        assert_ne!(s, StatusCode::TOO_MANY_REQUESTS, "{uri} が 429");
        assert!(retry_after(&h).is_none(), "{uri} に Retry-After");
    }

    // バケットは空のまま (素通しがトークンを補充 / 消費していない)。
    let (s, _, _) = send(&app, post_json("/v1/messages", chat_body())).await;
    assert_eq!(
        s,
        StatusCode::TOO_MANY_REQUESTS,
        "監視系リクエストでバケットが動いた"
    );
}

#[tokio::test]
async fn preflight_options_does_not_consume_a_token() {
    let (app, _st) = app_and_state(1, Some(1));
    let req = Request::builder()
        .method("OPTIONS")
        .uri("/v1/messages")
        .header(header::ORIGIN, "http://localhost:3000")
        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .body(Body::empty())
        .unwrap();
    let (s, h, _) = send(&app, req).await;
    assert_ne!(s, StatusCode::TOO_MANY_REQUESTS, "プリフライトは 429 にしない");
    assert!(retry_after(&h).is_none());

    // プリフライトの後でもバースト 1 はそのまま使える。
    let (s, _, text) = send(&app, post_json("/v1/messages", chat_body())).await;
    assert_eq!(s, StatusCode::OK, "OPTIONS がトークンを消費した: {text}");
}

#[tokio::test]
async fn non_post_methods_do_not_consume_and_never_get_429() {
    let (app, _st) = app_and_state(1, Some(1));
    for (method, uri) in [
        ("GET", "/v1/messages"),
        ("HEAD", "/v1/messages"),
        ("PUT", "/v1/chat/completions"),
        ("DELETE", "/api/chat"),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        let (s, h, text) = send(&app, req).await;
        assert_ne!(
            s,
            StatusCode::TOO_MANY_REQUESTS,
            "{method} {uri} が 429 になった: {text}"
        );
        assert!(retry_after(&h).is_none(), "{method} {uri} に Retry-After");
    }

    // 非 POST はトークンを消費しないので、バースト 1 の POST はまだ通る。
    let (s, _, text) = send(&app, post_json("/v1/messages", chat_body())).await;
    assert_eq!(s, StatusCode::OK, "非 POST がトークンを消費した: {text}");
    let (s, _, _) = send(&app, post_json("/v1/messages", chat_body())).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "POST は従来どおり制限する");
}

#[tokio::test]
async fn forty_two_nine_keeps_header_hygiene_and_cors() {
    let (app, _st) = app_and_state(1, Some(1));
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ORIGIN, "http://127.0.0.1:8080")
        .body(Body::from(chat_body().to_string()))
        .unwrap();
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ORIGIN, "http://127.0.0.1:8080")
        .body(Body::from(chat_body().to_string()))
        .unwrap();
    let (s, h, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        h.get("x-content-type-options").and_then(|v| v.to_str().ok()),
        Some("nosniff"),
        "429 にも nosniff が付く"
    );
    assert_eq!(
        h.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "429 はキャッシュさせない"
    );
    assert_eq!(
        h.get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("http://127.0.0.1:8080"),
        "429 にも CORS ヘッダが付く"
    );
}

#[test]
fn rate_limit_contract_constants_are_stable() {
    assert_eq!(RATE_LIMIT_ERROR_TYPE, "rate_limit_error");
    assert_eq!(RATE_LIMIT_ERROR_CODE, "rate_limit_exceeded");
    assert_eq!(RATE_LIMIT_RPM_ENV, "DENNO_RATE_LIMIT_RPM");
    assert_eq!(RATE_LIMIT_BURST_ENV, "DENNO_RATE_LIMIT_BURST");
    assert!(RATE_LIMIT_INFERENCE_PATHS.contains(&"/v1/messages"));
    assert!(denno_server::ratelimit::is_bypass_path("/metrics"));
    assert!(!denno_server::ratelimit::is_bypass_path("/v1/messages"));
}
