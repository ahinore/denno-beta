//! task 2544: レート制限のバースト境界 (burst=1/2/5)、POST だけがトークンを
//! 消費する契約 (GET / HEAD / OPTIONS は免疫)、429 の `Retry-After >= 1`、
//! 拒否カウンタ (metrics) の増加を固定する。
//!
//! ルータ経由の検査は rpm=1 (1/60 token/sec) にして、テスト実行中の補充を
//! 無視できる条件で行う。sleep は使わない。バケット単体は [`Instant`] を
//! 注入するので実時間に依存しない。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{
    Decision, RateLimitConfig, RateLimiter, TokenBucket, RATE_LIMIT_ERROR_CODE,
    RATE_LIMIT_ERROR_TYPE, RATE_LIMIT_RPM_ENV,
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

fn app_with(rpm: u32, burst: u32) -> Router {
    let limiter = RateLimiter::from_config(RateLimitConfig::new(rpm, Some(burst)));
    denno_server::router_with_rate_limit(state(), CorsConfig::default(), limiter)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn retry_after(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.parse::<u64>().expect("Retry-After は整数秒"))
}

fn request(method: &str, uri: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn post_json(uri: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(chat_body().to_string()))
        .unwrap()
}

fn preflight(uri: &str) -> Request<Body> {
    Request::builder()
        .method("OPTIONS")
        .uri(uri)
        .header(header::ORIGIN, "http://localhost:3000")
        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .body(Body::empty())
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

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// グローバルな拒否カウンタを読むテストは直列化する。
static METRICS_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---------------------------------------------------------------------------
// バケット単体: burst=1/2/5 の境界は厳密 (超過も不足もしない)
// ---------------------------------------------------------------------------

#[test]
fn burst_boundaries_one_two_five_are_exact() {
    let t0 = Instant::now();
    for burst in [1u32, 2, 5] {
        // 60 rpm = 1 token/sec なので、同一時刻では補充は起きない。
        let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(burst)), t0).expect("有効な設定");
        assert!(
            approx(b.available_tokens(t0), burst as f64),
            "burst={burst}"
        );

        for i in 0..burst {
            assert!(
                b.try_acquire_at(t0).is_ok(),
                "burst={burst}: {i} 個目は通る"
            );
        }
        assert!(
            approx(b.available_tokens(t0), 0.0),
            "burst={burst}: 使い切りは 0"
        );
        for _ in 0..5 {
            assert_eq!(
                b.try_acquire_at(t0),
                Err(1),
                "burst={burst}: 容量超過は拒否 (Retry-After 1)"
            );
        }
        // 残高は負に蓄積しない。
        assert!(b.available_tokens(t0) >= 0.0, "burst={burst}: 負の残高");
    }
}

#[test]
fn refill_clamps_to_each_burst_capacity() {
    let t0 = Instant::now();
    for burst in [1u32, 2, 5] {
        // 600 rpm = 10 token/sec で、1 秒放置なら容量を超えて回復しうる。
        let b =
            TokenBucket::new_at(RateLimitConfig::new(600, Some(burst)), t0).expect("有効な設定");
        for _ in 0..burst {
            assert!(b.try_acquire_at(t0).is_ok());
        }
        assert!(approx(
            b.available_tokens(t0 + Duration::from_secs(1)),
            burst as f64
        ));
        // さらに放置しても容量で頭打ち。
        assert!(approx(
            b.available_tokens(t0 + Duration::from_secs(3600)),
            burst as f64
        ));
    }
}

#[test]
fn retry_after_is_never_zero_at_burst_boundary() {
    let t0 = Instant::now();
    for burst in [1u32, 2, 5] {
        let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(burst)), t0).expect("有効な設定");
        for _ in 0..burst {
            assert!(b.try_acquire_at(t0).is_ok());
        }
        match b.try_acquire_at(t0) {
            Ok(()) => panic!("burst={burst}: 容量超過を通した"),
            Err(secs) => assert!(secs >= 1, "burst={burst}: Retry-After が 0: {secs}"),
        }
    }
}

// ---------------------------------------------------------------------------
// ルータ: burst=1/2/5 でちょうどバースト数だけ通り、次が 429
// ---------------------------------------------------------------------------

#[tokio::test]
async fn router_allows_exactly_burst_then_429_with_retry_after() {
    let _g = METRICS_SERIAL.lock().await;
    for burst in [1u32, 2, 5] {
        // rpm=1 (1/60 token/sec) なので実時間の数 ms では補充されない。
        let app = app_with(1, burst);
        for i in 0..burst {
            let (s, h, text) = send(&app, post_json("/v1/messages")).await;
            assert_eq!(s, StatusCode::OK, "burst={burst}: {i} 個目は通る: {text}");
            assert!(
                retry_after(&h).is_none(),
                "burst={burst}: 成功に Retry-After を付けない"
            );
        }

        let (s, h, text) = send(&app, post_json("/v1/messages")).await;
        assert_eq!(
            s,
            StatusCode::TOO_MANY_REQUESTS,
            "burst={burst}: 次は 429: {text}"
        );
        let secs = retry_after(&h).expect("429 に Retry-After が無い");
        assert!(secs >= 1, "burst={burst}: Retry-After が 0: {secs}");

        let v: Value = serde_json::from_str(&text).expect("429 は JSON");
        assert_eq!(v["error"]["type"], RATE_LIMIT_ERROR_TYPE);
        assert_eq!(v["error"]["code"], RATE_LIMIT_ERROR_CODE);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains(RATE_LIMIT_RPM_ENV),
            "burst={burst}: message に env 名が無い: {v}"
        );
    }
}

#[tokio::test]
async fn burst_is_shared_across_inference_protocols() {
    let _g = METRICS_SERIAL.lock().await;
    // burst=2 を /v1/messages → /v1/chat/completions → /api/chat と跨いで消費する。
    let app = app_with(1, 2);
    let (s, _, text) = send(&app, post_json("/v1/messages")).await;
    assert_eq!(s, StatusCode::OK, "{text}");
    let (s, _, text) = send(&app, post_json("/v1/chat/completions")).await;
    assert_eq!(s, StatusCode::OK, "{text}");

    // 3 個目はプロトコルが違っても同じバケットで拒否される。
    for uri in ["/api/chat", "/v1/completions", "/v1/messages"] {
        let (s, h, text) = send(&app, post_json(uri)).await;
        assert_eq!(
            s,
            StatusCode::TOO_MANY_REQUESTS,
            "{uri} が 429 でない: {text}"
        );
        let secs = retry_after(&h).expect("Retry-After が無い");
        assert!(secs >= 1, "{uri}: Retry-After が 0: {secs}");
    }
}

// ---------------------------------------------------------------------------
// POST だけがトークンを消費する (GET / HEAD / OPTIONS は免疫)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_post_methods_never_consume_and_never_get_429() {
    let _g = METRICS_SERIAL.lock().await;
    for burst in [1u32, 2, 5] {
        let app = app_with(1, burst);

        // 推論パスへの GET / HEAD / OPTIONS をバースト数より多く投げても 429 に
        // ならず、トークンも消費しない。
        for _ in 0..(burst + 3) {
            for (method, uri) in [
                ("GET", "/v1/messages"),
                ("HEAD", "/v1/messages"),
                ("GET", "/v1/chat/completions"),
                ("HEAD", "/api/chat"),
            ] {
                let (s, h, text) = send(&app, request(method, uri)).await;
                assert_ne!(
                    s,
                    StatusCode::TOO_MANY_REQUESTS,
                    "burst={burst}: {method} {uri} が 429: {text}"
                );
                assert!(
                    retry_after(&h).is_none(),
                    "burst={burst}: {method} {uri} に Retry-After"
                );
            }
        }

        // 非 POST で枯らせていないので、POST はバースト数ちょうど通る。
        for i in 0..burst {
            let (s, _, text) = send(&app, post_json("/v1/messages")).await;
            assert_eq!(
                s,
                StatusCode::OK,
                "burst={burst}: 非 POST がトークンを消費した ({i} 個目): {text}"
            );
        }
        let (s, _, _) = send(&app, post_json("/v1/messages")).await;
        assert_eq!(
            s,
            StatusCode::TOO_MANY_REQUESTS,
            "burst={burst}: POST は制限する"
        );
    }
}

#[tokio::test]
async fn preflight_options_is_immune_after_bucket_is_empty() {
    let _g = METRICS_SERIAL.lock().await;
    let app = app_with(1, 1);
    // バケットを使い切る。
    let (s, _, text) = send(&app, post_json("/v1/messages")).await;
    assert_eq!(s, StatusCode::OK, "{text}");
    let (s, _, _) = send(&app, post_json("/v1/messages")).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);

    // 空でもプリフライトは 429 にならず、トークンも補充/消費しない。
    for _ in 0..5 {
        let (s, h, text) = send(&app, preflight("/v1/messages")).await;
        assert_ne!(
            s,
            StatusCode::TOO_MANY_REQUESTS,
            "プリフライトが 429: {text}"
        );
        assert!(retry_after(&h).is_none(), "プリフライトに Retry-After");
    }
    // バケットは空のまま (プリフライトで枠が復活しない)。
    let (s, _, _) = send(&app, post_json("/v1/messages")).await;
    assert_eq!(
        s,
        StatusCode::TOO_MANY_REQUESTS,
        "プリフライトでバケットが動いた"
    );
}

// ---------------------------------------------------------------------------
// metrics: 429 のたびに拒否カウンタが増える
// ---------------------------------------------------------------------------

#[tokio::test]
async fn each_429_increments_the_rejection_counter() {
    let _g = METRICS_SERIAL.lock().await;
    let before = denno_server::metrics::rate_limit_rejections();
    let app = app_with(1, 2);

    // バースト 2 は通る (カウンタは動かない)。
    for _ in 0..2 {
        let (s, _, text) = send(&app, post_json("/v1/chat/completions")).await;
        assert_eq!(s, StatusCode::OK, "{text}");
    }
    assert_eq!(
        denno_server::metrics::rate_limit_rejections(),
        before,
        "成功リクエストで拒否カウンタが動いた"
    );

    // 429 を 4 回。拒否ごとに 1 増える。
    for i in 0..4u64 {
        let (s, _, text) = send(&app, post_json("/v1/chat/completions")).await;
        assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{i} 個目: {text}");
        assert!(
            denno_server::metrics::rate_limit_rejections() >= before + i + 1,
            "拒否カウンタが増えない ({i} 個目)"
        );
    }
    let after = denno_server::metrics::rate_limit_rejections();
    assert!(after >= before + 4, "拒否カウンタ: {before} -> {after}");

    // /metrics の系列にも同じ値が出る。
    let (s, _, text) = send(&app, request("GET", "/metrics")).await;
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
// 拒否はトークンを消費しない (同じ瞬間の連続拒否で残高が動かない)
// ---------------------------------------------------------------------------

#[test]
fn repeated_denials_do_not_move_the_balance() {
    let t0 = Instant::now();
    let limiter = RateLimiter::from_config_at(RateLimitConfig::new(60, Some(2)), t0);
    assert_eq!(limiter.check_at("/v1/messages", t0), Decision::Allow);
    assert_eq!(limiter.check_at("/v1/messages", t0), Decision::Allow);

    let denied = Arc::new(AtomicU64::new(0));
    for _ in 0..100 {
        match limiter.check_at("/v1/messages", t0) {
            Decision::Deny { retry_after_secs } => {
                assert!(retry_after_secs >= 1);
                denied.fetch_add(1, Ordering::Relaxed);
            }
            Decision::Allow => panic!("空のバケットで通した"),
        }
    }
    assert_eq!(denied.load(Ordering::Relaxed), 100);
    // 拒否だけでは枠は戻らない。
    assert_eq!(
        limiter.check_at("/v1/messages", t0),
        Decision::Deny {
            retry_after_secs: 1
        }
    );
}
