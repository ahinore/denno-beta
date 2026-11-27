//! task 2059: トークンバケットのバースト既定値 (burst=0)、補充の容量クランプ、
//! バケット状態の分離/共有、高いキー多様性での有界性、同時アクセスの整合性を
//! 突く追加テスト。
//!
//! 実装 (`denno_server::ratelimit`) はクライアントキーごとの表を持たない
//! **単一のグローバルバケット** なので、「キー分離」「キー表の有界性」「キー
//! エビクション」は次の形で検証する:
//!
//! - 独立に作った [`RateLimiter`] 同士は状態を共有しない (別バケット)。
//! - [`RateLimiter::clone`] は同じバケットを共有する (クローンを増やしても
//!   許可枠は増えない = エビクションで枠が復活しない)。
//! - どれだけ多様なリクエストを同一時刻に投げても、許可数はバースト容量で
//!   頭打ちになり、トークンは負に蓄積しない (状態は O(1))。
//!
//! 時刻は [`Instant`] を注入するので実時間に依存せず、sleep も使わない。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{
    Decision, RateLimitConfig, RateLimiter, TokenBucket, RATE_LIMIT_BURST_ENV,
    RATE_LIMIT_INFERENCE_PATHS, RATE_LIMIT_RPM_ENV,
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
    let engine = Arc::new(std::sync::Mutex::new(engine));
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

fn app_with(rpm: u32, burst: Option<u32>) -> Router {
    let limiter = RateLimiter::from_config(RateLimitConfig::new(rpm, burst));
    denno_server::router_with_rate_limit(state(), CorsConfig::default(), limiter)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn retry_after(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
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

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

// ---------------------------------------------------------------------------
// burst=0 (省略と同じ既定値に落ちる)
// ---------------------------------------------------------------------------

#[test]
fn burst_zero_falls_back_to_one_second_of_rpm_with_a_floor_of_one() {
    // 既定バースト = max(1, rpm / 60)。0 は「未指定」と同じ扱い。
    for (rpm, expected) in [
        (1u32, 1u32),
        (59, 1),
        (60, 1),
        (119, 1),
        (120, 2),
        (600, 10),
    ] {
        let cfg = RateLimitConfig::new(rpm, Some(0));
        assert_eq!(cfg.burst, expected, "rpm={rpm} の既定バースト");
        assert_eq!(
            cfg,
            RateLimitConfig::new(rpm, None),
            "rpm={rpm}: burst=0 と未指定は同じ"
        );
        assert!(cfg.is_enabled());
        assert_eq!(cfg.per_second(), rpm as f64 / 60.0);
    }

    // 文字列経由 (env 相当) でも 0 は既定値。
    assert_eq!(
        RateLimitConfig::parse(Some("120"), Some("0")),
        RateLimitConfig::new(120, None)
    );
    assert_eq!(
        RateLimitConfig::parse(Some("120"), Some("")),
        RateLimitConfig::new(120, None)
    );
    assert_eq!(
        RateLimitConfig::parse(Some("120"), Some("   ")),
        RateLimitConfig::new(120, None)
    );
    assert_eq!(
        RateLimitConfig::parse(Some("120"), Some("abc")),
        RateLimitConfig::new(120, None)
    );
    // 明示の正のバーストはそのまま。
    assert_eq!(RateLimitConfig::parse(Some("120"), Some("7")).burst, 7);

    // rpm=0 はバースト指定に関わらず無効。
    for burst in [None, Some(0), Some(5)] {
        let cfg = RateLimitConfig::new(0, burst);
        assert_eq!(cfg, RateLimitConfig::DISABLED, "rpm=0 は無効");
        assert!(!cfg.is_enabled());
        assert!(TokenBucket::new_at(cfg, Instant::now()).is_none());
        assert!(!RateLimiter::from_config(cfg).is_enabled());
    }
}

#[test]
fn burst_zero_config_limits_to_the_default_burst() {
    let t0 = Instant::now();
    // 120 rpm = 2 token/sec、burst=0 → 既定 2。
    let b = TokenBucket::new_at(RateLimitConfig::new(120, Some(0)), t0).expect("有効");
    assert!(approx(b.available_tokens(t0), 2.0));
    assert!(b.try_acquire_at(t0).is_ok());
    assert!(b.try_acquire_at(t0).is_ok());
    assert_eq!(
        b.try_acquire_at(t0),
        Err(1),
        "既定バースト 2 を超えたら拒否"
    );
    assert!(approx(b.available_tokens(t0), 0.0));

    // 1 rpm → 既定 1 (最低 1 のフロア)。
    let b = TokenBucket::new_at(RateLimitConfig::new(1, Some(0)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    assert_eq!(b.try_acquire_at(t0), Err(60), "1/60 per sec の不足 1 token");
}

#[tokio::test]
async fn burst_zero_route_allows_exactly_the_default_burst() {
    // 120 rpm = 2/sec、burst=0 → 2。実時間の数 ms では 3 個目は回復しない。
    let app = app_with(120, Some(0));
    for i in 0..2 {
        let (s, h, text) = send(&app, post_json("/v1/messages", chat_body())).await;
        assert_eq!(s, StatusCode::OK, "{i} 個目は既定バースト内: {text}");
        assert!(retry_after(&h).is_none(), "成功に Retry-After を付けない");
    }
    let (s, h, text) = send(&app, post_json("/v1/messages", chat_body())).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "3 個目は 429: {text}");
    let secs: u64 = retry_after(&h)
        .expect("429 に Retry-After が無い")
        .parse()
        .expect("Retry-After は数値");
    assert!(secs >= 1, "Retry-After は 0 にしない: {secs}");
    let v: Value = serde_json::from_str(&text).expect("429 は JSON");
    assert_eq!(v["error"]["type"], "rate_limit_error");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains(RATE_LIMIT_RPM_ENV),
        "message に env 名が無い: {v}"
    );
}

// ---------------------------------------------------------------------------
// 補充は容量 (バースト) で頭打ち
// ---------------------------------------------------------------------------

#[test]
fn refill_clamps_to_burst_capacity_and_never_accumulates() {
    let t0 = Instant::now();
    // 600 rpm = 10 token/sec、バースト 5。
    let b = TokenBucket::new_at(RateLimitConfig::new(600, Some(5)), t0).expect("有効");

    // 初期値は容量。
    assert!(approx(b.available_tokens(t0), 5.0));
    for _ in 0..5 {
        assert!(b.try_acquire_at(t0).is_ok());
    }
    assert!(approx(b.available_tokens(t0), 0.0));

    // +1 秒で 10 token ぶん回復しうるが、容量 5 で頭打ち。
    assert!(approx(b.available_tokens(t0 + Duration::from_secs(1)), 5.0));
    // さらに放置しても増えない (何度呼んでも同じ)。
    for _ in 0..3 {
        assert!(approx(
            b.available_tokens(t0 + Duration::from_secs(10)),
            5.0
        ));
    }

    // 1 個取った直後の残は 4。以後の判定に持ち越し超過は無い。
    assert!(b.try_acquire_at(t0 + Duration::from_secs(10)).is_ok());
    assert!(approx(
        b.available_tokens(t0 + Duration::from_secs(10)),
        4.0
    ));
    // 長時間放置しても容量ちょうどまでしか回復しない。
    assert!(approx(
        b.available_tokens(t0 + Duration::from_secs(3600)),
        5.0
    ));

    // 使い切れば再び拒否。10 token/sec なら不足 1 token は 1 秒 (切り上げ)。
    for _ in 0..5 {
        assert!(b.try_acquire_at(t0 + Duration::from_secs(3600)).is_ok());
    }
    assert_eq!(
        b.try_acquire_at(t0 + Duration::from_secs(3600)),
        Err(1),
        "0.1 秒ぶんの不足でも Retry-After は 1 秒に丸める"
    );
}

#[test]
fn refill_after_partial_wait_is_not_lost() {
    let t0 = Instant::now();
    // 60 rpm = 1 token/sec、バースト 2。
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(2)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    assert!(b.try_acquire_at(t0).is_ok());
    assert_eq!(b.try_acquire_at(t0), Err(1));

    // 0.4 秒観測 (0.4 token) → 状態は 0.4 まで進む。追加 0.6 秒で 1 token。
    assert!(approx(
        b.available_tokens(t0 + Duration::from_millis(400)),
        0.4
    ));
    assert_eq!(
        b.try_acquire_at(t0 + Duration::from_millis(999)),
        Err(1),
        "0.999 token ではまだ足りない"
    );
    assert!(
        b.try_acquire_at(t0 + Duration::from_millis(1000)).is_ok(),
        "合計 1 秒ぶんで通る"
    );
}

// ---------------------------------------------------------------------------
// バケット状態の分離 (独立インスタンス) と共有 (clone)
// ---------------------------------------------------------------------------

#[test]
fn independently_created_limiters_do_not_share_state() {
    let t0 = Instant::now();
    let cfg = RateLimitConfig::new(60, Some(2));
    let a = RateLimiter::from_config_at(cfg, t0);
    let b = RateLimiter::from_config_at(cfg, t0);

    // a を使い切っても b は満タンのまま。
    for _ in 0..2 {
        assert_eq!(a.check_at("/v1/messages", t0), Decision::Allow);
    }
    assert_eq!(
        a.check_at("/v1/messages", t0),
        Decision::Deny {
            retry_after_secs: 1
        }
    );
    for _ in 0..2 {
        assert_eq!(b.check_at("/v1/messages", t0), Decision::Allow);
    }
    assert_eq!(
        b.check_at("/v1/messages", t0),
        Decision::Deny {
            retry_after_secs: 1
        }
    );
}

#[test]
fn clones_share_one_bucket_and_churn_does_not_add_allowance() {
    let t0 = Instant::now();
    let cfg = RateLimitConfig::new(60, Some(3));
    let limiter = RateLimiter::from_config_at(cfg, t0);

    // 1000 個のクローンを「作っては捨てる」しても許可枠は増えない。
    // (キー表を持たないので、キーの出入りで枠が復活する経路が無い)
    let mut allowed = 0u32;
    let mut denied = 0u32;
    for _ in 0..1000 {
        let clone = limiter.clone();
        match clone.check_at("/v1/chat/completions", t0) {
            Decision::Allow => allowed += 1,
            Decision::Deny { retry_after_secs } => {
                assert!(retry_after_secs >= 1, "Retry-After は 1 以上");
                denied += 1;
            }
        }
    }
    assert_eq!(allowed, 3, "クローンを増やしてもバースト 3 のまま");
    assert_eq!(denied, 997);

    // 元の limiter も空になっている (同じ Arc)。
    assert_eq!(
        limiter.check_at("/api/chat", t0),
        Decision::Deny {
            retry_after_secs: 1
        }
    );
}

// ---------------------------------------------------------------------------
// 高いキー多様性でも状態は有界 (単一バケットなので許可数は burst で頭打ち)
// ---------------------------------------------------------------------------

#[test]
fn high_key_cardinality_stays_bounded_and_tokens_never_go_negative() {
    let t0 = Instant::now();
    let cfg = RateLimitConfig::new(60, Some(4));
    let b = TokenBucket::new_at(cfg, t0).expect("有効");

    // 1 万件の「多様なキー」に相当する要求を同一時刻に投げる。実装はキーを
    // 持たないため、許可数はバースト 4 を超えず、状態は 0 で下げ止まる。
    let mut allowed = 0u32;
    for i in 0..10_000u32 {
        // パスを巡回させても単一バケットを共有する。
        let path = RATE_LIMIT_INFERENCE_PATHS[(i as usize) % RATE_LIMIT_INFERENCE_PATHS.len()];
        assert!(denno_server::ratelimit::is_inference_path(path));
        match b.try_acquire_at(t0) {
            Ok(()) => allowed += 1,
            Err(secs) => assert_eq!(secs, 1),
        }
    }
    assert_eq!(allowed, 4, "キー数によらず許可はバースト容量まで");
    assert!(approx(b.available_tokens(t0), 0.0), "負に蓄積しない");
    // 放置後も容量ちょうどまでしか回復しない。
    assert!(approx(
        b.available_tokens(t0 + Duration::from_secs(3600)),
        4.0
    ));
}

// ---------------------------------------------------------------------------
// 同時アクセス: 固定時刻なら許可数は厳密にバースト容量
// ---------------------------------------------------------------------------

#[test]
fn concurrent_acquires_at_one_instant_allow_exactly_burst() {
    const THREADS: usize = 16;
    const PER_THREAD: usize = 64;

    for burst in [1u32, 3, 7] {
        let t0 = Instant::now();
        let limiter = RateLimiter::from_config_at(RateLimitConfig::new(60, Some(burst)), t0);
        let barrier = Arc::new(Barrier::new(THREADS));
        let allowed = Arc::new(AtomicU64::new(0));
        let denied = Arc::new(AtomicU64::new(0));
        let bad_retry = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let limiter = limiter.clone();
            let barrier = barrier.clone();
            let allowed = allowed.clone();
            let denied = denied.clone();
            let bad_retry = bad_retry.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..PER_THREAD {
                    let path = RATE_LIMIT_INFERENCE_PATHS[i % RATE_LIMIT_INFERENCE_PATHS.len()];
                    match limiter.check_at(path, t0) {
                        Decision::Allow => {
                            allowed.fetch_add(1, Ordering::Relaxed);
                        }
                        Decision::Deny { retry_after_secs } => {
                            denied.fetch_add(1, Ordering::Relaxed);
                            if retry_after_secs < 1 {
                                bad_retry.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("スレッドが panic した");
        }

        let total = (THREADS * PER_THREAD) as u64;
        assert_eq!(
            allowed.load(Ordering::Relaxed),
            burst as u64,
            "burst={burst}: 同時でも許可は厳密にバースト容量"
        );
        assert_eq!(denied.load(Ordering::Relaxed), total - burst as u64);
        assert_eq!(
            bad_retry.load(Ordering::Relaxed),
            0,
            "Retry-After は常に 1 以上"
        );
        // 全員が同じ時刻なので状態は空のまま。
        assert_eq!(
            limiter.check_at("/v1/messages", t0),
            Decision::Deny {
                retry_after_secs: 1
            }
        );
    }
}

#[test]
fn concurrent_denials_do_not_consume_tokens() {
    let t0 = Instant::now();
    let limiter = RateLimiter::from_config_at(RateLimitConfig::new(60, Some(2)), t0);
    // バケットを空にしてから、拒否だけを同時に叩く。
    assert_eq!(limiter.check_at("/v1/messages", t0), Decision::Allow);
    assert_eq!(limiter.check_at("/v1/messages", t0), Decision::Allow);
    assert_eq!(
        limiter.check_at("/v1/messages", t0),
        Decision::Deny {
            retry_after_secs: 1
        }
    );

    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let limiter = limiter.clone();
        let barrier = barrier.clone();
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for _ in 0..100 {
                assert_eq!(
                    limiter.check_at("/v1/messages", t0),
                    Decision::Deny {
                        retry_after_secs: 1
                    }
                );
            }
        }));
    }
    for h in handles {
        h.join().expect("スレッドが panic した");
    }

    // 拒否はトークンを消費しないので、空のバケットは空のまま。
    assert_eq!(
        limiter.check_at("/v1/messages", t0),
        Decision::Deny {
            retry_after_secs: 1
        }
    );
}

// ---------------------------------------------------------------------------
// 429 の Retry-After は常に非ゼロ (境界 rpm)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn retry_after_is_non_zero_even_at_minimal_rpm() {
    // 1 rpm = 1/60 token/sec、バースト 1 → 不足 1 token は 60 秒。
    let app = app_with(1, Some(1));
    let (s, _, text) = send(&app, post_json("/v1/chat/completions", chat_body())).await;
    assert_eq!(s, StatusCode::OK, "1 個目は通る: {text}");

    let (s, h, text) = send(&app, post_json("/v1/chat/completions", chat_body())).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "2 個目は 429: {text}");
    let raw = retry_after(&h).expect("Retry-After が無い");
    let secs: u64 = raw.parse().expect("Retry-After は数値");
    assert_eq!(secs, 60, "不足 1 token / (1/60 per sec) = 60 秒");
    assert_eq!(
        h.get_all(header::RETRY_AFTER).iter().count(),
        1,
        "Retry-After は 1 個だけ"
    );
}

#[test]
fn disabled_env_configuration_is_reported_by_constants() {
    // env 名の固定 (ドキュメント/運用との契約)。
    assert_eq!(RATE_LIMIT_RPM_ENV, "DENNO_RATE_LIMIT_RPM");
    assert_eq!(RATE_LIMIT_BURST_ENV, "DENNO_RATE_LIMIT_BURST");
    assert_eq!(
        RateLimitConfig::parse(None, None),
        RateLimitConfig::DISABLED
    );
    assert_eq!(
        RateLimitConfig::parse(Some("0"), Some("9")),
        RateLimitConfig::DISABLED
    );
    assert_eq!(
        RateLimitConfig::parse(Some("-1"), Some("9")),
        RateLimitConfig::DISABLED
    );
}
