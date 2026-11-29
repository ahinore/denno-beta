//! task 3146: レート制限の `Retry-After` 形式 (厳密な正の整数秒)、バースト補充の
//! 精度、同時バースト競合、巨大経過時間での整数オーバーフロー、そして
//! 「キー別ではなくグローバル 1 バケット」という公平性の契約を監査する。
//!
//! 既存の監査 (931 / 1826 / 2544 / 2941) は境界値と基本契約を固定している。
//! 本ファイルは重複を避け、次の 5 点だけを追加で固定する:
//!
//! 1. `Retry-After` は全プロトコルの 429 で「先頭 0 なしの ASCII 数字のみ」で
//!    あり、ボディの `retry after Ns` と一致し、0 や小数を出さない。
//! 2. 補充は 1 秒未満の端数でも切り捨て・切り上げの誤差なく、ちょうど取れる
//!    個数だけ通す (rpm=60/600 の分数レート)。
//! 3. 同一瞬間に多数スレッドが競合しても通るのはちょうど残トークン数。
//! 4. 巨大な経過時間 (10 年) でも残高は容量で頭打ち、`Retry-After` は有限で
//!    正、panic・飽和キャストの異常なし。rpm=u32::MAX でも同じ。
//! 5. レート制限はキー別に分離されない (グローバル 1 バケット)。別々の
//!    `Authorization` を持つリクエストも同じバケットを共有する。
//!
//! ルータ経由の検査は補充を無視できるよう rpm=1 (1/60 token/sec) を基本にする。
//! sleep は使わず、バケット単体は `Instant` を注入する `*_at` API だけで測る。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{
    too_many_requests_response, Decision, RateLimitConfig, RateLimiter, TokenBucket,
    RATE_LIMIT_ERROR_CODE, RATE_LIMIT_ERROR_TYPE,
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

fn chat_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 2,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn post_json_with_key(uri: &str, key: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, format!("Bearer {key}"))
        .body(Body::from(chat_body().to_string()))
        .unwrap()
}

/// `Retry-After` の生の文字列 (ヘッダが無ければ None)。
fn retry_after_raw(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::RETRY_AFTER)
        .map(|v| v.to_str().expect("Retry-After は可視 ASCII").to_string())
}

/// 厳密な「正の整数秒」形式か。先頭 0 なし・ASCII 数字のみ・空でない。
fn is_strict_positive_integer(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| b.is_ascii_digit())
        && s.as_bytes()[0] != b'0'
}

fn parse_retry_after_u64(headers: &HeaderMap) -> u64 {
    let raw = retry_after_raw(headers).expect("429 には Retry-After が必要");
    assert!(
        is_strict_positive_integer(&raw),
        "Retry-After が正の整数秒の形式でない: {raw:?}"
    );
    raw.parse::<u64>().expect("u64 として読める")
}

/// ボディの `retry after Ns` を取り出す。
fn body_retry_after_secs(body: &str) -> Option<u64> {
    let marker = "retry after ";
    let start = body.find(marker)? + marker.len();
    let rest = &body[start..];
    let end = rest.find('s')?;
    rest[..end].parse::<u64>().ok()
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

// ---------------------------------------------------------------------------
// 1. Retry-After ヘッダ形式: 全プロトコルで厳密な正の整数秒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn retry_after_header_is_strict_positive_integer_on_all_protocols() {
    for uri in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        // rpm=1 は 1/60 token/sec。テスト実行中の補充は実質ゼロ。
        // バケットはアプリごとに独立なので、プロトコル毎に作り直す。
        let app = app_with(1, 1);

        // 1 個目は通る。
        let (status, headers, _) = send(&app, post_json_with_key(uri, "k")).await;
        assert_eq!(status, StatusCode::OK, "{uri}: 1 個目は通る");
        assert!(
            retry_after_raw(&headers).is_none(),
            "{uri}: 200 に Retry-After を付けない"
        );

        // 2 個目は 429 + 厳密な整数秒の Retry-After。
        let (status, headers, body) = send(&app, post_json_with_key(uri, "k")).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{uri}: 2 個目は 429");

        let raw = retry_after_raw(&headers).unwrap_or_else(|| panic!("{uri}: Retry-After 欠落"));
        assert!(
            is_strict_positive_integer(&raw),
            "{uri}: Retry-After は先頭 0 なしの ASCII 数字のみ: {raw:?}"
        );
        assert!(!raw.contains('.'), "{uri}: 小数を出さない: {raw:?}");
        assert!(!raw.contains('+'), "{uri}: 符号を出さない: {raw:?}");
        assert!(!raw.contains(' '), "{uri}: 空白を出さない: {raw:?}");
        let secs = raw.parse::<u64>().unwrap();
        assert!(secs >= 1, "{uri}: 0 秒は出さない: {secs}");

        // ボディのメッセージと一致する (ヘッダとボディの二重管理のずれ検出)。
        assert_eq!(
            body_retry_after_secs(&body),
            Some(secs),
            "{uri}: ボディの retry after とヘッダが一致しない: {body}"
        );

        // rpm=1 は 60 秒で 1 token。使い切った直後の不足はちょうど 60 秒。
        assert_eq!(secs, 60, "{uri}: rpm=1 の Retry-After は 60 秒");
    }
}

#[tokio::test]
async fn retry_after_header_never_emits_zero_or_fractional_seconds() {
    // 直接 429 応答を作る経路 (middleware を経由しない) も同じ契約。
    for (input, expected) in [(0u64, 1u64), (1, 1), (2, 2), (7, 7), (3600, 3600)] {
        let resp = too_many_requests_response(input);
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let raw = retry_after_raw(resp.headers()).expect("Retry-After が必要");
        assert!(
            is_strict_positive_integer(&raw),
            "input={input}: 正の整数秒の形式でない: {raw:?}"
        );
        assert_eq!(raw.parse::<u64>().unwrap(), expected, "input={input}");

        // ボディは OpenAI 形式の封筒で、type/code は既存の契約どおり。
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).expect("JSON ボディ");
        assert_eq!(body["error"]["type"], RATE_LIMIT_ERROR_TYPE);
        assert_eq!(body["error"]["code"], RATE_LIMIT_ERROR_CODE);
        assert_eq!(
            body_retry_after_secs(&body.to_string()),
            Some(expected),
            "ボディの retry after がヘッダと一致しない: {body}"
        );
    }
}

#[test]
fn retry_after_is_ceiled_not_truncated_for_fractional_rates() {
    let t0 = Instant::now();
    // rpm=7 => 7/60 token/sec。不足 1 token は 60/7 = 8.57 秒 → 切り上げ 9。
    let b = TokenBucket::new_at(RateLimitConfig::new(7, Some(1)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    assert_eq!(b.try_acquire_at(t0), Err(9), "切り捨て (8) ではなく切り上げ (9)");

    // rpm=90 => 1.5 token/sec。不足 1 token は 0.667 秒 → 1 に丸める。
    let b = TokenBucket::new_at(RateLimitConfig::new(90, Some(1)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    assert_eq!(b.try_acquire_at(t0), Err(1), "0.667 秒は 1 秒へ");

    // rpm=120 => 2 token/sec。2 token 使い切って 1 個だけ補充される境界。
    let b = TokenBucket::new_at(RateLimitConfig::new(120, Some(2)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    assert!(b.try_acquire_at(t0).is_ok());
    let t_half = t0 + Duration::from_millis(500);
    assert!(b.try_acquire_at(t_half).is_ok(), "0.5 秒で 1 token 補充");
    assert_eq!(b.try_acquire_at(t_half), Err(1), "同じ瞬間の 2 個目は不足");
}

// ---------------------------------------------------------------------------
// 2. 補充の精度: 端数でも「ちょうど取れる個数」だけ通す
// ---------------------------------------------------------------------------

#[test]
fn replenishment_is_exact_at_one_second_boundary() {
    let t0 = Instant::now();
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(1)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());

    // 1 秒ちょうど: elapsed = 1.0 が f64 で正確なので 1 token が戻り通る。
    let t1 = t0 + Duration::from_secs(1);
    assert!(b.try_acquire_at(t1).is_ok(), "1 秒ちょうどで 1 token 補充");
    assert_eq!(b.try_acquire_at(t1), Err(1), "同じ瞬間の 2 個目は不足");

    // 1 秒の手前 (999ms) は不足のまま、Retry-After は 1。
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(1)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    let t999 = t0 + Duration::from_millis(999);
    assert_eq!(b.try_acquire_at(t999), Err(1), "999ms では 1 token に届かない");
}

#[test]
fn fractional_replenishment_accumulates_without_drift() {
    let t0 = Instant::now();
    // rpm=600 => 10 token/sec、バースト 10。
    let b = TokenBucket::new_at(RateLimitConfig::new(600, Some(10)), t0).expect("有効");
    for i in 0..10 {
        assert!(b.try_acquire_at(t0).is_ok(), "{i} 個目");
    }
    assert!(approx(b.available_tokens(t0), 0.0));

    // +250ms => 2.5 token 補充。通るのは 2 個だけ (3 個目は 0.5 不足)。
    let t250 = t0 + Duration::from_millis(250);
    assert!(b.try_acquire_at(t250).is_ok(), "補充後の 1 個目");
    assert!(b.try_acquire_at(t250).is_ok(), "補充後の 2 個目");
    assert_eq!(b.try_acquire_at(t250), Err(1), "0.5 token では 3 個目は通らない");
    assert!(
        approx(b.available_tokens(t250), 0.5),
        "残高は 0.5 (端数を捨てない): {}",
        b.available_tokens(t250)
    );

    // さらに +250ms (合計 500ms) => 0.5 + 2.5 = 3.0。ちょうど 3 個通る。
    let t500 = t0 + Duration::from_millis(500);
    for i in 0..3 {
        assert!(b.try_acquire_at(t500).is_ok(), "500ms 後の {i} 個目");
    }
    assert_eq!(b.try_acquire_at(t500), Err(1), "4 個目は通らない");
    assert!(approx(b.available_tokens(t500), 0.0));
}

#[test]
fn long_idle_refill_saturates_at_burst_capacity() {
    let t0 = Instant::now();
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(4)), t0).expect("有効");
    for _ in 0..4 {
        assert!(b.try_acquire_at(t0).is_ok());
    }
    // 1 時間放置しても容量 4 で頭打ち (超過しない)。
    let tokens = b.available_tokens(t0 + Duration::from_secs(3600));
    assert!(approx(tokens, 4.0), "容量で頭打ち: {tokens}");
    for _ in 0..4 {
        assert!(b.try_acquire_at(t0 + Duration::from_secs(3600)).is_ok());
    }
    assert_eq!(
        b.try_acquire_at(t0 + Duration::from_secs(3600)),
        Err(1),
        "容量を超えて通さない"
    );
}

// ---------------------------------------------------------------------------
// 3. 同時バースト競合: 同一瞬間に通るのはちょうど残トークン数
// ---------------------------------------------------------------------------

#[test]
fn concurrent_contention_allows_exactly_burst_at_one_instant() {
    const BURST: u32 = 13;
    const THREADS: usize = 64;
    let t0 = Instant::now();
    let bucket = Arc::new(TokenBucket::new_at(RateLimitConfig::new(1, Some(BURST)), t0).expect("有効"));
    let barrier = Arc::new(Barrier::new(THREADS));
    let allowed = Arc::new(AtomicUsize::new(0));
    let denied_zero = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|s| {
        for _ in 0..THREADS {
            let bucket = bucket.clone();
            let barrier = barrier.clone();
            let allowed = allowed.clone();
            let denied_zero = denied_zero.clone();
            s.spawn(move || {
                barrier.wait();
                match bucket.try_acquire_at(t0) {
                    Ok(()) => {
                        allowed.fetch_add(1, Ordering::SeqCst);
                    }
                    Err(secs) => {
                        if secs == 0 {
                            denied_zero.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }
            });
        }
    });

    assert_eq!(
        allowed.load(Ordering::SeqCst),
        BURST as usize,
        "通った数はちょうどバースト数"
    );
    assert_eq!(
        denied_zero.load(Ordering::SeqCst),
        0,
        "拒否の Retry-After に 0 を返さない"
    );
    assert!(approx(bucket.available_tokens(t0), 0.0), "残高は 0 (負にしない)");
}

#[test]
fn concurrent_refill_window_allows_only_replenished_tokens() {
    const THREADS: usize = 16;
    let t0 = Instant::now();
    // rpm=60 => 1 token/sec、バースト 5。
    let bucket = Arc::new(TokenBucket::new_at(RateLimitConfig::new(60, Some(5)), t0).expect("有効"));
    // まず 5 個を使い切る。
    for _ in 0..5 {
        assert!(bucket.try_acquire_at(t0).is_ok());
    }

    // 2 秒後の同一瞬間に 16 スレッドが競合 → 補充は 2 token だけ。
    let t2 = t0 + Duration::from_secs(2);
    let barrier = Arc::new(Barrier::new(THREADS));
    let allowed = Arc::new(AtomicUsize::new(0));

    std::thread::scope(|s| {
        for _ in 0..THREADS {
            let bucket = bucket.clone();
            let barrier = barrier.clone();
            let allowed = allowed.clone();
            s.spawn(move || {
                barrier.wait();
                if bucket.try_acquire_at(t2).is_ok() {
                    allowed.fetch_add(1, Ordering::SeqCst);
                }
            });
        }
    });

    assert_eq!(
        allowed.load(Ordering::SeqCst),
        2,
        "2 秒で補充されるのは 2 token だけ"
    );
}

// ---------------------------------------------------------------------------
// 4. 巨大経過時間・極値設定でオーバーフロー / panic しない
// ---------------------------------------------------------------------------

#[test]
fn huge_elapsed_duration_does_not_overflow_or_produce_infinite_tokens() {
    let t0 = Instant::now();
    // 10 年。Instant の加算が溢れる環境では検査をスキップする。
    let ten_years = Duration::from_secs(10 * 365 * 24 * 3600);
    let Some(t_far) = t0.checked_add(ten_years) else {
        return;
    };
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(3)), t0).expect("有効");
    for _ in 0..3 {
        assert!(b.try_acquire_at(t0).is_ok());
    }

    let tokens = b.available_tokens(t_far);
    assert!(tokens.is_finite(), "残高が無限大になった: {tokens}");
    assert!(approx(tokens, 3.0), "10 年放置でも容量 3 で頭打ち: {tokens}");

    // 取得も panic せず、容量ぶんだけ通る。
    for i in 0..3 {
        assert!(b.try_acquire_at(t_far).is_ok(), "10 年後の {i} 個目");
    }
    let err = b.try_acquire_at(t_far).expect_err("容量超過は拒否");
    assert!(err >= 1, "Retry-After は正: {err}");
    assert!(err < u64::MAX, "飽和キャストの異常値ではない: {err}");
}

#[test]
fn extreme_rpm_and_burst_keep_retry_after_finite_and_positive() {
    let t0 = Instant::now();

    // rpm=u32::MAX (約 7,158 万 token/sec)、バースト 1。不足は 1 秒未満 → 1。
    let b = TokenBucket::new_at(RateLimitConfig::new(u32::MAX, Some(1)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    let err = b.try_acquire_at(t0).expect_err("拒否");
    assert_eq!(err, 1, "巨大 rpm でも Retry-After は 1 秒以上");

    // 巨大な経過時間と巨大 burst の組み合わせでも有限。
    let Some(t_far) = t0.checked_add(Duration::from_secs(365 * 24 * 3600)) else {
        return;
    };
    let b = TokenBucket::new_at(RateLimitConfig::new(u32::MAX, Some(u32::MAX)), t0).expect("有効");
    let tokens = b.available_tokens(t_far);
    assert!(tokens.is_finite(), "巨大 burst でも有限: {tokens}");
    assert!(
        tokens <= u32::MAX as f64,
        "容量を超えない: {tokens}"
    );
    assert!(tokens > 1.0, "補充されている: {tokens}");
    assert!(b.try_acquire_at(t_far).is_ok(), "取得で panic しない");

    // rpm=1 は最小レート。Retry-After の上限は 60 秒。
    let b = TokenBucket::new_at(RateLimitConfig::new(1, Some(1)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    assert_eq!(b.try_acquire_at(t0), Err(60), "最小レートの Retry-After は 60");
}

#[test]
fn repeated_denials_do_not_drift_the_balance_or_retry_after() {
    let t0 = Instant::now();
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(1)), t0).expect("有効");
    assert!(b.try_acquire_at(t0).is_ok());
    // 同一瞬間の 1000 回の拒否は状態を動かさず、同じ Retry-After を返す。
    for i in 0..1000 {
        assert_eq!(b.try_acquire_at(t0), Err(1), "{i} 回目の拒否");
    }
    assert!(approx(b.available_tokens(t0), 0.0), "残高は 0 のまま");
}

// ---------------------------------------------------------------------------
// 5. 公平性: レート制限はキー別ではなくグローバル 1 バケット
// ---------------------------------------------------------------------------

#[tokio::test]
async fn distinct_api_keys_share_one_global_bucket() {
    // 別々の Authorization を持つリクエストでも同じバケットを消費する。
    // (現行実装に per-key のレート制限は無い。これが「グローバル公平性」の契約。)
    let app = app_with(1, 4);
    let keys = ["alpha", "beta", "gamma", "delta"];

    for key in keys {
        let (status, _, _) = send(&app, post_json_with_key("/v1/chat/completions", key)).await;
        assert_eq!(status, StatusCode::OK, "key={key}: バースト内は通る");
    }

    // 5 個目は別のキーでも 429 (キー別にバケットを分けない = 全体で 4 個まで)。
    let (status, headers, _) = send(&app, post_json_with_key("/v1/chat/completions", "epsilon")).await;
    assert_eq!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "別キーでも全体のバーストを超えたら 429"
    );
    let secs = parse_retry_after_u64(&headers);
    assert!(secs >= 1, "別キーの 429 も正の整数秒: {secs}");
}

#[tokio::test]
async fn one_key_cannot_starve_others_beyond_the_shared_burst() {
    // 1 つのキーがバーストを独占すると、他のキーは同じ瞬間に 429 になる。
    // これは「公平性はグローバル容量で担保する」設計の裏返し。
    let app = app_with(1, 2);
    for _ in 0..2 {
        let (status, _, _) = send(&app, post_json_with_key("/v1/messages", "greedy")).await;
        assert_eq!(status, StatusCode::OK);
    }
    for other in ["victim-1", "victim-2"] {
        let (status, headers, _) = send(&app, post_json_with_key("/v1/messages", other)).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{other}: 枯渇後は 429");
        assert!(retry_after_raw(&headers).is_some(), "{other}: Retry-After が必要");
    }
}

// ---------------------------------------------------------------------------
// バケット単体の公平性: 複数パスが同じバケットを共有し、合計はバーストまで
// ---------------------------------------------------------------------------

#[test]
fn all_inference_paths_share_one_bucket_up_to_burst() {
    let t0 = Instant::now();
    let limiter = RateLimiter::from_config_at(RateLimitConfig::new(1, Some(3)), t0);
    let paths = [
        "/v1/messages",
        "/v1/chat/completions",
        "/api/chat",
        "/v1/messages",
        "/v1/completions",
    ];
    let mut allowed = 0;
    let mut denied = 0;
    for p in paths {
        match limiter.check_at(p, t0) {
            Decision::Allow => allowed += 1,
            Decision::Deny { retry_after_secs } => {
                assert!(retry_after_secs >= 1, "Retry-After は正");
                denied += 1;
            }
        }
    }
    assert_eq!(allowed, 3, "全パス合計でバースト 3 個まで");
    assert_eq!(denied, 2, "残りは拒否");
    // 素通しパスは消費しない。
    for p in ["/health", "/ready", "/metrics", "/v1/models"] {
        assert_eq!(limiter.check_at(p, t0), Decision::Allow, "{p} は素通し");
    }
}
