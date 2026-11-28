//! task 2501: レート制限の「ルート横断の公平性 / 非 POST の免疫 / 監視系の素通し /
//! メトリクス計数の正確さ / 429 のスケジューラ非接触」を 1 本の監査テストに固定する。
//!
//! 既存の `ratelimit_burst_audit_1826.rs` はバケット単体の境界と一部の経路を見る。
//! ここでは 6 本の POST 推論ルート **全部** を対象に、次を検査する:
//!
//! 1. 6 ルートは 1 個のバケットを共有する (ルート別バケットではない)。
//!    バースト数ぶんだけ通り、どのルートで使い切っても他ルートが 429 になる。
//! 2. 非 POST (GET / HEAD / PUT / DELETE / PATCH / OPTIONS) はどの推論ルートでも
//!    429 にならず、トークンを消費しない。
//! 3. 監視系 (/health /ready /metrics) と非推論ルート (/v1/models, /api/tags,
//!    /api/show, 未知パス) は素通しでトークンを消費しない。
//! 4. `denno_ratelimit_rejections_total{reason="token_bucket"}` は **拒否 1 回に
//!    つき正確に 1** 増え、許可・非 POST・素通しでは増えない。HTTP 側の
//!    `denno_http_requests_total{endpoint,status="429"}` も同じ回数だけ増える。
//! 5. 429 はスケジューラに触らない (in_flight / pending が 0、完了・打ち切り
//!    計数が不変)。
//!
//! 計器はプロセス全体で共有されるため、計器を読むテストは `SERIAL` で直列化し、
//! 期待値は絶対値ではなく開始時点からの差分で見る。rpm は 1 (1/60 token/sec) に
//! して、テスト実行中の補充を無視できる条件で行う。sleep は使わない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::metrics;
use denno_server::ratelimit::{
    is_inference_path, RateLimitConfig, RateLimiter, RATE_LIMIT_ERROR_CODE, RATE_LIMIT_ERROR_TYPE,
    RATE_LIMIT_INFERENCE_PATHS,
};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

/// グローバル計器を読むテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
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

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn request(method: &str, uri: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn retry_after(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.parse::<u64>().expect("Retry-After は整数秒"))
}

// ---------------------------------------------------------------------------
// 6 本の POST 推論ルートと、それぞれが 200 になる最小ボディ
// ---------------------------------------------------------------------------

/// `(path, body)` の 6 組。順序は [`RATE_LIMIT_INFERENCE_PATHS`] と同じ。
fn inference_routes() -> Vec<(&'static str, Value)> {
    let anthropic = json!({
        "model": MODEL,
        "max_tokens": 2,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    });
    vec![
        ("/v1/messages", anthropic.clone()),
        (
            "/v1/messages/count_tokens",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "t0"}]}),
        ),
        ("/v1/chat/completions", anthropic),
        (
            "/v1/completions",
            json!({
                "model": MODEL,
                "prompt": "t0 t1",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
            }),
        ),
        (
            "/api/chat",
            json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hello"}],
                "stream": false,
                "options": {"temperature": 0, "num_predict": 2},
            }),
        ),
        (
            "/api/generate",
            json!({
                "model": MODEL,
                "prompt": "t0 t1",
                "stream": false,
                "options": {"temperature": 0, "num_predict": 2},
            }),
        ),
    ]
}

// ---------------------------------------------------------------------------
// /metrics の系列読み出し
// ---------------------------------------------------------------------------

async fn scrape(app: &Router) -> String {
    let (status, _, body) = send(app, request("GET", "/metrics")).await;
    assert_eq!(status, StatusCode::OK, "/metrics が 200 でない");
    body
}

/// `series` で始まり、直後が空白のサンプル行の値を返す (無ければ 0)。
fn metric_value(body: &str, series: &str) -> u64 {
    body.lines()
        .find(|l| l.starts_with(series) && l[series.len()..].starts_with(' '))
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0)
}

fn http_429_series(endpoint: &str) -> String {
    format!("denno_http_requests_total{{endpoint=\"{endpoint}\",status=\"429\"}}")
}

fn ratelimit_series() -> &'static str {
    "denno_ratelimit_rejections_total{reason=\"token_bucket\"}"
}

// ---------------------------------------------------------------------------
// 1. 推論ルート集合そのものの監査 (純関数)
// ---------------------------------------------------------------------------

#[test]
fn inference_path_set_is_exactly_the_six_post_routes() {
    assert_eq!(
        RATE_LIMIT_INFERENCE_PATHS.len(),
        6,
        "推論ルートは 6 本の契約: {:?}",
        RATE_LIMIT_INFERENCE_PATHS
    );

    let routes = inference_routes();
    for (path, _) in &routes {
        assert!(
            RATE_LIMIT_INFERENCE_PATHS.contains(path),
            "{path} が定数に無い"
        );
        assert!(is_inference_path(path), "{path} が推論扱いでない");
        // 末尾スラッシュ 1 個は同じルート。
        assert!(
            is_inference_path(&format!("{path}/")),
            "{path}/ が推論扱いでない"
        );
    }

    // 監視系・非推論・未知パスは推論扱いしない。
    for path in [
        "/health",
        "/ready",
        "/metrics",
        "/v1/models",
        "/v1/models/denno-test",
        "/api/tags",
        "/api/version",
        "/api/show",
        "/api/ps",
        "/v1/cache/stats",
        "/nope",
    ] {
        assert!(!is_inference_path(path), "{path} を推論扱いしている");
    }
}

// ---------------------------------------------------------------------------
// 2. ルート横断の公平性: 1 バケットを 6 ルートが共有する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn six_routes_share_one_bucket_with_exact_capacity() {
    let _g = SERIAL.lock().await;
    let routes = inference_routes();
    // バースト = 6: 6 ルートに 1 本ずつ通るとちょうど枯れる。
    let (app, st) = app_and_state(1, Some(6));
    let rejections0 = metrics::rate_limit_rejections();
    let http0 = scrape(&app).await;

    // 6 ルートそれぞれに 1 本ずつ: すべて通る (200)。
    for (path, body) in &routes {
        let (status, headers, text) = send(&app, post_json(path, body)).await;
        assert_eq!(status, StatusCode::OK, "{path} が 200 でない: {text}");
        assert!(
            retry_after(&headers).is_none(),
            "{path} の成功応答に Retry-After が付いた"
        );
    }
    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        0,
        "許可されたリクエストで拒否カウンタが動いた"
    );

    // ここでバケットは空。どのルートでも 429 になる (共有バケットの証拠)。
    let after_allow = st.scheduler.stats();
    for (path, body) in &routes {
        let (status, headers, text) = send(&app, post_json(path, body)).await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "{path} が 429 でない: {text}"
        );
        let secs = retry_after(&headers).expect("429 に Retry-After が無い");
        assert!(secs >= 1, "{path}: Retry-After は 1 以上: {secs}");
        // プロトコル別の封筒: Anthropic / OpenAI は code、Ollama は error 文字列。
        if path.starts_with("/api/") {
            assert!(
                text.contains("Rate limit exceeded"),
                "{path} の 429 本文が違う: {text}"
            );
        } else {
            assert!(
                text.contains(RATE_LIMIT_ERROR_CODE) && text.contains(RATE_LIMIT_ERROR_TYPE),
                "{path} の 429 本文に type/code が無い: {text}"
            );
        }
    }

    // 拒否 6 回 = カウンタ +6 (正確に 1 回 1 増)。
    let rejections1 = metrics::rate_limit_rejections();
    assert_eq!(
        rejections1 - rejections0,
        6,
        "拒否カウンタの差分が拒否回数と違う: {rejections0} -> {rejections1}"
    );
    let http1 = scrape(&app).await;
    for (path, _) in &routes {
        let endpoint = denno_server::metrics::normalize_endpoint(path);
        assert_eq!(
            metric_value(&http1, &http_429_series(endpoint))
                - metric_value(&http0, &http_429_series(endpoint)),
            1,
            "{path}: HTTP 429 カウンタの差分が 1 でない"
        );
    }

    // 429 はスケジューラに触らない (スロット・待ち行列・計数とも不変)。
    assert_eq!(st.scheduler.in_flight(), 0, "429 がスロットを掴んだ");
    assert_eq!(st.scheduler.pending(), 0, "429 が待ち行列に入った");
    assert_eq!(
        st.scheduler.stats(),
        after_allow,
        "429 で完了・打ち切り計数が動いた"
    );
}

// ---------------------------------------------------------------------------
// 3. 1 ルートで使い切ると別ルートが 429 (ルート別バケットではない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn exhausting_one_route_blocks_another() {
    let _g = SERIAL.lock().await;
    let routes = inference_routes();
    let (app, _st) = app_and_state(1, Some(1));
    let rejections0 = metrics::rate_limit_rejections();

    let (status, _, text) = send(&app, post_json(routes[4].0, &routes[4].1)).await;
    assert_eq!(status, StatusCode::OK, "/api/chat が 200 でない: {text}");

    // 同じバケットを共有するので、別プロトコルのルートも枯れる。
    let (status, headers, text) = send(&app, post_json(routes[0].0, &routes[0].1)).await;
    assert_eq!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "/api/chat の消費が /v1/messages に効いていない: {text}"
    );
    assert!(retry_after(&headers).is_some(), "Retry-After が無い");
    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        1,
        "拒否カウンタの差分が 1 でない"
    );
}

// ---------------------------------------------------------------------------
// 4. 非 POST はどの推論ルートでも 429 にならず、トークンを消費しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_post_methods_are_immune_on_every_inference_route() {
    let _g = SERIAL.lock().await;
    let routes = inference_routes();
    let (app, _st) = app_and_state(1, Some(1));
    let rejections0 = metrics::rate_limit_rejections();

    for (path, _) in &routes {
        for method in ["GET", "HEAD", "PUT", "DELETE", "PATCH", "OPTIONS"] {
            let (status, headers, text) = send(&app, request(method, path)).await;
            assert_ne!(
                status,
                StatusCode::TOO_MANY_REQUESTS,
                "{method} {path} が 429 になった: {text}"
            );
            assert!(
                retry_after(&headers).is_none(),
                "{method} {path} に Retry-After が付いた"
            );
        }
    }
    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        0,
        "非 POST で拒否カウンタが動いた"
    );

    // トークンは減っていないので、バースト 1 の POST はまだ 1 本通る。
    let (status, _, text) = send(&app, post_json(routes[0].0, &routes[0].1)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "非 POST がトークンを消費した: {text}"
    );
    let (status, _, _) = send(&app, post_json(routes[0].0, &routes[0].1)).await;
    assert_eq!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "POST は従来どおり制限する"
    );
    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        1,
        "拒否は最後の 1 回だけのはず"
    );
}

// ---------------------------------------------------------------------------
// 5. 監視系・非推論ルートは素通しで、トークンを消費しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ops_and_non_inference_routes_bypass_without_consuming() {
    let _g = SERIAL.lock().await;
    let routes = inference_routes();
    let (app, _st) = app_and_state(1, Some(1));
    let rejections0 = metrics::rate_limit_rejections();

    for uri in [
        "/health",
        "/ready",
        "/metrics",
        "/v1/models",
        "/v1/models/denno-test",
        "/api/tags",
        "/api/version",
        "/api/ps",
        "/nope",
    ] {
        let (status, headers, text) = send(&app, request("GET", uri)).await;
        assert_ne!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "GET {uri} が 429: {text}"
        );
        assert!(retry_after(&headers).is_none(), "GET {uri} に Retry-After");
    }

    // 非推論の POST (/api/show) と、推論ルートへの非 POST (405) も消費しない。
    let (status, headers, text) =
        send(&app, post_json("/api/show", &json!({"model": MODEL}))).await;
    assert_ne!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "/api/show が 429: {text}"
    );
    assert!(retry_after(&headers).is_none(), "/api/show に Retry-After");

    let (status, _, _) = send(&app, request("POST", "/health")).await;
    assert_ne!(status, StatusCode::TOO_MANY_REQUESTS, "POST /health が 429");

    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        0,
        "素通しルートで拒否カウンタが動いた"
    );

    // バケットは満タンのまま: バースト 1 の POST が通り、次で 429。
    let (status, _, text) = send(&app, post_json(routes[2].0, &routes[2].1)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "素通しルートがトークンを消費した: {text}"
    );
    let (status, _, _) = send(&app, post_json(routes[2].0, &routes[2].1)).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        1,
        "拒否は最後の 1 回だけのはず"
    );
}

// ---------------------------------------------------------------------------
// 6. 計数の正確さ: 拒否 1 回 = 1、許可・非 POST・素通しは 0
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_count_exactly_one_per_denial_and_zero_otherwise() {
    let _g = SERIAL.lock().await;
    let routes = inference_routes();
    // バースト 2: 2 本だけ通る。
    let (app, _st) = app_and_state(1, Some(2));
    let base = scrape(&app).await;
    let rejections0 = metrics::rate_limit_rejections();
    assert_eq!(
        metric_value(&base, ratelimit_series()),
        rejections0,
        "/metrics の拒否カウンタが原子カウンタと一致しない"
    );

    // 許可 2 本 (別ルート) + 非 POST + 素通しを混ぜる: 拒否カウンタは動かない。
    let (status, _, text) = send(&app, post_json(routes[0].0, &routes[0].1)).await;
    assert_eq!(status, StatusCode::OK, "{}: {text}", routes[0].0);
    let (status, _, text) = send(&app, post_json(routes[3].0, &routes[3].1)).await;
    assert_eq!(status, StatusCode::OK, "{}: {text}", routes[3].0);
    let _ = send(&app, request("GET", routes[1].0)).await;
    let _ = send(&app, request("GET", "/health")).await;
    let _ = send(&app, request("GET", "/metrics")).await;
    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        0,
        "許可・非 POST・素通しで拒否カウンタが動いた"
    );

    // 拒否を 4 本: /v1/messages x2, /api/chat x1, /api/generate x1。
    let denied: &[usize] = &[0, 0, 4, 5];
    let mid = scrape(&app).await;
    for (i, &idx) in denied.iter().enumerate() {
        let (path, body) = &routes[idx];
        let (status, _, text) = send(&app, post_json(path, body)).await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "{i} 本目 ({path}) が 429 でない: {text}"
        );
    }
    let rejections1 = metrics::rate_limit_rejections();
    assert_eq!(
        rejections1 - rejections0,
        4,
        "拒否カウンタの差分が拒否回数と違う"
    );

    // /metrics の値も同じ。endpoint 別の 429 も拒否数どおり。
    let after = scrape(&app).await;
    assert_eq!(
        metric_value(&after, ratelimit_series()),
        rejections1,
        "/metrics の拒否カウンタが原子カウンタと一致しない"
    );
    let expected: &[(&str, u64)] = &[
        ("/v1/messages", 2),
        ("/v1/messages/count_tokens", 0),
        ("/v1/chat/completions", 0),
        ("/v1/completions", 0),
        ("/api/chat", 1),
        ("/api/generate", 1),
    ];
    for (path, want) in expected {
        let delta = metric_value(&after, &http_429_series(path))
            - metric_value(&mid, &http_429_series(path));
        assert_eq!(delta, *want, "{path}: HTTP 429 の差分が {want} でない");
    }

    // 許可された側のルートは 429 カウンタを動かさない (0 のまま)。
    assert_eq!(
        metric_value(&after, &http_429_series("/v1/chat/completions")),
        metric_value(&mid, &http_429_series("/v1/chat/completions")),
        "拒否の無いルートで 429 カウンタが動いた"
    );
}

// ---------------------------------------------------------------------------
// 7. 枯渇中の連続 429 は待ち行列を 1 件も作らない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_429s_never_enter_the_scheduler_queue() {
    let _g = SERIAL.lock().await;
    let routes = inference_routes();
    let (app, st) = app_and_state(1, Some(1));

    // バケットを使い切る。
    let (status, _, text) = send(&app, post_json(routes[0].0, &routes[0].1)).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    let before = st.scheduler.stats();
    let rejections0 = metrics::rate_limit_rejections();
    for i in 0..20 {
        let (path, body) = &routes[i % routes.len()];
        let (status, _, _) = send(&app, post_json(path, body)).await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "{i} 本目が 429 でない"
        );
        assert_eq!(
            st.scheduler.pending(),
            0,
            "{i} 本目: 429 が待ち行列に入った"
        );
        assert_eq!(
            st.scheduler.in_flight(),
            0,
            "{i} 本目: 429 がスロットを掴んだ"
        );
    }
    assert_eq!(
        st.scheduler.stats(),
        before,
        "429 で完了・打ち切り計数が動いた"
    );
    assert_eq!(
        metrics::rate_limit_rejections() - rejections0,
        20,
        "20 回の拒否がカウンタに載っていない"
    );
}
