//! task 4739: `denno-server` の補助 / 発見 / メトリクス経路の CPU 監査。
//!
//! 対象 (`crates/denno-server/src/`):
//! - `/health` (`health`), `/ready` (`ready`), `/metrics` (`metrics_endpoint`)
//! - `/v1/models` (`models`), `/api/tags` (`ollama::tags`), `/api/version`
//!   (`ollama::version`)
//! - `/healthz` / `/readyz` は denno-server のルートではない (denno-view 側)。
//! - CORS 層 (`cors_middleware`) と API キー認証 (`check_auth`)。
//! - Prometheus text exposition format 0.0.4 の描画 (`metrics::render`)。
//!
//! 固定する契約:
//! 1. GET は 200、HEAD は同じ状態で本文だけ落ちる。未対応メソッド
//!    (POST/PUT/DELETE) は 405 + `Allow: GET,HEAD` の JSON 封筒。巨大な
//!    クエリ文字列はルーティングに影響しない。`/healthz` は 404。
//! 2. `/metrics` はラベル値の `"` / `\` / 改行を Prometheus 仕様どおり逃がし、
//!    すべてのサンプル値が有限数 (NaN / inf の裸トークンを出さない)。連続
//!    スクレイプで counter は単調、`+Inf` バケットは `_count` と一致する。
//! 3. API キー有効時、補助経路は欠落 / 空 Bearer / 誤キー / 非 UTF-8 ヘッダで
//!    決定的に 401 を返し、試行したキーもホストパスも反射しない。`/health` /
//!    `/ready` / `/metrics` は従来どおり認証不要。CORS は許可オリジンだけを
//!    echo し、不許可 / `null` オリジンにはヘッダを出さない。
//!
//! dummy モデル + `tower::oneshot` の in-process。実モデル・GPU・固定 sleep は
//! 使わない (CPU-only、決定的)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const BODY_LIMIT: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state(model: &str, api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().expect("dummy tokenizer");
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: model.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app(model: &str, api_key: Option<&str>) -> Router {
    denno_server::router_with_body_limit(
        state(model, api_key),
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

// ---------------------------------------------------------------------------
// in-process クライアント
// ---------------------------------------------------------------------------

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("応答が JSON でない ({e}): {:?}", self.text()))
    }
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

async fn request(app: &Router, method: &str, uri: &str) -> Reply {
    send(
        app,
        Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap(),
    )
    .await
}

/// ヘッダを明示したリクエスト。`HeaderValue` は非 UTF-8 バイトも運べる。
async fn request_with(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, HeaderValue)],
) -> Reply {
    let mut b = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        b = b.header(*name, value.clone());
    }
    send(app, b.body(Body::empty()).unwrap()).await
}

/// OpenAI 4 キー封筒 (`{error:{message,type,param,code}}`) を確認する。
fn assert_openai_envelope(r: &Reply, label: &str) -> Value {
    assert_eq!(
        r.header("content-type"),
        Some("application/json"),
        "{label}: content-type が charset 無しの application/json でない"
    );
    let v = r.json();
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("{label}: error がオブジェクトでない: {v}"));
    for key in ["message", "type", "param", "code"] {
        assert!(err.contains_key(key), "{label}: 封筒に {key} が無い: {v}");
    }
    v
}

/// 本文に内部パス / panic / スタックトレース / 資格情報が漏れていないこと。
fn assert_no_leak(r: &Reply, label: &str, forbidden: &[&str]) {
    let text = r.text();
    let lower = text.to_ascii_lowercase();
    for canary in [
        "panicked",
        "backtrace",
        "rust_backtrace",
        "thread '",
        "/work/",
        "denno-dev5",
        ".rs:",
        "src/",
        "no such file or directory",
    ] {
        assert!(
            !lower.contains(canary),
            "{label}: 内部情報らしき文字列 {canary:?} を反射している: {text}"
        );
    }
    for secret in forbidden {
        assert!(
            !text.contains(secret),
            "{label}: 資格情報 {secret:?} を本文へ反射している: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. 補助経路のメソッド / HEAD / クエリ契約
// ---------------------------------------------------------------------------

#[tokio::test]
async fn aux_endpoints_method_head_and_query_contract() {
    let app = app("denno-test", None);

    // GET は 200。HEAD は同じ状態で本文だけ落ちる。
    let get_routes = [
        "/health",
        "/ready",
        "/metrics",
        "/v1/models",
        "/api/tags",
        "/api/version",
    ];
    for path in get_routes {
        let g = request(&app, "GET", path).await;
        assert_eq!(g.status, StatusCode::OK, "GET {path}: {}", g.text());
        assert!(!g.body.is_empty(), "GET {path}: 本文が空");

        let h = request(&app, "HEAD", path).await;
        assert_eq!(h.status, StatusCode::OK, "HEAD {path}");
        assert!(
            h.body.is_empty(),
            "HEAD {path}: axum が本文を落とすはずが {} byte ある",
            h.body.len()
        );
        assert!(
            h.header("content-type").is_some(),
            "HEAD {path}: content-type が無い"
        );
    }

    // /health は従来どおり {"status":"ok"}。
    assert_eq!(request(&app, "GET", "/health").await.json()["status"], "ok");

    // 未対応メソッドは 405 + Allow: GET,HEAD の OpenAI 封筒。
    for path in get_routes {
        for method in ["POST", "PUT", "DELETE", "PATCH"] {
            let r = request(&app, method, path).await;
            assert_eq!(
                r.status,
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {path}: {}",
                r.text()
            );
            assert_eq!(
                r.header("allow"),
                Some("GET,HEAD"),
                "{method} {path}: Allow が違う"
            );
            let v = assert_openai_envelope(&r, &format!("{method} {path}"));
            assert_eq!(v["error"]["code"], "method_not_allowed", "{method} {path}");
            assert_no_leak(&r, &format!("{method} {path}"), &[]);
        }
    }

    // `/healthz` / `/readyz` は denno-server のルートではない (denno-view 側)。
    // どのメソッドでも 404 unknown_route (405 へ昇格しない)。
    for path in ["/healthz", "/readyz"] {
        for method in ["GET", "HEAD", "POST"] {
            let r = request(&app, method, path).await;
            assert_eq!(
                r.status,
                StatusCode::NOT_FOUND,
                "{method} {path}: {}",
                r.text()
            );
            assert_eq!(
                r.header("allow"),
                None,
                "{method} {path}: 404 に Allow が付いた"
            );
            let v = assert_openai_envelope(&r, &format!("{method} {path}"));
            assert_eq!(v["error"]["code"], "unknown_route", "{method} {path}");
        }
    }

    // 巨大なクエリ文字列はルーティングに影響しない (パスだけで照合)。
    let huge = "a".repeat(8 * 1024);
    for path in get_routes {
        let uri = format!("{path}?probe={huge}&x=%00%ff");
        let r = request(&app, "GET", &uri).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "GET {path} + 8KB query: {}",
            r.text()
        );
        let h = request(&app, "HEAD", &uri).await;
        assert_eq!(h.status, StatusCode::OK, "HEAD {path} + 8KB query");
        assert!(h.body.is_empty(), "HEAD {path} + 8KB query: 本文が空でない");
    }

    // 想定外の大きなヘッダも補助経路を壊さない。
    let big_header = HeaderValue::from_str(&"b".repeat(8 * 1024)).unwrap();
    let r = request_with(&app, "GET", "/health", &[("x-probe", big_header)]).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "GET /health + 8KB header: {}",
        r.text()
    );
}

// ---------------------------------------------------------------------------
// 2. Prometheus text exposition のエスケープと数値妥当性
// ---------------------------------------------------------------------------

/// 1 サンプル行を `(name{labels}, value)` に割る。値は必ず有限数。
fn parse_samples(text: &str) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, raw) = line
            .rsplit_once(' ')
            .unwrap_or_else(|| panic!("サンプル行に区切りが無い: {line:?}"));
        let value: f64 = raw
            .parse()
            .unwrap_or_else(|e| panic!("値が数値でない: {line:?} ({e})"));
        assert!(value.is_finite(), "値が有限数でない (NaN/inf): {line:?}");
        assert!(
            !raw.eq_ignore_ascii_case("nan")
                && !raw.eq_ignore_ascii_case("inf")
                && !raw.eq_ignore_ascii_case("+inf")
                && !raw.eq_ignore_ascii_case("-inf"),
            "裸の NaN/inf トークンを出した: {line:?}"
        );
        out.push((name.to_string(), value));
    }
    out
}

fn sample_value(samples: &[(String, f64)], name: &str) -> Option<f64> {
    samples.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
}

#[tokio::test]
async fn metrics_prometheus_escaping_and_finite_values() {
    // ラベルに仕様上エスケープが要る文字 (")・(\)・改行、加えてタブ/CR を含む。
    let model = "m\"b\\c\nd\te\rf";
    let app = app(model, None);

    let first = request(&app, "GET", "/metrics").await;
    assert_eq!(first.status, StatusCode::OK);
    assert!(
        first
            .header("content-type")
            .is_some_and(|v| v.starts_with("text/plain") && v.contains("version=0.0.4")),
        "content-type が text/plain; version=0.0.4 でない: {:?}",
        first.header("content-type")
    );
    let text = first.text();

    // 期待するエスケープ: `"` -> `\"`、`\` -> `\\`、LF -> `\n`、
    // タブ / CR などの制御文字は空白へ落とす (行を壊さない)。
    let expected = r#"denno_model_info{model="m\"b\\c\nd e f"} 1"#;
    assert!(
        text.lines().any(|l| l == expected),
        "model ラベルのエスケープが仕様どおりでない。期待行: {expected:?}\n--- 実際 ---\n{text}"
    );
    // 生の LF が model ラベル内に漏れていない (行数が 1 行で閉じている)。
    assert!(
        !text.contains("m\"b\\c\nd"),
        "model ラベルに生の改行が残っている:\n{text}"
    );

    // 全サンプル行: 値は有限数、行指向で壊れていない。
    let samples = parse_samples(&text);
    assert!(!samples.is_empty(), "/metrics にサンプルが無い");

    // ヒストグラムの +Inf バケットは _count と一致し、バケットは累積で単調。
    for base in ["denno_ttft_seconds", "denno_tpot_seconds"] {
        let count = sample_value(&samples, &format!("{base}_count"))
            .unwrap_or_else(|| panic!("{base}_count が無い"));
        let inf = sample_value(&samples, &format!("{base}_bucket{{le=\"+Inf\"}}"))
            .unwrap_or_else(|| panic!("{base} の +Inf バケットが無い"));
        assert_eq!(count, inf, "{base}: +Inf バケットと count が不一致");

        let mut cum = Vec::new();
        for (name, value) in &samples {
            if let Some(le) = name.strip_prefix(&format!("{base}_bucket{{le=\"")) {
                if le != "+Inf\"}" {
                    cum.push(*value);
                }
            }
        }
        assert!(
            cum.windows(2).all(|w| w[0] <= w[1]),
            "{base}: バケットが累積でない: {cum:?}"
        );
    }

    // 2 回目のスクレイプで counter は単調 (減らない)。
    let second = request(&app, "GET", "/metrics").await;
    assert_eq!(second.status, StatusCode::OK);
    let samples2 = parse_samples(&second.text());
    for counter in [
        "denno_requests_completed_total",
        "denno_prompt_tokens_total",
        "denno_completion_tokens_total",
        "denno_prefix_cache_hits_total",
    ] {
        let a = sample_value(&samples, counter).unwrap_or(0.0);
        let b = sample_value(&samples2, counter).unwrap_or(0.0);
        assert!(b >= a, "{counter} が単調でない: {a} -> {b}");
    }
    // /metrics 自身の HTTP カウンタが 2 回目に観測できる (endpoint は正規化済み)。
    assert!(
        samples2
            .iter()
            .any(|(n, _)| n.contains("endpoint=\"/metrics\"") && n.contains("status=\"200\"")),
        "denno_http_requests_total に /metrics 200 が無い"
    );
}

// ---------------------------------------------------------------------------
// 3. API キー認証と CORS の端条件
// ---------------------------------------------------------------------------

const KEY: &str = "key-4739-secret";

#[tokio::test]
async fn aux_auth_and_cors_edge_cases() {
    let app = app("denno-test", Some(KEY));

    // 認証不要の経路はキー未設定でも 200。
    for path in ["/health", "/ready", "/metrics"] {
        let r = request(&app, "GET", path).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "{path} は認証不要のはず: {}",
            r.text()
        );
    }

    // 認証必須の補助経路: 欠落 / 空 Bearer / 誤キー / 非 UTF-8 ヘッダは
    // すべて決定的に 401。同じ入力を 2 回送って本文が同一であることも見る。
    let protected = ["/v1/models", "/api/tags", "/api/version", "/v1/cache/stats"];
    let malformed = HeaderValue::from_bytes(b"Bearer \xff\xfe").unwrap();
    let cases: Vec<(&str, Vec<(&str, HeaderValue)>)> = vec![
        ("missing", vec![]),
        (
            "empty bearer",
            vec![("authorization", HeaderValue::from_static("Bearer "))],
        ),
        (
            "wrong bearer",
            vec![(
                "authorization",
                HeaderValue::from_static("Bearer wrong-4739"),
            )],
        ),
        (
            "wrong x-api-key",
            vec![("x-api-key", HeaderValue::from_static("wrong-4739"))],
        ),
        ("malformed utf8", vec![("authorization", malformed.clone())]),
        (
            "malformed x-api-key",
            vec![("x-api-key", HeaderValue::from_bytes(b"\xff\xfe").unwrap())],
        ),
    ];
    for path in protected {
        for (label, headers) in &cases {
            let a = request_with(&app, "GET", path, headers).await;
            let b = request_with(&app, "GET", path, headers).await;
            assert_eq!(
                a.status,
                StatusCode::UNAUTHORIZED,
                "{label} GET {path}: {}",
                a.text()
            );
            assert_eq!(a.body, b.body, "{label} GET {path}: 401 本文が決定的でない");
            // 試行したキーも実キーも、ホストパスも反射しない。
            assert_no_leak(&a, &format!("{label} GET {path}"), &["wrong-4739", KEY]);
        }
    }

    // 正しいキーは x-api-key / Authorization: Bearer のどちらでも通る。
    for path in protected {
        let via_x = request_with(
            &app,
            "GET",
            path,
            &[("x-api-key", HeaderValue::from_static(KEY))],
        )
        .await;
        assert_eq!(
            via_x.status,
            StatusCode::OK,
            "x-api-key {path}: {}",
            via_x.text()
        );

        let bearer = HeaderValue::from_str(&format!("Bearer {KEY}")).unwrap();
        let via_bearer = request_with(&app, "GET", path, &[("authorization", bearer)]).await;
        assert_eq!(
            via_bearer.status,
            StatusCode::OK,
            "Bearer {path}: {}",
            via_bearer.text()
        );
    }

    // 誤った Bearer + 正しい x-api-key は通る (どれか 1 つ一致で受理)。
    let mixed = request_with(
        &app,
        "GET",
        "/v1/models",
        &[
            (
                "authorization",
                HeaderValue::from_static("Bearer wrong-4739"),
            ),
            ("x-api-key", HeaderValue::from_static(KEY)),
        ],
    )
    .await;
    assert_eq!(mixed.status, StatusCode::OK, "mixed auth: {}", mixed.text());

    // CORS: 既定 (ループバックのみ)。プリフライトは 204 で許可オリジンを echo。
    let origin_ok = HeaderValue::from_static("http://localhost:3000");
    let preflight = |origin: HeaderValue| {
        vec![
            ("origin", origin),
            (
                "access-control-request-method",
                HeaderValue::from_static("GET"),
            ),
            (
                "access-control-request-headers",
                HeaderValue::from_static("x-api-key, content-type"),
            ),
        ]
    };
    let r = request_with(&app, "OPTIONS", "/v1/models", &preflight(origin_ok)).await;
    assert_eq!(r.status, StatusCode::NO_CONTENT, "preflight: {}", r.text());
    assert_eq!(
        r.header("access-control-allow-origin"),
        Some("http://localhost:3000")
    );
    assert_eq!(
        r.header("access-control-allow-headers"),
        Some("x-api-key, content-type")
    );
    assert_eq!(r.header("vary"), Some("Origin"));

    // 不許可オリジン / null はヘッダを出さない (null は実質ワイルドカード)。
    for bad in ["http://evil.example", "null"] {
        let r = request_with(
            &app,
            "OPTIONS",
            "/v1/models",
            &preflight(HeaderValue::from_static(bad)),
        )
        .await;
        assert_eq!(r.status, StatusCode::NO_CONTENT, "preflight {bad}");
        assert_eq!(
            r.header("access-control-allow-origin"),
            None,
            "不許可オリジン {bad} に CORS ヘッダを出した"
        );
    }

    // 通常 GET でも許可オリジンだけ echo。認証不要の /health で確認する。
    let r = request_with(
        &app,
        "GET",
        "/health",
        &[("origin", HeaderValue::from_static("http://127.0.0.1:8080"))],
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        r.header("access-control-allow-origin"),
        Some("http://127.0.0.1:8080")
    );
    assert!(r.header("access-control-expose-headers").is_some());

    let r = request_with(
        &app,
        "GET",
        "/health",
        &[("origin", HeaderValue::from_static("http://evil.example"))],
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.header("access-control-allow-origin"), None);

    // Origin が複数あるリクエストは判定に使わない (ヘッダ密輸対策)。
    // 許可 + 不許可を混ぜても CORS ヘッダを出さない。
    let dup = request_with(
        &app,
        "GET",
        "/health",
        &[
            ("origin", HeaderValue::from_static("http://localhost:3000")),
            ("origin", HeaderValue::from_static("http://evil.example")),
        ],
    )
    .await;
    assert_eq!(dup.status, StatusCode::OK);
    assert_eq!(
        dup.header("access-control-allow-origin"),
        None,
        "Origin が複数あるのに CORS ヘッダを出した"
    );
}
