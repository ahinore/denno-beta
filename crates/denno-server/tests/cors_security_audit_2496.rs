//! task 2496: CORS のエッジケース監査 (`Origin: null` / 前方一致の見せかけ /
//! scheme の大小 / `Origin` ヘッダの重複 / 資格情報フラグ)。
//!
//! 既存の `cors_916.rs` / `cors_edge_1094.rs` / `cors_matrix_edge_1994.rs` /
//! `cors_methods_edge_2514.rs` が主経路・正規化・経路横断の行列・Vary を
//! 固定している。本ファイルは重複を避けて、次の「なりすまし」境界を検査する。
//!
//! - `Origin: null` (サンドボックス iframe / `data:` / `file:`) は既定でも
//!   明示一覧でも echo しない。`*` は値に依らず `*` を返す (資格情報なし)。
//! - 前方一致・接尾辞・userinfo・path/query/fragment・末尾ドット・
//!   パーセントエンコードで `localhost` / `127.0.0.1` / 明示ホストを
//!   かたるオリジンは通さない。
//! - scheme / host の大文字化は正規化されるが、なりすましの抜け道にならない。
//! - `Origin` ヘッダが 2 本以上あるリクエストは曖昧なので CORS を付けない
//!   (読む位置で許可/不許可が変わるヘッダ密輸を塞ぐ)。
//! - `Access-Control-Allow-Credentials` はどの構成・どの応答でも出さない。
//!
//! 実装 (`crates/denno-server/src/lib.rs`) には上記のうち 2 点だけ手を入れた:
//! `Origin: null` を `CorsConfig::allows` で拒否し、`Origin` が複数ある
//! リクエストは `cors_middleware` で許可判定に使わない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{parse_cors_origin, AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;

const LOOPBACK: &str = "http://localhost:5173";
const OTHER_LOOPBACK: &str = "http://127.0.0.1:3000";
const FOREIGN: &str = "https://evil.example";
const APP: &str = "https://app.example.com";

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

fn app() -> Router {
    denno_server::router(state())
}

fn app_with(cors: CorsConfig) -> Router {
    denno_server::router_with_cors(state(), cors)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

/// 同名ヘッダの出現回数 (`Vary` / 資格情報フラグの重複検出用)。
fn hdr_count(headers: &HeaderMap, name: &str) -> usize {
    headers.get_all(name).iter().count()
}

fn request(method: &str, uri: &str, origins: &[&str]) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    for origin in origins {
        b = b.header("origin", *origin);
    }
    b.body(Body::empty()).unwrap()
}

fn get(uri: &str, origin: &str) -> Request<Body> {
    request("GET", uri, &[origin])
}

fn preflight(uri: &str, origins: &[&str], method: &str) -> Request<Body> {
    let mut b = Request::builder()
        .method("OPTIONS")
        .uri(uri)
        .header("access-control-request-method", method);
    for origin in origins {
        b = b.header("origin", *origin);
    }
    b.body(Body::empty()).unwrap()
}

/// CORS を 1 つも出していないこと (許可も資格情報も Vary も無い)。
fn assert_no_cors(headers: &HeaderMap, label: &str) {
    for name in [
        "access-control-allow-origin",
        "access-control-allow-methods",
        "access-control-allow-headers",
        "access-control-max-age",
        "access-control-expose-headers",
        "access-control-allow-credentials",
        "vary",
    ] {
        assert_eq!(
            hdr(headers, name),
            None,
            "{name} を出してはいけない: {label}"
        );
    }
}

fn assert_echoed(headers: &HeaderMap, raw: &str, label: &str) {
    assert_eq!(
        hdr(headers, "access-control-allow-origin").as_deref(),
        Some(raw),
        "生の Origin を echo する: {label}"
    );
    assert_eq!(hdr(headers, "vary").as_deref(), Some("Origin"), "{label}");
    assert_eq!(hdr_count(headers, "vary"), 1, "{label}");
    assert_eq!(
        hdr(headers, "access-control-allow-credentials"),
        None,
        "資格情報は許可しない: {label}"
    );
}

// ---------- Origin: null ----------

#[test]
fn null_origin_is_not_allowed_by_any_allowlist_shape() {
    // 既定 (ループバック) でも `null` は通さない。
    let default = CorsConfig::default();
    for raw in ["null", "NULL", "Null", " null ", "null/"] {
        assert!(!default.allows(raw), "既定で null を通さない: {raw:?}");
    }

    // 明示一覧に `null` を書いても echo しない (事実上のワイルドカードになるため)。
    let listed = parse_cors_origin(Some("https://app.example.com, null"));
    assert!(listed.allows(APP), "一覧の通常エントリは生きている");
    for raw in ["null", "NULL", " null "] {
        assert!(!listed.allows(raw), "一覧の null も拒否: {raw:?}");
    }
    assert!(!listed.allows(LOOPBACK), "明示一覧はループバック既定を切る");
}

#[tokio::test]
async fn null_origin_gets_no_cors_headers_on_default_and_allowlist() {
    for (label, a) in [
        ("default", app()),
        (
            "allowlist",
            app_with(parse_cors_origin(Some("https://app.example.com, null"))),
        ),
    ] {
        for raw in ["null", "NULL", " null "] {
            let (s, h, _) = send(&a, get("/v1/models", raw)).await;
            assert_eq!(s, StatusCode::OK, "{label}: CORS は応答自体を拒否しない");
            assert_no_cors(&h, &format!("{label} {raw:?}"));

            let (s, h, body) = send(&a, preflight("/v1/messages", &[raw], "POST")).await;
            assert_eq!(s, StatusCode::NO_CONTENT, "{label} {raw:?}");
            assert!(body.is_empty(), "{label} {raw:?}");
            assert_no_cors(&h, &format!("{label} preflight {raw:?}"));
        }
    }
}

#[tokio::test]
async fn null_origin_under_wildcard_is_star_without_credentials() {
    let a = app_with(parse_cors_origin(Some("*")));
    for raw in ["null", "NULL"] {
        let (s, h, _) = send(&a, get("/v1/models", raw)).await;
        assert_eq!(s, StatusCode::OK, "{raw}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("*"),
            "`*` は値に依らず `*`: {raw}"
        );
        assert_eq!(hdr(&h, "vary"), None, "`*` では Vary 無し: {raw}");
        assert_eq!(
            hdr(&h, "access-control-allow-credentials"),
            None,
            "`*` で資格情報は許可しない: {raw}"
        );

        let (s, h, body) = send(&a, preflight("/v1/messages", &[raw], "POST")).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{raw}");
        assert!(body.is_empty(), "{raw}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("*"),
            "{raw}"
        );
        assert_eq!(hdr(&h, "access-control-allow-credentials"), None, "{raw}");
    }
}

// ---------- 前方一致・接尾辞・userinfo の見せかけ ----------

#[tokio::test]
async fn prefix_and_suffix_spoofed_loopback_origins_are_rejected() {
    let a = app();
    // 対照: 本物のループバックは通る。
    let (s, h, _) = send(&a, get("/v1/models", LOOPBACK)).await;
    assert_eq!(s, StatusCode::OK);
    assert_echoed(&h, LOOPBACK, "control");

    let spoofed = [
        // 接尾辞 / 前方一致
        "http://localhost.evil.example",
        "http://localhost.evil.example:5173",
        "https://127.0.0.1.evil.example",
        "http://localhost-evil.example",
        "http://localhost..evil.example",
        "http://localhost:5173.evil.example",
        // 末尾ドット (FQDN 表記)
        "http://localhost.",
        "http://localhost.:5173",
        // パーセントエンコードされたドット
        "http://localhost%2eevil.example",
        "http://127.0.0.1%2eevil.example",
        // userinfo でループバック名を前置 / 後置
        "http://localhost:5173@evil.example",
        "http://127.0.0.1@evil.example",
        "http://evil.example@localhost:5173",
        // path / query / fragment にループバック名を混ぜる
        "http://evil.example/localhost",
        "http://evil.example?http://localhost",
        "http://evil.example#http://localhost:5173",
        "http://localhost:5173/../evil",
        // IPv6 の見せかけ
        "https://[::1].evil.example",
        "https://[::1]x:8080",
        "https://[0:0:0:0:0:0:0:1]:8080",
        // 非ループバックの IP (TEST-NET-1)
        "http://192.0.2.10:5173",
    ];
    for origin in spoofed {
        let (s, h, _) = send(&a, get("/v1/models", origin)).await;
        assert_eq!(s, StatusCode::OK, "CORS は応答自体を拒否しない: {origin}");
        assert_no_cors(&h, origin);

        let (s, h, body) = send(&a, preflight("/v1/models", &[origin], "GET")).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{origin}");
        assert!(body.is_empty(), "{origin}");
        assert_no_cors(&h, &format!("preflight {origin}"));
    }
}

#[tokio::test]
async fn allowlist_is_matched_whole_and_never_by_prefix() {
    let a = app_with(parse_cors_origin(Some(APP)));
    let (s, h, _) = send(&a, get("/v1/models", APP)).await;
    assert_eq!(s, StatusCode::OK);
    assert_echoed(&h, APP, "control");

    for origin in [
        "https://app.example.com.evil.example",
        "https://app.example.com@evil.example",
        "https://evil.example/https://app.example.com",
        "https://app.example.come",
        "https://app.example.com:8443",
        "https://app.example.com/path",
        "https://sub.app.example.com",
        "http://app.example.com",
        "https://app.example.com?x=1",
        "https://app.example.com#x",
    ] {
        let (s, h, _) = send(&a, get("/v1/models", origin)).await;
        assert_eq!(s, StatusCode::OK, "{origin}");
        assert_no_cors(&h, origin);
    }
}

// ---------- scheme / host の大文字 ----------

#[tokio::test]
async fn uppercase_scheme_and_host_are_normalized_not_a_bypass() {
    let a = app();
    for raw in [
        "HTTP://LOCALHOST",
        "HtTp://LocalHost:5173",
        "HTTPS://LOCALHOST:8443/",
        "HTTP://127.0.0.1:3000",
        "HTTPS://[::1]:443",
    ] {
        let (s, h, _) = send(&a, get("/v1/models", raw)).await;
        assert_eq!(s, StatusCode::OK, "{raw}");
        assert_echoed(&h, raw, raw);
    }

    // 大文字化しても、見せかけのホストや非 http(s) scheme は通らない。
    for raw in [
        "HTTP://LOCALHOST.EVIL.EXAMPLE",
        "HTTPS://127.0.0.1.EVIL.EXAMPLE:443",
        "HTTPS://LOCALHOST.EVIL.EXAMPLE:5173",
        "FTP://LOCALHOST",
        "WS://LOCALHOST:5173",
        "FILE://LOCALHOST",
        "HTTP://LOCALHOST:PORT",
    ] {
        let (s, h, _) = send(&a, get("/v1/models", raw)).await;
        assert_eq!(s, StatusCode::OK, "{raw}");
        assert_no_cors(&h, raw);
    }

    // 明示一覧でも大小は正規化される (生の値が echo される)。
    let listed = app_with(parse_cors_origin(Some(APP)));
    let raw = "HTTPS://APP.EXAMPLE.COM";
    let (s, h, _) = send(&listed, get("/v1/models", raw)).await;
    assert_eq!(s, StatusCode::OK);
    assert_echoed(&h, raw, "allowlist uppercase");
}

// ---------- Origin ヘッダの重複 ----------

#[tokio::test]
async fn duplicate_origin_headers_disable_cors_on_allowlist() {
    let a = app();
    // 単独なら通る組み合わせだけを使い、重複そのものが原因だと示す。
    for origins in [
        &[LOOPBACK, LOOPBACK][..],
        &[LOOPBACK, OTHER_LOOPBACK][..],
        &[OTHER_LOOPBACK, LOOPBACK][..],
        &[LOOPBACK, FOREIGN][..],
        &[FOREIGN, LOOPBACK][..],
        &[LOOPBACK, LOOPBACK, LOOPBACK][..],
    ] {
        let label = origins.join(" + ");
        let (s, h, _) = send(&a, request("GET", "/v1/models", origins)).await;
        assert_eq!(s, StatusCode::OK, "{label}");
        assert_no_cors(&h, &label);

        let (s, h, body) = send(&a, preflight("/v1/messages", origins, "POST")).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{label}");
        assert!(body.is_empty(), "{label}");
        assert_no_cors(&h, &format!("preflight {label}"));
    }

    // 404 / 405 でも重複 Origin には CORS を付けない。
    let (s, h, _) = send(&a, request("GET", "/no-such-route", &[LOOPBACK, FOREIGN])).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_no_cors(&h, "404 duplicate origin");

    let (s, h, _) = send(
        &a,
        request("DELETE", "/v1/models", &[LOOPBACK, OTHER_LOOPBACK]),
    )
    .await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_no_cors(&h, "405 duplicate origin");

    // 単独 Origin は従来どおり許可される (過剰拒否になっていない)。
    let (s, h, _) = send(&a, request("GET", "/v1/models", &[LOOPBACK])).await;
    assert_eq!(s, StatusCode::OK);
    assert_echoed(&h, LOOPBACK, "single origin control");
}

#[tokio::test]
async fn duplicate_origin_headers_under_wildcard_still_return_star() {
    let a = app_with(parse_cors_origin(Some("*")));
    for origins in [[FOREIGN, LOOPBACK], [LOOPBACK, LOOPBACK]] {
        let label = origins.join(" + ");
        let (s, h, _) = send(&a, request("GET", "/v1/models", &origins)).await;
        assert_eq!(s, StatusCode::OK, "{label}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("*"),
            "`*` は Origin の値に依らない: {label}"
        );
        assert_eq!(hdr(&h, "vary"), None, "{label}");
        assert_eq!(hdr(&h, "access-control-allow-credentials"), None, "{label}");
    }
}

#[tokio::test]
async fn comma_joined_origin_value_is_not_parsed_as_a_list() {
    let a = app();
    // 1 本のヘッダに複数オリジンをカンマで詰めても、まとめて 1 オリジンとして
    // 扱うため一致しない (先頭だけを見る実装になっていないことの確認)。
    for raw in [
        "http://localhost:5173, https://evil.example",
        "https://evil.example, http://localhost:5173",
        "http://localhost:5173,http://127.0.0.1:3000",
    ] {
        let (s, h, _) = send(&a, get("/v1/models", raw)).await;
        assert_eq!(s, StatusCode::OK, "{raw}");
        assert_no_cors(&h, raw);
    }
}

// ---------- 空 / 不正な Origin 値 ----------

#[tokio::test]
async fn empty_or_unparsable_origin_values_are_ignored() {
    let a = app();
    for value in [
        HeaderValue::from_static(""),
        HeaderValue::from_static("   "),
        HeaderValue::from_bytes(b"\t").unwrap(),
        // obs-text (0x80-0xff) は HeaderValue としては有効だが UTF-8 ではない。
        HeaderValue::from_bytes(b"http://localhost:5173\xff").unwrap(),
    ] {
        let req = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .header("origin", value.clone())
            .body(Body::empty())
            .unwrap();
        let (s, h, _) = send(&a, req).await;
        assert_eq!(s, StatusCode::OK, "{value:?}");
        assert_no_cors(&h, &format!("{value:?}"));

        let req = Request::builder()
            .method("OPTIONS")
            .uri("/v1/models")
            .header("access-control-request-method", "GET")
            .header("origin", value.clone())
            .body(Body::empty())
            .unwrap();
        let (s, h, body) = send(&a, req).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{value:?}");
        assert!(body.is_empty(), "{value:?}");
        assert_no_cors(&h, &format!("preflight {value:?}"));
    }
}

// ---------- 資格情報フラグ ----------

#[tokio::test]
async fn credentials_are_never_advertised_in_any_configuration() {
    let cases: Vec<(&str, Router, &str)> = vec![
        ("default", app(), LOOPBACK),
        ("allowlist", app_with(parse_cors_origin(Some(APP))), APP),
        ("wildcard", app_with(parse_cors_origin(Some("*"))), FOREIGN),
    ];
    for (label, a, allowed) in cases {
        // 許可 / 不許可の通常応答。
        for origin in [allowed, "https://other.example", "null"] {
            let (s, h, _) = send(&a, get("/v1/models", origin)).await;
            assert_eq!(s, StatusCode::OK, "{label} {origin}");
            assert_eq!(
                hdr(&h, "access-control-allow-credentials"),
                None,
                "資格情報を許可しない: {label} {origin}"
            );
            assert_eq!(
                hdr_count(&h, "access-control-allow-credentials"),
                0,
                "{label} {origin}"
            );
            if hdr(&h, "access-control-allow-origin").as_deref() == Some("*") {
                assert_eq!(
                    hdr(&h, "access-control-allow-credentials"),
                    None,
                    "`*` と資格情報を同時に出さない: {label} {origin}"
                );
            }
        }

        // プリフライト。
        for origin in [allowed, "null"] {
            let (s, h, body) = send(&a, preflight("/v1/messages", &[origin], "POST")).await;
            assert_eq!(s, StatusCode::NO_CONTENT, "{label} {origin}");
            assert!(body.is_empty(), "{label} {origin}");
            assert_eq!(
                hdr(&h, "access-control-allow-credentials"),
                None,
                "{label} preflight {origin}"
            );
        }

        // 404 / 405 にも資格情報フラグを漏らさない。
        for (method, path, status) in [
            ("GET", "/no-such-route", StatusCode::NOT_FOUND),
            ("DELETE", "/v1/models", StatusCode::METHOD_NOT_ALLOWED),
        ] {
            let (s, h, _) = send(&a, request(method, path, &[allowed])).await;
            assert_eq!(s, status, "{label} {method} {path}");
            assert_eq!(
                hdr(&h, "access-control-allow-credentials"),
                None,
                "{label} {method} {path}"
            );
        }
    }
}
