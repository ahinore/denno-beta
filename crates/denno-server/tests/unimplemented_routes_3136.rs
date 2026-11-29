//! task 3136: 未実装 / スタブ経路の **501/404 封筒の一貫性** と **認証・内部パスの
//! 非漏洩** を監査する。
//!
//! 対象 (denno が実装していない経路):
//!
//! | 経路 | 分類 | 現行の応答 |
//! |---|---|---|
//! | `/v1/embeddings` (+ `/v1/responses`) | 起動時 probe される既知経路 | 501 `not_implemented` |
//! | `/v1/audio/*` | OpenAI 互換だが未実装 | 404 `unknown_route` |
//! | `/v1/files`, `/v1/files/{id}[/content]` | OpenAI Files API 未実装 | 404 `unknown_route` |
//! | `/api/pull`, `/api/push` | Ollama のモデル管理 (未実装) | 404 `unknown_route` |
//!
//! 501 と 404 の**振り分けは意図的**で、既存契約が固定している:
//!
//! - 501 は `UNIMPLEMENTED_OPENAI_PATHS` の 2 経路だけ (task 1051)。
//!   SDK / ゲートウェイが起動時に probe するので「経路は在るが実装が無い」と答える。
//! - audio / files / `/api/pull` `/api/push` は 404 のまま (task 1676 / 1714 /
//!   2626 / 2931)。ここを 501 に広げると既存の 404 契約が変わるので、
//!   変更はこの表と両方のテストの更新とセットにする。
//!
//! この監査が固定するもの:
//!
//! 1. **ステータス**: 全メソッドで 501 は 501、404 は 404。405 は返さない
//!    (経路自体が無いので `Allow` も無い)。末尾スラッシュの規則も同じ。
//! 2. **封筒**: どちらも OpenAI の 4 キー `{message,type,param,code}` だけで、
//!    `param` は常に存在して `null`。501 は `type=api_error` /
//!    `code=not_implemented`、404 は `type=invalid_request_error` /
//!    `code=unknown_route`。`content-type` は charset 無しの `application/json`。
//! 3. **ヘッダ**: 全応答に `x-content-type-options: nosniff` と生成された
//!    `x-request-id`。`server` / `set-cookie` / `www-authenticate` /
//!    `access-control-allow-credentials` は付けない。CORS は許可オリジンだけ
//!    echo し、拒否 / `null` オリジンには何も出さない。
//! 4. **漏洩なし**: 本文にサーバ側のパス・ホスト名・スタックトレースを出さない。
//!    反射するのはクライアントが送った**パスだけ** (クエリは反射しない)。
//!    資格情報の形をしたパス片は `<redacted>` に伏せる。
//! 5. **認証の非漏洩**: API キー設定の有無・Authorization の内容で応答が変わらない
//!    (401 を返さない = キーの正否を未実装経路から探れない)。鍵や認証ヘッダの値は
//!    本文に反射しない。
//! 6. **前段との優先順位**: ボディ上限 (413) と CORS プリフライト (204) は
//!    ルーティングより外側で決まる。どちらもヘッダ衛生は掛かり、内部情報は出さない。
//!
//! 監査の結論: 上記の契約に**違反は見つからなかった** (詳細は REPORT_P3136.md)。
//! 既存の `compat_501_1051` / `openai_routes_audit_1676` / `ollama_routes_edge_1714`
//! と重ならない角度 (全メソッド × ヘッダ × 漏洩 × 認証) を 1 ファイルにまとめる。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler, UNIMPLEMENTED_OPENAI_PATHS};
use http_body_util::BodyExt;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const DEFAULT_BODY_LIMIT: usize = 16 * 1024 * 1024;

/// 501 (not_implemented) を返す既知の probe 経路。
const PROBES: [&str; 2] = ["/v1/embeddings", "/v1/responses"];

/// 404 (unknown_route) のままにする未実装経路。
const NOT_FOUND_PATHS: [&str; 12] = [
    "/v1/audio/speech",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/audio/voices",
    "/v1/audio",
    "/v1/files",
    "/v1/files/file-abc",
    "/v1/files/file-abc/content",
    "/v1/files/",
    "/api/pull",
    "/api/push",
    "/api/pull/",
];

/// 監査する全経路 (501 + 404)。
fn all_paths() -> Vec<&'static str> {
    PROBES.iter().chain(NOT_FOUND_PATHS.iter()).copied().collect()
}

/// 経路が 501 側か。
fn is_probe(path: &str) -> bool {
    PROBES.contains(&path)
}

const METHODS: [&str; 7] = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"];

/// ループバック既定 CORS が許可するオリジン。
const ALLOWED_ORIGIN: &str = "http://localhost:5173";
/// 明示許可でもループバックでもないオリジン。
const DENIED_ORIGIN: &str = "http://evil.example";

const ROUTER_SRC: &str = include_str!("../src/lib.rs");
const SPEC: &str = include_str!("../../../docs/openapi.yaml");

// ---------------------------------------------------------------------------
// サーバ構成
// ---------------------------------------------------------------------------

fn state_with_key(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app_with(cors: CorsConfig, api_key: Option<&str>, body_limit: usize) -> Router {
    denno_server::router_with_body_limit(
        state_with_key(api_key),
        cors,
        denno_server::ratelimit::RateLimiter::disabled(),
        body_limit,
    )
}

/// 既定構成 (ループバック CORS / 鍵なし / 16 MiB)。
fn app() -> Router {
    app_with(CorsConfig::default(), None, DEFAULT_BODY_LIMIT)
}

// ---------------------------------------------------------------------------
// oneshot クライアント
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: Value,
    raw: String,
    body_len: usize,
}

impl Resp {
    fn hdr(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    fn err(&self) -> &Value {
        &self.body["error"]
    }

    fn message(&self) -> &str {
        self.err()["message"].as_str().unwrap_or("")
    }
}

async fn send_with_headers(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<&str>,
    extra: &[(&str, &str)],
) -> Resp {
    let mut req = Request::builder().method(method).uri(uri);
    for (name, value) in extra {
        req = req.header(*name, *value);
    }
    let body = match body {
        None => Body::empty(),
        Some(b) => {
            req = req.header(header::CONTENT_TYPE, "application/json");
            Body::from(b.to_string())
        }
    };
    let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body_len = bytes.len();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Resp { status, headers, body, raw, body_len }
}

async fn send(app: &Router, method: &str, uri: &str, body: Option<&str>) -> Resp {
    send_with_headers(app, method, uri, body, &[]).await
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (ワイヤ上のヘッダと接続の扱いを見る)
// ---------------------------------------------------------------------------

async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

/// 1 接続で要求を送り、サーバが閉じる (または 1.5 秒黙る) まで読む。
async fn raw_exchange(addr: std::net::SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    let _ = timeout(Duration::from_millis(1500), async {
        let mut tmp = [0u8; 8192];
        loop {
            match s.read(&mut tmp).await {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
        }
    })
    .await;
    String::from_utf8_lossy(&buf).into_owned()
}

/// ワイヤ応答をヘッダ / 本文に割る。
fn split_wire(wire: &str) -> (String, Vec<(String, String)>, String) {
    let (head, body) = match wire.split_once("\r\n\r\n") {
        Some((h, b)) => (h, b),
        None => (wire, ""),
    };
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("").to_string();
    let headers = lines
        .filter_map(|l| l.split_once(": "))
        .map(|(k, v)| (k.to_ascii_lowercase(), v.to_string()))
        .collect();
    (status_line, headers, body.to_string())
}

fn wire_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

// ---------------------------------------------------------------------------
// 共通アサーション
// ---------------------------------------------------------------------------

/// 501 / 404 の共通契約: 4 キー封筒 + ヘッダ衛生 + content-length 整合。
fn assert_envelope(resp: &Resp, status: StatusCode, kind: &str, code: &str, label: &str) {
    assert_eq!(
        resp.status,
        status,
        "{label} が {} を返した (期待 {}): {}",
        resp.status.as_u16(),
        status.as_u16(),
        resp.raw
    );
    assert_eq!(
        resp.hdr("content-type"),
        Some("application/json"),
        "{label}: エラー封筒の content-type が charset 無しの application/json でない"
    );
    let err = resp.err();
    assert!(
        err.is_object(),
        "{label} の本文が OpenAI 封筒でない: {}",
        resp.raw
    );
    let mut keys: Vec<&str> = err.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "{label} の封筒が 4 キーでない: {err}"
    );
    assert_eq!(err["type"], kind, "{label}: {err}");
    assert_eq!(err["code"], code, "{label}: {err}");
    assert!(
        err.get("param").is_some(),
        "{label} の封筒に param キーが無い: {err}"
    );
    assert_eq!(err["param"], Value::Null, "{label}: {err}");
    assert!(
        !resp.message().is_empty(),
        "{label} の message が空: {err}"
    );
    // content-length は本文のバイト数と一致する (切断・詰め物なし)。
    assert_eq!(
        resp.hdr("content-length").map(|v| v.parse::<usize>().ok()),
        Some(Some(resp.body_len)),
        "{label}: content-length が本文長と違う ({} vs {})",
        resp.hdr("content-length").unwrap_or("<none>"),
        resp.body_len
    );
}

/// 全応答に付くヘッダ衛生と「付けない」ヘッダ。
fn assert_hygiene(resp: &Resp, label: &str) {
    assert_eq!(
        resp.hdr("x-content-type-options"),
        Some("nosniff"),
        "{label} に nosniff が無い"
    );
    let rid = resp
        .hdr("x-request-id")
        .unwrap_or_else(|| panic!("{label} に x-request-id が無い"));
    assert!(
        rid.starts_with("req-") && rid.len() > 4,
        "{label} の x-request-id が生成値でない: {rid:?}"
    );
    assert!(
        rid.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'),
        "{label} の x-request-id に想定外の文字: {rid:?}"
    );
    // サーバ実装やバージョンを晒すヘッダは付けない。
    for forbidden in ["server", "set-cookie", "www-authenticate", "access-control-allow-credentials"] {
        assert_eq!(
            resp.hdr(forbidden),
            None,
            "{label} に {forbidden} が付いている"
        );
    }
}

/// 本文にサーバ内部の情報が混ざっていないこと。
fn assert_no_internal_leak(text: &str, label: &str) {
    // パス断片は自己検査 (audit_source_has_no_forbidden_strings) と衝突しないよう
    // 分割して組み立てる。
    const MARKERS: &[&str] = &[
        concat!("/", "home", "/"),
        concat!("/", "work", "/"),
        concat!("/", "models", "/"),
        concat!("/", "tmp", "/"),
        concat!("/", "etc", "/"),
        "crates/",
        "target/",
        "Cargo.toml",
        "Cargo.lock",
        ".rs",
        ".ptx",
        ".cu",
        ".gguf",
        "GGUF",
        "denno-engine",
        "denno_server",
        "denno-server",
        "panicked",
        "RUST_BACKTRACE",
        "backtrace",
        "thread '",
        "stack backtrace",
    ];
    for marker in MARKERS {
        assert!(
            !text.contains(marker),
            "{label} の本文に内部情報 {marker:?} が出た: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. ステータス: 501 は全メソッドで 501、404 は全メソッドで 404
// ---------------------------------------------------------------------------

#[tokio::test]
async fn probe_paths_answer_501_for_every_method() {
    let app = app();
    for path in PROBES {
        for method in METHODS {
            let resp = send(&app, method, path, Some("{}")).await;
            assert_envelope(
                &resp,
                StatusCode::NOT_IMPLEMENTED,
                "api_error",
                "not_implemented",
                &format!("{method} {path}"),
            );
            assert_hygiene(&resp, &format!("{method} {path}"));
            assert!(
                resp.message().starts_with(&format!("{method} {path}")),
                "{method} {path} の message がメソッド + パスで始まらない: {}",
                resp.message()
            );
            // 経路が無いので 405 は立てられない = Allow ヘッダも無い。
            assert_eq!(
                resp.hdr("allow"),
                None,
                "{method} {path} に Allow が付いた (405 の意味になる)"
            );
            assert_ne!(resp.status, StatusCode::METHOD_NOT_ALLOWED);
        }
    }
}

#[tokio::test]
async fn unimplemented_openai_and_ollama_paths_answer_404_for_every_method() {
    let app = app();
    for path in NOT_FOUND_PATHS {
        for method in METHODS {
            let resp = send(&app, method, path, Some("{}")).await;
            assert_envelope(
                &resp,
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "unknown_route",
                &format!("{method} {path}"),
            );
            assert_hygiene(&resp, &format!("{method} {path}"));
            assert_eq!(
                resp.message(),
                format!("Unknown route: {method} {path}"),
                "{method} {path} の message 形が変わった"
            );
            assert_eq!(resp.hdr("allow"), None, "{method} {path} に Allow が付いた");
            assert_ne!(
                resp.status,
                StatusCode::NOT_IMPLEMENTED,
                "{method} {path} が 501 に変わった (404 契約の変更)"
            );
        }
    }
}

#[tokio::test]
async fn status_split_matches_the_501_registry() {
    // 501 の一覧は embeddings / responses の 2 本だけ。表と実装がずれたら落ちる。
    let listed: Vec<&str> = UNIMPLEMENTED_OPENAI_PATHS.iter().map(|(p, _)| *p).collect();
    assert_eq!(listed, PROBES, "501 の一覧が監査の想定とずれた");

    let app = app();
    for path in all_paths() {
        let resp = send(&app, "POST", path, Some("{}")).await;
        let expected = if is_probe(path) {
            StatusCode::NOT_IMPLEMENTED
        } else {
            StatusCode::NOT_FOUND
        };
        assert_eq!(
            resp.status, expected,
            "{path} が {} を返した (期待 {}): {}",
            resp.status.as_u16(),
            expected.as_u16(),
            resp.raw
        );
        // hint 表 (501 判定) と実応答が一致する。
        assert_eq!(
            denno_server::unimplemented_openai_hint(path).is_some(),
            is_probe(path),
            "{path} の hint 表と実応答の分類がずれた"
        );
    }
}

#[tokio::test]
async fn trailing_slash_rule_is_one_slash_only() {
    let app = app();
    // 501 側: 末尾スラッシュ 1 個は同じ経路、2 個は別物。
    for path in PROBES {
        let one = send(&app, "POST", &format!("{path}/"), Some("{}")).await;
        assert_envelope(
            &one,
            StatusCode::NOT_IMPLEMENTED,
            "api_error",
            "not_implemented",
            &format!("{path}/"),
        );
        let two = send(&app, "POST", &format!("{path}//"), Some("{}")).await;
        assert_envelope(
            &two,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "unknown_route",
            &format!("{path}//"),
        );
    }
    // 404 側: スラッシュを足しても 404 のまま (501 に昇格しない)。
    for path in ["/v1/audio/speech", "/v1/files", "/api/push"] {
        let resp = send(&app, "POST", &format!("{path}/"), Some("{}")).await;
        assert_envelope(
            &resp,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "unknown_route",
            &format!("{path}/"),
        );
    }
    // 似ているが別の経路は 501 にしない。
    for path in ["/v1/embedding", "/v1/embeddings/extra", "/v2/embeddings"] {
        let resp = send(&app, "POST", path, Some("{}")).await;
        assert_envelope(
            &resp,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "unknown_route",
            path,
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 封筒の中身: 501 は代替経路を案内し、成功や SSE を装わない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn not_implemented_message_names_an_alternative_and_never_streams() {
    let app = app();
    for path in PROBES {
        // stream: true を付けても SSE にしない (封筒のまま)。
        let resp = send(
            &app,
            "POST",
            path,
            Some(r#"{"model":"denno-test","input":"hi","stream":true}"#),
        )
        .await;
        assert_envelope(
            &resp,
            StatusCode::NOT_IMPLEMENTED,
            "api_error",
            "not_implemented",
            &format!("{path} stream:true"),
        );
        assert!(
            !resp
                .hdr("content-type")
                .unwrap_or("")
                .contains("event-stream"),
            "{path} の probe に SSE を返した"
        );
        let msg = resp.message();
        assert!(
            msg.contains("not implemented"),
            "{path} の message が未実装と書いていない: {msg}"
        );
        assert!(
            msg.contains("/v1/chat/completions"),
            "{path} の message に代替経路が無い: {msg}"
        );
        // 成功封筒 (choices / data / object) を混ぜない。
        for key in ["choices", "data", "object", "id"] {
            assert!(
                resp.body.get(key).is_none(),
                "{path} の 501 本文に成功時のキー {key} が混ざった: {}",
                resp.raw
            );
        }
    }
}

#[tokio::test]
async fn malformed_body_does_not_change_the_status() {
    let app = app();
    // fallback は本文を読まない。壊れた JSON でも 501 / 404 のまま。
    for path in all_paths() {
        let resp = send(&app, "POST", path, Some(r#"{"input":"#)).await;
        let expected = if is_probe(path) {
            StatusCode::NOT_IMPLEMENTED
        } else {
            StatusCode::NOT_FOUND
        };
        assert_eq!(
            resp.status, expected,
            "{path} が壊れた JSON で {} になった: {}",
            resp.status.as_u16(),
            resp.raw
        );
        assert!(resp.body.is_object(), "{path} の本文が JSON でない");
    }
}

// ---------------------------------------------------------------------------
// 3. 漏洩: 反射するのはクライアントのパスだけ / 資格情報は伏せる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn only_the_request_path_is_reflected_and_queries_are_dropped() {
    let app = app();
    // クエリに資格情報・内部パス風の値を入れても本文へ出さない。
    let queries = [
        "?model=../../etc/passwd&token=sk-live-abc123456789",
        "?path=/srv/private/id_rsa",
        "?api_key=AKIAIOSFODNN7EXAMPLE&x=1",
    ];
    for path in ["/api/pull", "/v1/files", "/v1/embeddings"] {
        for q in queries {
            let resp = send(&app, "POST", &format!("{path}{q}"), Some("{}")).await;
            let msg = resp.message();
            assert!(
                !msg.contains('?'),
                "{path} の message にクエリが反射した: {msg}"
            );
            for leaked in ["sk-live-abc123456789", "AKIAIOSFODNN7EXAMPLE", "/srv/private", "/etc/passwd"] {
                assert!(
                    !msg.contains(leaked),
                    "{path}{q} の message に {leaked:?} が漏れた: {msg}"
                );
                assert!(
                    !resp.raw.contains(leaked),
                    "{path}{q} の本文に {leaked:?} が漏れた: {}",
                    resp.raw
                );
            }
            assert_no_internal_leak(&resp.raw, &format!("{path}{q}"));
        }
    }
}

#[tokio::test]
async fn credential_shaped_path_segments_are_redacted() {
    let app = app();
    let cases = [
        ("/v1/files/sk-live-abc123456789", "sk-live-abc123456789"),
        ("/api/pull/ghp_abcdefghij0123456789", "ghp_abcdefghij0123456789"),
        ("/v1/audio/xoxb-1234567890-abcdef", "xoxb-1234567890-abcdef"),
    ];
    for (path, secret) in cases {
        let resp = send(&app, "POST", path, Some("{}")).await;
        assert_eq!(resp.status, StatusCode::NOT_FOUND, "{path}: {}", resp.raw);
        assert!(
            !resp.raw.contains(secret),
            "{path} の本文に資格情報が漏れた: {}",
            resp.raw
        );
        assert!(
            resp.message().contains("<redacted>"),
            "{path} の message が伏せていない: {}",
            resp.message()
        );
        // 伏せた後もパスの形 (先頭の経路) は残る = 診断可能性は保つ。
        assert!(
            resp.message().starts_with("Unknown route: POST /v1/")
                || resp.message().starts_with("Unknown route: POST /api/"),
            "{path} の message が経路を失った: {}",
            resp.message()
        );
    }
}

#[tokio::test]
async fn internal_markers_never_appear_in_unimplemented_responses() {
    let app = app();
    for path in all_paths() {
        for method in ["GET", "POST"] {
            let resp = send(&app, method, path, Some("{}")).await;
            assert_no_internal_leak(&resp.raw, &format!("{method} {path}"));
            assert_no_internal_leak(&format!("{:?}", resp.headers), &format!("{method} {path} headers"));
        }
    }
}

#[tokio::test]
async fn traversal_bytes_are_echoed_as_sent_not_resolved() {
    let app = app();
    // 反射するのはクライアントが送ったバイト列そのもの。サーバ側で解決しない。
    let path = "/v1/files/../../../../etc/passwd";
    let resp = send(&app, "GET", path, None).await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "{}", resp.raw);
    assert_eq!(
        resp.message(),
        format!("Unknown route: GET {path}"),
        "パスがそのまま反射されていない (解決や切り詰めが入った)"
    );
    // JSON として正しくエスケープされている (生の制御文字を混ぜない)。
    assert!(resp.body.is_object(), "{}", resp.raw);
}

// ---------------------------------------------------------------------------
// 4. CORS: 許可オリジンだけ echo、拒否 / null は出さない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cors_echoes_only_allowed_origins_on_unimplemented_routes() {
    let app = app();
    for path in all_paths() {
        let allowed = send_with_headers(
            &app,
            "POST",
            path,
            Some("{}"),
            &[("origin", ALLOWED_ORIGIN)],
        )
        .await;
        assert_eq!(
            allowed.hdr("access-control-allow-origin"),
            Some(ALLOWED_ORIGIN),
            "{path}: 許可オリジンが echo されない"
        );
        assert_eq!(
            allowed.hdr("vary"),
            Some("Origin"),
            "{path}: Vary: Origin が無い"
        );
        assert!(
            allowed
                .hdr("access-control-expose-headers")
                .unwrap_or("")
                .contains("x-request-id"),
            "{path}: expose-headers に x-request-id が無い"
        );

        let denied = send_with_headers(
            &app,
            "POST",
            path,
            Some("{}"),
            &[("origin", DENIED_ORIGIN)],
        )
        .await;
        assert_eq!(
            denied.hdr("access-control-allow-origin"),
            None,
            "{path}: 拒否オリジンに Allow-Origin を返した"
        );
        assert_eq!(
            denied.hdr("vary"),
            None,
            "{path}: 拒否オリジンに Vary を返した (既存契約と違う)"
        );

        // `Origin: null` は誰でも名乗れるので echo しない。
        let null = send_with_headers(&app, "POST", path, Some("{}"), &[("origin", "null")]).await;
        assert_eq!(
            null.hdr("access-control-allow-origin"),
            None,
            "{path}: Origin: null を echo した"
        );
    }
}

#[tokio::test]
async fn cors_wildcard_config_sets_star_without_credentials() {
    let cors = CorsConfig { allow_any: true, origins: Vec::new(), allow_loopback: false };
    let app = app_with(cors, None, DEFAULT_BODY_LIMIT);
    for path in all_paths() {
        let resp = send_with_headers(&app, "POST", path, Some("{}"), &[("origin", DENIED_ORIGIN)]).await;
        assert_eq!(
            resp.hdr("access-control-allow-origin"),
            Some("*"),
            "{path}: `*` 構成で Allow-Origin が `*` でない"
        );
        assert_eq!(resp.hdr("vary"), None, "{path}: `*` で Vary を出した");
        assert_eq!(
            resp.hdr("access-control-allow-credentials"),
            None,
            "{path}: `*` で資格情報を許可した"
        );
    }
}

#[tokio::test]
async fn preflight_is_answered_before_routing_and_leaks_nothing() {
    let app = app();
    for path in all_paths() {
        // プリフライトはルーティングより外側 (CORS 層) で完結する。
        let ok = send_with_headers(
            &app,
            "OPTIONS",
            path,
            None,
            &[
                ("origin", ALLOWED_ORIGIN),
                ("access-control-request-method", "POST"),
                ("access-control-request-headers", "content-type, authorization"),
            ],
        )
        .await;
        assert_eq!(
            ok.status,
            StatusCode::NO_CONTENT,
            "{path}: プリフライトが 204 でない: {}",
            ok.raw
        );
        assert_eq!(
            ok.hdr("access-control-allow-origin"),
            Some(ALLOWED_ORIGIN),
            "{path}: プリフライトに Allow-Origin が無い"
        );
        assert!(
            ok.hdr("access-control-allow-methods")
                .unwrap_or("")
                .contains("POST"),
            "{path}: Allow-Methods に POST が無い"
        );
        assert_eq!(ok.body_len, 0, "{path}: プリフライトに本文がある");
        assert_hygiene(&ok, &format!("OPTIONS {path} preflight"));

        // 拒否オリジンのプリフライトは CORS ヘッダ無しで 204。
        let denied = send_with_headers(
            &app,
            "OPTIONS",
            path,
            None,
            &[("origin", DENIED_ORIGIN), ("access-control-request-method", "POST")],
        )
        .await;
        assert_eq!(denied.status, StatusCode::NO_CONTENT, "{path}");
        assert_eq!(denied.hdr("access-control-allow-origin"), None, "{path}");
        assert_eq!(denied.hdr("access-control-allow-methods"), None, "{path}");

        // プリフライトの形でない OPTIONS は通常の 501 / 404 に落ちる。
        let plain = send_with_headers(&app, "OPTIONS", path, None, &[("origin", ALLOWED_ORIGIN)]).await;
        let expected = if is_probe(path) {
            StatusCode::NOT_IMPLEMENTED
        } else {
            StatusCode::NOT_FOUND
        };
        assert_eq!(plain.status, expected, "{path}: 素の OPTIONS が {} になった", plain.status.as_u16());
    }
}

// ---------------------------------------------------------------------------
// 5. 認証の非漏洩: 鍵の有無・Authorization の内容で応答を変えない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn api_key_configuration_does_not_change_unimplemented_responses() {
    const KEY: &str = "test-secret-key-3136";
    let open = app_with(CorsConfig::default(), None, DEFAULT_BODY_LIMIT);
    let keyed = app_with(CorsConfig::default(), Some(KEY), DEFAULT_BODY_LIMIT);

    for path in all_paths() {
        for method in ["GET", "POST", "PUT", "DELETE"] {
            let a = send(&open, method, path, Some("{}")).await;
            let b = send(&keyed, method, path, Some("{}")).await;
            assert_eq!(a.status, b.status, "{method} {path}: 鍵の有無で status が変わった");
            assert_eq!(
                a.body, b.body,
                "{method} {path}: 鍵の有無で本文が変わった (認証状態が漏れる)"
            );
            assert_ne!(b.status, StatusCode::UNAUTHORIZED, "{method} {path}: 未実装経路が 401 を返した");

            // 間違った鍵・正しい鍵でも同じ (401 を返さない = 鍵の正否を探れない)。
            for auth in ["Bearer wrong-key", "Bearer test-secret-key-3136", "Basic Zm9vOmJhcg=="] {
                let c = send_with_headers(
                    &keyed,
                    method,
                    path,
                    Some("{}"),
                    &[("authorization", auth), ("x-api-key", "test-secret-key-3136")],
                )
                .await;
                assert_eq!(c.status, b.status, "{method} {path}: Authorization で status が変わった");
                assert_eq!(c.body, b.body, "{method} {path}: Authorization で本文が変わった");
            }
        }
    }
}

#[tokio::test]
async fn auth_material_is_never_reflected() {
    const KEY: &str = "test-secret-key-3136";
    let keyed = app_with(CorsConfig::default(), Some(KEY), DEFAULT_BODY_LIMIT);
    let secrets = [
        "sk-live-authsecret0123456789",
        "AKIAIOSFODNN7EXAMPLE",
        "Bearer-eyJhbGciOiJIUzI1NiJ9",
    ];
    for path in all_paths() {
        for secret in secrets {
            let resp = send_with_headers(
                &keyed,
                "POST",
                path,
                Some("{}"),
                &[("authorization", &format!("Bearer {secret}")), ("x-api-key", secret)],
            )
            .await;
            assert!(
                !resp.raw.contains(secret),
                "{path} の本文に Authorization / x-api-key の値が漏れた: {}",
                resp.raw
            );
            for word in ["authorization", "x-api-key", "Bearer", "bearer", "api_key"] {
                assert!(
                    !resp.message().contains(word),
                    "{path} の message が認証情報の語を含む: {}",
                    resp.message()
                );
            }
            // 本文は封筒の 4 キーのまま (認証の診断情報を足していない)。
            let mut keys: Vec<&str> = resp
                .err()
                .as_object()
                .unwrap_or_else(|| panic!("{path}: 封筒でない: {}", resp.raw))
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(keys, ["code", "message", "param", "type"], "{path}: {keys:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// 6. 前段 (ボディ上限 / keep-alive / HEAD) との噛み合わせ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_body_is_rejected_before_routing_without_leaks() {
    // ボディ上限はルーティングより外側。上限超過の Content-Length は
    // 501 / 404 より先に 413 になる (既存の body_limit 契約)。ここでは
    // 「413 でもヘッダ衛生が掛かり、内部情報を出さない」ことだけを固定する。
    let app = app_with(CorsConfig::default(), None, 64);
    let addr = serve(app).await;
    let body = "x".repeat(200);
    let req = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let (status, headers, wire_body) = split_wire(&raw_exchange(addr, &req).await);
    assert!(
        status.starts_with("HTTP/1.1 413"),
        "上限超過の probe が 413 でない: {status}"
    );
    assert_eq!(wire_header(&headers, "x-content-type-options"), Some("nosniff"));
    assert!(wire_header(&headers, "x-request-id").is_some(), "413 に x-request-id が無い");
    assert_eq!(wire_header(&headers, "server"), None, "413 に Server ヘッダが付いた");
    assert_no_internal_leak(&wire_body, "413 body");
    assert!(
        wire_body.contains("64"),
        "413 の本文に実効上限が無い: {wire_body}"
    );
}

#[tokio::test]
async fn unread_request_body_does_not_poison_keepalive() {
    // 501 は本文を読まないが、hyper が残りを捨てて次の要求を正しく処理する
    // (残バイトを次リクエストとして解釈しない = smuggling 不成立)。
    let addr = serve(app()).await;
    let req = "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    let wire = raw_exchange(addr, req).await;
    assert!(wire.starts_with("HTTP/1.1 501"), "最初の応答が 501 でない: {wire}");
    let second = wire
        .find("HTTP/1.1 200")
        .unwrap_or_else(|| panic!("同じ接続で /health が 200 にならない: {wire}"));
    assert!(
        wire[second..].contains(r#"{"status":"ok"}"#),
        "/health の本文が期待と違う: {wire}"
    );
    assert_eq!(
        wire.matches("HTTP/1.1").count(),
        2,
        "応答が 2 本でない (残バイトが要求として解釈された可能性): {wire}"
    );
}

#[tokio::test]
async fn head_on_probe_returns_headers_only_with_consistent_length() {
    let app = app();
    let head = send(&app, "HEAD", "/v1/embeddings", None).await;
    assert_eq!(head.status, StatusCode::NOT_IMPLEMENTED);
    // HEAD の message は "HEAD ..." なので GET と本文長は 1 バイト違う。
    // 比較するのは「同じ応答の content-length と本文長」。
    assert_eq!(
        head.hdr("content-length").map(|v| v.parse::<usize>().ok()),
        Some(Some(head.body_len)),
        "HEAD の content-length が本文長と違う"
    );
    assert!(
        head.message().starts_with("HEAD /v1/embeddings"),
        "HEAD の message が HEAD で始まらない: {}",
        head.message()
    );

    // ワイヤ上では本文を送らない (ヘッダだけ)。
    let addr = serve(app).await;
    let req = "HEAD /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    let wire = raw_exchange(addr, req).await;
    let (status, headers, body) = split_wire(&wire);
    assert!(status.starts_with("HTTP/1.1 501"), "HEAD が 501 でない: {status}");
    assert_eq!(body, "", "HEAD のワイヤ本文が空でない: {body:?}");
    assert_eq!(
        wire_header(&headers, "content-length"),
        head.hdr("content-length"),
        "ワイヤの HEAD の content-length が oneshot と違う"
    );
    assert_eq!(wire_header(&headers, "x-content-type-options"), Some("nosniff"));
}

// ---------------------------------------------------------------------------
// 7. 決定性と登録の不在
// ---------------------------------------------------------------------------

#[tokio::test]
async fn responses_are_deterministic_across_repeats() {
    let app = app();
    let first = send(&app, "POST", "/v1/embeddings", Some("{}")).await;
    for _ in 0..20 {
        let again = send(&app, "POST", "/v1/embeddings", Some("{}")).await;
        assert_eq!(again.status, first.status);
        assert_eq!(again.body, first.body, "同じ要求で本文が変わった");
    }
    // x-request-id は毎回新しく生成される (本文には入らない)。
    let other = send(&app, "POST", "/v1/embeddings", Some("{}")).await;
    assert_ne!(
        first.hdr("x-request-id"),
        other.hdr("x-request-id"),
        "x-request-id が固定されている"
    );
}

#[test]
fn audited_paths_are_absent_from_router_and_spec() {
    for path in all_paths() {
        let trimmed = path.trim_end_matches('/');
        assert!(
            !ROUTER_SRC.contains(&format!(".route(\"{trimmed}\"")),
            "{path} を `.route` で登録している (未実装の前提が崩れた)"
        );
        // 仕様 (`docs/openapi.yaml`) の paths: にも無い。
        assert!(
            !SPEC.contains(&format!("\n  {trimmed}:")),
            "docs/openapi.yaml に {path} が載っている"
        );
    }
    // ワイルドカード系の接頭辞は仕様に一切現れない。
    for prefix in ["/v1/audio", "/v1/files", "/api/pull", "/api/push"] {
        assert!(
            !SPEC.contains(&format!("\n  {prefix}")),
            "docs/openapi.yaml に {prefix} 系の経路が載っている"
        );
    }
}

#[test]
fn audit_source_has_no_forbidden_strings() {
    // このファイル自身が LAN IP / メール / ホスト絶対パスを持たないこと。
    // (テストの自己矛盾を避けるため、文字列は分割して組み立てる)
    let src = include_str!("unimplemented_routes_3136.rs");
    let forbidden = [
        concat!("/", "home", "/"),
        concat!("/", "work", "/"),
        concat!("@", "example.com"),
        concat!("192", ".168."),
        concat!("10", ".0.0."),
    ];
    for s in forbidden {
        assert!(!src.contains(s), "テストソースに禁止文字列 {s:?} がある");
    }
}
