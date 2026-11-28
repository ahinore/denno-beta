//! task 2719: 認証マトリクスの境界 — ヘッダ名の大小・空白・空トークン・
//! 接頭辞違いを 3 プロトコル (Anthropic / OpenAI / Ollama) 横断で固定する。
//!
//! 既存テストとの分担:
//! - `auth_edge_1529.rs`: 単一/複数キー、Bearer 字句、OR、免除ルートの基礎。
//! - `auth_scheme_edge_2244.rs`: 重複ヘッダ・非 ASCII・スキーム境界。
//! - `auth_multi_key_edge_2504.rs`: キー回転と 401 非反射。
//! - 本ファイル: 「同じ資格情報を別の綴りで送ったときに受理集合が変わらない」
//!   ことを **全保護ルート × 3 プロトコル** で行列化し、公開ルート
//!   (`/health` `/ready` `/metrics`) が資格情報の有無・正誤で挙動を変えない
//!   こと、401 が本文にもヘッダにも秘密を反射しないことを固定する。
//!
//! タイミングそのものは決定論的に測れないため、`constant_time_eq` の
//! 「接頭辞・長さで早期一致しない」性質を値のレベルで検証する
//! (`constant_time_comparison_has_no_prefix_or_length_shortcut`)。
//!
//! `src/` は変更しない。実時間・スレッド競合・環境変数に依存しない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const MODELS: &str = "/v1/models";
const CANARY: &str = "canary-2719-never-reflect";

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// `api_key` は本番と同じ「カンマ区切りの 1 本」(None = 認証なし)。
fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app(api_key: Option<&str>) -> Router {
    denno_server::router(state(api_key))
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or(Value::Null)
}

// ---------------------------------------------------------------------------
// 保護ルートの行列 (3 プロトコル)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

struct Endpoint {
    label: &'static str,
    proto: Proto,
    method: &'static str,
    path: &'static str,
    body: &'static str,
}

const ENDPOINTS: &[Endpoint] = &[
    Endpoint {
        label: "anthropic GET /v1/models",
        proto: Proto::Anthropic,
        method: "GET",
        path: MODELS,
        body: "",
    },
    Endpoint {
        label: "anthropic GET /v1/models/:id",
        proto: Proto::Anthropic,
        method: "GET",
        path: "/v1/models/denno-test",
        body: "",
    },
    Endpoint {
        label: "anthropic POST /v1/messages",
        proto: Proto::Anthropic,
        method: "POST",
        path: "/v1/messages",
        body: "{}",
    },
    Endpoint {
        label: "anthropic POST /v1/messages/count_tokens",
        proto: Proto::Anthropic,
        method: "POST",
        path: "/v1/messages/count_tokens",
        body: "{}",
    },
    Endpoint {
        label: "openai POST /v1/chat/completions",
        proto: Proto::OpenAi,
        method: "POST",
        path: "/v1/chat/completions",
        body: "{}",
    },
    Endpoint {
        label: "openai POST /v1/completions",
        proto: Proto::OpenAi,
        method: "POST",
        path: "/v1/completions",
        body: "{}",
    },
    Endpoint {
        label: "ollama GET /api/tags",
        proto: Proto::Ollama,
        method: "GET",
        path: "/api/tags",
        body: "",
    },
    Endpoint {
        label: "ollama GET /api/version",
        proto: Proto::Ollama,
        method: "GET",
        path: "/api/version",
        body: "",
    },
    Endpoint {
        label: "ollama POST /api/chat",
        proto: Proto::Ollama,
        method: "POST",
        path: "/api/chat",
        body: "{}",
    },
    Endpoint {
        label: "ollama POST /api/generate",
        proto: Proto::Ollama,
        method: "POST",
        path: "/api/generate",
        body: "{}",
    },
    Endpoint {
        label: "ollama POST /api/show",
        proto: Proto::Ollama,
        method: "POST",
        path: "/api/show",
        body: "{}",
    },
    Endpoint {
        label: "ollama GET /api/ps",
        proto: Proto::Ollama,
        method: "GET",
        path: "/api/ps",
        body: "",
    },
    Endpoint {
        label: "cache GET /v1/cache/stats",
        proto: Proto::Anthropic,
        method: "GET",
        path: "/v1/cache/stats",
        body: "",
    },
    Endpoint {
        label: "cache DELETE /v1/cache",
        proto: Proto::Anthropic,
        method: "DELETE",
        path: "/v1/cache",
        body: "",
    },
];

fn endpoint_request(ep: &Endpoint, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder().method(ep.method).uri(ep.path);
    if ep.method == "POST" {
        builder = builder.header("content-type", "application/json");
    }
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    builder.body(Body::from(ep.body.to_string())).unwrap()
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

// ---------------------------------------------------------------------------
// ヘッダ名の大小
// ---------------------------------------------------------------------------

#[tokio::test]
async fn header_name_case_is_irrelevant_for_valid_keys() {
    let key = "case-key-2719";
    let app = app(Some(key));

    // HTTP のヘッダ名は大小を区別しない。どの綴りでも同じ資格情報として通る。
    for name in ["x-api-key", "X-Api-Key", "X-API-KEY", "x-API-Key"] {
        for ep in ENDPOINTS {
            let (s, _, body) = send(&app, endpoint_request(ep, &[(name, key)])).await;
            assert_ne!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} ヘッダ名 = {name} body = {body}",
                ep.label
            );
        }
    }
    for name in ["authorization", "Authorization", "AUTHORIZATION", "AuThOrIzAtIoN"] {
        for ep in ENDPOINTS {
            let value = format!("Bearer {key}");
            let (s, _, body) = send(&app, endpoint_request(ep, &[(name, &value)])).await;
            assert_ne!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} ヘッダ名 = {name} body = {body}",
                ep.label
            );
        }
    }
}

#[tokio::test]
async fn mixed_case_header_name_does_not_create_a_second_candidate() {
    // 同じヘッダ名を大小違いで 2 本送っても、HeaderMap 上は同じ名前。
    // 候補は 1 本目だけなので、2 本目が正しくても 1 本目が不一致なら 401。
    let app = app(Some("dup-case-2719"));
    let req = Request::builder()
        .method("GET")
        .uri(MODELS)
        .header("x-api-key", "wrong-2719")
        .header("X-Api-Key", "dup-case-2719")
        .body(Body::empty())
        .unwrap();
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "body = {body}");

    // 逆順なら 1 本目が正しいので通る (順序が意味を持つことの対照)。
    let req = Request::builder()
        .method("GET")
        .uri(MODELS)
        .header("X-Api-Key", "dup-case-2719")
        .header("x-api-key", "wrong-2719")
        .body(Body::empty())
        .unwrap();
    let (s, _, body) = send(&app, req).await;
    assert_ne!(s, StatusCode::UNAUTHORIZED, "body = {body}");
}

#[tokio::test]
async fn header_names_are_matched_byte_exactly_not_by_prefix() {
    // ヘッダ名の接頭辞・別名は受け付けない (`x-api-keys` などは別ヘッダ)。
    let app = app(Some("name-2719"));
    for name in ["x-api-keys", "x-api-keyy", "api-key", "x_api_key", "xapikey"] {
        let (s, _, body) = send(&app, endpoint_request(&ENDPOINTS[0], &[(name, "name-2719")])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "name = {name} body = {body}");
    }
}

// ---------------------------------------------------------------------------
// Bearer スキームと空白
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bearer_scheme_case_and_separator_ows_are_irrelevant_for_valid_keys() {
    let key = "bearer-ows-2719";
    let app = app(Some(key));

    for value in [
        format!("Bearer {key}"),
        format!("bearer {key}"),
        format!("BEARER {key}"),
        format!("BeArEr {key}"),
        format!("Bearer  {key}"),
        format!("Bearer   {key}"),
        format!("Bearer {key}  "),
    ] {
        for ep in ENDPOINTS {
            let (s, _, body) = send(&app, endpoint_request(ep, &[("authorization", &value)])).await;
            assert_ne!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} value = {value:?} body = {body}",
                ep.label
            );
        }
    }
}

#[tokio::test]
async fn bearer_requires_an_ascii_space_separator() {
    let key = "sep-2719";
    let app = app(Some(key));

    for value in [
        format!("Bearer\t{key}"),
        format!("Bearer\u{00a0}{key}"),
        format!("Bearer:{key}"),
        format!("Bearer{key}"),
        format!("Bearer,{key}"),
    ] {
        let (s, _, body) = send(&app, endpoint_request(&ENDPOINTS[0], &[("authorization", &value)])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "value = {value:?} body = {body}");
    }
}

#[tokio::test]
async fn x_api_key_surrounding_ows_is_trimmed_across_protocols() {
    let key = "trim-2719";
    let app = app(Some(key));

    for sent in [
        format!("{key}"),
        format!(" {key}"),
        format!("{key} "),
        format!("  {key}  "),
        format!("\t{key}\t"),
    ] {
        for ep in ENDPOINTS {
            let (s, _, body) = send(&app, endpoint_request(ep, &[("x-api-key", &sent)])).await;
            assert_ne!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} sent = {sent:?} body = {body}",
                ep.label
            );
        }
    }

    // 内部空白はキーの一部で、分割もされない。
    for sent in ["trim 2719", "trim-2719,trim-2719"] {
        let (s, _, body) = send(&app, endpoint_request(&ENDPOINTS[0], &[("x-api-key", &sent)])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "sent = {sent:?} body = {body}");
    }
}

// ---------------------------------------------------------------------------
// 空トークン
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_tokens_never_authenticate_on_any_protected_route() {
    let app = app(Some("nonempty-2719"));
    let empties = [
        ("x-api-key", ""),
        ("x-api-key", " "),
        ("x-api-key", "\t"),
        ("x-api-key", "   \t  "),
        ("authorization", ""),
        ("authorization", " "),
        ("authorization", "Bearer"),
        ("authorization", "Bearer "),
        ("authorization", "Bearer   "),
        ("authorization", "Bearer \t"),
    ];

    for ep in ENDPOINTS {
        for (name, value) in empties {
            let (s, _, body) = send(&app, endpoint_request(ep, &[(name, value)])).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} {name} = {value:?} body = {body}",
                ep.label
            );
        }
        // 資格情報ヘッダなしも 401。
        let (s, _, body) = send(&app, endpoint_request(ep, &[])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{} 欠落 body = {body}", ep.label);
    }
}

#[tokio::test]
async fn empty_key_configuration_is_not_an_empty_token_bypass() {
    // 設定が空文字でも「認証なし」ではない。空トークンとも一致しない。
    for cfg in ["", " ", " , ", "\t"] {
        let app = app(Some(cfg));
        for ep in ENDPOINTS {
            let (s, _, body) = send(&app, endpoint_request(ep, &[("x-api-key", "")])).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "cfg = {cfg:?} {} body = {body}", ep.label);
            let (s, _, body) =
                send(&app, endpoint_request(ep, &[("authorization", "Bearer ")])).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "cfg = {cfg:?} {} body = {body}", ep.label);
        }
    }
}

// ---------------------------------------------------------------------------
// 接頭辞・近似キー
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wrong_prefix_and_near_miss_tokens_are_rejected_across_protocols() {
    let key = "sk-live-2719-abcdef";
    let app = app(Some(&format!("other-2719,{key}")));

    let guesses = [
        "sk-live-2719-abcde",     // 1 文字短い
        "sk-live-2719-abcdef0",   // 1 文字長い
        "sk-live-2719-abcdeg",    // 同長・最終文字違い
        "sk-live-2719-ABCDEF",    // 大小違い
        "sk-live-2719",           // 接頭辞
        "sk-live-2719-abcdef-x",  // 延長
        "sk-",                    // 極短の接頭辞
        "s",                      // 1 文字
        "SK-LIVE-2719-ABCDEF",    // 全体大文字
    ];

    for ep in ENDPOINTS {
        for guess in guesses {
            let (s, _, body) = send(&app, endpoint_request(ep, &[("x-api-key", guess)])).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} x-api-key = {guess:?} body = {body}",
                ep.label
            );
            let bearer = format!("Bearer {guess}");
            let (s, _, body) =
                send(&app, endpoint_request(ep, &[("authorization", &bearer)])).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} bearer = {guess:?} body = {body}",
                ep.label
            );
        }
    }

    // 前後 OWS は落ちるので、これは正しい資格情報として通る (対照)。
    let (s, _, body) =
        send(&app, endpoint_request(&ENDPOINTS[0], &[("x-api-key", " sk-live-2719-abcdef ")])).await;
    assert_ne!(s, StatusCode::UNAUTHORIZED, "body = {body}");
}

#[tokio::test]
async fn one_byte_difference_at_every_position_is_rejected() {
    // 定数時間比較が「一致した位置まで」で真にならないことを、全位置の
    // 1 バイト改変で確認する (決定論的。タイミングは測らない)。
    let secret = b"timing-2719-secret";
    let app = app(Some(std::str::from_utf8(secret).unwrap()));

    for i in 0..secret.len() {
        let mut mutated = secret.to_vec();
        mutated[i] ^= 0x01;
        let sent = String::from_utf8(mutated).unwrap();
        let (s, _, body) = send(&app, endpoint_request(&ENDPOINTS[0], &[("x-api-key", &sent)])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "position = {i} body = {body}");
    }
}

#[test]
fn constant_time_comparison_has_no_prefix_or_length_shortcut() {
    use denno_server::constant_time_eq;

    let secret = b"cmp-2719-secret";
    assert!(constant_time_eq(secret, secret));
    assert!(constant_time_eq(b"", b""));
    assert!(!constant_time_eq(b"", secret));

    // すべての真の接頭辞は不一致 (接頭辞一致で早期 true にならない)。
    for n in 0..secret.len() {
        assert!(
            !constant_time_eq(&secret[..n], secret),
            "prefix len = {n} が一致扱いになった"
        );
    }
    // すべての延長は不一致。
    for extra in 1..=4 {
        let mut longer = secret.to_vec();
        longer.extend(std::iter::repeat(b'x').take(extra));
        assert!(!constant_time_eq(&longer, secret), "extension = {extra}");
    }
    // 同長の 1 バイト改変は全位置で不一致。
    for i in 0..secret.len() {
        let mut mutated = secret.to_vec();
        mutated[i] ^= 0xff;
        assert!(!constant_time_eq(&mutated, secret), "position = {i}");
    }
}

// ---------------------------------------------------------------------------
// 公開ルート (/health /ready /metrics)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn public_routes_ignore_credentials_and_stay_public() {
    let key = "public-2719";
    let app = app(Some(key));

    for uri in ["/health", "/ready", "/metrics"] {
        // 資格情報なし / 空 / 誤り / 正しい / 未知スキーム — すべて 200。
        let cases: Vec<(&str, &str)> = vec![
            ("x-api-key", ""),
            ("x-api-key", "wrong-2719"),
            ("x-api-key", key),
            ("authorization", "Bearer wrong-2719"),
            ("authorization", "Bearer "),
            ("authorization", "Basic wrong-2719"),
            ("authorization", "Bearer public-2719"),
        ];
        for (name, value) in cases {
            let (s, headers, body) = send(&app, endpoint_request(
                &Endpoint { label: "public", proto: Proto::Anthropic, method: "GET", path: uri, body: "" },
                &[(name, value)],
            ))
            .await;
            assert_eq!(s, StatusCode::OK, "{uri} {name} = {value:?} body = {body}");
            assert!(
                !body.contains(key),
                "{uri} の本文に設定キーが漏れた: {body}"
            );
            for (hn, hv) in headers.iter() {
                assert!(
                    !hv.to_str().unwrap_or("").contains(key),
                    "{uri} のヘッダ {hn} に設定キーが漏れた"
                );
            }
        }

        // 大小違いのヘッダ名でも同じ。
        let (s, _, body) = send(&app, endpoint_request(
            &Endpoint { label: "public", proto: Proto::Anthropic, method: "GET", path: uri, body: "" },
            &[("X-Api-Key", "wrong-2719")],
        ))
        .await;
        assert_eq!(s, StatusCode::OK, "{uri} 大文字ヘッダ body = {body}");
    }

    // 対照: 同じ構成で保護ルートは 401。
    let (s, _, _) = send(&app, get(MODELS)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "対照: /v1/models");
}

#[tokio::test]
async fn public_routes_do_not_require_auth_even_with_keys_configured() {
    // 認証が有効でもプローブは本文を返す (オーケストレータ向け契約)。
    let app = app(Some("probe-2719"));
    let (s, _, body) = send(&app, get("/health")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(json_of(&body)["status"], "ok", "body = {body}");

    let (s, _, body) = send(&app, get("/ready")).await;
    assert_eq!(s, StatusCode::OK, "body = {body}");
    assert!(json_of(&body)["ready"].is_boolean(), "body = {body}");

    let (s, headers, body) = send(&app, get("/metrics")).await;
    assert_eq!(s, StatusCode::OK);
    let ct = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/plain"), "content-type = {ct}");
    assert!(!body.contains("probe-2719"), "metrics にキーが漏れた");
}

// ---------------------------------------------------------------------------
// 401 の非反射
// ---------------------------------------------------------------------------

fn assert_no_reflection(label: &str, headers: &HeaderMap, body: &str, secrets: &[&str]) {
    for secret in secrets {
        assert!(
            !body.contains(secret),
            "{label}: 本文に {secret:?} が漏れた: {body}"
        );
        for (name, value) in headers.iter() {
            let hv = value.to_str().unwrap_or("");
            assert!(
                !hv.contains(secret),
                "{label}: ヘッダ {name} に {secret:?} が漏れた: {hv}"
            );
        }
    }
}

#[tokio::test]
async fn unauthorized_never_reflects_configured_or_provided_secret() {
    let configured = ["cfg-a-2719", "cfg-b-2719", CANARY];
    let app = app(Some(&configured.join(",")));

    let guesses = [
        "cfg-a-271",              // 接頭辞
        "cfg-a-27190",            // 延長
        "cfg-a-2718",             // 同長別値
        "canary-2719-never-reflec", // カナリアの 1 文字短縮
        "guess-2719",             // 無関係
        "Bearer cfg-a-2719",      // スキーム付きを x-api-key に詰める
    ];

    for ep in ENDPOINTS {
        for guess in guesses {
            let (s, headers, body) = send(&app, endpoint_request(ep, &[("x-api-key", guess)])).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{} guess = {guess:?}", ep.label);
            let mut secrets: Vec<&str> = configured.to_vec();
            secrets.push(guess);
            assert_no_reflection(ep.label, &headers, &body, &secrets);

            // Bearer 経路でも同じ。
            let bearer = format!("Bearer {guess}");
            let (s, headers, body) =
                send(&app, endpoint_request(ep, &[("authorization", &bearer)])).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{} bearer = {guess:?}", ep.label);
            let mut secrets: Vec<&str> = configured.to_vec();
            secrets.push(guess);
            secrets.push(&bearer);
            assert_no_reflection(ep.label, &headers, &body, &secrets);
        }
    }
}

#[tokio::test]
async fn unauthorized_body_is_identical_across_token_shapes_per_protocol() {
    // 3 プロトコルそれぞれで、欠落 / 空 / 空白 / 接頭辞 / 近似 / 誤キーの
    // 本文が同じであること (どの形で失敗したかを本文から区別できない)。
    let key = "stable-2719-abcdef";
    let app = app(Some(key));

    let long = "z".repeat(2048);
    let variants: Vec<Option<&str>> = vec![
        None,
        Some(""),
        Some(" "),
        Some("s"),
        Some("stable-2719-abcde"),
        Some("stable-2719-abcdef0"),
        Some("stable-2719-ABC"),
        Some("wrong-2719"),
        Some(long.as_str()),
    ];

    let probes = [
        Endpoint { label: "/v1/models", proto: Proto::Anthropic, method: "GET", path: "/v1/models", body: "" },
        Endpoint {
            label: "/v1/chat/completions",
            proto: Proto::OpenAi,
            method: "POST",
            path: "/v1/chat/completions",
            body: "{}",
        },
        Endpoint { label: "/api/tags", proto: Proto::Ollama, method: "GET", path: "/api/tags", body: "" },
    ];

    for ep in probes {
        let path = ep.path;
        let (s0, _, base) = send(&app, endpoint_request(&ep, &[])).await;
        assert_eq!(s0, StatusCode::UNAUTHORIZED, "{path} 欠落");

        for variant in &variants {
            let (s, _, body) = match variant {
                None => send(&app, endpoint_request(&ep, &[])).await,
                Some(v) => send(&app, endpoint_request(&ep, &[("x-api-key", v)])).await,
            };
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{path} variant = {variant:?}");
            assert_eq!(body, base, "{path} variant = {variant:?} で本文が変わった");
        }

        // プロトコル別の封筒形も同時に固定する。
        let v = json_of(&base);
        match ep.proto {
            Proto::Anthropic => {
                assert_eq!(v["type"], "error", "{path} body = {base}");
                assert_eq!(v["error"]["type"], "authentication_error", "{path}");
                assert_eq!(v["error"]["message"], "invalid x-api-key", "{path}");
            }
            Proto::OpenAi => {
                assert_eq!(v["error"]["type"], "authentication_error", "{path}");
                assert_eq!(v["error"]["message"], "invalid x-api-key", "{path}");
            }
            Proto::Ollama => {
                assert_eq!(v["error"], "invalid x-api-key", "{path} body = {base}");
            }
        }
    }
}

#[tokio::test]
async fn valid_key_in_either_header_is_accepted_per_protocol() {
    let app = app(Some("or-a-2719,or-b-2719"));

    // 片方が誤りでも、他方が一致すれば通る (優先順位ではなく OR)。
    let pairs = [
        ("wrong-2719", "Bearer or-b-2719"),
        ("or-a-2719", "Bearer wrong-2719"),
        ("", "Bearer or-a-2719"),
        ("or-b-2719", "Bearer "),
        ("or-a-2719", "Basic or-b-2719"),
    ];

    for ep in ENDPOINTS {
        for (xkey, auth) in pairs {
            let (s, _, body) = send(
                &app,
                endpoint_request(ep, &[("x-api-key", xkey), ("authorization", auth)]),
            )
            .await;
            assert_ne!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} x-api-key = {xkey:?} authorization = {auth:?} body = {body}",
                ep.label
            );
        }
    }
}

#[tokio::test]
async fn unauthorized_response_headers_are_hygienic() {
    // 401 でも本文は JSON、ヘッダに秘密は載らない。
    let key = "hygiene-2719-secret";
    let app = app(Some(key));
    let (s, headers, body) = send(&app, get(MODELS)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);

    let ct = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    assert!(ct.contains("application/json"), "content-type = {ct}");
    assert_no_reflection("401", &headers, &body, &[key]);

    // 認証チャレンジに設定キーを載せない (載せるなら汎用の Bearer のみ)。
    if let Some(challenge) = headers.get("www-authenticate").and_then(|v| v.to_str().ok()) {
        assert!(!challenge.contains(key), "www-authenticate = {challenge}");
    }
}

#[tokio::test]
async fn non_utf8_credentials_do_not_bypass_or_leak() {
    let key = "utf8-2719";
    let app = app(Some(key));

    // 非 UTF-8 の x-api-key 単独は 401。Bearer 側が正しければ通る。
    let mut req = Request::builder()
        .method("GET")
        .uri(MODELS)
        .body(Body::empty())
        .unwrap();
    req.headers_mut().insert(
        HeaderName::from_static("x-api-key"),
        HeaderValue::from_bytes(b"\xff\xfe\xfd").unwrap(),
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(!body.contains(key));

    let mut req = Request::builder()
        .method("GET")
        .uri(MODELS)
        .body(Body::empty())
        .unwrap();
    req.headers_mut().insert(
        HeaderName::from_static("x-api-key"),
        HeaderValue::from_bytes(b"\xff\xfe\xfd").unwrap(),
    );
    req.headers_mut().insert(
        HeaderName::from_static("authorization"),
        HeaderValue::from_static("Bearer utf8-2719"),
    );
    let (s, _, body) = send(&app, req).await;
    assert_ne!(s, StatusCode::UNAUTHORIZED, "body = {body}");
}
