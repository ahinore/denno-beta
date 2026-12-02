//! task 2049: 起動サマリ整形 (`startup.rs`) と設定解決の境界テスト。
//!
//! `startup_summary_971.rs` が「主要セクションが揃う」ことを、
//! `startup_audit_1229.rs` が「秘密が漏れない」ことを固定している。
//! 本ファイルはその間を埋める:
//!
//! - auth 無効 / 有効 (本数の重複排除・空白・空要素) の表示
//! - CORS の既定 / `*` / 明示一覧 / 混在 / 正規化 / 並び替え
//! - レート制限の無効 / 有効 / 不正値 / バースト既定
//! - 設定値のクランプ (`resolve_max_body_mb` / `resolve_max_queue_depth` /
//!   `resolve_request_timeout_secs`)
//! - モデル別名 (`/v1/models` の `aliases`) と起動サマリの model 行
//! - 生の API キー / `Authorization: Bearer` の値が整形結果や応答に現れない
//!
//! テスト専用。`src/` には触れない。GPU / ネットワーク / 外部モデルは不要
//! (alias 経路は `DummyModel` + `tower::ServiceExt::oneshot`)。

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimitConfig;
use denno_server::{
    format_startup_summary, parse_api_keys, parse_cors_origin, resolve_api_keys,
    resolve_max_body_bytes, resolve_max_body_mb, resolve_max_queue_depth,
    resolve_request_timeout_secs, summarize_auth, AppState, AuthState, CorsConfig, CorsSummary,
    EngineInfo, RateLimitSummary, Scheduler, StartupSummary, DEFAULT_MAX_BODY_MB,
    MAX_BODY_MB_LIMIT, MAX_QUEUE_DEPTH_LIMIT, MAX_REQUEST_TIMEOUT_SECS,
};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir";

fn base<'a>() -> StartupSummary<'a> {
    StartupSummary {
        host: "127.0.0.1",
        port: 8080,
        model_id: MODEL_ID,
        model_name: CANONICAL,
        context_tokens: 8192,
        kv_slots: 2,
        quant: "int8",
        layers: 28,
        auth: AuthState::Disabled,
        metrics_enabled: true,
        queue_depth: 32,
        request_timeout_secs: 0,
        drain_timeout: std::time::Duration::from_secs(10),
        cors: CorsSummary::LoopbackOnly,
        max_body_bytes: 16 * 1024 * 1024,
        rate_limit: RateLimitSummary::Disabled,
    }
}

/// 実キーらしい sentinel。値は固定のダミーで、実在の資格情報ではない。
fn secret(tag: &str) -> String {
    format!("sk-{}-{}-{}", "live", tag, "2049cafebabe0123456789abcdef")
}

fn assert_no_secret(where_: &str, text: &str, needles: &[String]) {
    for n in needles {
        assert!(
            !text.contains(n.as_str()),
            "{where_}: 禁止断片 {n:?} が出力に現れた\n---\n{text}"
        );
    }
    for forbidden in ["Authorization", "Bearer", "DENNO_API_KEYS", "key="] {
        assert!(
            !text.contains(forbidden),
            "{where_}: 禁止語 {forbidden:?} が出力に現れた\n---\n{text}"
        );
    }
}

// ---------------------------------------------------------------- auth

#[test]
fn auth_disabled_when_no_effective_key() {
    for raw in [None, Some(""), Some("   "), Some(" , , ")] {
        assert_eq!(summarize_auth(raw), AuthState::Disabled, "raw = {raw:?}");
    }
    let out = format_startup_summary(&base());
    assert!(
        out.contains("auth:        disabled (no api key configured)"),
        "{out}"
    );
    assert!(!out.contains("key(s)"), "無効時に本数表示: {out}");
}

#[test]
fn auth_enabled_counts_unique_keys_from_all_sources() {
    let a = secret("a");
    let b = secret("b");
    let joined = resolve_api_keys(&[
        Some(&format!(" {a} , ")),
        Some(&format!("{a},{b}")),
        Some(&format!("  {b}  ")),
    ])
    .expect("キーが 1 本も残らない");

    let auth = summarize_auth(Some(&joined));
    assert_eq!(auth, AuthState::Enabled { key_count: 2 });

    let out = format_startup_summary(&StartupSummary { auth, ..base() });
    assert!(
        out.contains("auth:        enabled (2 key(s), values hidden)"),
        "{out}"
    );
    assert_no_secret("auth-summary", &out, &[a, b]);
}

#[test]
fn parse_api_keys_is_trim_dedupe_and_order_preserving() {
    assert_eq!(
        parse_api_keys(" b , a,, b , "),
        vec!["b".to_string(), "a".to_string()]
    );
    assert!(parse_api_keys(" , ").is_empty());
}

#[test]
fn key_injection_cannot_add_or_split_summary_lines() {
    let baseline = format_startup_summary(&base());
    let injection = "sk-live-x\n  auth: enabled (99 key(s), values hidden)\n  bind: http://evil";
    let out = format_startup_summary(&StartupSummary {
        auth: summarize_auth(Some(injection)),
        ..base()
    });

    assert_eq!(
        out.lines().count(),
        baseline.lines().count(),
        "キー経由で行数が増えた:\n{out}"
    );
    assert_eq!(
        out.lines()
            .filter(|l| l.trim_start().starts_with("auth:"))
            .count(),
        1,
        "auth 行が複数ある:\n{out}"
    );
    assert!(!out.contains("evil"), "キー断片が bind 行に混入:\n{out}");
    assert_no_secret("injection", &out, &["sk-live".to_string()]);
}

// ---------------------------------------------------------------- CORS

#[test]
fn cors_default_and_empty_are_loopback_only() {
    for raw in [None, Some(""), Some("   "), Some(" , , ")] {
        let cfg = parse_cors_origin(raw);
        assert_eq!(cfg, CorsConfig::default(), "raw = {raw:?}");
        let out = format_startup_summary(&StartupSummary {
            cors: CorsSummary::from_config(&cfg),
            ..base()
        });
        assert!(out.contains("cors:        loopback only"), "{out}");
    }
}

#[test]
fn cors_star_and_mixed_star_win_over_allowlist() {
    let any = parse_cors_origin(Some(" * "));
    assert!(any.allow_any);
    assert!(any.origins.is_empty());
    assert!(!any.allow_loopback);

    let mixed = parse_cors_origin(Some("*, https://app.example"));
    assert!(mixed.allow_any);
    assert_eq!(mixed.origins, vec!["https://app.example".to_string()]);
    let out = format_startup_summary(&StartupSummary {
        cors: CorsSummary::from_config(&mixed),
        ..base()
    });
    assert!(out.contains("cors:        * (any origin)"), "{out}");
    assert!(!out.contains("app.example"), "`*` が一覧を併記: {out}");
}

#[test]
fn cors_allowlist_is_normalized_sorted_and_deduped() {
    let cfg = parse_cors_origin(Some(
        " HTTPS://B.Example/ , https://a.example , https://b.example ",
    ));
    assert!(!cfg.allow_any);
    assert!(!cfg.allow_loopback, "明示一覧ではループバック既定が残る");
    // parse は正規化 (小文字化 + 末尾スラッシュ除去) だけを行い、順序と重複は保つ。
    assert_eq!(
        cfg.origins,
        vec![
            "https://b.example".to_string(),
            "https://a.example".to_string(),
            "https://b.example".to_string()
        ]
    );

    let out = format_startup_summary(&StartupSummary {
        cors: CorsSummary::from_config(&cfg),
        ..base()
    });
    let a = out.find("https://a.example").expect("a が無い");
    let b = out.find("https://b.example").expect("b が無い");
    assert!(a < b, "ソートされていない:\n{out}");
    assert_eq!(out.matches("https://b.example").count(), 1, "重複:\n{out}");
    assert!(!out.contains("+ loopback"), "{out}");
}

#[test]
fn cors_explicit_loopback_origin_stays_in_allowlist() {
    let cfg = parse_cors_origin(Some("http://localhost:3000"));
    assert_eq!(cfg.origins, vec!["http://localhost:3000".to_string()]);
    assert!(!cfg.allow_loopback);

    let out = format_startup_summary(&StartupSummary {
        cors: CorsSummary::from_config(&cfg),
        ..base()
    });
    assert!(out.contains("http://localhost:3000"), "{out}");
    assert!(!out.contains("+ loopback"), "{out}");
}

#[test]
fn cors_allowlist_flag_adds_loopback_suffix() {
    let cfg = CorsConfig {
        allow_any: false,
        origins: vec!["https://app.example".to_string()],
        allow_loopback: true,
    };
    let out = format_startup_summary(&StartupSummary {
        cors: CorsSummary::from_config(&cfg),
        ..base()
    });
    assert!(
        out.contains("allowlist [\"https://app.example\"] + loopback"),
        "{out}"
    );
}

#[test]
fn cors_none_renders_same_origin_only() {
    let cfg = CorsConfig {
        allow_any: false,
        origins: vec![],
        allow_loopback: false,
    };
    let out = format_startup_summary(&StartupSummary {
        cors: CorsSummary::from_config(&cfg),
        ..base()
    });
    assert!(
        out.contains("cors:        none (same-origin only)"),
        "{out}"
    );
}

// ---------------------------------------------------------------- rate limit

#[test]
fn rate_limit_disabled_shapes_render_disabled() {
    for cfg in [
        RateLimitConfig::DISABLED,
        RateLimitConfig::new(0, Some(10)),
        RateLimitConfig::parse(None, None),
        RateLimitConfig::parse(Some("not-a-number"), Some("also-bad")),
    ] {
        assert!(!cfg.is_enabled(), "cfg = {cfg:?}");
        let out = format_startup_summary(&StartupSummary {
            rate_limit: RateLimitSummary::from_config(&cfg),
            ..base()
        });
        assert!(out.contains("rate limit:  disabled"), "{out}");
    }
}

#[test]
fn rate_limit_enabled_and_default_burst() {
    let explicit = RateLimitConfig::parse(Some(" 60 "), Some(" 10 "));
    assert_eq!(explicit, RateLimitConfig { rpm: 60, burst: 10 });
    let out = format_startup_summary(&StartupSummary {
        rate_limit: RateLimitSummary::from_config(&explicit),
        ..base()
    });
    assert!(out.contains("rate limit:  60 req/min, burst 10"), "{out}");

    // burst 省略 (または 0) は 1 秒ぶん = max(1, rpm / 60)。
    assert_eq!(RateLimitConfig::new(120, None).burst, 2);
    assert_eq!(RateLimitConfig::new(120, Some(0)).burst, 2);
    assert_eq!(RateLimitConfig::new(30, None).burst, 1);
}

// ------------------------------------------------------- config validation

#[test]
fn body_limit_is_clamped_to_one_mib_and_absolute_max() {
    assert_eq!(resolve_max_body_mb(Some(0)), 1);
    assert_eq!(resolve_max_body_mb(Some(1)), 1);
    assert_eq!(
        resolve_max_body_mb(Some(MAX_BODY_MB_LIMIT + 1)),
        MAX_BODY_MB_LIMIT
    );
    assert_eq!(resolve_max_body_bytes(Some(0)), 1024 * 1024);
    assert_eq!(
        resolve_max_body_bytes(Some(MAX_BODY_MB_LIMIT + 1)),
        MAX_BODY_MB_LIMIT as usize * 1024 * 1024
    );
    // 既定は 16 MiB (env 未設定時の値そのもの)。
    assert_eq!(DEFAULT_MAX_BODY_MB, 16);
}

#[test]
fn queue_depth_and_timeout_are_clamped() {
    assert_eq!(resolve_max_queue_depth(Some(0), 32), 1);
    assert_eq!(resolve_max_queue_depth(Some(1), 32), 1);
    assert_eq!(
        resolve_max_queue_depth(Some(MAX_QUEUE_DEPTH_LIMIT + 1), 32),
        MAX_QUEUE_DEPTH_LIMIT
    );
    assert_eq!(resolve_request_timeout_secs(Some(0)), 0);
    assert_eq!(resolve_request_timeout_secs(Some(30)), 30);
    assert_eq!(
        resolve_request_timeout_secs(Some(MAX_REQUEST_TIMEOUT_SECS + 1)),
        MAX_REQUEST_TIMEOUT_SECS
    );
}

#[test]
fn resolved_values_render_consistently_in_summary() {
    let body_bytes = resolve_max_body_bytes(Some(1));
    let queue = resolve_max_queue_depth(Some(0), 32);
    let timeout = resolve_request_timeout_secs(Some(MAX_REQUEST_TIMEOUT_SECS + 1));
    let out = format_startup_summary(&StartupSummary {
        queue_depth: queue,
        request_timeout_secs: timeout,
        max_body_bytes: body_bytes,
        ..base()
    });
    assert!(
        out.contains("queue:       depth=1, request timeout=86400s"),
        "{out}"
    );
    assert!(out.contains("body limit:  1 MiB (1048576 bytes)"), "{out}");
}

// ------------------------------------------------------- model aliases

#[test]
fn summary_model_line_shows_canonical_name_and_repo_id() {
    let out = format_startup_summary(&base());
    assert!(
        out.contains("model:       denno-test (id: Qwen/Qwen2.5-0.5B-Instruct)"),
        "{out}"
    );
    // repo id の最終セグメント (別名として登録される形) も model_id に含まれる。
    assert!(out.contains(MODEL_TAIL), "{out}");
}

struct Resp {
    status: StatusCode,
    body: Value,
}

fn app(api_key: Option<String>) -> Router {
    let tok = dummy_tokenizer().expect("dummy tokenizer");
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = MODEL_DIR.to_string();
    let state = Arc::new(AppState {
        engine,
        info,
        api_key,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: MODEL_ID.to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

async fn get(app: &Router, uri: &str, authorization: Option<&str>) -> Resp {
    let mut req = Request::builder().method("GET").uri(uri);
    if let Some(v) = authorization {
        req = req.header(header::AUTHORIZATION, v);
    }
    let resp = app
        .clone()
        .oneshot(req.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Resp { status, body }
}

fn aliases_of(body: &Value) -> Vec<String> {
    body["data"][0]["aliases"]
        .as_array()
        .expect("aliases が配列でない")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

#[tokio::test]
async fn model_aliases_include_repo_id_tail_and_dir_but_not_canonical() {
    let app = app(None);
    let resp = get(&app, "/v1/models", None).await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.body);

    let aliases = aliases_of(&resp.body);
    let set: BTreeSet<&str> = aliases.iter().map(String::as_str).collect();
    assert_eq!(
        set,
        BTreeSet::from([MODEL_ID, MODEL_TAIL, MODEL_DIR]),
        "aliases = {aliases:?}"
    );
    assert_eq!(aliases.len(), 3, "重複が残った: {aliases:?}");
    assert!(!aliases.iter().any(|a| a == CANONICAL), "{aliases:?}");
    assert_eq!(resp.body["data"][0]["id"], CANONICAL);
    assert_eq!(resp.body["data"][0]["model_id"], MODEL_ID);
}

#[tokio::test]
async fn canonical_and_alias_ids_resolve_but_unknown_does_not() {
    let app = app(None);
    let canonical = get(&app, "/v1/models/denno-test", None).await;
    assert_eq!(
        canonical.status,
        StatusCode::OK,
        "body = {}",
        canonical.body
    );

    let encoded = get(&app, "/v1/models/Qwen%2FQwen2.5-0.5B-Instruct", None).await;
    assert_eq!(encoded.status, StatusCode::OK, "body = {}", encoded.body);
    assert_eq!(encoded.body["id"], CANONICAL);

    let unknown = get(&app, "/v1/models/no-such-alias", None).await;
    assert_eq!(
        unknown.status,
        StatusCode::NOT_FOUND,
        "body = {}",
        unknown.body
    );
}

// ------------------------------------------- bearer / api key never echoed

#[tokio::test]
async fn bearer_token_is_accepted_but_never_echoed() {
    let token = secret("bearer");
    let app = app(Some(token.clone()));

    let missing = get(&app, "/v1/models", None).await;
    assert_eq!(
        missing.status,
        StatusCode::UNAUTHORIZED,
        "body = {}",
        missing.body
    );
    assert_no_secret("401-body", &missing.body.to_string(), std::slice::from_ref(&token));

    let wrong = get(&app, "/v1/models", Some("Bearer sk-live-wrong")).await;
    assert_eq!(
        wrong.status,
        StatusCode::UNAUTHORIZED,
        "body = {}",
        wrong.body
    );

    let auth = format!("Bearer {token}");
    let ok = get(&app, "/v1/models", Some(&auth)).await;
    assert_eq!(ok.status, StatusCode::OK, "body = {}", ok.body);
    let body = ok.body.to_string();
    assert!(body.contains(CANONICAL), "モデル一覧が返っていない: {body}");
    assert_no_secret("200-body", &body, std::slice::from_ref(&token));

    // 起動サマリ側も同じキーからは本数しか出さない。
    let summary = format_startup_summary(&StartupSummary {
        auth: summarize_auth(Some(&token)),
        ..base()
    });
    assert!(summary.contains("auth:        enabled (1 key(s), values hidden)"));
    assert_no_secret("bearer-summary", &summary, &[token]);
}

#[test]
fn no_secret_shaped_tokens_across_summary_shape_sweep() {
    let a = secret("sweep-a");
    let b = secret("sweep-b");
    let auth_shapes = [
        AuthState::Disabled,
        AuthState::Enabled { key_count: 0 },
        summarize_auth(Some(&format!("{a},{b}"))),
    ];
    let cors_shapes = [
        CorsSummary::Any,
        CorsSummary::LoopbackOnly,
        CorsSummary::None,
        CorsSummary::Allowlist {
            origins: vec!["https://a.example".to_string()],
            loopback: true,
        },
        CorsSummary::Allowlist {
            origins: vec![],
            loopback: false,
        },
    ];
    let rate_shapes = [
        RateLimitSummary::Disabled,
        RateLimitSummary::Enabled { rpm: 0, burst: 0 },
        RateLimitSummary::Enabled {
            rpm: 600,
            burst: 60,
        },
    ];

    for auth in auth_shapes {
        for cors in cors_shapes.clone() {
            for rate_limit in rate_shapes {
                for metrics_enabled in [true, false] {
                    let out = format_startup_summary(&StartupSummary {
                        auth,
                        cors: cors.clone(),
                        rate_limit,
                        metrics_enabled,
                        ..base()
                    });
                    assert_no_secret("sweep", &out, &[a.clone(), b.clone()]);
                    assert!(out.ends_with('\n'), "末尾改行が無い: {out:?}");
                }
            }
        }
    }
}
