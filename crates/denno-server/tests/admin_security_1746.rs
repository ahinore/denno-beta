//! Task 1746: prefix cache 管理エンドポイント (`GET /v1/cache/stats` /
//! `DELETE /v1/cache`) の認証・メソッド制限・応答スキーマ・ヘッダ衛生・
//! 同時安全性の監査テスト。
//!
//! 監査で確認した契約 (実装は `src/lib.rs` の `cache_admin_router`):
//!
//! - 認証: `check_auth` をハンドラ先頭で呼ぶ。`api_key` 設定時は
//!   `x-api-key` と `Authorization: Bearer` のどちらでも通り、欠落 / 誤りは
//!   401 (Anthropic 形式の封筒 `{"type":"error","error":{...}}`)。
//! - メソッド: stats は GET のみ、flush は DELETE のみ。他のメソッドは
//!   ルート到達前に 405 (JSON 封筒、`error.code = "method_not_allowed"`)。
//!   405 は認証より手前で返るため、正しい鍵を付けても 405 のまま
//!   (副作用もデータ漏洩も無い)。
//! - スキーマ: stats は 8 キー、flush は 3 キーで固定。キーが増減したら
//!   気付けるよう完全一致で検査する。
//! - ヘッダ: 成功応答は `application/json; charset=utf-8` +
//!   `x-content-type-options: nosniff` + `cache-control: no-store`
//!   (管理統計と副作用のある操作を中間キャッシュに残さない)。
//! - 同時実行: 生成と管理呼び出しを並べてもデッドロックせず、応答は常に
//!   上記スキーマを満たす。
//!
//! カウンタはプロセス全体の累積 (Relaxed の原子) なので、このバイナリの
//! テストは `gate()` で直列化する (`cache_admin_926` / `cache_admin_edge_1119`
//! と同じ方針)。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// このバイナリのテストを直列化する (グローバルカウンタの読み書きのため)。
static COUNTER_GATE: Mutex<()> = Mutex::new(());

fn gate() -> MutexGuard<'static, ()> {
    COUNTER_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

const STATS: &str = "/v1/cache/stats";
const FLUSH: &str = "/v1/cache";

fn state_with_model(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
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

fn app_with(api_key: Option<&str>) -> Router {
    denno_server::router(state_with_model(api_key))
}

fn app() -> Router {
    app_with(None)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

fn req(method: &str, uri: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn req_with(method: &str, uri: &str, auth: Option<(&str, &str)>, body: Option<Value>) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some((name, value)) = auth {
        b = b.header(name, value);
    }
    match body {
        Some(v) => b
            .header("content-type", "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => b.body(Body::empty()).unwrap(),
    }
}

fn json_of(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or(Value::Null)
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

async fn get(app: &Router, uri: &str) -> (StatusCode, Value) {
    let (s, _, b) = send(app, req("GET", uri)).await;
    (s, json_of(&b))
}

async fn delete(app: &Router, uri: &str) -> (StatusCode, Value) {
    let (s, _, b) = send(app, req("DELETE", uri)).await;
    (s, json_of(&b))
}

async fn chat(app: &Router, max_tokens: u32) -> (StatusCode, Value) {
    let body = json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    let (s, _, b) = send(app, req_with("POST", "/v1/messages", None, Some(body))).await;
    (s, json_of(&b))
}

/// stats の応答キー (実装 `cache_stats_json` + ハンドラの 2 キー)。
const STATS_KEYS: &[&str] = &[
    "slots_used",
    "slots_capacity",
    "hits",
    "misses",
    "hit_rate",
    "total_reused_tokens",
    "kv_slots",
    "kv_slots_busy",
];

/// flush の応答キー (実装 `cache_flush`)。
const FLUSH_KEYS: &[&str] = &["flushed", "slots_used", "slots_capacity"];

fn assert_exact_keys(v: &Value, expected: &[&str], label: &str) {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("{label}: JSON オブジェクトでない: {v}"));
    let mut got: Vec<&str> = obj.keys().map(|s| s.as_str()).collect();
    let mut want: Vec<&str> = expected.to_vec();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want, "{label}: キー集合が変わった: {v}");
}

fn assert_stats_schema(v: &Value, label: &str) {
    assert_exact_keys(v, STATS_KEYS, label);
    for key in [
        "slots_used",
        "slots_capacity",
        "hits",
        "misses",
        "total_reused_tokens",
        "kv_slots",
        "kv_slots_busy",
    ] {
        assert!(
            v[key].as_u64().is_some(),
            "{label}: {key} が非負整数でない: {v}"
        );
    }
    let rate = v["hit_rate"]
        .as_f64()
        .unwrap_or_else(|| panic!("{label}: hit_rate が数値でない: {v}"));
    assert!(rate.is_finite(), "{label}: hit_rate が非有限: {rate}");
    assert!(
        (0.0..=1.0).contains(&rate),
        "{label}: hit_rate が範囲外: {rate}"
    );
    assert!(
        v["slots_capacity"].as_u64().unwrap() > 0,
        "{label}: slots_capacity が 0 (LRU 予算が消えた): {v}"
    );
    assert!(
        v["kv_slots_busy"].as_u64().unwrap() <= v["kv_slots"].as_u64().unwrap(),
        "{label}: kv_slots_busy が kv_slots を超えた: {v}"
    );
}

fn assert_flush_schema(v: &Value, label: &str) {
    assert_exact_keys(v, FLUSH_KEYS, label);
    for key in FLUSH_KEYS {
        assert!(
            v[*key].as_u64().is_some(),
            "{label}: {key} が非負整数でない: {v}"
        );
    }
}

/// 成功応答のヘッダ衛生 (charset / nosniff / no-store)。
fn assert_admin_success_headers(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "content-type").as_deref(),
        Some("application/json; charset=utf-8"),
        "{label}: content-type"
    );
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: x-content-type-options"
    );
    assert_eq!(
        hdr(headers, "cache-control").as_deref(),
        Some("no-store"),
        "{label}: 管理応答が中間キャッシュ可能になっている"
    );
}

// ---------------------------------------------------------------------------
// 認証
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_is_enforced_on_both_admin_routes() {
    let _g = gate();
    let app = app_with(Some("secret-1746"));

    // 鍵なし: 両方 401。封筒は Anthropic 形式で、鍵の値は載らない。
    for (label, method, uri) in [
        ("GET stats", "GET", STATS),
        ("DELETE flush", "DELETE", FLUSH),
    ] {
        let (status, headers, body) = send(&app, req(method, uri)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{label}: 鍵なしが通った");
        let v = json_of(&body);
        assert_eq!(v["type"], "error", "{label}: 封筒の外枠: {v}");
        assert_eq!(
            v["error"]["type"], "authentication_error",
            "{label}: error.type: {v}"
        );
        assert!(
            v["error"]["message"].is_string(),
            "{label}: error.message が無い: {v}"
        );
        assert_eq!(
            hdr(&headers, "x-content-type-options").as_deref(),
            Some("nosniff"),
            "{label}: 401 に nosniff が無い"
        );
        assert!(
            !String::from_utf8_lossy(&body).contains("secret-1746"),
            "{label}: 401 本文に鍵が漏れた"
        );
    }

    // 誤った鍵: 両方 401。
    for (label, method, uri, header, value) in [
        ("GET stats (x-api-key)", "GET", STATS, "x-api-key", "wrong"),
        (
            "DELETE flush (Bearer)",
            "DELETE",
            FLUSH,
            "authorization",
            "Bearer wrong",
        ),
    ] {
        let (status, _, body) = send(&app, req_with(method, uri, Some((header, value)), None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{label}: {body:?}");
    }

    // 正しい鍵: 2 ヘッダ x 両エンドポイントで 200。
    for key_header in ["x-api-key", "authorization"] {
        let value = if key_header == "x-api-key" {
            "secret-1746".to_string()
        } else {
            "Bearer secret-1746".to_string()
        };
        let (status, headers, body) = send(
            &app,
            req_with("GET", STATS, Some((key_header, &value)), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{key_header} GET stats: {body:?}");
        assert_stats_schema(&json_of(&body), &format!("{key_header} GET stats"));
        assert_admin_success_headers(&headers, &format!("{key_header} GET stats"));

        let (status, headers, body) = send(
            &app,
            req_with("DELETE", FLUSH, Some((key_header, &value)), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{key_header} DELETE flush: {body:?}");
        assert_flush_schema(&json_of(&body), &format!("{key_header} DELETE flush"));
        assert_admin_success_headers(&headers, &format!("{key_header} DELETE flush"));
    }
}

// ---------------------------------------------------------------------------
// メソッド制限
// ---------------------------------------------------------------------------

#[tokio::test]
async fn method_restrictions_are_enforced_before_auth() {
    let _g = gate();
    let app = app_with(Some("secret-1746"));

    // (メソッド, パス) の不正な組は 405。鍵の有無に関わらず 405 で、
    // 405 は副作用を起こさない (flush が走らない)。
    let cases = [
        ("GET", FLUSH),
        ("POST", STATS),
        ("PUT", STATS),
        ("PATCH", STATS),
        ("DELETE", STATS),
        ("POST", FLUSH),
        ("PUT", FLUSH),
    ];
    for (method, uri) in cases {
        for auth in [None, Some(("x-api-key", "secret-1746"))] {
            let (status, headers, body) =
                send(&app, req_with(method, uri, auth, None)).await;
            let label = format!("{method} {uri} (auth = {})", auth.is_some());
            assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{label}: {body:?}");
            let v = json_of(&body);
            assert_eq!(
                v["error"]["code"], "method_not_allowed",
                "{label}: 405 の封筒が変わった: {v}"
            );
            assert_eq!(
                v["error"]["type"], "invalid_request_error",
                "{label}: {v}"
            );
            assert_eq!(
                hdr(&headers, "x-content-type-options").as_deref(),
                Some("nosniff"),
                "{label}: 405 に nosniff が無い"
            );
        }
    }
}

/// HEAD は axum が GET ルートへ自動で割り当てる。本文は空だが、認証は
/// GET と同じく効く (鍵なし HEAD が 200 で統計を漏らさない)。
#[tokio::test]
async fn head_on_stats_keeps_auth_and_empty_body() {
    let _g = gate();
    let app = app_with(Some("secret-1746"));

    let (status, _, body) = send(&app, req("HEAD", STATS)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "鍵なし HEAD が通った");
    assert!(body.is_empty(), "HEAD に本文が付いた: {body:?}");

    let (status, headers, body) = send(
        &app,
        req_with("HEAD", STATS, Some(("x-api-key", "secret-1746")), None),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "HEAD が 200 でない");
    assert!(body.is_empty(), "HEAD に本文が付いた");
    assert_eq!(
        hdr(&headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "HEAD に nosniff が無い"
    );
}

// ---------------------------------------------------------------------------
// 応答スキーマの安定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stats_schema_is_stable_across_states() {
    let _g = gate();
    let app = app();

    // 空のキャッシュ。
    let (status, v) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_stats_schema(&v, "empty");
    assert_eq!(v["slots_used"], 0, "{v}");

    // prefix エントリを 1 本積む (同じ会話 2 回 = miss の後 hit)。
    for _ in 0..2 {
        let (status, body) = chat(&app, 8).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (status, v) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_stats_schema(&v, "warm");
    assert!(v["slots_used"].as_u64().unwrap() >= 1, "{v}");

    // flush 後もスキーマは同じで、slots_used だけ 0 に戻る。
    let (status, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "flush");
    let (status, v) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_stats_schema(&v, "flushed");
    assert_eq!(v["slots_used"], 0, "{v}");
}

#[tokio::test]
async fn flush_reports_before_after_consistently() {
    let _g = gate();
    let app = app();

    // 2 会話ぶん積む (それぞれ別 content にして 2 エントリにする)。
    for text in ["alpha", "beta"] {
        let body = json!({
            "model": "denno-test",
            "system": "You are a test.",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 4,
            "temperature": 0.0,
        });
        let (s, _, b) = send(&app, req_with("POST", "/v1/messages", None, Some(body))).await;
        assert_eq!(s, StatusCode::OK, "chat: {}", String::from_utf8_lossy(&b));
    }
    let (_, before) = get(&app, STATS).await;
    let before_used = before["slots_used"].as_u64().unwrap();

    let (status, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "flush");
    assert_eq!(f["slots_used"], 0, "{f}");
    assert_eq!(
        f["flushed"].as_u64().unwrap(),
        before_used,
        "flushed が直前の slots_used と一致しない: before = {before}, flush = {f}"
    );
    assert_eq!(
        f["slots_capacity"], before["slots_capacity"],
        "flush が予算を元に戻していない: {f}"
    );

    // 2 回目は何も捨てない (冪等)。
    let (status, f2) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f2}");
    assert_eq!(f2["flushed"], 0, "{f2}");
}

// ---------------------------------------------------------------------------
// ヘッダ衛生
// ---------------------------------------------------------------------------

#[tokio::test]
async fn admin_responses_are_not_cacheable() {
    let _g = gate();
    let app = app();

    let (status, headers, body) = send(&app, req("GET", STATS)).await;
    assert_eq!(status, StatusCode::OK);
    assert_admin_success_headers(&headers, "GET stats");
    assert!(!body.is_empty());

    let (status, headers, body) = send(&app, req("DELETE", FLUSH)).await;
    assert_eq!(status, StatusCode::OK);
    assert_admin_success_headers(&headers, "DELETE flush");
    assert!(!body.is_empty());

    // 401 は charset を足さない (エラー封筒の content-type は完全一致契約)。
    let auth_app = app_with(Some("secret-1746"));
    let (status, headers, _) = send(&auth_app, req("GET", STATS)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        hdr(&headers, "content-type").as_deref(),
        Some("application/json"),
        "401 の content-type"
    );
    assert_eq!(
        hdr(&headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "401 の nosniff"
    );
}

// ---------------------------------------------------------------------------
// 同時実行
// ---------------------------------------------------------------------------

/// 生成と管理呼び出しを並べても、デッドロックせず応答スキーマが崩れない。
/// 完了後の flush でエントリが 0 に戻り、累積カウンタは単調のまま。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_admin_calls_stay_consistent() {
    let _g = gate();
    let app = app();

    // 先に prefix cache を温める。
    for _ in 0..2 {
        let (status, body) = chat(&app, 4).await;
        assert_eq!(status, StatusCode::OK, "warmup: {body}");
    }
    let (_, base) = get(&app, STATS).await;
    let base_hits = base["hits"].as_u64().unwrap();
    let base_misses = base["misses"].as_u64().unwrap();

    let admin_calls = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();

    // 管理タスク: stats と flush を交互に叩く。
    for _ in 0..4 {
        let a = app.clone();
        let n = admin_calls.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..20 {
                let (status, stats) = get(&a, STATS).await;
                assert_eq!(status, StatusCode::OK, "stats: {stats}");
                assert_stats_schema(&stats, "concurrent stats");
                let (status, f) = delete(&a, FLUSH).await;
                assert_eq!(status, StatusCode::OK, "flush: {f}");
                assert_flush_schema(&f, "concurrent flush");
                n.fetch_add(1, Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
        }));
    }

    // 生成タスク: 管理呼び出しと重なるように短い生成を流す。
    for _ in 0..2 {
        let a = app.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..3 {
                let (status, body) = chat(&a, 4).await;
                assert_eq!(status, StatusCode::OK, "chat: {body}");
            }
        }));
    }

    let all = async {
        for t in tasks {
            t.await.expect("タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("管理呼び出しと生成が 120 秒以内に終わらない (デッドロック)");

    assert_eq!(
        admin_calls.load(Ordering::Relaxed),
        80,
        "管理呼び出しの回数が足りない"
    );

    // 事後: flush して 0 件、カウンタは単調 (減らない)。
    let (status, _) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK);
    let (status, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after concurrent");
    assert_eq!(after["slots_used"], 0, "{after}");
    assert!(after["hits"].as_u64().unwrap() >= base_hits, "{after}");
    assert!(after["misses"].as_u64().unwrap() >= base_misses, "{after}");

    // 実装のカウンタ読み出しと一致する (別経路の値が混ざっていない)。
    let (hits, misses, _reused) = denno_server::prefix_cache_counters();
    assert_eq!(after["hits"].as_u64().unwrap(), hits, "{after}");
    assert_eq!(after["misses"].as_u64().unwrap(), misses, "{after}");
}
