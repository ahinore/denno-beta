//! Task 3186: エンジン Mutex が poisoned でもリクエスト経路が死なないこと。
//!
//! リクエスト経路でエンジンの `Mutex` を取るのは次の 2 箇所だけ:
//!
//! - 管理ハンドラ `GET /v1/cache/stats` / `DELETE /v1/cache`
//!   (`spawn_blocking` の中)
//! - スケジューラのワーカースレッド (1 ステップごと)
//!
//! 旧実装はどちらも `engine.lock().unwrap()` だった。エンジン操作中に
//! 1 回でも panic が起きると Mutex は poisoned になり、以降の取得が
//! **全部** panic する:
//!
//! - ハンドラ: 管理 API が恒久的に 500
//! - ワーカー: スレッドが死に、キューが流れなくなる (全リクエストが
//!   最終的にキュー詰まりの 503 で失敗し、プロセスを再起動するまで回復しない)
//!
//! ここではエンジン Mutex を実際に poison してから各経路を叩き、配信が
//! 続くことを固定する。poison は「エンジンを使うスレッドが panic した」
//! 状況の再現で、モデルにも数値経路にも触らない。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// エンジン Mutex を poison する (中で 1 回 panic させる)。
///
/// panic は `join()` で受け取り、テストプロセスへは伝播させない。
fn poison(engine: &Arc<Mutex<Engine>>) {
    let e = engine.clone();
    let r = std::thread::spawn(move || {
        let g = e.lock().unwrap();
        // 何も壊さずに panic する (エンジンの状態は読むだけ)。
        let _ = g.name.clone();
        panic!("poison on purpose (task 3186)");
    })
    .join();
    assert!(r.is_err(), "意図した panic が起きていない");
    assert!(engine.is_poisoned(), "Mutex が poisoned になっていない");
}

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

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, bytes.to_vec())
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn delete(uri: &str) -> Request<Body> {
    Request::builder()
        .method("DELETE")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn chat() -> Request<Body> {
    let body = json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "poison-3186"}],
        "max_tokens": 4,
        "temperature": 0.0,
    });
    Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn json_of(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or(Value::Null)
}

/// 管理ハンドラ: poison 後も stats が 200 で読める。
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cache_stats_survives_poisoned_engine_lock() {
    let st = state();
    poison(&st.engine);
    let app = denno_server::router(st);

    let (status, bytes) = send(&app, get("/v1/cache/stats")).await;
    let v = json_of(&bytes);
    assert_eq!(status, StatusCode::OK, "body = {v}");
    assert!(v.get("slots_used").is_some(), "body = {v}");
    assert!(v.get("hit_rate").is_some(), "body = {v}");
}

/// 管理ハンドラ: poison 後も flush が 200 で通り、予算が元の値に戻る。
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cache_flush_survives_poisoned_engine_lock() {
    let st = state();
    poison(&st.engine);
    let app = denno_server::router(st);

    let (status, bytes) = send(&app, delete("/v1/cache")).await;
    let v = json_of(&bytes);
    assert_eq!(status, StatusCode::OK, "body = {v}");
    assert!(v.get("flushed").is_some(), "body = {v}");
    assert!(v.get("slots_capacity").is_some(), "body = {v}");

    // 2 回目も通る (poisoned のままでも回復経路が繰り返し使える)。
    let (status, bytes) = send(&app, delete("/v1/cache")).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "body = {}",
        String::from_utf8_lossy(&bytes)
    );
}

/// スケジューラ: poison 後もワーカーが生きていて生成が完了する。
///
/// 旧実装ではワーカースレッドが `lock().unwrap()` で panic して死に、
/// このリクエストは応答が返らない (テストはタイムアウトで落ちる)。
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scheduler_keeps_serving_after_engine_lock_poison() {
    let st = state();
    poison(&st.engine);
    let app = denno_server::router(st);

    let (status, bytes) = tokio::time::timeout(Duration::from_secs(60), send(&app, chat()))
        .await
        .expect("poison 後にワーカーが応答しない (スレッドが死んだ)");
    assert_eq!(
        status,
        StatusCode::OK,
        "body = {}",
        String::from_utf8_lossy(&bytes)
    );
    let v = json_of(&bytes);
    assert!(v.get("content").is_some(), "body = {v}");

    // 2 本目も通る = ワーカーが 1 本目で死んでいない。
    let (status, bytes) = tokio::time::timeout(Duration::from_secs(60), send(&app, chat()))
        .await
        .expect("2 本目のリクエストが返らない");
    assert_eq!(
        status,
        StatusCode::OK,
        "body = {}",
        String::from_utf8_lossy(&bytes)
    );
}
