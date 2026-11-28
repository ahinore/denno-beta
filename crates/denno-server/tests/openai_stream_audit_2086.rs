//! task 2086: OpenAI `/v1/chat/completions` の SSE フレーミング / usage トレーラ /
//! `data: [DONE]` 終端 / 早期切断の監査テスト。
//!
//! 監査で確認した (仕様どおりで修正不要だった) 点:
//!
//! - 全 chunk は `data: ` 1 行だけのフレームで、単体で妥当な UTF-8 JSON。
//! - `id` (`chatcmpl-` + hex) / `object` (`chat.completion.chunk`) / `model` /
//!   `created` はストリーム内の全 chunk (usage chunk を含む) で同一。
//! - `choices[0].index` は常に 0。`finish_reason` は最終の choices 付き chunk
//!   だけ非 null で、それ以外は null。usage chunk は `choices: []`。
//! - `stream_options.include_usage = true` のとき、usage chunk は
//!   `data: [DONE]` の直前 1 個だけ。他の chunk は `"usage": null`。
//! - `[DONE]` はストリーム末尾に 1 回だけ。
//! - 生成中のクライアント切断は in_flight を 0 に戻し、後続リクエストを
//!   塞がない (エンジンスロットの解放)。
//!
//! 方式は既存の統合テスト (tests/openai_stream_usage_1501.rs /
//! tests/client_disconnect.rs) と同じ。ダミーモデルで HTTP ワイヤを見る。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout, Instant};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 512;

/// 決定的ダミーモデル (peak = 直前トークン + 1、EOS の位置だけ避ける)。
struct SeqModel;

impl Model for SeqModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let peak = (last + 1) % DUMMY_VOCAB;
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

/// EOS を出さず forward ごとに sleep するモデル (切断しない限り終わらない生成)。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(self.delay);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

fn state_with(model: Box<dyn Model>) -> Arc<AppState> {
    let engine = Engine::from_parts(model, dummy_tokenizer().unwrap(), "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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

fn test_app() -> Router {
    denno_server::router(state_with(Box::new(SeqModel)))
}

struct Resp {
    status: StatusCode,
    ctype: String,
    text: String,
}

async fn call(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    // ワイヤ上のバイト列がそのまま妥当な UTF-8 であること (フレーム単位の検査の前提)
    let text = String::from_utf8(bytes.to_vec()).expect("SSE 応答が妥当な UTF-8 ではない");
    Resp {
        status,
        ctype,
        text,
    }
}

/// SSE の data ペイロードを到着順に返す。
///
/// 各フレームは空行 (`\n\n`) 区切りで、keep-alive のコメント行 (`: ping`) 以外は
/// `data: ` で始まる 1 行だけを持つことを検査する (フレーミング監査)。
fn sse_data_frames(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        let frame = frame.trim_end_matches('\n');
        if frame.is_empty() {
            continue;
        }
        if frame.starts_with(':') {
            // keep-alive コメント (`: ping`)。data フレームではない。
            continue;
        }
        let mut data: Option<&str> = None;
        for line in frame.lines() {
            assert!(
                !line.starts_with("event:"),
                "OpenAI SSE に event: 行が混ざっている: {frame:?}"
            );
            match line.strip_prefix("data: ") {
                Some(d) => {
                    assert!(data.is_none(), "1 フレームに data 行が複数ある: {frame:?}");
                    data = Some(d);
                }
                None => panic!("data: で始まらない SSE 行: {line:?}"),
            }
        }
        out.push(data.expect("data 行の無いフレーム").to_string());
    }
    out
}

fn chat_body(stream: bool, include_usage: Option<bool>) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(u) = include_usage {
        body["stream_options"] = json!({"include_usage": u});
    }
    body
}

/// 1 chunk の共通フィールド (id / object / model / created) を検証する。
fn assert_common_fields(v: &Value, first: &Value) {
    let id = v["id"].as_str().unwrap_or_else(|| panic!("id が無い: {v}"));
    assert!(
        id.starts_with("chatcmpl-") && id.len() > "chatcmpl-".len(),
        "id の形が想定外: {id:?}"
    );
    assert_eq!(v["object"], "chat.completion.chunk", "object が違う: {v}");
    assert_eq!(v["model"], "denno-test", "model が違う: {v}");
    assert!(v["created"].as_u64().is_some(), "created が整数でない: {v}");
    assert_eq!(v["id"], first["id"], "chunk 間で id が揺れている: {v}");
    assert_eq!(
        v["created"], first["created"],
        "chunk 間で created が揺れている: {v}"
    );
    assert_eq!(
        v["model"], first["model"],
        "chunk 間で model が揺れている: {v}"
    );
}

/// delta chunk の choices 形状: index 0 の 1 要素だけ。
fn assert_single_choice(v: &Value) -> &Value {
    let choices = v["choices"]
        .as_array()
        .unwrap_or_else(|| panic!("choices が配列でない: {v}"));
    assert_eq!(choices.len(), 1, "choices の要素数が 1 でない: {v}");
    assert_eq!(choices[0]["index"], 0, "choices[0].index が 0 でない: {v}");
    &choices[0]
}

// ---------------------------------------------------------------------------
// 1. フレーム形状 / 共通フィールド / finish_reason の位置 / [DONE]
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_stream_frames_are_well_formed_and_terminated() {
    let app = test_app();
    let nonstream = call(&app, "/v1/chat/completions", &chat_body(false, None)).await;
    assert_eq!(nonstream.status, StatusCode::OK, "{}", nonstream.text);
    let base: Value = serde_json::from_str(&nonstream.text).unwrap();
    let base_content = base["choices"][0]["message"]["content"]
        .as_str()
        .expect("非ストリームに content が無い")
        .to_string();
    assert!(!base_content.is_empty(), "非ストリームの content が空");

    let r = call(&app, "/v1/chat/completions", &chat_body(true, None)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type が SSE でない: {}",
        r.ctype
    );
    assert!(
        r.text.trim_end().ends_with("data: [DONE]"),
        "終端が data: [DONE] でない:\n{}",
        r.text
    );
    let frames = sse_data_frames(&r.text);
    assert!(
        frames.last().map(String::as_str) == Some("[DONE]"),
        "最後のフレームが [DONE] でない: {frames:?}"
    );
    assert_eq!(
        frames.iter().filter(|f| *f == "[DONE]").count(),
        1,
        "[DONE] が 1 回でない: {frames:?}"
    );

    // [DONE] 以外はすべて JSON。
    let chunks: Vec<Value> = frames[..frames.len() - 1]
        .iter()
        .map(|f| {
            serde_json::from_str(f)
                .unwrap_or_else(|e| panic!("data フレームが JSON でない ({e}): {f:?}"))
        })
        .collect();
    assert!(chunks.len() >= 2, "chunk が少なすぎる: {chunks:?}");

    let first = &chunks[0];
    assert_eq!(
        first["choices"][0]["delta"]["role"], "assistant",
        "先頭 chunk の role が assistant でない: {first}"
    );
    assert_eq!(
        first["choices"][0]["delta"]["content"], "",
        "先頭 chunk の content が空文字でない: {first}"
    );

    let mut content = String::new();
    let mut finish_count = 0usize;
    for (i, c) in chunks.iter().enumerate() {
        assert_common_fields(c, first);
        assert!(
            c.get("usage").is_none(),
            "include_usage 無しなのに usage キーがある: {c}"
        );
        let choice = assert_single_choice(c);
        let fr = &choice["finish_reason"];
        assert!(
            fr.is_null() || fr.is_string(),
            "finish_reason の型が変: {c}"
        );
        if let Some(t) = choice["delta"]["content"].as_str() {
            content.push_str(t);
        }
        if fr.is_string() {
            finish_count += 1;
            assert_eq!(
                i,
                chunks.len() - 1,
                "finish_reason が最終 chunk 以外にある: {c}"
            );
            assert_eq!(
                choice["delta"],
                json!({}),
                "最終 chunk の delta が空でない: {c}"
            );
            assert!(
                ["stop", "length", "tool_calls"].contains(&fr.as_str().unwrap()),
                "finish_reason が想定外: {c}"
            );
        }
    }
    assert_eq!(
        finish_count, 1,
        "finish_reason 非 null が 1 個でない: {chunks:?}"
    );
    assert_eq!(
        content, base_content,
        "stream と non-stream の content が違う"
    );
}

// ---------------------------------------------------------------------------
// 2. stream_options.include_usage の usage トレーラ順序
// ---------------------------------------------------------------------------

#[tokio::test]
async fn usage_trailer_is_last_before_done() {
    let app = test_app();
    let r = call(&app, "/v1/chat/completions", &chat_body(true, Some(true))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);

    let frames = sse_data_frames(&r.text);
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "最後のフレームが [DONE] でない: {frames:?}"
    );
    let chunks: Vec<Value> = frames[..frames.len() - 1]
        .iter()
        .map(|f| serde_json::from_str(f).expect("data フレームが JSON でない"))
        .collect();
    assert!(chunks.len() >= 3, "chunk が少なすぎる: {chunks:?}");

    let first = &chunks[0];
    let usage_chunks: Vec<&Value> = chunks.iter().filter(|c| c["usage"].is_object()).collect();
    assert_eq!(
        usage_chunks.len(),
        1,
        "usage chunk が 1 個でない: {chunks:?}"
    );
    let usage_chunk = usage_chunks[0];
    assert_eq!(
        chunks.last().unwrap(),
        usage_chunk,
        "usage chunk が末尾でない: {chunks:?}"
    );
    assert_eq!(
        usage_chunk["choices"],
        json!([]),
        "usage chunk の choices が空配列でない: {usage_chunk}"
    );
    assert_common_fields(usage_chunk, first);

    let u = &usage_chunk["usage"];
    let p = u["prompt_tokens"]
        .as_u64()
        .expect("prompt_tokens が整数でない");
    let c = u["completion_tokens"]
        .as_u64()
        .expect("completion_tokens が整数でない");
    let t = u["total_tokens"]
        .as_u64()
        .expect("total_tokens が整数でない");
    assert!(p > 0 && c > 0, "usage が 0: {u}");
    assert_eq!(t, p + c, "total_tokens != prompt + completion: {u}");

    // usage chunk 以外は明示 null slot。
    for ch in &chunks[..chunks.len() - 1] {
        assert_eq!(
            ch.get("usage"),
            Some(&Value::Null),
            "非 usage chunk の usage が明示 null でない: {ch}"
        );
    }
    // finish_reason は usage chunk の直前 (最後の choices 付き chunk)。
    let last_choice = chunks[..chunks.len() - 1]
        .iter()
        .rev()
        .find(|ch| {
            !ch["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(true)
        })
        .expect("choices 付き chunk が無い");
    assert!(
        last_choice["choices"][0]["finish_reason"].is_string(),
        "usage 直前の chunk に finish_reason が無い: {last_choice}"
    );

    // stream: false では stream_options を無視し、usage はボディに 1 個。
    let ns = call(&app, "/v1/chat/completions", &chat_body(false, Some(true))).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text);
    let body: Value = serde_json::from_str(&ns.text).unwrap();
    assert_eq!(body["object"], "chat.completion", "object が違う: {body}");
    let nu = &body["usage"];
    assert_eq!(
        nu["total_tokens"].as_u64(),
        Some(nu["prompt_tokens"].as_u64().unwrap() + nu["completion_tokens"].as_u64().unwrap()),
        "非ストリーム usage が自己整合でない: {nu}"
    );
}

// ---------------------------------------------------------------------------
// 3. 早期切断 (生成中 / 先頭 chunk 後) がスロットを解放する
// ---------------------------------------------------------------------------

async fn serve(state: Arc<AppState>) -> std::net::SocketAddr {
    let app: Router = denno_server::router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

fn request_json(max_tokens: usize, stream: bool) -> String {
    json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}]
    })
    .to_string()
}

async fn post_raw(addr: std::net::SocketAddr, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    s
}

async fn read_until(stream: &mut TcpStream, buf: &mut String, marker: &str, secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut tmp = [0u8; 4096];
    while !buf.contains(marker) {
        let remain = deadline.saturating_duration_since(Instant::now());
        if remain.is_zero() {
            return false;
        }
        match timeout(remain, stream.read(&mut tmp)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => return false,
            Ok(Ok(n)) => buf.push_str(&String::from_utf8_lossy(&tmp[..n])),
        }
    }
    true
}

async fn wait_in_flight(state: &AppState, want: usize, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == want {
            return;
        }
        sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "in_flight が {want} にならない ({secs}s 経過・現在 {})",
        state.scheduler.in_flight()
    );
}

/// 後続リクエスト (非ストリーム) が完走し、OpenAI の非ストリーム JSON を返すこと。
async fn assert_followup_ok(addr: std::net::SocketAddr) {
    let mut s = post_raw(addr, &request_json(8, false)).await;
    let mut buf = Vec::new();
    timeout(Duration::from_secs(20), s.read_to_end(&mut buf))
        .await
        .expect("後続リクエストが完了しない")
        .unwrap();
    let raw = String::from_utf8(buf).expect("後続応答が UTF-8 でない");
    assert!(
        raw.starts_with("HTTP/1.1 200"),
        "後続リクエストが 200 でない: {}",
        raw.lines().next().unwrap_or("")
    );
    let body = raw
        .split("\r\n\r\n")
        .nth(1)
        .expect("HTTP ヘッダとボディの区切りが無い");
    let v: Value = serde_json::from_str(body).expect("後続応答ボディが JSON でない");
    assert_eq!(
        v["object"], "chat.completion",
        "後続応答の object が違う: {v}"
    );
    assert!(
        !v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .is_empty(),
        "後続応答の content が空: {v}"
    );
}

/// 生成中 (delta が流れた後) の切断で in_flight が戻り、後続が通る。
#[tokio::test]
async fn early_disconnect_mid_stream_releases_slot() {
    let state = state_with(Box::new(SlowNoEosModel {
        delay: Duration::from_millis(60),
        ctx: 256,
    }));
    let addr = serve(state.clone()).await;

    let mut stream = post_raw(addr, &request_json(400, true)).await;
    let mut buf = String::new();
    assert!(
        read_until(&mut stream, &mut buf, "\"delta\":{\"content\":\"", 10).await,
        "content delta が届かない: {buf}"
    );
    // 先頭 chunk は scheduler が pull する前に HTTP 層が書くことがある
    // (その瞬間は pending=1 / in_flight=0)。即時 assert は競合するため、
    // 期限付きポーリングで in_flight=1 を待ってから切断する。
    wait_in_flight(&state, 1, 5).await;
    drop(stream); // クライアント切断

    wait_in_flight(&state, 0, 5).await;
    assert_followup_ok(addr).await;
    assert_eq!(state.scheduler.in_flight(), 0);
}

/// 先頭 chunk (role) 直後・最初の delta 前の切断でもスロットが解放される。
#[tokio::test]
async fn early_disconnect_after_first_chunk_releases_slot() {
    let state = state_with(Box::new(SlowNoEosModel {
        delay: Duration::from_millis(60),
        ctx: 256,
    }));
    let addr = serve(state.clone()).await;

    let mut stream = post_raw(addr, &request_json(400, true)).await;
    let mut buf = String::new();
    assert!(
        read_until(&mut stream, &mut buf, "\"role\":\"assistant\"", 10).await,
        "先頭 chunk が届かない: {buf}"
    );
    // 先頭 chunk (role) も scheduler の pull 前に書かれ得る。即時 assert は
    // 競合するため、期限付きポーリングで in_flight=1 を待ってから切断する。
    wait_in_flight(&state, 1, 5).await;
    drop(stream);

    wait_in_flight(&state, 0, 5).await;
    assert_followup_ok(addr).await;
}
