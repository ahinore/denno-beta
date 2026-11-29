//! task 3294: `/v1/chat/completions` SSE フレーミングのワイヤ監査。
//!
//! 監査対象 (すべて仕様どおりで修正不要だった):
//!
//! - ストリームはバイト列として `data: [DONE]\n\n` で終わり、その後ろに
//!   一切のバイト (改行・コメント・usage chunk・ゴミ) が続かない。
//! - `[DONE]` はストリーム内に 1 回だけ。`data: [DONE]` の後に行が続かない。
//! - 各 `data:` 行のペイロードは ( `[DONE]` を除き) 単体で妥当な JSON で、
//!   空ペイロードの data 行は無い。
//! - 各 chunk の `id` / `created` / `model` は空でない (`id` は `chatcmpl-` 接頭辞)。
//! - `event:` / `id:` / `retry:` 行は出さない (OpenAI クライアントが
//!   再接続ヒントとして解釈し得るため)。keep-alive はコメント行 `: ping` のみ。
//! - `choices: []` (empty-choices) chunk は `stream_options.include_usage` の
//!   usage トレーラ 1 個だけで、`[DONE]` の直前にある。
//!
//! 方式は tests/openai_stream_audit_2086.rs と同じダミーモデル + HTTP ワイヤ。
//! バイト厳密性は Router 直呼び (body バイト列) と実 TCP の両方で確認する。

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
use tokio::net::TcpListener;
use tokio::time::timeout;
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

fn state() -> Arc<AppState> {
    let engine = Engine::from_parts(
        Box::new(SeqModel),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    );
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
    denno_server::router(state())
}

fn chat_body(include_usage: Option<bool>) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": true,
    });
    if let Some(u) = include_usage {
        body["stream_options"] = json!({"include_usage": u});
    }
    body
}

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> String {
        String::from_utf8(self.bytes.clone()).expect("SSE 応答が妥当な UTF-8 ではない")
    }
}

async fn call(app: &Router, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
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
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Resp {
        status,
        ctype,
        bytes,
    }
}

/// 生の SSE フレームを (コメント行を除いて) `data:` ペイロード列として返す。
///
/// フレーム区切りは空行。keep-alive コメント (`: ping`) だけは許容し、
/// `event:` / `id:` / `retry:` 行や空の `data:` 行は監査違反として落とす。
fn data_frames(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        let frame = frame.trim_end_matches('\n');
        if frame.is_empty() {
            continue;
        }
        if frame.starts_with(':') {
            assert_eq!(
                frame, ": ping",
                "keep-alive 以外のコメント行がある: {frame:?}"
            );
            continue;
        }
        let mut data: Option<&str> = None;
        for line in frame.lines() {
            assert!(
                !line.starts_with("event:"),
                "OpenAI SSE に event: 行が混ざっている: {frame:?}"
            );
            assert!(
                !line.starts_with("retry:"),
                "OpenAI SSE に retry: 行が混ざっている: {frame:?}"
            );
            assert!(
                !line.starts_with("id:"),
                "OpenAI SSE に id: 行が混ざっている: {frame:?}"
            );
            let d = line
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("data: で始まらない SSE 行: {line:?}"));
            assert!(!d.is_empty(), "空ペイロードの data 行がある: {frame:?}");
            assert!(data.is_none(), "1 フレームに data 行が複数ある: {frame:?}");
            data = Some(d);
        }
        out.push(data.expect("data 行の無いフレーム").to_string());
    }
    out
}

/// `[DONE]` より前の chunk を JSON として取り出す。
fn chunks_before_done(frames: &[String]) -> Vec<Value> {
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "最後のフレームが [DONE] でない: {frames:?}"
    );
    assert_eq!(
        frames.iter().filter(|f| *f == "[DONE]").count(),
        1,
        "[DONE] が 1 回でない: {frames:?}"
    );
    frames[..frames.len() - 1]
        .iter()
        .map(|f| {
            serde_json::from_str(f)
                .unwrap_or_else(|e| panic!("data フレームが JSON でない ({e}): {f:?}"))
        })
        .collect()
}

/// chunk の id / created / model が空でなく、ストリーム内で一貫していること。
fn assert_identity(v: &Value, first: &Value) {
    let id = v["id"]
        .as_str()
        .unwrap_or_else(|| panic!("id が文字列でない: {v}"));
    assert!(!id.is_empty(), "id が空: {v}");
    assert!(
        id.starts_with("chatcmpl-") && id.len() > "chatcmpl-".len(),
        "id の形が想定外: {id:?}"
    );
    let model = v["model"]
        .as_str()
        .unwrap_or_else(|| panic!("model が文字列でない: {v}"));
    assert!(!model.is_empty(), "model が空: {v}");
    let created = v["created"]
        .as_u64()
        .unwrap_or_else(|| panic!("created が整数でない: {v}"));
    assert!(created > 0, "created が 0: {v}");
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

// ---------------------------------------------------------------------------
// 1. 終端はバイト列として厳密に `data: [DONE]\n\n`
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_ends_with_exact_done_marker_bytes() {
    let app = test_app();
    let r = call(&app, &chat_body(None)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type が SSE でない: {}",
        r.ctype
    );

    const DONE: &[u8] = b"data: [DONE]\n\n";
    assert!(
        r.bytes.ends_with(DONE),
        "終端が厳密に `data: [DONE]\\n\\n` でない。末尾バイト: {:?}",
        String::from_utf8_lossy(&r.bytes[r.bytes.len().saturating_sub(64)..])
    );
    // [DONE] の出現はちょうど 1 回で、その後に 1 バイトも続かない。
    let occurrences = r.bytes.windows(DONE.len()).filter(|w| *w == DONE).count();
    assert_eq!(occurrences, 1, "[DONE] マーカーが 1 回でない");
    assert_eq!(
        r.bytes.len() - DONE.len(),
        r.bytes
            .windows(DONE.len())
            .rposition(|w| w == DONE)
            .expect("[DONE] が無い"),
        "[DONE] の後ろに余分なバイトがある"
    );
}

// ---------------------------------------------------------------------------
// 2. 全 data 行が妥当な JSON / 必須フィールド非空 / 末尾ゴミ無し
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_data_line_is_valid_json_with_nonempty_fields() {
    let app = test_app();
    for include_usage in [None, Some(false), Some(true)] {
        let r = call(&app, &chat_body(include_usage)).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.text());
        let text = r.text();
        let frames = data_frames(&text);
        let chunks = chunks_before_done(&frames);
        assert!(!chunks.is_empty(), "chunk が無い (usage={include_usage:?})");

        let first = &chunks[0];
        for c in &chunks {
            assert_identity(c, first);
            assert_eq!(c["object"], "chat.completion.chunk", "object が違う: {c}");
            assert!(c["choices"].is_array(), "choices が配列でない: {c}");
        }
        // 最終フレームの後ろは空行までで、非空白バイトが続かない。
        assert!(
            text.trim_end().ends_with("data: [DONE]"),
            "終端が data: [DONE] でない: {text:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. empty-choices chunk は include_usage の usage トレーラだけ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_choices_only_in_usage_trailer() {
    let app = test_app();

    // include_usage 無し: choices: [] の chunk は存在しない。
    let plain = call(&app, &chat_body(None)).await;
    assert_eq!(plain.status, StatusCode::OK, "{}", plain.text());
    let frames = data_frames(&plain.text());
    for c in chunks_before_done(&frames) {
        let choices = c["choices"].as_array().expect("choices が配列でない");
        assert_eq!(
            choices.len(),
            1,
            "include_usage 無しで空 choices の chunk がある: {c}"
        );
    }

    // include_usage 有り: 空 choices は usage トレーラ 1 個だけ、[DONE] の直前。
    let with_usage = call(&app, &chat_body(Some(true))).await;
    assert_eq!(with_usage.status, StatusCode::OK, "{}", with_usage.text());
    let frames = data_frames(&with_usage.text());
    let chunks = chunks_before_done(&frames);
    let empty: Vec<&Value> = chunks
        .iter()
        .filter(|c| {
            c["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
        })
        .collect();
    assert_eq!(empty.len(), 1, "空 choices chunk が 1 個でない: {chunks:?}");
    assert_eq!(
        chunks.last().unwrap(),
        empty[0],
        "空 choices chunk が末尾でない: {chunks:?}"
    );
    assert!(
        empty[0]["usage"].is_object(),
        "空 choices chunk に usage が無い: {chunks:?}"
    );
    assert_identity(empty[0], &chunks[0]);
}

// ---------------------------------------------------------------------------
// 4. 実 TCP の生 HTTP でも同じバイト終端 / 末尾ゴミ無し
// ---------------------------------------------------------------------------

#[tokio::test]
async fn raw_tcp_body_ends_at_done_with_no_trailing_bytes() {
    let app = test_app();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let body = chat_body(None).to_string();
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();

    let mut raw = Vec::new();
    timeout(Duration::from_secs(20), s.read_to_end(&mut raw))
        .await
        .expect("SSE 応答が 20s 以内に終わらない")
        .unwrap();

    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP ヘッダとボディの区切りが無い");
    let head = String::from_utf8_lossy(&raw[..split]);
    assert!(
        head.starts_with("HTTP/1.1 200"),
        "ステータス行が 200 でない: {head}"
    );
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body_bytes = &raw[split + 4..];

    // chunked の場合は chunk フレームを剥がして実体を得る。
    let payload: Vec<u8> = if chunked {
        dechunk(body_bytes)
    } else {
        body_bytes.to_vec()
    };

    const DONE: &[u8] = b"data: [DONE]\n\n";
    assert!(
        payload.ends_with(DONE),
        "生 TCP ボディの終端が `data: [DONE]\\n\\n` でない。末尾: {:?}",
        String::from_utf8_lossy(&payload[payload.len().saturating_sub(80)..])
    );
    let text = String::from_utf8(payload).expect("生 TCP ボディが UTF-8 でない");
    let frames = data_frames(&text);
    let chunks = chunks_before_done(&frames);
    assert_identity(&chunks[0], &chunks[0]);
}

/// HTTP/1.1 chunked のボディを実体バイト列へ戻す。
fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = b
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("chunk サイズ行が壊れている");
        let size_str = std::str::from_utf8(&b[..line_end]).expect("chunk サイズ行が UTF-8 でない");
        let size = usize::from_str_radix(size_str.split(';').next().unwrap().trim(), 16)
            .expect("chunk サイズが 16 進でない");
        b = &b[line_end + 2..];
        if size == 0 {
            break;
        }
        assert!(b.len() >= size + 2, "chunk 本体が途中で切れている");
        out.extend_from_slice(&b[..size]);
        assert_eq!(&b[size..size + 2], b"\r\n", "chunk 終端が CRLF でない");
        b = &b[size + 2..];
    }
    out
}
