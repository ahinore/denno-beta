//! task 4694: CPU 監査 — Anthropic `/v1/messages` と Ollama
//! `/api/chat` / `/api/generate` のリクエスト検証・フレーミング・エラー封筒。
//!
//! task 4644 が OpenAI `/v1/chat/completions` を監査したのに対し、本ファイルは
//! 残る 2 プロトコルを **同じ要求を両方へ送って突き合わせる** 角度で固定する。
//! 対象実装:
//! - `crates/denno-server/src/lib.rs`: `MessagesRequest` / `InMessage::to_text` /
//!   `system_to_text` / `prepare_chat` / `messages` / `count_tokens` / `ApiError`
//! - `crates/denno-server/src/ollama.rs`: `ChatRequest` / `GenerateRequest` /
//!   `split_chat_messages` / `normalize_stop` / `build_params` / `OllamaError` /
//!   `NdjsonStream`
//!
//! 固定する契約 (現実装):
//! 1. Anthropic: `messages: []` は 400 `{"type":"error",...}`。`max_tokens`
//!    欠落は既定 (1024) を適用し 200、`max_tokens: 0` は空本文 +
//!    `stop_reason: "max_tokens"`。`stream: true` でも **本文検証が先** に走り、
//!    不正要求は SSE ではなく通常の JSON 400 を返す。
//! 2. Anthropic: content 配列は text ブロックのみ連結。未知 block type /
//!    空配列は 400。文字列 content と単一 text ブロックは同一プロンプト。
//!    `system` の文字列 / text block 配列 / 空配列は同じ実効プロンプトになる。
//! 3. Anthropic: `stop_sequences` の空文字は捨てられ「停止なし」、重複は
//!    結果を変えない (最も早い一致で停止)。
//! 4. Ollama: `/api/chat` の空 `messages` / system のみ、`/api/generate` の
//!    空・欠落 `prompt` は 400 `{"error": "<string>"}` (キーは error のみ)。
//! 5. Ollama: `options.num_predict` は正値のみ採用 (0 / -1 は既定、巨大値は
//!    4096 に clamp)。`temperature < 0` は greedy。`stop` は文字列 / 配列で
//!    同結果。非有限 temperature (1e40) は 400。
//! 6. Ollama: `stream: true` は NDJSON で `done: true` は最終行のみ、
//!    `stream: false` は単一 JSON。両者の本文・eval_count は一致。
//! 7. エラー本文は内部パス / スタック / panic 文言を漏らさず、不正要求の
//!    連発後もスロットが解放され後続の正常要求が通る (ゼロ panic・5xx なし)。
//!
//! fixture は `dummy_engine` (greedy, 語彙 16, EOS = 12)。GPU 不要・sleep 無し・
//! ネットワーク不要。`src/` は変更しない (test-only スコープ)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::dummy_engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const MESSAGES: &str = "/v1/messages";
const COUNT_TOKENS: &str = "/v1/messages/count_tokens";
const CHAT: &str = "/api/chat";
const GENERATE: &str = "/api/generate";

/// dummy モデルの greedy 全文 (EOS の直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

fn app() -> Router {
    let engine = dummy_engine(MODEL, None).unwrap();
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

struct Resp {
    status: StatusCode,
    content_type: String,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
    }
}

async fn post_raw(app: &Router, uri: &str, body: &str) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    post_raw(app, uri, &body.to_string()).await
}

fn anth(messages: Value) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": messages,
    })
}

fn chat_body(messages: Value) -> Value {
    json!({
        "model": MODEL,
        "stream": false,
        "messages": messages,
        "options": {"temperature": 0.0},
    })
}

fn generate_body(prompt: &str) -> Value {
    json!({
        "model": MODEL,
        "stream": false,
        "prompt": prompt,
        "options": {"temperature": 0.0},
    })
}

fn anthropic_text(v: &Value) -> String {
    v["content"]
        .as_array()
        .unwrap_or_else(|| panic!("content が配列でない: {v}"))
        .iter()
        .filter(|b| b["type"] == "text")
        .filter_map(|b| b["text"].as_str())
        .collect()
}

fn chat_text(v: &Value) -> String {
    v["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("message.content が無い: {v}"))
        .to_string()
}

fn generate_text(v: &Value) -> String {
    v["response"]
        .as_str()
        .unwrap_or_else(|| panic!("response が無い: {v}"))
        .to_string()
}

fn assert_no_internal_leak(msg: &str) {
    for marker in [
        "/work/",
        "crates/denno",
        "src/lib.rs",
        "src/ollama.rs",
        ".rs:",
        "panicked at",
        "RUST_BACKTRACE",
        "stack backtrace",
        "thread '",
    ] {
        assert!(
            !msg.contains(marker),
            "内部情報 {marker:?} が漏れた: {msg:?}"
        );
    }
    assert!(msg.len() < 512, "エラー文言が長すぎる: {msg:?}");
}

/// Anthropic 封筒: トップレベルは `type` と `error` のみ、`error` は
/// `type` と `message` のみ、`type == "error"`。
fn assert_anthropic_error(resp: &Resp, expected_status: StatusCode) {
    assert_eq!(resp.status, expected_status, "body = {:?}", resp.body);
    assert!(
        resp.content_type.starts_with("application/json"),
        "JSON でない content-type = {:?}: {:?}",
        resp.content_type,
        resp.body
    );
    let v = resp.json();
    let top = v
        .as_object()
        .unwrap_or_else(|| panic!("封筒が object でない: {v}"));
    let mut keys: Vec<&str> = top.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["error", "type"], "封筒のキー: {v}");
    assert_eq!(v["type"], "error", "封筒: {v}");
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut ekeys: Vec<&str> = err.keys().map(String::as_str).collect();
    ekeys.sort_unstable();
    assert_eq!(ekeys, ["message", "type"], "error のキー: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "封筒: {v}");
    let msg = v["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("message が文字列でない: {v}"));
    assert!(!msg.is_empty(), "message が空: {v}");
    assert_no_internal_leak(msg);
    assert!(v.get("content").is_none(), "400 なのに本文が返った: {v}");
}

/// Ollama 封筒: `{"error": "<string>"}` のみ。
fn assert_ollama_error(resp: &Resp, expected_status: StatusCode) -> String {
    assert_eq!(resp.status, expected_status, "body = {:?}", resp.body);
    assert!(
        resp.content_type.starts_with("application/json"),
        "JSON でない content-type = {:?}: {:?}",
        resp.content_type,
        resp.body
    );
    let v = resp.json();
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("封筒が object でない: {v}"));
    assert_eq!(obj.len(), 1, "error 以外のキーが混ざった: {v}");
    let msg = v["error"]
        .as_str()
        .unwrap_or_else(|| panic!("error が文字列でない: {v}"))
        .to_string();
    assert!(!msg.is_empty(), "error が空: {v}");
    assert_no_internal_leak(&msg);
    msg
}

fn ndjson_strict(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON 本文が空");
    assert!(body.ends_with('\n'), "末尾が改行でない: {body:?}");
    assert!(!body.ends_with("\n\n"), "末尾に空行がある: {body:?}");
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "空行が混ざっている: {body:?}"
    );
    body.lines()
        .map(|l| {
            assert!(!l.is_empty(), "空行がある: {body:?}");
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Anthropic: 空 messages / max_tokens
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_empty_messages_and_max_tokens_boundaries() {
    let app = app();

    // max_tokens 欠落 → 既定上限で通常生成 (200)。
    let body = json!({
        "model": MODEL,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let resp = post(&app, MESSAGES, &body).await;
    assert_eq!(resp.status, StatusCode::OK, "body = {:?}", resp.body);
    let v = resp.json();
    assert_eq!(v["type"], "message", "body = {v}");
    assert_eq!(anthropic_text(&v), GREEDY, "body = {v}");
    assert_eq!(v["stop_reason"], "end_turn", "body = {v}");
    assert_eq!(v["usage"]["output_tokens"], 8, "body = {v}");

    // max_tokens = 0 → prefill のみ。空本文 + stop_reason=max_tokens。
    let mut body = anth(json!([{"role": "user", "content": "t0"}]));
    body["max_tokens"] = json!(0);
    let resp = post(&app, MESSAGES, &body).await;
    assert_eq!(resp.status, StatusCode::OK, "body = {:?}", resp.body);
    let v = resp.json();
    assert_eq!(anthropic_text(&v), "", "body = {v}");
    assert_eq!(v["stop_reason"], "max_tokens", "body = {v}");
    assert_eq!(v["usage"]["output_tokens"], 0, "body = {v}");

    // messages: [] は 400。stream の有無で封筒が変わらない (検証が先)。
    for stream in [false, true] {
        let mut body = anth(json!([]));
        body["stream"] = json!(stream);
        let resp = post(&app, MESSAGES, &body).await;
        assert_anthropic_error(&resp, StatusCode::BAD_REQUEST);
        let msg = resp.json()["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        assert!(
            msg.contains("at least one message"),
            "stream={stream}: {msg:?}"
        );
        // count_tokens も同じ 400 封筒。
        let resp = post(&app, COUNT_TOKENS, &body).await;
        assert_anthropic_error(&resp, StatusCode::BAD_REQUEST);
    }
}

// ---------------------------------------------------------------------------
// 2. Anthropic: content ブロック配列 / system 形式
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_content_blocks_and_system_forms() {
    let app = app();

    // text + 未知 block type は 400 (黙って落とさない)。stream でも JSON 400。
    for stream in [false, true] {
        let mut body = anth(json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "t0"},
                {"type": "image", "source": {"type": "base64", "data": "AAAA"}}
            ]
        }]));
        body["stream"] = json!(stream);
        let resp = post(&app, MESSAGES, &body).await;
        assert_anthropic_error(&resp, StatusCode::BAD_REQUEST);
        let msg = resp.json()["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        assert!(
            msg.contains("unsupported content block type"),
            "stream={stream}: {msg:?}"
        );
    }

    // content: [] は 400。
    let body = anth(json!([{"role": "user", "content": []}]));
    let resp = post(&app, MESSAGES, &body).await;
    assert_anthropic_error(&resp, StatusCode::BAD_REQUEST);

    // 文字列 content と単一 text ブロックは同一プロンプト・同一生成。
    let s = post(
        &app,
        MESSAGES,
        &anth(json!([{"role": "user", "content": "t0"}])),
    )
    .await;
    let b = post(
        &app,
        MESSAGES,
        &anth(json!([{"role": "user", "content": [{"type": "text", "text": "t0"}]}])),
    )
    .await;
    assert_eq!(s.status, StatusCode::OK, "{:?}", s.body);
    assert_eq!(b.status, StatusCode::OK, "{:?}", b.body);
    let (sv, bv) = (s.json(), b.json());
    assert_eq!(sv["usage"]["input_tokens"], bv["usage"]["input_tokens"]);
    assert_eq!(anthropic_text(&sv), anthropic_text(&bv));

    // system: 文字列 / text ブロック配列 / 空配列は同じ実効プロンプト。
    let sys_str = anth(json!([{"role": "user", "content": "t0"}]));
    let mut sys_str = sys_str;
    sys_str["system"] = json!("You are terse.");
    let mut sys_blocks = anth(json!([{"role": "user", "content": "t0"}]));
    sys_blocks["system"] = json!([{"type": "text", "text": "You are terse."}]);
    let mut sys_empty = anth(json!([{"role": "user", "content": "t0"}]));
    sys_empty["system"] = json!([]);

    let r1 = post(&app, MESSAGES, &sys_str).await;
    let r2 = post(&app, MESSAGES, &sys_blocks).await;
    let r3 = post(&app, MESSAGES, &sys_empty).await;
    let r0 = post(
        &app,
        MESSAGES,
        &anth(json!([{"role": "user", "content": "t0"}])),
    )
    .await;
    for r in [&r1, &r2, &r3, &r0] {
        assert_eq!(r.status, StatusCode::OK, "body = {:?}", r.body);
    }
    let (v1, v2, v3, v0) = (r1.json(), r2.json(), r3.json(), r0.json());
    assert_eq!(v1["usage"]["input_tokens"], v2["usage"]["input_tokens"]);
    // 空配列 system は「system 無し」に畳み込まれる (brief 誘導文だけ)。
    assert_eq!(v0["usage"]["input_tokens"], v3["usage"]["input_tokens"]);
    assert_eq!(anthropic_text(&v1), anthropic_text(&v2));
    assert_eq!(anthropic_text(&v0), anthropic_text(&v3));

    // system の未知 block type は 400。
    let mut bad_sys = anth(json!([{"role": "user", "content": "t0"}]));
    bad_sys["system"] = json!([{"type": "image", "source": {}}]);
    let resp = post(&app, MESSAGES, &bad_sys).await;
    assert_anthropic_error(&resp, StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------
// 3. Anthropic: stop_sequences の空文字・重複
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_stop_sequences_empty_and_duplicates() {
    let app = app();

    // 空文字だけ → 停止なし = 全文。
    let mut body = anth(json!([{"role": "user", "content": "t0"}]));
    body["stop_sequences"] = json!([""]);
    let r = post(&app, MESSAGES, &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {:?}", r.body);
    let v = r.json();
    assert_eq!(anthropic_text(&v), GREEDY, "body = {v}");
    assert_eq!(v["stop_reason"], "end_turn", "body = {v}");

    // 重複あり / 空文字混在でも、有効な停止語 1 個と同結果。
    let mut dup = anth(json!([{"role": "user", "content": "t0"}]));
    dup["stop_sequences"] = json!(["t7", "t7", ""]);
    let mut single = anth(json!([{"role": "user", "content": "t0"}]));
    single["stop_sequences"] = json!(["t7"]);
    let rd = post(&app, MESSAGES, &dup).await;
    let rs = post(&app, MESSAGES, &single).await;
    assert_eq!(rd.status, StatusCode::OK, "body = {:?}", rd.body);
    assert_eq!(rs.status, StatusCode::OK, "body = {:?}", rs.body);
    let (vd, vs) = (rd.json(), rs.json());
    assert_eq!(anthropic_text(&vd), anthropic_text(&vs));
    assert_eq!(vd["stop_reason"], "stop_sequence", "body = {vd}");
    assert_eq!(vd["stop_sequence"], "t7", "body = {vd}");
    assert!(
        !anthropic_text(&vd).contains("t7"),
        "停止語が本文に残った: {vd}"
    );
}

// ---------------------------------------------------------------------------
// 4. Anthropic: stream フラグとエラー封筒 (SSE に化けない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_stream_flag_does_not_change_error_envelope() {
    let app = app();
    let invalid: Vec<(&str, Value)> = vec![
        ("empty messages", anth(json!([]))),
        (
            "unknown role",
            anth(json!([{"role": "robot", "content": "x"}])),
        ),
        (
            "unknown block",
            anth(json!([{"role": "user", "content": [{"type": "video"}]}])),
        ),
        ("negative max_tokens", {
            let mut b = anth(json!([{"role": "user", "content": "t0"}]));
            b["max_tokens"] = json!(-1);
            b
        }),
    ];
    for (label, body) in invalid {
        for stream in [false, true] {
            let mut b = body.clone();
            b["stream"] = json!(stream);
            let resp = post(&app, MESSAGES, &b).await;
            assert_anthropic_error(&resp, StatusCode::BAD_REQUEST);
            assert!(
                !resp.body.starts_with("event:") && !resp.body.starts_with("data:"),
                "{label} stream={stream}: SSE が返った: {:?}",
                resp.body
            );
            assert!(
                !resp.content_type.contains("text/event-stream"),
                "{label} stream={stream}: content-type = {:?}",
                resp.content_type
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Ollama: 空入力とエラー封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_empty_inputs_and_error_envelopes() {
    let app = app();

    for stream in [false, true] {
        let mut body = chat_body(json!([]));
        body["stream"] = json!(stream);
        let resp = post(&app, CHAT, &body).await;
        let msg = assert_ollama_error(&resp, StatusCode::BAD_REQUEST);
        assert!(
            msg.contains("at least one message"),
            "stream={stream}: {msg:?}"
        );

        // system のみは user/assistant が無いので 400。
        let mut body = chat_body(json!([{"role": "system", "content": "s"}]));
        body["stream"] = json!(stream);
        let resp = post(&app, CHAT, &body).await;
        let msg = assert_ollama_error(&resp, StatusCode::BAD_REQUEST);
        assert!(
            msg.contains("at least one user or assistant"),
            "stream={stream}: {msg:?}"
        );
    }

    // /api/generate: 空 / 欠落 prompt は 400。
    for stream in [false, true] {
        let mut body = generate_body("");
        body["stream"] = json!(stream);
        let resp = post(&app, GENERATE, &body).await;
        let msg = assert_ollama_error(&resp, StatusCode::BAD_REQUEST);
        assert!(msg.contains("prompt"), "stream={stream}: {msg:?}");

        let body = json!({"model": MODEL, "stream": stream});
        let resp = post(&app, GENERATE, &body).await;
        let msg = assert_ollama_error(&resp, StatusCode::BAD_REQUEST);
        assert!(msg.contains("prompt"), "stream={stream}: {msg:?}");
    }

    // 未知モデルは 404 でも Ollama 封筒のまま。
    let mut body = chat_body(json!([{"role": "user", "content": "t0"}]));
    body["model"] = json!("no-such-model");
    let resp = post(&app, CHAT, &body).await;
    let msg = assert_ollama_error(&resp, StatusCode::NOT_FOUND);
    assert!(msg.contains("not found"), "{msg:?}");
}

// ---------------------------------------------------------------------------
// 6. Ollama: options の極値 / temperature<0 / stop の形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_options_extremes_temperature_and_stop_forms() {
    let app = app();
    let base = post(
        &app,
        CHAT,
        &chat_body(json!([{"role": "user", "content": "t0"}])),
    )
    .await;
    assert_eq!(base.status, StatusCode::OK, "body = {:?}", base.body);
    let base_v = base.json();
    let base_text = chat_text(&base_v);
    assert_eq!(base_text, GREEDY, "body = {base_v}");
    assert_eq!(base_v["done_reason"], "stop", "body = {base_v}");

    // num_predict: 0 / -1 / i64::MIN は「未指定」= 既定。結果は base と同一。
    for n in [0i64, -1, i64::MIN] {
        let mut body = chat_body(json!([{"role": "user", "content": "t0"}]));
        body["options"]["num_predict"] = json!(n);
        let resp = post(&app, CHAT, &body).await;
        assert_eq!(
            resp.status,
            StatusCode::OK,
            "num_predict={n}: {:?}",
            resp.body
        );
        let v = resp.json();
        assert_eq!(chat_text(&v), base_text, "num_predict={n}: {v}");
        assert_eq!(v["done_reason"], "stop", "num_predict={n}: {v}");
        assert_eq!(
            v["eval_count"], base_v["eval_count"],
            "num_predict={n}: {v}"
        );
    }

    // i64::MAX は 4096 に clamp され 400 にならない (EOS が先なので stop)。
    let mut body = chat_body(json!([{"role": "user", "content": "t0"}]));
    body["options"]["num_predict"] = json!(i64::MAX);
    let resp = post(&app, CHAT, &body).await;
    assert_eq!(resp.status, StatusCode::OK, "body = {:?}", resp.body);
    let v = resp.json();
    assert_eq!(chat_text(&v), base_text, "body = {v}");
    assert_eq!(v["done_reason"], "stop", "body = {v}");

    // 小さな正値は length で止まる。
    let mut body = chat_body(json!([{"role": "user", "content": "t0"}]));
    body["options"]["num_predict"] = json!(3);
    let v = post(&app, CHAT, &body).await.json();
    assert_eq!(v["done_reason"], "length", "body = {v}");
    assert_eq!(v["eval_count"], 3, "body = {v}");

    // temperature < 0 は greedy (0.0 と同一結果)。
    let mut neg = chat_body(json!([{"role": "user", "content": "t0"}]));
    neg["options"]["temperature"] = json!(-1.0);
    let v = post(&app, CHAT, &neg).await.json();
    assert_eq!(chat_text(&v), base_text, "body = {v}");

    // stop: 文字列 / 配列 / 空配列 / 空文字。
    let mut stop_s = chat_body(json!([{"role": "user", "content": "t0"}]));
    stop_s["options"]["stop"] = json!("t7");
    let mut stop_a = chat_body(json!([{"role": "user", "content": "t0"}]));
    stop_a["options"]["stop"] = json!(["t7", "t7"]);
    let rs = post(&app, CHAT, &stop_s).await;
    let ra = post(&app, CHAT, &stop_a).await;
    assert_eq!(rs.status, StatusCode::OK, "{:?}", rs.body);
    assert_eq!(ra.status, StatusCode::OK, "{:?}", ra.body);
    let (vs, va) = (rs.json(), ra.json());
    assert_eq!(chat_text(&vs), chat_text(&va));
    assert!(!chat_text(&vs).contains("t7"), "停止語が本文に残った: {vs}");
    assert_eq!(vs["done_reason"], "stop", "body = {vs}");

    for empty in [json!([]), json!("")] {
        let mut body = chat_body(json!([{"role": "user", "content": "t0"}]));
        body["options"]["stop"] = empty.clone();
        let v = post(&app, CHAT, &body).await.json();
        assert_eq!(chat_text(&v), base_text, "stop={empty}: {v}");
    }

    // 非有限 temperature (1e40 は f32 で inf) は 400 封筒。
    let mut body = chat_body(json!([{"role": "user", "content": "t0"}]));
    body["options"]["temperature"] = json!(1e40);
    let resp = post(&app, CHAT, &body).await;
    let msg = assert_ollama_error(&resp, StatusCode::BAD_REQUEST);
    assert!(msg.contains("temperature"), "{msg:?}");
}

// ---------------------------------------------------------------------------
// 7. Ollama: NDJSON の終端フレーミング (stream true/false)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_ndjson_terminal_done_framing() {
    let app = app();

    // /api/chat
    let mut stream = chat_body(json!([{"role": "user", "content": "t0"}]));
    stream["stream"] = json!(true);
    let rs = post(&app, CHAT, &stream).await;
    assert_eq!(rs.status, StatusCode::OK, "body = {:?}", rs.body);
    assert!(
        rs.content_type.starts_with("application/x-ndjson"),
        "content-type = {:?}",
        rs.content_type
    );
    let lines = ndjson_strict(&rs.body);
    let done: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, v)| v["done"] == true)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        done,
        [lines.len() - 1],
        "done:true が最終行だけでない: {lines:?}"
    );
    let last = &lines[lines.len() - 1];
    for key in [
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ] {
        assert!(last.get(key).is_some(), "最終行に {key} が無い: {last}");
    }
    assert_eq!(last["message"]["content"], "", "最終行の本文: {last}");
    let streamed: String = lines[..lines.len() - 1]
        .iter()
        .filter_map(|v| v["message"]["content"].as_str())
        .collect();

    let nonstream = post(
        &app,
        CHAT,
        &chat_body(json!([{"role": "user", "content": "t0"}])),
    )
    .await;
    assert_eq!(nonstream.status, StatusCode::OK, "{:?}", nonstream.body);
    assert!(
        nonstream.content_type.starts_with("application/json"),
        "content-type = {:?}",
        nonstream.content_type
    );
    let nv = nonstream.json();
    assert_eq!(streamed, chat_text(&nv));
    assert_eq!(last["eval_count"], nv["eval_count"]);
    assert_eq!(last["prompt_eval_count"], nv["prompt_eval_count"]);
    assert_eq!(last["done_reason"], nv["done_reason"]);
    assert_eq!(nv["done"], true, "非ストリームが done:true でない: {nv}");

    // /api/generate
    let mut stream = generate_body("t0");
    stream["stream"] = json!(true);
    let rs = post(&app, GENERATE, &stream).await;
    assert_eq!(rs.status, StatusCode::OK, "body = {:?}", rs.body);
    let lines = ndjson_strict(&rs.body);
    let last = &lines[lines.len() - 1];
    assert_eq!(last["done"], true, "最終行: {last}");
    assert_eq!(last["response"], "", "最終行の本文: {last}");
    let streamed: String = lines[..lines.len() - 1]
        .iter()
        .filter_map(|v| v["response"].as_str())
        .collect();
    let nv = post(&app, GENERATE, &generate_body("t0")).await.json();
    assert_eq!(streamed, generate_text(&nv));
    assert_eq!(last["eval_count"], nv["eval_count"]);
}

// ---------------------------------------------------------------------------
// 8. 不正要求の連発: リーク無し・5xx 無し・スロット解放
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_requests_do_not_leak_panic_or_leak_slots() {
    let app = app();

    // 深い入れ子は serde の再帰上限で 400 (500 にしない)。
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let raw = format!(
        r#"{{"model":"{MODEL}","max_tokens":8,"messages":[{{"role":"user","content":{deep}}}]}}"#
    );
    let resp = post_raw(&app, MESSAGES, &raw).await;
    assert_anthropic_error(&resp, StatusCode::BAD_REQUEST);

    // f64 でも表現できない数値 / 型違いも 4xx。
    for raw in [
        format!(
            r#"{{"model":"{MODEL}","max_tokens":1e400,"messages":[{{"role":"user","content":"t0"}}]}}"#
        ),
        format!(r#"{{"model":"{MODEL}","messages":5}}"#),
        format!(
            r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"t0"}}],"stop_sequences":"x"}}"#
        ),
    ] {
        let resp = post_raw(&app, MESSAGES, &raw).await;
        assert!(
            resp.status.is_client_error(),
            "4xx でない: {} {:?}",
            resp.status,
            resp.body
        );
        assert_no_internal_leak(&resp.body);
    }
    for raw in [
        format!(r#"{{"model":"{MODEL}","messages":"x"}}"#),
        format!(r#"{{"model":"{MODEL}","prompt":["t0"]}}"#),
        format!(
            r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"t0"}}],"options":{{"num_predict":1e30}}}}"#
        ),
    ] {
        let resp = post_raw(&app, CHAT, &raw).await;
        assert!(
            resp.status.is_client_error(),
            "4xx でない: {} {:?}",
            resp.status,
            resp.body
        );
        assert_no_internal_leak(&resp.body);
    }

    // 不正要求を連発した後も、両プロトコルの正常要求が通る (スロット残留なし)。
    for _ in 0..4 {
        let _ = post(&app, MESSAGES, &anth(json!([]))).await;
        let _ = post(&app, CHAT, &chat_body(json!([]))).await;
        let _ = post(&app, GENERATE, &generate_body("")).await;
    }
    let a = post(
        &app,
        MESSAGES,
        &anth(json!([{"role": "user", "content": "t0"}])),
    )
    .await;
    assert_eq!(a.status, StatusCode::OK, "body = {:?}", a.body);
    assert_eq!(anthropic_text(&a.json()), GREEDY);

    let c = post(
        &app,
        CHAT,
        &chat_body(json!([{"role": "user", "content": "t0"}])),
    )
    .await;
    assert_eq!(c.status, StatusCode::OK, "body = {:?}", c.body);
    assert_eq!(chat_text(&c.json()), GREEDY);

    let g = post(&app, GENERATE, &generate_body("t0")).await;
    assert_eq!(g.status, StatusCode::OK, "body = {:?}", g.body);
    assert_eq!(generate_text(&g.json()), GREEDY);
}
