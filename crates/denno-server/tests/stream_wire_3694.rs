//! task 3694: 全ストリーミング経路のワイヤ形式を最後の 1 バイトまで固定する。
//!
//! 対象は 3 API スタイル・5 経路:
//! - Anthropic `/v1/messages` (SSE, `event:` + `data:`)
//! - OpenAI `/v1/chat/completions` と `/v1/completions` (SSE, `data:` のみ)
//! - Ollama `/api/chat` と `/api/generate` (NDJSON)
//!
//! 各経路について、実 TCP ソケットで生バイトを読み、以下を検査する:
//!
//! - SSE: イベントは `event:` / `data:` 行だけで構成され、各イベントは空行 1 個で
//!   終わる。各 `data:` 行は (OpenAI の `[DONE]` を除き) 単体で妥当な JSON。
//!   イベント列はスタイルごとの文書化された順序 (start, deltas, stop) に一致し、
//!   終端イベントの直後でストリームが終わる。
//! - NDJSON: 1 行 1 JSON、最終行だけ `done == true` で、カウンタが埋まっている。
//! - 連結した delta が同じリクエストの非ストリーミング本文と一致し、報告される
//!   トークン数が非ストリーミング応答の数と一致する。
//!
//! シナリオは自然終了 (EOS)・stop シーケンス停止・max_tokens 停止・空生成の 4 種。
//! ダミーモデル / ScriptModel + 実 TCP ソケット (GPU 不要、決定論的)。
//!
//! 注意: 応答は hyper が chunked で送るため、ヘッダの Transfer-Encoding を見て
//! デコードしてから本文を検査する (ワイヤそのものは chunked、検査対象は本文)。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use denno_engine::testutil::{dummy_engine, tool_tokenizer, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

const MODEL: &str = "denno-test";
const PROMPT: &str = "t0";
/// 1 リクエストの読み切り上限 (ハング検出)。
const READ_TIMEOUT: Duration = Duration::from_secs(20);

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

// ---------------------------------------------------------------------------
// 経路 / シナリオ
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Anthropic,
    OpenAi,
    Ollama,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    AnthropicMessages,
    OpenAiChat,
    OpenAiCompletions,
    OllamaChat,
    OllamaGenerate,
}

impl Route {
    fn path(self) -> &'static str {
        match self {
            Route::AnthropicMessages => "/v1/messages",
            Route::OpenAiChat => "/v1/chat/completions",
            Route::OpenAiCompletions => "/v1/completions",
            Route::OllamaChat => "/api/chat",
            Route::OllamaGenerate => "/api/generate",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Route::AnthropicMessages => "anthropic/messages",
            Route::OpenAiChat => "openai/chat",
            Route::OpenAiCompletions => "openai/completions",
            Route::OllamaChat => "ollama/chat",
            Route::OllamaGenerate => "ollama/generate",
        }
    }

    fn style(self) -> Style {
        match self {
            Route::AnthropicMessages => Style::Anthropic,
            Route::OpenAiChat | Route::OpenAiCompletions => Style::OpenAi,
            Route::OllamaChat | Route::OllamaGenerate => Style::Ollama,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    /// 自然終了 (EOS)。
    Default,
    /// stop シーケンスで停止。
    StopSeq,
    /// max_tokens で停止。
    MaxTokens,
    /// 空生成 (最初のトークンが EOS)。
    Empty,
}

impl Case {
    const ALL: [Case; 4] = [Case::Default, Case::StopSeq, Case::MaxTokens, Case::Empty];

    fn label(self) -> &'static str {
        match self {
            Case::Default => "default",
            Case::StopSeq => "stop-sequence",
            Case::MaxTokens => "max-tokens",
            Case::Empty => "empty",
        }
    }

    fn max_tokens(self) -> usize {
        match self {
            Case::Default => 64,
            Case::StopSeq | Case::Empty => 16,
            Case::MaxTokens => 2,
        }
    }

    /// stop シーケンス (StopSeq のみ)。
    fn stop(self) -> Option<&'static str> {
        match self {
            Case::StopSeq => Some("t2"),
            _ => None,
        }
    }

    /// 期待する停止理由 (Anthropic 表記)。自然終了は EOS なので `end_turn`。
    fn expect_anthropic_stop(self) -> Option<&'static str> {
        match self {
            Case::Default | Case::Empty => Some("end_turn"),
            Case::StopSeq => Some("stop_sequence"),
            Case::MaxTokens => Some("max_tokens"),
        }
    }
}

// ---------------------------------------------------------------------------
// サーバ (リクエストごとに新しい Engine / ソケット)
// ---------------------------------------------------------------------------

fn engine_for(case: Case) -> Engine {
    match case {
        Case::StopSeq => Engine::from_parts(
            Box::new(ScriptModel::new(
                vec![tid("t0"), tid("t1"), tid("t2"), tid("t3")],
                tid("t0"),
            )),
            tool_tokenizer().unwrap(),
            MODEL,
            None,
        ),
        Case::Empty => Engine::from_parts(
            Box::new(ScriptModel::new(vec![tid("eos")], tid("t0"))),
            tool_tokenizer().unwrap(),
            MODEL,
            None,
        ),
        // DummyModel は直前トークン + 1 を greedy に出す (t11 の次が EOS)。
        Case::Default | Case::MaxTokens => dummy_engine(MODEL, None).unwrap(),
    }
}

async fn serve(engine: Engine) -> std::net::SocketAddr {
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
    let app = denno_server::router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

/// リクエスト本文。`stream` と stop の有無だけを切り替える。
fn request_body(route: Route, case: Case, stream: bool) -> Vec<u8> {
    let max = case.max_tokens();
    let mut v = match route {
        Route::AnthropicMessages => json!({
            "model": MODEL,
            "max_tokens": max,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": PROMPT}],
        }),
        Route::OpenAiChat => json!({
            "model": MODEL,
            "max_tokens": max,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": PROMPT}],
        }),
        Route::OpenAiCompletions => json!({
            "model": MODEL,
            "prompt": PROMPT,
            "max_tokens": max,
            "temperature": 0.0,
        }),
        Route::OllamaChat => json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "options": {"temperature": 0.0, "num_predict": max},
        }),
        Route::OllamaGenerate => json!({
            "model": MODEL,
            "prompt": PROMPT,
            "options": {"temperature": 0.0, "num_predict": max},
        }),
    };
    if let Some(stop) = case.stop() {
        match route {
            Route::AnthropicMessages => v["stop_sequences"] = json!([stop]),
            Route::OpenAiChat | Route::OpenAiCompletions => v["stop"] = json!([stop]),
            Route::OllamaChat | Route::OllamaGenerate => {
                v["options"]["stop"] = json!([stop]);
            }
        }
    }
    v["stream"] = json!(stream);
    if stream && route.style() == Style::OpenAi {
        // トークン数をストリームで報告させる (OpenAI の仕様どおりの usage chunk)。
        v["stream_options"] = json!({"include_usage": true});
    }
    serde_json::to_vec(&v).unwrap()
}

// ---------------------------------------------------------------------------
// 生 HTTP / チャンクデコード
// ---------------------------------------------------------------------------

struct Wire {
    status: u16,
    body: Vec<u8>,
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// chunked 本文をデコードする (`Transfer-Encoding: chunked` のときだけ呼ぶ)。
fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let nl = find_sub(b, b"\r\n").unwrap_or_else(|| panic!("chunk 行の CRLF が無い"));
        let size_line = std::str::from_utf8(&b[..nl]).unwrap();
        let size_hex = size_line.split(';').next().unwrap().trim();
        let size = usize::from_str_radix(size_hex, 16)
            .unwrap_or_else(|e| panic!("chunk サイズ {size_hex:?} が不正: {e}"));
        b = &b[nl + 2..];
        if size == 0 {
            break;
        }
        assert!(b.len() >= size + 2, "chunk 本文が途中で切れている");
        out.extend_from_slice(&b[..size]);
        assert_eq!(&b[size..size + 2], b"\r\n", "chunk 末尾の CRLF が無い");
        b = &b[size + 2..];
    }
    out
}

async fn post(addr: std::net::SocketAddr, path: &str, body: &[u8]) -> Wire {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = Vec::new();
    timeout(READ_TIMEOUT, s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{path}: {READ_TIMEOUT:?} 以内に応答が終わらない"))
        .unwrap();
    let sep = find_sub(&buf, b"\r\n\r\n").unwrap_or_else(|| panic!("{path}: ヘッダ区切りが無い"));
    let head = String::from_utf8_lossy(&buf[..sep]).to_string();
    let raw_body = &buf[sep + 4..];
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body = if chunked {
        dechunk(raw_body)
    } else {
        raw_body.to_vec()
    };
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("{path}: ステータス行が不正: {head}"));
    Wire { status, body }
}

// ---------------------------------------------------------------------------
// SSE / NDJSON の厳密な分解
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct SseEvent {
    event: Option<String>,
    data: String,
}

/// SSE 本文を厳密に分解する。
///
/// - 本文は空行 (`\n\n`) で終わる
/// - 各イベントは `event:` / `data:` / コメント行のみ
/// - コメントだけのイベント (keep-alive) は読み飛ばす
fn parse_sse(body: &str, label: &str) -> Vec<SseEvent> {
    assert!(
        body.ends_with("\n\n"),
        "{label}: SSE 本文が空行で終わっていない: {body:?}"
    );
    let mut out = Vec::new();
    let blocks: Vec<&str> = body.split("\n\n").collect();
    for (i, block) in blocks.iter().enumerate() {
        if block.is_empty() {
            // 許されるのは「本文末尾の空行」1 個だけ。中間の空ブロックは
            // 余分な空行 = クライアントを壊すフレーミングなので拒否する。
            assert_eq!(
                i,
                blocks.len() - 1,
                "{label}: イベント間に余分な空行がある: {body:?}"
            );
            continue;
        }
        let mut event: Option<String> = None;
        let mut data_lines: Vec<String> = Vec::new();
        let mut comment_only = true;
        for line in block.split('\n') {
            if line.is_empty() {
                panic!("{label}: イベント内に空行がある: {block:?}");
            }
            if line.starts_with(':') {
                continue; // keep-alive コメント
            }
            comment_only = false;
            if let Some(rest) = line.strip_prefix("event:") {
                assert!(event.is_none(), "{label}: event: 行が 2 回: {block:?}");
                event = Some(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            } else {
                panic!("{label}: 未知の SSE 行 {line:?} (block = {block:?})");
            }
        }
        if comment_only {
            continue;
        }
        assert!(
            !data_lines.is_empty(),
            "{label}: data: の無いイベント: {block:?}"
        );
        out.push(SseEvent {
            event,
            data: data_lines.join("\n"),
        });
    }
    out
}

/// NDJSON 本文を厳密に分解する (空行なし・各行が単体 JSON・最終行も改行で終わる)。
fn parse_ndjson(body: &str, label: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "{label}: NDJSON 本文が空");
    assert!(body.ends_with('\n'), "{label}: 末尾が改行でない: {body:?}");
    assert!(
        !body.ends_with("\n\n"),
        "{label}: 末尾に空行がある: {body:?}"
    );
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "{label}: 空行が混ざっている: {body:?}"
    );
    body.lines()
        .map(|l| {
            assert!(!l.is_empty(), "{label}: 空行がある: {body:?}");
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("{label}: NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// ストリーム検査 (スタイル別) + 非ストリーム抽出
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct Summary {
    text: String,
    input_tokens: u64,
    output_tokens: u64,
    /// スタイルの停止理由 (Anthropic stop_reason / OpenAI finish_reason /
    /// Ollama done_reason)。
    stop: String,
}

fn json_data(ev: &SseEvent, label: &str) -> Value {
    serde_json::from_str(&ev.data)
        .unwrap_or_else(|e| panic!("{label}: data 行が JSON ではない ({e}): {:?}", ev.data))
}

/// Anthropic SSE: `message_start` → `content_block_start` → `ping` →
/// `content_block_delta`* → `content_block_stop` → `message_delta` → `message_stop`。
fn check_anthropic(body: &str, label: &str) -> Summary {
    let evs = parse_sse(body, label);
    assert!(evs.len() >= 5, "{label}: イベントが少なすぎる: {evs:?}");
    let mut types: Vec<String> = Vec::new();
    let mut text = String::new();
    let (mut input_tokens, mut output_tokens) = (0u64, 0u64);
    let mut stop = String::new();
    for ev in &evs {
        let ty = ev
            .event
            .clone()
            .unwrap_or_else(|| panic!("{label}: event: 行が無い: {ev:?}"));
        let v = json_data(ev, label);
        assert_eq!(
            v["type"].as_str(),
            Some(ty.as_str()),
            "{label}: event: と data.type が不一致: {v}"
        );
        match ty.as_str() {
            "message_start" => {
                input_tokens = v
                    .pointer("/message/usage/input_tokens")
                    .and_then(|n| n.as_u64())
                    .unwrap_or_else(|| {
                        panic!("{label}: message_start に input_tokens が無い: {v}")
                    });
            }
            "content_block_start" => {
                assert_eq!(v["index"], 0, "{label}: 先頭 block index が 0 でない: {v}");
                assert_eq!(
                    v["content_block"]["type"], "text",
                    "{label}: 先頭 block が text でない: {v}"
                );
            }
            "ping" => {}
            "content_block_delta" => {
                assert_eq!(v["index"], 0, "{label}: delta の index が 0 でない: {v}");
                assert_eq!(
                    v["delta"]["type"], "text_delta",
                    "{label}: delta が text_delta でない: {v}"
                );
                text.push_str(
                    v["delta"]["text"]
                        .as_str()
                        .unwrap_or_else(|| panic!("{label}: text_delta に text が無い: {v}")),
                );
            }
            "content_block_stop" => {
                assert_eq!(v["index"], 0, "{label}: stop の index が 0 でない: {v}");
            }
            "message_delta" => {
                stop = v
                    .pointer("/delta/stop_reason")
                    .and_then(|s| s.as_str())
                    .unwrap_or_else(|| panic!("{label}: message_delta に stop_reason が無い: {v}"))
                    .to_string();
                output_tokens = v
                    .pointer("/usage/output_tokens")
                    .and_then(|n| n.as_u64())
                    .unwrap_or_else(|| {
                        panic!("{label}: message_delta に output_tokens が無い: {v}")
                    });
            }
            "message_stop" => {}
            other => panic!("{label}: 未知の Anthropic イベント {other}"),
        }
        types.push(ty);
    }
    // 順序: 先頭 3 個と末尾 3 個を固定し、間は delta のみ。
    assert_eq!(
        types[0], "message_start",
        "{label}: 先頭が message_start でない"
    );
    assert_eq!(
        types[1], "content_block_start",
        "{label}: 2 番目が content_block_start でない"
    );
    assert_eq!(types[2], "ping", "{label}: 3 番目が ping でない");
    let n = types.len();
    assert_eq!(
        &types[n - 3..],
        ["content_block_stop", "message_delta", "message_stop"],
        "{label}: 終端イベント列が違う: {types:?}"
    );
    assert!(
        types[3..n - 3].iter().all(|t| t == "content_block_delta"),
        "{label}: 中間イベントに delta 以外がある: {types:?}"
    );
    for term in [
        "message_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ] {
        assert_eq!(
            types.iter().filter(|t| *t == term).count(),
            1,
            "{label}: {term} が 1 回でない: {types:?}"
        );
    }
    assert_eq!(
        types.iter().filter(|t| *t == "ping").count(),
        1,
        "{label}: ping が 1 回でない: {types:?}"
    );
    Summary {
        text,
        input_tokens,
        output_tokens,
        stop,
    }
}

/// OpenAI chat SSE: role chunk → content delta* → finish chunk → (usage chunk) → [DONE]。
fn check_openai_chat(body: &str, label: &str) -> Summary {
    let evs = parse_sse(body, label);
    assert!(
        evs.iter().all(|e| e.event.is_none()),
        "{label}: OpenAI SSE に event: 行がある: {evs:?}"
    );
    assert_eq!(
        evs.last().map(|e| e.data.as_str()),
        Some("[DONE]"),
        "{label}: 最終イベントが [DONE] でない"
    );
    assert_eq!(
        evs.iter().filter(|e| e.data == "[DONE]").count(),
        1,
        "{label}: [DONE] が 1 回でない"
    );
    let payloads: Vec<Value> = evs[..evs.len() - 1]
        .iter()
        .map(|e| json_data(e, label))
        .collect();
    assert!(payloads.len() >= 2, "{label}: chunk が少なすぎる");
    for p in &payloads {
        assert_eq!(
            p["object"], "chat.completion.chunk",
            "{label}: object が chat.completion.chunk でない: {p}"
        );
    }
    assert_eq!(
        payloads[0]["choices"][0]["delta"]["role"], "assistant",
        "{label}: 先頭 chunk に role が無い: {}",
        payloads[0]
    );
    assert_eq!(
        payloads[0]["choices"][0]["delta"]["content"], "",
        "{label}: 先頭 chunk の content が空でない: {}",
        payloads[0]
    );

    let mut text = String::new();
    let (mut finish_count, mut finish) = (0usize, String::new());
    let mut usage: Option<(u64, u64)> = None;
    let mut seen_finish = false;
    for (i, p) in payloads.iter().enumerate() {
        let choices = p["choices"]
            .as_array()
            .unwrap_or_else(|| panic!("{label}: choices が配列でない: {p}"));
        if choices.is_empty() {
            // usage トレーラ: 最後の payload で、finish chunk の後。
            assert_eq!(
                i,
                payloads.len() - 1,
                "{label}: usage chunk が最後でない: {p}"
            );
            assert!(
                seen_finish,
                "{label}: finish chunk より前に usage chunk: {p}"
            );
            let u = &p["usage"];
            let input = u["prompt_tokens"]
                .as_u64()
                .unwrap_or_else(|| panic!("{label}: prompt_tokens が無い: {p}"));
            let output = u["completion_tokens"]
                .as_u64()
                .unwrap_or_else(|| panic!("{label}: completion_tokens が無い: {p}"));
            assert_eq!(
                u["total_tokens"].as_u64(),
                Some(input + output),
                "{label}: total_tokens が合わない: {p}"
            );
            usage = Some((input, output));
            continue;
        }
        assert_eq!(choices.len(), 1, "{label}: choices が 1 個でない: {p}");
        let delta = &choices[0]["delta"];
        if choices[0]["finish_reason"].is_null() {
            assert!(
                !seen_finish,
                "{label}: finish chunk の後に delta chunk: {p}"
            );
            if let Some(c) = delta["content"].as_str() {
                text.push_str(c);
            }
        } else {
            finish_count += 1;
            seen_finish = true;
            finish = choices[0]["finish_reason"]
                .as_str()
                .unwrap_or_else(|| panic!("{label}: finish_reason が文字列でない: {p}"))
                .to_string();
            assert_eq!(
                delta,
                &json!({}),
                "{label}: finish chunk の delta が空でない: {p}"
            );
        }
    }
    assert_eq!(finish_count, 1, "{label}: finish chunk が 1 個でない");
    let (input_tokens, output_tokens) =
        usage.unwrap_or_else(|| panic!("{label}: usage chunk が無い (include_usage)"));
    Summary {
        text,
        input_tokens,
        output_tokens,
        stop: finish,
    }
}

/// OpenAI completions SSE: text delta* → finish chunk → (usage chunk) → [DONE]。
fn check_openai_completions(body: &str, label: &str) -> Summary {
    let evs = parse_sse(body, label);
    assert!(
        evs.iter().all(|e| e.event.is_none()),
        "{label}: OpenAI SSE に event: 行がある: {evs:?}"
    );
    assert_eq!(
        evs.last().map(|e| e.data.as_str()),
        Some("[DONE]"),
        "{label}: 最終イベントが [DONE] でない"
    );
    assert_eq!(
        evs.iter().filter(|e| e.data == "[DONE]").count(),
        1,
        "{label}: [DONE] が 1 回でない"
    );
    let payloads: Vec<Value> = evs[..evs.len() - 1]
        .iter()
        .map(|e| json_data(e, label))
        .collect();
    assert!(!payloads.is_empty(), "{label}: chunk が無い");
    for p in &payloads {
        assert_eq!(
            p["object"], "text_completion",
            "{label}: object が text_completion でない: {p}"
        );
    }
    let mut text = String::new();
    let (mut finish_count, mut finish) = (0usize, String::new());
    let mut usage: Option<(u64, u64)> = None;
    let mut seen_finish = false;
    for (i, p) in payloads.iter().enumerate() {
        let choices = p["choices"]
            .as_array()
            .unwrap_or_else(|| panic!("{label}: choices が配列でない: {p}"));
        if choices.is_empty() {
            assert_eq!(
                i,
                payloads.len() - 1,
                "{label}: usage chunk が最後でない: {p}"
            );
            assert!(
                seen_finish,
                "{label}: finish chunk より前に usage chunk: {p}"
            );
            let u = &p["usage"];
            let input = u["prompt_tokens"]
                .as_u64()
                .unwrap_or_else(|| panic!("{label}: prompt_tokens が無い: {p}"));
            let output = u["completion_tokens"]
                .as_u64()
                .unwrap_or_else(|| panic!("{label}: completion_tokens が無い: {p}"));
            assert_eq!(
                u["total_tokens"].as_u64(),
                Some(input + output),
                "{label}: total_tokens が合わない: {p}"
            );
            usage = Some((input, output));
            continue;
        }
        assert_eq!(choices.len(), 1, "{label}: choices が 1 個でない: {p}");
        if choices[0]["finish_reason"].is_null() {
            assert!(
                !seen_finish,
                "{label}: finish chunk の後に delta chunk: {p}"
            );
            text.push_str(
                choices[0]["text"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: text が文字列でない: {p}")),
            );
        } else {
            finish_count += 1;
            seen_finish = true;
            finish = choices[0]["finish_reason"]
                .as_str()
                .unwrap_or_else(|| panic!("{label}: finish_reason が文字列でない: {p}"))
                .to_string();
            assert_eq!(
                choices[0]["text"], "",
                "{label}: finish chunk の text が空でない: {p}"
            );
        }
    }
    assert_eq!(finish_count, 1, "{label}: finish chunk が 1 個でない");
    let (input_tokens, output_tokens) =
        usage.unwrap_or_else(|| panic!("{label}: usage chunk が無い (include_usage)"));
    Summary {
        text,
        input_tokens,
        output_tokens,
        stop: finish,
    }
}

fn ollama_text(route: Route, v: &Value) -> String {
    match route {
        Route::OllamaChat => v["message"]["content"]
            .as_str()
            .unwrap_or_else(|| panic!("ollama/chat: message.content が文字列でない: {v}"))
            .to_string(),
        Route::OllamaGenerate => v["response"]
            .as_str()
            .unwrap_or_else(|| panic!("ollama/generate: response が文字列でない: {v}"))
            .to_string(),
        _ => unreachable!(),
    }
}

/// Ollama NDJSON: `done: false` の行が本文、最終行だけ `done: true` でカウンタ。
fn check_ollama(route: Route, body: &str, label: &str) -> Summary {
    let vals = parse_ndjson(body, label);
    assert!(!vals.is_empty(), "{label}: 行が無い");
    for (i, v) in vals.iter().enumerate() {
        let done = v["done"]
            .as_bool()
            .unwrap_or_else(|| panic!("{label}: done が bool でない: {v}"));
        if i + 1 == vals.len() {
            assert!(done, "{label}: 最終行の done が true でない: {v}");
        } else {
            assert!(!done, "{label}: 中間行の done が false でない: {v}");
        }
    }
    let last = &vals[vals.len() - 1];
    let mut text = String::new();
    for v in &vals[..vals.len() - 1] {
        text.push_str(&ollama_text(route, v));
    }
    assert_eq!(
        ollama_text(route, last),
        "",
        "{label}: 最終行の本文が空でない: {last}"
    );
    let input_tokens = last["prompt_eval_count"]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}: prompt_eval_count が無い: {last}"));
    let output_tokens = last["eval_count"]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}: eval_count が無い: {last}"));
    for key in [
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
    ] {
        assert!(
            last[key].as_u64().is_some(),
            "{label}: {key} が数値でない: {last}"
        );
    }
    let stop = last["done_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("{label}: done_reason が無い: {last}"))
        .to_string();
    Summary {
        text,
        input_tokens,
        output_tokens,
        stop,
    }
}

/// 非ストリーミング応答をスタイル別に抽出する。
fn nonstream_summary(route: Route, v: &Value) -> Summary {
    match route.style() {
        Style::Anthropic => {
            let text: String = v["content"]
                .as_array()
                .unwrap_or_else(|| panic!("anthropic: content が配列でない: {v}"))
                .iter()
                .filter(|b| b["type"] == "text")
                .map(|b| b["text"].as_str().unwrap_or_default())
                .collect();
            Summary {
                text,
                input_tokens: v["usage"]["input_tokens"].as_u64().unwrap(),
                output_tokens: v["usage"]["output_tokens"].as_u64().unwrap(),
                stop: v["stop_reason"].as_str().unwrap().to_string(),
            }
        }
        Style::OpenAi => {
            let (text, stop) = if route == Route::OpenAiChat {
                (
                    v["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or_else(|| panic!("openai/chat: content が文字列でない: {v}"))
                        .to_string(),
                    v["choices"][0]["finish_reason"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                )
            } else {
                (
                    v["choices"][0]["text"]
                        .as_str()
                        .unwrap_or_else(|| panic!("openai/completions: text が文字列でない: {v}"))
                        .to_string(),
                    v["choices"][0]["finish_reason"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                )
            };
            Summary {
                text,
                input_tokens: v["usage"]["prompt_tokens"].as_u64().unwrap(),
                output_tokens: v["usage"]["completion_tokens"].as_u64().unwrap(),
                stop,
            }
        }
        Style::Ollama => Summary {
            text: ollama_text(route, v),
            input_tokens: v["prompt_eval_count"].as_u64().unwrap(),
            output_tokens: v["eval_count"].as_u64().unwrap(),
            stop: v["done_reason"].as_str().unwrap().to_string(),
        },
    }
}

fn check_stream(route: Route, body: &str, label: &str) -> Summary {
    match route.style() {
        Style::Anthropic => check_anthropic(body, label),
        Style::OpenAi if route == Route::OpenAiChat => check_openai_chat(body, label),
        Style::OpenAi => check_openai_completions(body, label),
        Style::Ollama => check_ollama(route, body, label),
    }
}

// ---------------------------------------------------------------------------
// 1 ケース分の検査
// ---------------------------------------------------------------------------

async fn run_case(route: Route, case: Case) {
    let label = format!("{} / {}", route.label(), case.label());

    // ストリーム
    let addr = serve(engine_for(case)).await;
    let streamed = post(addr, route.path(), &request_body(route, case, true)).await;
    assert_eq!(
        streamed.status,
        200,
        "{label}: ストリームが 200 でない: {:?}",
        String::from_utf8_lossy(&streamed.body)
    );
    let stream_text = String::from_utf8(streamed.body.clone())
        .unwrap_or_else(|e| panic!("{label}: ストリーム本文が UTF-8 でない: {e}"));
    let got = check_stream(route, &stream_text, &label);

    // 非ストリーム (新しい Engine = 同じ初期状態)
    let addr = serve(engine_for(case)).await;
    let plain = post(addr, route.path(), &request_body(route, case, false)).await;
    assert_eq!(
        plain.status,
        200,
        "{label}: 非ストリームが 200 でない: {:?}",
        String::from_utf8_lossy(&plain.body)
    );
    let plain_v: Value = serde_json::from_slice(&plain.body)
        .unwrap_or_else(|e| panic!("{label}: 非ストリームが JSON でない ({e})"));
    let want = nonstream_summary(route, &plain_v);

    // パリティ
    assert_eq!(
        got.text, want.text,
        "{label}: 連結 delta と非ストリーム本文が違う"
    );
    assert_eq!(
        got.input_tokens, want.input_tokens,
        "{label}: input トークン数が非ストリームと違う (stream = {got:?}, plain = {want:?})"
    );
    assert_eq!(
        got.output_tokens, want.output_tokens,
        "{label}: output トークン数が非ストリームと違う (stream = {got:?}, plain = {want:?})"
    );
    assert_eq!(
        got.stop, want.stop,
        "{label}: 停止理由が非ストリームと違う (stream = {got:?}, plain = {want:?})"
    );

    // 停止理由がシナリオどおりか (Anthropic 表記をスタイルの表記へ写す)。
    if let Some(expect) = case.expect_anthropic_stop() {
        let want_style = match route.style() {
            Style::Anthropic => expect,
            _ if expect == "max_tokens" => "length",
            _ => "stop",
        };
        assert_eq!(
            got.stop, want_style,
            "{label}: 停止理由が期待と違う (got = {}, expect = {})",
            got.stop, want_style
        );
    }
}

async fn run_route(route: Route) {
    for case in Case::ALL {
        run_case(route, case).await;
    }
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_messages_stream_wire_is_well_formed() {
    run_route(Route::AnthropicMessages).await;
}

#[tokio::test]
async fn openai_chat_stream_wire_is_well_formed() {
    run_route(Route::OpenAiChat).await;
}

#[tokio::test]
async fn openai_completions_stream_wire_is_well_formed() {
    run_route(Route::OpenAiCompletions).await;
}

#[tokio::test]
async fn ollama_chat_stream_wire_is_well_formed() {
    run_route(Route::OllamaChat).await;
}

#[tokio::test]
async fn ollama_generate_stream_wire_is_well_formed() {
    run_route(Route::OllamaGenerate).await;
}
