//! Task 3774: `max_tokens` とコンテキスト上限の境界を API スタイル横断で固定する。
//!
//! 対象は 5 経路:
//! - `/v1/chat/completions` (openai chat)
//! - `/v1/completions`      (openai legacy completions)
//! - `/v1/messages`         (anthropic)
//! - `/api/chat`            (ollama chat)
//! - `/api/generate`        (ollama generate)
//!
//! 各ケースで streaming / non-streaming の両方を叩き、次を突き合わせる:
//! - HTTP ステータス (境界超過は 4xx、受理時は 200)
//! - finish reason (`length` / `max_tokens`)
//! - 生成トークン数と usage の入力・出力カウント
//! - 応答本文 (streaming と non-streaming で同一)
//! - リクエスト後のスロット / キューのカウンタが idle に戻ること
//!
//! スタイル固有の差は「意図的な差」として、期待値をスタイルごとに明示する:
//! - finish reason の語彙 (Anthropic は `max_tokens`、他は `length`)
//! - Ollama の `options.num_predict` は非正値を「未指定」として既定上限へ倒す
//!   (Ollama 自身の意味論。OpenAI / Anthropic は 0 を prefill のみ、負値は 400)
//! - プロンプト長超過は non-streaming では 4xx、streaming では HTTP 200 の
//!   エラーイベント (ヘッダ送出後に 4xx へ変更できないため)
//!
//! CPU のみ・モデルファイル不要 (コンテキスト長を固定したテスト用モデル)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::tool_tokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// スタイル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Style {
    OpenAiChat,
    OpenAiCompl,
    Anthropic,
    OllamaChat,
    OllamaGen,
}

const STYLES: [Style; 5] = [
    Style::OpenAiChat,
    Style::OpenAiCompl,
    Style::Anthropic,
    Style::OllamaChat,
    Style::OllamaGen,
];

impl Style {
    fn uri(self) -> &'static str {
        match self {
            Style::OpenAiChat => "/v1/chat/completions",
            Style::OpenAiCompl => "/v1/completions",
            Style::Anthropic => "/v1/messages",
            Style::OllamaChat => "/api/chat",
            Style::OllamaGen => "/api/generate",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Style::OpenAiChat => "openai_chat",
            Style::OpenAiCompl => "openai_completions",
            Style::Anthropic => "anthropic",
            Style::OllamaChat => "ollama_chat",
            Style::OllamaGen => "ollama_generate",
        }
    }

    fn is_ollama(self) -> bool {
        matches!(self, Style::OllamaChat | Style::OllamaGen)
    }

    fn is_openai(self) -> bool {
        matches!(self, Style::OpenAiChat | Style::OpenAiCompl)
    }

    /// `max_tokens` で打ち切られたときの finish reason 語彙。
    fn length_reason(self) -> &'static str {
        match self {
            Style::Anthropic => "max_tokens",
            _ => "length",
        }
    }

    /// 出力トークン数を載せる usage フィールド名 (報告用)。
    fn output_field(self) -> &'static str {
        match self {
            Style::OpenAiChat | Style::OpenAiCompl => "completion_tokens",
            Style::Anthropic => "output_tokens",
            Style::OllamaChat | Style::OllamaGen => "eval_count",
        }
    }
}

// ---------------------------------------------------------------------------
// テスト用モデル / アプリ
// ---------------------------------------------------------------------------

/// EOS を決して出さない決定論モデル。`context` を小さく固定できる。
/// forward 1 回 = 1 トークン (prefill も 1 回) で、常に id 1 (`t1`) を選ぶ。
struct CtxModel {
    ctx: usize,
}

impl Model for CtxModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[12]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let mut logits = vec![0.0f32; 64];
        logits[1] = 5.0;
        logits[0] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

/// 1 リクエストごとに使い捨てるハーネス。カウンタ検査用に engine / scheduler を持つ。
struct Harness {
    app: Router,
    state: Arc<AppState>,
}

impl Harness {
    fn new(ctx: usize) -> Self {
        let tok = tool_tokenizer().expect("tool tokenizer");
        let engine = Engine::from_parts(Box::new(CtxModel { ctx }), tok, "denno-test", None);
        let info = EngineInfo::from_engine(&engine);
        let engine = Arc::new(Mutex::new(engine));
        let scheduler = Scheduler::spawn(engine.clone(), 8);
        let state = Arc::new(AppState {
            engine,
            info,
            api_key: None,
            scheduler,
            model_name: "denno-test".to_string(),
            model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
            default_repetition_penalty: None,
            temperature_cap: None,
        });
        Self {
            app: denno_server::router(state.clone()),
            state,
        }
    }

    /// スロット / キューが idle に戻っていることを確認する。
    fn assert_idle(&self, label: &str) {
        let busy = self.state.engine.lock().unwrap().slot_busy_count();
        let pending = self.state.scheduler.pending();
        let in_flight = self.state.scheduler.in_flight();
        assert_eq!(busy, 0, "{label}: KV スロットが残っている (busy={busy})");
        assert_eq!(
            pending, 0,
            "{label}: キューが残っている (pending={pending})"
        );
        assert_eq!(
            in_flight, 0,
            "{label}: in_flight が残っている ({in_flight})"
        );
    }
}

// ---------------------------------------------------------------------------
// リクエスト / 応答
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Mt {
    Omit,
    Value(i64),
}

fn body_for(style: Style, mt: Mt, stream: bool) -> Value {
    match style {
        Style::OpenAiChat => {
            let mut v = json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "temperature": 0.0,
                "stream": stream,
            });
            if let Mt::Value(x) = mt {
                v["max_tokens"] = json!(x);
            }
            if stream {
                v["stream_options"] = json!({"include_usage": true});
            }
            v
        }
        Style::OpenAiCompl => {
            let mut v = json!({
                "model": "denno-test",
                "prompt": "t0",
                "temperature": 0.0,
                "stream": stream,
            });
            if let Mt::Value(x) = mt {
                v["max_tokens"] = json!(x);
            }
            if stream {
                v["stream_options"] = json!({"include_usage": true});
            }
            v
        }
        Style::Anthropic => {
            let mut v = json!({
                "model": "denno-test",
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "t0"}],
                "stream": stream,
            });
            if let Mt::Value(x) = mt {
                v["max_tokens"] = json!(x);
            }
            v
        }
        Style::OllamaChat => {
            let mut opts = json!({"temperature": 0.0});
            if let Mt::Value(x) = mt {
                opts["num_predict"] = json!(x);
            }
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "stream": stream,
                "options": opts,
            })
        }
        Style::OllamaGen => {
            let mut opts = json!({"temperature": 0.0});
            if let Mt::Value(x) = mt {
                opts["num_predict"] = json!(x);
            }
            json!({
                "model": "denno-test",
                "prompt": "t0",
                "stream": stream,
                "options": opts,
            })
        }
    }
}

/// 1 リクエストの観測結果。
struct Resp {
    status: StatusCode,
    /// 生成本文 (streaming は delta の連結)。
    text: String,
    /// 生の finish reason (`length` / `max_tokens` / 空)。
    reason: String,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    /// 4xx / SSE エラーの error.type (OpenAI / Anthropic)。
    error_type: Option<String>,
    /// 4xx の `param` (OpenAI のみ)。
    error_param: Option<String>,
    /// 4xx / SSE エラーの message。
    error_message: Option<String>,
    /// OpenAI の `usage.total_tokens` (整合検査用)。
    total_tokens: Option<u64>,
}

fn data_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect()
}

fn anthropic_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending
                .take()
                .unwrap_or_else(|| v["type"].as_str().unwrap_or("").into());
            out.push((name, v));
        }
    }
    out
}

fn err_envelope(v: &Value) -> (Option<String>, Option<String>, Option<String>) {
    (
        v["error"]["type"].as_str().map(str::to_string),
        v["error"]["param"].as_str().map(str::to_string),
        v["error"]["message"].as_str().map(str::to_string),
    )
}

async fn send(h: &Harness, style: Style, mt: Mt, stream: bool) -> Resp {
    let body = body_for(style, mt, stream);
    let req = Request::builder()
        .method("POST")
        .uri(style.uri())
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = h.app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8_lossy(&bytes).into_owned();

    let mut r = Resp {
        status,
        text: String::new(),
        reason: String::new(),
        input_tokens: None,
        output_tokens: None,
        error_type: None,
        error_param: None,
        error_message: None,
        total_tokens: None,
    };

    if !status.is_success() {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            if style.is_openai() {
                let (t, p, m) = err_envelope(&v);
                r.error_type = t;
                r.error_param = p;
                r.error_message = m;
            } else if style == Style::Anthropic {
                r.error_type = v["error"]["type"].as_str().map(str::to_string);
                r.error_message = v["error"]["message"].as_str().map(str::to_string);
            } else {
                r.error_message = v["error"].as_str().map(str::to_string);
            }
        }
        return r;
    }

    match style {
        Style::OpenAiChat | Style::OpenAiCompl => {
            if stream {
                for v in data_lines(&raw) {
                    if let Some(err) = v.get("error") {
                        r.error_type = err["type"].as_str().map(str::to_string);
                        r.error_param = err["param"].as_str().map(str::to_string);
                        r.error_message = err["message"].as_str().map(str::to_string);
                        continue;
                    }
                    if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                        r.input_tokens = u["prompt_tokens"].as_u64();
                        r.output_tokens = u["completion_tokens"].as_u64();
                        r.total_tokens = u["total_tokens"].as_u64();
                    }
                    let choice = &v["choices"][0];
                    if style == Style::OpenAiChat {
                        r.text
                            .push_str(choice["delta"]["content"].as_str().unwrap_or(""));
                    } else {
                        r.text.push_str(choice["text"].as_str().unwrap_or(""));
                    }
                    if let Some(f) = choice["finish_reason"].as_str() {
                        r.reason = f.to_string();
                    }
                }
            } else {
                let v: Value = serde_json::from_str(&raw).expect("JSON 応答でない");
                let choice = &v["choices"][0];
                r.text = if style == Style::OpenAiChat {
                    choice["message"]["content"]
                        .as_str()
                        .unwrap_or("")
                        .to_string()
                } else {
                    choice["text"].as_str().unwrap_or("").to_string()
                };
                r.reason = choice["finish_reason"].as_str().unwrap_or("").to_string();
                r.input_tokens = v["usage"]["prompt_tokens"].as_u64();
                r.output_tokens = v["usage"]["completion_tokens"].as_u64();
                r.total_tokens = v["usage"]["total_tokens"].as_u64();
            }
        }
        Style::Anthropic => {
            if stream {
                for (ty, ev) in anthropic_frames(&raw) {
                    if ty == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
                        r.text.push_str(ev["delta"]["text"].as_str().unwrap_or(""));
                    } else if ty == "message_start" {
                        r.input_tokens = ev["message"]["usage"]["input_tokens"].as_u64();
                    } else if ty == "message_delta" {
                        r.reason = ev["delta"]["stop_reason"]
                            .as_str()
                            .unwrap_or("")
                            .to_string();
                        r.output_tokens = ev["usage"]["output_tokens"].as_u64();
                    } else if ty == "error" {
                        r.error_type = ev["error"]["type"].as_str().map(str::to_string);
                        r.error_message = ev["error"]["message"].as_str().map(str::to_string);
                    }
                }
            } else {
                let v: Value = serde_json::from_str(&raw).expect("JSON 応答でない");
                r.text = v["content"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter(|b| b["type"] == "text")
                            .map(|b| b["text"].as_str().unwrap_or(""))
                            .collect()
                    })
                    .unwrap_or_default();
                r.reason = v["stop_reason"].as_str().unwrap_or("").to_string();
                r.input_tokens = v["usage"]["input_tokens"].as_u64();
                r.output_tokens = v["usage"]["output_tokens"].as_u64();
            }
        }
        Style::OllamaChat | Style::OllamaGen => {
            if stream {
                for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                    let Ok(v) = serde_json::from_str::<Value>(line) else {
                        continue;
                    };
                    if let Some(e) = v["error"].as_str() {
                        r.error_message = Some(e.to_string());
                        continue;
                    }
                    if v["done"].as_bool().unwrap_or(false) {
                        r.reason = v["done_reason"].as_str().unwrap_or("").to_string();
                        r.input_tokens = v["prompt_eval_count"].as_u64();
                        r.output_tokens = v["eval_count"].as_u64();
                    } else if style == Style::OllamaChat {
                        r.text
                            .push_str(v["message"]["content"].as_str().unwrap_or(""));
                    } else {
                        r.text.push_str(v["response"].as_str().unwrap_or(""));
                    }
                }
            } else {
                let v: Value = serde_json::from_str(&raw).expect("JSON 応答でない");
                if let Some(e) = v["error"].as_str() {
                    r.error_message = Some(e.to_string());
                } else {
                    r.text = if style == Style::OllamaChat {
                        v["message"]["content"].as_str().unwrap_or("").to_string()
                    } else {
                        v["response"].as_str().unwrap_or("").to_string()
                    };
                    r.reason = v["done_reason"].as_str().unwrap_or("").to_string();
                    r.input_tokens = v["prompt_eval_count"].as_u64();
                    r.output_tokens = v["eval_count"].as_u64();
                }
            }
        }
    }
    r
}

/// 各スタイルのプロンプト・トークン数 (max_tokens=0 の usage から測る)。
async fn prompt_tokens(style: Style) -> u64 {
    let h = Harness::new(512);
    let r = send(&h, style, Mt::Value(0), false).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "{}: 計測が 200 でない",
        style.name()
    );
    r.input_tokens
        .unwrap_or_else(|| panic!("{}: input tokens が取れない", style.name()))
}

// ---------------------------------------------------------------------------
// ケース
// ---------------------------------------------------------------------------

/// 1 ケース分の期待値 (スタイルごとに差し替え可能な部分は closure で与える)。
struct Expect {
    status: StatusCode,
    out_tokens: u64,
    reason: Option<&'static str>,
    text_nonempty: bool,
    /// 4xx / SSE エラーのとき message に含まれるべき語。
    error_contains: Option<&'static str>,
}

async fn check_case(
    label: &str,
    style: Style,
    ctx: usize,
    mt: Mt,
    expect: Expect,
    want_input: u64,
) {
    let h = Harness::new(ctx);
    let ns = send(&h, style, mt, false).await;
    h.assert_idle(&format!("{label} [{}] non-stream", style.name()));

    let h2 = Harness::new(ctx);
    let st = send(&h2, style, mt, true).await;
    h2.assert_idle(&format!("{label} [{}] stream", style.name()));

    // 1) HTTP ステータス (streaming の 4xx はヘッダ送出後なので 200 + error event)
    assert_eq!(
        ns.status,
        expect.status,
        "{label} [{}]: non-stream status (body message = {:?})",
        style.name(),
        ns.error_message
    );
    if expect.status == StatusCode::OK {
        assert_eq!(
            st.status,
            StatusCode::OK,
            "{label} [{}]: stream status",
            style.name()
        );
    } else {
        // プロンプト長超過はストリーム開始後にエンジンが判定するため、
        // ヘッダは 200 のまま error イベントで通知する。max_tokens の負値など
        // ハンドラ入口の検証はストリームでも 4xx のまま。
        let want = if expect.error_contains == Some("prompt") {
            StatusCode::OK
        } else {
            expect.status
        };
        assert_eq!(
            st.status,
            want,
            "{label} [{}]: stream status (body message = {:?})",
            style.name(),
            st.error_message
        );
    }

    if expect.status == StatusCode::OK {
        // 2) finish reason
        let want_reason = expect.reason.expect("OK ケースは reason 必須");
        assert_eq!(
            ns.reason,
            want_reason,
            "{label} [{}]: non-stream finish reason",
            style.name()
        );
        assert_eq!(
            st.reason,
            want_reason,
            "{label} [{}]: stream finish reason",
            style.name()
        );

        // 3) 生成トークン数と usage
        assert_eq!(
            ns.output_tokens,
            Some(expect.out_tokens),
            "{label} [{}]: non-stream {} (usage = {:?})",
            style.name(),
            style.output_field(),
            ns.output_tokens
        );
        assert_eq!(
            st.output_tokens,
            Some(expect.out_tokens),
            "{label} [{}]: stream {} (usage = {:?})",
            style.name(),
            style.output_field(),
            st.output_tokens
        );
        assert_eq!(
            ns.input_tokens,
            Some(want_input),
            "{label} [{}]: non-stream input tokens",
            style.name()
        );
        assert_eq!(
            st.input_tokens,
            Some(want_input),
            "{label} [{}]: stream input tokens",
            style.name()
        );
        if style.is_openai() {
            // OpenAI の total は prompt + completion に一致する。
            for (mode, r) in [("non-stream", &ns), ("stream", &st)] {
                assert_eq!(
                    r.total_tokens,
                    Some(want_input + expect.out_tokens),
                    "{label} [{}]: {mode} total_tokens の整合",
                    style.name()
                );
            }
        }

        // 4) 本文 (空 / 非空) と stream / non-stream の一致
        assert_eq!(
            ns.text.is_empty(),
            !expect.text_nonempty,
            "{label} [{}]: 本文の有無 (text = {:?})",
            style.name(),
            ns.text
        );
        assert_eq!(
            st.text,
            ns.text,
            "{label} [{}]: stream と non-stream の本文が違う",
            style.name()
        );
    } else {
        // 5) 4xx / SSE エラーの中身
        let needle = expect.error_contains.expect("エラーケースは needle 必須");
        let ns_msg = ns
            .error_message
            .as_deref()
            .unwrap_or_else(|| panic!("{label} [{}]: non-stream error message 無し", style.name()));
        assert!(
            ns_msg.contains(needle),
            "{label} [{}]: non-stream error message に {:?} が無い: {ns_msg}",
            style.name(),
            needle
        );
        let st_msg = st
            .error_message
            .as_deref()
            .unwrap_or_else(|| panic!("{label} [{}]: stream error message 無し", style.name()));
        assert!(
            st_msg.contains(needle),
            "{label} [{}]: stream error message に {:?} が無い: {st_msg}",
            style.name(),
            needle
        );
        if !style.is_ollama() {
            assert_eq!(
                ns.error_type.as_deref(),
                Some("invalid_request_error"),
                "{label} [{}]: non-stream error.type",
                style.name()
            );
            assert_eq!(
                st.error_type.as_deref(),
                Some("invalid_request_error"),
                "{label} [{}]: stream error.type",
                style.name()
            );
        }
        // OpenAI の負値 max_tokens は param でフィールドを名指しする。
        if style.is_openai() && label == "max_tokens_negative" {
            assert_eq!(
                ns.error_param.as_deref(),
                Some("max_tokens"),
                "{label} [{}]: error.param",
                style.name()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

/// max_tokens = 0: OpenAI / Anthropic は prefill のみ (0 トークン)。
/// Ollama は num_predict の非正値を「未指定」として既定上限へ倒す (意図的な差)。
#[tokio::test]
async fn max_tokens_zero() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        let ctx = p + 8;
        let expect = if style.is_ollama() {
            // 既定 1024 が残りコンテキスト 8 にクランプされる。
            Expect {
                status: StatusCode::OK,
                out_tokens: 8,
                reason: Some(style.length_reason()),
                text_nonempty: true,
                error_contains: None,
            }
        } else {
            Expect {
                status: StatusCode::OK,
                out_tokens: 0,
                reason: Some(style.length_reason()),
                text_nonempty: false,
                error_contains: None,
            }
        };
        check_case(
            "max_tokens_zero",
            style,
            ctx,
            Mt::Value(0),
            expect,
            p as u64,
        )
        .await;
    }
}

/// max_tokens = 1: ちょうど 1 トークンで `length` / `max_tokens`。
#[tokio::test]
async fn max_tokens_one() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        check_case(
            "max_tokens_one",
            style,
            p + 8,
            Mt::Value(1),
            Expect {
                status: StatusCode::OK,
                out_tokens: 1,
                reason: Some(style.length_reason()),
                text_nonempty: true,
                error_contains: None,
            },
            p as u64,
        )
        .await;
    }
}

/// max_tokens = -1: OpenAI / Anthropic は 400。Ollama は未指定扱い (意図的な差)。
#[tokio::test]
async fn max_tokens_negative() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        let ctx = p + 8;
        if style.is_ollama() {
            check_case(
                "max_tokens_negative",
                style,
                ctx,
                Mt::Value(-1),
                Expect {
                    status: StatusCode::OK,
                    out_tokens: 8,
                    reason: Some(style.length_reason()),
                    text_nonempty: true,
                    error_contains: None,
                },
                p as u64,
            )
            .await;
        } else {
            check_case(
                "max_tokens_negative",
                style,
                ctx,
                Mt::Value(-1),
                Expect {
                    status: StatusCode::BAD_REQUEST,
                    out_tokens: 0,
                    reason: None,
                    text_nonempty: false,
                    error_contains: Some("max_tokens"),
                },
                p as u64,
            )
            .await;
        }
    }
}

/// max_tokens 未指定: 既定 1024 が残りコンテキストへクランプされる。
#[tokio::test]
async fn max_tokens_missing() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        check_case(
            "max_tokens_missing",
            style,
            p + 8,
            Mt::Omit,
            Expect {
                status: StatusCode::OK,
                out_tokens: 8,
                reason: Some(style.length_reason()),
                text_nonempty: true,
                error_contains: None,
            },
            p as u64,
        )
        .await;
    }
}

/// max_tokens = i64::MAX: 4096 へ clamp 後、残りコンテキストへクランプ。
#[tokio::test]
async fn max_tokens_huge() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        check_case(
            "max_tokens_huge",
            style,
            p + 8,
            Mt::Value(i64::MAX),
            Expect {
                status: StatusCode::OK,
                out_tokens: 8,
                reason: Some(style.length_reason()),
                text_nonempty: true,
                error_contains: None,
            },
            p as u64,
        )
        .await;
    }
}

/// プロンプトがちょうどコンテキスト長: 残り 0 なので 0 トークン。
#[tokio::test]
async fn prompt_exactly_at_context() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        check_case(
            "prompt_exactly_at_context",
            style,
            p,
            Mt::Value(1),
            Expect {
                status: StatusCode::OK,
                out_tokens: 0,
                reason: Some(style.length_reason()),
                text_nonempty: false,
                error_contains: None,
            },
            p as u64,
        )
        .await;
    }
}

/// プロンプトが 1 トークン下: max_tokens 5 でも残り 1 で打ち切る。
#[tokio::test]
async fn prompt_one_under_context() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        check_case(
            "prompt_one_under_context",
            style,
            p + 1,
            Mt::Value(5),
            Expect {
                status: StatusCode::OK,
                out_tokens: 1,
                reason: Some(style.length_reason()),
                text_nonempty: true,
                error_contains: None,
            },
            p as u64,
        )
        .await;
    }
}

/// プロンプトが 1 トークン上: 4xx (streaming は 200 + error event)。
#[tokio::test]
async fn prompt_one_over_context() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        check_case(
            "prompt_one_over_context",
            style,
            p - 1,
            Mt::Value(1),
            Expect {
                status: StatusCode::BAD_REQUEST,
                out_tokens: 0,
                reason: None,
                text_nonempty: false,
                error_contains: Some("prompt"),
            },
            p as u64,
        )
        .await;
    }
}

/// prompt + max_tokens が上限を超える: 残り 3 へクランプして 3 トークン。
#[tokio::test]
async fn prompt_plus_max_tokens_over_context() {
    for style in STYLES {
        let p = prompt_tokens(style).await as usize;
        check_case(
            "prompt_plus_max_tokens_over_context",
            style,
            p + 3,
            Mt::Value(10),
            Expect {
                status: StatusCode::OK,
                out_tokens: 3,
                reason: Some(style.length_reason()),
                text_nonempty: true,
                error_contains: None,
            },
            p as u64,
        )
        .await;
    }
}
