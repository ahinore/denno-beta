//! task 3331: denno-server の Unicode 正規化 / ゼロ幅文字 / RTL マーク /
//! 不正 JSON 孤立サロゲート / 4 バイト絵文字の監査。
//!
//! 対象 (3 プロトコル、生成を受ける全 JSON 経路):
//!
//! - Anthropic: `POST /v1/messages`, `POST /v1/messages/count_tokens`
//! - OpenAI:    `POST /v1/chat/completions`, `POST /v1/completions`
//! - Ollama:    `POST /api/chat`, `POST /api/generate`, `POST /api/show`
//!
//! 固定する外部契約:
//!
//! 1. プロンプトにゼロ幅結合子 (ZWJ/ZWSP/ZWNJ/WORD JOINER/ZWNBSP) / RTL・LTR
//!    マークと上書き (RLM/LRM/RLO/LRO/PDF) / 結合文字 / 4 バイト絵文字を入れても
//!    全経路が 200 で受理し、応答は妥当な JSON / SSE / NDJSON のまま。
//!    応答に U+FFFD は出ない (サーバー側で文字化けしない)。
//! 2. `/v1/completions` の `echo: true` はプロンプトを 1 文字も変えずに返す。
//!    = JSON デコード後に文字列が壊れていないことを直接観測できる。
//!    4 バイト絵文字は生 UTF-8 でも `\uXXXX` サロゲート対でも同じ文字列に
//!    デコードされる (count_tokens が一致する)。
//! 3. 孤立サロゲートの `\uXXXX` エスケープ (`\uD800` 単独 / `\uDC00` 単独 /
//!    対にならない先行 + 非後続 / 途中で切れた対) は、全経路で
//!    プロトコル別の封筒を持つ 400 になる (本文デコードエラー)。
//!    入力は反射せず、制御文字も漏らさない。
//! 4. 生の WTF-8 サロゲートバイト列 (ED A0 80) は不正 UTF-8 として 400。
//! 5. ゼロ幅文字だけのプロンプトは「空」ではない (400 にしない)。
//! 6. ゼロ幅文字 / RTL 上書きを混ぜたモデル名は canonical 名に一致しない
//!    (ホモグリフ密輸で別モデル扱いにならない)。前後の ASCII 空白だけは無視する。
//!
//! GPU / ネットワーク不要。ダミーモデル + 決定的トークナイザのみ。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const BODY_LIMIT: usize = 64 * 1024;

/// U+FFFD の UTF-8 表現。
const FFFD: &[u8] = &[0xEF, 0xBF, 0xBD];

/// 監査対象のプロンプト。末尾は非空白にする (実装が末尾空白を trim し得るため)。
///
/// - CJK / 4 バイト絵文字 (U+1F600, U+1F389, U+1D11E, U+20000)
/// - ZWJ 連結の家族絵文字 / ZWSP / ZWNJ / WORD JOINER / ZWNBSP (BOM と同じ符号点)
/// - RLM / LRM / RLO / LRO / PDF (双方向制御)
/// - 結合文字 (e + U+0301, か + U+3099) とハングル字母
/// - 生の `\r\n` / `\t` / NUL は JSON デコードで制御文字として残る
const NASTY: &str = "天気予報😀🎉𝄞\u{20000} 👨\u{200D}👩\u{200D}👧\u{200D}👦 \
a\u{200B}b\u{200C}c\u{2060}d\u{FEFF}e \u{200F}שלום\u{202E}abc\u{202C}\u{200E}xyz \
e\u{0301}か\u{3099}한글 \u{0}\u{7}\u{1b} tab\there 終";

/// ゼロ幅文字だけで構成したプロンプト (空白も ASCII 空白も含まない)。
const ZERO_WIDTH_ONLY: &str = "\u{200B}\u{200C}\u{200D}\u{2060}\u{FEFF}";

/// ダミーモデルのコンテキスト長 (64) に収まる短い版。system + messages へ
/// 二重に入れても溢れない。ゼロ幅 / RTL / 4 バイト絵文字 / 結合文字は維持する。
const SHORT_NASTY: &str =
    "😀👨\u{200D}👩\u{200D}👧 \u{200F}שלום\u{202E}abc\u{202C} e\u{0301}\u{200B}x";

// ---------------------------------------------------------------------------
// プロトコルと経路
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

/// 生成 / トークン計数の JSON 経路。
#[derive(Clone, Copy, Debug)]
struct Endpoint {
    uri: &'static str,
    proto: Proto,
    /// `PROMPT` を差し込む本文テンプレート。`PROMPT` は JSON 文字列の中身
    /// (エスケープ済み) として置換する。
    template: &'static str,
    /// ストリーム版テンプレート (None ならストリーム非対応の経路)。
    stream_template: Option<&'static str>,
    /// プロンプトを直接観測できる経路 (`echo: true` の /v1/completions)。
    echoes_prompt: bool,
}

const ENDPOINTS: [Endpoint; 6] = [
    Endpoint {
        uri: "/v1/messages",
        proto: Proto::Anthropic,
        template: r#"{"model":"denno-test","max_tokens":16,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"PROMPT"}]}"#,
        stream_template: Some(
            r#"{"model":"denno-test","max_tokens":16,"temperature":0.0,"stream":true,"messages":[{"role":"user","content":"PROMPT"}]}"#,
        ),
        echoes_prompt: false,
    },
    Endpoint {
        uri: "/v1/messages/count_tokens",
        proto: Proto::Anthropic,
        template: r#"{"model":"denno-test","max_tokens":16,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"PROMPT"}]}"#,
        stream_template: None,
        echoes_prompt: false,
    },
    Endpoint {
        uri: "/v1/chat/completions",
        proto: Proto::OpenAi,
        template: r#"{"model":"denno-test","max_tokens":16,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"PROMPT"}]}"#,
        stream_template: Some(
            r#"{"model":"denno-test","max_tokens":16,"temperature":0.0,"stream":true,"messages":[{"role":"user","content":"PROMPT"}]}"#,
        ),
        echoes_prompt: false,
    },
    Endpoint {
        uri: "/v1/completions",
        proto: Proto::OpenAi,
        template: r#"{"model":"denno-test","prompt":"PROMPT","max_tokens":16,"temperature":0.0,"stream":false,"echo":true}"#,
        stream_template: Some(
            r#"{"model":"denno-test","prompt":"PROMPT","max_tokens":16,"temperature":0.0,"stream":true,"echo":true}"#,
        ),
        echoes_prompt: true,
    },
    Endpoint {
        uri: "/api/chat",
        proto: Proto::Ollama,
        template: r#"{"model":"denno-test","stream":false,"messages":[{"role":"user","content":"PROMPT"}],"options":{"temperature":0.0,"num_predict":16}}"#,
        stream_template: Some(
            r#"{"model":"denno-test","stream":true,"messages":[{"role":"user","content":"PROMPT"}],"options":{"temperature":0.0,"num_predict":16}}"#,
        ),
        echoes_prompt: false,
    },
    Endpoint {
        uri: "/api/generate",
        proto: Proto::Ollama,
        template: r#"{"model":"denno-test","prompt":"PROMPT","stream":false,"options":{"temperature":0.0,"num_predict":16}}"#,
        stream_template: Some(
            r#"{"model":"denno-test","prompt":"PROMPT","stream":true,"options":{"temperature":0.0,"num_predict":16}}"#,
        ),
        echoes_prompt: false,
    },
];

impl Proto {
    /// 400 応答の封筒を検証し、メッセージ文字列を返す。
    fn assert_body_error(self, reply: &Reply, label: &str) -> String {
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );
        assert!(
            reply.content_type().starts_with("application/json"),
            "{label}: content-type: {}",
            reply.content_type()
        );
        let v = reply
            .json()
            .unwrap_or_else(|| panic!("{label}: エラー本文が JSON でない: {}", reply.text()));
        let msg = match self {
            Proto::Anthropic => {
                assert_eq!(v["type"], "error", "{label}: {v}");
                assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::OpenAi => {
                assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::Ollama => v["error"]
                .as_str()
                .unwrap_or_else(|| panic!("{label}: error が文字列でない: {v}"))
                .to_string(),
        };
        assert!(!msg.is_empty(), "{label}: message が空");
        for leak in ["panicked", "unwrap()", "stack overflow", "src/"] {
            assert!(!msg.contains(leak), "{label}: 内部情報が漏れている: {msg}");
        }
        // 制御文字はそのまま返さない (タブのみ許容)。
        assert!(
            !msg.chars().any(|c| c.is_control() && c != '\t'),
            "{label}: 制御文字が漏れている: {msg:?}"
        );
        msg
    }
}

// ---------------------------------------------------------------------------
// App / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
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
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }

    fn content_type(&self) -> &str {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }

    fn assert_no_replacement(&self, what: &str) {
        assert!(
            !self.body.windows(FFFD.len()).any(|w| w == FFFD),
            "{what}: 応答に U+FFFD (EF BF BD) が含まれる: {}",
            self.text()
        );
    }

    /// ワイヤに生の C0 制御文字 (LF 以外) が無いこと。
    fn assert_no_raw_c0(&self, what: &str) {
        for (i, &b) in self.body.iter().enumerate() {
            assert!(
                b == b'\n' || b >= 0x20,
                "{what}: 生の C0 制御文字 0x{b:02x} が位置 {i} に漏れている"
            );
        }
    }
}

async fn post(app: &Router, uri: &str, body: Vec<u8>, label: &str) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap_or_else(|e| panic!("{label}: リクエスト構築に失敗: {e}"));
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .unwrap_or_else(|e| panic!("{label}: ハンドラが応答しなかった: {e}"));
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

fn assert_ok(reply: &Reply, label: &str) {
    assert_eq!(
        reply.status,
        StatusCode::OK,
        "{label}: status {} body={}",
        reply.status,
        reply.text()
    );
    assert!(
        reply.content_type().starts_with("application/json"),
        "{label}: content-type: {}",
        reply.content_type()
    );
}

/// テンプレートの `PROMPT` を、JSON 文字列の中身として差し込む。
fn body_with_prompt(template: &str, prompt_json_inner: &str) -> Vec<u8> {
    assert!(
        template.contains("PROMPT"),
        "テンプレートに PROMPT が無い: {template}"
    );
    template.replace("PROMPT", prompt_json_inner).into_bytes()
}

/// 文字列を JSON 文字列リテラルの中身 (引用符なし) にする。
fn json_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).expect("JSON 文字列化");
    quoted[1..quoted.len() - 1].to_string()
}

// ---------------------------------------------------------------------------
// SSE / NDJSON の厳密パース
// ---------------------------------------------------------------------------

/// SSE をフレームへ分解し、フレーミング契約を検証する。
/// `event:` 行と `data:` 行だけを許し、コメント (`: ping`) は許容する。
fn parse_sse(resp: &Reply, what: &str) -> Vec<Value> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE のワイヤに CR が含まれる");
    assert!(text.ends_with("\n\n"), "{what}: SSE が空行で終わっていない");
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert!(
            !lines.iter().any(|l| l.is_empty()),
            "{what}: フレーム内に空行がある: {frame:?}"
        );
        if lines[0].starts_with(':') {
            assert_eq!(
                lines.len(),
                1,
                "{what}: コメントフレームが複数行: {frame:?}"
            );
            continue;
        }
        // event: 行 (Anthropic) があれば data: はその次。
        let data_line = if lines[0].starts_with("event: ") {
            assert_eq!(lines.len(), 2, "{what}: event フレームの行数: {frame:?}");
            lines[1]
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("{what}: event の次が data: でない: {frame:?}"))
        } else {
            assert_eq!(lines.len(), 1, "{what}: data フレームの行数: {frame:?}");
            lines[0]
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("{what}: data: で始まらない行: {frame:?}"))
        };
        if data_line == "[DONE]" {
            out.push(json!({"__done__": true}));
            continue;
        }
        let v: Value = serde_json::from_str(data_line)
            .unwrap_or_else(|e| panic!("{what}: SSE data が JSON でない ({e}): {frame:?}"));
        out.push(v);
    }
    assert!(!out.is_empty(), "{what}: SSE フレームが 0 個");
    out
}

/// NDJSON を行ごとに厳密に検査する。
fn parse_ndjson(resp: &Reply, what: &str) -> Vec<Value> {
    let text = resp.text();
    assert!(
        text.ends_with('\n'),
        "{what}: NDJSON が改行で終わっていない"
    );
    assert!(!text.contains('\r'), "{what}: NDJSON に CR が含まれる");
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        assert!(!line.is_empty(), "{what}: 空の NDJSON 行 (index {i})");
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("{what}: NDJSON 行 {i} が JSON でない ({e}): {line:?}"));
        out.push(v);
    }
    assert!(!out.is_empty(), "{what}: NDJSON 行が 0 個");
    out
}

// ---------------------------------------------------------------------------
// 1. ゼロ幅 / RTL / 4 バイト絵文字を含むプロンプトが全経路で通る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_width_bidi_emoji_prompt_is_accepted_on_every_endpoint() {
    let app = app();
    let prompt = json_inner(NASTY);

    for ep in ENDPOINTS {
        let label = format!("{} non-stream", ep.uri);
        let body = body_with_prompt(ep.template, &prompt);
        let reply = post(&app, ep.uri, body, &label).await;
        assert_ok(&reply, &label);
        reply.assert_no_replacement(&label);
        reply.assert_no_raw_c0(&label);
        let v = reply
            .json()
            .unwrap_or_else(|| panic!("{label}: 応答が JSON でない: {}", reply.text()));

        match ep.proto {
            Proto::Anthropic if ep.uri.ends_with("count_tokens") => {
                let n = v["input_tokens"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("{label}: input_tokens が数値でない: {v}"));
                assert!(n > 0, "{label}: input_tokens が 0: {v}");
            }
            Proto::Anthropic => {
                assert_eq!(v["type"], "message", "{label}: {v}");
                assert!(
                    v["usage"]["input_tokens"].as_u64().unwrap_or(0) > 0,
                    "{label}: {v}"
                );
            }
            Proto::OpenAi if ep.uri == "/v1/completions" => {
                // echo: true なので text の先頭がプロンプトそのもの。
                let text = v["choices"][0]["text"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: text が文字列でない: {v}"));
                assert!(
                    text.starts_with(NASTY),
                    "{label}: echo がプロンプトで始まらない: {text:?}"
                );
            }
            Proto::OpenAi => {
                assert!(
                    v["choices"][0]["message"]["content"].is_string(),
                    "{label}: {v}"
                );
            }
            Proto::Ollama => {
                assert_eq!(v["done"], true, "{label}: {v}");
                assert!(
                    v["message"].is_object() || v["response"].is_string(),
                    "{label}: {v}"
                );
            }
        }
    }
}

#[tokio::test]
async fn zero_width_bidi_emoji_prompt_streaming_framing_is_intact() {
    let app = app();
    let prompt = json_inner(NASTY);

    for ep in ENDPOINTS {
        let Some(template) = ep.stream_template else {
            continue;
        };
        let label = format!("{} stream", ep.uri);
        let body = body_with_prompt(template, &prompt);
        let reply = post(&app, ep.uri, body, &label).await;
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );
        reply.assert_no_replacement(&label);

        if ep.proto == Proto::Ollama {
            assert!(
                reply.content_type().starts_with("application/x-ndjson")
                    || reply.content_type().starts_with("application/json"),
                "{label}: content-type: {}",
                reply.content_type()
            );
            let lines = parse_ndjson(&reply, &label);
            let last = lines.last().expect("NDJSON の最終行");
            assert_eq!(last["done"], true, "{label}: 最終行が done でない: {last}");
        } else {
            let frames = parse_sse(&reply, &label);
            if ep.proto == Proto::OpenAi {
                assert!(
                    frames.iter().any(|f| f["__done__"] == true),
                    "{label}: [DONE] が無い"
                );
            } else {
                // Anthropic SSE は message_stop で終わる ([DONE] は無い)。
                assert!(
                    reply.text().contains("event: message_stop"),
                    "{label}: message_stop が無い: {}",
                    reply.text()
                );
            }
            if ep.echoes_prompt {
                // 最初の chunk にプロンプト全体が入る (echo)。
                let first_text = frames
                    .iter()
                    .find_map(|f| f["choices"][0]["text"].as_str())
                    .unwrap_or_else(|| panic!("{label}: text chunk が無い"));
                assert!(
                    first_text.starts_with(NASTY),
                    "{label}: echo の先頭 chunk がプロンプトで始まらない: {first_text:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 4 バイト絵文字: 生 UTF-8 とサロゲート対エスケープが同じに解釈される
// ---------------------------------------------------------------------------

#[tokio::test]
async fn four_byte_emoji_raw_and_escaped_forms_decode_identically() {
    let app = app();

    // 生 UTF-8 の絵文字列 (ZWJ 連結 + 面外符号点を含む)。
    let raw = "😀👨\u{200D}👩\u{200D}👧𝄞\u{20000}🎉";
    // 同じ文字列をすべて `\uXXXX` / サロゲート対で書いたもの。
    let escaped = {
        let mut out = String::new();
        for c in raw.chars() {
            let u = c as u32;
            if u > 0xFFFF {
                let v = u - 0x1_0000;
                let hi = 0xD800 + (v >> 10);
                let lo = 0xDC00 + (v & 0x3FF);
                out.push_str(&format!("\\u{hi:04X}\\u{lo:04X}"));
            } else {
                out.push_str(&format!("\\u{u:04X}"));
            }
        }
        out
    };
    // 生の本文には非 ASCII バイトが入り、エスケープ本文は純 ASCII である。
    assert!(raw.is_ascii() == false && escaped.is_ascii());

    let mut counts = Vec::new();
    for (name, inner) in [("raw", json_inner(raw)), ("escaped", escaped.clone())] {
        let label = format!("count_tokens {name}");
        let body = body_with_prompt(ENDPOINTS[1].template, &inner);
        let reply = post(&app, ENDPOINTS[1].uri, body, &label).await;
        assert_ok(&reply, &label);
        reply.assert_no_replacement(&label);
        let v = reply.json().expect("JSON");
        let n = v["input_tokens"]
            .as_u64()
            .unwrap_or_else(|| panic!("{label}: input_tokens: {v}"));
        counts.push(n);
    }
    assert_eq!(
        counts[0], counts[1],
        "生 UTF-8 とサロゲート対エスケープで input_tokens が違う: {counts:?}"
    );
    assert!(counts[0] > 0, "input_tokens が 0");

    // /v1/completions の echo でも、エスケープ形が生の文字列として返る。
    let label = "completions escaped echo";
    let body = body_with_prompt(ENDPOINTS[3].template, &escaped);
    let reply = post(&app, ENDPOINTS[3].uri, body, &label).await;
    assert_ok(&reply, &label);
    let v = reply.json().expect("JSON");
    let text = v["choices"][0]["text"].as_str().expect("text");
    assert!(
        text.starts_with(raw),
        "エスケープ形の echo が生の絵文字列で始まらない: {text:?}"
    );
    reply.assert_no_replacement(&label);
}

// ---------------------------------------------------------------------------
// 3. 孤立サロゲートの `\uXXXX` エスケープは全経路で 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn lone_surrogate_escapes_are_rejected_on_every_endpoint() {
    let app = app();

    // (名前, JSON 文字列の中身)。すべて妥当な UTF-16 サロゲート対にならない。
    let cases: [(&str, &str); 6] = [
        ("lone-leading-d800", r"x\ud800y"),
        ("lone-trailing-dc00", r"x\udc00y"),
        ("leading-then-bmp", r"x\ud800\u0041y"),
        ("leading-then-non-trailing", r"\ud83dX"),
        ("truncated-pair", r"x\ud83dy"),
        ("two-leadings", r"\ud800\ud800"),
    ];

    for ep in ENDPOINTS {
        for (name, inner) in cases {
            let label = format!("{} {name}", ep.uri);
            let body = body_with_prompt(ep.template, inner);
            let reply = post(&app, ep.uri, body, &label).await;
            let msg = ep.proto.assert_body_error(&reply, &label);
            assert!(
                msg.starts_with("invalid request body"),
                "{label}: 本文デコード失敗の形でない: {msg}"
            );
            assert!(
                msg.contains("surrogate") || msg.contains("hex escape"),
                "{label}: サロゲートの理由でない: {msg}"
            );
            // 入力の生エスケープ列をそのまま反射しない (引用値は伏せる)。
            assert!(
                !msg.contains("\\ud800") && !msg.contains("\\udc00"),
                "{label}: 入力が反射している: {msg}"
            );
            // U+FFFD を応答へ混ぜない (不正な符号点を置換文字で通さない)。
            assert!(
                !reply.text().contains('\u{FFFD}'),
                "{label}: 応答に U+FFFD: {}",
                reply.text()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 生の WTF-8 サロゲートバイト列は不正 UTF-8 として 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn raw_wtf8_surrogate_bytes_are_rejected() {
    let app = app();

    // ED A0 80 = U+D800 の WTF-8 表現 (UTF-8 としては不正)。
    // テンプレートの PROMPT 位置へ生バイトで差し込む。
    let mut bodies: Vec<(&str, Vec<u8>)> = Vec::new();
    for ep in [ENDPOINTS[0], ENDPOINTS[2], ENDPOINTS[4], ENDPOINTS[5]] {
        let head = ep.template.split("PROMPT").next().expect("head");
        let tail = ep.template.split("PROMPT").nth(1).expect("tail");
        let mut b = Vec::new();
        b.extend_from_slice(head.as_bytes());
        b.extend_from_slice(&[0xED, 0xA0, 0x80]);
        b.extend_from_slice(tail.as_bytes());
        bodies.push((ep.uri, b));
    }

    for (uri, body) in bodies {
        let ep = ENDPOINTS.iter().find(|e| e.uri == uri).expect("endpoint");
        let label = format!("{uri} raw-wtf8-surrogate");
        let reply = post(&app, uri, body, &label).await;
        let msg = ep.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. ゼロ幅文字だけのプロンプトは「空」ではない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_width_only_prompt_is_not_treated_as_empty() {
    let app = app();
    let inner = json_inner(ZERO_WIDTH_ONLY);

    for ep in ENDPOINTS {
        let label = format!("{} zero-width-only", ep.uri);
        let body = body_with_prompt(ep.template, &inner);
        let reply = post(&app, ep.uri, body, &label).await;
        assert_ok(&reply, &label);
        reply.assert_no_replacement(&label);
    }
}

// ---------------------------------------------------------------------------
// 6. ゼロ幅 / RTL を混ぜたモデル名は canonical に一致しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_width_or_bidi_smuggled_model_name_does_not_match() {
    let app = app();

    // canonical 名にゼロ幅文字 / RTL 上書きを混ぜた名前は別物として 404。
    let smuggled = [
        "denno-test\u{200B}", // ZWSP 末尾
        "denno-test\u{200D}", // ZWJ 末尾
        "denno\u{200B}-test", // 途中
        "denno-test\u{202E}", // RLO 末尾
        "\u{202E}denno-test", // RLO 先頭
        "denno\u{2010}test",  // ハイフン似 (U+2010 HYPHEN)
    ];

    for model in smuggled {
        let label = format!("smuggled model {model:?}");
        // OpenAI chat
        let body = json!({
            "model": model,
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": false,
            "messages": [{"role": "user", "content": "t0"}],
        });
        let reply = post(
            &app,
            "/v1/chat/completions",
            body.to_string().into_bytes(),
            &label,
        )
        .await;
        assert_eq!(
            reply.status,
            StatusCode::NOT_FOUND,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );

        // Ollama show
        let body = json!({ "model": model });
        let reply = post(&app, "/api/show", body.to_string().into_bytes(), &label).await;
        assert_eq!(
            reply.status,
            StatusCode::NOT_FOUND,
            "{label}: /api/show status {} body={}",
            reply.status,
            reply.text()
        );
    }

    // 対照: 前後の ASCII 空白だけは無視されて一致する。
    for model in [" denno-test ", "\tdenno-test\n"] {
        let label = format!("padded model {model:?}");
        let body = json!({
            "model": model,
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": false,
            "messages": [{"role": "user", "content": "t0"}],
        });
        let reply = post(
            &app,
            "/v1/chat/completions",
            body.to_string().into_bytes(),
            &label,
        )
        .await;
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );
    }
}

// ---------------------------------------------------------------------------
// 7. ブロック配列形のプロンプトでもゼロ幅 / 4 バイト絵文字が壊れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn block_array_prompts_keep_zero_width_and_emoji() {
    let app = app();
    let inner = json_inner(SHORT_NASTY);

    // Anthropic: system を text block 配列、messages[].content を text block 配列。
    let body = format!(
        r#"{{"model":"denno-test","max_tokens":16,"temperature":0.0,"stream":false,"system":[{{"type":"text","text":"{inner}"}}],"messages":[{{"role":"user","content":[{{"type":"text","text":"{inner}"}}]}}]}}"#
    );
    let label = "anthropic block arrays";
    let reply = post(&app, "/v1/messages", body.into_bytes(), &label).await;
    assert_ok(&reply, &label);
    reply.assert_no_replacement(&label);
    let v = reply.json().expect("JSON");
    assert_eq!(v["type"], "message", "{label}: {v}");
    assert!(
        v["usage"]["input_tokens"].as_u64().unwrap_or(0) > 0,
        "{label}: {v}"
    );

    // OpenAI: content を text part 配列。
    let body = format!(
        r#"{{"model":"denno-test","max_tokens":16,"temperature":0.0,"stream":false,"messages":[{{"role":"user","content":[{{"type":"text","text":"{inner}"}}]}}]}}"#
    );
    let label = "openai content parts";
    let reply = post(&app, "/v1/chat/completions", body.into_bytes(), &label).await;
    assert_ok(&reply, &label);
    reply.assert_no_replacement(&label);
    let v = reply.json().expect("JSON");
    assert!(
        v["choices"][0]["message"]["content"].is_string(),
        "{label}: {v}"
    );

    // OpenAI 旧 Completions: 1 要素の配列 prompt + echo はプロンプトをそのまま返す。
    let body = format!(
        r#"{{"model":"denno-test","prompt":["{inner}"],"max_tokens":16,"temperature":0.0,"stream":false,"echo":true}}"#
    );
    let label = "openai completions array prompt";
    let reply = post(&app, "/v1/completions", body.into_bytes(), &label).await;
    assert_ok(&reply, &label);
    reply.assert_no_replacement(&label);
    let v = reply.json().expect("JSON");
    let text = v["choices"][0]["text"].as_str().expect("text");
    assert!(
        text.starts_with(SHORT_NASTY),
        "{label}: echo がプロンプトで始まらない: {text:?}"
    );
}

// ---------------------------------------------------------------------------
// 8. count_tokens と生成 usage.input_tokens が Unicode でも一致する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn count_tokens_matches_generation_input_tokens_for_unicode_prompt() {
    let app = app();
    let inner = json_inner(NASTY);

    // 生成 (非ストリーム) の usage.input_tokens。
    let label = "anthropic generation usage";
    let body = body_with_prompt(ENDPOINTS[0].template, &inner);
    let reply = post(&app, ENDPOINTS[0].uri, body, &label).await;
    assert_ok(&reply, &label);
    let v = reply.json().expect("JSON");
    let generated = v["usage"]["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}: usage.input_tokens が無い: {v}"));

    // count_tokens の input_tokens。
    let label = "anthropic count_tokens";
    let body = body_with_prompt(ENDPOINTS[1].template, &inner);
    let reply = post(&app, ENDPOINTS[1].uri, body, &label).await;
    assert_ok(&reply, &label);
    let counted = reply.json().expect("JSON")["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}: input_tokens が無い"));

    assert_eq!(
        counted, generated,
        "count_tokens ({counted}) と生成 usage.input_tokens ({generated}) が一致しない"
    );
    assert!(generated > 0, "input_tokens が 0");
}
