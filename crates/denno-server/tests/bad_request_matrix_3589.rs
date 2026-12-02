//! task 3589: 悪リクエスト行列 (malformed / oversized) を 3 API スタイルの
//! 全推論経路に対して実ソケット越しに固定する。
//!
//! 既存の `content_type_matrix_3316` / `http_wire_edges_2801` は
//! それぞれ Content-Type の全セル、ワイヤレベルの端を個別に固定している。
//! ここは「経路 × 壊れたボディ」の直積を 1 つの表で回し、各セルについて
//!
//! 1. ステータスが 4xx (または現行契約で受理される 2xx / 413 / 404) であること、
//! 2. ボディがその API スタイルのエラー封筒 (または成功応答) として妥当な JSON で
//!    あること、
//! 3. **同じ接続**で続けて送った正常リクエストが 200 で返ること
//!    (413 だけは未読ボディを捨てるため接続が閉じる既存契約なので、
//!    新しい接続でサーバが健常なことを見る)、
//! 4. 応答がハングしないこと (10 秒はホスト速度に依存しないハング検出用の上限)
//!
//! を検証する。GPU・実モデル不要 (ダミーモデル)。
//!
//! 期待値は「現行実装の文書化された契約」に合わせてある:
//! - Content-Type は検査されない (`content_type_matrix_3316` と同じ契約)
//! - Anthropic は temperature / top_p の範囲を検証しない (受理 = 200)
//! - Ollama の `options.num_predict` の負値は「未指定」扱い (受理 = 200)
//! - Ollama は temperature / top_p の非有限のみ 400、範囲は拒否しない
//! - 未知モデルは 404、ボディ上限超過は 413
//!
//! もしセルが panic / ハング / 5xx を返したら、この表が失敗して製品コードの
//! 修正対象になる (task 3589 の手順 4)。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

/// 通常ボディは通り、上限超過ケースだけが超えるボディ上限。
const BODY_LIMIT: usize = 64 * 1024;

/// ハング検出用の上限。ホスト速度には依存させない (遅いホストでも通る)。
const HANG_TIMEOUT: Duration = Duration::from_secs(10);

const CANONICAL: &str = "denno-test";

const JSON_CT: &str = "application/json";

// ---------------------------------------------------------------------------
// 経路 (表の行) と API スタイル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Anthropic,
    OpenAi,
    Ollama,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endpoint {
    AnthropicMessages,
    AnthropicCountTokens,
    OpenAiChat,
    OpenAiCompletions,
    OllamaChat,
    OllamaGenerate,
}

const ENDPOINTS: [Endpoint; 6] = [
    Endpoint::AnthropicMessages,
    Endpoint::AnthropicCountTokens,
    Endpoint::OpenAiChat,
    Endpoint::OpenAiCompletions,
    Endpoint::OllamaChat,
    Endpoint::OllamaGenerate,
];

impl Endpoint {
    fn uri(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "/v1/messages",
            Endpoint::AnthropicCountTokens => "/v1/messages/count_tokens",
            Endpoint::OpenAiChat => "/v1/chat/completions",
            Endpoint::OpenAiCompletions => "/v1/completions",
            Endpoint::OllamaChat => "/api/chat",
            Endpoint::OllamaGenerate => "/api/generate",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "anthropic/messages",
            Endpoint::AnthropicCountTokens => "anthropic/count_tokens",
            Endpoint::OpenAiChat => "openai/chat",
            Endpoint::OpenAiCompletions => "openai/completions",
            Endpoint::OllamaChat => "ollama/chat",
            Endpoint::OllamaGenerate => "ollama/generate",
        }
    }

    fn style(self) -> Style {
        match self {
            Endpoint::AnthropicMessages | Endpoint::AnthropicCountTokens => Style::Anthropic,
            Endpoint::OpenAiChat | Endpoint::OpenAiCompletions => Style::OpenAi,
            Endpoint::OllamaChat | Endpoint::OllamaGenerate => Style::Ollama,
        }
    }

    fn is_ollama(self) -> bool {
        self.style() == Style::Ollama
    }

    fn is_openai(self) -> bool {
        self.style() == Style::OpenAi
    }

    /// ダミーモデルで完走する最小の有効ボディ。
    fn valid_body(self) -> Value {
        match self {
            Endpoint::AnthropicMessages | Endpoint::AnthropicCountTokens => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Endpoint::OpenAiChat => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Endpoint::OpenAiCompletions => json!({
                "model": CANONICAL,
                "prompt": "t0",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
            }),
            Endpoint::OllamaChat => json!({
                "model": CANONICAL,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": 2},
            }),
            Endpoint::OllamaGenerate => json!({
                "model": CANONICAL,
                "prompt": "t0",
                "stream": false,
                "options": {"temperature": 0.0, "num_predict": 2},
            }),
        }
    }

    fn valid_bytes(self) -> Vec<u8> {
        serde_json::to_vec(&self.valid_body()).unwrap()
    }
}

// ---------------------------------------------------------------------------
// ケース (表の列)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    EmptyBody,
    NonJson,
    WrongTopType,
    TruncatedJson,
    WrongContentType,
    Oversized,
    DeeplyNested,
    InvalidUtf8,
    MissingRequired,
    WrongFieldType,
    NegativeMaxTokens,
    HugeMaxTokens,
    NegativeTemperature,
    HugeTemperature,
    NegativeTopP,
    HugeTopP,
    EmptyInput,
    UnknownModel,
}

/// 413 は未読ボディを捨てるため接続が閉じる既存契約なので、表の中では
/// 別扱いにする (下の 2 本目のテスト)。
const CASES: [Case; 17] = [
    Case::EmptyBody,
    Case::NonJson,
    Case::WrongTopType,
    Case::TruncatedJson,
    Case::WrongContentType,
    Case::DeeplyNested,
    Case::InvalidUtf8,
    Case::MissingRequired,
    Case::WrongFieldType,
    Case::NegativeMaxTokens,
    Case::HugeMaxTokens,
    Case::NegativeTemperature,
    Case::HugeTemperature,
    Case::NegativeTopP,
    Case::HugeTopP,
    Case::EmptyInput,
    Case::UnknownModel,
];

impl Case {
    fn label(self) -> &'static str {
        match self {
            Case::EmptyBody => "empty_body",
            Case::NonJson => "non_json_body",
            Case::WrongTopType => "wrong_top_level_type",
            Case::TruncatedJson => "truncated_json",
            Case::WrongContentType => "wrong_content_type",
            Case::Oversized => "oversized_body",
            Case::DeeplyNested => "deeply_nested_json",
            Case::InvalidUtf8 => "invalid_utf8_in_string",
            Case::MissingRequired => "missing_required_fields",
            Case::WrongFieldType => "wrong_field_type",
            Case::NegativeMaxTokens => "negative_max_tokens",
            Case::HugeMaxTokens => "huge_max_tokens",
            Case::NegativeTemperature => "negative_temperature",
            Case::HugeTemperature => "huge_temperature",
            Case::NegativeTopP => "negative_top_p",
            Case::HugeTopP => "huge_top_p",
            Case::EmptyInput => "empty_messages_or_prompt",
            Case::UnknownModel => "unknown_model",
        }
    }
}

/// 現行契約で期待されるステータス。
fn expected_status(case: Case, ep: Endpoint) -> u16 {
    match case {
        Case::EmptyBody
        | Case::NonJson
        | Case::WrongTopType
        | Case::TruncatedJson
        | Case::DeeplyNested
        | Case::InvalidUtf8
        | Case::MissingRequired
        | Case::WrongFieldType
        | Case::HugeMaxTokens
        | Case::EmptyInput => 400,
        Case::WrongContentType => 200,
        Case::Oversized => 413,
        // Ollama の num_predict 負値は「未指定」扱い (既定上限へ)。
        Case::NegativeMaxTokens => {
            if ep.is_ollama() {
                200
            } else {
                400
            }
        }
        // Anthropic / Ollama は範囲を拒否しない (OpenAI だけ 400)。
        Case::NegativeTemperature | Case::HugeTemperature | Case::NegativeTopP | Case::HugeTopP => {
            if ep.is_openai() {
                400
            } else {
                200
            }
        }
        Case::UnknownModel => 404,
    }
}

fn set_sampling(body: &mut Value, ep: Endpoint, key: &str, v: Value) {
    if ep.is_ollama() {
        body["options"][key] = v;
    } else {
        body[key] = v;
    }
}

fn set_max_tokens(body: &mut Value, ep: Endpoint, v: Value) {
    if ep.is_ollama() {
        body["options"]["num_predict"] = v;
    } else {
        body["max_tokens"] = v;
    }
}

/// ケースごとのリクエストボディと Content-Type。
fn case_request(case: Case, ep: Endpoint) -> (Vec<u8>, &'static str) {
    let mut body = ep.valid_body();
    match case {
        Case::EmptyBody => (Vec::new(), JSON_CT),
        Case::NonJson => (b"this is definitely not json".to_vec(), JSON_CT),
        Case::WrongTopType => (b"[1, 2, 3]".to_vec(), JSON_CT),
        Case::TruncatedJson => (
            br#"{"model":"denno-test","max_tokens":2,"messages":[{"role":"user","content":"t0""#
                .to_vec(),
            JSON_CT,
        ),
        Case::WrongContentType => (ep.valid_bytes(), "text/plain"),
        Case::Oversized => {
            body["zz_pad_3589"] = json!("a".repeat(BODY_LIMIT + 4096));
            let bytes = serde_json::to_vec(&body).unwrap();
            assert!(
                bytes.len() > BODY_LIMIT,
                "{}: 413 用ボディが上限以下",
                ep.label()
            );
            (bytes, JSON_CT)
        }
        Case::DeeplyNested => {
            // 再帰的にデシリアライズされる `serde_json::Value` フィールドへ
            // 10,000 段の配列を差し込む。serde_json の再帰上限 (128) が効いて
            // 400 になるはず (スタックは溢れない)。
            // 未知フィールドだと serde_json は反復スキップするため再帰上限に
            // 当たらない (200 で素通りする) ので、型付きの Value フィールドを使う。
            let field = match ep {
                Endpoint::AnthropicMessages | Endpoint::AnthropicCountTokens => "system",
                // 旧 Completions には response_format が無いので、Value 型の
                // 必須フィールド prompt を使う。
                Endpoint::OpenAiCompletions => "prompt",
                Endpoint::OpenAiChat => "response_format",
                Endpoint::OllamaChat | Endpoint::OllamaGenerate => "format",
            };
            let marker = "__DEEP_PLACEHOLDER_3589__";
            body[field] = json!(marker);
            let mut s = String::from_utf8(serde_json::to_vec(&body).unwrap()).unwrap();
            let mut nested = String::with_capacity(20_000);
            for _ in 0..10_000 {
                nested.push('[');
            }
            for _ in 0..10_000 {
                nested.push(']');
            }
            // 引用符ごと置き換える (フィールドは 1 回だけ現れる)。
            let needle = format!("\"{marker}\"");
            let pos = s.find(&needle).expect("プレースホルダが無い");
            s.replace_range(pos..pos + needle.len(), &nested);
            (s.into_bytes(), JSON_CT)
        }
        Case::InvalidUtf8 => {
            // 実際にデコードされる文字列フィールド (messages[].content / prompt)
            // のマーカーを 1 バイトの不正 UTF-8 (0xFF) に置き換える。未知
            // フィールドだと serde_json は反復スキップして UTF-8 を検証しない
            // ため、型付きの文字列フィールドを使う。
            let marker = "__INVALID_UTF8_MARK_3589__";
            match ep {
                Endpoint::OpenAiCompletions | Endpoint::OllamaGenerate => {
                    body["prompt"] = json!(marker)
                }
                _ => body["messages"][0]["content"] = json!(marker),
            }
            let mut bytes = serde_json::to_vec(&body).unwrap();
            let pos = find_subslice(&bytes, marker.as_bytes()).expect("マーカーが無い");
            bytes.splice(pos..pos + marker.len(), [0xffu8]);
            (bytes, JSON_CT)
        }
        Case::MissingRequired => (b"{}".to_vec(), JSON_CT),
        Case::WrongFieldType => {
            match ep {
                Endpoint::OpenAiCompletions | Endpoint::OllamaGenerate => {
                    body["prompt"] = json!(123)
                }
                _ => body["messages"] = json!("not-an-array"),
            }
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::NegativeMaxTokens => {
            set_max_tokens(&mut body, ep, json!(-1));
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::HugeMaxTokens => {
            set_max_tokens(&mut body, ep, json!(1e30));
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::NegativeTemperature => {
            set_sampling(&mut body, ep, "temperature", json!(-0.5));
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::HugeTemperature => {
            set_sampling(&mut body, ep, "temperature", json!(1e9));
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::NegativeTopP => {
            set_sampling(&mut body, ep, "top_p", json!(-0.5));
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::HugeTopP => {
            set_sampling(&mut body, ep, "top_p", json!(1e9));
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::EmptyInput => {
            match ep {
                Endpoint::OpenAiCompletions | Endpoint::OllamaGenerate => {
                    body["prompt"] = json!("")
                }
                _ => body["messages"] = json!([]),
            }
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::UnknownModel => {
            body["model"] = json!("definitely-not-a-model-3589");
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
    }
}

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router_with_body_limit(
        state(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

/// 実 TCP ポートで serve する (バックグラウンドタスク)。
async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (Content-Length 応答のみ扱う)
// ---------------------------------------------------------------------------

struct Conn {
    stream: TcpStream,
    buf: Vec<u8>,
}

struct Reply {
    status: u16,
    body: Vec<u8>,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "応答ボディが JSON でない ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
}

async fn connect(addr: std::net::SocketAddr) -> Conn {
    let stream = timeout(HANG_TIMEOUT, TcpStream::connect(addr))
        .await
        .expect("接続がタイムアウト")
        .expect("接続できない");
    Conn {
        stream,
        buf: Vec::new(),
    }
}

impl Conn {
    /// 1 リクエストを送って 1 応答を読む。ハングしたら 10 秒で失敗させる。
    async fn post(&mut self, path: &str, ct: &str, body: &[u8]) -> Reply {
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {ct}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        timeout(HANG_TIMEOUT, async {
            self.stream.write_all(head.as_bytes()).await.unwrap();
            self.stream.write_all(body).await.unwrap();
            self.stream.flush().await.unwrap();
            self.read_reply().await
        })
        .await
        .unwrap_or_else(|_| panic!("{path}: 応答が {HANG_TIMEOUT:?} 以内に来ない (ハング)"))
    }

    async fn read_more(&mut self) {
        let mut tmp = [0u8; 8192];
        let n = timeout(HANG_TIMEOUT, self.stream.read(&mut tmp))
            .await
            .expect("応答の読み取りがタイムアウト")
            .expect("応答の読み取りに失敗");
        assert!(
            n > 0,
            "応答が途中で切れた (EOF)。ここまで: {:?}",
            String::from_utf8_lossy(&self.buf)
        );
        self.buf.extend_from_slice(&tmp[..n]);
    }

    async fn read_reply(&mut self) -> Reply {
        while find_subslice(&self.buf, b"\r\n\r\n").is_none() {
            self.read_more().await;
        }
        let head_end = find_subslice(&self.buf, b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&self.buf[..head_end]).into_owned();
        let mut lines = head.split("\r\n");
        let status_line = lines.next().expect("ステータス行が無い");
        assert!(
            status_line.starts_with("HTTP/1.1 "),
            "ステータス行が HTTP/1.1 でない: {status_line:?}"
        );
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .unwrap_or_else(|| panic!("ステータスコードが読めない: {status_line:?}"))
            .parse()
            .unwrap_or_else(|_| panic!("ステータスコードが読めない: {status_line:?}"));
        let mut content_length: Option<usize> = None;
        for line in lines {
            let (k, v) = line
                .split_once(':')
                .unwrap_or_else(|| panic!("ヘッダ行が不正: {line:?}"));
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = Some(v.trim().parse().expect("Content-Length が数値でない"));
            }
        }
        self.buf.drain(..head_end + 4);
        let n = content_length.unwrap_or_else(|| {
            panic!(
                "JSON 応答に Content-Length が無い: {:?}",
                String::from_utf8_lossy(&self.buf)
            )
        });
        while self.buf.len() < n {
            self.read_more().await;
        }
        let body = self.buf.drain(..n).collect();
        Reply { status, body }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// 封筒の検証
// ---------------------------------------------------------------------------

/// 4xx/404 応答がその API スタイルのエラー封筒になっていること。
///
/// task 3844: 413 も呼ばれた API の封筒 (`payload_too_large_response_for`)。
fn assert_error_envelope(ep: Endpoint, case: Case, status: u16, v: &Value) {
    assert!(
        v.is_object(),
        "{} {}: エラー応答が JSON オブジェクトでない: {v}",
        ep.label(),
        case.label()
    );
    if status == 413 {
        match ep.style() {
            Style::Anthropic => {
                assert_eq!(v["type"], "error", "{} {}: {v}", ep.label(), case.label());
                assert!(
                    v["error"]["type"].is_string() && v["error"]["message"].is_string(),
                    "{} {}: 413 封筒が不正: {v}",
                    ep.label(),
                    case.label()
                );
            }
            Style::OpenAi => {
                assert!(
                    v["error"].is_object()
                        && v["error"]["type"] == "invalid_request_error"
                        && v["error"]["message"].is_string(),
                    "{} {}: 413 封筒が不正: {v}",
                    ep.label(),
                    case.label()
                );
            }
            Style::Ollama => {
                assert!(
                    v["error"].as_str().is_some_and(|m| !m.is_empty()),
                    "{} {}: 413 封筒が不正: {v}",
                    ep.label(),
                    case.label()
                );
            }
        }
        return;
    }
    match ep.style() {
        Style::Ollama => {
            let e = &v["error"];
            assert!(
                e.is_string() && !e.as_str().unwrap().is_empty(),
                "{} {}: Ollama のエラーは {{\"error\": \"...\"}}: {v}",
                ep.label(),
                case.label()
            );
        }
        Style::OpenAi => {
            let e = &v["error"];
            assert!(
                e.is_object(),
                "{} {}: OpenAI のエラーは {{\"error\": {{...}}}}: {v}",
                ep.label(),
                case.label()
            );
            assert!(
                e["message"].is_string() && !e["message"].as_str().unwrap().is_empty(),
                "{} {}: error.message が空: {v}",
                ep.label(),
                case.label()
            );
            assert!(
                e["type"].is_string(),
                "{} {}: error.type が無い: {v}",
                ep.label(),
                case.label()
            );
            assert!(
                e.get("param").is_some() && e.get("code").is_some(),
                "{} {}: error.param / error.code が無い: {v}",
                ep.label(),
                case.label()
            );
        }
        Style::Anthropic => {
            assert_eq!(
                v["type"],
                "error",
                "{} {}: Anthropic のエラーは type=error: {v}",
                ep.label(),
                case.label()
            );
            assert!(
                v["error"]["type"].is_string() && v["error"]["message"].is_string(),
                "{} {}: Anthropic の error 封筒が不正: {v}",
                ep.label(),
                case.label()
            );
        }
    }
}

fn assert_success(ep: Endpoint, case: Case, v: &Value) {
    assert!(
        v.is_object(),
        "{} {}: 成功応答が JSON オブジェクトでない: {v}",
        ep.label(),
        case.label()
    );
    assert!(
        v.get("error").is_none(),
        "{} {}: 成功応答に error が付いた: {v}",
        ep.label(),
        case.label()
    );
}

// ---------------------------------------------------------------------------
// 1. 壊れたボディの行列 (接続再利用を含む)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_requests_are_clean_and_connection_survives() {
    let addr = serve(app()).await;
    for ep in ENDPOINTS {
        for case in CASES {
            let (body, ct) = case_request(case, ep);
            let want = expected_status(case, ep);

            let mut conn = connect(addr).await;
            let r = conn.post(ep.uri(), ct, &body).await;
            assert_eq!(
                r.status,
                want,
                "{} {}: 期待 {want} だが {} が返った: {}",
                ep.label(),
                case.label(),
                r.status,
                String::from_utf8_lossy(&r.body)
            );
            let v = r.json();
            if want >= 400 {
                assert_error_envelope(ep, case, want, &v);
            } else {
                assert_success(ep, case, &v);
            }

            // 同じ接続で正常リクエスト -> 200 (接続が壊れていない)。
            let good = ep.valid_bytes();
            let r = conn.post(ep.uri(), JSON_CT, &good).await;
            assert_eq!(
                r.status,
                200,
                "{} {}: 後続の正常リクエストが 200 でない (接続が壊れた): {}",
                ep.label(),
                case.label(),
                String::from_utf8_lossy(&r.body)
            );
            assert_success(ep, case, &r.json());
        }
    }
}

// ---------------------------------------------------------------------------
// 2. ボディ上限超過 (413) は接続を閉じる既存契約なので新規接続で確認
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_body_is_413_and_server_stays_healthy() {
    let addr = serve(app()).await;
    for ep in ENDPOINTS {
        let (body, ct) = case_request(Case::Oversized, ep);
        let mut conn = connect(addr).await;
        let r = conn.post(ep.uri(), ct, &body).await;
        assert_eq!(
            r.status,
            413,
            "{} {}: 期待 413 だが {} が返った: {}",
            ep.label(),
            Case::Oversized.label(),
            r.status,
            String::from_utf8_lossy(&r.body)
        );
        assert_error_envelope(ep, Case::Oversized, 413, &r.json());

        // 413 の後はサーバが健常なことを新しい接続で確かめる。
        let good = ep.valid_bytes();
        let mut fresh = connect(addr).await;
        let r = fresh.post(ep.uri(), JSON_CT, &good).await;
        assert_eq!(
            r.status,
            200,
            "{}: 413 後の正常リクエストが 200 でない: {}",
            ep.label(),
            String::from_utf8_lossy(&r.body)
        );
        assert_success(ep, Case::Oversized, &r.json());
    }
}
