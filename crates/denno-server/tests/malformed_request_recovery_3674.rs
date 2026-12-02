//! task 3674: 壊れたリクエストは必ず 4xx の JSON エラーで返り、サーバーは
//! 次のリクエストを処理し続ける (panic / ハング / 5xx はバグ) ことを固定する。
//!
//! `bad_request_matrix_3589` は「経路 × 壊れたボディ」の直積を初めて表にした。
//! 本ファイルはその続きで、3589 が扱っていない次を足す:
//!
//! - 公開 POST 経路を 7 本に拡張 (`/api/show` を含む)。
//! - `messages[].role` の未知値、`model` 欠落、`model` の型違い。
//! - `max_tokens` / `num_predict` の負値・巨大値、`temperature` / `top_p` の
//!   負値・巨大値 (3589 と同じ 4 象限を経路ごとに明示)。
//! - 不正 UTF-8、ボディ上限超過、未知モデル。
//!
//! 期待値は**現行の文書化された契約** (docs/api.md) に合わせる:
//!
//! - Content-Type は検査されない (`content_type_matrix_3316` と同じ)。
//! - Anthropic は `temperature` / `top_p` の範囲を検証しない (受理 = 200)。
//! - Ollama の `options.num_predict` の負値は「未指定」扱い (受理 = 200)。
//! - Ollama は `temperature` / `top_p` の非有限のみ 400、範囲は拒否しない。
//! - OpenAI は `temperature` / `top_p` / 負の `max_tokens` を 400 にする。
//! - 未知モデルは 404、ボディ上限超過は 413。
//!
//! どのセルも **5xx を返さない / panic しない / ハングしない**。2xx が契約の
//! セルは成功応答が妥当な JSON であること、4xx のセルはその API スタイルの
//! エラー封筒であることを確かめ、最後に正常リクエストが 200 で通ることを見る。
//! GPU・実モデル不要 (ダミーモデル)。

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

/// ハング検出用の上限。ホスト速度に依存させない (遅いホストでも通る)。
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
    OllamaShow,
}

const ENDPOINTS: [Endpoint; 7] = [
    Endpoint::AnthropicMessages,
    Endpoint::AnthropicCountTokens,
    Endpoint::OpenAiChat,
    Endpoint::OpenAiCompletions,
    Endpoint::OllamaChat,
    Endpoint::OllamaGenerate,
    Endpoint::OllamaShow,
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
            Endpoint::OllamaShow => "/api/show",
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
            Endpoint::OllamaShow => "ollama/show",
        }
    }

    fn style(self) -> Style {
        match self {
            Endpoint::AnthropicMessages | Endpoint::AnthropicCountTokens => Style::Anthropic,
            Endpoint::OpenAiChat | Endpoint::OpenAiCompletions => Style::OpenAi,
            Endpoint::OllamaChat | Endpoint::OllamaGenerate | Endpoint::OllamaShow => Style::Ollama,
        }
    }

    fn is_ollama(self) -> bool {
        self.style() == Style::Ollama
    }

    fn is_openai(self) -> bool {
        self.style() == Style::OpenAi
    }

    fn is_show(self) -> bool {
        self == Endpoint::OllamaShow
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
            Endpoint::OllamaShow => json!({"model": CANONICAL}),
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
    InvalidJson,
    WrongContentType,
    EmptyBody,
    MissingRequired,
    WrongFieldType,
    UnknownRole,
    EmptyInput,
    NegativeMaxTokens,
    HugeMaxTokens,
    NegativeTemperature,
    HugeTemperature,
    NegativeTopP,
    HugeTopP,
    InvalidUtf8,
    UnknownModel,
}

const CASES: [Case; 15] = [
    Case::InvalidJson,
    Case::WrongContentType,
    Case::EmptyBody,
    Case::MissingRequired,
    Case::WrongFieldType,
    Case::UnknownRole,
    Case::EmptyInput,
    Case::NegativeMaxTokens,
    Case::HugeMaxTokens,
    Case::NegativeTemperature,
    Case::HugeTemperature,
    Case::NegativeTopP,
    Case::HugeTopP,
    Case::InvalidUtf8,
    Case::UnknownModel,
];

impl Case {
    fn label(self) -> &'static str {
        match self {
            Case::InvalidJson => "invalid_json",
            Case::WrongContentType => "wrong_content_type",
            Case::EmptyBody => "empty_body",
            Case::MissingRequired => "missing_required_fields",
            Case::WrongFieldType => "wrong_field_type",
            Case::UnknownRole => "unknown_role",
            Case::EmptyInput => "empty_messages_or_prompt",
            Case::NegativeMaxTokens => "negative_max_tokens",
            Case::HugeMaxTokens => "huge_max_tokens",
            Case::NegativeTemperature => "negative_temperature",
            Case::HugeTemperature => "huge_temperature",
            Case::NegativeTopP => "negative_top_p",
            Case::HugeTopP => "huge_top_p",
            Case::InvalidUtf8 => "invalid_utf8",
            Case::UnknownModel => "unknown_model",
        }
    }
}

/// この経路にこのケースを送る意味があるか。無いセルは送らない。
fn applies(case: Case, ep: Endpoint) -> bool {
    match case {
        // sampling / 生成上限のフィールドを持たない照会経路。
        Case::NegativeMaxTokens
        | Case::HugeMaxTokens
        | Case::NegativeTemperature
        | Case::HugeTemperature
        | Case::NegativeTopP
        | Case::HugeTopP
        | Case::EmptyInput => !ep.is_show(),
        // `messages` を持たない経路 (`prompt` 1 本) には未知 role が無い。
        Case::UnknownRole => !matches!(
            ep,
            Endpoint::OpenAiCompletions | Endpoint::OllamaGenerate | Endpoint::OllamaShow
        ),
        _ => true,
    }
}

/// 現行契約で期待されるステータス。
fn expected_status(case: Case, ep: Endpoint) -> u16 {
    match case {
        Case::InvalidJson
        | Case::EmptyBody
        | Case::MissingRequired
        | Case::WrongFieldType
        | Case::UnknownRole
        | Case::EmptyInput
        | Case::HugeMaxTokens
        | Case::InvalidUtf8 => 400,
        // 文書化された契約: Content-Type は検査されない。
        Case::WrongContentType => 200,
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
        Case::InvalidJson => (b"this is definitely not json".to_vec(), JSON_CT),
        Case::WrongContentType => (ep.valid_bytes(), "text/plain"),
        Case::EmptyBody => (Vec::new(), JSON_CT),
        Case::MissingRequired => (b"{}".to_vec(), JSON_CT),
        Case::WrongFieldType => {
            match ep {
                Endpoint::OpenAiCompletions | Endpoint::OllamaGenerate => {
                    body["prompt"] = json!(123)
                }
                Endpoint::OllamaShow => body["model"] = json!(123),
                _ => body["messages"] = json!("not-an-array"),
            }
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::UnknownRole => {
            body["messages"][0]["role"] = json!("wizard");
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
        Case::NegativeMaxTokens => {
            set_max_tokens(&mut body, ep, json!(-1));
            (serde_json::to_vec(&body).unwrap(), JSON_CT)
        }
        Case::HugeMaxTokens => {
            // i64 / usize の範囲外 (f64 の 1e30)。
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
        Case::InvalidUtf8 => {
            // 実際にデコードされる文字列フィールドのマーカーを 1 バイトの不正
            // UTF-8 (0xFF) に置き換える (未知フィールドは serde が UTF-8 を
            // 検証しないため、型付きの文字列フィールドを使う)。
            let marker = "__INVALID_UTF8_MARK_3674__";
            match ep {
                Endpoint::OpenAiCompletions | Endpoint::OllamaGenerate => {
                    body["prompt"] = json!(marker)
                }
                Endpoint::OllamaShow => body["model"] = json!(marker),
                _ => body["messages"][0]["content"] = json!(marker),
            }
            let mut bytes = serde_json::to_vec(&body).unwrap();
            let pos = find_subslice(&bytes, marker.as_bytes()).expect("マーカーが無い");
            bytes.splice(pos..pos + marker.len(), [0xffu8]);
            (bytes, JSON_CT)
        }
        Case::UnknownModel => {
            body["model"] = json!("definitely-not-a-model-3674");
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
/// task 3844: 413 も呼ばれた API の封筒。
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
async fn malformed_requests_are_4xx_json_and_server_keeps_serving() {
    let addr = serve(app()).await;
    let mut checked = 0usize;
    for ep in ENDPOINTS {
        for case in CASES {
            if !applies(case, ep) {
                continue;
            }
            let (body, ct) = case_request(case, ep);
            let want = expected_status(case, ep);

            let mut conn = connect(addr).await;
            let r = conn.post(ep.uri(), ct, &body).await;
            assert!(
                r.status < 500,
                "{} {}: 5xx が返った ({}): {}",
                ep.label(),
                case.label(),
                r.status,
                String::from_utf8_lossy(&r.body)
            );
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
            checked += 1;
        }
    }
    // 表が空回りしていないこと (7 経路 × 15 ケースから n/a を除いた数)。
    assert!(checked >= 90, "検証したセルが少なすぎる: {checked}");
}

// ---------------------------------------------------------------------------
// 2. ボディ上限超過 (413) は接続を閉じる既存契約なので新規接続で確認
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_body_is_413_json_and_server_stays_healthy() {
    let addr = serve(app()).await;
    for ep in ENDPOINTS {
        let mut body = ep.valid_body();
        body["zz_pad_3674"] = json!("a".repeat(BODY_LIMIT + 4096));
        let bytes = serde_json::to_vec(&body).unwrap();
        assert!(
            bytes.len() > BODY_LIMIT,
            "{}: 413 用ボディが上限以下",
            ep.label()
        );

        let mut conn = connect(addr).await;
        let r = conn.post(ep.uri(), JSON_CT, &bytes).await;
        assert!(
            r.status < 500,
            "{}: 5xx が返った ({}): {}",
            ep.label(),
            r.status,
            String::from_utf8_lossy(&r.body)
        );
        assert_eq!(
            r.status,
            413,
            "{}: 期待 413 だが {} が返った: {}",
            ep.label(),
            r.status,
            String::from_utf8_lossy(&r.body)
        );
        assert_error_envelope(ep, Case::InvalidJson, 413, &r.json());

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
        assert_success(ep, Case::InvalidJson, &r.json());
    }
}

// ---------------------------------------------------------------------------
// 3. フィールド単位の型違い (行列の WrongFieldType を 1 フィールドずつ広げる)
// ---------------------------------------------------------------------------

/// 各経路について「型が違うフィールド」を 1 つずつ送り、すべて 400 の
/// JSON エラーで返ることを確かめる。未知フィールドは受理される契約なので、
/// ここでは既知のフィールドだけを壊す。
#[tokio::test]
async fn field_type_errors_are_400_json() {
    let addr = serve(app()).await;

    let mut cells: Vec<(Endpoint, &'static str, Value)> = Vec::new();
    for ep in [
        Endpoint::AnthropicMessages,
        Endpoint::AnthropicCountTokens,
        Endpoint::OpenAiChat,
        Endpoint::OllamaChat,
    ] {
        for (label, key, bad) in [
            ("messages_object", "messages", json!({"role": "user"})),
            ("messages_string", "messages", json!("t0")),
            ("stream_string", "stream", json!("yes")),
            ("model_null", "model", json!(null)),
        ] {
            let mut b = ep.valid_body();
            b[key] = bad;
            cells.push((ep, label, b));
        }
        let mut b = ep.valid_body();
        set_sampling(&mut b, ep, "temperature", json!("hot"));
        cells.push((ep, "temperature_string", b));
        let mut b = ep.valid_body();
        set_sampling(&mut b, ep, "top_p", json!([]));
        cells.push((ep, "top_p_array", b));
    }

    for ep in [Endpoint::OpenAiChat, Endpoint::OpenAiCompletions] {
        // u64 の上限を 1 超える整数 (JSON としては妥当、フィールド型では範囲外)。
        let u64_overflow: Value = serde_json::from_str("18446744073709551616").unwrap();
        for (label, key, bad) in [
            ("max_tokens_string", "max_tokens", json!("2")),
            ("max_tokens_fraction", "max_tokens", json!(-1.5)),
            ("max_tokens_u64_overflow", "max_tokens", u64_overflow),
        ] {
            let mut b = ep.valid_body();
            b[key] = bad;
            cells.push((ep, label, b));
        }
    }

    for ep in [Endpoint::OpenAiCompletions, Endpoint::OllamaGenerate] {
        let mut b = ep.valid_body();
        b["prompt"] = json!({"text": "t0"});
        cells.push((ep, "prompt_object", b));
    }

    for (label, key, bad) in [
        ("options_array", "options", json!([])),
        ("options_string", "options", json!("default")),
    ] {
        let mut b = Endpoint::OllamaChat.valid_body();
        b[key] = bad;
        cells.push((Endpoint::OllamaChat, label, b));
    }
    let mut b = Endpoint::OllamaChat.valid_body();
    b["options"]["temperature"] = json!("hot");
    cells.push((Endpoint::OllamaChat, "options_temperature_string", b));

    for (label, b) in [
        ("model_null", json!({"model": null})),
        ("top_level_array", json!(["denno-test"])),
        ("top_level_string", json!("denno-test")),
    ] {
        cells.push((Endpoint::OllamaShow, label, b));
    }

    for (ep, label, body) in cells {
        let bytes = serde_json::to_vec(&body).unwrap();
        let mut conn = connect(addr).await;
        let r = conn.post(ep.uri(), JSON_CT, &bytes).await;
        assert!(
            r.status < 500,
            "{} {}: 5xx が返った ({}): {}",
            ep.label(),
            label,
            r.status,
            String::from_utf8_lossy(&r.body)
        );
        assert_eq!(
            r.status,
            400,
            "{} {}: 期待 400 だが {} が返った: {}",
            ep.label(),
            label,
            r.status,
            String::from_utf8_lossy(&r.body)
        );
        assert_error_envelope(ep, Case::WrongFieldType, 400, &r.json());

        // 壊れたリクエストの後も同じ接続で正常リクエストが通る。
        let good = ep.valid_bytes();
        let r = conn.post(ep.uri(), JSON_CT, &good).await;
        assert_eq!(
            r.status,
            200,
            "{} {}: 後続の正常リクエストが 200 でない: {}",
            ep.label(),
            label,
            String::from_utf8_lossy(&r.body)
        );
        assert_success(ep, Case::WrongFieldType, &r.json());
    }
}
