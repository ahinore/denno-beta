//! task 4514: HTTP リクエスト検証・ボディ上限・認証/CORS・エラー封筒の
//! 経路横断監査を、実ループバック (127.0.0.1 の実 TCP ソケット) 越しに固定する。
//!
//! 対象 (5 つの推論経路 + 管理系):
//! - OpenAI: `/v1/chat/completions`, `/v1/completions`
//! - Anthropic: `/v1/messages`
//! - Ollama: `/api/chat`, `/api/generate`
//! - 認証: `/v1/models` ほか全 POST 経路 / 不要: `/health`
//!
//! 固定する契約 (既存テストが個別に押さえている性質を 1 つの行列に集約する):
//! - 壊れた JSON / 空ボディ / 深い入れ子 / 上限超過は 400 か 413 で、
//!   その経路のネイティブ封筒を返し、500 / panic / ハングを起こさない。
//! - `Content-Type` は検査されない (task 3316 / 3589 が固定済みの現行契約)。
//!   妥当な JSON なら `text/plain` でも受理され、壊れた JSON は 400。
//! - 数値・列挙パラメータの範囲外は経路ごとの現行契約どおりに
//!   400 または文書化された受理 (200) になる (Anthropic は temperature /
//!   top_p の範囲を見ない、Ollama の `num_predict <= 0` は未指定扱い)。
//! - 認証有効時、資格情報の欠落・不一致・空 Bearer・非 Bearer スキームは
//!   全経路で 401 + ネイティブ封筒。設定キーは本文にもヘッダにも現れない。
//! - 405 / 404 / 501 も JSON 封筒で返り、その後 `/health` は 200。
//! - 4xx を大量に浴びせた後もスケジューラのキュー / 実行中スロットは 0 に戻り、
//!   正常リクエストが 200 で通る (スロット漏れなし)。
//!
//! GPU・実モデル不要 (DummyModel)。固定 sleep は使わず、待機は期限付きポーリング。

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
use tokio::time::{timeout, Instant};

const CANONICAL: &str = "denno-test";
const BODY_LIMIT: usize = 64 * 1024;
const JSON_CT: &str = "application/json";
/// ハング検出用の上限 (ホスト速度に依存しない)。
const HANG_TIMEOUT: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------------------
// 経路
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
    OpenAiChat,
    OpenAiCompletions,
    OllamaChat,
    OllamaGenerate,
}

const ENDPOINTS: [Endpoint; 5] = [
    Endpoint::AnthropicMessages,
    Endpoint::OpenAiChat,
    Endpoint::OpenAiCompletions,
    Endpoint::OllamaChat,
    Endpoint::OllamaGenerate,
];

impl Endpoint {
    fn uri(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "/v1/messages",
            Endpoint::OpenAiChat => "/v1/chat/completions",
            Endpoint::OpenAiCompletions => "/v1/completions",
            Endpoint::OllamaChat => "/api/chat",
            Endpoint::OllamaGenerate => "/api/generate",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "anthropic/messages",
            Endpoint::OpenAiChat => "openai/chat",
            Endpoint::OpenAiCompletions => "openai/completions",
            Endpoint::OllamaChat => "ollama/chat",
            Endpoint::OllamaGenerate => "ollama/generate",
        }
    }

    fn style(self) -> Style {
        match self {
            Endpoint::AnthropicMessages => Style::Anthropic,
            Endpoint::OpenAiChat | Endpoint::OpenAiCompletions => Style::OpenAi,
            Endpoint::OllamaChat | Endpoint::OllamaGenerate => Style::Ollama,
        }
    }

    /// ダミーモデルで完走する最小の有効ボディ。
    fn valid_body(self) -> Value {
        match self {
            Endpoint::AnthropicMessages => json!({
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
// fixture
// ---------------------------------------------------------------------------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app_with(state: Arc<AppState>) -> Router {
    denno_server::router_with_body_limit(
        state,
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
// 生 HTTP/1.1 クライアント (Content-Length 応答のみ)
// ---------------------------------------------------------------------------

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "応答ボディが JSON でない ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// 1 リクエスト = 1 接続。ヘッダは呼び側が順序込みで決める。
async fn send(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Reply {
    let mut stream = timeout(HANG_TIMEOUT, TcpStream::connect(addr))
        .await
        .expect("接続がタイムアウト")
        .expect("接続できない");
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));

    let want_body = method != "HEAD";
    timeout(HANG_TIMEOUT, async {
        stream.write_all(head.as_bytes()).await.unwrap();
        stream.write_all(body).await.unwrap();
        stream.flush().await.unwrap();
        read_reply(&mut stream, want_body).await
    })
    .await
    .unwrap_or_else(|_| panic!("{method} {path}: 応答が {HANG_TIMEOUT:?} 以内に来ない (ハング)"))
}

async fn read_reply(stream: &mut TcpStream, want_body: bool) -> Reply {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 8192];

    async fn fill(stream: &mut TcpStream, buf: &mut Vec<u8>, tmp: &mut [u8]) {
        let n = timeout(HANG_TIMEOUT, stream.read(tmp))
            .await
            .expect("応答の読み取りがタイムアウト")
            .expect("応答の読み取りに失敗");
        assert!(
            n > 0,
            "応答が途中で切れた (EOF)。ここまで: {:?}",
            String::from_utf8_lossy(buf)
        );
        buf.extend_from_slice(&tmp[..n]);
    }

    while find_subslice(&buf, b"\r\n\r\n").is_none() {
        fill(stream, &mut buf, &mut tmp).await;
    }
    let head_end = find_subslice(&buf, b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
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
    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    for line in lines {
        let (k, v) = line
            .split_once(':')
            .unwrap_or_else(|| panic!("ヘッダ行が不正: {line:?}"));
        if k.trim().eq_ignore_ascii_case("content-length") {
            content_length = Some(v.trim().parse().expect("Content-Length が数値でない"));
        }
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    buf.drain(..head_end + 4);

    // 204 / 304 は本文を持たない (Content-Length も無い)。
    let want_body = want_body && status != 204 && status != 304;
    let n = if want_body {
        content_length.unwrap_or_else(|| {
            panic!(
                "JSON 応答に Content-Length が無い。ヘッダ: {head:?} / 残り: {:?}",
                String::from_utf8_lossy(&buf)
            )
        })
    } else {
        0
    };
    while buf.len() < n {
        fill(stream, &mut buf, &mut tmp).await;
    }
    Reply {
        status,
        headers,
        body: buf.drain(..n).collect(),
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

/// エラー応答が経路のネイティブ封筒になっていること。
fn assert_error_envelope(ep: Endpoint, status: u16, r: &Reply) {
    assert_eq!(
        r.header("content-type"),
        Some("application/json"),
        "{} {status}: Content-Type が application/json でない",
        ep.label()
    );
    let v = r.json();
    assert!(
        v.is_object(),
        "{} {status}: エラー応答が JSON オブジェクトでない: {v}",
        ep.label()
    );
    match ep.style() {
        Style::Anthropic => {
            assert_eq!(
                v["type"],
                "error",
                "{} {status}: Anthropic 封筒でない: {v}",
                ep.label()
            );
            assert!(
                v["error"]["type"].is_string() && v["error"]["message"].is_string(),
                "{} {status}: error.type / error.message が無い: {v}",
                ep.label()
            );
        }
        Style::OpenAi => {
            let e = &v["error"];
            assert!(
                e.is_object(),
                "{} {status}: OpenAI 封筒でない: {v}",
                ep.label()
            );
            assert!(
                e["message"].is_string() && !e["message"].as_str().unwrap().is_empty(),
                "{} {status}: error.message が空: {v}",
                ep.label()
            );
            assert!(
                e["type"].is_string(),
                "{} {status}: error.type が無い: {v}",
                ep.label()
            );
            assert!(
                e.get("param").is_some() && e.get("code").is_some(),
                "{} {status}: error.param / error.code が無い: {v}",
                ep.label()
            );
        }
        Style::Ollama => {
            assert!(
                v["error"].as_str().is_some_and(|m| !m.is_empty()),
                "{} {status}: Ollama 封筒でない: {v}",
                ep.label()
            );
        }
    }
}

fn assert_success(ep: Endpoint, r: &Reply) {
    assert_eq!(r.status, 200, "{}: 200 でない: {}", ep.label(), r.text());
    let v = r.json();
    assert!(
        v.get("error").is_none(),
        "{}: 成功応答に error が付いた: {v}",
        ep.label()
    );
}

/// OpenAI の 400 で `error.param` が期待どおりであること。
fn assert_openai_param(r: &Reply, param: &str) {
    let v = r.json();
    assert_eq!(
        v["error"]["param"], param,
        "error.param が {param} でない: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
}

async fn get_health(addr: std::net::SocketAddr) -> Reply {
    send(addr, "GET", "/health", &[], b"").await
}

async fn assert_health_ok(addr: std::net::SocketAddr, ctx: &str) {
    let r = get_health(addr).await;
    assert_eq!(r.status, 200, "{ctx}: /health が 200 でない: {}", r.text());
    assert_eq!(
        r.json()["status"],
        "ok",
        "{ctx}: /health の本文: {}",
        r.text()
    );
}

// ---------------------------------------------------------------------------
// 1. 壊れたボディ / 深い入れ子 / 空 / 上限超過
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_bodies_are_clean_4xx_and_server_stays_healthy() {
    let addr = serve(app_with(state(None))).await;

    for ep in ENDPOINTS {
        // 空ボディ
        let r = send(addr, "POST", ep.uri(), &[("content-type", JSON_CT)], b"").await;
        assert_eq!(r.status, 400, "{}: 空ボディ", ep.label());
        assert_error_envelope(ep, 400, &r);

        // 壊れた JSON
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            b"{\"model\": \"denno-test\", \"messages\": [",
        )
        .await;
        assert_eq!(r.status, 400, "{}: 壊れた JSON", ep.label());
        assert_error_envelope(ep, 400, &r);

        // トップレベルが配列
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            b"[1, 2, 3]",
        )
        .await;
        assert_eq!(r.status, 400, "{}: トップレベル配列", ep.label());
        assert_error_envelope(ep, 400, &r);

        // 深い入れ子 (5,000 段)。スタックオーバーフローせず 400。
        let mut nested = String::with_capacity(10_002);
        nested.push_str(&"[".repeat(5_000));
        nested.push_str(&"]".repeat(5_000));
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            nested.as_bytes(),
        )
        .await;
        assert_eq!(r.status, 400, "{}: 深い入れ子", ep.label());
        assert_error_envelope(ep, 400, &r);

        // ボディ上限超過 (413)。413 は未読ボディを捨てる既存契約なので
        // 接続は閉じるが、サーバは健常でなければならない。
        let oversized = vec![b'x'; BODY_LIMIT + 4096];
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            &oversized,
        )
        .await;
        assert_eq!(r.status, 413, "{}: 上限超過", ep.label());
        assert_error_envelope(ep, 413, &r);

        assert_health_ok(addr, &format!("{}: 4xx の後", ep.label())).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wrong_content_type_is_documented_contract_not_500() {
    let addr = serve(app_with(state(None))).await;
    for ep in ENDPOINTS {
        // 妥当な JSON は Content-Type を見られない (現行契約 = 受理)。
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", "text/plain")],
            &ep.valid_bytes(),
        )
        .await;
        assert_eq!(
            r.status,
            200,
            "{}: 妥当な JSON + text/plain が受理されない: {}",
            ep.label(),
            r.text()
        );
        assert_success(ep, &r);

        // 壊れたボディなら Content-Type に関係なく 400。
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", "text/plain")],
            b"not json at all",
        )
        .await;
        assert_eq!(r.status, 400, "{}: text/plain + 壊れたボディ", ep.label());
        assert_error_envelope(ep, 400, &r);

        // Content-Type 無しでも同じ。
        let r = send(addr, "POST", ep.uri(), &[], b"not json at all").await;
        assert_eq!(
            r.status,
            400,
            "{}: Content-Type 無し + 壊れたボディ",
            ep.label()
        );
        assert_error_envelope(ep, 400, &r);

        assert_health_ok(addr, &format!("{}: Content-Type 行列の後", ep.label())).await;
    }
}

// ---------------------------------------------------------------------------
// 2. 数値・列挙パラメータ
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn openai_numeric_and_enum_params_are_validated() {
    let addr = serve(app_with(state(None))).await;

    struct Case {
        name: &'static str,
        apply: fn(&mut Value),
        param: &'static str,
    }
    let cases = [
        Case {
            name: "n=0",
            apply: |b| b["n"] = json!(0),
            param: "n",
        },
        Case {
            name: "n=1000",
            apply: |b| b["n"] = json!(1000),
            param: "n",
        },
        Case {
            name: "max_tokens=-1",
            apply: |b| b["max_tokens"] = json!(-1),
            param: "max_tokens",
        },
        Case {
            name: "max_tokens=u64::MAX",
            apply: |b| b["max_tokens"] = json!(u64::MAX),
            param: "max_tokens",
        },
        Case {
            name: "max_completion_tokens=-5",
            apply: |b| b["max_completion_tokens"] = json!(-5),
            param: "max_completion_tokens",
        },
        Case {
            name: "temperature=-0.5",
            apply: |b| b["temperature"] = json!(-0.5),
            param: "temperature",
        },
        Case {
            name: "temperature=1e39 (f32 overflow)",
            apply: |b| b["temperature"] = json!(1e39),
            param: "temperature",
        },
        Case {
            name: "top_p=0",
            apply: |b| b["top_p"] = json!(0.0),
            param: "top_p",
        },
        Case {
            name: "top_p=1.5",
            apply: |b| b["top_p"] = json!(1.5),
            param: "top_p",
        },
        Case {
            name: "top_p=-0.1",
            apply: |b| b["top_p"] = json!(-0.1),
            param: "top_p",
        },
    ];

    for ep in [Endpoint::OpenAiChat, Endpoint::OpenAiCompletions] {
        for case in &cases {
            let mut body = ep.valid_body();
            (case.apply)(&mut body);
            let r = send(
                addr,
                "POST",
                ep.uri(),
                &[("content-type", JSON_CT)],
                &serde_json::to_vec(&body).unwrap(),
            )
            .await;
            assert_eq!(
                r.status,
                400,
                "{} {}: 400 でない: {}",
                ep.label(),
                case.name,
                r.text()
            );
            assert_error_envelope(ep, 400, &r);
            assert_openai_param(&r, case.param);
            assert_health_ok(addr, &format!("{} {}", ep.label(), case.name)).await;
        }

        // 空 messages / prompt / 必須欠落
        let mut bad = vec![("missing required", json!({}))];
        if ep == Endpoint::OpenAiChat {
            bad.push(("messages=[]", {
                let mut b = ep.valid_body();
                b["messages"] = json!([]);
                b
            }));
        } else {
            bad.push(("prompt=\"\"", {
                let mut b = ep.valid_body();
                b["prompt"] = json!("");
                b
            }));
        }
        for (name, body) in bad {
            let r = send(
                addr,
                "POST",
                ep.uri(),
                &[("content-type", JSON_CT)],
                &serde_json::to_vec(&body).unwrap(),
            )
            .await;
            assert_eq!(
                r.status,
                400,
                "{} {}: 400 でない: {}",
                ep.label(),
                name,
                r.text()
            );
            assert_error_envelope(ep, 400, &r);
        }
        // `model` 未指定は空文字の既定名として受理される (現行契約)。
        let mut body = ep.valid_body();
        body.as_object_mut().unwrap().remove("model");
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            &serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(
            r.status,
            200,
            "{}: model 未指定は既定名として受理されるはず: {}",
            ep.label(),
            r.text()
        );
        assert_success(ep, &r);
    }
    let r = send(
        addr,
        "POST",
        Endpoint::OpenAiChat.uri(),
        &[("content-type", JSON_CT)],
        br#"{"model":"denno-test","messages":[{"role":"user","content":"t"}],"temperature":NaN}"#,
    )
    .await;
    assert_eq!(r.status, 400, "NaN リテラルが 400 でない: {}", r.text());
    assert_error_envelope(Endpoint::OpenAiChat, 400, &r);

    assert_health_ok(addr, "OpenAI パラメータ行列の後").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn anthropic_numeric_params_follow_documented_contract() {
    let addr = serve(app_with(state(None))).await;
    let ep = Endpoint::AnthropicMessages;

    // 400 になるもの
    for (name, apply) in [
        (
            "max_tokens=-1",
            (|b: &mut Value| b["max_tokens"] = json!(-1)) as fn(&mut Value),
        ),
        ("max_tokens=u64::MAX (型)", |b| {
            b["max_tokens"] = json!([1, 2])
        }),
        ("top_k=-1", |b| b["top_k"] = json!(-1)),
        ("no_repeat_ngram_size=1", |b| {
            b["no_repeat_ngram_size"] = json!(1)
        }),
    ] {
        let mut body = ep.valid_body();
        apply(&mut body);
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            &serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(r.status, 400, "{name}: 400 でない: {}", r.text());
        assert_error_envelope(ep, 400, &r);
    }

    // 受理されるもの (現行契約): temperature / top_p の範囲は見ない。
    for (name, apply) in [
        (
            "temperature=-1",
            (|b: &mut Value| b["temperature"] = json!(-1.0)) as fn(&mut Value),
        ),
        ("top_p=1.5", |b| b["top_p"] = json!(1.5)),
        ("max_tokens=u64::MAX", |b| b["max_tokens"] = json!(u64::MAX)),
    ] {
        let mut body = ep.valid_body();
        apply(&mut body);
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            &serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(
            r.status,
            200,
            "{name}: 現行契約では受理されるはず: {}",
            r.text()
        );
        assert_success(ep, &r);
    }

    // 空 messages / 必須欠落
    for (name, body) in [
        ("messages=[]", {
            let mut b = ep.valid_body();
            b["messages"] = json!([]);
            b
        }),
        ("missing model", {
            let mut b = ep.valid_body();
            b.as_object_mut().unwrap().remove("model");
            b
        }),
        ("missing messages", {
            let mut b = ep.valid_body();
            b.as_object_mut().unwrap().remove("messages");
            b
        }),
    ] {
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            &serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(r.status, 400, "{name}: 400 でない: {}", r.text());
        assert_error_envelope(ep, 400, &r);
    }

    assert_health_ok(addr, "Anthropic パラメータ行列の後").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ollama_numeric_params_follow_documented_contract() {
    let addr = serve(app_with(state(None))).await;

    for ep in [Endpoint::OllamaChat, Endpoint::OllamaGenerate] {
        // 400: i64 範囲外 / 非有限
        for (name, apply) in [
            (
                "num_predict=u64::MAX",
                (|b: &mut Value| b["options"]["num_predict"] = json!(u64::MAX)) as fn(&mut Value),
            ),
            ("temperature=1e39", |b| {
                b["options"]["temperature"] = json!(1e39)
            }),
            ("top_p=1e39", |b| b["options"]["top_p"] = json!(1e39)),
            ("options=文字列", |b| {
                b["options"] = json!("not-an-object")
            }),
        ] {
            let mut body = ep.valid_body();
            apply(&mut body);
            let r = send(
                addr,
                "POST",
                ep.uri(),
                &[("content-type", JSON_CT)],
                &serde_json::to_vec(&body).unwrap(),
            )
            .await;
            assert_eq!(
                r.status,
                400,
                "{} {name}: 400 でない: {}",
                ep.label(),
                r.text()
            );
            assert_error_envelope(ep, 400, &r);
        }

        // 受理されるもの (現行契約): num_predict <= 0 は未指定扱い、
        // temperature / top_p の範囲は拒否しない。
        for (name, apply) in [
            (
                "num_predict=-1",
                (|b: &mut Value| b["options"]["num_predict"] = json!(-1)) as fn(&mut Value),
            ),
            ("temperature=-1", |b| {
                b["options"]["temperature"] = json!(-1.0)
            }),
            ("top_p=-0.5", |b| b["options"]["top_p"] = json!(-0.5)),
            ("n=0 (未知キー)", |b| b["n"] = json!(0)),
        ] {
            let mut body = ep.valid_body();
            apply(&mut body);
            let r = send(
                addr,
                "POST",
                ep.uri(),
                &[("content-type", JSON_CT)],
                &serde_json::to_vec(&body).unwrap(),
            )
            .await;
            assert_eq!(
                r.status,
                200,
                "{} {name}: 現行契約では受理されるはず: {}",
                ep.label(),
                r.text()
            );
            assert_success(ep, &r);
        }

        // 空 messages / prompt / 必須欠落
        let mut bad = vec![("missing required", json!({}))];
        if ep == Endpoint::OllamaChat {
            bad.push(("messages=[]", {
                let mut b = ep.valid_body();
                b["messages"] = json!([]);
                b
            }));
        } else {
            bad.push(("prompt=\"\"", {
                let mut b = ep.valid_body();
                b["prompt"] = json!("");
                b
            }));
        }
        for (name, body) in bad {
            let r = send(
                addr,
                "POST",
                ep.uri(),
                &[("content-type", JSON_CT)],
                &serde_json::to_vec(&body).unwrap(),
            )
            .await;
            assert_eq!(
                r.status,
                400,
                "{} {name}: 400 でない: {}",
                ep.label(),
                r.text()
            );
            assert_error_envelope(ep, 400, &r);
        }
    }

    assert_health_ok(addr, "Ollama パラメータ行列の後").await;
}

// ---------------------------------------------------------------------------
// 3. 認証 / Bearer / x-api-key
// ---------------------------------------------------------------------------

const KEY: &str = "sk-4514-primary-key";
const OTHER_KEY: &str = "sk-4514-wrong-key";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_is_enforced_on_all_routes_without_leaking_the_key() {
    let addr = serve(app_with(state(Some(KEY)))).await;

    let mut responses: Vec<(String, Reply)> = Vec::new();
    for ep in ENDPOINTS {
        for (name, headers) in [
            ("missing", vec![]),
            ("wrong x-api-key", vec![("x-api-key", OTHER_KEY)]),
            ("empty x-api-key", vec![("x-api-key", "")]),
            ("empty bearer", vec![("authorization", "Bearer ")]),
            (
                "basic scheme",
                vec![("authorization", "Basic sk-4514-primary-key")],
            ),
            (
                "wrong bearer",
                vec![("authorization", "Bearer sk-4514-wrong-key")],
            ),
        ] {
            let r = send(
                addr,
                "POST",
                ep.uri(),
                &[vec![("content-type", JSON_CT)], headers].concat(),
                &ep.valid_bytes(),
            )
            .await;
            assert_eq!(
                r.status,
                401,
                "{} {name}: 401 でない: {}",
                ep.label(),
                r.text()
            );
            assert_error_envelope(ep, 401, &r);
            responses.push((format!("{} {name}", ep.label()), r));
        }

        // 受理: x-api-key (ヘッダ名の大小は HTTP 上同じ) / 小文字 bearer /
        // 余分な OWS 付き bearer。
        for (name, headers) in [
            ("x-api-key", vec![("X-Api-Key", KEY)]),
            (
                "bearer lower",
                vec![("authorization", "bearer sk-4514-primary-key")],
            ),
            (
                "bearer padded",
                vec![("authorization", "Bearer   sk-4514-primary-key  ")],
            ),
        ] {
            let r = send(
                addr,
                "POST",
                ep.uri(),
                &[vec![("content-type", JSON_CT)], headers].concat(),
                &ep.valid_bytes(),
            )
            .await;
            assert_eq!(
                r.status,
                200,
                "{} {name}: 受理されない: {}",
                ep.label(),
                r.text()
            );
        }

        // 両ヘッダで片方だけ一致すれば受理。
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[
                ("content-type", JSON_CT),
                ("x-api-key", OTHER_KEY),
                ("authorization", "Bearer sk-4514-primary-key"),
            ],
            &ep.valid_bytes(),
        )
        .await;
        assert_eq!(
            r.status,
            200,
            "{}: 片方一致で受理されない: {}",
            ep.label(),
            r.text()
        );
    }

    // GET /v1/models も認証必須。/health は不要。
    let r = send(addr, "GET", "/v1/models", &[], b"").await;
    assert_eq!(r.status, 401, "/v1/models が認証不要になっている");
    responses.push(("/v1/models missing".to_string(), r));

    let r = send(addr, "GET", "/v1/models", &[("x-api-key", KEY)], b"").await;
    assert_eq!(
        r.status,
        200,
        "/v1/models が正しいキーで 200 でない: {}",
        r.text()
    );

    let r = get_health(addr).await;
    assert_eq!(r.status, 200, "/health が認証を要求している: {}", r.text());

    // 401 の本文・ヘッダに設定キーや内部パスが漏れていないこと。
    for (ctx, r) in &responses {
        let text = r.text();
        assert!(
            !text.contains(KEY),
            "{ctx}: 401 本文に設定キーが漏れた: {text}"
        );
        assert!(
            !text.contains(OTHER_KEY),
            "{ctx}: 401 本文に送信キーが漏れた: {text}"
        );
        for bad in ["/work/", ".rs:", "panicked", "denno-server/src"] {
            assert!(
                !text.contains(bad),
                "{ctx}: 401 本文に内部情報 {bad}: {text}"
            );
        }
        for (name, value) in &r.headers {
            assert!(
                !value.contains(KEY),
                "{ctx}: 401 ヘッダ {name} に設定キーが漏れた: {value}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_disabled_accepts_all_routes() {
    let addr = serve(app_with(state(None))).await;
    for ep in ENDPOINTS {
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            &ep.valid_bytes(),
        )
        .await;
        assert_eq!(
            r.status,
            200,
            "{}: 認証無効時に受理されない: {}",
            ep.label(),
            r.text()
        );
    }
    let r = send(addr, "GET", "/v1/models", &[], b"").await;
    assert_eq!(r.status, 200, "認証無効時の /v1/models: {}", r.text());
}

// ---------------------------------------------------------------------------
// 4. メソッド不許可 / 未知ルート / ヘッダ端
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn method_and_unknown_route_edges_return_json_and_health_recovers() {
    let addr = serve(app_with(state(None))).await;

    // 既知ルートへの未対応メソッドは 405 + Allow + OpenAI 封筒。
    for (method, path) in [
        ("GET", "/v1/chat/completions"),
        ("GET", "/api/chat"),
        ("POST", "/health"),
        ("DELETE", "/health"),
        ("PUT", "/v1/messages"),
    ] {
        let r = send(addr, method, path, &[], b"").await;
        assert_eq!(r.status, 405, "{method} {path}: 405 でない: {}", r.text());
        assert_eq!(
            r.header("content-type"),
            Some("application/json"),
            "{method} {path}: 405 が JSON でない"
        );
        let v = r.json();
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "{method} {path}: {v}"
        );
        assert_eq!(
            v["error"]["code"], "method_not_allowed",
            "{method} {path}: {v}"
        );
        let allow = r
            .header("allow")
            .unwrap_or_else(|| panic!("{method} {path}: 405 に Allow ヘッダが無い"));
        assert!(
            allow
                .split(',')
                .any(|m| m.trim() == "POST" || m.trim() == "GET"),
            "{method} {path}: Allow が不正: {allow}"
        );
    }

    // 未知ルートは 404 + OpenAI 封筒 (credential 形のクエリは伏せ字)。
    for (method, path) in [
        ("GET", "/definitely-not-a-route-4514"),
        ("POST", "/v1/nope?api_key=sk-should-be-redacted"),
    ] {
        let r = send(addr, method, path, &[], b"{}").await;
        assert_eq!(r.status, 404, "{method} {path}: 404 でない: {}", r.text());
        let v = r.json();
        assert_eq!(v["error"]["code"], "unknown_route", "{method} {path}: {v}");
        let text = r.text();
        assert!(
            !text.contains("sk-should-be-redacted"),
            "{method} {path}: 404 に credential が漏れた: {text}"
        );
    }

    // 未実装の既知 OpenAI 経路は 501。
    let r = send(
        addr,
        "POST",
        "/v1/embeddings",
        &[("content-type", JSON_CT)],
        b"{}",
    )
    .await;
    assert_eq!(r.status, 501, "embeddings が 501 でない: {}", r.text());
    let v = r.json();
    assert_eq!(v["error"]["code"], "not_implemented", "{v}");

    // HEAD /health は 200 (本文なし)。
    let r = send(addr, "HEAD", "/health", &[], b"").await;
    assert_eq!(r.status, 200, "HEAD /health が 200 でない");

    assert_health_ok(addr, "405/404/501 の後").await;
}

// ---------------------------------------------------------------------------
// 5. CORS プリフライト / 実リクエストのヘッダ
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cors_preflight_and_actual_request_headers_are_sane() {
    let addr = serve(app_with(state(None))).await;

    // 既定はループバックのみ許可。プリフライトは 204 で完結する。
    let r = send(
        addr,
        "OPTIONS",
        "/v1/messages",
        &[
            ("origin", "http://localhost:3000"),
            ("access-control-request-method", "POST"),
            ("access-control-request-headers", "content-type, x-api-key"),
        ],
        b"",
    )
    .await;
    assert_eq!(r.status, 204, "プリフライトが 204 でない: {}", r.text());
    assert_eq!(
        r.header("access-control-allow-origin"),
        Some("http://localhost:3000"),
        "許可オリジンが echo されない"
    );
    let methods = r.header("access-control-allow-methods").unwrap_or("");
    assert!(methods.contains("POST"), "allow-methods: {methods:?}");
    let allowed = r.header("access-control-allow-headers").unwrap_or("");
    assert!(
        allowed.to_ascii_lowercase().contains("x-api-key"),
        "allow-headers: {allowed:?}"
    );

    // 不許可オリジンには ACAO を付けない (500 にもしない)。
    let r = send(
        addr,
        "OPTIONS",
        "/v1/messages",
        &[
            ("origin", "https://evil.example"),
            ("access-control-request-method", "POST"),
        ],
        b"",
    )
    .await;
    assert_eq!(r.status, 204, "不許可オリジンのプリフライトが 204 でない");
    assert_eq!(
        r.header("access-control-allow-origin"),
        None,
        "不許可オリジンに ACAO が付いた"
    );

    // 実リクエストにも許可オリジンのヘッダが付く。
    let r = send(
        addr,
        "POST",
        "/v1/messages",
        &[
            ("content-type", JSON_CT),
            ("origin", "http://127.0.0.1:5173"),
        ],
        &Endpoint::AnthropicMessages.valid_bytes(),
    )
    .await;
    assert_eq!(r.status, 200, "実リクエストが 200 でない: {}", r.text());
    assert_eq!(
        r.header("access-control-allow-origin"),
        Some("http://127.0.0.1:5173"),
        "実リクエストに ACAO が付かない"
    );

    assert_health_ok(addr, "CORS 行列の後").await;
}

// ---------------------------------------------------------------------------
// 6. 4xx ストーム後のスロット / キュー漏れ
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn error_storm_leaks_no_scheduler_slots() {
    let shared = state(None);
    let addr = serve(app_with(shared.clone())).await;

    // 5 経路 × 5 種の 4xx を 3 周。すべて応答が返る (= ハングしない) こと。
    for _ in 0..3 {
        for ep in ENDPOINTS {
            let bodies: [&[u8]; 5] = [
                b"",
                b"{",
                b"[]",
                b"{}",
                b"{\"model\":\"denno-test\",\"messages\":\"not-an-array\"}",
            ];
            for body in bodies {
                let r = send(addr, "POST", ep.uri(), &[("content-type", JSON_CT)], body).await;
                assert!(
                    (400..500).contains(&r.status),
                    "{}: 4xx でない: {} {}",
                    ep.label(),
                    r.status,
                    r.text()
                );
            }
        }
    }

    // 正常リクエストが通り、キュー / 実行中スロットが 0 に戻る。
    for ep in ENDPOINTS {
        let r = send(
            addr,
            "POST",
            ep.uri(),
            &[("content-type", JSON_CT)],
            &ep.valid_bytes(),
        )
        .await;
        assert_eq!(
            r.status,
            200,
            "{}: ストーム後の正常リクエストが 200 でない: {}",
            ep.label(),
            r.text()
        );
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if shared.scheduler.pending() == 0 && shared.scheduler.in_flight() == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "スケジューラが idle に戻らない: pending={} in_flight={}",
            shared.scheduler.pending(),
            shared.scheduler.in_flight()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let r = send(addr, "GET", "/ready", &[], b"").await;
    assert_eq!(r.status, 200, "/ready が 200 でない: {}", r.text());
    let v = r.json();
    assert_eq!(v["pending"], 0, "/ready: キューが残っている: {v}");
    assert_eq!(v["in_flight"], 0, "/ready: 実行中スロットが残っている: {v}");

    assert_health_ok(addr, "4xx ストームの後").await;
}
