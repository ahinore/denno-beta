//! task 4539: 非チャット HTTP ルートの CPU 監査 (実ループバック)。
//!
//! 対象 (`crates/denno-server/src/`):
//! - OpenAI: `POST /v1/completions` (非ストリーム + SSE)、`GET /v1/models`,
//!   `GET /v1/models/:id`
//! - Ollama: `POST /api/generate` (NDJSON / 非ストリーム、`raw` true/false)、
//!   `GET /api/tags`、`POST /api/show`、`GET /api/ps`、`GET /api/version`
//! - 運用: `GET /health`、`GET /ready`、`GET /metrics`、`GET /v1/cache/stats`、
//!   `DELETE /v1/cache`
//!
//! 固定する契約:
//! - `/v1/completions` は文字列プロンプトと 1 要素配列を同じ本文へ正規化し、
//!   `echo` / `stop` / `max_tokens=0` / 空プロンプトを文書どおりに扱う
//!   (空・batch・型違いは 400 + `error.param`)。
//! - SSE は `data: [DONE]\n\n` で厳密に終わり、`[DONE]` は 1 回だけ。chunk の
//!   `id` / `created` / `model` はストリーム内で一貫し、連結本文は非ストリームと一致。
//! - Ollama の NDJSON は `done: false -> true`、最終行だけ `done: true`。
//!   `raw: true` は `/v1/completions` と同じ raw 経路、`raw: false` は
//!   `/api/chat` と同じ chat 経路なので本文が一致する。
//! - `/api/tags` / `/api/show` / `/api/ps` のスキーマ不変条件、未知モデルは 404。
//! - `/metrics` は Prometheus text exposition format 0.0.4 として厳密に解析でき、
//!   counter は 2 回のスクレイプで単調。混在トラフィック後もスロット漏れが無い。
//!
//! GPU・実モデル不要 (DummyModel)。固定 sleep は使わず、待機は期限付きポーリング。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::testutil::DummyModel;
use denno_engine::Engine;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{timeout, Instant};

const CANONICAL: &str = "denno-test";
const BODY_LIMIT: usize = 64 * 1024;
const HANG_TIMEOUT: Duration = Duration::from_secs(15);

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state() -> Arc<AppState> {
    let tok = denno_engine::testutil::dummy_tokenizer().expect("dummy tokenizer");
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 32);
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

fn app_with(state: Arc<AppState>) -> Router {
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        denno_server::ratelimit::RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

/// 実 TCP ポートで serve する。addr と state を返す。
async fn serve() -> (std::net::SocketAddr, Arc<AppState>) {
    let state = state();
    let app = app_with(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, state)
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (Connection: close、chunked デコード)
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

/// 1 リクエスト = 1 接続。応答を最後まで読む (Connection: close)。
async fn request(addr: std::net::SocketAddr, method: &str, path: &str, body: &[u8]) -> Reply {
    let mut s = timeout(HANG_TIMEOUT, TcpStream::connect(addr))
        .await
        .expect("接続がタイムアウト")
        .expect("接続できない");
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut buf = Vec::new();
    timeout(HANG_TIMEOUT, async {
        s.write_all(head.as_bytes()).await.unwrap();
        s.write_all(body).await.unwrap();
        s.flush().await.unwrap();
        s.read_to_end(&mut buf).await.unwrap();
    })
    .await
    .unwrap_or_else(|_| panic!("{method} {path}: {HANG_TIMEOUT:?} 以内に応答が終わらない"));

    let sep = find_sub(&buf, b"\r\n\r\n")
        .unwrap_or_else(|| panic!("{method} {path}: ヘッダ区切りが無い"));
    let head = String::from_utf8_lossy(&buf[..sep]).into_owned();
    let raw_body = &buf[sep + 4..];
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body = if chunked {
        dechunk(raw_body)
    } else {
        raw_body.to_vec()
    };

    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("ステータス行が無い");
    assert!(
        status_line.starts_with("HTTP/1.1 "),
        "{method} {path}: ステータス行が HTTP/1.1 でない: {status_line:?}"
    );
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap_or_else(|| panic!("{method} {path}: ステータスコードが読めない"))
        .parse()
        .unwrap_or_else(|_| panic!("{method} {path}: ステータスコードが読めない"));
    let headers = lines
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (k, v) = l
                .split_once(':')
                .unwrap_or_else(|| panic!("{method} {path}: ヘッダ行が不正: {l:?}"));
            (k.trim().to_string(), v.trim().to_string())
        })
        .collect();
    Reply {
        status,
        headers,
        body,
    }
}

async fn post_json(addr: std::net::SocketAddr, path: &str, body: &Value) -> Reply {
    request(addr, "POST", path, &serde_json::to_vec(body).unwrap()).await
}

async fn get(addr: std::net::SocketAddr, path: &str) -> Reply {
    request(addr, "GET", path, b"").await
}

// ---------------------------------------------------------------------------
// SSE / NDJSON 分解
// ---------------------------------------------------------------------------

/// SSE 本文を `data:` ペイロード列へ分解する。
///
/// keep-alive コメント (`: ping`) だけ許容し、`event:` / `id:` / `retry:` 行や
/// 空 `data:` 行、1 フレーム複数 `data:` 行は監査違反として落とす。
fn sse_frames(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    for frame in body.split("\n\n") {
        let frame = frame.trim_end_matches('\n');
        if frame.is_empty() {
            continue;
        }
        if frame.starts_with(':') {
            assert_eq!(frame, ": ping", "keep-alive 以外のコメント行: {frame:?}");
            continue;
        }
        let mut data: Option<&str> = None;
        for line in frame.lines() {
            assert!(!line.starts_with("event:"), "SSE に event: 行: {frame:?}");
            assert!(!line.starts_with("id:"), "SSE に id: 行: {frame:?}");
            assert!(!line.starts_with("retry:"), "SSE に retry: 行: {frame:?}");
            let d = line
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("data: で始まらない SSE 行: {line:?}"));
            assert!(!d.is_empty(), "空ペイロードの data 行: {frame:?}");
            assert!(data.is_none(), "1 フレームに data 行が複数: {frame:?}");
            data = Some(d);
        }
        out.push(data.expect("data 行の無いフレーム").to_string());
    }
    out
}

/// `[DONE]` より前の chunk を JSON として返す。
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

/// NDJSON 本文を 1 行 1 JSON として返す。空行と末尾改行だけ許容する。
fn ndjson(body: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for line in body.split('\n') {
        if line.is_empty() {
            continue;
        }
        out.push(
            serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {line:?}")),
        );
    }
    assert!(!out.is_empty(), "NDJSON が空: {body:?}");
    out
}

// ---------------------------------------------------------------------------
// Prometheus text format 0.0.4 の厳格パーサ
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct Prom {
    /// `# TYPE` で宣言された counter の系列名。
    counter_names: BTreeSet<String>,
    /// サンプル行のキー (`name{labels}` または `name`) -> 値。
    samples: BTreeMap<String, f64>,
}

impl Prom {
    fn get(&self, name: &str) -> f64 {
        *self
            .samples
            .get(name)
            .unwrap_or_else(|| panic!("系列 {name} が無い"))
    }
}

/// text exposition format 0.0.4 を厳格に解析する。
///
/// - `#` 行は `# HELP name ...` / `# TYPE name type` の形のみ。
/// - サンプル行は `name value` または `name{label="v",...} value`。
/// - 値は有限の f64。ラベル部の `"` は偶数個で閉じている。
fn parse_prom(body: &str) -> Prom {
    let mut p = Prom::default();
    for line in body.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            let rest = rest.trim_start();
            let mut it = rest.splitn(3, ' ');
            let kind = it.next().unwrap_or("");
            let name = it
                .next()
                .unwrap_or_else(|| panic!("# 行に名前が無い: {line:?}"));
            assert!(matches!(kind, "HELP" | "TYPE"), "未知の # 行: {line:?}");
            assert!(!name.is_empty(), "# 行の名前が空: {line:?}");
            if kind == "TYPE" {
                let ty = it
                    .next()
                    .unwrap_or_else(|| panic!("# TYPE に型が無い: {line:?}"));
                assert!(
                    matches!(
                        ty,
                        "counter" | "gauge" | "histogram" | "summary" | "untyped"
                    ),
                    "未知のメトリクス型 {ty:?}: {line:?}"
                );
                if ty == "counter" {
                    p.counter_names.insert(name.to_string());
                }
            }
            continue;
        }
        let (series, value_str) = line
            .rsplit_once(' ')
            .unwrap_or_else(|| panic!("サンプル行に値が無い: {line:?}"));
        let value: f64 = value_str
            .parse()
            .unwrap_or_else(|e| panic!("値 {value_str:?} が数値でない: {e}"));
        assert!(value.is_finite(), "値が非有限: {line:?}");
        assert!(!series.is_empty(), "系列名が空: {line:?}");
        if let Some((name, labels)) = series.split_once('{') {
            assert!(!name.is_empty(), "系列名が空: {line:?}");
            assert!(
                labels.ends_with('}'),
                "ラベル部が閉じ括弧で終わらない: {line:?}"
            );
            let inner = &labels[..labels.len() - 1];
            assert_eq!(
                inner.matches('"').count() % 2,
                0,
                "ラベル引用符が閉じない: {line:?}"
            );
            // `label="value"` の並びだけを許す。
            for pair in inner.split(',') {
                if pair.is_empty() {
                    continue;
                }
                let (k, v) = pair
                    .split_once('=')
                    .unwrap_or_else(|| panic!("ラベルに = が無い: {line:?}"));
                assert!(!k.trim().is_empty(), "ラベル名が空: {line:?}");
                assert!(
                    v.starts_with('"') && v.ends_with('"') && v.len() >= 2,
                    "ラベル値が引用されていない: {line:?}"
                );
            }
        } else {
            assert!(!series.contains(' '), "系列名に空白がある: {line:?}");
        }
        p.samples.insert(series.to_string(), value);
    }
    assert!(!p.samples.is_empty(), "/metrics にサンプルが無い");
    p
}

/// counter の単調性 (2 回のスクレイプで減らない) を確認する。
fn assert_counters_monotonic(before: &Prom, after: &Prom) {
    for (key, a) in &before.samples {
        let name = key.split('{').next().unwrap();
        if !before.counter_names.contains(name) {
            continue;
        }
        if let Some(b) = after.samples.get(key) {
            assert!(*b >= *a, "counter {key} が減った: {a} -> {b}");
        }
    }
}

// ---------------------------------------------------------------------------
// 1. /v1/completions 非ストリーム
// ---------------------------------------------------------------------------

#[tokio::test]
async fn completions_non_stream_schema_and_prompt_forms() {
    let (addr, _state) = serve().await;
    let base = json!({
        "model": CANONICAL,
        "prompt": "t0",
        "max_tokens": 3,
        "temperature": 0.0,
        "stream": false,
    });
    let r = post_json(addr, "/v1/completions", &base).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(
        r.header("content-type")
            .unwrap_or("")
            .starts_with("application/json"),
        "content-type = {:?}",
        r.header("content-type")
    );
    let v = r.json();
    assert_eq!(v["object"], "text_completion");
    let id = v["id"].as_str().expect("id が文字列でない");
    assert!(id.starts_with("cmpl-"), "id の形が想定外: {id:?}");
    assert_eq!(v["model"], CANONICAL);
    assert!(v["created"].as_u64().unwrap() > 0);
    assert_eq!(v["choices"].as_array().unwrap().len(), 1);
    let c = &v["choices"][0];
    assert_eq!(c["index"], 0);
    assert!(c["logprobs"].is_null());
    assert!(
        matches!(c["finish_reason"].as_str(), Some("stop") | Some("length")),
        "finish_reason = {}",
        c["finish_reason"]
    );
    let text = c["text"].as_str().expect("text が文字列でない");
    assert!(!text.is_empty(), "生成 text が空: {v}");
    let usage = &v["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(usage["completion_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap()
    );

    // 1 要素配列は同じ本文へ正規化される。
    let mut arr = base.clone();
    arr["prompt"] = json!(["t0"]);
    let r2 = post_json(addr, "/v1/completions", &arr).await;
    assert_eq!(r2.status, 200, "{}", r2.text());
    assert_eq!(r2.json()["choices"][0]["text"], c["text"]);
}

#[tokio::test]
async fn completions_echo_stop_and_zero_max_tokens() {
    let (addr, _state) = serve().await;

    // echo: true は text の先頭にプロンプト自身を付ける。
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": CANONICAL,
            "prompt": "t0",
            "max_tokens": 2,
            "temperature": 0.0,
            "echo": true,
        }),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let echoed = v["choices"][0]["text"].as_str().unwrap();
    assert!(
        echoed.starts_with("t0"),
        "echo の text が prompt で始まらない: {echoed:?}"
    );

    // echo: false (既定) では付かない。
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": CANONICAL,
            "prompt": "t0",
            "max_tokens": 2,
            "temperature": 0.0,
        }),
    )
    .await;
    let plain = r.json()["choices"][0]["text"].as_str().unwrap().to_string();
    assert!(
        !plain.starts_with("t0"),
        "echo 無しで prompt が付いている: {plain:?}"
    );

    // stop は finish_reason を stop にし、停止列より後を出さない。
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": CANONICAL,
            "prompt": "t0",
            "max_tokens": 32,
            "temperature": 0.0,
            "stop": ["t3"],
        }),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let sv = r.json();
    assert_eq!(sv["choices"][0]["finish_reason"], "stop");
    let stopped = sv["choices"][0]["text"].as_str().unwrap();
    assert!(
        !stopped.contains("t3"),
        "stop 列 t3 が出力に残っている: {stopped:?}"
    );

    // max_tokens = 0 は 0 トークン生成 (200、text 空、finish_reason length)。
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": CANONICAL,
            "prompt": "t0",
            "max_tokens": 0,
            "temperature": 0.0,
        }),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let zv = r.json();
    assert_eq!(zv["choices"][0]["text"], "");
    assert_eq!(zv["choices"][0]["finish_reason"], "length");
    assert_eq!(zv["usage"]["completion_tokens"], 0);
}

#[tokio::test]
async fn completions_rejects_empty_and_batch_prompts() {
    let (addr, _state) = serve().await;
    let cases = [
        (json!({"model": CANONICAL, "prompt": ""}), "prompt"),
        (json!({"model": CANONICAL, "prompt": [""]}), "prompt"),
        (
            json!({"model": CANONICAL, "prompt": ["t0", "t1"]}),
            "prompt",
        ),
        (json!({"model": CANONICAL, "prompt": [1]}), "prompt[0]"),
        (json!({"model": CANONICAL, "prompt": [1, 2]}), "prompt"),
        (json!({"model": CANONICAL, "prompt": 42}), "prompt"),
    ];
    for (body, want_param) in cases {
        let r = post_json(addr, "/v1/completions", &body).await;
        assert_eq!(r.status, 400, "body = {body} / {}", r.text());
        assert!(
            r.header("content-type")
                .unwrap_or("")
                .starts_with("application/json"),
            "content-type = {:?}",
            r.header("content-type")
        );
        let v = r.json();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["param"], want_param, "{v}");
        assert!(v["error"]["code"].is_null());
    }

    // 未知モデルは 404 (空文字は既定モデルとして受理)。
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({"model": "no-such-model", "prompt": "t0"}),
    )
    .await;
    assert_eq!(r.status, 404, "{}", r.text());
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");
}

// ---------------------------------------------------------------------------
// 2. /v1/completions SSE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn completions_stream_frames_and_done() {
    let (addr, _state) = serve().await;
    let body = json!({
        "model": CANONICAL,
        "prompt": "t0",
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": true,
    });

    // 非ストリーム本文を基準にする。
    let mut non = body.clone();
    non["stream"] = json!(false);
    let non_text = post_json(addr, "/v1/completions", &non).await.json()["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();

    let r = post_json(addr, "/v1/completions", &body).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(
        r.header("content-type")
            .unwrap_or("")
            .starts_with("text/event-stream"),
        "content-type = {:?}",
        r.header("content-type")
    );
    let text = r.text();
    assert!(
        text.ends_with("data: [DONE]\n\n"),
        "SSE が data: [DONE]\\n\\n で終わらない: {text:?}"
    );
    let frames = sse_frames(&text);
    let chunks = chunks_before_done(&frames);
    assert!(chunks.len() >= 2, "chunk が少なすぎる: {chunks:?}");

    let first = &chunks[0];
    let id = first["id"].as_str().unwrap();
    assert!(id.starts_with("cmpl-"));
    for c in &chunks {
        assert_eq!(c["object"], "text_completion");
        assert_eq!(c["id"], first["id"], "chunk 間で id が揺れる");
        assert_eq!(
            c["created"], first["created"],
            "chunk 間で created が揺れる"
        );
        assert_eq!(c["model"], CANONICAL);
        assert_eq!(c["choices"].as_array().unwrap().len(), 1);
    }

    // 最後の chunk だけ finish_reason が非 null。
    let (last, rest) = chunks.split_last().unwrap();
    for c in rest {
        assert!(c["choices"][0]["finish_reason"].is_null(), "{c}");
    }
    assert!(
        matches!(
            last["choices"][0]["finish_reason"].as_str(),
            Some("stop") | Some("length")
        ),
        "最終 chunk の finish_reason: {last}"
    );
    assert_eq!(last["choices"][0]["text"], "");

    // 連結本文 = 非ストリーム本文。
    let joined: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(joined, non_text);
}

#[tokio::test]
async fn completions_stream_echo_and_usage_trailer() {
    let (addr, _state) = serve().await;
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": CANONICAL,
            "prompt": "t0",
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true,
            "echo": true,
            "stream_options": {"include_usage": true},
        }),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.text());
    let frames = sse_frames(&r.text());
    let chunks = chunks_before_done(&frames);

    // echo: 先頭 chunk は prompt 自身。
    assert_eq!(chunks[0]["choices"][0]["text"], "t0");

    // usage トレーラは choices: [] の 1 個だけで、[DONE] の直前にある。
    let usage_chunks: Vec<&Value> = chunks
        .iter()
        .filter(|c| {
            c["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
        })
        .collect();
    assert_eq!(
        usage_chunks.len(),
        1,
        "usage chunk が 1 個でない: {chunks:?}"
    );
    assert_eq!(
        chunks.last().unwrap(),
        usage_chunks[0],
        "usage chunk が最後でない"
    );
    let u = &usage_chunks[0]["usage"];
    assert!(u["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(u["completion_tokens"].as_u64().unwrap() > 0);
}

// ---------------------------------------------------------------------------
// 3. /v1/models, /v1/models/:id
// ---------------------------------------------------------------------------

#[tokio::test]
async fn models_schema_invariants() {
    let (addr, _state) = serve().await;
    let r = get(addr, "/v1/models").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    assert_eq!(v["object"], "list");
    assert_eq!(v["has_more"], false);
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    let m = &data[0];
    assert_eq!(m["id"], CANONICAL);
    assert_eq!(m["object"], "model");
    assert_eq!(m["owned_by"], "denno");
    assert!(m["created"].as_u64().unwrap() > 0);
    let ctx = m["context_window"].as_u64().unwrap();
    assert!(ctx > 0);
    assert_eq!(m["context_length"].as_u64().unwrap(), ctx);
    assert_eq!(m["max_context_length"].as_u64().unwrap(), ctx);
    assert!(m["capabilities"]["openai"].as_bool().unwrap());
    assert!(m["capabilities"]["ollama"].as_bool().unwrap());

    // /v1/models/:id は同じ本文。
    let r = get(addr, &format!("/v1/models/{CANONICAL}")).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["id"], m["id"]);
    assert_eq!(r.json()["context_window"], m["context_window"]);

    // 未知 ID は 404。OpenAI 互換の契約どおり type は invalid_request_error
    // (既存 tests/models_edge_1449.rs 等で固定済み)。
    let r = get(addr, "/v1/models/no-such-model").await;
    assert_eq!(r.status, 404, "{}", r.text());
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");
}

// ---------------------------------------------------------------------------
// 4. /api/generate (非ストリーム / NDJSON / raw)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn generate_non_stream_and_ndjson_stream() {
    let (addr, _state) = serve().await;
    let body = json!({
        "model": CANONICAL,
        "prompt": "t0",
        "system": "You are a test.",
        "stream": false,
        "options": {"temperature": 0, "num_predict": 4},
    });
    let r = post_json(addr, "/api/generate", &body).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    assert_eq!(v["model"], CANONICAL);
    assert_eq!(v["done"], true);
    assert!(
        matches!(v["done_reason"].as_str(), Some("stop") | Some("length")),
        "done_reason = {}",
        v["done_reason"]
    );
    let full = v["response"].as_str().unwrap().to_string();
    assert!(!full.is_empty(), "response が空: {v}");
    assert!(v["prompt_eval_count"].as_u64().unwrap() > 0);
    assert!(v["eval_count"].as_u64().unwrap() > 0);
    assert_eq!(v["load_duration"], 0);
    assert!(v["created_at"].as_str().unwrap().ends_with('Z'));

    // raw: false は chat 経路なので /api/chat と同じ本文になる。
    let chat = post_json(
        addr,
        "/api/chat",
        &json!({
            "model": CANONICAL,
            "stream": false,
            "messages": [
                {"role": "system", "content": "You are a test."},
                {"role": "user", "content": "t0"},
            ],
            "options": {"temperature": 0, "num_predict": 4},
        }),
    )
    .await;
    assert_eq!(chat.status, 200, "{}", chat.text());
    assert_eq!(chat.json()["message"]["content"], full);

    // ストリーム (既定 true) は done: false -> true の NDJSON。
    let mut sbody = body.clone();
    sbody["stream"] = Value::Null;
    let r = post_json(addr, "/api/generate", &sbody).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(
        r.header("content-type")
            .unwrap_or("")
            .starts_with("application/x-ndjson"),
        "content-type = {:?}",
        r.header("content-type")
    );
    let lines = ndjson(&r.text());
    assert!(lines.len() >= 2, "行が少なすぎる: {lines:?}");
    for l in &lines {
        assert_eq!(l["model"], CANONICAL);
        assert_eq!(l["created_at"], lines[0]["created_at"]);
        assert!(l["created_at"].as_str().unwrap().ends_with('Z'));
    }
    let done: Vec<&Value> = lines.iter().filter(|l| l["done"] == true).collect();
    assert_eq!(done.len(), 1, "done:true 行が 1 本でない: {lines:?}");
    assert_eq!(lines.last().unwrap()["done"], true);
    for l in &lines[..lines.len() - 1] {
        assert_eq!(l["done"], false);
        assert!(l["response"].is_string());
    }
    let joined: String = lines
        .iter()
        .filter(|l| l["done"] == false)
        .filter_map(|l| l["response"].as_str())
        .collect();
    assert_eq!(joined, full);
    assert_eq!(done[0]["eval_count"], v["eval_count"]);
    assert_eq!(done[0]["prompt_eval_count"], v["prompt_eval_count"]);
}

#[tokio::test]
async fn generate_raw_matches_completions_and_rejects_empty_prompt() {
    let (addr, _state) = serve().await;
    // raw: true は /v1/completions と同じ submit_completion 経路。
    let prompt = "t0 t1";
    let gen = post_json(
        addr,
        "/api/generate",
        &json!({
            "model": CANONICAL,
            "prompt": prompt,
            "raw": true,
            "stream": false,
            "options": {"temperature": 0, "num_predict": 4},
        }),
    )
    .await;
    assert_eq!(gen.status, 200, "{}", gen.text());
    let gv = gen.json();
    let cmpl = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": CANONICAL,
            "prompt": prompt,
            "max_tokens": 4,
            "temperature": 0.0,
        }),
    )
    .await;
    assert_eq!(cmpl.status, 200, "{}", cmpl.text());
    assert_eq!(gv["response"], cmpl.json()["choices"][0]["text"]);
    assert!(gv["response"].as_str().unwrap().len() > 0);

    // 空 prompt は 400 (Ollama 封筒)。
    for body in [
        json!({"model": CANONICAL, "prompt": ""}),
        json!({"model": CANONICAL}),
    ] {
        let r = post_json(addr, "/api/generate", &body).await;
        assert_eq!(r.status, 400, "body = {body} / {}", r.text());
        assert!(
            r.header("content-type")
                .unwrap_or("")
                .starts_with("application/json"),
            "content-type = {:?}",
            r.header("content-type")
        );
        let v = r.json();
        assert!(v["error"].is_string(), "Ollama エラー封筒でない: {v}");
    }

    // 未知モデルは 404。
    let r = post_json(
        addr,
        "/api/generate",
        &json!({"model": "no-such-model", "prompt": "t0"}),
    )
    .await;
    assert_eq!(r.status, 404, "{}", r.text());
    assert!(r.json()["error"].is_string());
}

// ---------------------------------------------------------------------------
// 5. Ollama メタデータ: /api/tags, /api/show, /api/ps, /api/version
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_metadata_endpoints() {
    let (addr, _state) = serve().await;

    let r = get(addr, "/api/version").await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["version"], "0.1.0-denno");

    let r = get(addr, "/api/tags").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let models = v["models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    let m = &models[0];
    assert_eq!(m["name"], CANONICAL);
    assert_eq!(m["model"], CANONICAL);
    assert_eq!(m["size"], 0);
    let digest = m["digest"].as_str().unwrap();
    assert_eq!(digest.len(), 64, "digest が 64 hex でない: {digest:?}");
    assert!(
        digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "digest が hex でない: {digest:?}"
    );
    let modified = m["modified_at"].as_str().unwrap();
    assert!(modified.ends_with('Z'), "modified_at = {modified:?}");
    assert!(modified.contains('T'), "modified_at = {modified:?}");
    assert_eq!(m["details"]["format"], "gguf");
    assert_eq!(m["details"]["family"], "denno");

    let r = get(addr, "/api/ps").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let pv = r.json();
    let ps = pv["models"].as_array().unwrap();
    assert_eq!(ps.len(), 1);
    assert_eq!(ps[0]["name"], CANONICAL);
    assert_eq!(ps[0]["size"], 0);
    assert_eq!(ps[0]["size_vram"], 0);
    assert!(ps[0]["expires_at"].as_str().unwrap().ends_with('Z'));

    // /api/show: 既存モデルは 200 でメタデータ。
    let r = post_json(addr, "/api/show", &json!({"model": CANONICAL})).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let sv = r.json();
    assert_eq!(sv["details"]["format"], "gguf");
    assert_eq!(sv["model_info"]["general.name"], CANONICAL);
    assert_eq!(
        sv["model_info"]["denno.context_length"],
        serde_json::json!(64)
    );
    assert!(sv["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c == "completion"));
    assert_eq!(sv["license"], "");
    assert!(sv["parameters"].is_string());
    assert!(sv["template"].is_string());

    // 旧クライアントの `name` でも同じ本文。
    let r = post_json(addr, "/api/show", &json!({"name": CANONICAL})).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["model_info"]["general.name"], CANONICAL);

    // 未知モデルは 404。
    let r = post_json(addr, "/api/show", &json!({"model": "no-such-model"})).await;
    assert_eq!(r.status, 404, "{}", r.text());
    assert!(r.json()["error"].is_string());

    // 空ボディ / モデル名無し / トップレベル配列は 400。
    for body in [
        b"".as_slice(),
        b"{}".as_slice(),
        br#"["denno-test"]"#.as_slice(),
    ] {
        let r = request(addr, "POST", "/api/show", body).await;
        assert_eq!(
            r.status,
            400,
            "body = {:?} / {}",
            String::from_utf8_lossy(body),
            r.text()
        );
        assert!(r.json()["error"].is_string(), "{}", r.text());
    }
}

// ---------------------------------------------------------------------------
// 6. health / metrics / cache と混在同時トラフィック
// ---------------------------------------------------------------------------

#[tokio::test]
async fn health_and_cache_admin_schema() {
    let (addr, _state) = serve().await;

    let r = get(addr, "/health").await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json(), json!({"status": "ok"}));

    let r = get(addr, "/ready").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let rv = r.json();
    assert_eq!(rv["status"], "ready");
    assert_eq!(rv["ready"], true);
    assert_eq!(rv["draining"], false);
    assert_eq!(rv["in_flight"], 0);

    let r = get(addr, "/v1/cache/stats").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let cv = r.json();
    for key in [
        "slots_used",
        "slots_capacity",
        "hits",
        "misses",
        "hit_rate",
        "total_reused_tokens",
        "kv_slots",
        "kv_slots_busy",
    ] {
        assert!(cv.get(key).is_some(), "cache stats に {key} が無い: {cv}");
    }
    assert_eq!(cv["kv_slots_busy"], 0);
    assert!(cv["hit_rate"].as_f64().unwrap() >= 0.0);

    let r = request(addr, "DELETE", "/v1/cache", b"").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let dv = r.json();
    for key in ["flushed", "slots_used", "slots_capacity"] {
        assert!(dv.get(key).is_some(), "cache flush に {key} が無い: {dv}");
    }
    assert_eq!(dv["slots_used"], 0);
}

#[tokio::test]
async fn metrics_prometheus_format_and_monotonic_counters() {
    let (addr, _state) = serve().await;

    let before = parse_prom(&get(addr, "/metrics").await.text());
    // 必須系列が存在し、gauge の意味が正しい。
    assert_eq!(before.get("denno_server_ready"), 1.0);
    assert_eq!(before.get("denno_server_draining"), 0.0);
    assert_eq!(before.get("denno_requests_in_flight"), 0.0);
    assert_eq!(before.get("denno_requests_queued"), 0.0);
    assert!(before
        .samples
        .contains_key(&format!("denno_model_info{{model=\"{CANONICAL}\"}}")));

    // 生成を 1 本走らせてから再スクレイプ。counter は減らない。
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": CANONICAL,
            "prompt": "t0",
            "max_tokens": 4,
            "temperature": 0.0,
        }),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.text());

    let r = get(addr, "/metrics").await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(
        r.header("content-type")
            .unwrap_or("")
            .starts_with("text/plain; version=0.0.4"),
        "content-type = {:?}",
        r.header("content-type")
    );
    let after = parse_prom(&r.text());
    assert_counters_monotonic(&before, &after);
    assert!(
        after.get("denno_requests_completed_total") >= before.get("denno_requests_completed_total"),
        "completed_total が減った"
    );
    assert_eq!(after.get("denno_requests_in_flight"), 0.0);
}

#[tokio::test]
async fn concurrent_mixed_traffic_no_slot_leak() {
    let (addr, state) = serve().await;
    let before = parse_prom(&get(addr, "/metrics").await.text());

    // 混在トラフィック: health / metrics / models / cache 管理 + 生成。
    let mut handles = Vec::new();
    for _ in 0..6 {
        handles.push(tokio::spawn(async move {
            let r = get(addr, "/health").await;
            assert_eq!(r.status, 200, "health: {}", r.text());
        }));
        handles.push(tokio::spawn(async move {
            let r = get(addr, "/metrics").await;
            assert_eq!(r.status, 200, "metrics: {}", r.text());
            parse_prom(&r.text());
        }));
        handles.push(tokio::spawn(async move {
            let r = get(addr, "/v1/models").await;
            assert_eq!(r.status, 200, "models: {}", r.text());
            assert_eq!(r.json()["data"][0]["id"], CANONICAL);
        }));
        handles.push(tokio::spawn(async move {
            let r = request(addr, "DELETE", "/v1/cache", b"").await;
            assert_eq!(r.status, 200, "cache delete: {}", r.text());
        }));
    }
    // 生成 (非ストリーム / SSE / NDJSON) も同時に走らせる。
    for _ in 0..4 {
        handles.push(tokio::spawn(async move {
            let r = post_json(
                addr,
                "/v1/completions",
                &json!({
                    "model": CANONICAL,
                    "prompt": "t0",
                    "max_tokens": 4,
                    "temperature": 0.0,
                }),
            )
            .await;
            assert_eq!(r.status, 200, "completions: {}", r.text());
        }));
        handles.push(tokio::spawn(async move {
            let r = post_json(
                addr,
                "/api/generate",
                &json!({
                    "model": CANONICAL,
                    "prompt": "t0",
                    "stream": false,
                    "options": {"temperature": 0, "num_predict": 4},
                }),
            )
            .await;
            assert_eq!(r.status, 200, "generate: {}", r.text());
        }));
    }
    for h in handles {
        h.await.expect("同時リクエストのタスクが panic した");
    }

    // 固定 sleep ではなく期限付きポーリングでスロット解放を待つ。
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let stats = get(addr, "/v1/cache/stats").await.json();
        let busy = stats["kv_slots_busy"].as_u64().unwrap();
        let in_flight = state.scheduler.in_flight();
        let pending = state.scheduler.pending();
        if busy == 0 && in_flight == 0 && pending == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "10s 以内にスロットが解放されない: busy={busy} in_flight={in_flight} pending={pending}"
        );
        tokio::task::yield_now().await;
    }

    let r = get(addr, "/metrics").await;
    assert_eq!(r.status, 200, "{}", r.text());
    let after = parse_prom(&r.text());
    assert_counters_monotonic(&before, &after);
    assert_eq!(after.get("denno_requests_in_flight"), 0.0);
    assert_eq!(after.get("denno_requests_queued"), 0.0);

    // 収束後も通常リクエストが通る。
    let r = get(addr, "/health").await;
    assert_eq!(r.status, 200);
    let r = post_json(
        addr,
        "/v1/completions",
        &json!({"model": CANONICAL, "prompt": "t0", "max_tokens": 2, "temperature": 0.0}),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.text());
}
