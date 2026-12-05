//! task 4329: 観測 / 補助エンドポイントとエラー封筒の契約監査 (実 TCP ループバック)。
//!
//! `Router::oneshot` ではなく `127.0.0.1` の実ソケットに対して生の HTTP/1.1 を
//! 書き、応答を自前でパースする。対象は次の 3 系統:
//!
//! 1. `/metrics` — Prometheus text exposition format 0.0.4 として厳格に解釈できる
//!    (メトリクス名 `[a-zA-Z_:][a-zA-Z0-9_:]*`、`# HELP`/`# TYPE` の対応、
//!    有限 10 進値、ヒストグラムの累積 / `+Inf == count`、カウンタの単調性)。
//! 2. `/health` `/v1/models` `/api/tags` `/api/version` — 必須フィールド、
//!    `Content-Type`、`x-content-type-options: nosniff`、`x-request-id`。
//! 3. エラー封筒 — 400 / 404 / 405 / 413 / 429 / 500 / 503 を OpenAI /
//!    Anthropic / Ollama の各経路で、そのプロトコルの文書化された JSON 形に
//!    従って返すこと。
//!
//! CPU のみ・決定論的 (DummyModel / 失敗注入モデル)。実モデル・GPU は使わない。
//! 計器はプロセス全体で共有されるため、`/metrics` の単調性を見るテストだけは
//! `SERIAL` で直列化する (テストバイナリは `--test-threads=1` で走る前提だが、
//! 念のため)。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// 応答待ちの上限 (ハングを失敗として表面化させる)。
const REPLY_WAIT: Duration = Duration::from_secs(20);
/// 通常ボディは通り、413 のパディングだけ超える上限。
const SMALL_LIMIT: usize = 1024;

/// 計器を共有するテストを 1 本ずつ走らせるためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const CANONICAL: &str = "denno-test";

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn dummy_state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

/// 最初の forward だけ Err を返すモデル (500 の api_error 経路を踏む)。
struct FailOnceModel {
    failed: bool,
}

impl Model for FailOnceModel {
    fn context(&self) -> usize {
        4096
    }
    fn eos_ids(&self) -> &[u32] {
        &[12]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        if !self.failed {
            self.failed = true;
            anyhow::bail!("injected forward failure (task 4329)");
        }
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[12] = 5.0;
        Ok(logits)
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

fn fail_state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(
        Box::new(FailOnceModel { failed: false }),
        tok,
        CANONICAL,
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
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app_with(state: Arc<AppState>, limiter: RateLimiter, max_body: usize) -> Router {
    denno_server::router_with_body_limit(state, CorsConfig::default(), limiter, max_body)
}

fn app() -> Router {
    app_with(dummy_state(None), RateLimiter::disabled(), 16 * 1024 * 1024)
}

/// ルータを実 TCP で配信し、接続先アドレスを返す。
async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (1 リクエスト = 1 接続、Connection: close)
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("応答が JSON でない ({e}): {}", self.text()))
    }
}

async fn request(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    extra: &[(&str, &str)],
    body: &[u8],
) -> Reply {
    let mut conn = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(addr))
        .await
        .expect("接続がタイムアウト")
        .expect("接続できない");

    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    let mut has_content_length = false;
    for (k, v) in extra {
        if k.eq_ignore_ascii_case("content-length") {
            has_content_length = true;
        }
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    if !has_content_length && (method == "POST" || method == "PUT" || method == "PATCH") {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");

    let mut out = head.into_bytes();
    out.extend_from_slice(body);
    tokio::time::timeout(Duration::from_secs(10), conn.write_all(&out))
        .await
        .expect("書き込みがタイムアウト")
        .expect("書き込み失敗");
    conn.flush().await.unwrap();

    let mut buf = Vec::new();
    tokio::time::timeout(REPLY_WAIT, conn.read_to_end(&mut buf))
        .await
        .expect("応答の読み取りがタイムアウト")
        .expect("応答の読み取りに失敗");
    parse_reply(&buf)
}

fn parse_reply(buf: &[u8]) -> Reply {
    let head_end = find_subslice(buf, b"\r\n\r\n")
        .unwrap_or_else(|| panic!("応答ヘッダが不完全: {:?}", String::from_utf8_lossy(buf)));
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("ステータス行が無い");
    assert!(
        status_line.starts_with("HTTP/1.1 "),
        "HTTP/1.1 でない: {status_line:?}"
    );
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap_or_else(|| panic!("ステータスコードが読めない: {status_line:?}"))
        .parse()
        .unwrap_or_else(|_| panic!("ステータスコードが読めない: {status_line:?}"));
    let mut headers = Vec::new();
    for line in lines {
        let (k, v) = line
            .split_once(':')
            .unwrap_or_else(|| panic!("ヘッダ行が不正: {line:?}"));
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    let raw_body = &buf[head_end + 4..];

    let chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    let content_length = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.parse::<usize>().ok());

    let body = if chunked {
        decode_chunked(raw_body)
    } else if let Some(n) = content_length {
        raw_body[..n.min(raw_body.len())].to_vec()
    } else {
        raw_body.to_vec()
    };

    Reply {
        status,
        headers,
        body,
    }
}

fn decode_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = find_subslice(data, b"\r\n").expect("chunk サイズ行が無い");
        let size_text = String::from_utf8_lossy(&data[..line_end]);
        let size = usize::from_str_radix(size_text.split(';').next().unwrap().trim(), 16)
            .unwrap_or_else(|_| panic!("chunk サイズが不正: {size_text:?}"));
        data = &data[line_end + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
    out
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// プロトコル / 封筒
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

const PROTOS: [Proto; 3] = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];

impl Proto {
    fn path(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Proto::Anthropic => "anthropic",
            Proto::OpenAi => "openai",
            Proto::Ollama => "ollama",
        }
    }

    fn valid_body(self) -> Vec<u8> {
        let v = match self {
            Proto::Anthropic => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "hi"}],
            }),
            Proto::OpenAi => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "hi"}],
            }),
            Proto::Ollama => json!({
                "model": CANONICAL,
                "stream": false,
                "messages": [{"role": "user", "content": "hi"}],
                "options": {"temperature": 0.0, "num_predict": 2},
            }),
        };
        serde_json::to_vec(&v).unwrap()
    }

    /// このプロトコルの文書化されたエラー封筒か検査する。
    /// `rate_limited` のときだけ Anthropic は code/param を持つ (既存 429 契約)。
    fn assert_error_envelope(self, v: &Value, label: &str, rate_limited: bool) {
        match self {
            Proto::Anthropic => {
                assert_eq!(v["type"], "error", "{label}: 外枠 type: {v}");
                let err = v["error"]
                    .as_object()
                    .unwrap_or_else(|| panic!("{label}: error が object でない: {v}"));
                let expected = if rate_limited { 4 } else { 2 };
                assert_eq!(err.len(), expected, "{label}: キー数: {v}");
                assert!(
                    v["error"]["type"].as_str().is_some_and(|s| !s.is_empty()),
                    "{label}: error.type: {v}"
                );
                assert!(
                    v["error"]["message"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty()),
                    "{label}: error.message: {v}"
                );
                if rate_limited {
                    assert_eq!(v["error"]["code"], "rate_limit_exceeded", "{label}: {v}");
                    assert!(v["error"]["param"].is_null(), "{label}: {v}");
                }
            }
            Proto::OpenAi => {
                assert_eq!(
                    v.as_object().map(|o| o.len()),
                    Some(1),
                    "{label}: 外枠は error 1 キー: {v}"
                );
                let err = v["error"]
                    .as_object()
                    .unwrap_or_else(|| panic!("{label}: error が object でない: {v}"));
                assert_eq!(err.len(), 4, "{label}: 4 キーちょうど: {v}");
                assert!(
                    v["error"]["message"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty()),
                    "{label}: error.message: {v}"
                );
                assert!(
                    v["error"]["type"].as_str().is_some_and(|s| !s.is_empty()),
                    "{label}: error.type: {v}"
                );
                assert!(err.get("param").is_some(), "{label}: param: {v}");
                assert!(err.get("code").is_some(), "{label}: code: {v}");
                if rate_limited {
                    assert_eq!(v["error"]["code"], "rate_limit_exceeded", "{label}: {v}");
                }
            }
            Proto::Ollama => {
                assert_eq!(
                    v.as_object().map(|o| o.len()),
                    Some(1),
                    "{label}: 外枠は error 1 キー: {v}"
                );
                assert!(
                    v["error"].as_str().is_some_and(|s| !s.is_empty()),
                    "{label}: error が非空文字列: {v}"
                );
            }
        }
    }
}

fn assert_json_error_headers(r: &Reply, label: &str) {
    let ct = r
        .header("content-type")
        .unwrap_or_else(|| panic!("{label}: content-type が無い"))
        .to_ascii_lowercase();
    assert!(ct.starts_with("application/json"), "{label}: ct = {ct:?}");
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{label}: nosniff"
    );
    let rid = r
        .header("x-request-id")
        .unwrap_or_else(|| panic!("{label}: x-request-id が無い"));
    assert!(!rid.is_empty(), "{label}: x-request-id が空");
}

// ---------------------------------------------------------------------------
// Prometheus text format 0.0.4 の厳格パーサ
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    labels: Vec<(String, String)>,
    value: f64,
}

#[derive(Default)]
struct Doc {
    helps: BTreeSet<String>,
    types: BTreeMap<String, String>,
    samples: Vec<Sample>,
}

impl Doc {
    fn value(&self, name: &str, labels: &[(&str, &str)]) -> Option<f64> {
        self.samples
            .iter()
            .find(|s| {
                s.name == name
                    && s.labels.len() == labels.len()
                    && labels
                        .iter()
                        .all(|(k, v)| s.labels.iter().any(|(lk, lv)| lk == k && lv == v))
            })
            .map(|s| s.value)
    }

    fn family(&self, name: &str) -> String {
        for suf in ["_bucket", "_sum", "_count"] {
            if let Some(base) = name.strip_suffix(suf) {
                if self.types.get(base).map(String::as_str) == Some("histogram") {
                    return base.to_string();
                }
            }
        }
        name.to_string()
    }
}

fn valid_metric_name(s: &str) -> bool {
    let mut it = s.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

fn valid_label_name(s: &str) -> bool {
    let mut it = s.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_labels(inner: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let chars: Vec<char> = inner.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
            i += 1;
        }
        assert!(i > start, "ラベル名が空");
        let name: String = chars[start..i].iter().collect();
        assert!(valid_label_name(&name), "ラベル名が不正: {name:?}");
        assert!(chars.get(i) == Some(&'='), "ラベル {name} に = が無い");
        i += 1;
        assert!(
            chars.get(i) == Some(&'"'),
            "ラベル {name} の値が引用されていない"
        );
        i += 1;
        let mut val = String::new();
        loop {
            match chars.get(i) {
                None => panic!("ラベル {name} の値が閉じていない"),
                Some('"') => {
                    i += 1;
                    break;
                }
                Some('\\') => {
                    i += 1;
                    match chars.get(i) {
                        Some('\\') => val.push('\\'),
                        Some('"') => val.push('"'),
                        Some('n') => val.push('\n'),
                        other => panic!("ラベル {name} に不正なエスケープ: {other:?}"),
                    }
                    i += 1;
                }
                Some(c) if c.is_control() => {
                    panic!("ラベル {name} の値に制御文字: {c:?}")
                }
                Some(c) => {
                    val.push(*c);
                    i += 1;
                }
            }
        }
        assert!(!out.iter().any(|(k, _)| *k == name), "ラベル {name} が重複");
        out.push((name, val));
        if i == chars.len() {
            break;
        }
        assert_eq!(chars[i], ',', "ラベルの区切りが不正");
        i += 1;
    }
    out
}

fn parse_doc(body: &str) -> Doc {
    assert!(body.ends_with('\n'), "本文が改行で終わっていない");
    assert!(!body.contains('\r'), "CR が混入している");
    let mut doc = Doc::default();
    let mut seen_series: BTreeSet<String> = BTreeSet::new();
    let lines: Vec<&str> = body.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        assert!(!line.is_empty(), "{idx} 行目が空行");
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, help) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{idx}: HELP に説明が無い: {line}"));
            assert!(valid_metric_name(name), "{idx}: HELP 名が不正: {name}");
            assert!(!help.is_empty(), "{idx}: HELP が空");
            assert!(
                doc.helps.insert(name.to_string()),
                "{idx}: HELP {name} 重複"
            );
            let next = lines
                .get(idx + 1)
                .unwrap_or_else(|| panic!("{idx}: HELP {name} の後に TYPE が無い"));
            assert!(
                next.starts_with(&format!("# TYPE {name} ")),
                "{idx}: HELP {name} の直後が TYPE {name} でない: {next}"
            );
            idx += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, ty) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{idx}: TYPE に型が無い: {line}"));
            assert!(valid_metric_name(name), "{idx}: TYPE 名が不正: {name}");
            assert!(
                matches!(
                    ty,
                    "counter" | "gauge" | "histogram" | "summary" | "untyped"
                ),
                "{idx}: 未知の型 {ty}"
            );
            assert!(
                doc.types.insert(name.to_string(), ty.to_string()).is_none(),
                "{idx}: TYPE {name} 重複"
            );
            assert!(
                doc.helps.contains(name),
                "{idx}: TYPE {name} の HELP が無い"
            );
            idx += 1;
            continue;
        }
        assert!(!line.starts_with('#'), "{idx}: 未知のコメント行: {line}");

        let (series, value_text) = line
            .rsplit_once(' ')
            .unwrap_or_else(|| panic!("{idx}: 名前と値の区切りが無い: {line}"));
        assert!(
            !value_text.eq_ignore_ascii_case("nan")
                && !value_text.eq_ignore_ascii_case("inf")
                && !value_text.eq_ignore_ascii_case("+inf")
                && !value_text.eq_ignore_ascii_case("-inf"),
            "{idx}: 値が NaN / Inf: {line}"
        );
        let value: f64 = value_text
            .parse()
            .unwrap_or_else(|_| panic!("{idx}: 値が数値でない: {line}"));
        assert!(value.is_finite(), "{idx}: 値が有限でない: {line}");

        let (name, labels) = match series.find('{') {
            Some(open) => {
                assert!(
                    series.ends_with('}'),
                    "{idx}: ラベルが閉じていない: {series}"
                );
                let name = &series[..open];
                let inner = &series[open + 1..series.len() - 1];
                (name.to_string(), parse_labels(inner))
            }
            None => {
                assert!(!series.contains('}'), "{idx}: 対応しない }}: {series}");
                (series.to_string(), Vec::new())
            }
        };
        assert!(
            valid_metric_name(&name),
            "{idx}: メトリクス名が不正: {name}"
        );
        let family = doc.family(&name);
        assert!(
            doc.types.contains_key(&family),
            "{idx}: {family} の TYPE がサンプルより後ろ / 欠落: {line}"
        );
        assert!(
            doc.helps.contains(&family),
            "{idx}: {family} の HELP が無い: {line}"
        );

        let mut sorted = labels.clone();
        sorted.sort();
        let key = format!(
            "{}{{{}}}",
            name,
            sorted
                .iter()
                .map(|(k, v)| format!("{k}={v:?}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(seen_series.insert(key.clone()), "{idx}: 系列が重複: {key}");

        doc.samples.push(Sample {
            name,
            labels,
            value,
        });
        idx += 1;
    }
    doc
}

/// ヒストグラムの不変条件: バケットは `le` 昇順で累積、`+Inf == count`、`sum >= 0`。
fn assert_histograms(doc: &Doc) {
    for (family, ty) in &doc.types {
        if ty != "histogram" {
            continue;
        }
        let mut buckets: Vec<(f64, f64)> = Vec::new();
        let mut count = None;
        let mut sum = None;
        for s in &doc.samples {
            if s.name == format!("{family}_bucket") {
                let le = s
                    .labels
                    .iter()
                    .find(|(k, _)| k == "le")
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| panic!("{family}_bucket に le が無い"));
                let le_val = if le == "+Inf" {
                    f64::INFINITY
                } else {
                    le.parse::<f64>()
                        .unwrap_or_else(|_| panic!("{family}: le が数値でない: {le}"))
                };
                buckets.push((le_val, s.value));
            } else if s.name == format!("{family}_count") {
                count = Some(s.value);
            } else if s.name == format!("{family}_sum") {
                sum = Some(s.value);
            }
        }
        assert!(!buckets.is_empty(), "{family}: バケットが無い");
        buckets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for w in buckets.windows(2) {
            assert!(
                w[0].1 <= w[1].1,
                "{family}: バケットが累積でない: {:?}",
                buckets
            );
        }
        let count = count.unwrap_or_else(|| panic!("{family}_count が無い"));
        let inf = buckets
            .iter()
            .find(|(le, _)| le.is_infinite())
            .map(|(_, v)| *v)
            .unwrap_or_else(|| panic!("{family}: le=+Inf が無い"));
        assert_eq!(inf, count, "{family}: +Inf バケット != count");
        let sum = sum.unwrap_or_else(|| panic!("{family}_sum が無い"));
        assert!(sum >= 0.0, "{family}: sum が負: {sum}");
    }
}

async fn scrape(addr: std::net::SocketAddr) -> Doc {
    let r = request(addr, "GET", "/metrics", &[], b"").await;
    assert_eq!(r.status, 200, "/metrics が 200 でない: {}", r.text());
    parse_doc(&r.text())
}

// ---------------------------------------------------------------------------
// 1. /metrics の Prometheus 形式
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_strict_prometheus_text_format() {
    let addr = serve(app()).await;
    let r = request(addr, "GET", "/metrics", &[], b"").await;
    assert_eq!(r.status, 200, "body = {}", r.text());
    let ct = r.header("content-type").unwrap().to_ascii_lowercase();
    assert!(
        ct.starts_with("text/plain") && ct.contains("version=0.0.4"),
        "Content-Type = {ct:?}"
    );
    // 厳格パースが通ること自体が「名前 / HELP / TYPE / 値」の契約。
    let doc = parse_doc(&r.text());
    assert!(!doc.samples.is_empty(), "サンプルが 0 件");
    assert!(
        doc.types.contains_key("denno_model_info"),
        "denno_model_info が無い"
    );
    assert_eq!(
        doc.value("denno_model_info", &[("model", CANONICAL)]),
        Some(1.0)
    );
    assert_histograms(&doc);
}

#[tokio::test]
async fn metrics_histogram_bucket_invariants() {
    let addr = serve(app()).await;
    // 生成を 1 本走らせてヒストグラムに観測を積む。
    let body = Proto::OpenAi.valid_body();
    let r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        &body,
    )
    .await;
    assert_eq!(r.status, 200, "生成が失敗: {}", r.text());

    let doc = scrape(addr).await;
    assert_histograms(&doc);
    for family in ["denno_ttft_seconds", "denno_tpot_seconds"] {
        assert!(doc.types.contains_key(family), "{family} が無い");
    }
}

#[tokio::test]
async fn metrics_counters_are_monotonic_across_requests() {
    let _guard = SERIAL.lock().await;
    let addr = serve(app()).await;

    let before = scrape(addr).await;

    // 補助エンドポイント + 1 本の生成でカウンタを動かす。
    for path in ["/health", "/v1/models", "/api/tags", "/api/version"] {
        let r = request(addr, "GET", path, &[], b"").await;
        assert_eq!(r.status, 200, "{path}");
    }
    let body = Proto::OpenAi.valid_body();
    let r = request(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        &body,
    )
    .await;
    assert_eq!(r.status, 200, "生成が失敗: {}", r.text());

    let after = scrape(addr).await;

    // 既知の counter は減らない。
    for s in &after.samples {
        let family = after.family(&s.name);
        if after.types.get(&family).map(String::as_str) != Some("counter") {
            continue;
        }
        if let Some(prev) = before.value(&s.name, &labels_ref(&s.labels)) {
            assert!(
                s.value >= prev,
                "counter が減った: {} {prev} -> {}",
                s.name,
                s.value
            );
        }
    }
    // 完走カウンタは少なくとも 1 増える。
    let c0 = before
        .value("denno_requests_completed_total", &[])
        .unwrap_or(0.0);
    let c1 = after
        .value("denno_requests_completed_total", &[])
        .unwrap_or(0.0);
    assert!(c1 > c0, "completed_total が増えていない: {c0} -> {c1}");
}

fn labels_ref(labels: &[(String, String)]) -> Vec<(&str, &str)> {
    labels
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}

#[tokio::test]
async fn metrics_headers_and_auth_bypass() {
    let addr = serve(app_with(
        dummy_state(Some("secret-4329")),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
    ))
    .await;
    let r = request(addr, "GET", "/metrics", &[], b"").await;
    assert_eq!(r.status, 200, "/metrics が認証を要求した");
    assert_eq!(r.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert!(
        r.header("x-request-id").is_some_and(|v| !v.is_empty()),
        "x-request-id が無い"
    );
}

// ---------------------------------------------------------------------------
// 2. 補助エンドポイントの JSON 契約
// ---------------------------------------------------------------------------

fn assert_json_ok_headers(r: &Reply, label: &str) {
    assert_eq!(r.status, 200, "{label}: body = {}", r.text());
    let ct = r.header("content-type").unwrap_or("").to_ascii_lowercase();
    assert!(
        ct.starts_with("application/json") && ct.contains("charset=utf-8"),
        "{label}: content-type = {ct:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{label}: nosniff"
    );
    assert!(
        r.header("x-request-id").is_some_and(|v| !v.is_empty()),
        "{label}: x-request-id が無い"
    );
}

#[tokio::test]
async fn health_json_exact_and_headers() {
    let addr = serve(app()).await;
    let r = request(addr, "GET", "/health", &[], b"").await;
    assert_json_ok_headers(&r, "GET /health");
    let v = r.json();
    let obj = v.as_object().expect("object でない");
    assert_eq!(obj.len(), 1, "余計なキー: {v}");
    assert_eq!(v, json!({"status": "ok"}));
}

#[tokio::test]
async fn models_json_required_fields_and_headers() {
    let addr = serve(app()).await;
    let r = request(addr, "GET", "/v1/models", &[], b"").await;
    assert_json_ok_headers(&r, "GET /v1/models");
    let v = r.json();
    assert_eq!(v["object"], "list", "v = {v}");
    assert_eq!(v["has_more"], false, "v = {v}");
    let data = v["data"].as_array().expect("data が配列でない");
    assert_eq!(data.len(), 1, "v = {v}");
    let m = &data[0];
    assert_eq!(m["id"], CANONICAL, "m = {m}");
    assert_eq!(m["object"], "model", "m = {m}");
    assert_eq!(m["owned_by"], "denno", "m = {m}");
    assert!(m["context_length"].as_u64().unwrap_or(0) > 0, "m = {m}");
    assert!(m["capabilities"].is_object(), "m = {m}");
}

#[tokio::test]
async fn api_tags_json_required_fields_and_headers() {
    let addr = serve(app()).await;
    let r = request(addr, "GET", "/api/tags", &[], b"").await;
    assert_json_ok_headers(&r, "GET /api/tags");
    let v = r.json();
    let models = v["models"].as_array().expect("models が配列でない");
    assert_eq!(models.len(), 1, "v = {v}");
    let m = &models[0];
    assert_eq!(m["name"], CANONICAL, "m = {m}");
    assert_eq!(m["model"], CANONICAL, "m = {m}");
    assert!(m["modified_at"].is_string(), "m = {m}");
    assert!(m["size"].is_u64(), "m = {m}");
    assert!(m["digest"].is_string(), "m = {m}");
    assert!(m["details"].is_object(), "m = {m}");
}

#[tokio::test]
async fn api_version_json_and_headers() {
    let addr = serve(app()).await;
    let r = request(addr, "GET", "/api/version", &[], b"").await;
    assert_json_ok_headers(&r, "GET /api/version");
    let v = r.json();
    assert!(
        v["version"].as_str().is_some_and(|s| !s.is_empty()),
        "v = {v}"
    );
}

#[tokio::test]
async fn request_id_roundtrip_on_aux_endpoints() {
    let addr = serve(app()).await;
    let rid = "trace-4329-abc";
    for path in [
        "/health",
        "/v1/models",
        "/api/tags",
        "/api/version",
        "/metrics",
    ] {
        let r = request(addr, "GET", path, &[("x-request-id", rid)], b"").await;
        assert_eq!(r.status, 200, "{path}");
        assert_eq!(
            r.header("x-request-id"),
            Some(rid),
            "{path}: クライアントの x-request-id が引き継がれない"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. エラー封筒 (400 / 404 / 405 / 413 / 429 / 500 / 503)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn error_400_native_envelope_all_protocols() {
    let addr = serve(app()).await;
    for proto in PROTOS {
        let r = request(
            addr,
            "POST",
            proto.path(),
            &[("content-type", "application/json")],
            b"{not valid json",
        )
        .await;
        let label = format!("{}/400", proto.label());
        assert_eq!(r.status, 400, "{label}: {}", r.text());
        assert_json_error_headers(&r, &label);
        proto.assert_error_envelope(&r.json(), &label, false);
    }
}

#[tokio::test]
async fn error_404_native_envelope() {
    let addr = serve(app()).await;

    // Anthropic: 未知モデルは not_found_error の 404。
    let body = json!({
        "model": "no-such-model-4329",
        "max_tokens": 2,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let r = request(
        addr,
        "POST",
        "/v1/messages",
        &[("content-type", "application/json")],
        serde_json::to_vec(&body).unwrap().as_slice(),
    )
    .await;
    assert_eq!(r.status, 404, "{}", r.text());
    assert_json_error_headers(&r, "anthropic/404");
    Proto::Anthropic.assert_error_envelope(&r.json(), "anthropic/404", false);

    // Ollama: /api/show の未知モデルは {"error": "..."} の 404。
    let body = json!({"model": "no-such-model-4329"});
    let r = request(
        addr,
        "POST",
        "/api/show",
        &[("content-type", "application/json")],
        serde_json::to_vec(&body).unwrap().as_slice(),
    )
    .await;
    assert_eq!(r.status, 404, "{}", r.text());
    assert_json_error_headers(&r, "ollama/404");
    Proto::Ollama.assert_error_envelope(&r.json(), "ollama/404", false);

    // 未知ルートはルータ全体の OpenAI 形式 404。
    let r = request(addr, "GET", "/v1/no-such-route-4329", &[], b"").await;
    assert_eq!(r.status, 404, "{}", r.text());
    assert_json_error_headers(&r, "router/404");
    Proto::OpenAi.assert_error_envelope(&r.json(), "router/404", false);
    assert_eq!(r.json()["error"]["code"], "unknown_route");
}

#[tokio::test]
async fn error_405_openai_envelope_and_allow_header() {
    let addr = serve(app()).await;
    // 既知ルートへの誤メソッドはルータ全体で OpenAI 形式の 405。
    let cases = [
        ("GET", "/v1/messages"),
        ("GET", "/v1/chat/completions"),
        ("GET", "/api/chat"),
        ("POST", "/health"),
        ("POST", "/metrics"),
    ];
    for (method, path) in cases {
        let r = request(addr, method, path, &[], b"").await;
        let label = format!("{method} {path}/405");
        assert_eq!(r.status, 405, "{label}: {}", r.text());
        assert_json_error_headers(&r, &label);
        Proto::OpenAi.assert_error_envelope(&r.json(), &label, false);
        assert_eq!(r.json()["error"]["code"], "method_not_allowed");
        assert!(r.header("allow").is_some(), "{label}: Allow ヘッダが無い");
    }
}

#[tokio::test]
async fn error_413_native_envelope_all_protocols() {
    let addr = serve(app_with(
        dummy_state(None),
        RateLimiter::disabled(),
        SMALL_LIMIT,
    ))
    .await;
    for proto in PROTOS {
        let mut body = proto.valid_body();
        // 上限を確実に超えるパディング (JSON としては妥当)。
        body.extend_from_slice(b" ");
        let mut padded = vec![b' '; SMALL_LIMIT * 2];
        padded.extend_from_slice(&body);
        // 先頭に空白があると JSON としては壊れるが、413 は Content-Length で
        // 早期に決まるため本文の内容は問われない。
        let r = request(
            addr,
            "POST",
            proto.path(),
            &[("content-type", "application/json")],
            &padded,
        )
        .await;
        let label = format!("{}/413", proto.label());
        assert_eq!(r.status, 413, "{label}: {}", r.text());
        assert_json_error_headers(&r, &label);
        proto.assert_error_envelope(&r.json(), &label, false);
    }
}

#[tokio::test]
async fn error_429_native_envelope_all_protocols() {
    for proto in PROTOS {
        let addr = serve(app_with(
            dummy_state(None),
            RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
            16 * 1024 * 1024,
        ))
        .await;
        let body = proto.valid_body();
        let first = request(
            addr,
            "POST",
            proto.path(),
            &[("content-type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(
            first.status,
            200,
            "{}/429 準備: {}",
            proto.label(),
            first.text()
        );

        let r = request(
            addr,
            "POST",
            proto.path(),
            &[("content-type", "application/json")],
            &body,
        )
        .await;
        let label = format!("{}/429", proto.label());
        assert_eq!(r.status, 429, "{label}: {}", r.text());
        assert_json_error_headers(&r, &label);
        proto.assert_error_envelope(&r.json(), &label, true);
        let ra = r
            .header("retry-after")
            .unwrap_or_else(|| panic!("{label}: Retry-After が無い"));
        assert!(ra.parse::<u64>().is_ok(), "{label}: Retry-After = {ra:?}");
    }
}

#[tokio::test]
async fn error_500_native_envelope_all_protocols() {
    for proto in PROTOS {
        // プロトコルごとに新しい失敗モデル (最初の forward だけ落ちる)。
        let addr = serve(app_with(
            fail_state(),
            RateLimiter::disabled(),
            16 * 1024 * 1024,
        ))
        .await;
        let body = proto.valid_body();
        let r = request(
            addr,
            "POST",
            proto.path(),
            &[("content-type", "application/json")],
            &body,
        )
        .await;
        let label = format!("{}/500", proto.label());
        assert_eq!(r.status, 500, "{label}: {}", r.text());
        assert_json_error_headers(&r, &label);
        proto.assert_error_envelope(&r.json(), &label, false);
    }
}

#[tokio::test]
async fn error_503_native_envelope_all_protocols() {
    for proto in PROTOS {
        let state = dummy_state(None);
        state.scheduler.lifecycle().begin_drain();
        let addr = serve(app_with(state, RateLimiter::disabled(), 16 * 1024 * 1024)).await;
        let body = proto.valid_body();
        let r = request(
            addr,
            "POST",
            proto.path(),
            &[("content-type", "application/json")],
            &body,
        )
        .await;
        let label = format!("{}/503", proto.label());
        assert_eq!(r.status, 503, "{label}: {}", r.text());
        assert_json_error_headers(&r, &label);
        proto.assert_error_envelope(&r.json(), &label, false);
    }
}
