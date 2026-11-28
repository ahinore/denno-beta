//! Task 2744: `/health` / `/ready` / `/v1/health` / `/metrics` の契約テスト。
//!
//! 固定する契約 (実装は `src/lib.rs` の `health` / `ready` /
//! `header_hygiene` / `route_not_found` / `metrics_endpoint` と
//! `src/metrics.rs` の `render`):
//!
//! - `/health` は liveness。ready / drain に関係なく 200 `{"status":"ok"}`。
//!   `cache-control` は付けない (プローブ結果はキャッシュ対象ではない)。
//! - `/ready` は `ready && worker_alive && !draining` のときだけ 200、
//!   それ以外は 503。本文のキー集合は状態によらず一定。
//! - `/v1/health` は **存在しない**。`docs/openapi.yaml` も `/health` だけを
//!   定義しており、`denno serve` にエイリアスは無い。ここでは 404 の
//!   OpenAI 封筒 (`error.code = "unknown_route"`) を固定し、将来エイリアスを
//!   足すときに仕様とテストを同時に更新させる。
//! - `/metrics` は Prometheus text exposition format 0.0.4。全系列に
//!   `# HELP` / `# TYPE` が 1 回ずつ先行し、ラベルは引用・エスケープされ、
//!   値は有限の 10 進数 (`NaN` / `Inf` / 指数表記なし)、counter は単調非減少。
//! - `/metrics` と health JSON に API キー・モデルディレクトリ等の
//!   内部パスを出さない。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化し、counter は絶対値ではなく差分で見る。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// このファイルでは上限超過を使わないので小さめでよい。
const BODY_LIMIT: usize = 4096;

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

/// モデル名 / モデルディレクトリ / API キー / 起動状態を明示して app を作る。
fn app_with(
    model_name: &str,
    model_dir: &str,
    api_key: Option<&str>,
    ready: bool,
) -> (Router, Arc<AppState>) {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, model_name, None);
    let mut info = EngineInfo::from_engine(&engine);
    // 実運用ではホストの絶対パスが入る。応答に出ないことを確認するために
    // 明示的に私有パスを入れる。
    info.model_dir = model_dir.to_string();
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 8)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 8)
    };
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: model_name.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    let router = denno_server::router_with_body_limit(
        state.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    );
    (router, state)
}

fn default_app(ready: bool) -> (Router, Arc<AppState>) {
    app_with("denno-test", "qwen-test-dir", None, ready)
}

struct Resp {
    status: StatusCode,
    headers: BTreeMap<String, String>,
    body: String,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Value>,
) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let payload = match body {
        Some(v) => {
            builder = builder.header("content-type", "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let req = builder.body(payload).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp
        .headers()
        .iter()
        .map(|(k, v)| {
            (
                k.as_str().to_ascii_lowercase(),
                v.to_str().unwrap_or("").to_string(),
            )
        })
        .collect();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], None).await
}

fn top_level_keys(body: &Value) -> BTreeSet<String> {
    body.as_object()
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default()
}

fn key_set(keys: &[&str]) -> BTreeSet<String> {
    keys.iter().map(|s| s.to_string()).collect()
}

fn assert_probe_headers(resp: &Resp, success: bool, what: &str) {
    assert_eq!(
        resp.header("x-content-type-options"),
        Some("nosniff"),
        "{what}: x-content-type-options"
    );
    let want_ct = if success {
        "application/json; charset=utf-8"
    } else {
        "application/json"
    };
    assert_eq!(
        resp.header("content-type"),
        Some(want_ct),
        "{what}: content-type"
    );
    // プローブは推論系ではないので no-store もバッファ制御も付けない。
    assert_eq!(resp.header("cache-control"), None, "{what}: cache-control");
    assert_eq!(
        resp.header("x-accel-buffering"),
        None,
        "{what}: x-accel-buffering"
    );
    assert_eq!(resp.header("retry-after"), None, "{what}: Retry-After");
    assert!(
        !resp.header("x-request-id").unwrap_or("").is_empty(),
        "{what}: x-request-id が空"
    );
}

// ---------------------------------------------------------------------------
// Prometheus text format 0.0.4 の strict パーサ (文法違反は panic)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    labels: BTreeMap<String, String>,
    label_text: String,
    value: f64,
}

struct Doc {
    types: BTreeMap<String, String>,
    helps: BTreeMap<String, String>,
    samples: Vec<Sample>,
}

fn valid_metric_name(name: &str) -> bool {
    let mut it = name.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

/// 10 進数のみ。符号・小数点は許すが指数表記 / `NaN` / `Inf` は許さない。
fn valid_value_text(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0usize;
    if b.first() == Some(&b'-') {
        i = 1;
    }
    let int_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == int_start {
        return false;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    i == b.len()
}

fn parse_labels(s: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    if s.is_empty() {
        return out;
    }
    assert!(!s.ends_with(','), "ラベル列の末尾にカンマがある: {s:?}");
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let start = i;
        while i < chars.len()
            && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == ':')
        {
            i += 1;
        }
        assert!(i > start, "ラベル名が不正: {s:?}");
        let name: String = chars[start..i].iter().collect();
        assert_eq!(chars.get(i), Some(&'='), "ラベル {name} に = が無い");
        i += 1;
        assert_eq!(
            chars.get(i),
            Some(&'"'),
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
                Some('\n') | Some('\r') => panic!("ラベル {name} の値に生の改行がある"),
                Some(c) => {
                    val.push(*c);
                    i += 1;
                }
            }
        }
        assert!(
            !out.iter().any(|(k, _)| *k == name),
            "ラベル {name} が重複している"
        );
        out.push((name, val));
        if i == chars.len() {
            break;
        }
        assert_eq!(chars[i], ',', "ラベル間の区切りが不正: {:?}", chars[i]);
        i += 1;
    }
    out
}

fn parse_sample(line: &str) -> Sample {
    assert!(!line.contains('\t'), "タブが混ざっている: {line:?}");
    let (series, value_text) = line
        .rsplit_once(' ')
        .unwrap_or_else(|| panic!("名前と値の区切りが無い: {line:?}"));
    assert!(
        !value_text.is_empty() && !value_text.contains(' '),
        "値の書式が不正: {value_text:?}"
    );
    assert!(
        valid_value_text(value_text),
        "値が 10 進数でない (NaN / Inf / 指数表記): {value_text:?}"
    );
    let value: f64 = value_text
        .parse()
        .unwrap_or_else(|_| panic!("値が数値でない: {value_text:?}"));
    assert!(value.is_finite(), "値が有限でない: {value_text:?}");

    let (name, label_text, labels) = match series.find('{') {
        Some(open) => {
            assert!(
                series.ends_with('}'),
                "ラベル集合が }} で閉じていない: {series}"
            );
            let name = series[..open].to_string();
            let inner = &series[open + 1..series.len() - 1];
            let pairs = parse_labels(inner);
            let mut map = BTreeMap::new();
            for (k, v) in pairs {
                map.insert(k, v);
            }
            (name, inner.to_string(), map)
        }
        None => {
            assert!(!series.contains('}'), "対応しない }}: {series}");
            (series.to_string(), String::new(), BTreeMap::new())
        }
    };
    assert!(valid_metric_name(&name), "メトリクス名が不正: {name:?}");
    Sample {
        name,
        labels,
        label_text,
        value,
    }
}

/// `_bucket` / `_sum` / `_count` を histogram ファミリへ寄せる。
fn family_of<'a>(name: &'a str, types: &'a BTreeMap<String, String>) -> &'a str {
    for suffix in ["_bucket", "_sum", "_count"] {
        if let Some(base) = name.strip_suffix(suffix) {
            if types.get(base).map(String::as_str) == Some("histogram") {
                return base;
            }
        }
    }
    name
}

fn parse_doc(body: &str) -> Doc {
    assert!(body.ends_with('\n'), "本文が改行で終わっていない");
    assert!(!body.contains('\r'), "CR が混ざっている");
    assert!(!body.contains("\n\n"), "空行 (二重改行) が混ざっている");
    for c in body.chars() {
        assert!(
            c == '\n' || !c.is_control(),
            "制御文字が混入している: {c:?}"
        );
    }

    let mut types: BTreeMap<String, String> = BTreeMap::new();
    let mut helps: BTreeMap<String, String> = BTreeMap::new();
    let mut samples: Vec<Sample> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let lines: Vec<&str> = body.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        assert!(!line.is_empty(), "{idx} 行目が空行");
        assert_eq!(line.trim_end(), line, "{idx} 行目に末尾空白: {line:?}");

        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, help) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{idx} 行目: HELP に説明文が無い: {line}"));
            assert!(valid_metric_name(name), "{idx} 行目: HELP の名前が不正");
            assert!(!help.is_empty(), "{idx} 行目: HELP の説明が空");
            assert!(
                helps.insert(name.to_string(), help.to_string()).is_none(),
                "{idx} 行目: HELP {name} が重複"
            );
            let next = lines
                .get(idx + 1)
                .unwrap_or_else(|| panic!("{idx} 行目: HELP {name} の後に TYPE が無い"));
            assert!(
                next.starts_with(&format!("# TYPE {name} ")),
                "{idx} 行目: HELP {name} の直後が TYPE {name} でない: {next}"
            );
            idx += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, ty) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("{idx} 行目: TYPE に型が無い: {line}"));
            assert!(valid_metric_name(name), "{idx} 行目: TYPE の名前が不正");
            assert!(
                matches!(ty, "counter" | "gauge" | "histogram"),
                "{idx} 行目: 未知の型 {ty}"
            );
            assert!(
                helps.contains_key(name),
                "{idx} 行目: TYPE {name} の前に HELP が無い"
            );
            assert!(
                types.insert(name.to_string(), ty.to_string()).is_none(),
                "{idx} 行目: TYPE {name} が重複"
            );
            idx += 1;
            continue;
        }
        assert!(
            !line.starts_with('#'),
            "{idx} 行目: 未知のコメント行: {line}"
        );

        let sample = parse_sample(line);
        let family = family_of(&sample.name, &types).to_string();
        assert!(
            types.contains_key(&family),
            "{idx} 行目: {family} の TYPE がサンプルより後ろ / 欠落: {line}"
        );
        assert!(
            helps.contains_key(&family),
            "{idx} 行目: {family} の HELP が欠落: {line}"
        );
        let key = format!("{}{{{}}}", sample.name, sample.label_text);
        assert!(
            seen.insert(key.clone()),
            "{idx} 行目: 系列が重複している: {key}"
        );
        samples.push(sample);
        idx += 1;
    }

    assert_eq!(
        types.keys().collect::<BTreeSet<_>>(),
        helps.keys().collect::<BTreeSet<_>>(),
        "HELP と TYPE のファミリ集合が一致しない"
    );
    Doc {
        types,
        helps,
        samples,
    }
}

fn find<'a>(doc: &'a Doc, name: &str) -> Option<&'a Sample> {
    doc.samples.iter().find(|s| s.name == name)
}

fn value_of(doc: &Doc, name: &str) -> f64 {
    find(doc, name)
        .unwrap_or_else(|| panic!("{name} が無い"))
        .value
}

/// 系列キー -> (ファミリ, 値)。counter の単調性比較に使う。
fn series_map(doc: &Doc) -> BTreeMap<String, (String, f64)> {
    doc.samples
        .iter()
        .map(|s| {
            let family = family_of(&s.name, &doc.types).to_string();
            (
                format!("{}{{{}}}", s.name, s.label_text),
                (family, s.value),
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. /health / /ready の状態別契約 (ready と drain)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn probe_contract_ready_and_draining() {
    let _g = SERIAL.lock().await;
    let ready_key_set = key_set(&[
        "status",
        "ready",
        "draining",
        "model_loaded",
        "worker_alive",
        "model",
        "context_length",
        "pending",
        "in_flight",
        "aborts",
        "limits",
    ]);
    let abort_key_set = key_set(&["completed", "timeout", "disconnected", "error"]);
    let limit_key_set = key_set(&["max_queue_depth", "request_timeout_secs"]);

    for draining in [false, true] {
        let (app, state) = default_app(true);
        if draining {
            state.scheduler.lifecycle().begin_drain();
        }
        let label = format!("draining={draining}");
        let serving = !draining;

        // --- /health: 状態に関係なく liveness 200、本文は status だけ ---
        let h = get(&app, "/health").await;
        assert_eq!(h.status, StatusCode::OK, "{label}: /health code");
        assert_eq!(h.json(), json!({"status": "ok"}), "{label}: /health 本文");
        assert_eq!(
            top_level_keys(&h.json()).len(),
            1,
            "{label}: /health は status だけ"
        );
        assert_probe_headers(&h, true, &format!("{label} /health"));

        // --- /ready: drain 中だけ 503、本文のキー集合は一定 ---
        let r = get(&app, "/ready").await;
        assert_eq!(
            r.status,
            if serving {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            "{label}: /ready code (body = {})",
            r.body
        );
        let body = r.json();
        assert_eq!(
            body["status"],
            if serving { "ready" } else { "draining" },
            "{label}: /ready status: {body}"
        );
        assert_eq!(body["ready"], serving, "{label}: /ready ready: {body}");
        assert_eq!(body["draining"], draining, "{label}: /ready draining: {body}");
        assert_eq!(body["model_loaded"], true, "{label}: {body}");
        assert_eq!(body["worker_alive"], true, "{label}: {body}");
        assert_eq!(body["model"], "denno-test", "{label}: {body}");
        assert!(
            body["context_length"].as_u64().unwrap_or(0) > 0,
            "{label}: context_length: {body}"
        );
        assert_eq!(body["pending"], 0, "{label}: {body}");
        assert_eq!(body["in_flight"], 0, "{label}: {body}");
        assert_eq!(
            top_level_keys(&body),
            ready_key_set,
            "{label}: /ready のキー集合: {body}"
        );
        assert_eq!(
            body["aborts"]
                .as_object()
                .map(|m| m.keys().cloned().collect::<BTreeSet<_>>()),
            Some(abort_key_set.clone()),
            "{label}: aborts のキー集合: {body}"
        );
        assert_eq!(
            body["limits"]
                .as_object()
                .map(|m| m.keys().cloned().collect::<BTreeSet<_>>()),
            Some(limit_key_set.clone()),
            "{label}: limits のキー集合: {body}"
        );
        assert_eq!(body["limits"]["max_queue_depth"], 8, "{label}: {body}");
        assert_probe_headers(&r, serving, &format!("{label} /ready"));

        // --- HEAD は GET と同じコードで本文が空 ---
        for path in ["/health", "/ready"] {
            let head = send(&app, "HEAD", path, &[], None).await;
            let get_code = get(&app, path).await.status;
            assert_eq!(head.status, get_code, "{label}: HEAD {path} のコード");
            assert!(head.body.is_empty(), "{label}: HEAD {path} に本文がある");
        }

        // --- /metrics は drain 中も 200 で no-store ---
        let m = get(&app, "/metrics").await;
        assert_eq!(m.status, StatusCode::OK, "{label}: /metrics code");
        assert_eq!(
            m.header("content-type"),
            Some("text/plain; version=0.0.4; charset=utf-8"),
            "{label}: /metrics content-type"
        );
        assert_eq!(
            m.header("cache-control"),
            Some("no-store"),
            "{label}: /metrics cache-control"
        );
        assert_eq!(
            m.header("x-content-type-options"),
            Some("nosniff"),
            "{label}: /metrics nosniff"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. /v1/health は存在しない (404 の OpenAI 封筒)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn v1_health_is_not_exposed() {
    let _g = SERIAL.lock().await;
    let (app, _state) = default_app(true);
    for method in ["GET", "POST", "HEAD"] {
        let r = send(&app, method, "/v1/health", &[], None).await;
        assert_eq!(
            r.status,
            StatusCode::NOT_FOUND,
            "{method} /v1/health は 404 のはず: {}",
            r.body
        );
        if method == "HEAD" {
            // axum の fallback は HEAD でも本文を返す。コードは 404 のまま。
            if !r.body.is_empty() {
                assert_eq!(
                    r.json()["error"]["code"],
                    "unknown_route",
                    "HEAD /v1/health: {}",
                    r.body
                );
            }
        } else {
            let body = r.json();
            assert_eq!(
                body["error"]["code"], "unknown_route",
                "{method} /v1/health: {body}"
            );
            assert_eq!(
                body["error"]["type"], "invalid_request_error",
                "{method} /v1/health: {body}"
            );
            // health JSON を返していないこと (エイリアス化の取り違え防止)。
            assert!(body.get("status").is_none(), "{method}: {body}");
            assert!(body.get("ready").is_none(), "{method}: {body}");
        }
        assert_eq!(
            r.header("content-type"),
            Some("application/json"),
            "{method} /v1/health: content-type"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. /metrics の文法・有限性・counter の整数性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_text_format_is_strict_and_finite() {
    let _g = SERIAL.lock().await;
    let (app, _state) = default_app(true);
    // 既知のルートを 1 往復させ、HTTP カウンタの系列を作る。
    assert_eq!(get(&app, "/health").await.status, StatusCode::OK);
    assert_eq!(get(&app, "/ready").await.status, StatusCode::OK);

    for round in 0..2 {
        let r = get(&app, "/metrics").await;
        assert_eq!(r.status, StatusCode::OK, "{round}: /metrics code");
        assert_eq!(
            r.header("content-type"),
            Some("text/plain; version=0.0.4; charset=utf-8"),
            "{round}: content-type"
        );
        assert_eq!(r.header("cache-control"), Some("no-store"), "{round}");
        let doc = parse_doc(&r.body);
        assert!(!doc.samples.is_empty(), "{round}: サンプルが無い");
        assert!(!doc.types.is_empty(), "{round}: TYPE が無い");
        assert!(!doc.helps.is_empty(), "{round}: HELP が無い");

        for s in &doc.samples {
            let family = family_of(&s.name, &doc.types);
            let ty = doc.types.get(family).expect("TYPE");
            assert!(s.value.is_finite(), "{round}: {} が有限でない", s.name);
            match ty.as_str() {
                "counter" => {
                    assert!(s.value >= 0.0, "{round}: counter {} が負", s.name);
                    assert_eq!(
                        s.value,
                        s.value.trunc(),
                        "{round}: counter {} が整数でない",
                        s.name
                    );
                }
                "gauge" => match family {
                    "denno_server_ready" | "denno_server_draining" => {
                        assert!(
                            s.value == 0.0 || s.value == 1.0,
                            "{round}: {family} が 0/1 でない: {}",
                            s.value
                        );
                    }
                    "denno_kv_reuse_ratio" | "denno_prefix_cache_hit_rate" => {
                        assert!(
                            (0.0..=1.0).contains(&s.value),
                            "{round}: {family} が [0,1] の外: {}",
                            s.value
                        );
                    }
                    _ => {}
                },
                "histogram" => {}
                other => panic!("{round}: 未知の型 {other}"),
            }
        }

        // ヒストグラム: +Inf == _count、累積非減少、le 昇順。
        for family in ["denno_ttft_seconds", "denno_tpot_seconds"] {
            let bucket_name = format!("{family}_bucket");
            let buckets: Vec<(&str, f64)> = doc
                .samples
                .iter()
                .filter(|s| s.name == bucket_name)
                .map(|s| {
                    (
                        s.labels.get("le").expect("le ラベル").as_str(),
                        s.value,
                    )
                })
                .collect();
            assert!(!buckets.is_empty(), "{round}: {family}_bucket が無い");
            assert_eq!(
                buckets.last().map(|(le, _)| *le),
                Some("+Inf"),
                "{round}: {family} の最後が +Inf でない"
            );
            let count = value_of(&doc, &format!("{family}_count"));
            assert_eq!(
                buckets.last().map(|(_, v)| *v),
                Some(count),
                "{round}: {family} の +Inf と _count が不一致"
            );
            let mut prev = 0.0f64;
            for (le, v) in &buckets {
                assert!(*v >= prev, "{round}: {family} が累積でない (le={le})");
                prev = *v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. counter はリクエストを跨いで単調非減少
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_counters_monotonic_across_requests() {
    let _g = SERIAL.lock().await;
    let (app, _state) = default_app(true);

    let d0 = parse_doc(&get(&app, "/metrics").await.body);
    // 既知ルートを複数回叩く (404 は endpoint="other" に丸まる)。
    for _ in 0..3 {
        assert_eq!(get(&app, "/health").await.status, StatusCode::OK);
    }
    for _ in 0..2 {
        assert_eq!(get(&app, "/ready").await.status, StatusCode::OK);
    }
    assert_eq!(get(&app, "/v1/health").await.status, StatusCode::NOT_FOUND);
    let d1 = parse_doc(&get(&app, "/metrics").await.body);
    let d2 = parse_doc(&get(&app, "/metrics").await.body);

    let m0 = series_map(&d0);
    let m1 = series_map(&d1);
    let m2 = series_map(&d2);

    // 3 回すべてに現れる counter 系列は単調非減少。
    let mut checked = 0usize;
    for (key, (family, v0)) in &m0 {
        if d0.types.get(family).map(String::as_str) != Some("counter") {
            continue;
        }
        let Some((_, v1)) = m1.get(key) else { continue };
        let Some((_, v2)) = m2.get(key) else {
            panic!("{key} が 3 回目のスクレイプから消えた");
        };
        assert!(
            v1 >= v0 && v2 >= v1,
            "counter {key} が減少: {v0} -> {v1} -> {v2}"
        );
        checked += 1;
    }
    assert!(checked > 0, "比較できる counter 系列が無い");

    // 新しい系列も単調 (初出は 0 とみなす)。
    for (key, (family, v1)) in &m1 {
        if d1.types.get(family).map(String::as_str) != Some("counter") {
            continue;
        }
        if m0.contains_key(key) {
            continue;
        }
        let v2 = m2.get(key).map(|(_, v)| *v).unwrap_or(*v1);
        assert!(v2 >= *v1, "新規 counter {key} が減少: {v1} -> {v2}");
    }

    // 実リクエストぶんの増分が載っている (絶対値ではなく差分)。
    let http = |doc: &Doc, endpoint: &str, status: &str| -> f64 {
        doc.samples
            .iter()
            .filter(|s| s.name == "denno_http_requests_total")
            .find(|s| {
                s.labels.get("endpoint").map(String::as_str) == Some(endpoint)
                    && s.labels.get("status").map(String::as_str) == Some(status)
            })
            .map(|s| s.value)
            .unwrap_or(0.0)
    };
    assert!(
        http(&d1, "/health", "200") - http(&d0, "/health", "200") >= 3.0,
        "/health のカウンタ増分が 3 未満"
    );
    assert!(
        http(&d1, "/ready", "200") - http(&d0, "/ready", "200") >= 2.0,
        "/ready のカウンタ増分が 2 未満"
    );
    assert!(
        http(&d1, "other", "404") - http(&d0, "other", "404") >= 1.0,
        "/v1/health (other/404) のカウンタ増分が 1 未満"
    );
}

// ---------------------------------------------------------------------------
// 5. ready / draining ゲージがライフサイクルに追従する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_lifecycle_gauges_track_ready_and_drain() {
    let _g = SERIAL.lock().await;
    let (app, state) = default_app(true);

    let doc = parse_doc(&get(&app, "/metrics").await.body);
    assert_eq!(value_of(&doc, "denno_server_ready"), 1.0);
    assert_eq!(value_of(&doc, "denno_server_draining"), 0.0);

    state.scheduler.lifecycle().begin_drain();

    let ready = get(&app, "/ready").await;
    assert_eq!(ready.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(ready.json()["status"], "draining");
    // liveness は drain 中も 200 のまま。
    assert_eq!(get(&app, "/health").await.status, StatusCode::OK);

    let m = get(&app, "/metrics").await;
    assert_eq!(m.status, StatusCode::OK, "/metrics は drain 中も 200");
    assert_eq!(m.header("cache-control"), Some("no-store"));
    let doc = parse_doc(&m.body);
    assert_eq!(
        value_of(&doc, "denno_server_ready"),
        0.0,
        "drain 中は ready=0"
    );
    assert_eq!(
        value_of(&doc, "denno_server_draining"),
        1.0,
        "drain 中は draining=1"
    );
    // 503 の /ready も HTTP カウンタに載る。
    let ready_503 = doc
        .samples
        .iter()
        .filter(|s| s.name == "denno_http_requests_total")
        .find(|s| {
            s.labels.get("endpoint").map(String::as_str) == Some("/ready")
                && s.labels.get("status").map(String::as_str) == Some("503")
        })
        .map(|s| s.value)
        .unwrap_or(0.0);
    assert!(ready_503 >= 1.0, "/ready の 503 がカウンタに無い");
}

// ---------------------------------------------------------------------------
// 6. API キー・私有パスを漏らさない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_and_health_do_not_leak_secrets_or_paths() {
    let _g = SERIAL.lock().await;
    const SECRET: &str = "sk-live-SECRET-2744";
    const MODEL_DIR: &str = "/home/alice/private/models/secret-2744";
    let (app, _state) = app_with("denno-test", MODEL_DIR, Some(SECRET), true);

    let m = get(&app, "/metrics").await;
    let h = get(&app, "/health").await;
    let r = get(&app, "/ready").await;
    // 認証ヘッダを付けても付けなくても本文は同じ (プローブ / スクレイプは認証不要)。
    let r_auth = send(&app, "GET", "/ready", &[("authorization", "Bearer wrong")], None).await;
    let m_auth = send(
        &app,
        "GET",
        "/metrics",
        &[("authorization", "Bearer wrong")],
        None,
    )
    .await;

    assert_eq!(m.status, StatusCode::OK);
    assert_eq!(h.status, StatusCode::OK);
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r_auth.status, StatusCode::OK);
    assert_eq!(m_auth.status, StatusCode::OK);
    assert_eq!(r_auth.body, r.body, "認証ヘッダで /ready 本文が変わった");

    for (what, body) in [
        ("/metrics", &m.body),
        ("/metrics (auth)", &m_auth.body),
        ("/health", &h.body),
        ("/ready", &r.body),
    ] {
        for needle in [
            SECRET,
            "sk-",
            "/home/",
            "/root/",
            MODEL_DIR,
            "model_dir",
            "api_key",
        ] {
            assert!(
                !body.contains(needle),
                "{what} に内部情報 {needle:?} が漏れている: {body}"
            );
        }
    }

    // モデル名は出すが、ディレクトリは出さない。
    assert!(
        m.body.contains("denno_model_info{model=\"denno-test\"} 1"),
        "/metrics に model ラベルが無い: {}",
        m.body
    );
    let doc = parse_doc(&m.body);
    let model = find(&doc, "denno_model_info").expect("denno_model_info");
    assert_eq!(
        model.labels.get("model").map(String::as_str),
        Some("denno-test")
    );
}

// ---------------------------------------------------------------------------
// 7. モデル名のラベルは引用・エスケープされる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_label_values_are_quoted_and_escaped() {
    let _g = SERIAL.lock().await;
    // バックスラッシュ / ダブルクォート / 改行を含む名前でも本文を壊さない。
    let model_name = "denno\\test\"q\nline";
    let (app, _state) = app_with(model_name, "qwen-test-dir", None, true);

    let r = get(&app, "/metrics").await;
    assert_eq!(r.status, StatusCode::OK);
    // strict パーサは生の改行 / 不正なエスケープを panic で弾く。
    let doc = parse_doc(&r.body);
    let sample = find(&doc, "denno_model_info").expect("denno_model_info");
    assert_eq!(
        sample.labels.get("model").map(String::as_str),
        Some(model_name),
        "ラベルのエスケープが往復しない: {:?}",
        sample.label_text
    );
    assert!(
        !r.body.contains("model=\"denno\\test"),
        "生のバックスラッシュが出ている: {}",
        r.body
    );
}
