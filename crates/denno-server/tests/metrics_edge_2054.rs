//! Task 2054: `/metrics` の Prometheus ラベルエスケープ・単調性・
//! Content-Type のエッジテスト。
//!
//! `metrics_edge_1459.rs` (exposition 構文とラベル衛生) と
//! `metrics_parity_1691.rs` (プロトコル横断のステータス別カウンタ) を補完する。
//! 対象 (`crates/denno-server/src/metrics.rs` と `lib.rs` の `header_hygiene` /
//! `metrics_endpoint` を読んで確認した契約):
//!
//! - `GET /metrics` は `text/plain; version=0.0.4; charset=utf-8` と
//!   `cache-control: no-store` を返す (スクレイプ結果を共有キャッシュに残さない)。
//! - ラベル値の `\` / `"` / 改行は `\\` / `\"` / `\n` にエスケープされ、
//!   1 サンプルは必ず 1 行に収まる (生の改行を出さない)。
//! - 本文は format 0.0.4。`# HELP` の直後に同じファミリの `# TYPE` が 1 回。
//!   メトリクス名は `[a-zA-Z_:][a-zA-Z0-9_:]*`。
//! - サンプル値は有限の 10 進数 (NaN / Inf / 指数表記を出さない)。
//! - エラー終端の HTTP カウンタは 1 リクエストにつきちょうど 1 増え、
//!   スクレイプをまたいで単調。完走系の計器は動かさない。
//!
//! 計器はプロセス全体で共有されるため、このバイナリ内のテストは `SERIAL` で
//! 直列化し、期待値は絶対値ではなく差分で見る。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::metrics;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, RunStatsSnapshot, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// ボディ上限 (byte)。このファイルでは上限超過を使わないので小さめでよい。
const BODY_LIMIT: usize = 4096;

/// `metrics.rs` が出し得るラベル名だけを許す。
const ALLOWED_LABELS: &[&str] = &["model", "reason", "endpoint", "status", "le"];

/// 1 リクエストで完走する Anthropic 形式の最小ボディ。
const VALID_MESSAGES_BODY: &str = concat!(
    r#"{"model":"denno-test","max_tokens":1,"temperature":0.0,"stream":false,"#,
    r#""messages":[{"role":"user","content":"t0"}]}"#
);

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn app_with(api_key: Option<&str>) -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    // env に依存しないルーター (レート制限は無効、ボディ上限は明示)。
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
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
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    headers_in: &[(&str, &str)],
    body: Option<&str>,
) -> Resp {
    let mut b = Request::builder().method(method).uri(uri);
    for (k, v) in headers_in {
        b = b.header(*k, *v);
    }
    let payload = match body {
        Some(text) => Body::from(text.to_string()),
        None => Body::empty(),
    };
    let req = b.body(payload).unwrap();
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

async fn scrape(app: &Router) -> Doc {
    let r = get(app, "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    parse_doc(&r.body)
}

// ---------------------------------------------------------------------------
// format 0.0.4 の厳密なパーサ
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Sample {
    name: String,
    labels: Vec<(String, String)>,
    /// ラベル部分の生テキスト (ラベル無しは空)。重複系列の判定に使う。
    label_text: String,
    value: f64,
}

struct Doc {
    helps: BTreeMap<String, String>,
    types: BTreeMap<String, String>,
    samples: Vec<Sample>,
}

/// メトリクス名: `[a-zA-Z_:][a-zA-Z0-9_:]*`
fn valid_metric_name(name: &str) -> bool {
    let mut it = name.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

/// 値の書式: 符号なし / `-` + 10 進数のみ (指数表記・`+`・空白を許さない)。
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

/// `k="v",k2="v2"` を読み、値をアンエスケープして返す。
/// 許されるエスケープは `\\` / `\"` / `\n` のみ (format 0.0.4)。
fn parse_labels(s: &str) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = Vec::new();
    if s.is_empty() {
        return Ok(out);
    }
    if s.ends_with(',') {
        return Err("末尾にカンマがある".to_string());
    }
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let start = i;
        while i < chars.len()
            && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == ':')
        {
            i += 1;
        }
        if i == start {
            return Err("ラベル名が不正".to_string());
        }
        let name: String = chars[start..i].iter().collect();
        if chars.get(i) != Some(&'=') {
            return Err(format!("ラベル {name} に = が無い"));
        }
        i += 1;
        if chars.get(i) != Some(&'"') {
            return Err(format!("ラベル {name} の値が引用されていない"));
        }
        i += 1;
        let mut val = String::new();
        loop {
            match chars.get(i) {
                None => return Err(format!("ラベル {name} の値が閉じていない")),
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
                        other => {
                            return Err(format!("ラベル {name} に不正なエスケープ: {other:?}"))
                        }
                    }
                    i += 1;
                }
                Some('\n') | Some('\r') => {
                    return Err(format!("ラベル {name} の値に生の改行がある"))
                }
                Some(c) => {
                    val.push(*c);
                    i += 1;
                }
            }
        }
        if out.iter().any(|(k, _)| *k == name) {
            return Err(format!("ラベル {name} が重複している"));
        }
        out.push((name, val));
        if i == chars.len() {
            break;
        }
        if chars[i] != ',' {
            return Err(format!("ラベル間の区切りが不正: {:?}", chars[i]));
        }
        i += 1;
    }
    Ok(out)
}

fn parse_sample(line: &str) -> Result<Sample, String> {
    if line.contains('\t') {
        return Err("タブが混ざっている".to_string());
    }
    let (series, value_text) = line
        .split_once(' ')
        .ok_or_else(|| "名前と値の区切りが無い".to_string())?;
    if value_text.is_empty() || value_text.contains(' ') {
        return Err(format!("値の書式が不正: {value_text:?}"));
    }
    if !valid_value_text(value_text) {
        return Err(format!("値が 10 進数でない: {value_text:?}"));
    }
    let value: f64 = value_text
        .parse()
        .map_err(|_| format!("値が数値でない: {value_text:?}"))?;
    if !value.is_finite() {
        return Err(format!("値が有限でない: {value_text:?}"));
    }
    if value_text.contains('e') || value_text.contains('E') {
        return Err(format!("値が指数表記: {value_text:?}"));
    }

    let (name, label_text, labels) = match series.find('{') {
        Some(open) => {
            if !series.ends_with('}') {
                return Err(format!("ラベル集合が }} で閉じていない: {series}"));
            }
            let name = &series[..open];
            let inner = &series[open + 1..series.len() - 1];
            (name.to_string(), inner.to_string(), parse_labels(inner)?)
        }
        None => {
            if series.contains('}') {
                return Err(format!("対応しない }}: {series}"));
            }
            (series.to_string(), String::new(), Vec::new())
        }
    };
    if !valid_metric_name(&name) {
        return Err(format!("メトリクス名が不正: {name:?}"));
    }
    Ok(Sample {
        name,
        labels,
        label_text,
        value,
    })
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

/// 本文全体を検証する。文法違反は panic。
fn parse_doc(body: &str) -> Doc {
    assert!(body.ends_with('\n'), "本文が改行で終わっていない");
    assert!(!body.contains('\r'), "CR が混ざっている");
    assert!(!body.contains("\n\n"), "空行 (二重改行) が混ざっている");
    // 改行以外の制御文字 (タブ・NUL 等) は出さない。
    for c in body.chars() {
        assert!(
            c == '\n' || !c.is_control(),
            "制御文字が混入している: {:?}",
            c
        );
    }

    let mut helps: BTreeMap<String, String> = BTreeMap::new();
    let mut types: BTreeMap<String, String> = BTreeMap::new();
    let mut samples: Vec<Sample> = Vec::new();
    let mut seen_series: BTreeSet<String> = BTreeSet::new();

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
            assert!(
                valid_metric_name(name),
                "{idx} 行目: HELP の名前が不正: {name}"
            );
            assert!(!help.is_empty(), "{idx} 行目: HELP の説明が空");
            assert!(
                helps.insert(name.to_string(), help.to_string()).is_none(),
                "{idx} 行目: HELP {name} が重複"
            );
            // HELP の直後は同じファミリの TYPE (この実装の出力順)。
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
            assert!(
                valid_metric_name(name),
                "{idx} 行目: TYPE の名前が不正: {name}"
            );
            assert!(
                matches!(
                    ty,
                    "counter" | "gauge" | "histogram" | "summary" | "untyped"
                ),
                "{idx} 行目: 未知の型 {ty}"
            );
            assert!(
                types.insert(name.to_string(), ty.to_string()).is_none(),
                "{idx} 行目: TYPE {name} が重複"
            );
            assert!(
                helps.contains_key(name),
                "{idx} 行目: TYPE {name} に対応する HELP が無い"
            );
            idx += 1;
            continue;
        }
        assert!(
            !line.starts_with('#'),
            "{idx} 行目: 未知のコメント行: {line}"
        );

        let sample = parse_sample(line)
            .unwrap_or_else(|e| panic!("{idx} 行目: サンプルが不正 ({e}): {line}"));
        for (k, _) in &sample.labels {
            assert!(
                ALLOWED_LABELS.contains(&k.as_str()),
                "{idx} 行目: 未知のラベル {k:?}"
            );
        }
        let family = family_of(&sample.name, &types);
        assert!(
            types.contains_key(family),
            "{idx} 行目: {family} の TYPE がサンプルより後ろ / 欠落: {line}"
        );
        assert!(
            helps.contains_key(family),
            "{idx} 行目: {family} の HELP が無い: {line}"
        );
        let key = format!("{}{{{}}}", sample.name, sample.label_text);
        assert!(
            seen_series.insert(key.clone()),
            "{idx} 行目: 系列が重複している: {key}"
        );
        samples.push(sample);
        idx += 1;
    }

    Doc {
        helps,
        types,
        samples,
    }
}

fn find_sample<'a>(doc: &'a Doc, name: &str) -> Option<&'a Sample> {
    doc.samples.iter().find(|s| s.name == name)
}

/// カウンタ系列の `(name{labels}) -> value`。
fn counter_values(doc: &Doc) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for s in &doc.samples {
        let family = family_of(&s.name, &doc.types);
        if doc.types.get(family).map(String::as_str) == Some("counter") {
            out.insert(format!("{}{{{}}}", s.name, s.label_text), s.value);
        }
    }
    out
}

fn http_key(endpoint: &str, status: u16) -> String {
    format!("denno_http_requests_total{{endpoint=\"{endpoint}\",status=\"{status}\"}}")
}

fn snapshot() -> RunStatsSnapshot {
    RunStatsSnapshot {
        completed: 0,
        aborted_timeout: 0,
        aborted_disconnected: 0,
        aborted_error: 0,
    }
}

/// ラベル値の仕様どおりのエスケープ (`\` / `"` / 改行のみ)。
fn escape_label(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

// ---------------------------------------------------------------------------
// 1. Content-Type / cache-control / エスケープ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn content_type_and_cache_control_are_prometheus_safe() {
    let _g = SERIAL.lock().await;
    // 認証が有効でも /metrics はキー無しで読める (スクレイパはキーを持たない)。
    let app = app_with(Some("probe-2054-key"));

    let r = get(&app, "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    assert_eq!(
        r.header("content-type"),
        Some("text/plain; version=0.0.4; charset=utf-8"),
        "Content-Type が Prometheus text format と違う: {:?}",
        r.header("content-type")
    );
    assert_eq!(
        r.header("cache-control"),
        Some("no-store"),
        "/metrics に cache-control: no-store が無い: {:?}",
        r.header("cache-control")
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "nosniff が無い: {:?}",
        r.header("x-content-type-options")
    );
    assert!(
        !r.header("content-type")
            .unwrap_or("")
            .contains("application/json"),
        "JSON の Content-Type が付いている"
    );

    let doc = parse_doc(&r.body);
    assert!(!doc.samples.is_empty(), "サンプルが 1 行も無い");
    assert!(!doc.helps.is_empty(), "HELP が 1 行も無い");
}

#[tokio::test]
async fn label_values_are_escaped_and_round_trip() {
    let _g = SERIAL.lock().await;

    // エスケープが必要な文字 (引用符 / バックスラッシュ / 改行) を model 名に載せる。
    let models = ["plain-model", "q\"x\\y\nz", "\\", "\"", "a\nb\nc"];
    for model in models {
        let text = metrics::render(model, 0, 0, &snapshot(), true, false);
        let doc = parse_doc(&text);

        let sample = find_sample(&doc, "denno_model_info").expect("denno_model_info が無い");
        let got = sample
            .labels
            .iter()
            .find(|(k, _)| k == "model")
            .map(|(_, v)| v.as_str())
            .expect("model ラベルが無い");
        assert_eq!(got, model, "ラベル値が往復しない: {model:?}");

        // 1 サンプルは 1 行。生の改行がラベル値に漏れていない。
        let lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("denno_model_info"))
            .collect();
        assert_eq!(lines.len(), 1, "denno_model_info が複数行に分裂: {lines:?}");
        assert!(
            lines[0].contains(&format!(
                "denno_model_info{{model=\"{}\"}} 1",
                escape_label(model)
            )),
            "エスケープ表記が仕様と違う: {}",
            lines[0]
        );
        // 生の制御文字 (改行以外) を出さない。
        for c in text.chars() {
            assert!(c == '\n' || !c.is_control(), "制御文字が混入: {c:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. HELP / TYPE / メトリクス名
// ---------------------------------------------------------------------------

#[tokio::test]
async fn help_type_and_metric_names_are_strictly_valid() {
    let _g = SERIAL.lock().await;
    let app = app_with(None);
    assert_eq!(get(&app, "/health").await.status, StatusCode::OK);
    let doc = scrape(&app).await;

    // HELP と TYPE は同じファミリ集合で、名前はすべて format 0.0.4 の文法に合う
    // (パーサが検証済み)。ここでは集合の一致と説明文の非空を確認する。
    assert_eq!(
        doc.helps.keys().collect::<BTreeSet<_>>(),
        doc.types.keys().collect::<BTreeSet<_>>(),
        "HELP と TYPE のファミリ集合が不一致"
    );
    for (name, help) in &doc.helps {
        assert!(valid_metric_name(name), "HELP の名前が不正: {name}");
        assert!(!help.is_empty(), "{name} の HELP が空");
        assert!(
            help.chars().all(|c| c.is_ascii_graphic() || c == ' '),
            "{name} の HELP に非 ASCII / 制御文字"
        );
    }

    // TYPE を宣言したファミリはサンプルを持つ。唯一の例外は
    // `denno_http_requests_total` (まだ 1 本も記録していないときだけ空)。
    let with_samples: BTreeSet<String> = doc
        .samples
        .iter()
        .map(|s| family_of(&s.name, &doc.types).to_string())
        .collect();
    for name in doc.types.keys() {
        if name == "denno_http_requests_total" {
            continue;
        }
        assert!(
            with_samples.contains(name),
            "TYPE {name} はあるがサンプルが 1 行も無い"
        );
    }
    // ヒストグラムは _bucket / _sum / _count を必ずそろえる。
    for (name, ty) in &doc.types {
        if ty != "histogram" {
            continue;
        }
        let suffixes: BTreeSet<&str> = doc
            .samples
            .iter()
            .filter_map(|s| s.name.strip_prefix(name.as_str()))
            .collect();
        assert_eq!(
            suffixes,
            BTreeSet::from(["_bucket", "_sum", "_count"]),
            "{name} のヒストグラム系列が不正"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 値の有限性 (NaN / Inf / 指数表記なし)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn sample_values_are_finite_decimal_numbers() {
    let _g = SERIAL.lock().await;
    let app = app_with(None);

    // 成功とエラーの両方を 1 本ずつ流し、0 以外の値も検査対象にする。
    assert_eq!(get(&app, "/health").await.status, StatusCode::OK);
    assert_eq!(
        get(&app, "/no-such-route").await.status,
        StatusCode::NOT_FOUND
    );
    let bad = send(
        &app,
        "POST",
        "/v1/messages",
        &[("content-type", "application/json")],
        Some("{not json"),
    )
    .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);

    let doc = scrape(&app).await;
    for s in &doc.samples {
        assert!(
            s.value.is_finite(),
            "{} の値が有限でない: {}",
            s.name,
            s.value
        );
        let family = family_of(&s.name, &doc.types);
        match doc.types.get(family).map(String::as_str) {
            Some("counter") => assert!(s.value >= 0.0, "カウンタ {} が負: {}", s.name, s.value),
            Some("histogram") => assert!(
                s.value >= 0.0 && s.value == s.value.trunc(),
                "ヒストグラム系列 {} が非負整数でない: {}",
                s.name,
                s.value
            ),
            _ => {}
        }
    }
    // 比率ゲージは [0, 1] (分母 0 のときは 0)。
    {
        let name = "denno_prefix_cache_hit_rate";
        if let Some(s) = find_sample(&doc, name) {
            assert!(
                (0.0..=1.0).contains(&s.value),
                "{name} が [0,1] の外: {}",
                s.value
            );
        }
    }
    // ready / draining は 0 か 1。
    for name in ["denno_server_ready", "denno_server_draining"] {
        let s = find_sample(&doc, name).unwrap_or_else(|| panic!("{name} が無い"));
        assert!(
            s.value == 0.0 || s.value == 1.0,
            "{name} が 0/1 でない: {}",
            s.value
        );
    }
}

// ---------------------------------------------------------------------------
// 4. エラーカウンタの正確性と単調性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn error_counters_increment_once_and_stay_monotonic() {
    let _g = SERIAL.lock().await;
    let api_key = format!("{}{}", "probe", "-2054-key");
    let app = app_with(Some(&api_key));

    let before = scrape(&app).await;

    // 404 x4: 未知パスは endpoint="other" に丸められる。
    for _ in 0..4 {
        assert_eq!(
            get(&app, "/no-such-route").await.status,
            StatusCode::NOT_FOUND
        );
    }
    // 401 x4: キー無しの推論リクエスト。
    for _ in 0..4 {
        let r = send(
            &app,
            "POST",
            "/v1/messages",
            &[("content-type", "application/json")],
            Some(VALID_MESSAGES_BODY),
        )
        .await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED);
    }
    // 400 x4: キー付きだが JSON 構文エラー。
    for _ in 0..4 {
        let r = send(
            &app,
            "POST",
            "/v1/messages",
            &[
                ("content-type", "application/json"),
                ("x-api-key", api_key.as_str()),
            ],
            Some("{not json"),
        )
        .await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST);
    }

    let after = scrape(&app).await;

    // 各リクエストは対象の系列だけをちょうど 4 増やす。
    // スクレイプ自身が /metrics/200 を 1 増やす (before の描画後に加算される)。
    let mut expected: BTreeMap<String, f64> = BTreeMap::new();
    expected.insert(http_key("other", 404), 4.0);
    expected.insert(http_key("/v1/messages", 401), 4.0);
    expected.insert(http_key("/v1/messages", 400), 4.0);
    expected.insert(http_key("/metrics", 200), 1.0);

    let c0 = counter_values(&before);
    let c1 = counter_values(&after);
    for key in c0.keys() {
        assert!(
            c1.contains_key(key),
            "カウンタ系列 {key} がスクレイプで消えた"
        );
    }
    let mut keys: BTreeSet<&String> = c0.keys().collect();
    keys.extend(c1.keys());
    for key in keys {
        let v0 = c0.get(key).copied().unwrap_or(0.0);
        let v1 = c1.get(key).copied().unwrap_or(0.0);
        assert!(v1 >= v0, "カウンタ {key} が減少: {v0} -> {v1}");
        let want = expected.get(key).copied().unwrap_or(0.0);
        assert_eq!(
            v1 - v0,
            want,
            "カウンタ {key} の差分が {want} でない: {}",
            v1 - v0
        );
    }

    // エラー終端は完走系の計器を動かさない。
    for name in [
        "denno_requests_completed_total",
        "denno_prompt_tokens_total",
        "denno_completion_tokens_total",
        "denno_ttft_seconds_count",
        "denno_tpot_seconds_count",
    ] {
        let a = find_sample(&before, name).map(|s| s.value).unwrap_or(0.0);
        let b = find_sample(&after, name).map(|s| s.value).unwrap_or(0.0);
        assert_eq!(a, b, "エラー終端で {name} が動いた: {a} -> {b}");
    }

    // さらにスクレイプを重ねても全カウンタが単調。
    let d2 = scrape(&app).await;
    let d3 = scrape(&app).await;
    let s1 = counter_values(&after);
    let s2 = counter_values(&d2);
    let s3 = counter_values(&d3);
    for (key, v1) in &s1 {
        let v2 = *s2
            .get(key)
            .unwrap_or_else(|| panic!("{key} が 2 回目のスクレイプで消えた"));
        let v3 = *s3
            .get(key)
            .unwrap_or_else(|| panic!("{key} が 3 回目のスクレイプで消えた"));
        assert!(
            *v1 <= v2 && v2 <= v3,
            "{key} が単調でない: {v1} / {v2} / {v3}"
        );
    }
}
