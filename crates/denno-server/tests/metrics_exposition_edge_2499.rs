//! Task 2499: `/metrics` の Prometheus 文法・ヒストグラム・ゼロ時 NaN のエッジテスト。
//!
//! `metrics_edge_2054.rs` (ラベルエスケープ / 値の有限性 / エラーカウンタの単調性) と
//! `metrics_edge_1024.rs` (バケット境界への割り当て) を補完し、次を固定する。
//!
//! - `GET /metrics` は `text/plain; version=0.0.4; charset=utf-8` と
//!   `cache-control: no-store` を返す (スクレイプ結果を共有キャッシュに残さない)。
//!   スクレイプを繰り返してもヘッダは変わらない。
//! - ヒストグラムの `le` は有限の昇順で並び、`+Inf` が最後。`_bucket{le="+Inf"}` は
//!   必ず `_count` と一致し、累積値は単調非減少、各バケット値は非負整数。
//! - 観測 0 件のヒストグラムは全バケット / `_sum` / `_count` が `0` を出し、
//!   `NaN` / `Inf` を出さない (0 除算の経路を作らない)。
//! - すべての gauge / counter は有限かつ非負。counter とバケットは整数、
//!   比率ゲージは `[0, 1]`、`ready` / `draining` は 0 か 1。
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
use denno_server::metrics::{self, CompletionSample};
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// ボディ上限 (byte)。このファイルでは上限超過を使わないので小さめでよい。
const BODY_LIMIT: usize = 4096;

/// `metrics.rs` が宣言する TTFT / TPOT のバケット数 (境界 + `+Inf`)。
const TTFT_BUCKETS: usize = 12 + 1;
const TPOT_BUCKETS: usize = 10 + 1;

// ---------------------------------------------------------------------------
// アプリ生成 / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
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

async fn get(app: &Router, uri: &str) -> Resp {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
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

async fn scrape(app: &Router) -> Doc {
    let r = get(app, "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
    parse_doc(&r.body)
}

// ---------------------------------------------------------------------------
// format 0.0.4 のパーサ (文法違反は panic)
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

/// 値の書式: 符号なし / `-` + 10 進数のみ (指数表記・`NaN` / `Inf` を許さない)。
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
        .split_once(' ')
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
            // HELP の直後は同じファミリの TYPE。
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
        let key = format!("{}{{{}}}", sample.name, sample.label_text);
        assert!(
            seen.insert(key.clone()),
            "{idx} 行目: 系列が重複している: {key}"
        );
        samples.push(sample);
        idx += 1;
    }

    Doc { types, samples }
}

fn find<'a>(doc: &'a Doc, name: &str) -> Option<&'a Sample> {
    doc.samples.iter().find(|s| s.name == name)
}

fn value_of(doc: &Doc, name: &str) -> f64 {
    find(doc, name)
        .unwrap_or_else(|| panic!("{name} が無い"))
        .value
}

/// `family_bucket` の `(le, 累積値)` を出力順のまま返す。
fn buckets_of<'a>(doc: &'a Doc, family: &str) -> Vec<(String, f64)> {
    let bucket_name = format!("{family}_bucket");
    doc.samples
        .iter()
        .filter(|s| s.name == bucket_name)
        .map(|s| {
            let le = s
                .labels
                .get("le")
                .unwrap_or_else(|| panic!("{bucket_name} に le ラベルが無い"))
                .clone();
            (le, s.value)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// ヒストグラムの不変条件 (単調性 / +Inf == _count / 整数値)
// ---------------------------------------------------------------------------

fn assert_histogram_invariants(doc: &Doc, family: &str, expected_buckets: usize) {
    let buckets = buckets_of(doc, family);
    assert_eq!(
        buckets.len(),
        expected_buckets,
        "{family} のバケット数が想定と違う: {buckets:?}"
    );

    let (last_le, last_value) = buckets.last().expect("バケットが空");
    assert_eq!(last_le, "+Inf", "{family} の最後の le が +Inf でない");
    let count = value_of(doc, &format!("{family}_count"));
    assert_eq!(
        *last_value, count,
        "{family}: _bucket{{le=\"+Inf\"}} ({last_value}) != _count ({count})"
    );
    assert_eq!(count, count.trunc(), "{family}_count が整数でない");
    assert!(count >= 0.0, "{family}_count が負: {count}");

    // 有限の le は昇順・狭義単調。累積値は単調非減少で非負整数。
    let mut prev_le = f64::NEG_INFINITY;
    let mut prev_value = 0.0f64;
    for (le, value) in &buckets[..buckets.len() - 1] {
        let parsed: f64 = le
            .parse()
            .unwrap_or_else(|_| panic!("{family} の le が数値でない: {le:?}"));
        assert!(parsed.is_finite(), "{family} の le が有限でない: {le:?}");
        assert!(
            parsed > prev_le,
            "{family} の le が昇順でない: {prev_le} -> {parsed}"
        );
        assert!(
            *value >= prev_value,
            "{family} の累積値が減少: le={le} で {prev_value} -> {value}"
        );
        assert_eq!(
            *value,
            value.trunc(),
            "{family} のバケット値が整数でない: le={le} で {value}"
        );
        assert!(*value >= 0.0, "{family} のバケット値が負: {value}");
        prev_le = parsed;
        prev_value = *value;
    }
    assert!(
        *last_value >= prev_value,
        "{family}: +Inf ({last_value}) が直前の累積 ({prev_value}) より小さい"
    );

    let sum = value_of(doc, &format!("{family}_sum"));
    assert!(sum.is_finite(), "{family}_sum が有限でない: {sum}");
    assert!(sum >= 0.0, "{family}_sum が負: {sum}");
}

// ---------------------------------------------------------------------------
// 1. no-store ヘッダと本文の文法
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_scrape_is_no_store_and_grammar_clean() {
    let _g = SERIAL.lock().await;
    let app = app();

    // 2 回スクレイプしても同じヘッダ契約 (キャッシュされていないことを示す)。
    for round in 0..2 {
        let r = get(&app, "/metrics").await;
        assert_eq!(r.status, StatusCode::OK, "/metrics が 200 でない");
        assert_eq!(
            r.header("content-type"),
            Some("text/plain; version=0.0.4; charset=utf-8"),
            "{round} 回目: Content-Type が Prometheus text format と違う: {:?}",
            r.header("content-type")
        );
        assert_eq!(
            r.header("cache-control"),
            Some("no-store"),
            "{round} 回目: /metrics に cache-control: no-store が無い: {:?}",
            r.header("cache-control")
        );
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "{round} 回目: nosniff が無い"
        );
        // 本文は strict なパーサを通る (文法違反は panic)。
        let doc = parse_doc(&r.body);
        assert!(!doc.samples.is_empty(), "サンプルが 1 行も無い");
        assert!(!doc.types.is_empty(), "TYPE が 1 行も無い");
    }
}

// ---------------------------------------------------------------------------
// 2. 観測 0 件のヒストグラム (ゼロ時 NaN を作らない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_sample_histogram_renders_zero_not_nan() {
    let _g = SERIAL.lock().await;
    let app = app();
    // このファイルは TPOT を一度も観測しないので、TPOT は常に 0 件。
    let doc = scrape(&app).await;

    let buckets = buckets_of(&doc, "denno_tpot_seconds");
    assert_eq!(buckets.len(), TPOT_BUCKETS);
    for (le, value) in &buckets {
        assert_eq!(*value, 0.0, "観測 0 件なのに le={le} が {value}");
    }
    assert_eq!(value_of(&doc, "denno_tpot_seconds_count"), 0.0);
    assert_eq!(value_of(&doc, "denno_tpot_seconds_sum"), 0.0);

    // 本文に NaN / Inf の値が現れない (le="+Inf" ラベルは除く)。
    for line in doc_lines(&doc) {
        let value_text = line.rsplit_once(' ').map(|(_, v)| v).unwrap_or("");
        assert!(
            !value_text.contains("NaN") && !value_text.contains("nan"),
            "NaN が値に漏れている: {line}"
        );
        assert_ne!(value_text, "Inf", "Inf が値に漏れている: {line}");
        assert_ne!(value_text, "+Inf", "Inf が値に漏れている: {line}");
    }

    // 不変条件はゼロ状態でも成立する (+Inf == _count == 0)。
    assert_histogram_invariants(&doc, "denno_tpot_seconds", TPOT_BUCKETS);
    assert_histogram_invariants(&doc, "denno_ttft_seconds", TTFT_BUCKETS);
}

/// 本文を「サンプル行だけ」に絞って返す (HELP / TYPE を除く)。
fn doc_lines(doc: &Doc) -> Vec<String> {
    let mut out = Vec::new();
    for s in &doc.samples {
        let text = if s.label_text.is_empty() {
            format!("{} {}", s.name, s.value)
        } else {
            format!("{}{{{}}} {}", s.name, s.label_text, s.value)
        };
        out.push(text);
    }
    out
}

// ---------------------------------------------------------------------------
// 3. バケットの累積単調性 / +Inf == _count / 境界の包含
// ---------------------------------------------------------------------------

#[tokio::test]
async fn histogram_buckets_are_cumulative_and_inf_equals_count() {
    let _g = SERIAL.lock().await;
    let app = app();

    let before = scrape(&app).await;
    assert_histogram_invariants(&before, "denno_ttft_seconds", TTFT_BUCKETS);
    let before_buckets = buckets_of(&before, "denno_ttft_seconds");
    let before_count = value_of(&before, "denno_ttft_seconds_count");
    let before_sum = value_of(&before, "denno_ttft_seconds_sum");

    // 境界ちょうどの値を含めて観測する (`secs <= le` で入る)。
    // 0.0 と 0.01 は le="0.01"、0.025 は le="0.025"、1.0 は le="1"、
    // 60.0 は le="60"、60 超は +Inf のみ。
    let samples = [0.0f64, 0.01, 0.025, 1.0, 60.0, 60.0001];
    for ttft in samples {
        metrics::record_completion(&CompletionSample {
            input_tokens: 1,
            output_tokens: 1,
            cached_tokens: 0,
            ttft_secs: Some(ttft),
            tpot_secs: None,
        });
    }

    let after = scrape(&app).await;
    assert_histogram_invariants(&after, "denno_ttft_seconds", TTFT_BUCKETS);
    assert_histogram_invariants(&after, "denno_tpot_seconds", TPOT_BUCKETS);

    let after_buckets = buckets_of(&after, "denno_ttft_seconds");
    let delta = |le: &str| -> f64 {
        let b = before_buckets
            .iter()
            .find(|(l, _)| l == le)
            .map(|(_, v)| *v)
            .unwrap_or(0.0);
        let a = after_buckets
            .iter()
            .find(|(l, _)| l == le)
            .map(|(_, v)| *v)
            .unwrap_or(0.0);
        a - b
    };

    // 累積の期待値 (6 件を昇順に積んだもの)。
    assert_eq!(delta("0.01"), 2.0, "0.0 と 0.01 が le=0.01 に入る");
    assert_eq!(delta("0.025"), 3.0);
    assert_eq!(delta("0.05"), 3.0);
    assert_eq!(delta("1"), 4.0, "1.0 は le=1 に含まれる (<=)");
    assert_eq!(delta("2.5"), 4.0);
    assert_eq!(delta("60"), 5.0, "60.0 は le=60 に含まれる (<=)");
    assert_eq!(delta("+Inf"), 6.0, "60 超は +Inf のみ");

    // +Inf == _count は差分でも一致する。
    assert_eq!(
        value_of(&after, "denno_ttft_seconds_count") - before_count,
        6.0
    );
    assert_eq!(delta("+Inf"), 6.0);

    // _sum は観測値の和 (fmt_f は 6 桁丸めなので許容誤差で見る)。
    let expected_sum: f64 = samples.iter().sum();
    let got_sum = value_of(&after, "denno_ttft_seconds_sum") - before_sum;
    assert!(
        (got_sum - expected_sum).abs() < 1e-3,
        "ttft _sum の差分が想定と違う: {got_sum} (期待 {expected_sum})"
    );

    // 累積値は単調で、le の数値順と一致する (順序の取り違えを検出)。
    let mut prev = 0.0f64;
    for (le, value) in &after_buckets {
        assert!(*value >= prev, "le={le} で累積が減少: {prev} -> {value}");
        prev = *value;
    }
}

// ---------------------------------------------------------------------------
// 4. gauge / counter の有限性・非負性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn gauges_and_counters_are_finite_and_non_negative() {
    let _g = SERIAL.lock().await;
    let app = app();

    // 成功 (200) とエラー (404 / 400) を流し、0 以外の値も検査対象にする。
    assert_eq!(get(&app, "/health").await.status, StatusCode::OK);
    assert_eq!(
        get(&app, "/no-such-route").await.status,
        StatusCode::NOT_FOUND
    );
    // TPOT はこのファイルのゼロ件テスト用に空けておく (ttft だけ観測する)。
    metrics::record_completion(&CompletionSample {
        input_tokens: 3,
        output_tokens: 2,
        cached_tokens: 1,
        ttft_secs: Some(0.5),
        tpot_secs: None,
    });

    let doc = scrape(&app).await;
    assert!(!doc.samples.is_empty());

    for s in &doc.samples {
        assert!(
            s.value.is_finite(),
            "{} の値が有限でない: {}",
            s.name,
            s.value
        );
        assert!(s.value >= 0.0, "{} が負: {}", s.name, s.value);
        let family = family_of(&s.name, &doc.types);
        match doc.types.get(family).map(String::as_str) {
            Some("counter") => assert_eq!(
                s.value,
                s.value.trunc(),
                "カウンタ {} が整数でない: {}",
                s.name,
                s.value
            ),
            Some("histogram") => {
                // バケット / _count は整数。_sum は観測値の和なので小数を持つ。
                if !s.name.ends_with("_sum") {
                    assert_eq!(
                        s.value,
                        s.value.trunc(),
                        "ヒストグラム系列 {} が整数でない: {}",
                        s.name,
                        s.value
                    );
                }
            }
            _ => {}
        }
    }

    // 比率ゲージは [0, 1]。
    for name in ["denno_prefix_cache_hit_rate", "denno_kv_reuse_ratio"] {
        let v = value_of(&doc, name);
        assert!((0.0..=1.0).contains(&v), "{name} が [0,1] の外: {v}");
    }
    // ready / draining は 0 か 1。
    for name in ["denno_server_ready", "denno_server_draining"] {
        let v = value_of(&doc, name);
        assert!(v == 0.0 || v == 1.0, "{name} が 0/1 でない: {v}");
    }

    // 両ヒストグラムの不変条件 (観測済みでも崩れない)。
    assert_histogram_invariants(&doc, "denno_ttft_seconds", TTFT_BUCKETS);
    assert_histogram_invariants(&doc, "denno_tpot_seconds", TPOT_BUCKETS);
}
