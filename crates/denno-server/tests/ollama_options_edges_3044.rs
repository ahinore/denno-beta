//! task 3044: Ollama `/api/generate` と `/api/chat` の `raw` / `keep_alive` /
//! `format` / `options` (`num_predict` / `temperature` / `stop`) の組み合わせを
//! 監査し、NDJSON と単一 JSON の応答が一致することを固定する契約テスト。
//!
//! 既存ファイルとの役割分担:
//! - `ollama_generate_opts_2484.rs`: `raw` / `system` / `options` 単体の境界
//! - `ollama_options_edges_2694.rs`: 7 キー同時指定・非有限トークン・
//!   `keep_alive` の型文法
//! - `ollama_compat_1071.rs`: `format` / `think` / `tools` が 200 になること
//! - 本ファイル: **`format` を軸にした経路横断の突き合わせ**。同じ要求を
//!   `stream: true/false`、`raw: true/false`、`/api/chat` と `/api/generate`
//!   で送り、本文・`eval_count`・`prompt_eval_count`・`done_reason` が一致する
//!   こと、`format` が system 指示として効く範囲と効かない範囲、応答のキー集合が
//!   要求フィールドを漏らさないことを検査する。
//!
//! 固定する契約 (`src/ollama.rs` の現実装):
//!
//! - `format: "json"` (前後空白と大小文字を無視) と JSON Schema オブジェクトは
//!   system へ JSON 指示を足すため `prompt_eval_count` が増える。それ以外の値
//!   (`"xml"` / 数値 / `null` / 配列 / bool) は無視され、素の要求と同一結果。
//!   32 KiB を超えるスキーマは埋め込まず無視する。
//! - 指示は既存 system の後ろへ `\n\n` 区切りで連結される (`/api/chat` の
//!   system メッセージ / `/api/generate` の `system` フィールド)。
//! - `raw: true` の `/api/generate` は chat template を通さないため `system` も
//!   `format` も効かない (`prompt_eval_count` と本文が raw 単体と一致)。
//!   `raw: null` は `false` と同じ。`raw` の非 bool は 400。
//! - `keep_alive` は型・文法を検証せず受理して無視する。`format` / `raw` /
//!   `stream` と同時指定しても結果を変えない。
//! - `options.num_predict` の正値は上限 (`done_reason = length`)、0 と負値は
//!   未指定。`options.stop` は本文を切る。`temperature: 0` は greedy。
//!   これらは `format` と併用しても、`raw` でも同じように効く。
//! - 応答のキー集合は経路ごとに固定で、要求の `format` / `keep_alive` /
//!   `options` を漏らさない。ストリームは中間行がすべて `done: false`、
//!   `done: true` は最終行だけ。
//! - 型不正 (`prompt` が文字列でない / `raw` が bool でない / `options.stop` が
//!   文字列でも文字列配列でもない / `num_predict` が整数でない) は 500 ではなく
//!   `{"error": "..."}` の 400。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const CHAT: &str = "/api/chat";
const GEN: &str = "/api/generate";
const URIS: [&str; 2] = [CHAT, GEN];

fn app() -> Router {
    let engine = Engine::from_parts(
        Box::new(DummyModel),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    );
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
    denno_server::router(state)
}

struct Resp {
    status: StatusCode,
    content_type: String,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
    }

    /// Ollama 封筒 `{"error": "<string>"}` を検査してメッセージを返す。
    fn error_message(&self) -> String {
        let v = self.json();
        let obj = v
            .as_object()
            .unwrap_or_else(|| panic!("error 本文が object でない: {v}"));
        assert_eq!(obj.len(), 1, "error 以外のキーが混ざっている: {v}");
        v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error が文字列でない: {v}"))
            .to_string()
    }
}

async fn send_raw(app: &Router, method: &str, uri: &str, body: &str) -> Resp {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    send_raw(app, "POST", uri, &body.to_string()).await
}

// ---------------------------------------------------------------------------
// 要求ビルダ
// ---------------------------------------------------------------------------

/// `stream` と greedy 用の `temperature: 0` だけを持つ最小の要求。
fn body(uri: &str, stream: bool) -> Value {
    if uri == CHAT {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
            "options": {"temperature": 0},
        })
    } else {
        json!({
            "model": MODEL,
            "prompt": "hello",
            "stream": stream,
            "options": {"temperature": 0},
        })
    }
}

/// 追加フィールドを上書きした要求。
fn with(mut b: Value, extra: Value) -> Value {
    for (k, v) in extra.as_object().expect("extra は object").iter() {
        b[k] = v.clone();
    }
    b
}

// ---------------------------------------------------------------------------
// 応答の読み取り
// ---------------------------------------------------------------------------

/// chat は `message.content`、generate は `response` を本文として読む。
fn text_of(uri: &str, v: &Value) -> String {
    if uri == CHAT {
        v["message"]["content"].as_str()
    } else {
        v["response"].as_str()
    }
    .unwrap_or_else(|| panic!("{uri} の本文が文字列でない: {v}"))
    .to_string()
}

fn summary(uri: &str, v: &Value) -> (String, u64, u64, String) {
    (
        text_of(uri, v),
        v["eval_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("eval_count 無し: {v}")),
        v["prompt_eval_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("prompt_eval_count 無し: {v}")),
        v["done_reason"]
            .as_str()
            .unwrap_or_else(|| panic!("done_reason 無し: {v}"))
            .to_string(),
    )
}

/// 非ストリーム応答を 1 個の JSON として検査する。
fn non_stream(uri: &str, r: &Resp) -> Value {
    assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{uri} 非ストリームの content-type = {}",
        r.content_type
    );
    assert_eq!(
        r.body.lines().count(),
        1,
        "{uri} 非ストリーム本文が複数行: {:?}",
        r.body
    );
    assert!(!r.body.ends_with('\n'), "{uri} 非ストリームに末尾改行: {:?}", r.body);
    r.json()
}

/// ストリーム応答を NDJSON として分解し、各行を返す。
fn stream_lines(uri: &str, r: &Resp) -> Vec<Value> {
    assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/x-ndjson"),
        "{uri} ストリームの content-type = {}",
        r.content_type
    );
    assert!(r.body.ends_with('\n'), "{uri} 末尾が改行でない: {:?}", r.body);
    assert_eq!(
        r.body.matches('\n').count(),
        r.body.lines().count(),
        "{uri} 空行が混ざっている: {:?}",
        r.body
    );
    r.body
        .lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("{uri} NDJSON 行が壊れた ({e}): {l:?}"))
        })
        .collect()
}

/// ストリーム応答の中間行の本文連結と最終行を返す。
fn stream_parts(uri: &str, r: &Resp) -> (String, Value) {
    let lines = stream_lines(uri, r);
    let last = lines.last().expect("NDJSON が空").clone();
    assert_eq!(last["done"], true, "{uri} 最終行 = {last}");
    let mut text = String::new();
    for l in &lines[..lines.len() - 1] {
        assert_eq!(l["done"], false, "{uri} 中間行が done: true: {l}");
        text.push_str(&text_of(uri, l));
    }
    assert_eq!(text_of(uri, &last), "", "{uri} 最終行に本文: {last}");
    (text, last)
}

/// 同じ要求を stream: true/false で送り、本文と集計が一致することを検査する。
async fn assert_stream_matches_non_stream(app: &Router, uri: &str, req: &Value) {
    let mut non_req = req.clone();
    non_req["stream"] = json!(false);
    let non = non_stream(uri, &post(app, uri, &non_req).await);
    let mut str_req = req.clone();
    str_req["stream"] = json!(true);
    let (text, last) = stream_parts(uri, &post(app, uri, &str_req).await);

    let want = summary(uri, &non);
    // WordLevel のダミートークナイザは非ストリーム本文の末尾に空白 1 個を
    // 付ける (decode の区切り)。バイト単位の厳密一致は ByteLevel fixture を
    // 使う `ollama_ndjson_parity_2979.rs` が担うので、ここでは末尾空白だけを
    // 正規化して本文が一致することを見る。
    assert_eq!(
        text.trim_end(),
        want.0.trim_end(),
        "{uri} ストリーム連結本文が非ストリームと違う"
    );
    assert!(
        want.0.starts_with(&text),
        "{uri} 非ストリーム本文がストリーム連結の続きでない: stream={text:?} non={:?}",
        want.0
    );
    assert!(
        want.0[text.len()..].chars().all(char::is_whitespace),
        "{uri} 差分が末尾空白でない: stream={text:?} non={:?}",
        want.0
    );
    assert_eq!(last["eval_count"].as_u64(), Some(want.1), "{uri} eval_count");
    assert_eq!(
        last["prompt_eval_count"].as_u64(),
        Some(want.2),
        "{uri} prompt_eval_count"
    );
    assert_eq!(last["done_reason"].as_str(), Some(want.3.as_str()), "{uri} done_reason");
}

fn assert_400(r: &Resp, what: &str) -> String {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{what}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{what} の 400 が JSON でない: {}",
        r.content_type
    );
    let msg = r.error_message();
    assert!(!msg.is_empty(), "{what}: error が空");
    msg
}

// ---------------------------------------------------------------------------
// 1. format の解釈と system への連結
// ---------------------------------------------------------------------------

#[tokio::test]
async fn format_json_hint_applies_consistently_across_stream_and_routes() {
    let app = app();
    for uri in URIS {
        let base = non_stream(uri, &post(&app, uri, &body(uri, false)).await);
        let base_sum = summary(uri, &base);

        // "json" は前後空白と大小文字を無視して同じ指示になる。
        let mut hinted: Option<(String, u64, u64, String)> = None;
        for fmt in [json!("json"), json!("JSON"), json!("  json  ")] {
            let req = with(body(uri, false), json!({"format": fmt}));
            let v = non_stream(uri, &post(&app, uri, &req).await);
            let s = summary(uri, &v);
            assert!(
                s.2 > base_sum.2,
                "{uri} format = {fmt} が system 指示を足していない: {s:?} <= {base_sum:?}"
            );
            if let Some(prev) = &hinted {
                assert_eq!(&s, prev, "{uri} format = {fmt} の表記差で結果が変わった");
            } else {
                hinted = Some(s.clone());
            }
            // ストリームでも同じ本文・集計になる。
            assert_stream_matches_non_stream(&app, uri, &req).await;
        }

        // 未知の値は指示を足さず、素の要求と完全一致する。
        for fmt in [json!("xml"), json!(42), json!(1.5), Value::Null, json!([]), json!(true)] {
            let req = with(body(uri, false), json!({"format": fmt}));
            let v = non_stream(uri, &post(&app, uri, &req).await);
            assert_eq!(
                summary(uri, &v),
                base_sum,
                "{uri} format = {fmt} が無視されていない"
            );
            assert_stream_matches_non_stream(&app, uri, &req).await;
        }
    }
}

#[tokio::test]
async fn format_schema_hint_and_size_cap() {
    let app = app();
    for uri in URIS {
        let base = non_stream(uri, &post(&app, uri, &body(uri, false)).await);
        let base_count = summary(uri, &base).2;

        let schema = json!({
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
        });
        let req = with(body(uri, false), json!({"format": schema}));
        let v = non_stream(uri, &post(&app, uri, &req).await);
        assert!(
            summary(uri, &v).2 > base_count,
            "{uri} schema 指示が system に載っていない"
        );
        assert_stream_matches_non_stream(&app, uri, &req).await;

        // 32 KiB 超のスキーマは埋め込まない (素の要求と同じ)。
        let big = json!({"const": "x".repeat(40 * 1024)});
        let req = with(body(uri, false), json!({"format": big}));
        let v = non_stream(uri, &post(&app, uri, &req).await);
        assert_eq!(
            summary(uri, &v),
            summary(uri, &base),
            "{uri} 巨大スキーマが無視されていない"
        );
    }
}

#[tokio::test]
async fn format_hint_appends_after_existing_system() {
    let app = app();

    // /api/generate の system フィールド。
    let mut plain = body(GEN, false);
    plain["system"] = json!("be brief");
    let plain_v = non_stream(GEN, &post(&app, GEN, &plain).await);
    let plain_count = summary(GEN, &plain_v).2;
    let with_fmt = with(plain.clone(), json!({"format": "json"}));
    let fmt_v = non_stream(GEN, &post(&app, GEN, &with_fmt).await);
    assert!(
        summary(GEN, &fmt_v).2 > plain_count,
        "generate: system の後ろに format 指示が連結されていない"
    );
    assert_stream_matches_non_stream(&app, GEN, &with_fmt).await;

    // /api/chat の system メッセージ。
    let mut chat = body(CHAT, false);
    chat["messages"] = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]);
    let chat_plain = non_stream(CHAT, &post(&app, CHAT, &chat).await);
    let chat_count = summary(CHAT, &chat_plain).2;
    let chat_fmt = with(chat, json!({"format": "json"}));
    let chat_fmt_v = non_stream(CHAT, &post(&app, CHAT, &chat_fmt).await);
    assert!(
        summary(CHAT, &chat_fmt_v).2 > chat_count,
        "chat: system の後ろに format 指示が連結されていない"
    );
    assert_stream_matches_non_stream(&app, CHAT, &chat_fmt).await;
}

// ---------------------------------------------------------------------------
// 2. raw と format / system / keep_alive の組み合わせ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn raw_generate_bypasses_template_so_format_and_system_are_inert() {
    let app = app();
    let raw_base = with(
        body(GEN, false),
        json!({"raw": true, "prompt": "t0 t1 t2"}),
    );
    let base = non_stream(GEN, &post(&app, GEN, &raw_base).await);
    let base_sum = summary(GEN, &base);
    assert!(base_sum.2 > 0, "raw の prompt_eval_count が 0: {base:?}");

    for extra in [
        json!({"format": "json"}),
        json!({"format": {"type": "object"}}),
        json!({"system": "be brief"}),
        json!({"keep_alive": "5m"}),
        json!({"format": "json", "system": "be brief", "keep_alive": 0}),
    ] {
        let req = with(raw_base.clone(), extra.clone());
        let v = non_stream(GEN, &post(&app, GEN, &req).await);
        assert_eq!(
            summary(GEN, &v),
            base_sum,
            "raw: {extra} が結果を変えた"
        );
        assert_stream_matches_non_stream(&app, GEN, &req).await;
    }

    // raw: null は false と同じ (chat template を通す)。
    let non_raw = non_stream(GEN, &post(&app, GEN, &body(GEN, false)).await);
    let null_raw = with(body(GEN, false), json!({"raw": Value::Null}));
    let null_v = non_stream(GEN, &post(&app, GEN, &null_raw).await);
    assert_eq!(
        summary(GEN, &null_v),
        summary(GEN, &non_raw),
        "raw: null が raw: false と違う"
    );

    // raw の非 bool は 400 (500 にしない)。
    for bad in [json!("true"), json!(1), json!([]), json!({})] {
        let req = with(body(GEN, false), json!({"raw": bad}));
        let msg = assert_400(&post(&app, GEN, &req).await, &format!("raw = {bad}"));
        assert!(
            msg.contains("raw") || msg.contains("invalid request body"),
            "raw = {bad}: {msg}"
        );
    }
}

#[tokio::test]
async fn keep_alive_is_inert_next_to_format_raw_and_stream() {
    let app = app();
    // generate だけ raw を振る。chat は raw 非対応なので常に false 側。
    let raws: &[bool] = &[false, true];
    for uri in URIS {
        for &raw in raws {
            if uri == CHAT && raw {
                continue;
            }
            for fmt in [Value::Null, json!("json")] {
                for stream in [false, true] {
                    let mut req = body(uri, stream);
                    if uri == GEN {
                        req["raw"] = json!(raw);
                    }
                    if !fmt.is_null() {
                        req["format"] = fmt.clone();
                    }
                    let want = summary(uri, &non_stream(uri, &post(&app, uri, &with(req.clone(), json!({"stream": false}))).await));

                    for ka in [
                        json!("5m"),
                        json!("1h30m"),
                        json!("bogus"),
                        json!(""),
                        json!(0),
                        json!(-1),
                        json!(1.5),
                        Value::Null,
                        json!({"refresh": "5m"}),
                        json!([1, 2]),
                        json!(true),
                    ] {
                        let req_ka = with(req.clone(), json!({"keep_alive": ka}));
                        let r = post(&app, uri, &req_ka).await;
                        assert_eq!(
                            r.status,
                            StatusCode::OK,
                            "{uri} raw={raw} format={fmt} stream={stream} keep_alive={ka}: {}",
                            r.body
                        );
                        let leaked;
                        if stream {
                            assert!(
                                r.content_type.starts_with("application/x-ndjson"),
                                "{uri} keep_alive={ka} content-type = {}",
                                r.content_type
                            );
                            let (text, last) = stream_parts(uri, &r);
                            assert_eq!(
                                text.trim_end(),
                                want.0.trim_end(),
                                "{uri} keep_alive={ka} が本文を変えた"
                            );
                            assert_eq!(last["eval_count"].as_u64(), Some(want.1), "{uri} keep_alive={ka}");
                            assert_eq!(
                                last["prompt_eval_count"].as_u64(),
                                Some(want.2),
                                "{uri} keep_alive={ka}"
                            );
                            assert_eq!(last["done_reason"].as_str(), Some(want.3.as_str()), "{uri} keep_alive={ka}");
                            leaked = last.get("keep_alive").is_some();
                        } else {
                            let v = non_stream(uri, &r);
                            assert_eq!(
                                summary(uri, &v),
                                want,
                                "{uri} raw={raw} format={fmt} keep_alive={ka} が結果を変えた"
                            );
                            leaked = v.get("keep_alive").is_some();
                        }
                        assert!(
                            !leaked,
                            "{uri} keep_alive が応答へ漏れた: {}",
                            r.body
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. options と format / raw の組み合わせ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn options_num_predict_temperature_stop_with_format_and_raw() {
    let app = app();
    for uri in URIS {
        let raws: &[bool] = if uri == GEN { &[false, true] } else { &[false] };
        for &raw in raws {
            for fmt in [Value::Null, json!("json")] {
                let mk = |stream: bool| {
                    let mut b = body(uri, stream);
                    if uri == GEN {
                        b["raw"] = json!(raw);
                    }
                    if !fmt.is_null() {
                        b["format"] = fmt.clone();
                    }
                    b
                };
                let base = non_stream(uri, &post(&app, uri, &mk(false)).await);
                let base_sum = summary(uri, &base);
                assert!(base_sum.2 > 0, "{uri} raw={raw} fmt={fmt} baseline: {base:?}");

                // num_predict の正値は上限。0 は未指定。
                for (n, want_reason, want_eval) in [
                    (1i64, "length", 1u64),
                    (3, "length", 3),
                    (5, "length", 5),
                ] {
                    let mut req = mk(false);
                    req["options"]["num_predict"] = json!(n);
                    let v = non_stream(uri, &post(&app, uri, &req).await);
                    let s = summary(uri, &v);
                    assert_eq!(s.1, want_eval, "{uri} raw={raw} fmt={fmt} num_predict={n}: {s:?}");
                    assert_eq!(s.3, want_reason, "{uri} raw={raw} fmt={fmt} num_predict={n}: {s:?}");
                    assert_stream_matches_non_stream(&app, uri, &req).await;
                }

                let mut zero = mk(false);
                zero["options"]["num_predict"] = json!(0);
                let zero_v = non_stream(uri, &post(&app, uri, &zero).await);
                assert_eq!(
                    summary(uri, &zero_v),
                    base_sum,
                    "{uri} raw={raw} fmt={fmt} num_predict=0 が未指定扱いでない"
                );

                // stop は本文を切り、ストリームでも同じ位置で止まる。
                let words: Vec<&str> = base_sum.0.split_whitespace().collect();
                assert!(words.len() >= 3, "{uri} 基準本文が短い: {base_sum:?}");
                let stop = words[1].to_string();
                let mut req = mk(false);
                req["options"]["stop"] = json!([stop.clone()]);
                let v = non_stream(uri, &post(&app, uri, &req).await);
                let s = summary(uri, &v);
                assert_eq!(s.3, "stop", "{uri} raw={raw} fmt={fmt} stop: {s:?}");
                assert!(
                    !s.0.contains(&stop),
                    "{uri} raw={raw} fmt={fmt} stop が本文に残る: {s:?}"
                );
                assert!(s.0.len() < base_sum.0.len(), "{uri} stop で切れていない: {s:?}");
                assert_stream_matches_non_stream(&app, uri, &req).await;

                // 文字列 1 本と配列 1 個は同じ。
                let mut as_string = mk(false);
                as_string["options"]["stop"] = json!(stop);
                let sv = non_stream(uri, &post(&app, uri, &as_string).await);
                assert_eq!(summary(uri, &sv), s, "{uri} stop の形で結果が違う");

                // temperature 0 + top_p + num_predict 4 の複合。
                let mut combo = mk(false);
                combo["options"] = json!({
                    "temperature": 0,
                    "top_p": 0.9,
                    "num_predict": 4,
                    "stop": "",
                });
                let cv = non_stream(uri, &post(&app, uri, &combo).await);
                let cs = summary(uri, &cv);
                assert_eq!(cs.1, 4, "{uri} raw={raw} fmt={fmt} combo: {cs:?}");
                assert_eq!(cs.3, "length", "{uri} raw={raw} fmt={fmt} combo: {cs:?}");
                assert_stream_matches_non_stream(&app, uri, &combo).await;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 応答のキー集合 (要求フィールドを漏らさない)
// ---------------------------------------------------------------------------

fn assert_keys(v: &Value, want: &[&str], what: &str) {
    let obj = v.as_object().unwrap_or_else(|| panic!("{what}: object でない: {v}"));
    let mut got: Vec<&str> = obj.keys().map(String::as_str).collect();
    got.sort_unstable();
    let mut want_sorted = want.to_vec();
    want_sorted.sort_unstable();
    assert_eq!(got, want_sorted, "{what}: キー集合が違う: {v}");
}

#[tokio::test]
async fn response_key_sets_are_fixed_and_do_not_echo_request_fields() {
    let app = app();
    let done_keys = [
        "done",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ];

    for uri in URIS {
        let req = with(
            body(uri, false),
            json!({
                "format": "json",
                "keep_alive": "5m",
                "options": {"temperature": 0, "num_predict": 3, "stop": ""},
            }),
        );
        let v = non_stream(uri, &post(&app, uri, &req).await);

        let mut want: Vec<&str> = vec!["model", "created_at"];
        want.push(if uri == CHAT { "message" } else { "response" });
        want.extend_from_slice(&done_keys);
        assert_keys(&v, &want, &format!("{uri} 非ストリーム"));
        assert!(v.get("format").is_none(), "{uri} 応答に format が漏れた: {v}");
        assert!(v.get("keep_alive").is_none(), "{uri} 応答に keep_alive が漏れた: {v}");
        assert!(v.get("options").is_none(), "{uri} 応答に options が漏れた: {v}");

        // 中間行は model / created_at / 本文 / done だけ。最終行は非ストリームと
        // 同じ集計フィールドを持つ。
        let lines = stream_lines(uri, &post(&app, uri, &with(req.clone(), json!({"stream": true}))).await);
        assert!(lines.len() >= 2, "{uri} NDJSON が短い: {lines:?}");
        let mut line_keys: Vec<&str> = vec!["model", "created_at", "done"];
        line_keys.push(if uri == CHAT { "message" } else { "response" });
        for l in &lines[..lines.len() - 1] {
            assert_keys(l, &line_keys, &format!("{uri} 中間行"));
        }
        let last = lines.last().unwrap();
        assert_keys(last, &want, &format!("{uri} 最終行"));
        assert!(last.get("format").is_none(), "{uri} 最終行に format が漏れた: {last}");
        assert!(last.get("keep_alive").is_none(), "{uri} 最終行に keep_alive が漏れた: {last}");
    }
}

// ---------------------------------------------------------------------------
// 5. 型不正は 400 (500 にしない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_field_types_are_400_not_500() {
    let app = app();

    for uri in URIS {
        for raw in [false, true] {
            if uri == CHAT && raw {
                continue;
            }
            let mut base = body(uri, false);
            if uri == GEN {
                base["raw"] = json!(raw);
            }

            // prompt は文字列のみ (generate)。chat は messages が必須なので対象外。
            if uri == GEN {
                for bad in [json!(42), json!(["hi"]), json!({"text": "hi"}), json!(true)] {
                    let req = with(base.clone(), json!({"prompt": bad}));
                    assert_400(&post(&app, GEN, &req).await, &format!("prompt = {bad}"));
                }
            }

            // options.num_predict は整数のみ。
            for bad in [json!(1.5), json!("3"), json!([1]), json!(true)] {
                let mut req = base.clone();
                req["options"]["num_predict"] = bad.clone();
                assert_400(
                    &post(&app, uri, &req).await,
                    &format!("{uri} num_predict = {bad}"),
                );
            }

            // options.stop は文字列 or 文字列配列のみ。
            for bad in [json!(42), json!(1.5), json!(true), json!({"a": 1}), json!(["ok", 1])] {
                let mut req = base.clone();
                req["options"]["stop"] = bad.clone();
                let msg = assert_400(
                    &post(&app, uri, &req).await,
                    &format!("{uri} stop = {bad}"),
                );
                assert!(msg.contains("stop"), "{uri} stop = {bad}: {msg}");
            }

            // 400 の後でも正常要求は通る (状態が壊れていない)。
            let ok = post(&app, uri, &base).await;
            assert_eq!(ok.status, StatusCode::OK, "{uri} 復帰: {}", ok.body);
        }
    }

    // format の型違いは 400 にしない (未知値として無視する)。
    for uri in URIS {
        for fmt in [json!(0), json!(1.5), json!([]), json!({}), json!(true), Value::Null] {
            let req = with(body(uri, false), json!({"format": fmt}));
            let r = post(&app, uri, &req).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} format = {fmt}: {}", r.body);
        }
    }
}
