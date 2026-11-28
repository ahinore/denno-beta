//! task 2694: Ollama `/api/chat` / `/api/generate` の `options` と
//! `keep_alive` の境界、`stream` フレーミング、`/api/show` / `/api/tags` の
//! スキーマ安定性を固定する契約テスト。
//!
//! 既存テストとの重複を避けるため、ここでは「単一キー」ではなく
//! **複数キーの同時指定**・**JSON の非有限トークン**・**keep_alive の
//! duration 文字列文法**・**非ストリームとストリームの突き合わせ**・
//! **照会系の漏洩検査** を角度にする。
//!
//! 固定する契約 (`src/ollama.rs` の現実装):
//!
//! - `options` の `temperature` / `top_p` は有限値なら範囲を問わず受理
//!   (`temperature <= 0` = greedy)。`num_predict` は正値のみ採用し 0 と負値は
//!   未指定、`i64::MIN`/`i64::MAX` も 400 にしない。`stop` は文字列 or 文字列
//!   配列で、空文字・空配列・null は停止列なし。
//! - `top_k` / `repeat_penalty` / `seed` は未知キーとして無視する
//!   (docs/api.md)。同時に指定しても greedy 出力を変えない。
//! - JSON に `NaN` / `Infinity` / `-Infinity` トークンは無いので、それらは
//!   パース段階で 400。`1e40` / `-1e40` は f32 で inf になり `temperature` /
//!   `top_p` の有限性検査で 400 (`1e400` は f64 でも範囲外なのでパース 400)。
//!   `stream: true` でも本文検証は NDJSON を流す前に走り、平文 JSON の 400。
//! - `keep_alive` は値の型も文字列文法も検証しない (モデル常駐なので
//!   解放要求に意味を持たせない)。`"5m"` / `"1h30m"` / `0` / `-1` /
//!   `"bogus"` / `""` / object / 配列 / bool をすべて受理し、出力を変えない。
//! - `stream: false` は 1 行 JSON (`application/json`、末尾改行なし)、
//!   `stream: true` (未指定も同じ) は NDJSON (`application/x-ndjson`、末尾改行
//!   あり)。`done: true` は最終行だけ 1 本で、`eval_count` /
//!   `prompt_eval_count` / `done_reason` が非ストリームと一致する。
//! - `/api/tags` と `/api/show` はキー集合が固定。`digest` は 64 hex で
//!   呼び出し間で安定。`/api/show` の未指定は 400、未知モデルは 404 で、
//!   応答に内部ホストパス (cwd / `/home` / `/work` / `model_dir`) を漏らさない。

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
/// `EngineInfo::model_dir` は本番で `--model-dir` の basename が入る。
/// 応答へ漏れないことを検査するための番兵。
const MODEL_DIR_SENTINEL: &str = "weights-basename-2694";

fn app() -> Router {
    let engine = Engine::from_parts(
        Box::new(DummyModel),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    );
    let mut info = EngineInfo::from_engine(&engine);
    info.model_dir = MODEL_DIR_SENTINEL.to_string();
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

async fn post_raw(app: &Router, uri: &str, body: &str) -> Resp {
    send_raw(app, "POST", uri, body).await
}

async fn get(app: &Router, uri: &str) -> Resp {
    send_raw(app, "GET", uri, "").await
}

const URIS: [&str; 2] = ["/api/chat", "/api/generate"];

fn body_for(uri: &str, options: Value) -> Value {
    if uri == "/api/chat" {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": false,
            "options": options,
        })
    } else {
        json!({
            "model": MODEL,
            "prompt": "hello",
            "stream": false,
            "options": options,
        })
    }
}

/// 生 JSON 本文を組み立てる (`options` に JSON の非有限トークンを埋めるため)。
fn raw_body(uri: &str, stream: bool, options_json: &str) -> String {
    if uri == "/api/chat" {
        format!(
            r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"hello"}}],"stream":{stream},"options":{options_json}}}"#
        )
    } else {
        format!(
            r#"{{"model":"{MODEL}","prompt":"hello","stream":{stream},"options":{options_json}}}"#
        )
    }
}

/// 本文・eval_count・prompt_eval_count・done_reason。greedy なら完全一致する。
#[derive(Debug, PartialEq, Eq)]
struct Summary {
    text: String,
    eval_count: u64,
    prompt_eval_count: u64,
    done_reason: String,
}

fn text_of(uri: &str, v: &Value) -> String {
    if uri == "/api/chat" {
        v["message"]["content"].as_str()
    } else {
        v["response"].as_str()
    }
    .unwrap_or_else(|| panic!("{uri} の本文が文字列でない: {v}"))
    .to_string()
}

/// 本文を除いた集計 (NDJSON の最終行は本文が空なので、こちらで突き合わせる)。
fn counts(uri: &str, v: &Value) -> (u64, u64, String) {
    let s = summary(uri, v);
    (s.eval_count, s.prompt_eval_count, s.done_reason)
}

fn summary(uri: &str, v: &Value) -> Summary {
    Summary {
        text: text_of(uri, v),
        eval_count: v["eval_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("eval_count 無し: {v}")),
        prompt_eval_count: v["prompt_eval_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("prompt_eval_count 無し: {v}")),
        done_reason: v["done_reason"]
            .as_str()
            .unwrap_or_else(|| panic!("done_reason 無し: {v}"))
            .to_string(),
    }
}

/// greedy の基準値 (`temperature: 0`)。dummy は `t5..t11` を出して EOS で止まる。
async fn baseline(app: &Router, uri: &str) -> Summary {
    let r = post(app, uri, &body_for(uri, json!({"temperature": 0}))).await;
    assert_eq!(r.status, StatusCode::OK, "{uri} baseline: {}", r.body);
    let s = summary(uri, &r.json());
    assert_eq!(s.done_reason, "stop", "{uri} baseline: {s:?}");
    assert!(s.eval_count >= 3, "{uri} baseline が短い: {s:?}");
    s
}

fn assert_400(r: &Resp, what: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{what}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{what} の 400 が JSON でない: {}",
        r.content_type
    );
    assert!(!r.error_message().is_empty(), "{what}: error が空");
}

// ---------------------------------------------------------------------------
// 1. 7 キー同時指定 + 境界値
// ---------------------------------------------------------------------------

#[tokio::test]
async fn all_option_keys_at_boundaries_keep_greedy_output() {
    let app = app();
    for uri in URIS {
        let base = baseline(&app, uri).await;

        // temperature は greedy を保つ 0 以下だけ。top_k / repeat_penalty / seed は
        // 未知キー (docs/api.md) なので、どんな値でも出力へ効かない。
        let variants = [
            // 全 7 キーを 1 個の object に同時指定。
            json!({
                "temperature": 0,
                "top_p": 0.9,
                "top_k": 40,
                "repeat_penalty": 1.1,
                "num_predict": 0,
                "seed": 42,
                "stop": "",
            }),
            // 各キーの下限側の境界。
            json!({
                "temperature": -0.0,
                "top_p": 0.0,
                "top_k": 0,
                "repeat_penalty": 0.0,
                "num_predict": 0,
                "seed": 0,
                "stop": [],
            }),
            json!({
                "temperature": -1.0,
                "top_p": -1.0,
                "top_k": -1,
                "repeat_penalty": -1.0,
                "num_predict": -1,
                "seed": -1,
                "stop": null,
            }),
            // i64 の両端と有限の最大付近。`num_predict <= 0` は未指定扱い。
            json!({
                "temperature": -1e38,
                "top_p": 1e38,
                "top_k": 1_000_000_000i64,
                "repeat_penalty": 1e38,
                "num_predict": i64::MIN,
                "seed": i64::MIN,
                "stop": ["", ""],
            }),
            json!({
                "temperature": 0,
                "num_predict": i64::MAX,
                "seed": i64::MAX,
                "top_k": i64::MAX,
                "repeat_penalty": 1.0,
                "top_p": 1.0,
                "stop": [],
            }),
        ];

        for opts in variants {
            let r = post(&app, uri, &body_for(uri, opts.clone())).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} options={opts}: {}", r.body);
            assert_eq!(
                summary(uri, &r.json()),
                base,
                "{uri} options={opts} が greedy 出力を変えた"
            );
        }
    }
}

#[tokio::test]
async fn unknown_keys_are_inert_even_next_to_active_ones() {
    let app = app();
    for uri in URIS {
        let base = baseline(&app, uri).await;
        // 有効キー (temperature / num_predict / stop) と未知キーを混ぜても、
        // 未知キーの有無だけで出力が変わらないこと。
        let with_unknown = json!({
            "temperature": 0,
            "num_predict": 4,
            "stop": "",
            "top_k": 7,
            "repeat_penalty": 1.3,
            "seed": 1234,
        });
        let without_unknown = json!({
            "temperature": 0,
            "num_predict": 4,
            "stop": "",
        });
        let a = post(&app, uri, &body_for(uri, with_unknown)).await;
        let b = post(&app, uri, &body_for(uri, without_unknown)).await;
        assert_eq!(a.status, StatusCode::OK, "{uri}: {}", a.body);
        assert_eq!(b.status, StatusCode::OK, "{uri}: {}", b.body);
        let sa = summary(uri, &a.json());
        let sb = summary(uri, &b.json());
        assert_eq!(sa, sb, "{uri}: 未知キーが出力へ効いた");
        assert_eq!(sa.eval_count, 4, "{uri}: {sa:?}");
        assert_eq!(sa.done_reason, "length", "{uri}: {sa:?}");
        assert_ne!(sa, base, "{uri}: num_predict=4 が効いていない");
    }
}

#[tokio::test]
async fn stop_truncates_with_all_other_keys_present() {
    let app = app();
    for uri in URIS {
        let base = baseline(&app, uri).await;
        let words: Vec<&str> = base.text.split_whitespace().collect();
        assert!(words.len() >= 4, "{uri} の基準本文が短い: {base:?}");
        let stop = words[2].to_string();

        let opts = json!({
            "temperature": 0,
            "top_p": 1.0,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "num_predict": 0,
            "seed": 7,
            "stop": [stop.clone()],
        });
        let r = post(&app, uri, &body_for(uri, opts)).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        let s = summary(uri, &r.json());
        assert_eq!(s.done_reason, "stop", "{uri}: {s:?}");
        assert!(!s.text.contains(&stop), "{uri} stop が本文に残る: {s:?}");
        assert!(s.text.len() < base.text.len(), "{uri} 切っていない: {s:?}");
        assert_eq!(
            s.prompt_eval_count, base.prompt_eval_count,
            "{uri}: options がプロンプトを変えた"
        );

        // 文字列 1 本と配列 1 個は同じ結果。
        let as_string = json!({"temperature": 0, "stop": stop});
        let r2 = post(&app, uri, &body_for(uri, as_string)).await;
        assert_eq!(r2.status, StatusCode::OK, "{uri}: {}", r2.body);
        assert_eq!(summary(uri, &r2.json()), s, "{uri}: stop の形で結果が違う");
    }
}

// ---------------------------------------------------------------------------
// 2. JSON の非有限トークン / 数値の溢れ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_finite_json_tokens_are_400_not_500() {
    let app = app();
    for uri in URIS {
        for stream in [false, true] {
            // JSON 仕様に NaN / Infinity は無い。serde_json はパース段階で拒否し、
            // 400 の Ollama 封筒になる (500 や panic にしない)。
            for tok in ["NaN", "Infinity", "-Infinity"] {
                for key in ["temperature", "top_p", "num_predict", "seed", "top_k"] {
                    let body = raw_body(uri, stream, &format!(r#"{{"{key}":{tok}}}"#));
                    let r = post_raw(&app, uri, &body).await;
                    assert_400(&r, &format!("{uri} stream={stream} {key}={tok}"));
                    assert!(
                        !r.content_type.starts_with("application/x-ndjson"),
                        "{uri} stream={stream} {key}={tok}: NDJSON で 400 を返した"
                    );
                }
            }

            // f32 で inf になる有限表記は有限性検査で 400。
            for num in ["1e40", "-1e40", "3.5e38"] {
                for key in ["temperature", "top_p"] {
                    let body = raw_body(uri, stream, &format!(r#"{{"{key}":{num}}}"#));
                    let r = post_raw(&app, uri, &body).await;
                    assert_400(&r, &format!("{uri} stream={stream} {key}={num}"));
                    let msg = r.error_message();
                    assert!(
                        msg.contains(key) && msg.contains("finite"),
                        "{uri} {key}={num}: {msg}"
                    );
                }
            }

            // f64 でも範囲外の表記はパース段階の 400。
            for num in ["1e400", "-1e400"] {
                for key in ["temperature", "top_p", "num_predict"] {
                    let body = raw_body(uri, stream, &format!(r#"{{"{key}":{num}}}"#));
                    let r = post_raw(&app, uri, &body).await;
                    assert_400(&r, &format!("{uri} stream={stream} {key}={num}"));
                }
            }
        }

        // 400 の後でも正常要求は通る (状態が壊れていない)。
        let r = post(&app, uri, &body_for(uri, json!({"temperature": 0}))).await;
        assert_eq!(r.status, StatusCode::OK, "{uri} 復帰: {}", r.body);
    }
}

// ---------------------------------------------------------------------------
// 3. keep_alive の形と文字列文法
// ---------------------------------------------------------------------------

#[tokio::test]
async fn keep_alive_duration_strings_and_invalid_strings_are_inert() {
    let app = app();
    for uri in URIS {
        let base = baseline(&app, uri).await;
        // Ollama の duration 文字列 (有効 / 無効) と整数・null・object・配列・bool。
        // 現実装は型も文法も検証せず受理して無視する (モデルは常駐)。
        let forms = [
            json!("5m"),
            json!("0s"),
            json!("1h30m"),
            json!("-1m"),
            json!(""),
            json!("bogus"),
            json!("5 minutes"),
            json!(0),
            json!(-1),
            json!(300),
            json!(1.5),
            Value::Null,
            json!({"refresh": "5m"}),
            json!([1, 2]),
            json!(true),
        ];

        for ka in forms {
            for stream in [false, true] {
                let mut body = body_for(uri, json!({"temperature": 0}));
                body["keep_alive"] = ka.clone();
                body["stream"] = json!(stream);
                let r = post(&app, uri, &body).await;
                assert_eq!(
                    r.status,
                    StatusCode::OK,
                    "{uri} stream={stream} keep_alive={ka}: {}",
                    r.body
                );

                if stream {
                    assert!(
                        r.content_type.starts_with("application/x-ndjson"),
                        "{uri} keep_alive={ka}: content-type = {}",
                        r.content_type
                    );
                    assert!(r.body.ends_with('\n'), "{uri} keep_alive={ka}: 末尾改行なし");
                    let lines: Vec<Value> = r
                        .body
                        .lines()
                        .map(|l| {
                            serde_json::from_str(l)
                                .unwrap_or_else(|e| panic!("NDJSON 行が壊れた ({e}): {l:?}"))
                        })
                        .collect();
                    let last = lines.last().expect("NDJSON が空");
                    assert_eq!(last["done"], true, "{uri} keep_alive={ka}: {last}");
                    assert_eq!(
                        counts(uri, last),
                        (base.eval_count, base.prompt_eval_count, base.done_reason.clone()),
                        "{uri} keep_alive={ka} がストリーム出力を変えた"
                    );
                    // keep_alive が応答のフィールドを増やさない。
                    assert!(
                        last.get("keep_alive").is_none(),
                        "{uri} keep_alive={ka}: 応答に keep_alive が漏れた: {last}"
                    );
                } else {
                    assert_eq!(
                        summary(uri, &r.json()),
                        base,
                        "{uri} keep_alive={ka} が出力を変えた"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. stream: false と stream: true のフレーミング一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_false_and_true_framing_agree_on_content_and_counts() {
    let app = app();
    let opts = json!({
        "temperature": 0,
        "top_p": 0.9,
        "top_k": 40,
        "repeat_penalty": 1.1,
        "num_predict": 3,
        "seed": 11,
        "stop": "",
    });

    for uri in URIS {
        // 非ストリーム: 1 行 JSON、末尾改行なし。
        let mut body = body_for(uri, opts.clone());
        body["stream"] = json!(false);
        let non = post(&app, uri, &body).await;
        assert_eq!(non.status, StatusCode::OK, "{uri}: {}", non.body);
        assert!(
            non.content_type.starts_with("application/json"),
            "{uri} 非ストリーム content-type = {}",
            non.content_type
        );
        assert_eq!(non.body.lines().count(), 1, "{uri}: {:?}", non.body);
        assert!(!non.body.ends_with('\n'), "{uri}: 末尾改行あり");
        let non_v = non.json();
        let non_s = summary(uri, &non_v);
        assert_eq!(non_s.eval_count, 3, "{uri}: {non_s:?}");
        assert_eq!(non_s.done_reason, "length", "{uri}: {non_s:?}");

        // ストリーム: NDJSON。行数 = 改行数、最終行だけ done:true。
        for explicit in [Some(true), None] {
            let mut body = body_for(uri, opts.clone());
            match explicit {
                Some(v) => body["stream"] = json!(v),
                None => {
                    body.as_object_mut().unwrap().remove("stream");
                }
            }
            let r = post(&app, uri, &body).await;
            assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
            assert!(
                r.content_type.starts_with("application/x-ndjson"),
                "{uri} stream={explicit:?} content-type = {}",
                r.content_type
            );
            assert!(r.body.ends_with('\n'), "{uri} stream={explicit:?}: 末尾改行なし");
            assert_eq!(
                r.body.matches('\n').count(),
                r.body.lines().count(),
                "{uri} stream={explicit:?}: 空行が混ざる"
            );

            let lines: Vec<Value> = r
                .body
                .lines()
                .map(|l| {
                    serde_json::from_str(l)
                        .unwrap_or_else(|e| panic!("NDJSON 行が壊れた ({e}): {l:?}"))
                })
                .collect();
            assert!(!lines.is_empty(), "{uri}: NDJSON が空");
            let (final_line, deltas) = lines.split_last().unwrap();
            assert_eq!(
                final_line["done"], true,
                "{uri} stream={explicit:?}: 最終行 = {final_line}"
            );
            assert!(
                deltas.iter().all(|l| l["done"] == false),
                "{uri} stream={explicit:?}: done:false 以外が混ざる: {deltas:?}"
            );
            // 最終行の本文は空で、本文は delta 行の連結。
            assert_eq!(text_of(uri, final_line), "", "{uri}: {final_line}");
            let joined: String = deltas.iter().map(|l| text_of(uri, l)).collect();
            assert_eq!(
                joined, non_s.text,
                "{uri} stream={explicit:?}: delta 連結が非ストリーム本文と違う"
            );

            // 最終行の集計は非ストリームと一致し、型は数値。
            assert_eq!(
                counts(uri, final_line),
                (non_s.eval_count, non_s.prompt_eval_count, non_s.done_reason.clone()),
                "{uri} stream={explicit:?}: 最終行の集計が非ストリームと違う"
            );
            for key in [
                "total_duration",
                "load_duration",
                "prompt_eval_count",
                "prompt_eval_duration",
                "eval_count",
                "eval_duration",
            ] {
                assert!(
                    final_line[key].is_u64(),
                    "{uri} stream={explicit:?}: {key} が u64 でない: {final_line}"
                );
            }
            assert_eq!(final_line["model"], MODEL, "{uri}: {final_line}");
            assert!(
                final_line["created_at"].as_str().is_some_and(|s| s.ends_with('Z')),
                "{uri}: created_at = {}",
                final_line["created_at"]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. /api/tags と /api/show のスキーマ安定性
// ---------------------------------------------------------------------------

fn sorted_keys(v: &Value) -> Vec<String> {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("オブジェクトでない: {v}"));
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    keys.sort_unstable();
    keys
}

fn keys_of(list: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = list.iter().map(|s| s.to_string()).collect();
    v.sort_unstable();
    v
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// `YYYY-MM-DDTHH:MM:SSZ` (20 文字) か。
fn is_rfc3339_secs(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 20
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
        && b[19] == b'Z'
        && [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18]
            .iter()
            .all(|&i| b[i].is_ascii_digit())
}

#[tokio::test]
async fn tags_schema_is_stable_and_digest_is_deterministic() {
    let app = app();
    let first = get(&app, "/api/tags").await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.body);
    assert_eq!(
        first.content_type, "application/json; charset=utf-8",
        "tags content-type"
    );
    let v = first.json();
    assert_eq!(sorted_keys(&v), keys_of(&["models"]), "tags のトップキー: {v}");

    let models = v["models"].as_array().expect("models が配列でない");
    assert_eq!(models.len(), 1, "models = {models:?}");
    let m = &models[0];
    assert_eq!(
        sorted_keys(m),
        keys_of(&["name", "model", "modified_at", "size", "digest", "details"]),
        "tags の model キー: {m}"
    );
    assert_eq!(m["name"], MODEL, "{m}");
    assert_eq!(m["model"], MODEL, "{m}");
    assert_eq!(m["size"], 0, "{m}");
    let digest = m["digest"].as_str().expect("digest が文字列でない");
    assert!(is_hex64(digest), "digest が 64 hex でない: {digest:?}");
    let modified_at = m["modified_at"].as_str().expect("modified_at が文字列でない");
    assert!(
        is_rfc3339_secs(modified_at),
        "modified_at が RFC3339 (秒) でない: {modified_at:?}"
    );

    let details = &m["details"];
    assert_eq!(
        sorted_keys(details),
        keys_of(&[
            "parent_model",
            "format",
            "family",
            "families",
            "parameter_size",
            "quantization_level",
        ]),
        "tags の details キー: {details}"
    );
    assert_eq!(details["format"], "gguf", "{details}");
    assert_eq!(details["family"], "denno", "{details}");
    assert_eq!(details["families"], json!(["denno"]), "{details}");
    assert!(details["quantization_level"].is_string(), "{details}");

    // 2 回目: digest とキー集合は安定 (modified_at は時刻なので比較しない)。
    let second = get(&app, "/api/tags").await;
    assert_eq!(second.status, StatusCode::OK, "{}", second.body);
    let v2 = second.json();
    assert_eq!(
        v2["models"][0]["digest"], m["digest"],
        "digest が呼び出し間で変わった"
    );
    assert_eq!(sorted_keys(&v2["models"][0]), sorted_keys(m), "キー集合が変わった");
}

#[tokio::test]
async fn show_schema_is_stable_and_matches_tags_details() {
    let app = app();
    let r = post(&app, "/api/show", &json!({"model": MODEL})).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_eq!(
        r.content_type, "application/json; charset=utf-8",
        "show content-type"
    );
    let v = r.json();
    assert_eq!(
        sorted_keys(&v),
        keys_of(&[
            "license",
            "modelfile",
            "parameters",
            "template",
            "details",
            "model_info",
            "capabilities",
            "modified_at",
        ]),
        "show のキー: {v}"
    );
    assert_eq!(v["license"], "", "{v}");
    assert_eq!(v["parameters"], "", "{v}");
    assert_eq!(v["template"], "", "{v}");
    assert!(
        v["modelfile"].as_str().is_some_and(|s| s.contains(MODEL)),
        "modelfile = {}",
        v["modelfile"]
    );
    assert_eq!(v["capabilities"], json!(["completion"]), "{v}");
    assert!(
        is_rfc3339_secs(v["modified_at"].as_str().unwrap_or("")),
        "modified_at = {}",
        v["modified_at"]
    );

    let info = &v["model_info"];
    assert_eq!(
        sorted_keys(info),
        keys_of(&[
            "general.architecture",
            "general.name",
            "denno.context_length",
            "denno.block_count",
            "denno.kv_slot_count",
            "denno.quantization",
        ]),
        "show の model_info キー: {info}"
    );
    assert_eq!(info["general.architecture"], "denno", "{info}");
    assert_eq!(info["general.name"], MODEL, "{info}");
    assert!(info["denno.context_length"].is_u64(), "{info}");
    assert!(info["denno.block_count"].is_u64(), "{info}");
    assert!(info["denno.kv_slot_count"].is_u64(), "{info}");
    assert!(info["denno.quantization"].is_string(), "{info}");

    // details は /api/tags と同一 (キー集合・値)。
    let tags = get(&app, "/api/tags").await;
    assert_eq!(tags.status, StatusCode::OK, "{}", tags.body);
    let tv = tags.json();
    assert_eq!(
        v["details"], tv["models"][0]["details"],
        "show と tags の details が違う"
    );

    // `name` (旧クライアント) でも同じ本文になる (時刻以外)。
    let by_name = post(&app, "/api/show", &json!({"name": MODEL})).await;
    assert_eq!(by_name.status, StatusCode::OK, "{}", by_name.body);
    let mut nv = by_name.json();
    let mut mv = v.clone();
    nv.as_object_mut().unwrap().remove("modified_at");
    mv.as_object_mut().unwrap().remove("modified_at");
    assert_eq!(nv, mv, "model / name で本文が違う");
}

// ---------------------------------------------------------------------------
// 6. 照会系の 4xx と内部パス非漏洩
// ---------------------------------------------------------------------------

fn assert_no_host_path(body: &str, what: &str) {
    let cwd = std::env::current_dir().unwrap_or_default();
    let cwd = cwd.to_string_lossy().to_string();
    for needle in ["/home/", "/work/", "/root/", "target-dev5", MODEL_DIR_SENTINEL] {
        assert!(
            !body.contains(needle),
            "{what}: 内部パス {needle:?} が漏れている: {body}"
        );
    }
    if !cwd.is_empty() {
        assert!(
            !body.contains(&cwd),
            "{what}: cwd {cwd:?} が漏れている: {body}"
        );
    }
    assert!(
        !body.contains("model_dir"),
        "{what}: model_dir キーが漏れている: {body}"
    );
}

#[tokio::test]
async fn show_missing_and_unknown_model_are_clean_4xx_without_host_paths() {
    let app = app();

    // 未指定 (空ボディ / 空 object / 空白のみ / null) は 400 `model: required`。
    for body in ["", "{}", r#"{"model":""}"#, r#"{"model":"   "}"#, r#"{"name":null}"#] {
        let r = send_raw(&app, "POST", "/api/show", body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert!(
            r.content_type.starts_with("application/json"),
            "body = {body:?}: content-type = {}",
            r.content_type
        );
        let msg = r.error_message();
        assert!(
            msg.contains("model") && msg.contains("required"),
            "body = {body:?}: {msg}"
        );
        assert_no_host_path(&r.body, &format!("show 400 body={body:?}"));
    }

    // 未知モデルは 404。Ollama の pull 誘導文言で、内部パスは出さない。
    for body in [
        json!({"model": "no-such-model"}),
        json!({"name": "no-such-model"}),
        json!({"model": "no-such-model:latest"}),
        json!({"model": "../../etc/passwd"}),
        json!({"model": "denno-test:other"}),
    ] {
        let r = post(&app, "/api/show", &body).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "body = {body}: {}", r.body);
        assert!(
            r.content_type.starts_with("application/json"),
            "body = {body}: content-type = {}",
            r.content_type
        );
        let msg = r.error_message();
        assert!(msg.contains("not found"), "body = {body}: {msg}");
        assert!(
            msg.contains("try pulling it first"),
            "body = {body}: {msg}"
        );
        assert_no_host_path(&r.body, &format!("show 404 body={body}"));
    }

    // 既知モデルは 200 で、同じく内部パスを出さない。
    let ok = post(&app, "/api/show", &json!({"model": MODEL})).await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.body);
    assert_no_host_path(&ok.body, "show 200");

    let tags = get(&app, "/api/tags").await;
    assert_eq!(tags.status, StatusCode::OK, "{}", tags.body);
    assert_no_host_path(&tags.body, "tags 200");
}

// ---------------------------------------------------------------------------
// 7. 境界入力の掃引: 5xx / panic を作らない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn edge_body_sweep_never_returns_5xx() {
    let app = app();

    let chat_bodies = [
        "",
        "null",
        "[]",
        "{}",
        r#"{"messages":null}"#,
        r#"{"messages":[]}"#,
        r#"{"messages":[{}]}"#,
        r#"{"messages":[{"role":1,"content":"x"}]}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"model":123}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"stream":"true"}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"options":[]}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"options":null}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"options":{"temperature":null}}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"options":{"temperature":"hot"}}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"options":{"stop":[1]}}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"options":{"num_predict":1.5}}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"options":{"num_predict":9223372036854775808}}"#,
        r#"{"messages":[{"role":"user","content":"x"}],"keep_alive":{"a":[1,{"b":null}]}}"#,
        r#"{"messages":[{"role":"user","content":null}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"format":"json"}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"format":{"type":"object"}}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"think":"high"}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":"nope"}"#,
    ];
    let generate_bodies = [
        "",
        "null",
        "[]",
        "{}",
        r#"{"prompt":null}"#,
        r#"{"prompt":""}"#,
        r#"{"prompt":"hi","model":123}"#,
        r#"{"prompt":"hi","raw":"true"}"#,
        r#"{"prompt":"hi","options":{"temperature":-1,"num_predict":-1}}"#,
        r#"{"prompt":"hi","options":{"stop":{}}}"#,
        r#"{"prompt":"hi","keep_alive":"bogus"}"#,
        r#"{"prompt":"hi","system":""}"#,
    ];
    let show_bodies = [
        "",
        "null",
        "[]",
        "{}",
        r#"{"model":42}"#,
        r#"{"model":"nope"}"#,
        r#"{"model":""}"#,
        r#"{"model":"denno-test","verbose":true,"options":{"num_ctx":2048}}"#,
        r#"{"model":"denno-test","model":"denno-test"}"#,
    ];

    for (uri, bodies) in [
        ("/api/chat", &chat_bodies[..]),
        ("/api/generate", &generate_bodies[..]),
        ("/api/show", &show_bodies[..]),
    ] {
        for body in bodies {
            let r = send_raw(&app, "POST", uri, body).await;
            assert!(
                !r.status.is_server_error(),
                "{uri} body={body:?} が {}: {}",
                r.status,
                r.body
            );
            assert!(
                r.content_type.starts_with("application/json")
                    || r.content_type.starts_with("application/x-ndjson"),
                "{uri} body={body:?}: content-type = {}",
                r.content_type
            );
            assert!(
                !r.body.contains("panicked") && !r.body.contains("RUST_BACKTRACE"),
                "{uri} body={body:?}: panic 痕跡: {}",
                r.body
            );
        }
    }
}
