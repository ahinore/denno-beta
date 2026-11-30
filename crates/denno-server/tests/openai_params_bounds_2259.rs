//! task 2259: OpenAI `/v1/chat/completions` / `/v1/completions` の
//! 数値境界・NaN/Inf・追加フィールドのテスト。
//!
//! `openai_params_edge_1534.rs` (受理側の意味論) と
//! `openai_params_edge_1164.rs` (f32 / i64 の端) を補完し、ここでは
//! 「JSON 数値として何が届き、どの param 名で 400 になるか」を固定する:
//!
//! - `NaN` / `Infinity` / `-Infinity` は JSON の数値リテラルではないため、
//!   パラメータの種類を問わず body パース段階の 400 (`error.param = null`)
//! - `1e400` (f64 桁溢れ) も同じく body パース段階の 400。`1e39` のように
//!   f64 では有限で f32 で inf になる値は `temperature` / `top_p` の
//!   検証で param 付き 400
//! - `max_tokens` / `max_completion_tokens` / `n` は i64 を超えると
//!   body パース段階の 400 (`param = null`)。`seed` だけは deserializer が
//!   フィールド名を返すので `param = "seed"` (chat / completions 共通。
//!   task 3016 で旧 Completions も `seed` を受理するようになった)
//! - f32 丸め後の境界: `temperature` は 2.0 の 1/2 ulp 未満の超過を受理、
//!   `top_p` は 1.0 の 1/2 ulp 未満の超過を受理する
//! - `max_tokens: 0` は受理され生成 0 トークン、`-0` は浮動小数として
//!   i64 で受けない (400, param は null)。`i64::MAX` は clamp され 400 に
//!   ならない
//! - 省略可能フィールドの `null` はすべて「未指定」として受理され、
//!   キー自体が無い要求と同じ本文・usage・finish_reason になる
//! - `presence_penalty` / `frequency_penalty` は未実装のため、数値の
//!   範囲 (仕様は -2.0..=2.0) も巨大値も型違いも受理して無視する。
//!   未知フィールドは skip されるので `1e400` でも 200 (数値化されない)
//! - 検証順は `n` → `max_tokens` / `max_completion_tokens` →
//!   `temperature` → `top_p` で固定され、chat / completions で同一の
//!   param と message を返す。追加フィールドの有無で結果は変わらない
//!
//! ダミーモデルは greedy で `t5 t6 t7 t8 t9 t10 t11` を生成する
//! (語彙 16、EOS = 12)。受理側の本文を固定するテストは temperature 0 を
//! 使い、`max_tokens` で生成長を決める。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const CMPL: &str = "/v1/completions";

/// greedy 時の全文 (EOS の直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";
/// `/v1/completions` は chat template を通さないので 1 トークンずれる。
const GREEDY_CMPL: &str = "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11";

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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
    denno_server::router(state)
}

struct Resp {
    status: StatusCode,
    content_type: Option<String>,
    raw: String,
    json: Value,
}

async fn send(app: &Router, uri: &str, body: String) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8_lossy(&bytes).to_string();
    let json = serde_json::from_str(&raw).unwrap_or(Value::Null);
    Resp {
        status,
        content_type,
        raw,
        json,
    }
}

/// `extra` は JSON のフィールド断片 (`"temperature":NaN` 等)。
/// 数値の表記を保ちたいので Value を経由せず文字列で組む。
fn chat_raw(extra: &str) -> String {
    format!(
        "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"t0\"}}],{extra}}}"
    )
}

fn cmpl_raw(extra: &str) -> String {
    format!("{{\"model\":\"denno-test\",\"prompt\":\"t0\",{extra}}}")
}

async fn post_both_raw(app: &Router, extra: &str) -> [Resp; 2] {
    [
        send(app, CHAT, chat_raw(extra)).await,
        send(app, CMPL, cmpl_raw(extra)).await,
    ]
}

fn chat_body(extra: Value) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
    });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

fn cmpl_body(extra: Value) -> Value {
    let mut b = json!({"model": "denno-test", "prompt": "t0"});
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

fn chat_text(v: &Value) -> &str {
    v["choices"][0]["message"]["content"].as_str().unwrap_or("")
}

fn cmpl_text(v: &Value) -> &str {
    v["choices"][0]["text"].as_str().unwrap_or("")
}

fn finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"].as_str().unwrap_or("")
}

/// 400 本文が「整った」OpenAI 形式であることを固定する:
/// top-level は `error` だけ、error は message/type/param/code の 4 つだけ、
/// code は null、content-type は application/json、内部情報を漏らさない。
fn assert_clean_400(r: &Resp, ctx: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{ctx}: {}", r.raw);
    let ct = r.content_type.clone().unwrap_or_default();
    assert!(
        ct.starts_with("application/json"),
        "{ctx}: content-type {ct:?} は JSON でない"
    );
    let top = r
        .json
        .as_object()
        .unwrap_or_else(|| panic!("{ctx}: JSON でない: {}", r.raw));
    assert_eq!(top.len(), 1, "{ctx}: top-level に余計なキー: {}", r.raw);
    let err = top
        .get("error")
        .and_then(|e| e.as_object())
        .unwrap_or_else(|| panic!("{ctx}: error が object でない: {}", r.raw));
    let mut keys: Vec<&str> = err.keys().map(|k| k.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "{ctx}: error のキー集合: {}",
        r.raw
    );
    assert!(
        err["code"].is_null(),
        "{ctx}: code は null のはず: {}",
        r.raw
    );
    assert_eq!(err["type"], "invalid_request_error", "{ctx}: {}", r.raw);
    let msg = err["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "{ctx}: message が空: {}", r.raw);
    for leak in ["panicked", "src/", "openai.rs", "unwrap"] {
        assert!(
            !msg.contains(leak),
            "{ctx}: message が内部情報を漏らす ({leak}): {msg}"
        );
    }
}

/// `param = None` は「param が JSON null」(body パース失敗など) を意味する。
fn assert_invalid(r: &Resp, param: Option<&str>, ctx: &str) {
    assert_clean_400(r, ctx);
    match param {
        Some(p) => assert_eq!(r.json["error"]["param"], p, "{ctx}: {}", r.raw),
        None => assert!(r.json["error"]["param"].is_null(), "{ctx}: {}", r.raw),
    }
}

fn assert_ok(r: &Resp, ctx: &str) {
    assert_eq!(r.status, StatusCode::OK, "{ctx}: {}", r.raw);
}

fn completion_tokens(v: &Value) -> u64 {
    v["usage"]["completion_tokens"].as_u64().unwrap_or(u64::MAX)
}

fn message(r: &Resp) -> &str {
    r.json["error"]["message"].as_str().unwrap_or_default()
}

// ---------------------------------------------------------------------------
// NaN / Infinity / 桁溢れ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn nan_and_infinity_literals_are_parse_errors_for_every_parameter() {
    let app = app();
    // JSON の数値リテラルは NaN / Infinity / -Infinity を許さない。
    // 既知・未知フィールドを問わず body パース段階で 400 になる。
    let params = [
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "future_budget",
    ];
    for field in params {
        for lit in ["NaN", "Infinity", "-Infinity"] {
            let extra = format!("\"max_tokens\":4,\"{field}\":{lit}");
            let [c, p] = post_both_raw(&app, &extra).await;
            for (r, ctx) in [
                (&c, format!("chat {field}={lit}")),
                (&p, format!("completions {field}={lit}")),
            ] {
                assert_invalid(r, None, &ctx);
                assert!(
                    message(r).starts_with("invalid request body:"),
                    "{ctx}: message: {}",
                    message(r)
                );
            }
        }
    }
}

#[tokio::test]
async fn f64_overflow_is_a_parse_error_but_f32_overflow_is_param_specific() {
    let app = app();
    // 1e400 は f64 でも表現できず、既知の数値フィールドでは body ごと 400
    // (param は分からない)。
    for field in [
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "n",
    ] {
        let extra = format!("\"max_tokens\":4,\"{field}\":1e400");
        let [c, p] = post_both_raw(&app, &extra).await;
        for (r, ctx) in [
            (&c, format!("chat {field}=1e400")),
            (&p, format!("completions {field}=1e400")),
        ] {
            assert_invalid(r, None, &ctx);
        }
    }

    // seed は chat / completions の両 DTO にあり、deserializer が数値化するので
    // 400。1e400 は数値として解釈できないため body パース段階のエラーで param は
    // 分からない (task 3016 で completions も同じ挙動になった)。
    let [c, p] = post_both_raw(&app, "\"max_tokens\":4,\"seed\":1e400").await;
    assert_invalid(&c, None, "chat seed=1e400");
    assert_invalid(&p, None, "completions seed=1e400");

    // 未知フィールドは数値化されないので、1e400 でも 200。
    for field in ["presence_penalty", "frequency_penalty", "future_budget"] {
        let extra = format!("\"max_tokens\":4,\"{field}\":1e400");
        let [c, p] = post_both_raw(&app, &extra).await;
        assert_ok(&c, &format!("chat {field}=1e400 (未知フィールド)"));
        assert_ok(&p, &format!("completions {field}=1e400 (未知フィールド)"));
    }

    // f64 では有限、f32 で inf になる値は f32 フィールドの検証で param 付き 400。
    for field in ["temperature", "top_p"] {
        let extra = format!("\"max_tokens\":4,\"{field}\":1e39");
        let [c, p] = post_both_raw(&app, &extra).await;
        for (r, ctx) in [
            (&c, format!("chat {field}=1e39")),
            (&p, format!("completions {field}=1e39")),
        ] {
            assert_invalid(r, Some(field), &ctx);
            assert!(
                message(r).contains("finite"),
                "{ctx}: message: {}",
                message(r)
            );
        }
    }
}

#[tokio::test]
async fn integers_beyond_i64_are_rejected_with_the_right_param_scope() {
    let app = app();
    // i64 の型で受けるフィールドは body パース段階で 400。task 3296 で
    // max_tokens / max_completion_tokens は param を付ける deserializer を
    // 通るようになった (n は従来どおり param = null)。
    for field in ["max_tokens", "max_completion_tokens", "n"] {
        // 対象フィールドを重複させないよう、base は temperature にする。
        let extra = format!("\"temperature\":0,\"{field}\":9223372036854775808");
        let [c, p] = post_both_raw(&app, &extra).await;
        let want_param = if field == "n" { None } else { Some(field) };
        for (r, ctx) in [
            (&c, format!("chat {field}=2^63")),
            (&p, format!("completions {field}=2^63")),
        ] {
            assert_invalid(r, want_param, &ctx);
        }
    }

    // seed は deserializer がフィールド名を返すので param = "seed"
    // (task 3016 で completions も chat と同じ param スコープ)。
    for lit in ["9223372036854775808", "-9223372036854775809"] {
        let extra = format!("\"max_tokens\":4,\"seed\":{lit}");
        let [c, p] = post_both_raw(&app, &extra).await;
        assert_invalid(&c, Some("seed"), &format!("chat seed={lit}"));
        assert_invalid(&p, Some("seed"), &format!("completions seed={lit}"));
    }
}

// ---------------------------------------------------------------------------
// f32 丸め後の境界
// ---------------------------------------------------------------------------

#[tokio::test]
async fn temperature_boundary_is_checked_after_f32_rounding() {
    let app = app();
    // 2.0 ちょうど、および 2.0 の 1/2 ulp 未満の超過は f32 で 2.0 に丸まる。
    for raw in ["2", "2.0", "2.0000001"] {
        let extra = format!("\"max_tokens\":4,\"temperature\":{raw}");
        let [c, p] = post_both_raw(&app, &extra).await;
        assert_ok(&c, &format!("chat temperature={raw}"));
        assert_ok(&p, &format!("completions temperature={raw}"));
    }
    // 次の f32 値 (2.0000002384...) へ丸まる超過は 400。
    for raw in ["2.0000002", "2.000001"] {
        let extra = format!("\"max_tokens\":4,\"temperature\":{raw}");
        let [c, p] = post_both_raw(&app, &extra).await;
        for (r, ctx) in [
            (&c, format!("chat temperature={raw}")),
            (&p, format!("completions temperature={raw}")),
        ] {
            assert_invalid(r, Some("temperature"), &ctx);
        }
    }
    // -0.0 は 0 として受理、負の最小 denormal は負なので 400。
    let [c, p] = post_both_raw(&app, "\"max_tokens\":4,\"temperature\":-0.0").await;
    assert_ok(&c, "chat temperature=-0.0");
    assert_ok(&p, "completions temperature=-0.0");
    let [c, p] = post_both_raw(&app, "\"max_tokens\":4,\"temperature\":-1e-45").await;
    assert_invalid(&c, Some("temperature"), "chat temperature=-1e-45");
    assert_invalid(&p, Some("temperature"), "completions temperature=-1e-45");
}

#[tokio::test]
async fn top_p_boundary_is_checked_after_f32_rounding() {
    let app = app();
    // 1.0 ちょうど、および 1.0 の 1/2 ulp 未満の超過は f32 で 1.0 に丸まる。
    for raw in ["1", "1.0", "1.00000001"] {
        let extra = format!("\"max_tokens\":4,\"temperature\":0,\"top_p\":{raw}");
        let [c, p] = post_both_raw(&app, &extra).await;
        assert_ok(&c, &format!("chat top_p={raw}"));
        assert_ok(&p, &format!("completions top_p={raw}"));
        assert_eq!(completion_tokens(&c.json), 4, "chat top_p={raw}: {}", c.raw);
    }
    // 次の f32 値 (1.0000001192...) へ丸まる超過は 400。
    for raw in ["1.0000001", "1.0000005"] {
        let extra = format!("\"max_tokens\":4,\"top_p\":{raw}");
        let [c, p] = post_both_raw(&app, &extra).await;
        for (r, ctx) in [
            (&c, format!("chat top_p={raw}")),
            (&p, format!("completions top_p={raw}")),
        ] {
            assert_invalid(r, Some("top_p"), &ctx);
        }
    }
    // 正の最小 denormal は (0, 1] なので受理。
    let [c, p] = post_both_raw(&app, "\"max_tokens\":4,\"temperature\":0,\"top_p\":1e-45").await;
    assert_ok(&c, "chat top_p=1e-45");
    assert_ok(&p, "completions top_p=1e-45");
}

// ---------------------------------------------------------------------------
// max_tokens / max_completion_tokens の整数端
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_max_tokens_produces_no_tokens_and_negative_zero_is_a_type_error() {
    let app = app();
    let [c, p] = post_both_raw(&app, "\"max_tokens\":0,\"temperature\":0").await;
    for (r, ctx) in [(&c, "chat max_tokens=0"), (&p, "completions max_tokens=0")] {
        assert_ok(r, ctx);
        assert_eq!(completion_tokens(&r.json), 0, "{ctx}: {}", r.raw);
        assert_eq!(finish(&r.json), "length", "{ctx}: {}", r.raw);
    }

    // JSON の `-0` は serde_json では浮動小数 (-0.0) として扱われ、i64 では
    // 受けない (task 3296 で param = "max_tokens")。
    let [c, p] = post_both_raw(&app, "\"max_tokens\":-0,\"temperature\":0").await;
    assert_invalid(&c, Some("max_tokens"), "chat max_tokens=-0");
    assert_invalid(&p, Some("max_tokens"), "completions max_tokens=-0");

    let [c, p] = post_both_raw(&app, "\"max_completion_tokens\":0,\"temperature\":0").await;
    for (r, ctx) in [
        (&c, "chat max_completion_tokens=0"),
        (&p, "completions max_completion_tokens=0"),
    ] {
        assert_ok(r, ctx);
        assert_eq!(completion_tokens(&r.json), 0, "{ctx}: {}", r.raw);
    }
}

#[tokio::test]
async fn giant_finite_max_tokens_is_clamped_and_still_stops_at_eos() {
    let app = app();
    let extra = format!("\"max_tokens\":{},\"temperature\":0", i64::MAX);
    let [c, p] = post_both_raw(&app, &extra).await;
    assert_ok(&c, "chat max_tokens=i64::MAX");
    assert_eq!(chat_text(&c.json), GREEDY, "{}", c.raw);
    assert_eq!(finish(&c.json), "stop", "{}", c.raw);
    assert_ok(&p, "completions max_tokens=i64::MAX");
    assert_eq!(cmpl_text(&p.json), GREEDY_CMPL, "{}", p.raw);
    assert_eq!(finish(&p.json), "stop", "{}", p.raw);

    // 非整数・文字列は i64 で受けられないので body パース段階の 400。
    // task 3296 で max_tokens / max_completion_tokens は param 付きになる。
    for (frag, param) in [
        ("\"max_tokens\":1.5", "max_tokens"),
        ("\"max_tokens\":\"4\"", "max_tokens"),
        ("\"max_completion_tokens\":1.5", "max_completion_tokens"),
    ] {
        let extra = format!("\"temperature\":0,{frag}");
        let [c, p] = post_both_raw(&app, &extra).await;
        for (r, ctx) in [
            (&c, format!("chat {frag}")),
            (&p, format!("completions {frag}")),
        ] {
            assert_invalid(r, Some(param), &ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// n / seed の整数端
// ---------------------------------------------------------------------------

#[tokio::test]
async fn n_accepts_only_one_across_its_integer_range() {
    let app = app();
    let [c, p] = post_both_raw(&app, "\"max_tokens\":4,\"temperature\":0,\"n\":1").await;
    assert_ok(&c, "chat n=1");
    assert_ok(&p, "completions n=1");

    for v in [0i64, 2, -1, i64::MIN, i64::MAX] {
        let extra = format!("\"max_tokens\":4,\"temperature\":0,\"n\":{v}");
        let [c, p] = post_both_raw(&app, &extra).await;
        for (r, ctx) in [
            (&c, format!("chat n={v}")),
            (&p, format!("completions n={v}")),
        ] {
            assert_invalid(r, Some("n"), &ctx);
            assert!(
                message(r).contains("only n=1"),
                "{ctx}: message: {}",
                message(r)
            );
        }
    }

    // 1.0 は整数型では受けない (body パース段階、param は null)。
    let [c, p] = post_both_raw(&app, "\"max_tokens\":4,\"temperature\":0,\"n\":1.0").await;
    assert_invalid(&c, None, "chat n=1.0");
    assert_invalid(&p, None, "completions n=1.0");
}

#[tokio::test]
async fn seed_covers_the_full_i64_range_on_chat() {
    let app = app();
    for seed in [i64::MIN, -1, 0, 1, i64::MAX] {
        let extra = format!("\"max_tokens\":4,\"temperature\":0,\"seed\":{seed}");
        let c = send(&app, CHAT, chat_raw(&extra)).await;
        assert_ok(&c, &format!("chat seed={seed}"));
        assert_eq!(completion_tokens(&c.json), 4, "seed={seed}: {}", c.raw);
    }

    // 型違いは chat と同じく param = "seed" の 400 (task 3016 で completions の
    // DTO にも `de_opt_seed` が付いた)。null / 未指定は従来どおり 200。
    for frag in [
        "\"seed\":\"42\"",
        "\"seed\":1.5",
        "\"seed\":true",
        "\"seed\":[42]",
    ] {
        let extra = format!("\"max_tokens\":4,\"temperature\":0,{frag}");
        let p = send(&app, CMPL, cmpl_raw(&extra)).await;
        assert_invalid(&p, Some("seed"), &format!("completions {frag}"));
    }
}

// ---------------------------------------------------------------------------
// null は「未指定」
// ---------------------------------------------------------------------------

#[tokio::test]
async fn null_optional_fields_mean_unspecified_on_chat() {
    let app = app();
    let base = send(
        &app,
        CHAT,
        chat_body(json!({"temperature": 0.0})).to_string(),
    )
    .await;
    assert_ok(&base, "chat baseline");
    assert_eq!(chat_text(&base.json), GREEDY, "{}", base.raw);

    let nulls = json!({
        "temperature": 0.0,
        "top_p": Value::Null,
        "max_tokens": Value::Null,
        "max_completion_tokens": Value::Null,
        "n": Value::Null,
        "stop": Value::Null,
        "stream": Value::Null,
        "stream_options": Value::Null,
        "tools": Value::Null,
        "tool_choice": Value::Null,
        "response_format": Value::Null,
        "logprobs": Value::Null,
        "top_logprobs": Value::Null,
        "seed": Value::Null,
        "presence_penalty": Value::Null,
        "frequency_penalty": Value::Null,
        "user": Value::Null,
        "future_budget": Value::Null,
    });
    let r = send(&app, CHAT, chat_body(nulls).to_string()).await;
    assert_ok(&r, "chat all-null");
    assert_eq!(chat_text(&r.json), chat_text(&base.json), "{}", r.raw);
    assert_eq!(finish(&r.json), finish(&base.json), "{}", r.raw);
    assert_eq!(r.json["usage"], base.json["usage"], "{}", r.raw);
}

#[tokio::test]
async fn null_optional_fields_mean_unspecified_on_completions() {
    let app = app();
    let base = send(
        &app,
        CMPL,
        cmpl_body(json!({"temperature": 0.0})).to_string(),
    )
    .await;
    assert_ok(&base, "completions baseline");
    assert_eq!(cmpl_text(&base.json), GREEDY_CMPL, "{}", base.raw);

    let nulls = json!({
        "temperature": 0.0,
        "top_p": Value::Null,
        "max_tokens": Value::Null,
        "max_completion_tokens": Value::Null,
        "n": Value::Null,
        "stop": Value::Null,
        "stream": Value::Null,
        "stream_options": Value::Null,
        "echo": Value::Null,
        "presence_penalty": Value::Null,
        "frequency_penalty": Value::Null,
        "future_budget": Value::Null,
    });
    let r = send(&app, CMPL, cmpl_body(nulls).to_string()).await;
    assert_ok(&r, "completions all-null");
    assert_eq!(cmpl_text(&r.json), cmpl_text(&base.json), "{}", r.raw);
    assert_eq!(finish(&r.json), finish(&base.json), "{}", r.raw);
    assert_eq!(r.json["usage"], base.json["usage"], "{}", r.raw);
}

// ---------------------------------------------------------------------------
// presence_penalty / frequency_penalty (未実装 = 受理して無視)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn penalty_numeric_extremes_are_accepted_and_ignored() {
    let app = app();
    let chat_base = send(
        &app,
        CHAT,
        chat_body(json!({"temperature": 0.0, "max_tokens": 4})).to_string(),
    )
    .await;
    assert_ok(&chat_base, "chat baseline");
    let cmpl_base = send(
        &app,
        CMPL,
        cmpl_body(json!({"temperature": 0.0, "max_tokens": 4})).to_string(),
    )
    .await;
    assert_ok(&cmpl_base, "completions baseline");

    // 仕様の範囲外 (-3 / 3) も、f64 の巨大値も、型違いも受理して無視する。
    let values = [
        json!(-2.0),
        json!(2.0),
        json!(-3.0),
        json!(3.0),
        json!(1e308),
        json!(-1e308),
        json!(1e39),
        json!(0),
        json!("high"),
        json!(true),
        json!(null),
    ];
    for field in ["presence_penalty", "frequency_penalty"] {
        for v in values.clone() {
            let mut extra = json!({"temperature": 0.0, "max_tokens": 4});
            extra[field] = v.clone();
            let c = send(&app, CHAT, chat_body(extra.clone()).to_string()).await;
            assert_ok(&c, &format!("chat {field}={v}"));
            assert_eq!(
                chat_text(&c.json),
                chat_text(&chat_base.json),
                "chat {field}={v}: {}",
                c.raw
            );
            assert_eq!(c.json["usage"], chat_base.json["usage"], "{field}={v}");

            let p = send(&app, CMPL, cmpl_body(extra).to_string()).await;
            assert_ok(&p, &format!("completions {field}={v}"));
            assert_eq!(
                cmpl_text(&p.json),
                cmpl_text(&cmpl_base.json),
                "completions {field}={v}: {}",
                p.raw
            );
        }
    }

    // 未知の将来フィールドも数値の大きさに依らず無視される。
    for v in [
        json!(1e308),
        json!(-1e308),
        json!(null),
        json!({"a": [1, 2]}),
    ] {
        let extra = json!({"temperature": 0.0, "max_tokens": 4, "future_budget": v});
        let c = send(&app, CHAT, chat_body(extra).to_string()).await;
        assert_ok(&c, &format!("chat future_budget={v}"));
        assert_eq!(chat_text(&c.json), chat_text(&chat_base.json), "{}", c.raw);
    }
}

// ---------------------------------------------------------------------------
// 検証順と 2 経路の一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn validation_order_is_fixed_and_identical_across_endpoints() {
    let app = app();
    // 実装の順序: n -> max_tokens/max_completion_tokens -> temperature -> top_p
    let cases = [
        (json!({"n": 2, "max_tokens": -1}), "n"),
        (json!({"max_tokens": -1, "temperature": 3.0}), "max_tokens"),
        (json!({"temperature": 3.0, "top_p": 0.0}), "temperature"),
        (json!({"top_p": 2.0, "n": 0}), "n"),
        (json!({"top_p": 2.0}), "top_p"),
        (
            json!({"n": 0, "max_tokens": -1, "temperature": 3.0, "top_p": 0.0}),
            "n",
        ),
    ];
    for (extra, expected) in cases {
        let c = send(&app, CHAT, chat_body(extra.clone()).to_string()).await;
        let p = send(&app, CMPL, cmpl_body(extra.clone()).to_string()).await;
        assert_invalid(&c, Some(expected), &format!("chat {extra}"));
        assert_invalid(&p, Some(expected), &format!("completions {extra}"));
        assert_eq!(
            message(&c),
            message(&p),
            "chat / completions で message が違う: {extra}"
        );
    }
}

#[tokio::test]
async fn extra_fields_do_not_change_validation_outcome() {
    let app = app();
    let invalid = [
        (json!({"temperature": 3.0}), "temperature"),
        (json!({"top_p": 2.0}), "top_p"),
        (json!({"n": 2}), "n"),
        (json!({"max_tokens": -1}), "max_tokens"),
        (
            json!({"max_completion_tokens": -1}),
            "max_completion_tokens",
        ),
    ];
    let extras = json!({
        "presence_penalty": 99.0,
        "frequency_penalty": -99.0,
        "future_budget": 1e308,
        "user": "u",
    });

    for (bad, expected) in invalid {
        let c_plain = send(&app, CHAT, chat_body(bad.clone()).to_string()).await;
        let p_plain = send(&app, CMPL, cmpl_body(bad.clone()).to_string()).await;

        let mut with = bad.clone();
        for (k, v) in extras.as_object().unwrap() {
            with[k] = v.clone();
        }
        let c_extra = send(&app, CHAT, chat_body(with.clone()).to_string()).await;
        let p_extra = send(&app, CMPL, cmpl_body(with).to_string()).await;

        for (plain, extra, ctx) in [
            (&c_plain, &c_extra, format!("chat {bad}")),
            (&p_plain, &p_extra, format!("completions {bad}")),
        ] {
            assert_invalid(plain, Some(expected), &ctx);
            assert_invalid(extra, Some(expected), &format!("{ctx} + extras"));
            assert_eq!(plain.status, extra.status, "{ctx}");
            assert_eq!(message(plain), message(extra), "{ctx} + extras");
        }
    }
}
