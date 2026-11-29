//! task 3071: サンプリングパラメータ境界の **クロス API パリティ** 監査。
//!
//! OpenAI (`/v1/chat/completions` / `/v1/completions`)、Anthropic
//! (`/v1/messages`)、Ollama (`/api/chat` / `/api/generate`) の 3 経路に、
//! 同じ論理パラメータの同じ境界値を投げ、受理 / 拒否 (400) と (受理時の)
//! 生成結果が経路ごとにどう違うかを 1 つの表として固定する。
//!
//! 個別経路の意味論は既存テストが持つ (重複を作らない):
//! - OpenAI の param 付き 400 と丸め境界: `openai_params_bounds_2259.rs`
//! - OpenAI の受理側の端: `openai_params_edge_1164.rs`
//! - Anthropic の範囲未検証の意味論: `anthropic_temp_topp_edge_2449.rs`
//! - Ollama options の境界: `ollama_options_edges_2694.rs`
//!
//! 本ファイルの角度は **同じ入力に対する 3 経路の判定差** だけ。実装の現状
//! (src) を契約として固定する。差分は意図的なもの (docs/api.md:
//! Anthropic は範囲外を素通し、Ollama は温度<=0=greedy 等) と、意図が疑わしい
//! もの (Anthropic の f32 溢れ温度が 0 トークン生成になる) を含む。後者は
//! `anthropic_temp_topp_edge_2449.rs` が現状挙動として固定済みなので、ここでも
//! 「現状こうなる」を記録するに留める (src は変えない)。
//!
//! 生成 fixture は `DummyModel` (greedy, 語彙 16, EOS = 12)。決定論を得るため
//! 受理側の比較は全経路 `temperature: 0` で行う。greedy の Anthropic 出力は
//! `t5 t6 t7 t8 t9 t10 t11` (EOS 直前まで。output_tokens は EOS 込みで 8)。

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

const OA_CHAT: &str = "/v1/chat/completions";
const OA_CMPL: &str = "/v1/completions";
const ANTH: &str = "/v1/messages";
const OL_CHAT: &str = "/api/chat";
const OL_GEN: &str = "/api/generate";

/// greedy 時の本文 (EOS 直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";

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
    text: String,
    json: Value,
}

async fn send(app: &Router, uri: &str, body: &str) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let json = serde_json::from_str(&text).unwrap_or(Value::Null);
    Resp { status, text, json }
}

// ---------- ボディ組み立て (極端な数値トークンを生のまま注入する) ----------

/// `extra` は先頭に `,` を含む JSON 断片 (`,"temperature":1e39` 等)。
fn b_oa_chat(extra: &str) -> String {
    format!(
        "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"t0\"}}]{extra}}}"
    )
}

fn b_oa_cmpl(extra: &str) -> String {
    format!("{{\"model\":\"denno-test\",\"prompt\":\"t0\"{extra}}}")
}

fn b_anth(max_tokens: &str, extra: &str) -> String {
    format!(
        "{{\"model\":\"denno-test\",\"max_tokens\":{max_tokens},\
         \"messages\":[{{\"role\":\"user\",\"content\":\"t0\"}}]{extra}}}"
    )
}

fn b_ol_chat(opts: &str) -> String {
    format!(
        "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"t0\"}}],\
         \"stream\":false,\"options\":{{{opts}}}}}"
    )
}

fn b_ol_gen(opts: &str) -> String {
    format!(
        "{{\"model\":\"denno-test\",\"prompt\":\"t0\",\"stream\":false,\"options\":{{{opts}}}}}"
    )
}

// ---------- 生成テキストの取り出し ----------

fn oa_text(v: &Value) -> String {
    v["choices"][0]["message"]["content"]
        .as_str()
        .or_else(|| v["choices"][0]["text"].as_str())
        .unwrap_or("")
        .to_string()
}

fn anth_text(v: &Value) -> String {
    let mut out = String::new();
    if let Some(blocks) = v["content"].as_array() {
        for b in blocks {
            if b["type"] == "text" {
                out.push_str(b["text"].as_str().unwrap_or(""));
            }
        }
    }
    out
}

fn ol_text(v: &Value) -> String {
    v["message"]["content"]
        .as_str()
        .or_else(|| v["response"].as_str())
        .unwrap_or("")
        .to_string()
}

// ---------- アサーション ----------

fn assert_ok(r: &Resp, ctx: &str) {
    assert_eq!(r.status, StatusCode::OK, "{ctx}: {}", r.text);
}

/// OpenAI の 400 封筒 (`error.param` を固定)。`param=None` は parse 段階の 400。
fn assert_oa_400(r: &Resp, param: Option<&str>, ctx: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{ctx}: {}", r.text);
    let p = &r.json["error"]["param"];
    match param {
        Some(x) => assert_eq!(p, &json!(x), "{ctx}: error.param: {}", r.text),
        None => assert!(p.is_null(), "{ctx}: param は null のはず: {}", r.text),
    }
}

fn assert_anth_400(r: &Resp, ctx: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{ctx}: {}", r.text);
    assert_eq!(
        r.json["error"]["type"], "invalid_request_error",
        "{ctx}: {}",
        r.text
    );
}

fn assert_ol_400(r: &Resp, ctx: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{ctx}: {}", r.text);
    assert!(
        r.json["error"].is_string(),
        "{ctx}: Ollama の error は文字列のはず: {}",
        r.text
    );
}

/// 受理された値が生成結果を変えないこと (未知フィールド / 無視される param)。
async fn assert_unchanged(app: &Router, uri: &str, body: &str, baseline: &str, ctx: &str) {
    let r = send(app, uri, body).await;
    assert_ok(&r, ctx);
    let got = match uri {
        OA_CHAT | OA_CMPL => oa_text(&r.json),
        ANTH => anth_text(&r.json),
        _ => ol_text(&r.json),
    };
    assert_eq!(got, baseline, "{ctx}: 生成本文が変わった: {}", r.text);
}

// ===========================================================================
// temperature: 非有限 (f32 溢れ) の扱いが 3 経路で割れる
// ===========================================================================

#[tokio::test]
async fn temperature_f32_overflow_diverges() {
    let app = app();
    for tok in ["1e39", "-1e39"] {
        // OpenAI: f32 で inf → 非有限で 400 (param 付き)
        let r = send(&app, OA_CHAT, &b_oa_chat(&format!(",\"temperature\":{tok}"))).await;
        assert_oa_400(&r, Some("temperature"), &format!("oa chat temperature={tok}"));
        let r = send(&app, OA_CMPL, &b_oa_cmpl(&format!(",\"temperature\":{tok}"))).await;
        assert_oa_400(&r, Some("temperature"), &format!("oa cmpl temperature={tok}"));

        // Ollama: 有限性だけ検証 → 400
        let r = send(&app, OL_CHAT, &b_ol_chat(&format!("\"temperature\":{tok}"))).await;
        assert_ol_400(&r, &format!("ol chat temperature={tok}"));
        let r = send(&app, OL_GEN, &b_ol_gen(&format!("\"temperature\":{tok}"))).await;
        assert_ol_400(&r, &format!("ol gen temperature={tok}"));

        // Anthropic: 範囲・有限性とも未検証 → 200 で受理 (意図的な素通し)
        let r = send(&app, ANTH, &b_anth("8", &format!(",\"temperature\":{tok}"))).await;
        assert_ok(&r, &format!("anth temperature={tok}"));
    }

    // 1e39 = +inf 温度は Anthropic では受理され、max_tokens まで生成する
    // (openai / ollama は同じ入力で 400)。温度が inf だと softmax が壊れ、
    // 本文は EOS に到達しない乱択トークン列になる (決定論が崩れる)。
    // ここでは「拒否されず 200 で通る」ことだけを固定する。
    let r = send(&app, ANTH, &b_anth("8", ",\"temperature\":1e39")).await;
    assert_ok(&r, "anth temperature=1e39");
    assert_eq!(r.json["type"], "message", "{}", r.text);
    assert!(
        r.json["usage"]["output_tokens"].as_u64().is_some(),
        "{}",
        r.text
    );
}

// ===========================================================================
// JSON の非有限トークン (NaN / Infinity) は経路を問わず parse 段階の 400
// ===========================================================================

#[tokio::test]
async fn json_nonfinite_literals_are_parse_400_everywhere() {
    let app = app();
    for lit in ["NaN", "Infinity", "-Infinity"] {
        let r = send(&app, OA_CHAT, &b_oa_chat(&format!(",\"temperature\":{lit}"))).await;
        assert_oa_400(&r, None, &format!("oa chat temperature={lit}"));
        let r = send(&app, OA_CMPL, &b_oa_cmpl(&format!(",\"temperature\":{lit}"))).await;
        assert_oa_400(&r, None, &format!("oa cmpl temperature={lit}"));
        let r = send(&app, ANTH, &b_anth("8", &format!(",\"temperature\":{lit}"))).await;
        assert_anth_400(&r, &format!("anth temperature={lit}"));
        let r = send(&app, OL_CHAT, &b_ol_chat(&format!("\"temperature\":{lit}"))).await;
        assert_ol_400(&r, &format!("ol chat temperature={lit}"));
        let r = send(&app, OL_GEN, &b_ol_gen(&format!("\"temperature\":{lit}"))).await;
        assert_ol_400(&r, &format!("ol gen temperature={lit}"));
    }
}

/// f64 でも溢れる `1e400` は、**宣言済み** の数値 param なら parse 段階で 400。
/// 一方 **未宣言** のキーは serde が生トークンごと読み飛ばすので 200 で通る
/// (同じ数値でも、宣言されているかで検証の有無が変わる監査上の差)。
#[tokio::test]
async fn json_f64_overflow_parse_400_only_for_declared_fields() {
    let app = app();

    // 宣言済みの数値 param (temperature): 3 経路とも f64 溢れを parse 400 で拒否。
    let r = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":1e400")).await;
    assert_oa_400(&r, None, "oa chat temperature=1e400");
    let r = send(&app, ANTH, &b_anth("8", ",\"temperature\":1e400")).await;
    assert_anth_400(&r, "anth temperature=1e400");
    let r = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":1e400")).await;
    assert_ol_400(&r, "ol chat temperature=1e400");

    // 未宣言のキー (min_p): どの経路も読み飛ばして 200。
    let r = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":0,\"min_p\":1e400")).await;
    assert_ok(&r, "oa chat min_p=1e400 (unknown)");
    let r = send(&app, ANTH, &b_anth("8", ",\"temperature\":0,\"min_p\":1e400")).await;
    assert_ok(&r, "anth min_p=1e400 (unknown)");
    let r = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0,\"min_p\":1e400")).await;
    assert_ok(&r, "ol chat min_p=1e400 (unknown)");

    // frequency_penalty は Anthropic だけ宣言済み (f32) なので 1e400 は 400。
    // OpenAI / Ollama では未宣言 → 200。
    let r = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":0,\"frequency_penalty\":1e400")).await;
    assert_ok(&r, "oa chat frequency_penalty=1e400 (unknown)");
    let r = send(&app, ANTH, &b_anth("8", ",\"temperature\":0,\"frequency_penalty\":1e400")).await;
    assert_anth_400(&r, "anth frequency_penalty=1e400");
    let r = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0,\"frequency_penalty\":1e400")).await;
    assert_ok(&r, "ol chat frequency_penalty=1e400 (unknown)");
}

// ===========================================================================
// temperature: 範囲 (-1 / 2 / 3) — OpenAI だけが範囲検証する
// ===========================================================================

#[tokio::test]
async fn temperature_range_diverges() {
    let app = app();
    // 期待: -1.0 と 3.0 は OpenAI だけ 400。2.0 / 0.0 はどこでも 200。
    for (tok, oa_ok) in [("-1.0", false), ("3.0", false), ("2.0", true), ("0.0", true)] {
        let r = send(&app, OA_CHAT, &b_oa_chat(&format!(",\"temperature\":{tok}"))).await;
        if oa_ok {
            assert_ok(&r, &format!("oa chat temperature={tok}"));
        } else {
            assert_oa_400(&r, Some("temperature"), &format!("oa chat temperature={tok}"));
        }
        // Anthropic / Ollama は範囲を検証しない (どちらも 200)。
        let r = send(&app, ANTH, &b_anth("8", &format!(",\"temperature\":{tok}"))).await;
        assert_ok(&r, &format!("anth temperature={tok}"));
        let r = send(&app, OL_CHAT, &b_ol_chat(&format!("\"temperature\":{tok}"))).await;
        assert_ok(&r, &format!("ol chat temperature={tok}"));
    }
}

// ===========================================================================
// top_p: 範囲 (0 / 1 / 1.5 / -0.5 / f32 溢れ) — OpenAI だけ (0,1] を強制
// ===========================================================================

#[tokio::test]
async fn top_p_range_diverges() {
    let app = app();
    // (tok, oa_ok, ol_ok): Ollama は有限性だけ見るので 0/1.5/-0.5 は 200、inf は 400。
    for (tok, oa_ok, ol_ok) in [
        ("0.0", false, true),
        ("1.0", true, true),
        ("1.5", false, true),
        ("-0.5", false, true),
        ("1e39", false, false), // f32 で inf
    ] {
        let r = send(&app, OA_CHAT, &b_oa_chat(&format!(",\"top_p\":{tok}"))).await;
        if oa_ok {
            assert_ok(&r, &format!("oa chat top_p={tok}"));
        } else {
            assert_oa_400(&r, Some("top_p"), &format!("oa chat top_p={tok}"));
        }
        let r = send(&app, OL_CHAT, &b_ol_chat(&format!("\"top_p\":{tok}"))).await;
        if ol_ok {
            assert_ok(&r, &format!("ol chat top_p={tok}"));
        } else {
            assert_ol_400(&r, &format!("ol chat top_p={tok}"));
        }
        // Anthropic は範囲も有限性も検証しない → すべて 200。
        let r = send(&app, ANTH, &b_anth("8", &format!(",\"top_p\":{tok}"))).await;
        assert_ok(&r, &format!("anth top_p={tok}"));
    }
}

// ===========================================================================
// top_k: OpenAI / Ollama は未知キーで無視、Anthropic だけ受理して使う
// ===========================================================================

#[tokio::test]
async fn top_k_is_ignored_by_openai_and_ollama_but_typed_by_anthropic() {
    let app = app();
    // ベースライン (temperature 0 の greedy)。top_k を足しても OA/OL は不変。
    let oa_base = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":0")).await;
    assert_ok(&oa_base, "oa baseline");
    let oa_base_text = oa_text(&oa_base.json);
    let ol_base = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0")).await;
    assert_ok(&ol_base, "ol baseline");
    let ol_base_text = ol_text(&ol_base.json);

    // 0 / 1 / 大きい / 負値。Anthropic の負値だけ usize 化に失敗して 400。
    for (tok, anth_ok) in [("0", true), ("1", true), ("100000", true), ("-1", false)] {
        assert_unchanged(
            &app,
            OA_CHAT,
            &b_oa_chat(&format!(",\"temperature\":0,\"top_k\":{tok}")),
            &oa_base_text,
            &format!("oa chat top_k={tok}"),
        )
        .await;
        assert_unchanged(
            &app,
            OL_CHAT,
            &b_ol_chat(&format!("\"temperature\":0,\"top_k\":{tok}")),
            &ol_base_text,
            &format!("ol chat top_k={tok}"),
        )
        .await;

        let r = send(&app, ANTH, &b_anth("8", &format!(",\"temperature\":0,\"top_k\":{tok}"))).await;
        if anth_ok {
            assert_ok(&r, &format!("anth top_k={tok}"));
        } else {
            assert_anth_400(&r, &format!("anth top_k={tok}"));
        }
    }
}

// ===========================================================================
// min_p: 3 経路とも未宣言 → すべて無視 (有限値は 200 で生成不変)
// ===========================================================================

#[tokio::test]
async fn min_p_is_ignored_by_all_three() {
    let app = app();
    let oa_base = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":0")).await;
    let oa_base_text = oa_text(&oa_base.json);
    let anth_base = send(&app, ANTH, &b_anth("8", ",\"temperature\":0")).await;
    let anth_base_text = anth_text(&anth_base.json);
    let ol_base = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0")).await;
    let ol_base_text = ol_text(&ol_base.json);

    for tok in ["0.5", "1.5", "-1.0"] {
        assert_unchanged(
            &app,
            OA_CHAT,
            &b_oa_chat(&format!(",\"temperature\":0,\"min_p\":{tok}")),
            &oa_base_text,
            &format!("oa chat min_p={tok}"),
        )
        .await;
        assert_unchanged(
            &app,
            ANTH,
            &b_anth("8", &format!(",\"temperature\":0,\"min_p\":{tok}")),
            &anth_base_text,
            &format!("anth min_p={tok}"),
        )
        .await;
        assert_unchanged(
            &app,
            OL_CHAT,
            &b_ol_chat(&format!("\"temperature\":0,\"min_p\":{tok}")),
            &ol_base_text,
            &format!("ol chat min_p={tok}"),
        )
        .await;
    }
}

// ===========================================================================
// seed: OpenAI は整数として型検証、Anthropic / Ollama は未知キーで無視
// ===========================================================================

#[tokio::test]
async fn seed_typed_by_openai_ignored_by_others() {
    let app = app();
    // OpenAI は i64 の端を受理 (範囲制限なし)、文字列 / i64 超は param 付き 400。
    for tok in ["-9223372036854775808", "9223372036854775807", "-1"] {
        let r = send(&app, OA_CHAT, &b_oa_chat(&format!(",\"temperature\":0,\"seed\":{tok}"))).await;
        assert_ok(&r, &format!("oa chat seed={tok}"));
        let r = send(&app, OA_CMPL, &b_oa_cmpl(&format!(",\"temperature\":0,\"seed\":{tok}"))).await;
        assert_ok(&r, &format!("oa cmpl seed={tok}"));
    }
    for tok in ["\"abc\"", "9223372036854775808"] {
        let r = send(&app, OA_CHAT, &b_oa_chat(&format!(",\"seed\":{tok}"))).await;
        assert_oa_400(&r, Some("seed"), &format!("oa chat seed={tok}"));
        let r = send(&app, OA_CMPL, &b_oa_cmpl(&format!(",\"seed\":{tok}"))).await;
        assert_oa_400(&r, Some("seed"), &format!("oa cmpl seed={tok}"));
    }

    // Anthropic / Ollama は seed を宣言していないので、型も値も見ずに無視する
    // (文字列 seed でも 200)。生成結果も変わらない。
    let anth_base = send(&app, ANTH, &b_anth("8", ",\"temperature\":0")).await;
    let anth_base_text = anth_text(&anth_base.json);
    let ol_base = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0")).await;
    let ol_base_text = ol_text(&ol_base.json);
    for tok in ["-1", "\"abc\"", "9223372036854775808"] {
        assert_unchanged(
            &app,
            ANTH,
            &b_anth("8", &format!(",\"temperature\":0,\"seed\":{tok}")),
            &anth_base_text,
            &format!("anth seed={tok}"),
        )
        .await;
        assert_unchanged(
            &app,
            OL_CHAT,
            &b_ol_chat(&format!("\"temperature\":0,\"seed\":{tok}")),
            &ol_base_text,
            &format!("ol chat seed={tok}"),
        )
        .await;
    }
}

// ===========================================================================
// max_tokens / num_predict: 負値の扱いと 0 の意味が 3 経路で割れる
// ===========================================================================

#[tokio::test]
async fn max_tokens_negative_zero_and_huge_diverge() {
    let app = app();

    // --- 負値 ---
    // OpenAI は 400 (param=名), Anthropic は usize 化失敗で 400, Ollama は既定へ。
    let r = send(&app, OA_CHAT, &b_oa_chat(",\"max_tokens\":-1")).await;
    assert_oa_400(&r, Some("max_tokens"), "oa chat max_tokens=-1");
    let r = send(&app, ANTH, &b_anth("-1", "")).await;
    assert_anth_400(&r, "anth max_tokens=-1");
    let ol_base = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0")).await;
    let ol_base_text = ol_text(&ol_base.json);
    assert_unchanged(
        &app,
        OL_CHAT,
        &b_ol_chat("\"temperature\":0,\"num_predict\":-1"),
        &ol_base_text,
        "ol chat num_predict=-1",
    )
    .await;

    // --- 0: OpenAI / Anthropic は「0 トークン」を明示受理、Ollama は既定へ ---
    let r = send(&app, OA_CHAT, &b_oa_chat(",\"max_tokens\":0")).await;
    assert_ok(&r, "oa chat max_tokens=0");
    assert_eq!(oa_text(&r.json), "", "oa max_tokens=0: {}", r.text);
    assert_eq!(r.json["choices"][0]["finish_reason"], "length", "{}", r.text);
    let r = send(&app, ANTH, &b_anth("0", "")).await;
    assert_ok(&r, "anth max_tokens=0");
    assert_eq!(r.json["usage"]["output_tokens"], 0, "anth max_tokens=0: {}", r.text);
    assert_unchanged(
        &app,
        OL_CHAT,
        &b_ol_chat("\"temperature\":0,\"num_predict\":0"),
        &ol_base_text,
        "ol chat num_predict=0",
    )
    .await;

    // --- i64::MAX: どこも 400 にせず clamp (4096) する ---
    let r = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":0,\"max_tokens\":9223372036854775807")).await;
    assert_ok(&r, "oa chat max_tokens=i64::MAX");
    assert_eq!(oa_text(&r.json), GREEDY, "{}", r.text);
    let r = send(&app, ANTH, &b_anth("9223372036854775807", ",\"temperature\":0")).await;
    assert_ok(&r, "anth max_tokens=i64::MAX");
    assert_eq!(anth_text(&r.json), GREEDY, "{}", r.text);
    assert_unchanged(
        &app,
        OL_CHAT,
        &b_ol_chat("\"temperature\":0,\"num_predict\":9223372036854775807"),
        &ol_base_text,
        "ol chat num_predict=i64::MAX",
    )
    .await;
}

// ===========================================================================
// penalties: OpenAI / Ollama は無視、Anthropic だけ有限性を検証する
// ===========================================================================

#[tokio::test]
async fn penalties_ignored_by_openai_and_ollama_validated_by_anthropic() {
    let app = app();
    let oa_base = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":0")).await;
    let oa_base_text = oa_text(&oa_base.json);
    let ol_base = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0")).await;
    let ol_base_text = ol_text(&ol_base.json);

    for field in ["frequency_penalty", "presence_penalty", "repetition_penalty"] {
        // 範囲外の有限値 (-3 / 3) は 3 経路とも 400 にしない。
        for tok in ["-3.0", "3.0"] {
            assert_unchanged(
                &app,
                OA_CHAT,
                &b_oa_chat(&format!(",\"temperature\":0,\"{field}\":{tok}")),
                &oa_base_text,
                &format!("oa chat {field}={tok}"),
            )
            .await;
            assert_unchanged(
                &app,
                OL_CHAT,
                &b_ol_chat(&format!("\"temperature\":0,\"{field}\":{tok}")),
                &ol_base_text,
                &format!("ol chat {field}={tok}"),
            )
            .await;
            let r = send(&app, ANTH, &b_anth("8", &format!(",\"temperature\":0,\"{field}\":{tok}"))).await;
            assert_ok(&r, &format!("anth {field}={tok}"));
        }
        // f32 溢れ (1e39 → inf): Anthropic だけ 400、OA/OL は未知/無視で 200。
        assert_unchanged(
            &app,
            OA_CHAT,
            &b_oa_chat(&format!(",\"temperature\":0,\"{field}\":1e39")),
            &oa_base_text,
            &format!("oa chat {field}=inf"),
        )
        .await;
        assert_unchanged(
            &app,
            OL_CHAT,
            &b_ol_chat(&format!("\"temperature\":0,\"{field}\":1e39")),
            &ol_base_text,
            &format!("ol chat {field}=inf"),
        )
        .await;
        let r = send(&app, ANTH, &b_anth("8", &format!(",\"{field}\":1e39"))).await;
        assert_anth_400(&r, &format!("anth {field}=inf"));
    }
}

// ===========================================================================
// no_repeat_ngram_size: Anthropic だけ範囲検証 (2..=1024)
// ===========================================================================

#[tokio::test]
async fn no_repeat_ngram_validated_by_anthropic_only() {
    let app = app();
    let oa_base = send(&app, OA_CHAT, &b_oa_chat(",\"temperature\":0")).await;
    let oa_base_text = oa_text(&oa_base.json);
    let ol_base = send(&app, OL_CHAT, &b_ol_chat("\"temperature\":0")).await;
    let ol_base_text = ol_text(&ol_base.json);

    for (tok, anth_ok) in [("0", false), ("1", false), ("2", true), ("1024", true), ("1025", false)] {
        assert_unchanged(
            &app,
            OA_CHAT,
            &b_oa_chat(&format!(",\"temperature\":0,\"no_repeat_ngram_size\":{tok}")),
            &oa_base_text,
            &format!("oa chat ngram={tok}"),
        )
        .await;
        assert_unchanged(
            &app,
            OL_CHAT,
            &b_ol_chat(&format!("\"temperature\":0,\"no_repeat_ngram_size\":{tok}")),
            &ol_base_text,
            &format!("ol chat ngram={tok}"),
        )
        .await;
        let r = send(&app, ANTH, &b_anth("8", &format!(",\"temperature\":0,\"no_repeat_ngram_size\":{tok}"))).await;
        if anth_ok {
            assert_ok(&r, &format!("anth ngram={tok}"));
        } else {
            assert_anth_400(&r, &format!("anth ngram={tok}"));
        }
    }
}
