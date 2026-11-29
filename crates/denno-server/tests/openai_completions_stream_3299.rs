//! task 3299: OpenAI 旧 Completions (`POST /v1/completions`) のストリーム監査。
//!
//! 対象: `crates/denno-server/src/openai.rs` の [`completions`] /
//! `completion_stream_response`。方式は tests/openai_sse_framing_3294.rs と
//! 同じダミーモデル + HTTP ワイヤ (Router 直呼び)。
//!
//! 監査項目:
//!
//! - SSE フレーム: `data:` 行だけ (event:/id:/retry: 無し)、各 payload は単体で
//!   妥当な JSON、`object = text_completion`、id は `cmpl-` + 24hex で全 chunk
//!   一貫、`choices[].index = 0` / `logprobs = null`、空 choices は usage
//!   トレーラ 1 個だけ、終端はバイト列で厳密に `data: [DONE]\n\n` 1 回。
//! - `stop` 配列: 複数指定はテキスト上の最早一致で打ち切り、4 個以上も受理、
//!   トークン境界をまたぐ stop も prefix が chunk に漏れない。ストリームの
//!   連結テキストは非ストリームの `text` と一致する。
//! - `max_tokens` 境界: 0 / 1 / 2、`max_completion_tokens` 別名、巨大値は
//!   拒否せずコンテキストに clamp される (finish_reason = length)。
//! - 不正パラメータ: stream=true でも SSE ではなく JSON 400
//!   (`error.type = invalid_request_error` + `error.param`) を返す。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 512;

/// 決定的ダミーモデル (peak = 直前トークン + 1)。
/// `endless` なら EOS を避け、max_tokens / コンテキスト上限まで生成を続ける。
struct SeqModel {
    endless: bool,
}

impl Model for SeqModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        if self.endless {
            &[]
        } else {
            &[DUMMY_EOS]
        }
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let mut peak = (last + 1) % DUMMY_VOCAB;
        if self.endless && peak == DUMMY_EOS as usize {
            peak = (peak + 1) % DUMMY_VOCAB;
        }
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

fn test_app_with(endless: bool) -> Router {
    let engine = Engine::from_parts(
        Box::new(SeqModel { endless }),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    );
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    denno_server::router(Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    }))
}

fn test_app() -> Router {
    test_app_with(false)
}

/// プロンプト `t0 t1 t2` (3 トークン) から `t3, t4, ...` を生成させる。
fn body(max_tokens: Option<i64>, stream: bool) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "prompt": "t0 t1 t2",
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(m) = max_tokens {
        b["max_tokens"] = json!(m);
    }
    b
}

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> String {
        String::from_utf8(self.bytes.clone()).expect("応答が妥当な UTF-8 ではない")
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.bytes)
            .unwrap_or_else(|e| panic!("JSON 応答でない ({e}): {:?}", self.text()))
    }

    fn is_sse(&self) -> bool {
        self.ctype.starts_with("text/event-stream") || self.text().starts_with("data:")
    }
}

async fn post(app: &Router, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Resp {
        status,
        ctype,
        bytes,
    }
}

/// 生の SSE フレームを (コメント行を除いて) `data:` ペイロード列として返す。
/// `event:` / `id:` / `retry:` 行・空ペイロード・複数 data 行は監査違反。
fn data_frames(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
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
            for banned in ["event:", "id:", "retry:"] {
                assert!(
                    !line.starts_with(banned),
                    "OpenAI SSE に {banned} 行が混ざっている: {frame:?}"
                );
            }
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

/// `[DONE]` が最後に 1 回だけあり、それ以前のフレームを JSON として返す。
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

/// choices 付き chunk の text を連結する (usage トレーラは空 choices なので無視)。
fn sse_text(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"].as_array())
        .filter_map(|a| a.first())
        .filter_map(|c| c["text"].as_str())
        .collect()
}

fn words(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

fn stop_body(stops: Value, stream: bool) -> Value {
    let mut b = body(Some(16), stream);
    b["stop"] = stops;
    b
}

/// 非ストリーム応答の text / finish_reason / completion_tokens。
async fn baseline(app: &Router, stops: Value) -> (String, String, u64) {
    let r = post(app, &stop_body(stops, false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let v = r.json();
    (
        v["choices"][0]["text"].as_str().unwrap().to_string(),
        v["choices"][0]["finish_reason"]
            .as_str()
            .unwrap()
            .to_string(),
        v["usage"]["completion_tokens"].as_u64().unwrap(),
    )
}

/// ストリーム応答の text / finish_reason / completion_tokens / chunk 列。
async fn stream(app: &Router, stops: Value) -> (String, String, u64, Vec<Value>) {
    let mut b = stop_body(stops, true);
    b["stream_options"] = json!({"include_usage": true});
    let r = post(app, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let text = r.text();
    let frames = data_frames(&text);
    let chunks = chunks_before_done(&frames);
    let finish = chunks
        .iter()
        .filter_map(|c| c["choices"].as_array())
        .filter_map(|a| a.first())
        .filter_map(|c| c["finish_reason"].as_str())
        .next_back()
        .expect("finish_reason を持つ chunk が無い")
        .to_string();
    let usage = chunks
        .iter()
        .find(|c| c["usage"].is_object())
        .expect("usage chunk が無い");
    (
        sse_text(&chunks),
        finish,
        usage["usage"]["completion_tokens"].as_u64().unwrap(),
        chunks,
    )
}

// ---------------------------------------------------------------------------
// 1. SSE フレームの形と終端バイト
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_frames_are_valid_and_terminate_exactly_once() {
    let app = test_app();
    let mut b = body(Some(6), true);
    b["stream_options"] = json!({"include_usage": true});
    let r = post(&app, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type が SSE でない: {}",
        r.ctype
    );

    const DONE: &[u8] = b"data: [DONE]\n\n";
    assert!(
        r.bytes.ends_with(DONE),
        "終端が厳密に `data: [DONE]\\n\\n` でない。末尾: {:?}",
        String::from_utf8_lossy(&r.bytes[r.bytes.len().saturating_sub(80)..])
    );
    assert_eq!(
        r.bytes.windows(DONE.len()).filter(|w| *w == DONE).count(),
        1,
        "[DONE] マーカーが 1 回でない"
    );

    let chunks = chunks_before_done(&data_frames(&r.text()));
    assert!(!chunks.is_empty(), "chunk が無い");
    let first = &chunks[0];
    let id = first["id"].as_str().expect("id が文字列でない");
    assert!(
        id.starts_with("cmpl-") && id.len() == "cmpl-".len() + 24,
        "id の形が想定外: {id:?}"
    );
    assert!(first["created"].as_u64().unwrap() > 0, "{first}");
    assert_eq!(first["model"], "denno-test");

    // finish_reason を持つ最後の choices chunk の位置 (usage トレーラはその後ろ)。
    let last_choice_idx = chunks
        .iter()
        .rposition(|c| c["choices"].as_array().is_some_and(|a| !a.is_empty()))
        .expect("choices 付き chunk が無い");

    let mut empty_choices = 0;
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(c["id"], first["id"], "chunk 間で id が揺れている: {c}");
        assert_eq!(c["created"], first["created"], "created が揺れている: {c}");
        assert_eq!(c["model"], first["model"], "model が揺れている: {c}");
        assert_eq!(c["object"], "text_completion", "object が違う: {c}");
        let choices = c["choices"].as_array().expect("choices が配列でない");
        match choices.len() {
            1 => {
                let ch = &choices[0];
                assert_eq!(ch["index"], 0, "index が 0 でない: {c}");
                assert_eq!(ch["logprobs"], Value::Null, "logprobs が null でない: {c}");
                assert!(ch["text"].is_string(), "text が文字列でない: {c}");
                // finish_reason は最終 choices chunk だけ非 null。
                if i == last_choice_idx {
                    assert_eq!(ch["finish_reason"], "length", "{c}");
                } else {
                    assert_eq!(
                        ch["finish_reason"],
                        Value::Null,
                        "途中 chunk に finish_reason: {c}"
                    );
                }
            }
            0 => {
                empty_choices += 1;
                assert!(c["usage"].is_object(), "空 choices に usage が無い: {c}");
                assert_eq!(i + 1, chunks.len(), "空 choices が末尾でない: {c}");
            }
            n => panic!("choices 長が 0/1 でない ({n}): {c}"),
        }
    }
    assert_eq!(empty_choices, 1, "usage トレーラが 1 個でない: {chunks:?}");
    assert_eq!(
        words(&sse_text(&chunks)).len(),
        6,
        "max_tokens=6 の生成数が違う"
    );
}

// ---------------------------------------------------------------------------
// 2. stop 配列: 複数指定は最早一致で打ち切る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_array_multiple_matches_earliest_in_stream() {
    let app = test_app();
    // t3, t4, t5, ... のうち最も早い t5 で停止する (t9 / t7 はより後)。
    let stops = json!(["t9", "t5", "t7"]);
    let (base_text, base_finish, base_ct) = baseline(&app, stops.clone()).await;
    let (s_text, s_finish, s_ct, chunks) = stream(&app, stops).await;

    assert_eq!(
        words(&base_text),
        ["t3", "t4"],
        "非ストリームの打ち切り位置"
    );
    assert_eq!(base_finish, "stop");
    assert_eq!(s_text, base_text, "ストリームと非ストリームの text が違う");
    assert_eq!(s_finish, "stop");
    assert_eq!(s_ct, base_ct, "completion_tokens が非ストリームと違う");
    for stop in ["t5", "t7", "t9"] {
        assert!(
            !s_text.contains(stop),
            "stop {stop:?} が text に残っている: {s_text:?}"
        );
    }
    assert_eq!(
        chunks
            .iter()
            .filter_map(|c| c["choices"].as_array())
            .filter_map(|a| a.first())
            .filter_map(|c| c["finish_reason"].as_str())
            .count(),
        1,
        "finish_reason が複数 chunk に出ている"
    );
}

// ---------------------------------------------------------------------------
// 3. stop 配列: 4 個以上を受理し、最早一致で打ち切る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_array_of_four_or_more_is_accepted_and_honoured() {
    let app = test_app();
    let stops = json!(["t10", "t9", "t8", "t7", "t5", "t4"]);
    assert!(stops.as_array().unwrap().len() > 4);
    let (base_text, base_finish, _) = baseline(&app, stops.clone()).await;
    let (s_text, s_finish, s_ct, _) = stream(&app, stops).await;
    assert_eq!(
        words(&base_text),
        ["t3"],
        "6 個の stop で t4 より手前で止まる"
    );
    assert_eq!(base_finish, "stop");
    assert_eq!(s_text, base_text);
    assert_eq!(s_finish, "stop");
    assert!(s_ct >= 1, "completion_tokens が 0");
}

// ---------------------------------------------------------------------------
// 4. トークン境界をまたぐ stop の prefix が chunk に漏れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_spanning_token_boundary_does_not_leak_prefix() {
    let app = test_app();
    // "t4 t5" は 2 トークンにまたがる。holdback が "t4" を保持し、
    // どの chunk にも "t4" / "t5" が現れないこと。
    let stops = json!(["t4 t5"]);
    let (base_text, base_finish, _) = baseline(&app, stops.clone()).await;
    let (s_text, s_finish, _, chunks) = stream(&app, stops).await;
    assert_eq!(words(&base_text), ["t3"], "境界 stop の打ち切り位置");
    assert_eq!(base_finish, "stop");
    assert_eq!(s_text, base_text);
    assert_eq!(s_finish, "stop");

    let mut per_chunk = Vec::new();
    for c in &chunks {
        if let Some(ch) = c["choices"].as_array().and_then(|a| a.first()) {
            let t = ch["text"].as_str().unwrap();
            per_chunk.push(t.to_string());
        }
    }
    for t in &per_chunk {
        assert!(
            !t.contains("t4"),
            "stop prefix \"t4\" が chunk に漏れた: {per_chunk:?}"
        );
        assert!(
            !t.contains("t5"),
            "stop 語 \"t5\" が chunk に漏れた: {per_chunk:?}"
        );
    }
    assert_eq!(
        per_chunk.concat(),
        base_text,
        "chunk 連結が非ストリーム text と違う"
    );
}

// ---------------------------------------------------------------------------
// 5. 一致しない stop 配列は生成を妨げない (EOS まで)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_matching_stop_array_streams_full_text() {
    let app = test_app();
    let stops = json!(["zzz", "END", "t99", "t0 t1"]);
    let (base_text, base_finish, base_ct) = baseline(&app, stops.clone()).await;
    let (s_text, s_finish, s_ct, _) = stream(&app, stops).await;
    // ダミーモデルは t11 の次が EOS: t3..=t11 の 9 トークン。
    assert_eq!(
        words(&base_text),
        ["t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11"]
    );
    assert_eq!(base_finish, "stop");
    assert_eq!(s_text, base_text);
    assert_eq!(s_finish, "stop");
    assert_eq!(s_ct, base_ct);
}

// ---------------------------------------------------------------------------
// 6. max_tokens 境界: 1 / 2 / 別名 / 0
// ---------------------------------------------------------------------------

#[tokio::test]
async fn max_tokens_one_and_two_boundaries_in_stream() {
    let app = test_app();
    for (n, want) in [(1i64, vec!["t3"]), (2, vec!["t3", "t4"])] {
        let mut b = body(Some(n), true);
        b["stream_options"] = json!({"include_usage": true});
        let r = post(&app, &b).await;
        assert_eq!(r.status, StatusCode::OK, "max_tokens={n}: {}", r.text());
        let chunks = chunks_before_done(&data_frames(&r.text()));
        assert_eq!(words(&sse_text(&chunks)), want, "max_tokens={n}");
        let final_chunk = chunks
            .iter()
            .filter_map(|c| c["choices"].as_array())
            .filter_map(|a| a.first())
            .next_back()
            .expect("choices chunk が無い");
        assert_eq!(final_chunk["finish_reason"], "length", "max_tokens={n}");
        let usage = chunks.iter().find(|c| c["usage"].is_object()).unwrap();
        assert_eq!(
            usage["usage"]["completion_tokens"],
            json!(n),
            "max_tokens={n}"
        );
        // 空でない delta はちょうど n 個。
        let deltas = chunks
            .iter()
            .filter_map(|c| c["choices"].as_array())
            .filter_map(|a| a.first())
            .filter_map(|c| c["text"].as_str())
            .filter(|t| !t.is_empty())
            .count();
        assert_eq!(deltas, n as usize, "max_tokens={n} の delta 数");
    }
}

#[tokio::test]
async fn max_completion_tokens_alias_is_honoured_in_stream() {
    let app = test_app();
    let mut b = body(None, true);
    b["max_completion_tokens"] = json!(1);
    b["stream_options"] = json!({"include_usage": true});
    let r = post(&app, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let chunks = chunks_before_done(&data_frames(&r.text()));
    assert_eq!(words(&sse_text(&chunks)), ["t3"]);
    let usage = chunks.iter().find(|c| c["usage"].is_object()).unwrap();
    assert_eq!(usage["usage"]["completion_tokens"], json!(1));
}

#[tokio::test]
async fn max_tokens_zero_stream_has_finish_chunk_only() {
    let app = test_app();
    let mut b = body(Some(0), true);
    b["stream_options"] = json!({"include_usage": true});
    let r = post(&app, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let chunks = chunks_before_done(&data_frames(&r.text()));
    assert_eq!(chunks.len(), 2, "chunks = {chunks:?}");
    assert_eq!(chunks[0]["choices"][0]["text"], "");
    assert_eq!(chunks[0]["choices"][0]["finish_reason"], "length");
    assert_eq!(chunks[0]["usage"], Value::Null);
    assert_eq!(chunks[1]["choices"], json!([]));
    assert_eq!(chunks[1]["usage"]["completion_tokens"], json!(0));
    assert_eq!(chunks[1]["usage"]["prompt_tokens"], json!(3));
}

// ---------------------------------------------------------------------------
// 7. 巨大 max_tokens は拒否せずコンテキストに clamp する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn huge_max_tokens_is_clamped_to_context_not_rejected() {
    let app = test_app_with(true);
    let mut b = body(Some(i64::MAX), true);
    b["stream_options"] = json!({"include_usage": true});
    let r = post(&app, &b).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "巨大 max_tokens が拒否された: {}",
        r.text()
    );
    let chunks = chunks_before_done(&data_frames(&r.text()));
    let text = sse_text(&chunks);
    // prompt 3 トークン + 生成はコンテキスト 512 に clamp → 509 トークン。
    assert_eq!(
        words(&text).len(),
        TEST_CONTEXT - 3,
        "clamp 後の生成数が違う"
    );
    let final_chunk = chunks
        .iter()
        .filter_map(|c| c["choices"].as_array())
        .filter_map(|a| a.first())
        .next_back()
        .unwrap();
    assert_eq!(final_chunk["finish_reason"], "length");
    let usage = chunks.iter().find(|c| c["usage"].is_object()).unwrap();
    assert_eq!(
        usage["usage"]["completion_tokens"],
        json!(TEST_CONTEXT - 3),
        "usage の completion_tokens が clamp 後と違う"
    );
    assert_eq!(
        usage["usage"]["total_tokens"],
        json!(TEST_CONTEXT),
        "total_tokens = prompt + completion"
    );
}

// ---------------------------------------------------------------------------
// 8. 不正パラメータは stream=true でも JSON 400 (SSE に化けない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_parameters_are_json_400_even_when_streaming() {
    let app = test_app();
    // (field, value, expected param) — `stop` の型違いは本文デコード失敗として
    // 従来どおり param=null (task 1164 が固定) なので、message で stop を確認する。
    let cases: [(&str, Value, Option<&str>); 9] = [
        ("max_tokens", json!(-1), Some("max_tokens")),
        (
            "max_completion_tokens",
            json!(-7),
            Some("max_completion_tokens"),
        ),
        ("n", json!(2), Some("n")),
        ("best_of", json!(0), Some("best_of")),
        ("best_of", json!(2), Some("best_of")),
        ("temperature", json!(3), Some("temperature")),
        ("top_p", json!(0), Some("top_p")),
        ("stop", json!(42), None),
        ("stop", json!({"a": 1}), None),
    ];
    for (field, value, param) in cases {
        let mut b = body(Some(4), true);
        b[field] = value.clone();
        let r = post(&app, &b).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "{field}={value} が 400 でない: {}",
            r.text()
        );
        assert!(!r.is_sse(), "{field}={value} が SSE に化けた: {}", r.text());
        assert!(
            r.ctype.starts_with("application/json"),
            "{field}={value} の content-type: {}",
            r.ctype
        );
        let v = r.json();
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "{field}={value}: {v}"
        );
        match param {
            Some(p) => assert_eq!(v["error"]["param"], p, "{field}={value}: {v}"),
            None => assert!(v["error"]["param"].is_null(), "{field}={value}: {v}"),
        }
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(!msg.is_empty(), "{field}={value}: message が空: {v}");
        assert!(
            msg.contains(field),
            "{field}={value}: message にフィールド名が無い: {msg}"
        );
        assert!(
            !r.text().contains("[DONE]"),
            "{field}={value}: エラー応答に [DONE] が混ざっている"
        );
    }
}

// ---------------------------------------------------------------------------
// 9. stop 配列内の非文字列は捨て、文字列だけが効く (ストリームでも)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_array_drops_non_strings_in_stream() {
    let app = test_app();
    let stops = json!(["t5", 7, null, true, {"x": 1}]);
    let (base_text, _, _) = baseline(&app, stops.clone()).await;
    let (s_text, s_finish, _, _) = stream(&app, stops).await;
    assert_eq!(
        words(&base_text),
        ["t3", "t4"],
        "文字列 stop t5 が効いていない"
    );
    assert_eq!(s_text, base_text);
    assert_eq!(s_finish, "stop");
}
