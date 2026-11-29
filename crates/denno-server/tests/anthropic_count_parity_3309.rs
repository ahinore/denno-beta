//! Task 3309: `/v1/messages/count_tokens` の `input_tokens` が
//! `/v1/messages` の `usage.input_tokens` と **完全一致** することを、
//! system プロンプト / マルチターン履歴 / tool 定義の各面で固定する。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_count_tokens_audit_2231.rs` / `_edges_2734.rs` / `_3031.rs`:
//!   数え方・エラー封筒・認証・レート制限・ボディ上限
//! - `anthropic_tool_result_1061.rs`: tool_use / tool_result 履歴の 1 ケース
//! - 本ファイル: 「同じ本文なら 3 経路 (count_tokens / 非ストリーム usage /
//!   ストリーム `message_start.usage`) が同値」であることを入力面ごとに
//!   行列で検証し、サンプリング系パラメータが count に漏れないことも固定する。
//!
//! fixture は既存の count_tokens テストと同じ (dummy モデル + tools を描画する
//! 最小テンプレート + WordLevel 決定的トークナイザ)。履歴を伸ばせるよう
//! コンテキストだけ 512 に広げる。GPU 不要・sleep 無し・実モデル不要。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{DUMMY_EOS, DUMMY_VOCAB, TOKENIZER_JSON};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// tools の name / description と messages を素直に並べる最小テンプレート。
/// Whitespace 前処理の WordLevel 語彙なので、区切りは空白で入れる。
const TEMPLATE: &str = "{% for m in messages %}{{ m.role }} {{ m.content }} \
{% endfor %}{% if tools %}{% for t in tools %}{{ t.function.name }} \
{{ t.function.description }} {% endfor %}{% endif %}assistant";

const COUNT_URI: &str = "/v1/messages/count_tokens";
const MESSAGES_URI: &str = "/v1/messages";
const WIDE_CONTEXT: usize = 512;

/// 履歴を長めに取れるようにしただけの DummyModel (logits は本家と同一)。
struct WideModel;

impl Model for WideModel {
    fn context(&self) -> usize {
        WIDE_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, WIDE_CONTEXT)
    }
}

fn test_tokenizer() -> DennoTokenizer {
    DennoTokenizer::from_json_str(TOKENIZER_JSON, Some(TEMPLATE.to_string())).unwrap()
}

fn app() -> Router {
    let engine = Engine::from_parts(Box::new(WideModel), test_tokenizer(), "denno-test", None);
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

async fn post_raw(app: &Router, uri: &str, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// count_tokens の `{"input_tokens": N}` を読む。応答形が **ちょうど**
/// キー 1 個・非負整数であることも同時に検証する。
async fn count_tokens(app: &Router, body: &Value) -> u64 {
    let (status, text) = post_raw(app, COUNT_URI, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "count_tokens body = {text}");
    let v: Value = serde_json::from_str(&text).expect("count_tokens が JSON でない");
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("応答が object でない: {v}"));
    assert_eq!(obj.len(), 1, "余計なキーがある: {v}");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が非負整数でない: {v}"))
}

/// 非ストリーム `/v1/messages` の `usage.input_tokens`。
async fn usage_nonstream(app: &Router, body: &Value) -> u64 {
    let mut b = body.clone();
    b["stream"] = json!(false);
    let (status, text) = post_raw(app, MESSAGES_URI, &b.to_string()).await;
    assert_eq!(status, StatusCode::OK, "messages body = {text}");
    let v: Value = serde_json::from_str(&text).expect("/v1/messages が JSON でない");
    v["usage"]["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.input_tokens が数値でない: {v}"))
}

/// ストリーム `/v1/messages` の `message_start.message.usage.input_tokens`。
async fn usage_stream(app: &Router, body: &Value) -> u64 {
    let mut b = body.clone();
    b["stream"] = json!(true);
    let (status, text) = post_raw(app, MESSAGES_URI, &b.to_string()).await;
    assert_eq!(status, StatusCode::OK, "stream body = {text}");
    assert!(!text.contains("event: error"), "error イベント: {text}");
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        if v["type"] == "message_start" {
            return v
                .pointer("/message/usage/input_tokens")
                .and_then(|n| n.as_u64())
                .unwrap_or_else(|| panic!("message_start に usage.input_tokens が無い: {v}"));
        }
    }
    panic!("message_start が無い: {text}");
}

/// 3 経路が同値であることを検証し、その値を返す。
async fn assert_parity(app: &Router, body: &Value, label: &str) -> u64 {
    let counted = count_tokens(app, body).await;
    let nonstream = usage_nonstream(app, body).await;
    let stream = usage_stream(app, body).await;
    assert_eq!(
        counted, nonstream,
        "{label}: count_tokens({counted}) != usage.input_tokens({nonstream})"
    );
    assert_eq!(
        counted, stream,
        "{label}: count_tokens({counted}) != stream message_start({stream})"
    );
    counted
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn tool_defs() -> Value {
    json!([
        {
            "name": "t3",
            "description": "t4",
            "input_schema": {"type": "object", "properties": {}}
        },
        {
            "name": "t4",
            "description": "t5",
            "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}
        }
    ])
}

// ---------------------------------------------------------------------------
// 1. system プロンプト: 文字列 / text block 配列 / thinking 既定 (brief 注入)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_across_system_prompt_forms() {
    let app = app();

    let no_system = base_body();

    let mut empty_system = base_body();
    empty_system["system"] = json!("");

    let mut string_system = base_body();
    string_system["system"] = json!("t1 t2");

    // 文字列 "t1 t2" と、同じ本文を分割した block 配列。
    let mut blocks_system = base_body();
    blocks_system["system"] = json!([
        {"type": "text", "text": "t1 "},
        {"type": "text", "text": "t2", "cache_control": {"type": "ephemeral"}}
    ]);

    let mut longer_system = base_body();
    longer_system["system"] = json!("t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11");

    let cases: Vec<(&str, Value)> = vec![
        ("system 無し", no_system.clone()),
        ("system 空文字", empty_system),
        ("system 文字列", string_system.clone()),
        ("system block 配列", blocks_system.clone()),
        ("system 長文", longer_system),
    ];
    let mut counts = Vec::new();
    for (label, body) in &cases {
        counts.push(assert_parity(&app, body, label).await);
    }

    // 同じ本文を描画する 2 表現は同値。
    assert_eq!(
        counts[2], counts[3],
        "system の表現差で count が変わった (string={}, blocks={})",
        counts[2], counts[3]
    );
    // 空 system は system 無しと同じ、本文を足すと増える。
    assert_eq!(counts[1], counts[0], "空 system が system 無しと違う");
    assert!(
        counts[2] > counts[0],
        "system 本文が count に反映されていない"
    );
    assert!(
        counts[4] > counts[2],
        "長い system が count に反映されていない"
    );

    // thinking 既定 (brief) は system へ短答誘導文を注入するため、off より多い。
    let mut thinking_off = string_system.clone();
    thinking_off["thinking"] = json!("off");
    let mut thinking_full = string_system.clone();
    thinking_full["thinking"] = json!("full");
    let c_brief = assert_parity(&app, &string_system, "thinking 既定 (brief)").await;
    let c_off = assert_parity(&app, &thinking_off, "thinking off").await;
    let c_full = assert_parity(&app, &thinking_full, "thinking full").await;
    assert_eq!(c_brief, counts[2], "既定が brief でない");
    assert!(
        c_brief > c_off,
        "brief の system 注入が count に出ていない (brief={c_brief}, off={c_off})"
    );
    assert_eq!(c_full, c_off, "thinking full と off の count が違う");
}

// ---------------------------------------------------------------------------
// 2. マルチターン履歴: ターン数 / content 配列 / 重複
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_across_multi_turn_history() {
    let app = app();

    let mut one = base_body();
    one["messages"] = json!([{"role": "user", "content": "t0"}]);

    let mut two = base_body();
    two["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"}
    ]);

    let mut three = base_body();
    three["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"},
        {"role": "user", "content": "t2"}
    ]);

    // content を block 配列にした履歴 (複数 text block は連結される)。
    let mut blocks = base_body();
    blocks["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": [{"type": "text", "text": "t1"}]},
        {"role": "user", "content": [{"type": "text", "text": "t2 "}, {"type": "text", "text": "t3"}]}
    ]);

    // 上の block 履歴と同じ本文を文字列で書いたもの。
    let mut blocks_equivalent = base_body();
    blocks_equivalent["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"},
        {"role": "user", "content": "t2 t3"}
    ]);

    let mut five = base_body();
    five["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"},
        {"role": "user", "content": "t2"},
        {"role": "assistant", "content": "t3"},
        {"role": "user", "content": "t4"}
    ]);

    let mut repeated = base_body();
    repeated["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "user", "content": "t0"}
    ]);

    let c_one = assert_parity(&app, &one, "1 ターン").await;
    let c_two = assert_parity(&app, &two, "2 ターン").await;
    let c_three = assert_parity(&app, &three, "3 ターン").await;
    let c_blocks = assert_parity(&app, &blocks, "block 配列の履歴").await;
    let c_blocks_eq = assert_parity(&app, &blocks_equivalent, "block と同本文の文字列").await;
    let c_five = assert_parity(&app, &five, "5 ターン").await;
    let c_repeated = assert_parity(&app, &repeated, "同一本文の 2 メッセージ").await;

    assert!(c_two > c_one, "2 ターン目が count に反映されていない");
    assert!(c_three > c_two, "3 ターン目が count に反映されていない");
    assert!(c_five > c_three, "5 ターンが count に反映されていない");
    assert_eq!(
        c_blocks, c_blocks_eq,
        "同じ本文の block 配列と文字列で count が違う"
    );
    assert!(
        c_repeated > c_one,
        "同一本文の繰り返しが重複除去されている (1 件={c_one}, 2 件={c_repeated})"
    );
    // 同一入力は決定的。
    assert_eq!(count_tokens(&app, &five).await, c_five, "count が非決定的");
}

// ---------------------------------------------------------------------------
// 3. tool 定義: 有無 / 件数 / description 欠落 / tool_choice
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_with_tool_definitions() {
    let app = app();

    let without = base_body();

    let mut one_tool = base_body();
    one_tool["tools"] = json!([{
        "name": "t3",
        "description": "t4",
        "input_schema": {"type": "object", "properties": {}}
    }]);

    let mut two_tools = base_body();
    two_tools["tools"] = tool_defs();

    let mut no_description = base_body();
    no_description["tools"] = json!([{
        "name": "t3",
        "input_schema": {"type": "object", "properties": {}}
    }]);

    let mut choice_none = two_tools.clone();
    choice_none["tool_choice"] = json!("none");

    let mut choice_auto = two_tools.clone();
    choice_auto["tool_choice"] = json!("auto");

    let mut choice_any = two_tools.clone();
    choice_any["tool_choice"] = json!("any");

    let mut choice_named = two_tools.clone();
    choice_named["tool_choice"] = json!({"type": "tool", "name": "t3"});

    let c_without = assert_parity(&app, &without, "tools 無し").await;
    let c_one = assert_parity(&app, &one_tool, "tools 1 件").await;
    let c_two = assert_parity(&app, &two_tools, "tools 2 件").await;
    let c_no_desc = assert_parity(&app, &no_description, "description 無し").await;
    let c_none = assert_parity(&app, &choice_none, "tool_choice none").await;
    let c_auto = assert_parity(&app, &choice_auto, "tool_choice auto").await;
    let c_any = assert_parity(&app, &choice_any, "tool_choice any").await;
    let c_named = assert_parity(&app, &choice_named, "tool_choice named").await;

    assert!(c_one > c_without, "tool 定義が count に反映されていない");
    assert!(c_two > c_one, "2 件目の tool が count に反映されていない");
    assert!(
        c_no_desc < c_one,
        "description 欠落が count に反映されていない"
    );
    assert_eq!(
        c_none, c_without,
        "tool_choice none が tools を非公開にしていない"
    );
    // auto / any / named は tools を同じ形で見せる (拘束デコードは count に影響しない)。
    assert_eq!(c_auto, c_two, "auto の count が tools 有りと違う");
    assert_eq!(c_any, c_two, "any の count が auto と違う");
    assert_eq!(c_named, c_two, "named の count が auto と違う");
}

// ---------------------------------------------------------------------------
// 4. tool_use / tool_result を含む履歴
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_with_tool_use_and_result_history() {
    let app = app();

    let mut simple = base_body();
    simple["tools"] = tool_defs();
    simple["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"},
        {"role": "user", "content": "t2"}
    ]);

    let mut with_tool_round = base_body();
    with_tool_round["tools"] = tool_defs();
    with_tool_round["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "t1"},
            {"type": "tool_use", "id": "toolu_3309a", "name": "t3", "input": {"x": "t5"}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_3309a", "content": "t6"}
        ]},
        {"role": "assistant", "content": "t7"},
        {"role": "user", "content": "t8"}
    ]);

    let c_simple = assert_parity(&app, &simple, "tool 履歴なし").await;
    let c_tool = assert_parity(&app, &with_tool_round, "tool_use/tool_result 履歴").await;
    assert!(
        c_tool > c_simple,
        "tool_use/tool_result 履歴が count に反映されていない (simple={c_simple}, tool={c_tool})"
    );
}

// ---------------------------------------------------------------------------
// 5. サンプリング系パラメータは count に影響しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn count_is_invariant_to_sampling_params() {
    let app = app();

    let mut base = base_body();
    base["system"] = json!("t1 t2");
    base["tools"] = tool_defs();
    base["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"},
        {"role": "user", "content": "t2"}
    ]);
    let baseline = assert_parity(&app, &base, "基準").await;

    let variants: Vec<(&str, Value, Value)> = vec![
        ("max_tokens 1", json!("max_tokens"), json!(1)),
        ("max_tokens 64", json!("max_tokens"), json!(64)),
        (
            "max_completion_tokens",
            json!("max_completion_tokens"),
            json!(16),
        ),
        ("temperature 0.7", json!("temperature"), json!(0.7)),
        ("top_p 0.5", json!("top_p"), json!(0.5)),
        ("top_k 10", json!("top_k"), json!(10)),
        ("stop_sequences", json!("stop_sequences"), json!(["t9"])),
        (
            "repetition_penalty",
            json!("repetition_penalty"),
            json!(1.1),
        ),
        ("frequency_penalty", json!("frequency_penalty"), json!(0.5)),
        ("presence_penalty", json!("presence_penalty"), json!(0.5)),
        (
            "no_repeat_ngram_size",
            json!("no_repeat_ngram_size"),
            json!(2),
        ),
    ];

    for (label, key, value) in variants {
        let mut body = base.clone();
        let k = key.as_str().unwrap().to_string();
        body[k] = value;
        let n = assert_parity(&app, &body, label).await;
        assert_eq!(n, baseline, "{label}: count がサンプリング設定で変わった");
    }
}
