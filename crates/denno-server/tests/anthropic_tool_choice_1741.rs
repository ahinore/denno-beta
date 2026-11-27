//! task 1741: Anthropic `tool_choice` の全モード監査 (`/v1/messages` と
//! `/v1/messages/count_tokens` のパリティ)。
//!
//! 対象: `{"type":"auto"}` / `{"type":"any"}` / `{"type":"none"}` /
//! `{"type":"tool","name":"..."}` / 未指定 / `null` / 不正値。
//!
//! 固定する契約:
//!
//! 1. 未指定 / `null` / `{"type":"auto"}` / `"auto"` は同一 (Anthropic の
//!    既定は auto。`null` は未指定と同じに落ちる)
//! 2. 文字列形 (`"auto"` 等) とオブジェクト形 (`{"type":"auto"}`) は同一
//!    (文字列形は denno の寛容な受け入れ。OpenAI 由来のクライアント向け)
//! 3. `none` は tools をプロンプトから外し、抽出もしない。**stream でも
//!    tool_use block を作らない** (非 stream と同じ生テキスト)
//! 4. `any` は定義済み全ツール名へ拘束デコードする (定義外の名前はマスク)
//! 5. `{"type":"tool","name":X}` は X のみを許容名にする。未定義名・空名・
//!    非文字列名は 400
//! 6. 不正値は 400 `invalid_request_error`。`/v1/messages` と
//!    `/v1/messages/count_tokens` で status と本文が完全一致し、`stream:true`
//!    でも SSE ではなく同じ JSON 400
//! 7. tools 無し (`未指定` / `null` / `[]`) での tool_choice は 400
//!    (未指定 / null の tool_choice は tools 無しでも通常生成)
//! 8. 検証順は決定的 (model → messages → tools 有無 → tool_choice 構文 →
//!    tools 定義 → 名前存在) で両端点が同じ
//! 9. 各モードで stream / 非 stream の (stop_reason, 本文, tool_use blocks) が一致
//! 10. 同一リクエストの再送は決定的 (id を除いて同一)
//!
//! fixture は `tests/anthropic_parity_976.rs` と同一 (ScriptModel + tool 語彙)。
//! ScriptModel は 1 セッション専用なので、比較の各辺で app を作り直す。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer, ScriptModel, TOOL_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// app / HTTP 補助
// ---------------------------------------------------------------------------

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn app_from_engine(engine: Engine) -> Router {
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

/// ScriptModel + 標準 tool トークナイザ。`fallback` はマスク時の第 2 候補。
fn script_app(script: Vec<u32>, fallback: u32) -> Router {
    script_app_with(tool_tokenizer().unwrap(), script, fallback)
}

fn script_app_with(tok: DennoTokenizer, script: Vec<u32>, fallback: u32) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, fallback)),
        tok,
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

/// `tools[]` を chat template に描く最小トークナイザ (tools 1 件 = 1 トークン)。
///
/// 標準 `tool_tokenizer()` のテンプレートは tools を無視するため、`none` が
/// tools をプロンプトから外したことを `usage.input_tokens` で観測できない。
fn tools_aware_tokenizer() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for (piece, id) in TOOL_VOCAB {
        vocab.insert((*piece).to_string(), json!(id));
    }
    vocab.insert("[UNK]".to_string(), json!(33));
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
    });
    let template = "{%- for t in tools %}t0 {{ t.function.name }} {% endfor %}t1";
    DennoTokenizer::from_json_str(&tok_json.to_string(), Some(template.to_string()))
        .expect("tools-aware testutil tokenizer")
}

async fn post_raw(app: &Router, path: &str, body: &Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post_json(app: &Router, path: &str, body: &Value) -> (StatusCode, Value) {
    let (status, text) = post_raw(app, path, body).await;
    let v = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v)
}

fn sse_events(text: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] != "ping" {
                out.push(v);
            }
        }
    }
    out
}

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

async fn stream(app: &Router, mut body: Value) -> Vec<Value> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    sse_events(&text)
}

// ---------------------------------------------------------------------------
// 応答の形 (id を除いて比較可能にする)
// ---------------------------------------------------------------------------

/// `id` (message / tool_use) は毎回変わるので落とす。
fn normalized(v: &Value) -> Value {
    let mut v = v.clone();
    if let Some(o) = v.as_object_mut() {
        o.remove("id");
    }
    if let Some(blocks) = v["content"].as_array_mut() {
        for b in blocks {
            if let Some(o) = b.as_object_mut() {
                o.remove("id");
            }
        }
    }
    v
}

/// 非ストリーム応答 → (stop_reason, 本文, [(name, input)])。
fn ns_shape(v: &Value) -> (String, String, Vec<(String, Value)>) {
    let stop = v["stop_reason"].as_str().unwrap_or_default().to_string();
    let mut text = String::new();
    let mut calls = Vec::new();
    for b in v["content"].as_array().cloned().unwrap_or_default() {
        match b["type"].as_str() {
            Some("text") => text.push_str(b["text"].as_str().unwrap_or_default()),
            Some("tool_use") => calls.push((
                b["name"].as_str().unwrap_or_default().to_string(),
                b["input"].clone(),
            )),
            _ => {}
        }
    }
    (stop, text, calls)
}

/// SSE イベント列 → 同じ 3 つ組。
fn st_shape(events: &[Value]) -> (String, String, Vec<(String, Value)>) {
    let mut text = String::new();
    let mut names: BTreeMap<u64, String> = BTreeMap::new();
    let mut partials: BTreeMap<u64, String> = BTreeMap::new();
    let mut stop = String::new();
    for e in events {
        match e["type"].as_str() {
            Some("content_block_start") => {
                if e["content_block"]["type"] == "tool_use" {
                    let i = e["index"].as_u64().expect("index が無い");
                    names.insert(
                        i,
                        e["content_block"]["name"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                    );
                }
            }
            Some("content_block_delta") => {
                if e["delta"]["type"] == "text_delta" {
                    text.push_str(e["delta"]["text"].as_str().unwrap_or_default());
                }
                if e["delta"]["type"] == "input_json_delta" {
                    let i = e["index"].as_u64().expect("index が無い");
                    partials
                        .entry(i)
                        .or_default()
                        .push_str(e["delta"]["partial_json"].as_str().unwrap_or_default());
                }
            }
            Some("message_delta") => {
                if let Some(s) = e["delta"]["stop_reason"].as_str() {
                    stop = s.to_string();
                }
            }
            _ => {}
        }
    }
    let calls = names
        .into_iter()
        .map(|(i, n)| {
            let input = partials
                .remove(&i)
                .and_then(|p| serde_json::from_str(&p).ok())
                .unwrap_or(Value::Null);
            (n, input)
        })
        .collect();
    (stop, text, calls)
}

/// 同じ script / body を非ストリームとストリームの両方で流す。
async fn both_shapes(
    script: Vec<u32>,
    fallback: u32,
    body: Value,
) -> (
    (String, String, Vec<(String, Value)>),
    (String, String, Vec<(String, Value)>),
) {
    let ns = ns_shape(&nonstream(&script_app(script.clone(), fallback), body.clone()).await);
    let st = st_shape(&stream(&script_app(script, fallback), body).await);
    (ns, st)
}

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn tools_json() -> Value {
    json!([
        {
            "name": "get_weather",
            "description": "Get current weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        },
        {
            "name": "run_tool",
            "description": "Run a tool",
            "input_schema": {"type": "object", "properties": {}}
        }
    ])
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn body_with_tools(choice: Option<Value>) -> Value {
    let mut body = base_body();
    body["tools"] = tools_json();
    if let Some(c) = choice {
        body["tool_choice"] = c;
    }
    body
}

/// 完全な tool_call block 1 個 + eos (`</tool_call>` 付き = 抽出対象)。
fn block_script(name: &str) -> Vec<u32> {
    [
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        name,
        ">",
        "Ċ",
        "<parameter=",
        "city",
        ">",
        "Ċ",
        "Tokyo",
        "Ċ",
        "</parameter>",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect()
}

fn plain_script() -> Vec<u32> {
    ["Checking.", "eos"].iter().map(|p| tid(p)).collect()
}

/// Anthropic の 400 封筒の共通検査 (`param` キーは載らない)。
fn assert_invalid_request(status: StatusCode, v: &Value, case: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
    assert_eq!(v["type"], "error", "{case}: body = {v}");
    assert_eq!(
        v["error"]["type"], "invalid_request_error",
        "{case}: body = {v}"
    );
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{case}: message が空: {v}"
    );
    assert!(
        v["error"].get("param").is_none(),
        "{case}: Anthropic 封筒に param が載った: {v}"
    );
}

fn message_contains(v: &Value, needle: &str) -> bool {
    v["error"]["message"]
        .as_str()
        .is_some_and(|m| m.contains(needle))
}

// ---------------------------------------------------------------------------
// 1. 未指定 / null / auto は同一
// ---------------------------------------------------------------------------

#[tokio::test]
async fn omitted_null_and_auto_are_equivalent() {
    let variants: Vec<(&str, Option<Value>)> = vec![
        ("未指定", None),
        ("null", Some(Value::Null)),
        ("文字列 auto", Some(json!("auto"))),
        ("オブジェクト auto", Some(json!({"type": "auto"}))),
    ];
    let mut baseline: Option<Value> = None;
    for (case, choice) in variants {
        let body = body_with_tools(choice);
        let v = nonstream(&script_app(block_script("get_weather"), tid("t0")), body).await;
        assert_eq!(v["stop_reason"], "tool_use", "{case}: {v}");
        let shape = ns_shape(&v);
        assert_eq!(shape.2.len(), 1, "{case}: {v}");
        assert_eq!(shape.2[0].0, "get_weather", "{case}: {v}");
        let n = normalized(&v);
        match &baseline {
            None => baseline = Some(n),
            Some(b) => assert_eq!(b, &n, "{case}: auto と応答が違う"),
        }
    }
}

#[tokio::test]
async fn null_without_tools_is_not_rejected() {
    // tool_choice: null は「未指定」に落ちるので、tools 無しでも 400 にしない。
    let mut body = base_body();
    body["tool_choice"] = Value::Null;
    let (status, v) = post_json(&script_app(plain_script(), tid("t0")), "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    assert_eq!(v["stop_reason"], "end_turn");
}

// ---------------------------------------------------------------------------
// 2. 文字列形 == オブジェクト形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn string_and_object_forms_agree() {
    for mode in ["auto", "none", "any"] {
        let script = block_script("get_weather");
        let v_str = nonstream(
            &script_app(script.clone(), tid("t0")),
            body_with_tools(Some(json!(mode))),
        )
        .await;
        let v_obj = nonstream(
            &script_app(script, tid("t0")),
            body_with_tools(Some(json!({"type": mode}))),
        )
        .await;
        assert_eq!(
            normalized(&v_str),
            normalized(&v_obj),
            "mode={mode}: 文字列形とオブジェクト形が違う"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 未知の追加フィールドは無視される (Anthropic の disable_parallel_tool_use 等)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn extra_object_fields_are_ignored() {
    for (plain, extra) in [
        (
            json!({"type": "auto"}),
            json!({"type": "auto", "disable_parallel_tool_use": true}),
        ),
        (
            json!({"type": "any"}),
            json!({"type": "any", "disable_parallel_tool_use": false}),
        ),
        (
            json!({"type": "tool", "name": "get_weather"}),
            json!({"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}),
        ),
    ] {
        let a = nonstream(
            &script_app(block_script("get_weather"), tid("t0")),
            body_with_tools(Some(plain)),
        )
        .await;
        let b = nonstream(
            &script_app(block_script("get_weather"), tid("t0")),
            body_with_tools(Some(extra.clone())),
        )
        .await;
        assert_eq!(
            normalized(&a),
            normalized(&b),
            "追加フィールドで挙動が変わった: {extra}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. none は tools を隠し、抽出もしない (count_tokens と usage の両方)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn none_hides_tools_from_prompt_and_skips_extraction() {
    let prompt_tokens = |body: Value| async move {
            let app =
                script_app_with(tools_aware_tokenizer(), block_script("get_weather"), tid("t0"));
            let v = nonstream(&app, body).await;
            (
                v["usage"]["input_tokens"].as_u64().expect("input_tokens が無い"),
                v,
            )
    };

    let (no_tools, _) = prompt_tokens(base_body()).await;
    let (auto, v_auto) = prompt_tokens(body_with_tools(Some(json!({"type": "auto"})))).await;
    let (none, v_none) = prompt_tokens(body_with_tools(Some(json!({"type": "none"})))).await;

    assert!(
        auto > no_tools,
        "tools 2 件がプロンプトに届いていない (auto={auto}, no_tools={no_tools})"
    );
    assert_eq!(
        none, no_tools,
        "tool_choice=none が tools をプロンプトから外していない (none={none}, no_tools={no_tools})"
    );

    // auto は抽出する。
    assert_eq!(ns_shape(&v_auto).0, "tool_use");
    assert_eq!(ns_shape(&v_auto).2.len(), 1);

    // none は生テキストのまま (stop_reason end_turn・tool_use block なし)。
    let (stop, text, calls) = ns_shape(&v_none);
    assert_eq!(stop, "end_turn", "none なのに stop_reason が {stop}");
    assert!(calls.is_empty(), "none なのに tool_use block が出た: {calls:?}");
    assert!(
        text.contains("<tool_call>") && text.contains("</tool_call>"),
        "none で生の block が本文に残っていない: {text:?}"
    );
}

#[tokio::test]
async fn none_stream_does_not_emit_tool_use_blocks() {
    // 監査の要点: 非ストリームは tools_active=false で抽出しない。stream も
    // 同じでなければならない (同じ入力で tool_use と生テキストに分かれるのは
    // パリティ違反)。
    let (ns, st) = both_shapes(
        block_script("get_weather"),
        tid("t0"),
        body_with_tools(Some(json!({"type": "none"}))),
    )
    .await;
    assert_eq!(ns.0, "end_turn", "ns = {ns:?}");
    assert_eq!(st.0, "end_turn", "st = {st:?}");
    assert!(ns.2.is_empty(), "ns = {ns:?}");
    assert!(st.2.is_empty(), "stream が none でも tool_use を出した: {st:?}");
    assert_eq!(ns.1, st.1, "none で本文が stream / 非 stream で違う");
    assert!(
        st.1.contains("<tool_call>"),
        "none の stream 本文に生 block が無い: {:?}",
        st.1
    );
}

// ---------------------------------------------------------------------------
// 5. count_tokens が全モードで同じ正規化を通る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn count_tokens_tracks_every_mode() {
    let count = |body: Value| async move {
            let app = script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0"));
            let (status, v) = post_json(&app, "/v1/messages/count_tokens", &body).await;
            assert_eq!(status, StatusCode::OK, "body = {v}");
            v["input_tokens"].as_u64().expect("input_tokens が無い")
    };

    let c_no_tools = count(base_body()).await;
    let c_auto = count(body_with_tools(Some(json!({"type": "auto"})))).await;
    let c_any = count(body_with_tools(Some(json!({"type": "any"})))).await;
    let c_named = count(body_with_tools(Some(json!({
        "type": "tool", "name": "get_weather"
    }))))
    .await;
    let c_none = count(body_with_tools(Some(json!({"type": "none"})))).await;
    let c_none_str = count(body_with_tools(Some(json!("none")))).await;

    assert!(c_auto > c_no_tools, "auto={c_auto}, no_tools={c_no_tools}");
    assert_eq!(c_any, c_auto, "any と auto でプロンプトが違う");
    assert_eq!(c_named, c_auto, "tool 指定でプロンプトが違う");
    assert_eq!(c_none, c_no_tools, "none が tools を隠していない");
    assert_eq!(c_none_str, c_no_tools, "文字列 none が tools を隠していない");

    // 生成経路の usage.input_tokens と一致する (P805 の契約)。
    let v = nonstream(
        &script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0")),
        body_with_tools(Some(json!({"type": "none"}))),
    )
    .await;
    assert_eq!(
        v["usage"]["input_tokens"].as_u64().unwrap(),
        c_none,
        "none で count_tokens と usage.input_tokens が不一致"
    );
    let v = nonstream(
        &script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0")),
        body_with_tools(Some(json!({"type": "any"}))),
    )
    .await;
    assert_eq!(
        v["usage"]["input_tokens"].as_u64().unwrap(),
        c_any,
        "any で count_tokens と usage.input_tokens が不一致"
    );
}

// ---------------------------------------------------------------------------
// 6. {"type":"tool","name":X} は X のみを許容名にする
// ---------------------------------------------------------------------------

#[tokio::test]
async fn named_choice_forces_the_named_tool_on_both_paths() {
    // モデルは run_tool を書こうとするが、指定は get_weather。
    // 拘束デコードが名前を差し替える (fallback = get_weather)。
    let (ns, st) = both_shapes(
        block_script("run_tool"),
        tid("get_weather"),
        body_with_tools(Some(json!({"type": "tool", "name": "get_weather"}))),
    )
    .await;
    assert_eq!(ns.0, "tool_use", "ns = {ns:?}");
    assert_eq!(st.0, "tool_use", "st = {st:?}");
    assert_eq!(ns.2.len(), 1, "ns = {ns:?}");
    assert_eq!(ns.2[0].0, "get_weather", "マスクされていない: {ns:?}");
    assert_eq!(st.2, ns.2, "stream / 非 stream で拘束結果が違う");
    assert_eq!(ns.1, st.1, "本文が違う");
}

#[tokio::test]
async fn named_choice_allows_compliant_output_unchanged() {
    // スクリプトが指定名に準拠していれば、拘束ありでも出力は同一。
    let a = nonstream(
        &script_app(block_script("get_weather"), tid("t0")),
        body_with_tools(Some(json!({"type": "auto"}))),
    )
    .await;
    let b = nonstream(
        &script_app(block_script("get_weather"), tid("t0")),
        body_with_tools(Some(json!({"type": "tool", "name": "get_weather"}))),
    )
    .await;
    assert_eq!(normalized(&a), normalized(&b));
}

// ---------------------------------------------------------------------------
// 7. any は定義済み全ツール名へ拘束する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn any_masks_names_outside_the_declared_tools() {
    // tools は get_weather だけ。スクリプトは run_tool を出そうとする。
    let mut body = base_body();
    body["tools"] = json!([{
        "name": "get_weather",
        "description": "Get current weather",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
    }]);
    body["tool_choice"] = json!({"type": "any"});

    let (ns, st) = both_shapes(block_script("run_tool"), tid("get_weather"), body).await;
    assert_eq!(ns.2.len(), 1, "ns = {ns:?}");
    assert_eq!(
        ns.2[0].0, "get_weather",
        "any が定義外の名前をマスクしていない: {ns:?}"
    );
    assert_eq!(st.2, ns.2, "stream / 非 stream で拘束結果が違う");
}

#[tokio::test]
async fn any_with_compliant_script_is_bit_identical_to_auto() {
    let a = nonstream(
        &script_app(block_script("run_tool"), tid("t0")),
        body_with_tools(Some(json!({"type": "auto"}))),
    )
    .await;
    let b = nonstream(
        &script_app(block_script("run_tool"), tid("t0")),
        body_with_tools(Some(json!({"type": "any"}))),
    )
    .await;
    assert_eq!(normalized(&a), normalized(&b));
    assert_eq!(ns_shape(&b).2[0].0, "run_tool");
}

#[tokio::test]
async fn any_without_any_block_runs_to_max_tokens() {
    // 拘束は `<tool_call>` の出現を監視して効く。モデルが一度もその
    // リテラルを出さない場合、EOS が未充足の間マスクされるため max_tokens まで
    // 走る (Anthropic の any は「必ず呼ばせる」なのでこれは既知の差)。
    let mut body = body_with_tools(Some(json!({"type": "any"})));
    body["max_tokens"] = json!(16);
    let (ns, st) = both_shapes(plain_script(), tid("t0"), body).await;
    assert_eq!(ns.0, "max_tokens", "ns = {ns:?}");
    assert_eq!(st.0, "max_tokens", "st = {st:?}");
    assert!(ns.2.is_empty(), "ns = {ns:?}");
    assert!(st.2.is_empty(), "st = {st:?}");
    assert_eq!(ns.1, st.1);
    assert!(ns.1.starts_with("Checking."), "本文 = {:?}", ns.1);
}

// ---------------------------------------------------------------------------
// 8. 不正値: 400 で両端点が完全一致、stream でも JSON 400
// ---------------------------------------------------------------------------

fn invalid_choices() -> Vec<(&'static str, Value)> {
    vec![
        ("未知の文字列", json!("sometimes")),
        ("空文字列", json!("")),
        ("大文字", json!("AUTO")),
        ("OpenAI の required 文字列", json!("required")),
        ("数値", json!(1)),
        ("真偽値", json!(true)),
        ("配列", json!(["auto"])),
        ("空 object (type 無し)", json!({})),
        ("type が数値", json!({"type": 5})),
        ("type が null", json!({"type": Value::Null})),
        ("type が未知", json!({"type": "bogus"})),
        ("OpenAI の function 形", json!({"type": "function"})),
        (
            "OpenAI の function 形 (name 付き)",
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ),
        ("type=tool で name 無し", json!({"type": "tool"})),
        (
            "type=tool で name が null",
            json!({"type": "tool", "name": Value::Null}),
        ),
        (
            "type=tool で name が数値",
            json!({"type": "tool", "name": 7}),
        ),
        ("type=tool で name が空", json!({"type": "tool", "name": ""})),
        (
            "type=tool で未定義名",
            json!({"type": "tool", "name": "nope"}),
        ),
        (
            "type=tool で前後空白付きの既存名",
            json!({"type": "tool", "name": " get_weather"}),
        ),
    ]
}

#[tokio::test]
async fn invalid_choices_are_400_identically_on_both_endpoints() {
    for (case, choice) in invalid_choices() {
        let body = body_with_tools(Some(choice.clone()));
        let app = script_app(plain_script(), tid("t0"));
        let (s_msg, v_msg) = post_json(&app, "/v1/messages", &body).await;
        let (s_cnt, v_cnt) = post_json(&app, "/v1/messages/count_tokens", &body).await;

        assert_invalid_request(s_msg, &v_msg, case);
        assert_eq!(
            s_cnt, s_msg,
            "{case}: status が端点で違う (messages={s_msg}, count_tokens={s_cnt})"
        );
        assert_eq!(v_cnt, v_msg, "{case}: エラー本文が端点で違う");

        // stream:true でも検証は生成前に走るので、SSE ではなく同じ JSON 400。
        let mut sbody = body.clone();
        sbody["stream"] = json!(true);
        let (s_st, text) = post_raw(&app, "/v1/messages", &sbody).await;
        assert_eq!(s_st, StatusCode::BAD_REQUEST, "{case}: stream text = {text}");
        let v_st: Value = serde_json::from_str(&text)
            .unwrap_or_else(|_| panic!("{case}: stream の 400 が JSON ではない: {text}"));
        assert_eq!(v_st, v_msg, "{case}: stream と非 stream でエラー本文が違う");
    }
}

// ---------------------------------------------------------------------------
// 9. tools 無しでの tool_choice は 400 (tool_choice 未指定 / null は OK)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_choice_without_tools_is_400_for_every_tools_shape() {
    let tools_shapes: Vec<(&str, Option<Value>)> = vec![
        ("tools 未指定", None),
        ("tools=null", Some(Value::Null)),
        ("tools=[]", Some(json!([]))),
    ];
    let choices: Vec<(&str, Value)> = vec![
        ("auto", json!({"type": "auto"})),
        ("none", json!({"type": "none"})),
        ("any", json!({"type": "any"})),
        (
            "名前指定",
            json!({"type": "tool", "name": "get_weather"}),
        ),
    ];
    for (tname, tools) in &tools_shapes {
        for (cname, choice) in &choices {
            let mut body = base_body();
            if let Some(t) = tools {
                body["tools"] = t.clone();
            }
            body["tool_choice"] = choice.clone();
            let app = script_app(plain_script(), tid("t0"));
            let (status, v) = post_json(&app, "/v1/messages", &body).await;
            assert_invalid_request(status, &v, &format!("{tname} + {cname}"));
            assert!(
                message_contains(&v, "only allowed when tools are provided"),
                "{tname} + {cname}: body = {v}"
            );
            // count_tokens も同じ本文。
            let (s_cnt, v_cnt) = post_json(&app, "/v1/messages/count_tokens", &body).await;
            assert_eq!(s_cnt, status);
            assert_eq!(v_cnt, v, "{tname} + {cname}: 端点で本文が違う");
        }
        // tool_choice 未指定 / null は tools が空でも通常生成。
        for choice in [None, Some(Value::Null)] {
            let mut body = base_body();
            if let Some(t) = tools {
                body["tools"] = t.clone();
            }
            if let Some(c) = choice {
                body["tool_choice"] = c;
            }
            let app = script_app(plain_script(), tid("t0"));
            let (status, v) = post_json(&app, "/v1/messages", &body).await;
            assert_eq!(status, StatusCode::OK, "{tname}: body = {v}");
            assert_eq!(v["stop_reason"], "end_turn", "{tname}: body = {v}");
        }
    }
}

// ---------------------------------------------------------------------------
// 10. 検証順 (決定的・両端点で同じ)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn validation_order_is_deterministic() {
    let check = |body: Value, want_status: StatusCode, needle: &'static str| {
        let app = script_app(plain_script(), tid("t0"));
        async move {
            let (s_msg, v_msg) = post_json(&app, "/v1/messages", &body).await;
            let (s_cnt, v_cnt) = post_json(&app, "/v1/messages/count_tokens", &body).await;
            assert_eq!(s_msg, want_status, "body = {v_msg}");
            assert_eq!(s_cnt, want_status, "count_tokens: body = {v_cnt}");
            assert_eq!(v_cnt, v_msg, "端点で本文が違う");
            assert!(
                message_contains(&v_msg, needle),
                "メッセージに {needle:?} が無い: {v_msg}"
            );
        }
    };

    // (a) 未知モデルが最優先 (404 not_found_error)。
    let mut body = body_with_tools(Some(json!("bogus")));
    body["model"] = json!("no-such-model");
    let app = script_app(plain_script(), tid("t0"));
    let (s_msg, v_msg) = post_json(&app, "/v1/messages", &body).await;
    assert_eq!(s_msg, StatusCode::NOT_FOUND);
    assert_eq!(v_msg["error"]["type"], "not_found_error");
    let (s_cnt, v_cnt) = post_json(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!(s_cnt, StatusCode::NOT_FOUND);
    assert_eq!(v_cnt, v_msg);

    // (b) messages 空が tool_choice より先。
    let mut body = body_with_tools(Some(json!("bogus")));
    body["messages"] = json!([]);
    check(body, StatusCode::BAD_REQUEST, "at least one message").await;

    // (c) tools が空なら、値の妥当性より「tools が無い」が先。
    let mut body = base_body();
    body["tool_choice"] = json!("bogus");
    check(body, StatusCode::BAD_REQUEST, "only allowed when tools are provided").await;

    // (d) tools 有り + 不正値は構文エラー。
    check(
        body_with_tools(Some(json!("bogus"))),
        StatusCode::BAD_REQUEST,
        "unsupported value",
    )
    .await;

    // (e) 監査メモ: Anthropic 経路は tool_choice の構文検証が tools 定義の
    //     検証より先 (OpenAI 経路とは順序が逆)。ここでは現行順を固定する。
    let mut body = base_body();
    body["tools"] = json!([{"name": " ", "input_schema": {"type": "object"}}]);
    body["tool_choice"] = json!("bogus");
    check(body, StatusCode::BAD_REQUEST, "unsupported value").await;

    // (f) 構文が正しければ tools 定義エラーが出る。
    let mut body = base_body();
    body["tools"] = json!([{"name": " ", "input_schema": {"type": "object"}}]);
    body["tool_choice"] = json!({"type": "auto"});
    check(body, StatusCode::BAD_REQUEST, "tools[].name").await;

    // (g) 名前の存在検証は tools 定義の後。
    check(
        body_with_tools(Some(json!({"type": "tool", "name": "nope"}))),
        StatusCode::BAD_REQUEST,
        "is not defined in tools",
    )
    .await;
}

// ---------------------------------------------------------------------------
// 11. 全モードの stream / 非 stream パリティ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_and_non_stream_agree_in_every_mode() {
    let modes: Vec<(&str, Option<Value>, &str, &str)> = vec![
        ("未指定", None, "tool_use", "get_weather"),
        ("auto", Some(json!({"type": "auto"})), "tool_use", "get_weather"),
        ("none", Some(json!({"type": "none"})), "end_turn", ""),
        ("any", Some(json!({"type": "any"})), "tool_use", "get_weather"),
        (
            "名前指定",
            Some(json!({"type": "tool", "name": "get_weather"})),
            "tool_use",
            "get_weather",
        ),
    ];
    for (mode, choice, want_stop, want_name) in modes {
        let (ns, st) = both_shapes(
            block_script("get_weather"),
            tid("t0"),
            body_with_tools(choice),
        )
        .await;
        assert_eq!(ns.0, st.0, "mode={mode}: stop_reason が違う ({ns:?} vs {st:?})");
        assert_eq!(ns.1, st.1, "mode={mode}: 本文が違う");
        assert_eq!(
            ns.2.len(),
            st.2.len(),
            "mode={mode}: tool_use の数が違う ({ns:?} vs {st:?})"
        );
        assert_eq!(ns.2, st.2, "mode={mode}: tool_use block が違う");
        assert_eq!(ns.0, want_stop, "mode={mode}: {ns:?}");
        if want_name.is_empty() {
            assert!(ns.2.is_empty(), "mode={mode}: {ns:?}");
        } else {
            assert_eq!(ns.2.len(), 1, "mode={mode}: {ns:?}");
            assert_eq!(ns.2[0].0, want_name, "mode={mode}: {ns:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// 12. 再送の決定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_requests_are_deterministic() {
    for (mode, choice) in [
        ("auto", json!({"type": "auto"})),
        ("any", json!({"type": "any"})),
        ("none", json!({"type": "none"})),
        ("名前指定", json!({"type": "tool", "name": "get_weather"})),
    ] {
        let body = body_with_tools(Some(choice));
        let a = nonstream(&script_app(block_script("get_weather"), tid("t0")), body.clone()).await;
        let b = nonstream(&script_app(block_script("get_weather"), tid("t0")), body).await;
        assert_eq!(normalized(&a), normalized(&b), "mode={mode}: 再送で応答が変わった");
    }
}
