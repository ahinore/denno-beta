//! task 1736: OpenAI `POST /v1/chat/completions` の `tool_choice` 全モード監査。
//!
//! 対象は `auto` / `none` / `required` / `{"type":"function",...}` / 未指定 /
//! `null` / 不正値。ストリームと非ストリームの両方で次を固定する:
//!
//! 1. `null` は未指定と同一 (どちらも `ToolChoice::Auto`)
//! 2. 文字列形とオブジェクト形 (`{"type":"auto"|"none"|"required"}`) が同一
//! 3. `none` は tools をプロンプトから外し、抽出もしない (本文は生の block のまま)
//! 4. 不正値は全て 400 `invalid_request_error` + `param: "tool_choice"`。
//!    `stream: true` でも同じ JSON エラー (SSE にはならない)
//! 5. tools 無し (`未指定` / `null` / `[]`) での tool_choice は 400
//! 6. 未定義名・空白のみの名前は 400
//! 7. 各モードで stream / 非 stream の (finish_reason, 本文, tool_calls) が一致
//! 8. 同一リクエストの再送は決定的 (id / created を除いて同一)
//! 9. 400 の優先順位 (max_tokens → tool_choice 構文 → tools 定義 → 名前存在) が決定的
//!
//! `denno-engine` の tool 用ダミー (`ScriptModel` + ByteLevel トークナイザ) を使う。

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
// スクリプト / アプリ構築
// ---------------------------------------------------------------------------

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 完全な tool_call block 1 個 (`city=Tokyo`) + eos。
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

/// tool_call を出さない素の本文。
fn plain_script() -> Vec<u32> {
    ["Checking.", "eos"].iter().map(|p| tid(p)).collect()
}

fn state_app(engine: Engine) -> Router {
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

fn script_app(script: Vec<u32>) -> Router {
    script_app_with(tool_tokenizer().unwrap(), script)
}

fn script_app_with(tok: DennoTokenizer, script: Vec<u32>) -> Router {
    let model = ScriptModel::new(script, tid("t1"));
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
    state_app(engine)
}

/// `tools[]` を chat template に描く最小トークナイザ。
///
/// `tool_tokenizer()` のテンプレートは tools を無視するため、tools が
/// プロンプトへ届いたかどうかが `usage.prompt_tokens` に出ない。名前 1 件 =
/// 1 トークンになるテンプレートを被せて、定義数の増減を観測できるようにする。
fn tools_aware_tokenizer() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for (piece, id) in TOOL_VOCAB {
        vocab.insert((*piece).to_string(), json!(id));
    }
    // TOOL_VOCAB の最大 id は 32。未知語は 33 に落とす。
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

// ---------------------------------------------------------------------------
// HTTP 補助
// ---------------------------------------------------------------------------

async fn post(app: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

async fn post_sse(app: &Router, body: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

// ---------------------------------------------------------------------------
// リクエスト / 応答の形
// ---------------------------------------------------------------------------

fn tools_json() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_tool",
                "description": "Run a tool",
                "parameters": {"type": "object", "properties": {}}
            }
        }
    ])
}

fn chat_body(stream: bool, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 48,
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    body
}

/// id / created を落として比較可能にする (どちらも毎回変わる)。
fn normalized(v: &Value) -> Value {
    let mut v = v.clone();
    if let Some(obj) = v.as_object_mut() {
        obj.remove("id");
        obj.remove("created");
    }
    // tool_call の id も毎回変わる (P1016 の乱数 + 単調カウンタ)。
    if let Some(calls) = v["choices"][0]["message"]["tool_calls"].as_array_mut() {
        for c in calls {
            if let Some(o) = c.as_object_mut() {
                o.remove("id");
            }
        }
    }
    v
}

/// 非ストリーム応答から (finish_reason, content, calls[(name, arguments)])。
fn non_stream_shape(v: &Value) -> (String, String, Vec<(String, String)>) {
    let choice = &v["choices"][0];
    let finish = choice["finish_reason"].as_str().unwrap_or_default().to_string();
    let msg = &choice["message"];
    let content = msg["content"].as_str().unwrap_or_default().to_string();
    let calls = msg["tool_calls"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| {
                    (
                        c["function"]["name"].as_str().unwrap_or_default().to_string(),
                        c["function"]["arguments"].as_str().unwrap_or_default().to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    (finish, content, calls)
}

/// SSE 応答から同じ 3 つ組を組み立てる。
fn stream_shape(text: &str) -> (String, String, Vec<(String, String)>) {
    let mut content = String::new();
    let mut names: std::collections::BTreeMap<u64, String> = Default::default();
    let mut args: std::collections::BTreeMap<u64, String> = Default::default();
    let mut finish = String::new();
    for c in &sse_chunks(text) {
        for ch in c["choices"].as_array().cloned().unwrap_or_default() {
            if let Some(t) = ch["delta"]["content"].as_str() {
                content.push_str(t);
            }
            if let Some(tcs) = ch["delta"]["tool_calls"].as_array() {
                for tc in tcs {
                    let idx = tc["index"].as_u64().expect("index が無い");
                    if let Some(n) = tc["function"]["name"].as_str() {
                        names.insert(idx, n.to_string());
                    }
                    if let Some(a) = tc["function"]["arguments"].as_str() {
                        args.entry(idx).or_default().push_str(a);
                    }
                }
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                finish = f.to_string();
            }
        }
    }
    let calls = names
        .into_iter()
        .map(|(i, n)| (n, args.remove(&i).unwrap_or_default()))
        .collect();
    (finish, content, calls)
}

/// 同じ script / body を非ストリームとストリームの両方で流し、形を返す。
async fn both_shapes(
    script: Vec<u32>,
    body: Value,
) -> (
    (String, String, Vec<(String, String)>),
    (String, String, Vec<(String, String)>),
) {
    // ScriptModel は 1 回分の再生なので経路ごとに app を作り直す。
    let app = script_app(script.clone());
    let (status, v) = post(&app, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "non-stream body = {v}");
    let ns = non_stream_shape(&v);
    let app = script_app(script);
    let mut sse_body = body;
    sse_body["stream"] = json!(true);
    let (status, text) = post_sse(&app, sse_body).await;
    assert_eq!(status, StatusCode::OK, "stream text = {text}");
    (ns, stream_shape(&text))
}

/// 400 の共通検査。
fn assert_tool_choice_400(status: StatusCode, v: &Value, case: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{case}: body = {v}");
    assert_eq!(v["error"]["param"], "tool_choice", "{case}: body = {v}");
    assert_eq!(v["error"]["code"], Value::Null, "{case}: body = {v}");
    assert!(
        v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{case}: message が空: {v}"
    );
}

// ---------------------------------------------------------------------------
// 1. null == 未指定
// ---------------------------------------------------------------------------

#[tokio::test]
async fn null_tool_choice_equals_omitted_without_tools() {
    // tools 無しでも null は未指定と同じく受理され、生成結果も同じ。
    let app = script_app(plain_script());
    let (s1, omitted) = post(&app, chat_body(false, None)).await;
    let app = script_app(plain_script());
    let mut body = chat_body(false, None);
    body["tool_choice"] = Value::Null;
    let (s2, explicit_null) = post(&app, body).await;

    assert_eq!(s1, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(
        normalized(&omitted),
        normalized(&explicit_null),
        "tool_choice=null が未指定と違う応答になった"
    );
    assert_eq!(non_stream_shape(&explicit_null).0, "stop");
}

#[tokio::test]
async fn null_tool_choice_equals_auto_with_tools() {
    // tools 有り: null と "auto" はどちらも ToolChoice::Auto。
    let mut body_null = chat_body(false, Some(tools_json()));
    body_null["tool_choice"] = Value::Null;
    let app = script_app(block_script("get_weather"));
    let (s1, v_null) = post(&app, body_null).await;

    let mut body_auto = chat_body(false, Some(tools_json()));
    body_auto["tool_choice"] = json!("auto");
    let app = script_app(block_script("get_weather"));
    let (s2, v_auto) = post(&app, body_auto).await;

    assert_eq!(s1, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(normalized(&v_null), normalized(&v_auto));
    assert_eq!(non_stream_shape(&v_null).0, "tool_calls");
}

// ---------------------------------------------------------------------------
// 2. 文字列形 == オブジェクト形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn object_form_matches_string_form_for_auto_none_required() {
    for (mode, script) in [
        ("auto", block_script("get_weather")),
        ("none", block_script("get_weather")),
        ("required", block_script("get_weather")),
    ] {
        let mut body_str = chat_body(false, Some(tools_json()));
        body_str["tool_choice"] = json!(mode);
        let app = script_app(script.clone());
        let (s1, v_str) = post(&app, body_str).await;

        let mut body_obj = chat_body(false, Some(tools_json()));
        body_obj["tool_choice"] = json!({"type": mode});
        let app = script_app(script);
        let (s2, v_obj) = post(&app, body_obj).await;

        assert_eq!(s1, StatusCode::OK, "mode={mode}: {v_str}");
        assert_eq!(s2, StatusCode::OK, "mode={mode}: {v_obj}");
        assert_eq!(
            normalized(&v_str),
            normalized(&v_obj),
            "mode={mode}: 文字列形とオブジェクト形が違う"
        );
    }
}

#[tokio::test]
async fn object_form_required_is_equivalent_to_any_anthropic_alias() {
    // 監査メモ: OpenAI の "required" はサーバー内部で "any" へ正規化される。
    // Anthropic 由来の {"type":"any"} も同じ結果になる (寛容側の受け入れ)。
    let mut a = chat_body(false, Some(tools_json()));
    a["tool_choice"] = json!({"type": "required"});
    let app = script_app(block_script("get_weather"));
    let (s1, va) = post(&app, a).await;

    let mut b = chat_body(false, Some(tools_json()));
    b["tool_choice"] = json!({"type": "any"});
    let app = script_app(block_script("get_weather"));
    let (s2, vb) = post(&app, b).await;

    assert_eq!(s1, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(normalized(&va), normalized(&vb));
}

// ---------------------------------------------------------------------------
// 3. none は tools を隠し、抽出もしない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn none_hides_tools_from_prompt_and_skips_extraction() {
    let prompt_tokens = |tools: Option<Value>, choice: Option<Value>| {
        let mut body = chat_body(false, tools);
        if let Some(c) = choice {
            body["tool_choice"] = c;
        }
        let app = script_app_with(tools_aware_tokenizer(), block_script("get_weather"));
        async move {
            let (status, v) = post(&app, body).await;
            assert_eq!(status, StatusCode::OK, "body = {v}");
            (v["usage"]["prompt_tokens"].as_u64().unwrap(), v)
        }
    };

    let (no_tools, _) = prompt_tokens(None, None).await;
    let (auto, v_auto) = prompt_tokens(Some(tools_json()), Some(json!("auto"))).await;
    let (none, v_none) = prompt_tokens(Some(tools_json()), Some(json!("none"))).await;

    assert!(
        auto > no_tools,
        "tools 2 件がプロンプトに届いていない (auto={auto}, no_tools={no_tools})"
    );
    assert_eq!(
        none, no_tools,
        "tool_choice=none が tools をプロンプトから外していない (none={none}, no_tools={no_tools})"
    );

    let (finish, content, calls) = non_stream_shape(&v_none);
    assert_eq!(finish, "stop", "none なのに finish_reason が tool_calls");
    assert!(calls.is_empty(), "none なのに tool_calls が出た: {calls:?}");
    assert!(
        content.contains("<tool_call>") && content.contains("</tool_call>"),
        "none で生の block が本文に残っていない: {content:?}"
    );

    let (finish_auto, _, calls_auto) = non_stream_shape(&v_auto);
    assert_eq!(finish_auto, "tool_calls");
    assert_eq!(calls_auto.len(), 1);
}

// ---------------------------------------------------------------------------
// 4. 不正値は全て 400 + param=tool_choice (stream でも同じ JSON エラー)
// ---------------------------------------------------------------------------

fn invalid_tool_choices() -> Vec<(&'static str, Value)> {
    vec![
        ("未知の文字列", json!("sometimes")),
        ("空文字列", json!("")),
        ("Anthropic の any 文字列", json!("any")),
        ("大文字", json!("AUTO")),
        ("数値", json!(1)),
        ("真偽値", json!(true)),
        ("配列", json!(["auto"])),
        ("null 相当の空 object で type 無し", json!({})),
        ("type が数値", json!({"type": 5})),
        ("type が未知", json!({"type": "bogus"})),
        ("type=function で function 無し", json!({"type": "function"})),
        (
            "type=function で function が null",
            json!({"type": "function", "function": Value::Null}),
        ),
        (
            "type=function で name が null",
            json!({"type": "function", "function": {"name": Value::Null}}),
        ),
        (
            "type=function で name が数値",
            json!({"type": "function", "function": {"name": 7}}),
        ),
        (
            "type=function で name が空",
            json!({"type": "function", "function": {"name": ""}}),
        ),
        ("type=tool (Anthropic 形)", json!({"type": "tool", "name": "get_weather"})),
    ]
}

#[tokio::test]
async fn invalid_tool_choice_values_are_400_with_param() {
    for (case, choice) in invalid_tool_choices() {
        let mut body = chat_body(false, Some(tools_json()));
        body["tool_choice"] = choice.clone();
        let app = script_app(plain_script());
        let (status, v) = post(&app, body.clone()).await;
        assert_tool_choice_400(status, &v, case);

        // stream: true でも検証は生成前に走るので、SSE ではなく同じ JSON 400。
        let mut sbody = body;
        sbody["stream"] = json!(true);
        let app = script_app(plain_script());
        let (status, text) = post_sse(&app, sbody).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: stream text = {text}");
        let sv: Value = serde_json::from_str(&text)
            .unwrap_or_else(|_| panic!("{case}: stream の 400 が JSON ではない: {text}"));
        assert_eq!(sv["error"]["param"], "tool_choice", "{case}: stream body = {sv}");
        assert_eq!(sv, v, "{case}: stream と非 stream でエラー本文が違う");
    }
}

// ---------------------------------------------------------------------------
// 5. tools 無しでの tool_choice は 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_choice_without_tools_is_400_for_every_tools_shape() {
    let tools_shapes: Vec<(&str, Option<Value>)> = vec![
        ("tools 未指定", None),
        ("tools=null", Some(Value::Null)),
        ("tools=[]", Some(json!([]))),
    ];
    let choices: Vec<(&str, Value)> = vec![
        ("auto", json!("auto")),
        ("none", json!("none")),
        ("required", json!("required")),
        (
            "名前指定",
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ),
    ];
    for (tname, tools) in &tools_shapes {
        for (cname, choice) in &choices {
            let mut body = chat_body(false, tools.clone());
            body["tool_choice"] = choice.clone();
            let app = script_app(plain_script());
            let (status, v) = post(&app, body).await;
            assert_tool_choice_400(status, &v, &format!("{tname} + {cname}"));
        }
        // tool_choice 未指定 / null は tools が空でも通常生成。
        for choice in [None, Some(Value::Null)] {
            let mut body = chat_body(false, tools.clone());
            if let Some(c) = choice {
                body["tool_choice"] = c;
            }
            let app = script_app(plain_script());
            let (status, v) = post(&app, body).await;
            assert_eq!(status, StatusCode::OK, "{tname}: body = {v}");
            assert_eq!(non_stream_shape(&v).0, "stop");
        }
    }
}

// ---------------------------------------------------------------------------
// 6. 未定義名 / 空白のみの名前は 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn undefined_and_blank_function_names_are_400() {
    for (case, name) in [
        ("未定義名", "nope"),
        ("前後空白付きの既存名", " get_weather"),
        ("空白のみ", "   "),
        ("大小文字違い", "Get_Weather"),
    ] {
        let mut body = chat_body(false, Some(tools_json()));
        body["tool_choice"] = json!({"type": "function", "function": {"name": name}});
        let app = script_app(plain_script());
        let (status, v) = post(&app, body).await;
        assert_tool_choice_400(status, &v, case);
    }
}

// ---------------------------------------------------------------------------
// 7. 各モードの stream / 非 stream 一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_and_non_stream_agree_in_every_mode() {
    let modes: Vec<(&str, Option<Value>)> = vec![
        ("未指定", None),
        ("auto", Some(json!("auto"))),
        ("none", Some(json!("none"))),
        ("required", Some(json!("required"))),
        (
            "名前指定",
            Some(json!({"type": "function", "function": {"name": "get_weather"}})),
        ),
    ];
    for (mode, choice) in modes {
        let mut body = chat_body(false, Some(tools_json()));
        if let Some(c) = choice {
            body["tool_choice"] = c;
        }
        let (ns, st) = both_shapes(block_script("get_weather"), body).await;

        assert_eq!(ns.0, st.0, "mode={mode}: finish_reason が違う ({ns:?} vs {st:?})");
        assert_eq!(ns.1, st.1, "mode={mode}: 本文が違う");
        assert_eq!(
            ns.2.len(),
            st.2.len(),
            "mode={mode}: tool_calls の数が違う ({ns:?} vs {st:?})"
        );
        for (i, (n, a)) in ns.2.iter().enumerate() {
            assert_eq!(*n, st.2[i].0, "mode={mode}: ツール名が違う");
            assert_eq!(
                serde_json::from_str::<Value>(a).unwrap_or(Value::Null),
                serde_json::from_str::<Value>(&st.2[i].1).unwrap_or(Value::Null),
                "mode={mode}: 引数が違う"
            );
        }
        match mode {
            "none" => {
                assert_eq!(ns.0, "stop");
                assert!(ns.2.is_empty());
            }
            _ => {
                assert_eq!(ns.0, "tool_calls", "mode={mode}: {ns:?}");
                assert_eq!(ns.2.len(), 1);
                assert_eq!(ns.2[0].0, "get_weather");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. 再送の決定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_requests_are_deterministic() {
    for (mode, choice) in [
        ("auto", json!("auto")),
        ("required", json!("required")),
        ("none", json!("none")),
    ] {
        let mut body = chat_body(false, Some(tools_json()));
        body["tool_choice"] = choice;
        let app = script_app(block_script("get_weather"));
        let (s1, a) = post(&app, body.clone()).await;
        let app = script_app(block_script("get_weather"));
        let (s2, b) = post(&app, body).await;
        assert_eq!(s1, StatusCode::OK);
        assert_eq!(s2, StatusCode::OK);
        assert_eq!(normalized(&a), normalized(&b), "mode={mode}: 再送で応答が変わった");
    }
}

// ---------------------------------------------------------------------------
// 9. 400 の優先順位 (決定的)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn validation_order_is_deterministic() {
    // (a) max_tokens の範囲検証が tool_choice より先。
    let mut body = chat_body(false, Some(tools_json()));
    body["max_tokens"] = json!(-1);
    body["tool_choice"] = json!("bogus");
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["param"], "max_tokens", "body = {v}");

    // (b) tools 定義の写像 (map_tools) が tool_choice の構文検証より先。
    let bad_tools = json!([{"type": "function", "function": {"name": " "}}]);
    let mut body = chat_body(false, Some(bad_tools));
    body["tool_choice"] = json!("bogus");
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["param"], "tools[0].function.name", "body = {v}");

    // (c) tools が空なら、値の妥当性より「tools が無い」が先に返る。
    let mut body = chat_body(false, None);
    body["tool_choice"] = json!("bogus");
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_tool_choice_400(status, &v, "tools 無し + 不正値");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("only allowed when tools are provided")),
        "body = {v}"
    );

    // (d) 未定義名は「定義済みか」の段で返る (param=tool_choice)。
    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!({"type": "function", "function": {"name": "nope"}});
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_tool_choice_400(status, &v, "未定義名");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("is not defined in tools")),
        "body = {v}"
    );
}

// ---------------------------------------------------------------------------
// 10. 名前指定は他のツール名をマスクする (両経路で同じ)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn named_choice_masks_other_tool_names_on_both_paths() {
    // モデルは run_tool を書こうとするが、tool_choice が get_weather を名指し
    // しているので拘束デコードが名前を差し替える (arguments は自由 = スクリプトの
    // 続きがそのまま入る)。
    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!({"type": "function", "function": {"name": "get_weather"}});
    let (ns, st) = both_shapes(block_script("run_tool"), body).await;

    assert_eq!(ns.0, "tool_calls", "ns = {ns:?}");
    assert_eq!(st.0, "tool_calls", "st = {st:?}");
    assert_eq!(ns.2.len(), 1, "ns = {ns:?}");
    assert_eq!(ns.2[0].0, "get_weather", "マスクされていない: {ns:?}");
    assert_eq!(st.2, ns.2, "stream / 非 stream で拘束結果が違う");
    assert_eq!(ns.1, st.1);
}

// ---------------------------------------------------------------------------
// 11. required は「block が始まったら」拘束する (始まらなければ生成は止まらない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn required_without_tool_call_runs_to_max_tokens() {
    // 監査メモ: 拘束は `<tool_call>` の出現を監視して効く。モデルが一度も
    // そのリテラルを出さない場合、EOS が未充足の間マスクされるため生成は
    // max_tokens まで走り、tool_calls は 0 件・finish_reason は "length" になる
    // (OpenAI の required は「必ず呼ばせる」なので、これは既知の差)。
    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!("required");
    let (ns, st) = both_shapes(plain_script(), body).await;

    assert_eq!(ns.0, "length", "ns = {ns:?}");
    assert_eq!(st.0, "length", "st = {st:?}");
    assert!(ns.2.is_empty(), "ns = {ns:?}");
    assert!(st.2.is_empty(), "st = {st:?}");
    assert_eq!(ns.1, st.1, "本文が stream / 非 stream で違う");
    assert!(
        ns.1.starts_with("Checking."),
        "本文の先頭が変わった: {:?}",
        ns.1
    );
}
