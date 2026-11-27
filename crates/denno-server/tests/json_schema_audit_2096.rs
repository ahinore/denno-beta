//! Task 2096: `response_format: json_schema` の敵対的 / 破損スキーマ監査。
//!
//! 目的は「異常なスキーマが panic もスタックオーバーフローも指数爆発もせず、
//! 有界時間・有界メモリで閉じる (Err / 400)」ことの固定。既存テスト
//! (`json_schema_edge_999` / `json_schema_nested_1999` / `openai_json_schema`) と
//! 重ならない角度だけを置く:
//!
//! 1. 深さ上限を大きく超える構造 (モジュール直叩き + 生 HTTP ボディの
//!    serde_json 再帰上限) がどちらも 400/Err で閉じること。
//! 2. 巨大 + 深いスキーマではサイズ検査が先に効き (走査前に落ちる)、
//!    走査の仕事量が MAX_SCHEMA_BYTES で頭打ちになること。
//! 3. 循環 / 未知 `$ref` の各位置 (root / items / additionalProperties /
//!    properties 子) が常に拒否されること。加えて、非 strict で「無視する」
//!    キーワードの内側の `$ref` は解釈されない (素通し) 現行挙動の記録。
//! 4. 空 enum / 異種 enum / enum の型違い / `const` が panic しないこと。
//! 5. 破滅的バックトラック正規表現 / 不正正規表現 / 巨大 pattern が
//!    コンパイルされず (走らされず) 素通しされること。
//! 6. 幅広スキーマと「素朴な実装なら指数爆発する」形が線形時間で閉じること。
//!
//! 生成は denno-engine の決定的ダミーモデル + ダミートークナイザのみ
//! (GPU / ネットワーク / 外部モデル不要)。

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::json_schema::{
    parse_response_format, JsonSchemaSpec, ResponseFormat, MAX_SCHEMA_BYTES, MAX_SCHEMA_DEPTH,
};
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// ハング検出用の粗い上限 (ベンチマークではない)。この大きさのスキーマは
/// 実測でマイクロ秒〜ミリ秒で終わる。負荷変動で落ちないよう十分大きく取る。
const HANG_GUARD: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// fixture (ルータ経由の 400 を見るためだけの最小ダミーエンジン)
// ---------------------------------------------------------------------------

struct CaptureModel {
    seen: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl Model for CaptureModel {
    fn context(&self) -> usize {
        4096
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        {
            let mut seen = self.seen.lock().unwrap();
            if seen.is_empty() {
                seen.push(tokens.to_vec());
            }
        }
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let peak = (last + 1) % DUMMY_VOCAB;
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

fn app() -> Router {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(CaptureModel { seen }), tok, "denno-test", None);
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

async fn post_raw(app: &Router, body: &str) -> (StatusCode, String) {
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

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

fn spec(schema: Value, strict: bool) -> JsonSchemaSpec {
    JsonSchemaSpec {
        name: "audit_2096".to_string(),
        description: None,
        schema,
        strict,
    }
}

/// 深さ `levels` の配列スキーマ (最深の葉は string)。
fn nested_arrays(levels: usize) -> Value {
    let mut s = json!({"type": "string"});
    for _ in 0..levels {
        s = json!({"type": "array", "items": s});
    }
    s
}

/// エラー文字列に内部情報 (panic 文言・ソースパス) が漏れていないこと。
fn assert_no_internal_leak(msg: &str) {
    for leak in ["panicked", "unwrap()", "src/", "thread '"] {
        assert!(!msg.contains(leak), "エラーに内部情報が漏れている: {msg}");
    }
}

// ---------------------------------------------------------------------------
// 1. 深さ超過はどちらの入口でも有界に閉じる
// ---------------------------------------------------------------------------

/// 深さ上限を大きく超える配列連鎖: 走査は上限 +1 で止まり、巨大な深さでも
/// スタックを掘らない (Err が返ることを固定)。
#[test]
fn deeply_nested_beyond_limit_errors_quickly() {
    for levels in [
        MAX_SCHEMA_DEPTH + 1,
        MAX_SCHEMA_DEPTH + 40,
        MAX_SCHEMA_DEPTH * 8,
    ] {
        for strict in [true, false] {
            let start = Instant::now();
            let e = spec(nested_arrays(levels), strict).validate().unwrap_err();
            let took = start.elapsed();
            assert!(e.contains("nested too deeply"), "levels={levels}: {e}");
            assert_no_internal_leak(&e);
            assert!(took < HANG_GUARD, "levels={levels} で {took:?} かかった");
        }
    }
}

/// 生の HTTP ボディに極端な深さの JSON を送ると、serde_json の再帰上限で
/// 400 に閉じる (スタックオーバーフローしない)。深さは serde_json 既定の
/// 再帰上限 (128) を大きく超える 5000。
#[tokio::test]
async fn raw_deeply_nested_body_is_clean_400() {
    let depth = 5000usize;
    let mut body = String::from(
        r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":"#,
    );
    for _ in 0..depth {
        body.push_str(r#"{"type":"array","items":"#);
    }
    body.push_str(r#"{"type":"string"}"#);
    for _ in 0..depth {
        body.push('}');
    }
    body.push_str("}}");

    let (status, text) = post_raw(&app(), &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {text}");
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "{v}");
    assert_no_internal_leak(msg);
}

// ---------------------------------------------------------------------------
// 2. サイズ検査が走査より先に効く (有界メモリ / 仕事量)
// ---------------------------------------------------------------------------

/// 巨大かつ深いスキーマは「大きすぎる」で落ち、深さ走査に入らない。
/// (走査の仕事量がサイズ上限で頭打ちになることの固定。)
#[test]
fn oversized_schema_is_rejected_before_walk() {
    // 深さ上限も超えるが、サイズ超過の方が先に報告される。
    let mut s = json!({"type": "string"});
    for _ in 0..(MAX_SCHEMA_DEPTH + 4) {
        s = json!({"type": "array", "items": s});
    }
    // さらに大量のダミー文字列で 16 KiB を確実に超えさせる。
    let mut m = match s {
        Value::Object(m) => m,
        _ => unreachable!(),
    };
    m.insert(
        "description".to_string(),
        Value::String("x".repeat(MAX_SCHEMA_BYTES + 64)),
    );
    let start = Instant::now();
    let e = spec(Value::Object(m), false).validate().unwrap_err();
    let took = start.elapsed();
    assert!(e.contains("too large"), "サイズ超過が先に来ていない: {e}");
    assert!(
        !e.contains("nested too deeply"),
        "深さ走査に入っている: {e}"
    );
    assert!(took < HANG_GUARD, "{took:?}");
}

// ---------------------------------------------------------------------------
// 3. 循環 / 未知 $ref
// ---------------------------------------------------------------------------

/// `$ref` は解釈する各位置 (root / properties 子 / items / additionalProperties)
/// で、参照先が自己 (`#`)・未知 (`#/$defs/x` / `#/nope`)・外部 URL・空文字の
/// いずれでも strict/非 strict とも拒否される。
#[test]
fn ref_in_interpreted_positions_is_always_rejected() {
    let refs = [
        json!({"$ref": "#"}),
        json!({"$ref": "#/$defs/node"}),
        json!({"$ref": "#/nope"}),
        json!({"$ref": "https://example.com/schema.json"}),
        json!({"$ref": ""}),
    ];
    for r in &refs {
        // root
        for strict in [true, false] {
            let e = spec(r.clone(), strict).validate().unwrap_err();
            assert!(
                e.contains("$ref is not supported"),
                "{r} strict={strict}: {e}"
            );
        }
        // properties の子
        let s = json!({"type": "object", "properties": {"a": r},
                       "required": ["a"], "additionalProperties": false});
        let e = spec(s, false).validate().unwrap_err();
        assert!(e.contains("$ref is not supported"), "properties: {e}");
        // items
        let s = json!({"type": "array", "items": r});
        let e = spec(s, false).validate().unwrap_err();
        assert!(e.contains("$ref is not supported"), "items: {e}");
        // additionalProperties
        let s = json!({"type": "object", "additionalProperties": r});
        let e = spec(s, false).validate().unwrap_err();
        assert!(
            e.contains("$ref is not supported"),
            "additionalProperties: {e}"
        );
    }
}

/// 非 strict は `oneOf` / `$defs` 等の「非対応キーワード」を無視する。その
/// 内側の `$ref` は解釈されない (素通し) 現行挙動を記録する — 解決もせず
/// スキーマ本文のままモデルへ渡るため、クラッシュも指数展開もしない。
/// strict ではキーワード自体が 400 になる。
#[test]
fn ref_inside_ignored_keyword_is_passed_through_non_strict() {
    let schema = json!({
        "type": "object",
        "oneOf": [{"$ref": "#/$defs/a"}, {"type": "string"}],
        "$defs": {"a": {"$ref": "#"}},
        "additionalProperties": false,
    });
    // 非 strict: 無視キーワードの内側は走査しないので通る。
    let start = Instant::now();
    let ok = spec(schema.clone(), false).validate();
    let took = start.elapsed();
    assert!(
        ok.is_ok(),
        "非 strict で無視キーワード内 $ref が拒否された: {ok:?}"
    );
    assert!(took < HANG_GUARD, "{took:?}");

    // ただし hint には $ref テキストがそのまま載る (解決しない)。
    let h = spec(schema, false).hint();
    assert!(h.contains("\"$ref\":\"#\""), "hint に $ref が無い: {h}");

    // strict: oneOf が非対応で 400 相当。
    let e = spec(
        json!({"type": "object", "oneOf": [{"type": "string"}]}),
        true,
    )
    .validate()
    .unwrap_err();
    assert!(e.contains("oneOf"), "{e}");
}

// ---------------------------------------------------------------------------
// 4. 空 enum / 異種 enum / enum の型違い
// ---------------------------------------------------------------------------

/// 空 enum・異種 enum・enum 単独・enum の型違い (文字列/数値/object)・
/// `const` はどれも panic せず受理され、本文のまま指示へ載る。
/// (サーバーは出力を enum で検証しないため、空 enum も落とさない。)
#[test]
fn empty_and_odd_enums_do_not_panic() {
    let cases = [
        json!({"type": "string", "enum": []}),
        json!({"type": "object", "properties": {"x": {"enum": []}},
               "required": ["x"], "additionalProperties": false}),
        json!({"enum": [1, "two", true, null, {"k": "v"}, [1, 2]]}),
        json!({"enum": "not-an-array"}),
        json!({"enum": 7}),
        json!({"enum": {"a": 1}}),
        json!({"type": "string", "const": "fixed"}),
        json!({"type": "string", "enum": [], "const": "x"}),
    ];
    for (i, c) in cases.iter().enumerate() {
        for strict in [true, false] {
            let start = Instant::now();
            let r = spec(c.clone(), strict).validate();
            let took = start.elapsed();
            // strict の object 制約 (required 等) は満たす形にしてあるので通る。
            assert!(r.is_ok(), "case {i} strict={strict}: {r:?}");
            assert!(took < HANG_GUARD, "case {i}: {took:?}");
        }
    }

    // 空 enum でも本文が落ちない (指示へ素通し)。
    let h = spec(json!({"type": "string", "enum": []}), false).hint();
    assert!(h.contains("\"enum\":[]"), "空 enum が落ちた: {h}");
}

// ---------------------------------------------------------------------------
// 5. 正規表現 / pattern のエッジ (コンパイルされない)
// ---------------------------------------------------------------------------

/// `pattern` / `patternProperties` は正規表現として評価されない (コンパイル
/// しない)。破滅的バックトラック (`(a+)+$`)・不正 (`[`)・巨大 (~8 KiB) の
/// いずれも素通しで、走らないのでハングしない。
#[test]
fn pathological_patterns_are_not_compiled() {
    let big_pattern = format!("^(?:{})$", "a".repeat(8 * 1024));
    let patterns = [
        "(a+)+$".to_string(),
        "((((((((((a))))))))))*".to_string(),
        "[".to_string(),
        "".to_string(),
        "(?P<x>.*)(?P=x)".to_string(),
        big_pattern,
    ];
    for (i, p) in patterns.iter().enumerate() {
        let schema = json!({"type": "string", "pattern": p});
        let start = Instant::now();
        let r = spec(schema.clone(), false).validate();
        let took = start.elapsed();
        assert!(r.is_ok(), "pattern {i} が拒否された: {r:?}");
        assert!(took < HANG_GUARD, "pattern {i}: {took:?}");
        // 本文のまま載る (書き換えない)。
        let h = spec(schema, false).hint();
        assert!(
            h.contains(&serde_json::to_string(p).unwrap()),
            "pattern {i} が落ちた"
        );
    }

    // patternProperties: 非 strict は無視、strict は 400。
    let pp = json!({"type": "object", "patternProperties": {"^(a+)+$": {"type": "string"}},
                    "additionalProperties": false});
    let start = Instant::now();
    assert!(spec(pp.clone(), false).validate().is_ok());
    assert!(start.elapsed() < HANG_GUARD);
    let e = spec(pp, true).validate().unwrap_err();
    assert!(e.contains("patternProperties"), "{e}");
}

// ---------------------------------------------------------------------------
// 6. 幅 / 指数爆発の形でも線形・有界
// ---------------------------------------------------------------------------

/// 幅広スキーマ (多数の property) はノード数に線形で閉じる。
#[test]
fn wide_schema_is_linear_and_bounded() {
    let mut props = serde_json::Map::new();
    let mut required = Vec::new();
    for i in 0..120 {
        let k = format!("f{i}");
        props.insert(k.clone(), json!({"type": "string"}));
        required.push(Value::String(k));
    }
    let schema = json!({
        "type": "object",
        "properties": Value::Object(props),
        "required": Value::Array(required),
        "additionalProperties": false,
    });
    let start = Instant::now();
    for strict in [true, false] {
        spec(schema.clone(), strict)
            .validate()
            .unwrap_or_else(|e| panic!("strict={strict}: {e}"));
    }
    assert!(start.elapsed() < HANG_GUARD);
}

/// 「素朴に全分岐を展開する実装なら 2^depth の仕事になる」形 (入れ子 anyOf)。
/// 非 strict は anyOf を無視し、内側を走査しないので線形時間で閉じる。
#[test]
fn exponential_shaped_schema_is_not_expanded() {
    let depth = 24usize; // 素朴展開なら 2^24 = 16M 経路
    let mut s = json!({"type": "string"});
    for _ in 0..depth {
        s = json!({"anyOf": [s, {"type": "integer"}]});
    }
    let start = Instant::now();
    let r = spec(s.clone(), false).validate();
    let took = start.elapsed();
    assert!(r.is_ok(), "非 strict で anyOf が拒否された: {r:?}");
    assert!(took < HANG_GUARD, "指数展開している疑い: {took:?}");

    // strict は root で即 400 (展開しない)。
    let e = spec(s, true).validate().unwrap_err();
    assert!(e.contains("anyOf"), "{e}");
}

// ---------------------------------------------------------------------------
// 7. ルータ経由: $ref と空 enum の 400 / 受理
// ---------------------------------------------------------------------------

fn chat_body(fmt: Value) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "response_format": fmt,
    })
}

/// `$ref` を含むスキーマはルータで 400 (param=response_format.json_schema)。
#[tokio::test]
async fn ref_schema_via_router_is_400() {
    let body = chat_body(json!({
        "type": "json_schema",
        "json_schema": {"name": "n", "strict": false,
            "schema": {"type": "object", "properties": {"a": {"$ref": "#"}},
                       "additionalProperties": false}}
    }));
    let (status, text) = post_raw(&app(), &body.to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_eq!(v["error"]["param"], "response_format.json_schema", "{v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("$ref"), "{msg}");
}

/// 空 enum のスキーマはルータで受理され、指示として通る (200)。
#[tokio::test]
async fn empty_enum_schema_via_router_is_accepted() {
    let body = chat_body(json!({
        "type": "json_schema",
        "json_schema": {"name": "n", "strict": false,
            "schema": {"type": "string", "enum": []}}
    }));
    let (status, text) = post_raw(&app(), &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{text}");
}

// ---------------------------------------------------------------------------
// 8. parse_response_format 直叩きの敵対入力
// ---------------------------------------------------------------------------

/// `response_format` 自体の破損形 (非 object / type 欠落 / json_schema 欠落)
/// は panic せず Err を返す。
#[test]
fn malformed_response_format_is_err_not_panic() {
    for v in [
        json!(null),
        json!("json_schema"),
        json!([{"type": "json_schema"}]),
        json!({"type": "json_schema"}),
        json!({"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}),
        json!({"type": "json_schema", "json_schema": {"name": "n"}}),
    ] {
        let r = parse_response_format(&v);
        assert!(r.is_err(), "壊れた response_format が通った: {v}");
        if let Err(e) = r {
            assert_no_internal_leak(&e);
        }
    }
    // 正常系は通る。
    let ok = parse_response_format(&json!({
        "type": "json_schema",
        "json_schema": {"name": "n", "schema": {"type": "string"}}
    }))
    .unwrap();
    assert!(matches!(ok, ResponseFormat::JsonSchema(_)));
}
