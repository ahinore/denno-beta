//! task 3344: `DENNO_MODEL_ALIASES` の解析と `/v1/models` 解決の
//! エッジ別名監査 (連鎖 `=`、重複ターゲット、大文字小文字、パーセント表記)。
//!
//! 既存テストとの分担:
//!
//! - `models_alias_edge_1214.rs`: `%2F` の大小文字・別名の重複排除の骨格。
//! - `models_route_edges_3061.rs`: `%2F` / `%2E` 混在、トラバーサル、
//!   404 封筒の exact 形状、別名順序。
//! - `model_alias_routing_audit_2461.rs`: 全プロトコル横断の名前解決。
//!
//! ここでは解析器 (`parse_aliases`) の入力境界を HTTP 経路越しに固定する:
//!
//! 1. `=` が 2 個以上ある項目 (`a=b=denno-test`) は target が
//!    `b=denno-test` という文字列になり canonical と一致しないので捨てる。
//!    `=` の前後の空白は trim し、target が空 (`t=`) なら素の別名として採用。
//! 2. 別名の内部の空白 (空白・タブ) は保存される。先頭/末尾の Unicode
//!    空白は trim され、ゼロ幅スペースは空白ではないので残る。
//! 3. カンマは常に区切りで、エスケープは無い (`a\,b` は `a\` と `b`)。
//! 4. 重複ターゲット: 同じ target を指す別名は全部残る。同じ別名が
//!    不一致 target と一致 target で繰り返された場合は「採用された最初の
//!    1 個」だけが残る (順序に依存しない)。
//! 5. target は canonical とのバイト一致でのみ採用される (他の別名や
//!    大文字違いの canonical は不可)。別名の大文字小文字は保存され、
//!    canonical の case variant も別名として 200 になる。
//! 6. パーセント表記は 1 段だけ復号される。別名に `%` を literal で
//!    含む場合や非 ASCII 別名は `%25` / UTF-8 エンコードで一致し、
//!    大文字小文字・NFC/NFD は区別する。
//! 7. 未知 ID の 404 メッセージは制御文字を `\n` / `\t` / `\u{..}` に
//!    エスケープし、64 文字を超える分を `...` に畳む。
//! 8. env はリクエスト毎に読む (キャッシュしない)。同じルータでも
//!    値を変えれば次の一覧・解決に反映される。
//!
//! `DENNO_MODEL_ALIASES` はプロセス全体に効くため、環境変数を触るテストは
//! [`ENV_LOCK`] で直列化し、[`EnvGuard`] の Drop で必ず消す
//! (`--test-threads=1` 前提)。

use std::sync::{Arc, Mutex, MutexGuard};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir";

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// `DENNO_MODEL_ALIASES` を設定し、Drop で必ず消すガード。
struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
}

impl EnvGuard {
    fn set(raw: &str) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DENNO_MODEL_ALIASES", raw);
        Self { _lock: lock }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        std::env::remove_var("DENNO_MODEL_ALIASES");
    }
}

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let mut info = EngineInfo::from_engine(&engine);
    info.model_dir = MODEL_DIR.to_string();
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: MODEL_ID.to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

async fn get(app: &Router, uri: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn aliases_of(body: &Value) -> Vec<String> {
    body["data"][0]["aliases"]
        .as_array()
        .unwrap_or_else(|| panic!("aliases が配列でない: {body}"))
        .iter()
        .map(|v| {
            v.as_str()
                .expect("aliases の要素が文字列でない")
                .to_string()
        })
        .collect()
}

fn defaults() -> Vec<String> {
    vec![
        MODEL_ID.to_string(),
        MODEL_TAIL.to_string(),
        MODEL_DIR.to_string(),
    ]
}

/// env 別名 (既定 3 件を除いた部分) を取り出す。
async fn env_aliases(app: &Router) -> Vec<String> {
    let (status, body) = get(app, "/v1/models").await;
    assert_eq!(status, StatusCode::OK, "body = {body}");
    assert_eq!(
        body["data"].as_array().unwrap().len(),
        1,
        "別名が data[] を増やした: {body}"
    );
    let all = aliases_of(&body);
    assert_eq!(all[..3], defaults()[..], "既定別名が変わった: {all:?}");
    all[3..].to_vec()
}

async fn assert_resolves(app: &Router, uri: &str) {
    let (status, body) = get(app, uri).await;
    assert_eq!(status, StatusCode::OK, "uri = {uri}, body = {body}");
    assert_eq!(body["id"], CANONICAL, "uri = {uri}");
}

async fn assert_unknown(app: &Router, uri: &str) -> String {
    let (status, body) = get(app, uri).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "uri = {uri}, body = {body}");
    assert_eq!(body["error"]["code"], Value::Null, "uri = {uri}: {body}");
    body["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("message が文字列でない: {body}"))
        .to_string()
}

// ---------------------------------------------------------------------------
// 1. `=` の連鎖・空白・空 target
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chained_equals_yields_non_matching_target_and_is_dropped() {
    let _env = EnvGuard::set("a=denno-test=extra,a==,a=b=denno-test");
    let app = app();
    assert_eq!(env_aliases(&app).await, Vec::<String>::new());
    // target が canonical と一致しないので、別名としても解決しない。
    for id in ["a", "b"] {
        assert_unknown(&app, &format!("/v1/models/{id}")).await;
    }
    assert_resolves(&app, &format!("/v1/models/{CANONICAL}")).await;
}

#[tokio::test]
async fn whitespace_around_equals_is_trimmed_and_empty_target_is_bare_alias() {
    let _env = EnvGuard::set(" sp = denno-test ,t=\t, u ");
    let app = app();
    assert_eq!(
        env_aliases(&app).await,
        ["sp".to_string(), "t".to_string(), "u".to_string()]
    );
    for id in ["sp", "t", "u"] {
        assert_resolves(&app, &format!("/v1/models/{id}")).await;
    }
}

#[tokio::test]
async fn interior_whitespace_is_preserved_and_needs_percent_encoding() {
    let _env = EnvGuard::set("a b,a\tb");
    let app = app();
    assert_eq!(
        env_aliases(&app).await,
        ["a b".to_string(), "a\tb".to_string()]
    );
    // 空白は `%20`、タブは `%09` で 1 セグメントとして渡すと一致する。
    assert_resolves(&app, "/v1/models/a%20b").await;
    assert_resolves(&app, "/v1/models/a%09b").await;
    // `+` は空白ではなく literal の `+`。空白を落とした別名も別物。
    assert_unknown(&app, "/v1/models/a+b").await;
    assert_unknown(&app, "/v1/models/a").await;
}

#[tokio::test]
async fn unicode_whitespace_is_trimmed_but_zero_width_space_is_kept() {
    let _env = EnvGuard::set("\u{00A0}nbsp\u{00A0},\u{200B}zwsp");
    let app = app();
    // NBSP (U+00A0) は Unicode 空白なので trim される。
    // ZWSP (U+200B) は空白ではないので別名の一部として残る。
    assert_eq!(
        env_aliases(&app).await,
        ["nbsp".to_string(), "\u{200B}zwsp".to_string()]
    );
    assert_resolves(&app, "/v1/models/nbsp").await;
    assert_resolves(&app, "/v1/models/%E2%80%8Bzwsp").await;
    assert_unknown(&app, "/v1/models/zwsp").await;
}

#[tokio::test]
async fn comma_is_always_a_separator_with_no_escape() {
    // `\,` はエスケープではなく、`a\` と `b` の 2 項目になる。
    let _env = EnvGuard::set("a\\,b");
    let app = app();
    assert_eq!(
        env_aliases(&app).await,
        ["a\\".to_string(), "b".to_string()]
    );
    assert_resolves(&app, "/v1/models/a%5C").await;
    assert_resolves(&app, "/v1/models/b").await;
    // カンマを含む 1 個の別名は表現できない。
    assert_unknown(&app, "/v1/models/a%5C%2Cb").await;
}

#[tokio::test]
async fn only_separators_and_whitespace_keep_the_default_aliases() {
    let _env = EnvGuard::set(",,,,   ,\t, ");
    let app = app();
    assert_eq!(env_aliases(&app).await, Vec::<String>::new());
    assert_resolves(&app, &format!("/v1/models/{CANONICAL}")).await;
    assert_resolves(&app, &format!("/v1/models/{MODEL_DIR}")).await;
}

// ---------------------------------------------------------------------------
// 2. 重複ターゲット / 重複別名
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multiple_aliases_to_the_same_target_are_all_kept() {
    let _env = EnvGuard::set("x=denno-test,y=denno-test,z");
    let app = app();
    assert_eq!(
        env_aliases(&app).await,
        ["x".to_string(), "y".to_string(), "z".to_string()]
    );
    for id in ["x", "y", "z"] {
        assert_resolves(&app, &format!("/v1/models/{id}")).await;
    }
}

#[tokio::test]
async fn same_alias_with_conflicting_targets_registers_the_accepted_one_once() {
    // 不一致 target の項目は捨て、一致 target の項目だけが採用される。
    // どちらの順序でも同じ 1 件に落ち着く。
    for raw in ["x=other,x=denno-test", "x=denno-test,x=other"] {
        let _env = EnvGuard::set(raw);
        let app = app();
        let aliases = env_aliases(&app).await;
        assert_eq!(aliases, ["x".to_string()], "raw = {raw}");
        assert_resolves(&app, "/v1/models/x").await;
    }
    // 不一致 target しか無ければ別名にならない。
    let _env = EnvGuard::set("x=other,x=other2");
    let app = app();
    assert_eq!(env_aliases(&app).await, Vec::<String>::new());
    assert_unknown(&app, "/v1/models/x").await;
}

// ---------------------------------------------------------------------------
// 3. 大文字小文字
// ---------------------------------------------------------------------------

#[tokio::test]
async fn case_variant_of_canonical_works_only_when_registered_as_alias() {
    let _env = EnvGuard::set("Denno-Test,QWEN-TEST-DIR");
    let app = app();
    assert_eq!(
        env_aliases(&app).await,
        ["Denno-Test".to_string(), "QWEN-TEST-DIR".to_string()]
    );
    // 登録済みの case variant は 200。未登録の case variant は 404。
    assert_resolves(&app, "/v1/models/Denno-Test").await;
    assert_resolves(&app, "/v1/models/QWEN-TEST-DIR").await;
    // 既定別名 (小文字) もそのまま生きている (重複排除は case-sensitive)。
    assert_resolves(&app, "/v1/models/qwen-test-dir").await;
    for bad in ["DENNO-TEST", "denno-TEST", "Qwen-Test-Dir"] {
        assert_unknown(&app, &format!("/v1/models/{bad}")).await;
    }
}

#[tokio::test]
async fn target_must_equal_canonical_bytes_not_another_alias() {
    // target に別名や canonical の case variant を書いても採用しない。
    let _env = EnvGuard::set("x=qwen-test-dir,y=DENNO-TEST,z=Qwen/Qwen2.5-0.5B-Instruct");
    let app = app();
    assert_eq!(env_aliases(&app).await, Vec::<String>::new());
    for id in ["x", "y", "z"] {
        assert_unknown(&app, &format!("/v1/models/{id}")).await;
    }
    assert_resolves(&app, &format!("/v1/models/{CANONICAL}")).await;
}

// ---------------------------------------------------------------------------
// 4. パーセントエンコード
// ---------------------------------------------------------------------------

#[tokio::test]
async fn literal_percent_in_alias_decodes_exactly_once() {
    let _env = EnvGuard::set("a%2Fb,100%");
    let app = app();
    assert_eq!(
        env_aliases(&app).await,
        ["a%2Fb".to_string(), "100%".to_string()]
    );
    // 別名の `%` は literal。`%25` で 1 段だけ復号すると一致する。
    assert_resolves(&app, "/v1/models/a%252Fb").await;
    assert_resolves(&app, "/v1/models/100%25").await;
    // 不正エスケープとして素通しされた `%` も同じ別名。
    assert_resolves(&app, "/v1/models/100%").await;
    // `a%2Fb` は復号されて `a/b` になり、別名 `a%2Fb` とは一致しない。
    assert_unknown(&app, "/v1/models/a%2Fb").await;
}

#[tokio::test]
async fn unicode_alias_resolves_through_utf8_percent_encoding() {
    let _env = EnvGuard::set(" modèle-β ");
    let app = app();
    assert_eq!(env_aliases(&app).await, ["modèle-β".to_string()]);
    assert_resolves(&app, "/v1/models/mod%C3%A8le-%CE%B2").await;
    // 大文字小文字は畳まない (È は別の文字)。
    assert_unknown(&app, "/v1/models/MOD%C3%88LE-%CE%B2").await;
    // NFC と NFD も別のバイト列なので一致しない (è = e + U+0300)。
    assert_unknown(&app, "/v1/models/mode%CC%80le-%CE%B2").await;
}

#[tokio::test]
async fn long_alias_resolves_but_unknown_long_id_is_truncated_in_message() {
    let long = "z".repeat(100);
    let _env = EnvGuard::set(&long);
    let app = app();
    assert_eq!(env_aliases(&app).await, std::slice::from_ref(&long));
    assert_resolves(&app, &format!("/v1/models/{long}")).await;

    // 未知の長い ID は 64 文字 + `...` に畳まれる (モデルラベルの上限)。
    let unknown = "y".repeat(100);
    let msg = assert_unknown(&app, &format!("/v1/models/{unknown}")).await;
    assert_eq!(
        msg,
        format!("model: {}... not found", "y".repeat(64)),
        "msg = {msg:?}"
    );
}

#[tokio::test]
async fn control_and_quote_chars_in_unknown_id_are_json_escaped() {
    let _env = EnvGuard::set("");
    let app = app();
    let msg = assert_unknown(&app, "/v1/models/a%0Ab%09c%00d%1B").await;
    assert_eq!(
        msg, "model: a\\nb\\tc\\u{0}d\\u{1b} not found",
        "msg = {msg:?}"
    );
    // 引用符・バックスラッシュは JSON の文字列として正しく往復する。
    let msg = assert_unknown(&app, "/v1/models/q%22zz%5Cy").await;
    assert_eq!(msg, "model: q\"zz\\y not found", "msg = {msg:?}");
}

// ---------------------------------------------------------------------------
// 5. env の読み直し
// ---------------------------------------------------------------------------

#[tokio::test]
async fn env_is_read_per_request_not_cached() {
    let _env = EnvGuard::set("first");
    let app = app();
    assert_eq!(env_aliases(&app).await, ["first".to_string()]);
    assert_resolves(&app, "/v1/models/first").await;

    std::env::set_var("DENNO_MODEL_ALIASES", "second");
    assert_eq!(env_aliases(&app).await, ["second".to_string()]);
    assert_resolves(&app, "/v1/models/second").await;
    // 前の値は同じルータでも消える。
    assert_unknown(&app, "/v1/models/first").await;
}
