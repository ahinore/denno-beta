//! task 2759: モデル別名の解析・解決と、chat template ファイル
//! (`tokenizer_config.json`) の上書き・検証のエッジケース。
//!
//! `denno-cli` は `denno-server` / `denno-engine` をリンクしている。別名は
//! `denno serve` の `/v1/models` が公開する契約 (`DENNO_MODEL_ALIASES`) なので、
//! ルータを直接叩いて黒箱で固定する。chat template は `denno-engine` の
//! `DennoTokenizer::load` が読む `tokenizer_config.json` を対象にする
//! (`denno tokenize` / `generate` が通るのと同じロード経路)。
//!
//! 範囲:
//! 1. 別名の解析: 空項目 / 空 alias / 重複 / 特殊文字 / 前後空白の trim /
//!    `alias=target` の target 不一致。解決は決定的 (同じ入力で同じ一覧・同じ 200)。
//! 2. chat template ファイルの上書き: 欠損ファイル / 空テンプレート /
//!    UTF-8 でないバイト列 / 巨大テンプレート。fail-closed とゼロ panic。
//! 3. 既知のモデル系 (Qwen 風 ChatML / Llama 風) のテンプレート選択が
//!    同じ入力で常に同じ文字列になること。
//!
//! GPU・ネットワーク・実モデル重みには触れない。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, QWEN_STYLE_TEMPLATE, TOKENIZER_JSON};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, Engine};
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir";

// ---------------------------------------------------------------------------
// 別名: `/v1/models` を直接叩く
// ---------------------------------------------------------------------------

/// `DENNO_MODEL_ALIASES` はプロセス全体に効く。テストを直列化し、終了時に必ず消す。
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct AliasesEnv {
    _guard: MutexGuard<'static, ()>,
}

impl AliasesEnv {
    fn set(raw: &str) -> Self {
        let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("DENNO_MODEL_ALIASES", raw);
        Self { _guard: guard }
    }
}

impl Drop for AliasesEnv {
    fn drop(&mut self) {
        std::env::remove_var("DENNO_MODEL_ALIASES");
    }
}

fn app() -> Router {
    let tok = dummy_tokenizer().expect("dummy tokenizer");
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let engine = std::sync::Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = MODEL_DIR.to_string();
    let state = std::sync::Arc::new(AppState {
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
        .expect("request");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, body)
}

fn aliases_of(list_body: &Value) -> Vec<String> {
    list_body["data"][0]["aliases"]
        .as_array()
        .expect("aliases が配列でない")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

async fn listed_aliases(app: &Router) -> Vec<String> {
    let (status, body) = get(app, "/v1/models").await;
    assert_eq!(status, StatusCode::OK, "body = {body}");
    aliases_of(&body)
}

/// 既定の別名 (env 未設定時) は model_id / 最終セグメント / model_dir。
fn default_aliases() -> Vec<String> {
    vec![
        MODEL_ID.to_string(),
        MODEL_TAIL.to_string(),
        MODEL_DIR.to_string(),
    ]
}

#[tokio::test]
async fn empty_and_blank_items_are_dropped() {
    let app = app();
    // 空文字 / 空白だけ / `=target` (alias 空) は 1 件も採用しない。
    let _env = AliasesEnv::set(" , ,   , =x , =denno-test ");
    assert_eq!(listed_aliases(&app).await, default_aliases());
}

#[tokio::test]
async fn duplicate_aliases_are_collapsed_and_resolve_once() {
    let app = app();
    let _env = AliasesEnv::set("dup, dup ,dup=denno-test,dup,dup");
    let aliases = listed_aliases(&app).await;
    assert_eq!(
        aliases.iter().filter(|a| *a == "dup").count(),
        1,
        "aliases = {aliases:?}"
    );
    // 一覧そのものに重複が無い。
    let mut sorted = aliases.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), aliases.len(), "aliases = {aliases:?}");

    // 重複登録でも解決は 1 回で決定的に 200。
    for _ in 0..3 {
        let (status, body) = get(&app, "/v1/models/dup").await;
        assert_eq!(status, StatusCode::OK, "body = {body}");
        assert_eq!(body["id"], CANONICAL);
    }
}

#[tokio::test]
async fn special_characters_are_preserved_and_resolvable() {
    let app = app();
    // 空白 (内部) / ドット / プラス / 引用符 / 非 ASCII を含む別名。
    // カンマと `=` は構文上、別名に使えない (下で固定する)。
    let _env = AliasesEnv::set("sp ace,dot.name,plus+plus,quo'te,uni-模型");
    let aliases = listed_aliases(&app).await;
    for want in ["sp ace", "dot.name", "plus+plus", "quo'te", "uni-模型"] {
        assert!(aliases.iter().any(|a| a == want), "missing {want:?}: {aliases:?}");
    }

    // パスはパーセントデコードされるので、空白 / 引用符 / 非 ASCII も届く。
    for (uri, want) in [
        ("/v1/models/sp%20ace", "sp ace"),
        ("/v1/models/plus+plus", "plus+plus"),
        ("/v1/models/quo%27te", "quo'te"),
        ("/v1/models/uni-%E6%A8%A1%E5%9E%8B", "uni-模型"),
    ] {
        let (status, body) = get(&app, uri).await;
        assert_eq!(status, StatusCode::OK, "uri = {uri}, body = {body}");
        assert_eq!(body["id"], CANONICAL, "uri = {uri}");
        assert!(
            aliases.iter().any(|a| a == want),
            "uri = {uri} の別名 {want:?} が一覧に無い"
        );
    }
}

#[tokio::test]
async fn equals_inside_alias_is_parsed_deterministically() {
    let app = app();
    // `a=b=denno-test` は最初の `=` で分割される: alias "a" / target "b=denno-test"。
    // target が canonical と一致しないので採用しない (誤って "a" を登録しない)。
    let _env = AliasesEnv::set("a=b=denno-test");
    let aliases = listed_aliases(&app).await;
    assert!(!aliases.iter().any(|a| a == "a"), "aliases = {aliases:?}");
    let (status, _) = get(&app, "/v1/models/a").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn whitespace_around_alias_and_target_is_trimmed() {
    let app = app();
    let _env = AliasesEnv::set("  padded  =  denno-test  ");
    let aliases = listed_aliases(&app).await;
    assert!(aliases.iter().any(|a| a == "padded"), "aliases = {aliases:?}");
    assert!(
        !aliases.iter().any(|a| a == "  padded  "),
        "trim されていない: {aliases:?}"
    );
    let (status, body) = get(&app, "/v1/models/padded").await;
    assert_eq!(status, StatusCode::OK, "body = {body}");
}

#[tokio::test]
async fn alias_targeting_another_model_is_ignored() {
    let app = app();
    let _env = AliasesEnv::set("ghost=other-model,kept=denno-test");
    let aliases = listed_aliases(&app).await;
    assert!(!aliases.iter().any(|a| a == "ghost"), "aliases = {aliases:?}");
    assert!(aliases.iter().any(|a| a == "kept"), "aliases = {aliases:?}");
    let (status, _) = get(&app, "/v1/models/ghost").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn canonical_name_is_never_listed_as_an_alias() {
    let app = app();
    let _env = AliasesEnv::set("denno-test,denno-test=denno-test");
    let aliases = listed_aliases(&app).await;
    assert!(!aliases.iter().any(|a| a == CANONICAL), "aliases = {aliases:?}");
    let (status, body) = get(&app, "/v1/models/denno-test").await;
    assert_eq!(status, StatusCode::OK, "body = {body}");
}

#[tokio::test]
async fn resolution_is_deterministic_across_repeated_calls() {
    let app = app();
    let _env = AliasesEnv::set("stable,stable=denno-test,other=x");
    let first = listed_aliases(&app).await;
    for _ in 0..4 {
        assert_eq!(listed_aliases(&app).await, first);
    }
    for _ in 0..4 {
        let (status, body) = get(&app, "/v1/models/stable").await;
        assert_eq!(status, StatusCode::OK, "body = {body}");
        assert_eq!(body["id"], CANONICAL);
    }
}

// ---------------------------------------------------------------------------
// chat template ファイル (`tokenizer_config.json`)
// ---------------------------------------------------------------------------

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "denno2759_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn write_tokenizer(&self) {
        self.write("tokenizer.json", TOKENIZER_JSON.as_bytes());
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn cfg_with_template(template: &str) -> Vec<u8> {
    json!({ "chat_template": template }).to_string().into_bytes()
}

fn user(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

const FALLBACK: &str = "user: hi\n\nassistant:";

#[test]
fn missing_tokenizer_config_fails_closed_with_path() {
    let dir = TempDir::new("missing-cfg");
    dir.write_tokenizer();
    let err = match DennoTokenizer::load(dir.path()) {
        Ok(_) => panic!("config 無しで通った"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(
        msg.contains("tokenizer_config.json"),
        "文言にファイル名が無い: {msg}"
    );
    assert!(msg.contains("開けません"), "文言: {msg}");
}

#[test]
fn missing_tokenizer_json_fails_closed_with_path() {
    let dir = TempDir::new("missing-tok");
    dir.write("tokenizer_config.json", &cfg_with_template("{{ messages[0].content }}"));
    let err = match DennoTokenizer::load(dir.path()) {
        Ok(_) => panic!("tokenizer.json 無しで通った"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(msg.contains("tokenizer.json"), "文言: {msg}");
}

#[test]
fn non_utf8_config_bytes_fail_closed_without_panic() {
    let dir = TempDir::new("non-utf8");
    dir.write_tokenizer();
    // JSON 文字列に UTF-8 でないバイト列 (0xFF 0xFE) を入れたファイル。
    dir.write(
        "tokenizer_config.json",
        b"{\"chat_template\":\"\xff\xfe\"}",
    );
    let err = match DennoTokenizer::load(dir.path()) {
        Ok(_) => panic!("非 UTF-8 が通った"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(
        msg.contains("tokenizer_config.json"),
        "文言にファイル名が無い: {msg}"
    );
    assert!(msg.contains("UTF-8"), "文言: {msg}");
}

#[test]
fn empty_template_falls_back_deterministically() {
    let dir = TempDir::new("empty");
    dir.write_tokenizer();
    dir.write("tokenizer_config.json", &cfg_with_template(""));
    let tok = DennoTokenizer::load(dir.path()).expect("空テンプレートで load が落ちた");

    let a = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("fallback が Err");
    let b = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("fallback が Err");
    assert_eq!(a, FALLBACK);
    assert_eq!(a, b);
    // base 描画 (generation prompt を外す) は空テンプレートでは作れない = fail-closed。
    assert!(tok.apply_chat_template_base(None, &user("hi"), None, None).is_err());
}

#[test]
fn template_file_overrides_the_builtin_fallback() {
    let dir = TempDir::new("override");
    dir.write_tokenizer();
    dir.write(
        "tokenizer_config.json",
        &cfg_with_template("X{{ messages[0].content }}Y"),
    );
    let tok = DennoTokenizer::load(dir.path()).expect("load");
    let out = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render");
    assert_eq!(out, "XhiY");
    assert_ne!(out, FALLBACK);
}

#[test]
fn huge_valid_template_renders_deterministically_without_panic() {
    let dir = TempDir::new("huge-valid");
    dir.write_tokenizer();
    let huge = "x".repeat(2 * 1024 * 1024);
    dir.write("tokenizer_config.json", &cfg_with_template(&huge));
    let tok = DennoTokenizer::load(dir.path()).expect("巨大テンプレートで load が落ちた");
    let a = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render");
    let b = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render");
    assert_eq!(a.len(), huge.len());
    assert_eq!(a, b);
}

#[test]
fn huge_malformed_template_falls_back_without_panic() {
    let dir = TempDir::new("huge-bad");
    dir.write_tokenizer();
    // 閉じない `{% if true %}` を大量に並べた 1 MB 超。パースに失敗する。
    let huge = "{% if true %}".repeat(100_000);
    dir.write("tokenizer_config.json", &cfg_with_template(&huge));
    let tok = DennoTokenizer::load(dir.path()).expect("load");
    let out = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("描画失敗は fallback に落ちる契約");
    assert_eq!(out, FALLBACK);
}

#[test]
fn qwen_style_template_is_deterministic_across_instances() {
    let dir = TempDir::new("qwen");
    dir.write_tokenizer();
    dir.write(
        "tokenizer_config.json",
        &cfg_with_template(QWEN_STYLE_TEMPLATE),
    );
    let tok1 = DennoTokenizer::load(dir.path()).expect("load 1");
    let tok2 = DennoTokenizer::load(dir.path()).expect("load 2");

    let a = tok1
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render 1");
    let b = tok1
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render 2");
    let c = tok2
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render 3");
    assert_eq!(a, b, "同じインスタンスで出力が揺れた");
    assert_eq!(a, c, "インスタンス間で出力が揺れた");
    assert!(a.contains("<|im_start|>user"), "Qwen 形状でない: {a:?}");
    assert!(a.contains("<|im_start|>assistant"), "generation prompt が無い: {a:?}");

    // thinking off も同じ入力で常に同じ (テンプレート既定に依存する分岐)。
    let off1 = tok1
        .apply_chat_template(None, &user("hi"), None, Some(false))
        .expect("render off");
    let off2 = tok2
        .apply_chat_template(None, &user("hi"), None, Some(false))
        .expect("render off");
    assert_eq!(off1, off2);
    assert_ne!(off1, a, "thinking 分岐が効いていない");
}

#[test]
fn llama_style_template_is_deterministic() {
    const LLAMA: &str = "{% for m in messages %}\
{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% else %}{{ m.content }}{% endif %}\
{% endfor %}";
    let dir = TempDir::new("llama");
    dir.write_tokenizer();
    dir.write("tokenizer_config.json", &cfg_with_template(LLAMA));
    let tok = DennoTokenizer::load(dir.path()).expect("load");

    let a = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render");
    let b = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render");
    assert_eq!(a, b);
    assert_eq!(a, "[INST] hi [/INST]");
    // 別系 (Qwen) とは形が違う = テンプレート選択が効いている。
    assert_ne!(a, FALLBACK);
}

#[test]
fn missing_chat_template_key_uses_the_same_fallback_as_empty() {
    let dir = TempDir::new("no-key");
    dir.write_tokenizer();
    dir.write("tokenizer_config.json", b"{}");
    let tok = DennoTokenizer::load(dir.path()).expect("load");
    let out = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render");
    assert_eq!(out, FALLBACK);
}

#[test]
fn non_string_chat_template_is_ignored_without_panic() {
    // HF の tokenizer_config には chat_template が配列の形もある。文字列でない
    // 値は「テンプレート無し」として扱い、推測せず fallback に落とす (panic しない)。
    let dir = TempDir::new("non-string");
    dir.write_tokenizer();
    dir.write(
        "tokenizer_config.json",
        br#"{"chat_template":[{"name":"default","template":"{{ messages[0].content }}"}]}"#,
    );
    let tok = DennoTokenizer::load(dir.path()).expect("load");
    let out = tok
        .apply_chat_template(None, &user("hi"), None, None)
        .expect("render");
    assert_eq!(out, FALLBACK);
}
