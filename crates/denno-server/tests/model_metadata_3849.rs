//! task 3849: モデル記述エンドポイント同士の一致 (id / context / quant / family)。
//!
//! 対象 (`denno serve` の axum ルータ):
//!   - `GET /ready`                       — `model` / `context_length`
//!   - `GET /v1/models`                   — `data[0]` (OpenAI)
//!   - `GET /v1/models/{id}`              — 同じ model object
//!   - `GET /api/tags`                    — `name` / `model` / `details` (Ollama)
//!   - `POST /api/show`                   — `details` / `model_info`
//!   - `GET /api/ps`                      — `name` / `model` / `details`
//!   - `GET /metrics`                     — `denno_model_info{model=...}`
//!
//! 検証する契約:
//!   1. モデル id は全経路で同一 (`state.model_name`)。別名で引いても返る id は
//!      canonical。
//!   2. コンテキスト長は **実効上限** (`EngineInfo::context` = 起動時に固定した
//!      値) と一致する。モデル自身のアーキ上限 (`Model::context`) より小さい
//!      場合 (serve-flash の `--max-ctx` 相当) でも、報告は実効側に揃う。
//!   3. 量子化ラベル / family は 3 つの Ollama 経路で同一。
//!   4. 未知のモデル id は各 API スタイルの文書化された 404 封筒。
//!   5. フィールドの型が各 API の文書化された形と一致する。
//!   6. 同じ入力の繰り返し呼び出しで、時刻系 (`modified_at` / `expires_at`) を
//!      除いて応答が安定する。生成中 (engine ロック保持中) でもメタデータ経路は
//!      ブロックしない。
//!
//! fixture は CPU のみ (ダミーモデル + ダミートークナイザ)。外部ファイル不要。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test-3849";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct-3849";
const MODEL_DIR: &str = "qwen-test-dir-3849";
const QUANT: &str = "Q4_K_M";

/// 実効コンテキスト長。モデル自身の上限 (`DUMMY_CONTEXT` = 64) より小さい値に
/// して「実効上限 < モデルのアーキ上限」の状況を作る (serve-flash の
/// `--max-ctx` がモデル上限より小さいときと同じ関係)。
const EFFECTIVE_CTX: usize = 32;

const UNKNOWN: &str = "ghost-model-3849";

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// `forward` 1 回につき 2ms 眠るダミーモデル。生成中にメタデータ経路を叩く
/// テストで「生成が終わる前に問い合わせる」窓を作るためだけのもの。
/// 数値経路は [`denno_engine::testutil::DummyModel`] と同じ (決定的)。
struct SlowModel;

impl Model for SlowModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(Duration::from_millis(5));
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        // EOS を踏まない next を選ぶ (生成窓を max_tokens 分だけ確保する)。
        let mut next = (last + 1) % DUMMY_VOCAB;
        if next as u32 == DUMMY_EOS {
            next = (next + 1) % DUMMY_VOCAB;
        }
        logits[next] = 5.0;
        logits[(next + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

/// `(app, state)`。`state.info` は「起動時に engine から 1 回読んだ不変情報」で、
/// ここでは実効上限を `EFFECTIVE_CTX` に差し替えて `--max-ctx` 相当を作る。
fn app() -> (Router, Arc<AppState>) {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(SlowModel), tok, CANONICAL, None);
    let mut info = EngineInfo::from_engine(&engine);
    assert_eq!(info.context, DUMMY_CONTEXT, "モデル自身のコンテキスト長");
    info.context = EFFECTIVE_CTX;
    info.quant = QUANT.to_string();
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
    (denno_server::router(state.clone()), state)
}

// ---------------------------------------------------------------------------
// リクエスト補助
// ---------------------------------------------------------------------------

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, body)
}

async fn get(app: &Router, uri: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    send(app, req).await
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    send(app, req).await
}

async fn get_ok(app: &Router, uri: &str) -> Value {
    let (status, body) = get(app, uri).await;
    assert_eq!(status, StatusCode::OK, "GET {uri} -> {body}");
    body
}

fn is_int(v: &Value) -> bool {
    v.is_i64() || v.is_u64()
}

fn assert_rfc3339_secs(v: &Value, what: &str) {
    let s = v
        .as_str()
        .unwrap_or_else(|| panic!("{what}: 文字列でない: {v}"));
    assert!(
        s.len() == 20 && s.ends_with('Z') && s.as_bytes()[10] == b'T',
        "{what}: RFC3339 (UTC・秒精度) でない: {s:?}"
    );
}

fn assert_digest(v: &Value, what: &str) {
    let s = v
        .as_str()
        .unwrap_or_else(|| panic!("{what}: 文字列でない: {v}"));
    assert_eq!(s.len(), 64, "{what}: 64 hex でない: {s}");
    assert!(
        s.chars().all(|c| c.is_ascii_hexdigit()),
        "{what}: hex でない: {s}"
    );
}

/// 3 つの Ollama 経路が共有する `details` ブロック (固定キー集合)。
fn assert_details(details: &Value, quant: &str) {
    let obj = details.as_object().expect("details が object でない");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "families",
            "family",
            "format",
            "parameter_size",
            "parent_model",
            "quantization_level"
        ],
        "details のキー集合: {details}"
    );
    assert_eq!(details["parent_model"], "");
    assert_eq!(details["format"], "gguf");
    assert_eq!(details["family"], "denno");
    assert_eq!(details["families"], json!(["denno"]));
    assert_eq!(details["parameter_size"], "");
    assert_eq!(details["quantization_level"], quant);
}

/// パス (`["models", "0", "modified_at"]` 等) の位置を除いた比較用コピー。
fn without_path(mut v: Value, path: &[&str]) -> Value {
    if let Some((head, rest)) = path.split_first() {
        if rest.is_empty() {
            if let Some(obj) = v.as_object_mut() {
                obj.remove(*head);
            }
        } else {
            let child = if let Ok(i) = head.parse::<usize>() {
                v.as_array_mut().and_then(|a| a.get_mut(i))
            } else {
                v.as_object_mut().and_then(|o| o.get_mut(*head))
            };
            if let Some(child) = child {
                *child = without_path(child.take(), rest);
            }
        }
    }
    v
}

// ---------------------------------------------------------------------------
// 1. id の一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn model_id_is_identical_across_endpoints() {
    let (app, _state) = app();

    let ready = get_ok(&app, "/ready").await;
    assert_eq!(ready["model"], CANONICAL, "/ready model");

    let list = get_ok(&app, "/v1/models").await;
    assert_eq!(list["data"][0]["id"], CANONICAL, "/v1/models id");

    let single = get_ok(&app, &format!("/v1/models/{CANONICAL}")).await;
    assert_eq!(single["id"], CANONICAL, "/v1/models/{{id}} id");

    // 別名 (pull 元 repo id) で引いても返る id は canonical。
    let encoded = MODEL_ID.replace('/', "%2F");
    let by_alias = get_ok(&app, &format!("/v1/models/{encoded}")).await;
    assert_eq!(by_alias["id"], CANONICAL, "別名経由の id");
    assert_eq!(by_alias, single, "別名経由の本文は canonical と同一");

    let tags = get_ok(&app, "/api/tags").await;
    assert_eq!(tags["models"][0]["name"], CANONICAL, "tags name");
    assert_eq!(tags["models"][0]["model"], CANONICAL, "tags model");

    let (status, show) = post_json(&app, "/api/show", &json!({"model": CANONICAL})).await;
    assert_eq!(status, StatusCode::OK, "show -> {show}");
    assert_eq!(
        show["model_info"]["general.name"], CANONICAL,
        "show general.name"
    );

    let ps = get_ok(&app, "/api/ps").await;
    assert_eq!(ps["models"][0]["name"], CANONICAL, "ps name");
    assert_eq!(ps["models"][0]["model"], CANONICAL, "ps model");

    let req = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .expect("metrics が UTF-8 でない");
    assert!(
        text.contains(&format!("denno_model_info{{model=\"{CANONICAL}\"}} 1")),
        "metrics に model ラベルが無い"
    );
}

// ---------------------------------------------------------------------------
// 2. context length は実効上限
// ---------------------------------------------------------------------------

#[tokio::test]
async fn context_length_is_the_effective_limit_everywhere() {
    let (app, state) = app();
    // 前提: 実効上限はモデル自身のアーキ上限より小さい。
    assert_eq!(state.engine.lock().unwrap().context(), DUMMY_CONTEXT);
    assert!(EFFECTIVE_CTX < DUMMY_CONTEXT);

    let ready = get_ok(&app, "/ready").await;
    assert_eq!(ready["context_length"], EFFECTIVE_CTX, "/ready");

    let list = get_ok(&app, "/v1/models").await;
    let m = &list["data"][0];
    for key in ["context_length", "context_window", "max_context_length"] {
        assert_eq!(m[key], EFFECTIVE_CTX, "/v1/models {key}");
    }
    assert_eq!(m["context_length"], m["context_window"]);
    assert_eq!(m["context_length"], m["max_context_length"]);

    let single = get_ok(&app, &format!("/v1/models/{CANONICAL}")).await;
    assert_eq!(single["context_length"], EFFECTIVE_CTX, "/v1/models/{{id}}");

    let (status, show) = post_json(&app, "/api/show", &json!({"model": CANONICAL})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        show["model_info"]["denno.context_length"], EFFECTIVE_CTX,
        "show denno.context_length"
    );

    // Ollama の tags / ps は文書化された形に context キーを持たない
    // (`docs/API_COMPAT.md` 4.7)。持つなら実効値でなければならない。
    let tags = get_ok(&app, "/api/tags").await;
    let ps = get_ok(&app, "/api/ps").await;
    for (name, body) in [("tags", &tags), ("ps", &ps)] {
        let model = &body["models"][0];
        if let Some(v) = model.get("context_length") {
            assert_eq!(v, EFFECTIVE_CTX, "{name} context_length");
        }
    }
    // モデル自身の上限 (64) が漏れていないこと。
    for body in [&ready, &list, &single, &show] {
        assert!(
            !body
                .to_string()
                .contains(&format!("\"context_length\":{DUMMY_CONTEXT}")),
            "モデル自身の上限が漏れている: {body}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 量子化 / family の一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn quantization_and_family_are_consistent() {
    let (app, _state) = app();

    let list = get_ok(&app, "/v1/models").await;
    assert_eq!(list["data"][0]["quant"], QUANT, "/v1/models quant");

    let tags = get_ok(&app, "/api/tags").await;
    let tags_details = &tags["models"][0]["details"];
    assert_details(tags_details, QUANT);

    let (status, show) = post_json(&app, "/api/show", &json!({"model": CANONICAL})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        &show["details"], tags_details,
        "show details は tags と同一"
    );
    assert_eq!(show["model_info"]["denno.quantization"], QUANT);
    assert_eq!(show["model_info"]["general.architecture"], "denno");

    let ps = get_ok(&app, "/api/ps").await;
    assert_eq!(
        &ps["models"][0]["details"], tags_details,
        "ps details は tags と同一"
    );
    assert_details(&ps["models"][0]["details"], QUANT);
}

// ---------------------------------------------------------------------------
// 4. 未知 id の 404 (各 API スタイル)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_model_is_404_in_each_api_style() {
    let (app, _state) = app();

    // OpenAI: `{"error":{"type":"invalid_request_error","message":...}}`
    let (status, body) = get(&app, &format!("/v1/models/{UNKNOWN}")).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "openai models/id: {body}");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("not found"),
        "openai 404 文言: {body}"
    );

    // Anthropic: `{"type":"error","error":{"type":"not_found_error",...}}`
    let (status, body) = post_json(
        &app,
        "/v1/messages",
        &json!({
            "model": UNKNOWN,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "anthropic: {body}");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "not_found_error");

    // Ollama: `{"error":"<string>"}` を show / chat / generate の 3 経路で。
    let (status, body) = post_json(&app, "/api/show", &json!({"model": UNKNOWN})).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "ollama show: {body}");
    assert!(
        body["error"].is_string(),
        "show error が文字列でない: {body}"
    );

    let (status, body) = post_json(
        &app,
        "/api/chat",
        &json!({"model": UNKNOWN, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "ollama chat: {body}");
    assert!(
        body["error"].is_string(),
        "chat error が文字列でない: {body}"
    );

    let (status, body) = post_json(
        &app,
        "/api/generate",
        &json!({"model": UNKNOWN, "prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "ollama generate: {body}");
    assert!(
        body["error"].is_string(),
        "generate error が文字列でない: {body}"
    );

    // 未知 id を渡しても一覧・ps は影響を受けない (モデル名を取らない)。
    let list = get_ok(&app, "/v1/models").await;
    assert_eq!(list["data"][0]["id"], CANONICAL);
    let (status, ps) = get(&app, &format!("/api/ps?model={UNKNOWN}")).await;
    assert_eq!(status, StatusCode::OK, "ps は model クエリを無視: {ps}");
    assert_eq!(ps["models"][0]["name"], CANONICAL);
}

// ---------------------------------------------------------------------------
// 5. フィールドの型 (各 API の文書化された形)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn field_types_match_documented_shapes() {
    let (app, _state) = app();

    // OpenAI Model
    let list = get_ok(&app, "/v1/models").await;
    assert_eq!(list["object"], "list");
    assert_eq!(list["has_more"], false);
    assert!(list["data"].is_array());
    let m = &list["data"][0];
    assert!(m["id"].is_string());
    assert_eq!(m["object"], "model");
    assert_eq!(m["type"], "model");
    assert!(m["display_name"].is_string());
    assert!(is_int(&m["created"]), "created は整数: {m}");
    assert!(m["owned_by"].is_string());
    assert!(is_int(&m["context_window"]));
    assert!(is_int(&m["context_length"]));
    assert!(is_int(&m["max_context_length"]));
    assert!(m["model_id"].is_string());
    assert!(m["model_dir"].is_string());
    assert!(m["quant"].is_string());
    assert!(is_int(&m["slots"]));
    assert!(is_int(&m["layers"]));
    let aliases = m["aliases"].as_array().expect("aliases は配列");
    assert!(aliases.iter().all(Value::is_string));
    assert!(
        aliases.iter().all(|a| a != CANONICAL),
        "aliases に canonical が入る"
    );
    let caps = m["capabilities"]
        .as_object()
        .expect("capabilities は object");
    assert!(caps.values().all(Value::is_boolean), "capabilities は bool");

    // Ollama tags
    let tags = get_ok(&app, "/api/tags").await;
    let t = &tags["models"][0];
    assert!(t["name"].is_string());
    assert!(t["model"].is_string());
    assert_rfc3339_secs(&t["modified_at"], "tags modified_at");
    assert_eq!(t["size"], 0);
    assert_digest(&t["digest"], "tags digest");
    assert_details(&t["details"], QUANT);

    // Ollama show
    let (status, show) = post_json(&app, "/api/show", &json!({"model": CANONICAL})).await;
    assert_eq!(status, StatusCode::OK);
    for key in ["license", "modelfile", "parameters", "template"] {
        assert!(show[key].is_string(), "show {key} は文字列: {show}");
    }
    assert_eq!(show["capabilities"], json!(["completion"]));
    assert_rfc3339_secs(&show["modified_at"], "show modified_at");
    let info = show["model_info"]
        .as_object()
        .expect("model_info は object");
    assert!(info["general.architecture"].is_string());
    assert!(info["general.name"].is_string());
    assert!(is_int(&info["denno.context_length"]));
    assert!(is_int(&info["denno.block_count"]));
    assert!(is_int(&info["denno.kv_slot_count"]));
    assert!(info["denno.quantization"].is_string());

    // Ollama ps
    let ps = get_ok(&app, "/api/ps").await;
    let p = &ps["models"][0];
    assert!(p["name"].is_string());
    assert!(p["model"].is_string());
    assert_eq!(p["size"], 0);
    assert_eq!(p["size_vram"], 0);
    assert_digest(&p["digest"], "ps digest");
    assert_rfc3339_secs(&p["expires_at"], "ps expires_at");
    assert_details(&p["details"], QUANT);

    // /ready
    let ready = get_ok(&app, "/ready").await;
    assert!(ready["status"].is_string());
    assert!(ready["ready"].is_boolean());
    assert!(ready["draining"].is_boolean());
    assert!(ready["model_loaded"].is_boolean());
    assert!(ready["worker_alive"].is_boolean());
    assert!(ready["model"].is_string());
    assert!(is_int(&ready["context_length"]));
    assert!(is_int(&ready["pending"]));
    assert!(is_int(&ready["in_flight"]));
    assert!(ready["aborts"].is_object());
    assert!(ready["limits"].is_object());
}

// ---------------------------------------------------------------------------
// 6. 繰り返し呼び出しの安定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn responses_are_stable_across_repeated_calls() {
    let (app, _state) = app();

    // 時刻系フィールドを持たない経路は本文が完全一致する。
    let a = get_ok(&app, "/v1/models").await;
    let b = get_ok(&app, "/v1/models").await;
    assert_eq!(a, b, "/v1/models が呼ぶたびに変わる");

    let a = get_ok(&app, "/ready").await;
    let b = get_ok(&app, "/ready").await;
    assert_eq!(a, b, "/ready が呼ぶたびに変わる");

    // 時刻系は除いて一致する (id / context / quant / details は不変)。
    let a = get_ok(&app, "/api/tags").await;
    let b = get_ok(&app, "/api/tags").await;
    assert_eq!(
        without_path(a, &["models", "0", "modified_at"]),
        without_path(b, &["models", "0", "modified_at"]),
        "tags の時刻以外が変わる"
    );

    let show_a = post_json(&app, "/api/show", &json!({"model": CANONICAL}))
        .await
        .1;
    let show_b = post_json(&app, "/api/show", &json!({"model": CANONICAL}))
        .await
        .1;
    assert_eq!(
        without_path(show_a, &["modified_at"]),
        without_path(show_b, &["modified_at"]),
        "show の時刻以外が変わる"
    );

    let ps_a = get_ok(&app, "/api/ps").await;
    let ps_b = get_ok(&app, "/api/ps").await;
    assert_eq!(
        without_path(ps_a, &["models", "0", "expires_at"]),
        without_path(ps_b, &["models", "0", "expires_at"]),
        "ps の expires_at 以外が変わる"
    );

    // 全経路の id / context / quant が 2 回目も同じ。
    let m = &get_ok(&app, "/v1/models").await["data"][0].clone();
    assert_eq!(m["id"], CANONICAL);
    assert_eq!(m["context_length"], EFFECTIVE_CTX);
    assert_eq!(m["quant"], QUANT);
}

// ---------------------------------------------------------------------------
// 7. 生成中でもメタデータはブロックしない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metadata_is_available_while_a_generation_runs() {
    let (app, state) = app();

    // SlowModel (2ms/step) + max_tokens 40 で ~80ms の生成窓を作る。
    let gen_app = app.clone();
    let generation = tokio::spawn(async move {
        post_json(
            &gen_app,
            "/v1/chat/completions",
            &json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 40,
                "stream": false,
            }),
        )
        .await
    });

    // ワーカーがジョブを掴むまで待つ (in_flight > 0)。
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while state.scheduler.in_flight() == 0 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "生成が開始されない (in_flight=0 のまま)"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // 生成中に全メタデータ経路を叩く。engine ロックを取らないので即座に返る。
    let list = tokio::time::timeout(Duration::from_secs(2), get_ok(&app, "/v1/models"))
        .await
        .expect("/v1/models が生成中にブロックした");
    assert_eq!(list["data"][0]["id"], CANONICAL);
    assert_eq!(list["data"][0]["context_length"], EFFECTIVE_CTX);

    let ready = tokio::time::timeout(Duration::from_secs(2), get_ok(&app, "/ready"))
        .await
        .expect("/ready が生成中にブロックした");
    assert_eq!(ready["model"], CANONICAL);
    assert_eq!(ready["context_length"], EFFECTIVE_CTX);
    assert!(
        ready["in_flight"].as_u64().unwrap_or(0) >= 1,
        "生成中なのに in_flight=0"
    );

    let tags = tokio::time::timeout(Duration::from_secs(2), get_ok(&app, "/api/tags"))
        .await
        .expect("/api/tags が生成中にブロックした");
    assert_eq!(tags["models"][0]["name"], CANONICAL);

    let show = tokio::time::timeout(
        Duration::from_secs(2),
        post_json(&app, "/api/show", &json!({"model": CANONICAL})),
    )
    .await
    .expect("/api/show が生成中にブロックした");
    assert_eq!(show.0, StatusCode::OK);
    assert_eq!(show.1["model_info"]["denno.context_length"], EFFECTIVE_CTX);

    let ps = tokio::time::timeout(Duration::from_secs(2), get_ok(&app, "/api/ps"))
        .await
        .expect("/api/ps が生成中にブロックした");
    assert_eq!(ps["models"][0]["name"], CANONICAL);

    // 生成自体は完走する。
    let (status, body) = generation.await.expect("生成タスクが panic");
    assert_eq!(status, StatusCode::OK, "生成が失敗: {body}");
    assert_eq!(body["model"], CANONICAL);
}
