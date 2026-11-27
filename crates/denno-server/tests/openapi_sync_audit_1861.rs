//! task 1861: `docs/openapi.yaml` と denno-server の axum ルータの
//! パス + メソッドのパリティ監査。
//!
//! `tests/openapi_contract.rs` (task 893) と `tests/openapi_routes_1636.rs`
//! (task 1636) は代表ステータスや認証・スキーマまで見る。このファイルは
//! 監査の主眼を「経路のドリフト (404 / 405) を落とすこと」に絞る:
//!
//! 1. 仕様の `x-denno-impl: engine` operation と、ルータが登録する
//!    (method, path) が双方向で過不足なく一致する。
//! 2. 仕様の engine operation を 1 本ずつ実リクエストで叩き、404 と 405 を
//!    返さない (ルートが生きたまま本文検証へ届いている) ことを確認する。
//! 3. 返ったステータスが、その operation に仕様が書いているステータスの
//!    いずれかである (doc と実装のステータスドリフトも同時に落とす)。
//! 4. `x-denno-impl: flash-cli` の operation は denno-server のルータには
//!    無い (serve-flash 専用)。engine 側で 404 になることを固定し、
//!    意図的な除外であることをテストで表明する。
//!
//! YAML ライブラリは使わない (依存を増やさない)。行ベースのパーサは
//! `openapi_contract.rs` / `openapi_routes_1636.rs` と同じ方針で、この
//! ファイル内に独立して閉じている。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use tower::ServiceExt;

/// 仕様書 (テストファイルからの相対)。
const SPEC: &str = include_str!("../../../docs/openapi.yaml");
/// メインルータの定義。
const ROUTER_SRC: &str = include_str!("../src/lib.rs");
/// `.merge` される Ollama サブルータ (`/api/show` / `/api/ps`)。
const OLLAMA_SRC: &str = include_str!("../src/ollama.rs");

/// (METHOD, path) の組。`path` は仕様と同じ `{param}` 表記に正規化する。
type Op = (String, String);

fn op(method: &str, path: &str) -> Op {
    (method.to_string(), path.to_string())
}

// ---------------------------------------------------------------------------
// 仕様書パーサ
// ---------------------------------------------------------------------------

/// `paths:` 配下から (method, path, x-denno-impl) を取り出す。
fn parse_spec() -> Vec<(Op, String)> {
    let mut out: Vec<(Op, String)> = Vec::new();
    let mut in_paths = false;
    let mut cur_path: Option<String> = None;
    let mut cur_key: Option<Op> = None;
    let mut cur_impl: Option<String> = None;

    let flush = |out: &mut Vec<(Op, String)>, key: &mut Option<Op>, imp: &mut Option<String>| {
        if let Some(k) = key.take() {
            let i = imp
                .take()
                .unwrap_or_else(|| panic!("仕様の {} {} に x-denno-impl が無い", k.0, k.1));
            out.push((k, i));
        }
    };

    for line in SPEC.lines() {
        let indent = line.len() - line.trim_start().len();
        let t = line.trim();
        if indent == 0 {
            if t == "paths:" {
                in_paths = true;
            } else if in_paths {
                flush(&mut out, &mut cur_key, &mut cur_impl);
                in_paths = false;
            }
            continue;
        }
        if !in_paths || t.is_empty() {
            continue;
        }
        if indent == 2 && t.starts_with('/') && t.ends_with(':') {
            flush(&mut out, &mut cur_key, &mut cur_impl);
            cur_path = Some(t.trim_end_matches(':').to_string());
            continue;
        }
        if indent == 4 {
            let name = t.trim_end_matches(':');
            let method = match name {
                "get" => Some("GET"),
                "post" => Some("POST"),
                "delete" => Some("DELETE"),
                "put" => Some("PUT"),
                "patch" => Some("PATCH"),
                _ => None,
            };
            if let Some(m) = method {
                flush(&mut out, &mut cur_key, &mut cur_impl);
                let p = cur_path.clone().expect("メソッドがパスの外にある");
                cur_key = Some(op(m, &p));
            }
            continue;
        }
        if indent == 6 {
            if let Some(rest) = t.strip_prefix("x-denno-impl:") {
                cur_impl = Some(rest.trim().to_string());
            }
        }
    }
    flush(&mut out, &mut cur_key, &mut cur_impl);
    assert!(!out.is_empty(), "仕様に paths が 1 つも無い");
    out
}

/// 仕様の operation に書かれているステータスコードの集合。
fn documented_statuses(want: &Op) -> BTreeSet<u16> {
    let mut out = BTreeSet::new();
    let mut in_paths = false;
    let mut cur_path = String::new();
    let mut in_target = false;

    for line in SPEC.lines() {
        let indent = line.len() - line.trim_start().len();
        let t = line.trim();
        if indent == 0 {
            in_paths = t == "paths:";
            in_target = false;
            continue;
        }
        if !in_paths || t.is_empty() {
            continue;
        }
        if indent == 2 && t.starts_with('/') && t.ends_with(':') {
            cur_path = t.trim_end_matches(':').to_string();
            in_target = false;
        } else if indent == 4 {
            let name = t.trim_end_matches(':');
            let method = match name {
                "get" => Some("GET"),
                "post" => Some("POST"),
                "delete" => Some("DELETE"),
                "put" => Some("PUT"),
                "patch" => Some("PATCH"),
                _ => None,
            };
            in_target = method == Some(want.0.as_str()) && cur_path == want.1;
        } else if indent == 8 && in_target {
            let raw = t.trim_end_matches(':').trim_matches('\'');
            if let Ok(code) = raw.parse::<u16>() {
                out.insert(code);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// ルータ定義パーサ
// ---------------------------------------------------------------------------

/// `const NAME: &str = "VALUE";` (1 行 1 定数) を解決する。
fn str_consts(src: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in src.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix("const ") else {
            continue;
        };
        let Some((name, tail)) = rest.split_once(": &str = \"") else {
            continue;
        };
        let Some(end) = tail.find('"') else { continue };
        out.insert(name.trim().to_string(), tail[..end].to_string());
    }
    out
}

/// axum の `:id` を仕様の `{id}` へ (セグメント単位)。
fn normalize(path: &str) -> String {
    path.split('/')
        .map(|seg| match seg.strip_prefix(':') {
            Some(name) => format!("{{{name}}}"),
            None => seg.to_string(),
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn route_lines(src: &str, consts: &BTreeMap<String, String>) -> Vec<Op> {
    let mut out = Vec::new();
    for line in src.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix(".route(") else {
            continue;
        };
        let (raw, tail) = if let Some(after) = rest.strip_prefix('"') {
            let end = after
                .find('"')
                .unwrap_or_else(|| panic!("閉じクォートが無い: {t}"));
            (after[..end].to_string(), &after[end + 1..])
        } else {
            let comma = rest
                .find(',')
                .unwrap_or_else(|| panic!("定数 route のカンマが無い: {t}"));
            let name = rest[..comma].trim();
            let value = consts
                .get(name)
                .unwrap_or_else(|| panic!("パス定数 {name} の定義が見つからない"));
            (value.clone(), &rest[comma..])
        };
        let method = if tail.contains("get(") {
            "GET"
        } else if tail.contains("post(") {
            "POST"
        } else if tail.contains("delete(") {
            "DELETE"
        } else if tail.contains("put(") {
            "PUT"
        } else {
            panic!("未知のメソッド種別: {t}")
        };
        out.push(op(method, &normalize(&raw)));
    }
    out
}

/// `router()` が登録する (method, path) の集合。
fn registered_routes() -> BTreeSet<Op> {
    let consts = str_consts(ROUTER_SRC);
    let mut out: BTreeSet<Op> = route_lines(ROUTER_SRC, &consts).into_iter().collect();
    // `.merge` は既知の 2 本だけ。知らないサブルータが増えたら落とす。
    let merges: Vec<&str> = ROUTER_SRC
        .lines()
        .filter_map(|l| l.trim().strip_prefix(".merge("))
        .collect();
    assert_eq!(
        merges.len(),
        2,
        "router() の .merge が 2 本でない: {merges:?}"
    );
    assert!(
        merges[0].starts_with("cache_admin_router()"),
        "未知のサブルータ: {}",
        merges[0]
    );
    assert!(
        merges[1].starts_with("ollama::admin_router()"),
        "未知のサブルータ: {}",
        merges[1]
    );
    out.extend(route_lines(OLLAMA_SRC, &BTreeMap::new()));
    assert!(!out.is_empty(), "router() の .route(...) を 1 つも読めない");
    out
}

// ---------------------------------------------------------------------------
// テスト用ルータ
// ---------------------------------------------------------------------------

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-3B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

/// 1 operation 分の最小リクエスト。
struct Probe {
    method: &'static str,
    /// 仕様上のパス (`{id}` 表記)。
    path: &'static str,
    /// 実際に投げる URI (パラメータを具体値へ)。
    uri: &'static str,
    body: Option<&'static str>,
}

fn probes() -> Vec<Probe> {
    let valid_msg =
        r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
    let show_body = r#"{"model":"denno-test"}"#;
    vec![
        Probe {
            method: "GET",
            path: "/health",
            uri: "/health",
            body: None,
        },
        Probe {
            method: "GET",
            path: "/ready",
            uri: "/ready",
            body: None,
        },
        Probe {
            method: "GET",
            path: "/metrics",
            uri: "/metrics",
            body: None,
        },
        Probe {
            method: "GET",
            path: "/v1/models",
            uri: "/v1/models",
            body: None,
        },
        Probe {
            method: "GET",
            path: "/v1/models/{id}",
            uri: "/v1/models/denno-test",
            body: None,
        },
        Probe {
            method: "POST",
            path: "/v1/messages",
            uri: "/v1/messages",
            body: Some(valid_msg),
        },
        Probe {
            method: "POST",
            path: "/v1/messages/count_tokens",
            uri: "/v1/messages/count_tokens",
            body: Some(valid_msg),
        },
        Probe {
            method: "POST",
            path: "/v1/chat/completions",
            uri: "/v1/chat/completions",
            body: Some(valid_msg),
        },
        Probe {
            method: "POST",
            path: "/v1/completions",
            uri: "/v1/completions",
            body: Some(valid_msg),
        },
        Probe {
            method: "GET",
            path: "/v1/cache/stats",
            uri: "/v1/cache/stats",
            body: None,
        },
        Probe {
            method: "DELETE",
            path: "/v1/cache",
            uri: "/v1/cache",
            body: None,
        },
        Probe {
            method: "GET",
            path: "/api/tags",
            uri: "/api/tags",
            body: None,
        },
        Probe {
            method: "GET",
            path: "/api/version",
            uri: "/api/version",
            body: None,
        },
        Probe {
            method: "POST",
            path: "/api/chat",
            uri: "/api/chat",
            body: Some(valid_msg),
        },
        Probe {
            method: "POST",
            path: "/api/generate",
            uri: "/api/generate",
            body: Some(valid_msg),
        },
        Probe {
            method: "POST",
            path: "/api/show",
            uri: "/api/show",
            body: Some(show_body),
        },
        Probe {
            method: "GET",
            path: "/api/ps",
            uri: "/api/ps",
            body: None,
        },
        Probe {
            method: "GET",
            path: "/v1/telemetry/ws",
            uri: "/v1/telemetry/ws",
            body: None,
        },
    ]
}

async fn send(app: &Router, method: &str, uri: &str, body: Option<&str>) -> StatusCode {
    let mut req = Request::builder().method(method).uri(uri);
    let payload = match body {
        None => Body::empty(),
        Some(b) => {
            req = req.header("content-type", "application/json");
            Body::from(b.to_string())
        }
    };
    let req = req.body(payload).unwrap();
    app.clone().oneshot(req).await.unwrap().status()
}

// ---------------------------------------------------------------------------
// 監査
// ---------------------------------------------------------------------------

/// 1. 仕様の engine operation と、ルータの登録ルートが双方向で一致する。
#[test]
fn documented_engine_ops_match_registered_routes() {
    let spec = parse_spec();
    let documented: BTreeSet<Op> = spec
        .iter()
        .filter(|(_, imp)| imp == "engine")
        .map(|(o, _)| o.clone())
        .collect();
    let registered = registered_routes();

    let only_doc: Vec<&Op> = documented.difference(&registered).collect();
    let only_router: Vec<&Op> = registered.difference(&documented).collect();
    assert!(
        only_doc.is_empty(),
        "仕様にだけある engine 経路 (ルータ未登録 = 404 になる): {only_doc:?}"
    );
    assert!(
        only_router.is_empty(),
        "ルータにだけある経路 (仕様の追随漏れ): {only_router:?}"
    );

    // 監査表 (probes) が engine operation を網羅していること。
    let probed: BTreeSet<Op> = probes().iter().map(|p| op(p.method, p.path)).collect();
    assert_eq!(
        probed, documented,
        "監査表と仕様の engine operation がずれている"
    );
}

/// 2. 仕様の engine operation は 404 も 405 も返さない。
#[tokio::test]
async fn every_documented_engine_route_is_live() {
    let app = app();
    for p in probes() {
        let status = send(&app, p.method, p.uri, p.body).await;
        assert_ne!(
            status,
            StatusCode::NOT_FOUND,
            "{} {} が 404 (ルート未登録のドリフト)",
            p.method,
            p.path
        );
        assert_ne!(
            status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{} {} が 405 (メソッド不一致のドリフト)",
            p.method,
            p.path
        );
    }
}

/// 3. 返ったステータスが仕様の記載のいずれかである (ステータスドリフト検出)。
#[tokio::test]
async fn every_documented_engine_route_returns_a_documented_status() {
    let app = app();
    for p in probes() {
        let key = op(p.method, p.path);
        let documented = documented_statuses(&key);
        assert!(
            !documented.is_empty(),
            "{} {} にステータスが書かれていない",
            p.method,
            p.path
        );
        let status = send(&app, p.method, p.uri, p.body).await;
        assert!(
            documented.contains(&status.as_u16()),
            "{} {} が {} を返した (仕様は {:?})",
            p.method,
            p.path,
            status.as_u16(),
            documented
        );
    }
}

/// 4. `flash-cli` 実装の operation は denno-server のルータには無い。
///    engine 側で 404 になることが「意図的な除外」の表明。
#[tokio::test]
async fn flash_cli_ops_are_excluded_from_engine_router() {
    let app = app();
    let registered = registered_routes();
    let flash: Vec<Op> = parse_spec()
        .into_iter()
        .filter(|(_, imp)| imp == "flash-cli")
        .map(|(o, _)| o)
        .collect();
    assert!(!flash.is_empty(), "flash-cli の operation が仕様に無い");

    for (method, path) in flash {
        assert!(
            !registered.contains(&(method.clone(), path.clone())),
            "flash-cli 専用の {method} {path} が engine ルータに登録されている"
        );
        // 具体 URI は `{param}` を固定のダミー値に置き換える。
        let uri = path.replace("{name}", "audit");
        let status = send(&app, &method, &uri, None).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "flash-cli 専用の {method} {path} が engine で 404 でない ({status})"
        );
    }
}
