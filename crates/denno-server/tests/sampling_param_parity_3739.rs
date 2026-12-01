//! task 3739: サンプリング / stop パラメータの **engine 側設定パリティ**。
//!
//! 5 経路 (`/v1/messages`, `/v1/chat/completions`, `/v1/completions`,
//! `/api/chat`, `/api/generate`) に同じ論理値を送り、各ハンドラが engine へ
//! 渡す直前に組んだ [`GenParams`] を `denno_server::param_capture` (テスト専用
//! フック。feature `test-hooks`) で取り出して比較する。
//!
//! 見るのは 3 点だけ:
//! 1. 同じ値 → 同じ engine 設定
//! 2. 未指定 → 同じ既定 (違う場合は理由付きで固定)
//! 3. 範囲外 → 4xx か、同じ文書化されたクランプ
//!
//! 生成そのもの (出力テキスト) は既存テストの担当:
//! - 経路間の判定差: `sampling_params_parity_3071.rs`
//! - 各経路の境界: `openai_params_bounds_2259.rs` / `anthropic_temp_topp_edge_2449.rs`
//!   / `ollama_options_edges_2694.rs` / `anthropic_stop_seq_edge_2439.rs`
//!
//! 意図的な経路差 (ここでは「そうなっている」を固定する):
//! - `top_k` は Anthropic だけが engine に渡す。OpenAI に該当フィールドは無く、
//!   Ollama は docs/api.md が「未知フィールド (`options.top_k`) は無視」と明記。
//! - `seed` は OpenAI だけが engine に渡す (Anthropic に seed は無く、Ollama は
//!   docs/api.md が `options.seed` を無視すると明記)。
//! - `temperature` / `top_p` の範囲検証は OpenAI だけ (0..=2 / (0,1])。Anthropic と
//!   Ollama は範囲を拒否せず素通しする (docs/api.md の各節 + 3071 が固定)。
//! - `max_tokens` / `num_predict` の 0 と負値: OpenAI / Anthropic の `0` は
//!   「prefill のみ」で 0、Ollama の `num_predict <= 0` は「未指定」で既定 1024
//!   (docs/api.md の Ollama 節)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::{Engine, GenParams};
use denno_server::{param_capture, AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;

const OA_CHAT: &str = "/v1/chat/completions";
const OA_CMPL: &str = "/v1/completions";
const ANTH: &str = "/v1/messages";
const OL_CHAT: &str = "/api/chat";
const OL_GEN: &str = "/api/generate";

/// 5 経路すべて。値が共通なフィールドの比較に使う。
const ALL: [&str; 5] = [OA_CHAT, OA_CMPL, ANTH, OL_CHAT, OL_GEN];

/// 同じプロセス内の記録フックを共有するため、テストを直列化する。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn app_with_cap(cap: Option<f32>) -> Router {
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
        temperature_cap: cap,
    });
    denno_server::router(state)
}

fn app() -> Router {
    app_with_cap(None)
}

async fn send(app: &Router, uri: &str, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// 送信して、その経路が engine へ渡した [`GenParams`] を取り出す。
/// 記録は「engine へ渡す直前」なので 4xx では記録されない。
async fn send_capture(app: &Router, uri: &str, body: &str) -> (StatusCode, Option<GenParams>) {
    let (status, _) = send(app, uri, body).await;
    (status, param_capture::take_last(uri))
}

// ---------- リクエスト本文の組み立て ----------

/// 経路ごとの「同じ論理値」を、その経路の名前で書く。
#[derive(Default, Clone)]
struct Spec {
    /// 生の JSON 数値トークン (`"-1"`, `"1e39"` 等も渡せる)
    temperature: Option<&'static str>,
    top_p: Option<&'static str>,
    top_k: Option<&'static str>,
    seed: Option<&'static str>,
    /// 生の JSON 値 (`["t7"]` / `""` 等)
    stop: Option<&'static str>,
    max_tokens: Option<&'static str>,
}

fn body_for(route: &str, s: &Spec) -> String {
    match route {
        OA_CHAT | OA_CMPL => {
            let mut extra = String::new();
            if let Some(v) = s.temperature {
                extra.push_str(&format!(",\"temperature\":{v}"));
            }
            if let Some(v) = s.top_p {
                extra.push_str(&format!(",\"top_p\":{v}"));
            }
            if let Some(v) = s.top_k {
                // OpenAI に top_k は無い。未知フィールドとして無視されることを見る。
                extra.push_str(&format!(",\"top_k\":{v}"));
            }
            if let Some(v) = s.seed {
                extra.push_str(&format!(",\"seed\":{v}"));
            }
            if let Some(v) = s.stop {
                extra.push_str(&format!(",\"stop\":{v}"));
            }
            if let Some(v) = s.max_tokens {
                extra.push_str(&format!(",\"max_tokens\":{v}"));
            }
            if route == OA_CHAT {
                format!(
                    "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"t0\"}}]{extra}}}"
                )
            } else {
                format!("{{\"model\":\"denno-test\",\"prompt\":\"t0\"{extra}}}")
            }
        }
        ANTH => {
            let mut extra = String::new();
            if let Some(v) = s.temperature {
                extra.push_str(&format!(",\"temperature\":{v}"));
            }
            if let Some(v) = s.top_p {
                extra.push_str(&format!(",\"top_p\":{v}"));
            }
            if let Some(v) = s.top_k {
                extra.push_str(&format!(",\"top_k\":{v}"));
            }
            if let Some(v) = s.seed {
                // Anthropic に seed は無い。未知フィールド。
                extra.push_str(&format!(",\"seed\":{v}"));
            }
            if let Some(v) = s.stop {
                extra.push_str(&format!(",\"stop_sequences\":{v}"));
            }
            let max_tokens = match s.max_tokens {
                Some(v) => format!(",\"max_tokens\":{v}"),
                // 未指定時の既定 (1024) を経路間で比べるため、フィールドごと省く。
                None => String::new(),
            };
            format!(
                "{{\"model\":\"denno-test\"{max_tokens},\"messages\":[{{\"role\":\"user\",\"content\":\"t0\"}}]{extra}}}"
            )
        }
        OL_CHAT | OL_GEN => {
            let mut opts = String::new();
            if let Some(v) = s.temperature {
                opts.push_str(&format!(",\"temperature\":{v}"));
            }
            if let Some(v) = s.top_p {
                opts.push_str(&format!(",\"top_p\":{v}"));
            }
            if let Some(v) = s.top_k {
                // docs/api.md: Ollama の未知フィールド (`options.top_k`) は無視。
                opts.push_str(&format!(",\"top_k\":{v}"));
            }
            if let Some(v) = s.seed {
                // docs/api.md: `options.seed` も無視。
                opts.push_str(&format!(",\"seed\":{v}"));
            }
            if let Some(v) = s.stop {
                opts.push_str(&format!(",\"stop\":{v}"));
            }
            if let Some(v) = s.max_tokens {
                opts.push_str(&format!(",\"num_predict\":{v}"));
            }
            let options = if opts.is_empty() {
                String::new()
            } else {
                format!(",\"options\":{{{}}}", &opts[1..])
            };
            if route == OL_CHAT {
                format!(
                    "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"t0\"}}],\"stream\":false{options}}}"
                )
            } else {
                format!("{{\"model\":\"denno-test\",\"prompt\":\"t0\",\"stream\":false{options}}}")
            }
        }
        other => panic!("unknown route {other}"),
    }
}

/// 全経路に同じ Spec を送り、engine 設定が一致することを確かめる。
/// `pick` で比較するフィールドを選ぶ。
async fn assert_uniform<T: PartialEq + std::fmt::Debug>(
    app: &Router,
    spec: &Spec,
    pick: impl Fn(&GenParams) -> T,
    expected: T,
) {
    for route in ALL {
        let body = body_for(route, spec);
        let (status, captured) = send_capture(app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        let params = captured.unwrap_or_else(|| panic!("{route}: 記録が無い: {body}"));
        assert_eq!(pick(&params), expected, "{route}: {body}");
    }
}

// ===========================================================================
// temperature: 同じ値 → 同じ engine 設定 / 未指定 → 全経路 None
// ===========================================================================

#[tokio::test]
async fn temperature_parity_and_default() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    for (tok, v) in [("0", 0.0f32), ("0.5", 0.5), ("1", 1.0), ("2", 2.0)] {
        let spec = Spec {
            temperature: Some(tok),
            ..Default::default()
        };
        assert_uniform(&app, &spec, |p| p.temperature, Some(v)).await;
    }

    // 未指定: どの経路も None (sampler 既定 1.0 をハンドラは上書きしない)。
    let spec = Spec::default();
    assert_uniform(&app, &spec, |p| p.temperature, None).await;
}

// ===========================================================================
// top_p: 同じ値 → 同じ engine 設定 / 未指定 → 全経路 None
// ===========================================================================

#[tokio::test]
async fn top_p_parity_and_default() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    for (tok, v) in [("0.5", 0.5f32), ("1", 1.0)] {
        let spec = Spec {
            top_p: Some(tok),
            ..Default::default()
        };
        assert_uniform(&app, &spec, |p| p.top_p, Some(v)).await;
    }
    let spec = Spec::default();
    assert_uniform(&app, &spec, |p| p.top_p, None).await;
}

// ===========================================================================
// stop / stop_sequences: 同じ値 → 同じ engine 設定 (空文字は全経路で捨てる)
// ===========================================================================

#[tokio::test]
async fn stop_parity_and_empty_filtering() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    // 配列 1 件。
    let spec = Spec {
        stop: Some("[\"t7\"]"),
        ..Default::default()
    };
    assert_uniform(
        &app,
        &spec,
        |p| p.stop_sequences.clone(),
        vec!["t7".to_string()],
    )
    .await;

    // 空文字だけ → 全経路で空 (engine 側設定も一致)。
    let spec = Spec {
        stop: Some("[\"\"]"),
        ..Default::default()
    };
    assert_uniform(
        &app,
        &spec,
        |p| p.stop_sequences.clone(),
        Vec::<String>::new(),
    )
    .await;

    // 空文字混じりは空だけ捨てる (task 3739 で Anthropic も同じにした)。
    let spec = Spec {
        stop: Some("[\"\",\"t7\",\"\"]"),
        ..Default::default()
    };
    assert_uniform(
        &app,
        &spec,
        |p| p.stop_sequences.clone(),
        vec!["t7".to_string()],
    )
    .await;

    // OpenAI / Ollama は文字列 1 本も同じ 1 要素配列になる。
    let spec = Spec {
        stop: Some("\"t7\""),
        ..Default::default()
    };
    for route in [OA_CHAT, OA_CMPL, OL_CHAT, OL_GEN] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        let params = captured.unwrap();
        assert_eq!(
            params.stop_sequences,
            vec!["t7".to_string()],
            "{route}: {body}"
        );
    }
}

// ===========================================================================
// max_tokens / num_predict: 既定・clamp は一致、0 の意味だけ文書化された差
// ===========================================================================

#[tokio::test]
async fn max_tokens_parity_defaults_and_clamp() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    // 明示 8 → 全経路 8。
    let spec = Spec {
        max_tokens: Some("8"),
        ..Default::default()
    };
    assert_uniform(&app, &spec, |p| p.max_tokens, 8).await;

    // 未指定 → 全経路 1024 (DEFAULT_MAX_TOKENS)。
    let spec = Spec::default();
    assert_uniform(&app, &spec, |p| p.max_tokens, 1024).await;

    // 上限超え → 全経路 4096 (MAX_TOKENS_CLAMP)。
    let spec = Spec {
        max_tokens: Some("100000"),
        ..Default::default()
    };
    assert_uniform(&app, &spec, |p| p.max_tokens, 4096).await;

    // 0 の意味は経路で違う (docs/api.md): OpenAI / Anthropic は 0 = prefill のみ、
    // Ollama は num_predict=0 を「未指定」として既定 1024。
    let spec = Spec {
        max_tokens: Some("0"),
        ..Default::default()
    };
    for route in [OA_CHAT, OA_CMPL, ANTH] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(captured.unwrap().max_tokens, 0, "{route}: {body}");
    }
    for route in [OL_CHAT, OL_GEN] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(captured.unwrap().max_tokens, 1024, "{route}: {body}");
    }
}

// ===========================================================================
// 経路固有フィールド: top_k は Anthropic だけ、seed は OpenAI だけ
// ===========================================================================

#[tokio::test]
async fn top_k_only_mapped_by_anthropic() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    let spec = Spec {
        top_k: Some("40"),
        ..Default::default()
    };

    // Anthropic は engine に渡す。
    let body = body_for(ANTH, &spec);
    let (status, captured) = send_capture(&app, ANTH, &body).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(captured.unwrap().top_k, Some(40), "{body}");

    // OpenAI (未知フィールド) と Ollama (docs が無視と明記) は None のまま。
    for route in [OA_CHAT, OA_CMPL, OL_CHAT, OL_GEN] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(captured.unwrap().top_k, None, "{route}: {body}");
    }
}

#[tokio::test]
async fn seed_only_mapped_by_openai() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    // OpenAI: 42 → 42、-1 → 2 の補数 (u64::MAX)。両 API で同じ。
    let spec = Spec {
        seed: Some("42"),
        ..Default::default()
    };
    for route in [OA_CHAT, OA_CMPL] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(captured.unwrap().seed, Some(42), "{route}: {body}");
    }

    let spec = Spec {
        seed: Some("-1"),
        ..Default::default()
    };
    for route in [OA_CHAT, OA_CMPL] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(captured.unwrap().seed, Some(u64::MAX), "{route}: {body}");
    }
    // Anthropic / Ollama は seed を engine に渡さない (未知フィールド)。
    for route in [ANTH, OL_CHAT, OL_GEN] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(captured.unwrap().seed, None, "{route}: {body}");
    }
}

// ===========================================================================
// 範囲外: OpenAI は 4xx、Anthropic / Ollama は素通し (docs の意図差)
// ===========================================================================

#[tokio::test]
async fn out_of_range_handling_is_documented() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    // temperature の範囲外: OpenAI だけ 400。他は同じ値のまま engine へ。
    for (tok, v) in [("-1", -1.0f32), ("3", 3.0)] {
        let spec = Spec {
            temperature: Some(tok),
            ..Default::default()
        };
        for route in [OA_CHAT, OA_CMPL] {
            let body = body_for(route, &spec);
            let (status, captured) = send_capture(&app, route, &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{route}: {body}");
            assert!(captured.is_none(), "{route}: 400 で記録された: {body}");
        }
        for route in [ANTH, OL_CHAT, OL_GEN] {
            let body = body_for(route, &spec);
            let (status, captured) = send_capture(&app, route, &body).await;
            assert_eq!(status, StatusCode::OK, "{route}: {body}");
            assert_eq!(captured.unwrap().temperature, Some(v), "{route}: {body}");
        }
    }

    // top_p の範囲外: OpenAI だけ 400。
    for (tok, v) in [("0", 0.0f32), ("1.5", 1.5)] {
        let spec = Spec {
            top_p: Some(tok),
            ..Default::default()
        };
        for route in [OA_CHAT, OA_CMPL] {
            let body = body_for(route, &spec);
            let (status, _) = send_capture(&app, route, &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{route}: {body}");
        }
        for route in [ANTH, OL_CHAT, OL_GEN] {
            let body = body_for(route, &spec);
            let (status, captured) = send_capture(&app, route, &body).await;
            assert_eq!(status, StatusCode::OK, "{route}: {body}");
            assert_eq!(captured.unwrap().top_p, Some(v), "{route}: {body}");
        }
    }

    // max_tokens = -1: OpenAI 400 / Anthropic 400 (usize 化失敗) /
    // Ollama は「未指定」で既定 1024 (docs/api.md)。
    let spec = Spec {
        max_tokens: Some("-1"),
        ..Default::default()
    };
    for route in [OA_CHAT, OA_CMPL, ANTH] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{route}: {body}");
        assert!(captured.is_none(), "{route}: {body}");
    }
    for route in [OL_CHAT, OL_GEN] {
        let body = body_for(route, &spec);
        let (status, captured) = send_capture(&app, route, &body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(captured.unwrap().max_tokens, 1024, "{route}: {body}");
    }
}

// ===========================================================================
// --temperature-cap: 未指定でも全経路が同じく cap する (task 3739 の修正点)
// ===========================================================================

#[tokio::test]
async fn temperature_cap_applies_to_absent_temperature_everywhere() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app_with_cap(Some(0.7));

    // 未指定 → 全経路 Some(0.7)。以前は OpenAI 経路だけ None (= 1.0) だった。
    let spec = Spec::default();
    assert_uniform(&app, &spec, |p| p.temperature, Some(0.7)).await;

    // 1.0 → 0.7 に丸められる。
    let spec = Spec {
        temperature: Some("1"),
        ..Default::default()
    };
    assert_uniform(&app, &spec, |p| p.temperature, Some(0.7)).await;

    // cap 未満はそのまま。
    let spec = Spec {
        temperature: Some("0.3"),
        ..Default::default()
    };
    assert_uniform(&app, &spec, |p| p.temperature, Some(0.3)).await;
}

// ===========================================================================
// 既知の例外を 1 か所に固定する (表の「差分」欄の根拠)
// ===========================================================================

#[tokio::test]
async fn known_route_differences_are_stable() {
    let _g = SERIAL.lock().await;
    param_capture::clear();
    let app = app();

    // top_k: Anthropic のみ。
    let spec = Spec {
        top_k: Some("40"),
        ..Default::default()
    };
    let (_, a) = send_capture(&app, ANTH, &body_for(ANTH, &spec)).await;
    let (_, o) = send_capture(&app, OL_CHAT, &body_for(OL_CHAT, &spec)).await;
    assert_eq!(a.unwrap().top_k, Some(40));
    assert_eq!(o.unwrap().top_k, None);

    // seed: OpenAI のみ。
    let spec = Spec {
        seed: Some("7"),
        ..Default::default()
    };
    let (_, o) = send_capture(&app, OA_CHAT, &body_for(OA_CHAT, &spec)).await;
    let (_, l) = send_capture(&app, OL_CHAT, &body_for(OL_CHAT, &spec)).await;
    assert_eq!(o.unwrap().seed, Some(7));
    assert_eq!(l.unwrap().seed, None);

    // JSON の数値として読めない stop (配列内の非文字列) は OpenAI が捨て、
    // Ollama は 400。どちらも既存テストが固定する文書化済みの差。
    let spec = Spec {
        stop: Some("[1]"),
        ..Default::default()
    };
    let (oa_status, oa) = send_capture(&app, OA_CHAT, &body_for(OA_CHAT, &spec)).await;
    assert_eq!(oa_status, StatusCode::OK);
    assert!(oa.unwrap().stop_sequences.is_empty());
    let (ol_status, _) = send_capture(&app, OL_CHAT, &body_for(OL_CHAT, &spec)).await;
    assert_eq!(ol_status, StatusCode::BAD_REQUEST);
}
