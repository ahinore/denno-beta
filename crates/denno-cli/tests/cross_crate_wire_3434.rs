//! task 3434: denno-server と denno-cli の **実ループバック** クロスクレート
//! ワイヤ互換スモーク。
//!
//! モックではなく、`denno_server::router` を実 TCP ソケット
//! (`127.0.0.1:0` の一時ポート) に `axum::serve` で載せ、本物の `denno` バイナリ
//! (`denno chat`) を子プロセスで起動して叩く。これで次を固定する:
//!
//! 1. `GET /v1/models` によるモデル解決 → `POST /v1/messages` (Anthropic SSE) が
//!    実サーバー越しに成立し、生成本文が stdout に出る
//! 2. 同じ経路を OpenAI (`POST /v1/chat/completions` + SSE) でも成立させる
//! 3. 同一プロンプト・greedy で 2 プロトコルの生成本文が一致する
//!    (chat テンプレート / サンプラ / SSE 組み立ての食い違いを検出)
//! 4. サーバーが API キーを要求するとき、CLI が 401 の JSON 封筒を
//!    エラーとして表面化し、REPL を壊さず終了する
//!
//! GPU・外部ネットワーク・固定ポートは使わない。エンジンは `testutil` の
//! `DummyModel` なので生成は決定的かつ即時。

use std::io::Write;
use std::net::SocketAddr;
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};

use denno_engine::testutil::dummy_engine;
use denno_server::{AppState, EngineInfo, Scheduler};

const MODEL: &str = "denno-test";
/// 決定的生成の基準 seed (DummyModel)。
const SEED: u64 = 3434;
/// 生成上限。DummyModel は EOS まで進むので十分小さい値でよい。
const MAX_TOKENS: usize = 16;

// ---------------------------------------------------------------------------
// 実ループバックサーバー
// ---------------------------------------------------------------------------

/// 一時ポートで `denno_server::router` を配信するバックグラウンドスレッド。
/// Drop で graceful shutdown する。
struct LoopbackServer {
    addr: SocketAddr,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// `api_key` を `Some` にすると認証必須のサーバーになる。
fn start_server(api_key: Option<&str>) -> LoopbackServer {
    let engine = dummy_engine(MODEL, Some(SEED)).expect("dummy engine");
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    let app = denno_server::router(state);

    // 先に同期ソケットで bind してポートを確定させ、テスト側が即座に URL を
    // 組み立てられるようにする。
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    listener.set_nonblocking(true).expect("nonblocking");
    let addr = listener.local_addr().expect("local_addr");

    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let join = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await
                .expect("serve");
        });
    });

    LoopbackServer {
        addr,
        shutdown: Some(tx),
        join: Some(join),
    }
}

// ---------------------------------------------------------------------------
// 本物の `denno` バイナリをクライアントとして駆動
// ---------------------------------------------------------------------------

/// `denno chat --api <api>` に 1 ターン分の stdin を流して結果を返す。
fn run_chat(server: &LoopbackServer, api: &str, api_key: Option<&str>) -> Output {
    let url = format!("http://{}", server.addr);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args([
        "chat",
        "--url",
        &url,
        "--api",
        api,
        "--max-tokens",
        &MAX_TOKENS.to_string(),
        "--temperature",
        "0",
        "--timeout",
        "30",
    ]);
    if let Some(key) = api_key {
        cmd.args(["--api-key", key]);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn denno chat");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(b"t0\n")
        .expect("write prompt");
    drop(child.stdin.take());
    child.wait_with_output().expect("wait denno chat")
}

fn stdout_text(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).to_string()
}

fn stderr_text(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).to_string()
}

/// 生成本文が空でなく、CLI がターンをエラーにしていないこと。
fn assert_clean_turn(out: &Output, api: &str) {
    assert!(
        out.status.success(),
        "[{api}] denno chat が失敗: status={:?} stderr={}",
        out.status,
        stderr_text(out)
    );
    let text = stdout_text(out);
    assert!(
        !text.trim().is_empty(),
        "[{api}] 生成本文が空: stdout={text:?}"
    );
    let err = stderr_text(out);
    assert!(
        !err.contains("error:"),
        "[{api}] CLI がターンエラーを出した: {err}"
    );
}

// ---------------------------------------------------------------------------
// テスト本体
// ---------------------------------------------------------------------------

#[test]
fn anthropic_chat_streams_through_real_server() {
    let server = start_server(None);
    let out = run_chat(&server, "anthropic", None);
    assert_clean_turn(&out, "anthropic");
    // モデル未指定なので、成功自体が GET /v1/models の解決を意味する。
    assert!(
        !stdout_text(&out).contains("HTTP "),
        "応答本文に HTTP エラーが混ざった: {:?}",
        stdout_text(&out)
    );
}

#[test]
fn openai_chat_streams_through_real_server() {
    let server = start_server(None);
    let out = run_chat(&server, "openai", None);
    assert_clean_turn(&out, "openai");
}

#[test]
fn anthropic_and_openai_wire_paths_agree() {
    // 同一プロンプト・greedy なので、プロトコルが違っても生成本文は一致する
    // はず。エンジンはリクエストごとに作り直さず、それぞれ別サーバーで独立に
    // 測る (prefix cache の影響を排す)。
    let a = run_chat(&start_server(None), "anthropic", None);
    let o = run_chat(&start_server(None), "openai", None);
    assert_clean_turn(&a, "anthropic");
    assert_clean_turn(&o, "openai");
    assert_eq!(
        stdout_text(&a).trim(),
        stdout_text(&o).trim(),
        "Anthropic と OpenAI の生成本文が一致しない"
    );
}

#[test]
fn auth_required_surfaces_401_envelope_through_cli() {
    let server = start_server(Some("wire-secret-3434"));
    let out = run_chat(&server, "anthropic", None);
    // 1 ターン失敗しても REPL は落ちない (run は Ok で終わる)。
    assert!(
        out.status.success(),
        "401 経路で CLI が異常終了: status={:?} stderr={}",
        out.status,
        stderr_text(&out)
    );
    let err = stderr_text(&out);
    assert!(
        err.contains("HTTP 401"),
        "401 が CLI に表面化していない: {err}"
    );
    assert!(
        err.contains("authentication_error"),
        "サーバーの JSON 封筒が CLI に届いていない: {err}"
    );
    assert!(
        stdout_text(&out).trim().is_empty(),
        "401 なのに生成本文が出た: {:?}",
        stdout_text(&out)
    );
}
