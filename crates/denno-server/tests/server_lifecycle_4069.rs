//! task 4069: サーバー起動 / 待ち受け / 停止のライフサイクル契約 (CPU 決定的)。
//!
//! 起動・bind・停止・状態ディレクトリ初期化が「悪い入力」で panic / ハング
//! しないことを固定する。実際の重みは読まず、ダミーモデルで `router` を
//! 組み立てるので高速かつ決定的。
//!
//! 検査する契約:
//! - 不正な bind アドレス文字列 (空 / ホスト不正 / ポート範囲外) は
//!   `Err` を返し panic しない。文言に「何が悪いか」を含む。
//! - 使用中ポートへの bind は期限内に `Err` を返し、文言に
//!   `address already in use` と当該アドレスを含む (ハングしない)。
//! - `127.0.0.1:0` で bind でき、`/health` が 200、停止シグナルで
//!   期限内に graceful shutdown する (タスクが残らない)。
//! - トレース先がディレクトリ / 親がファイル / 読み取り専用ディレクトリ /
//!   空パスのいずれでも panic しない (`Err` または権限次第の成功)。
//! - 起動 → 停止を繰り返しても 2 回目以降が失敗しない (グローバル状態の漏れ無し)。
//!
//! ポート 8097/8098 は使わない (`127.0.0.1:0` のエフェメラル)。

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{
    bind_listener, resolve_bind_addr, trace::TraceWriter, AppState, EngineInfo, Scheduler,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio::time::timeout;

/// ハング検出専用の上限。ホスト速度の上限ではなく「止まったら失敗」の番犬。
const WAIT: Duration = Duration::from_secs(30);

// ---------------------------------------------------------------------------
// ダミー state / サーバーハーネス
// ---------------------------------------------------------------------------

/// forward で EOS を出さず、固定長 logits を返すだけのモデル。
struct NoopModel {
    ctx: usize,
}

impl Model for NoopModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        Ok(vec![0.0f32; DUMMY_VOCAB])
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

fn test_state() -> Arc<AppState> {
    let tok = dummy_tokenizer().expect("dummy tokenizer");
    let model = Box::new(NoopModel { ctx: 64 });
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

struct Server {
    addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    join: tokio::task::JoinHandle<()>,
}

impl Server {
    /// 停止シグナルを送り、axum::serve タスクの終了を期限付きで待つ。
    async fn shutdown(mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        timeout(WAIT, self.join)
            .await
            .expect("graceful shutdown が期限までに終わらなかった (ハング)")
            .expect("axum::serve タスクが panic した");
    }
}

/// エフェメラルポートでサーバーを起動する。
async fn start(state: Arc<AppState>) -> Server {
    let app = denno_server::router(state);
    let listener = bind_listener("127.0.0.1:0")
        .await
        .expect("127.0.0.1:0 の bind に失敗");
    let addr = listener.local_addr().expect("local_addr");
    let (stop, rx) = oneshot::channel::<()>();
    let join = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
            .expect("axum::serve が失敗した");
    });
    Server {
        addr,
        stop: Some(stop),
        join,
    }
}

/// 生 HTTP/1.1 の GET。`Connection: close` で接続を閉じる。
async fn http_get(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.expect("write");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    let text = String::from_utf8_lossy(&buf).to_string();
    let status = text
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    (status, text)
}

// ---------------------------------------------------------------------------
// 1. 不正な bind アドレス
// ---------------------------------------------------------------------------

#[test]
fn invalid_bind_address_strings_return_clean_err() {
    // 空 / 空白のみ。
    for addr in ["", "   ", "\t"] {
        let err = resolve_bind_addr(addr).expect_err("空アドレスは Err");
        assert!(
            err.to_string().contains("empty"),
            "空アドレスの文言が不親切: {err}"
        );
    }

    // 解決できないホスト / 不正な IP / 不正なポート / 範囲外ポート / 区切り欠け。
    for addr in [
        "not-an-ip:8080",
        "300.300.300.300:8080",
        "127.0.0.1:notaport",
        "127.0.0.1:99999",
        "127.0.0.1",
        "127.0.0.1:",
    ] {
        let err = resolve_bind_addr(addr).expect_err("不正アドレスは Err");
        let msg = err.to_string();
        assert!(
            msg.contains("invalid bind address"),
            "{addr:?} の文言が不親切: {msg}"
        );
    }

    // 正常系: 明示アドレスとエフェメラルは解決できる。
    assert_eq!(
        resolve_bind_addr("127.0.0.1:8080").expect("正常アドレス"),
        "127.0.0.1:8080".parse::<SocketAddr>().unwrap()
    );
    let ephemeral = resolve_bind_addr("127.0.0.1:0").expect("エフェメラル");
    assert_eq!(ephemeral.port(), 0);
}

#[tokio::test]
async fn bind_listener_on_invalid_address_returns_err_without_panic() {
    // 文字列 API も同じ経路で `Err`。パニックしないことを直接確認する。
    let err = timeout(WAIT, bind_listener("definitely-not-an-address:1"))
        .await
        .expect("bind_listener がハングした")
        .expect_err("不正アドレスは Err");
    assert!(err.to_string().contains("invalid bind address"), "{err}");
}

// ---------------------------------------------------------------------------
// 2. 使用中ポート
// ---------------------------------------------------------------------------

#[tokio::test]
async fn port_in_use_returns_actionable_err_without_hang() {
    // 先に 1 本 bind してポートを占有する。
    let holder = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("holder bind");
    let addr = holder.local_addr().expect("holder local_addr");
    assert_ne!(addr.port(), 0);

    let err = timeout(WAIT, bind_listener(&addr.to_string()))
        .await
        .expect("使用中ポートの bind がハングした")
        .expect_err("使用中ポートは Err");
    let msg = err.to_string();
    assert!(msg.contains("already in use"), "文言に原因が無い: {msg}");
    assert!(
        msg.contains(&addr.to_string()),
        "文言にアドレスが無い: {msg}"
    );

    // holder を落とせば同じアドレスに bind できる (エラーが状態を壊さない)。
    drop(holder);
    let again = timeout(WAIT, bind_listener(&addr.to_string()))
        .await
        .expect("再 bind がハングした");
    assert!(again.is_ok(), "holder 解放後に再 bind できない: {again:?}");
}

// ---------------------------------------------------------------------------
// 3. エフェメラル bind + /health + graceful shutdown
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ephemeral_bind_serves_health_then_shuts_down_gracefully() {
    let state = test_state();
    let server = start(state).await;
    let addr = server.addr;
    assert_ne!(addr.port(), 0, "エフェメラルポートが割り当たっていない");

    let (status, body) = timeout(WAIT, http_get(addr, "/health"))
        .await
        .expect("/health がハングした");
    assert_eq!(status, 200, "/health が 200 でない: {body}");
    assert!(
        body.contains("\"status\":\"ok\""),
        "/health の本文が想定外: {body}"
    );

    // graceful shutdown は期限内に終わり、タスクが残らない。
    timeout(WAIT, server.shutdown())
        .await
        .expect("shutdown が期限を超えた");

    // 停止後は listener が閉じており、新規接続は拒否される。
    let refused = timeout(WAIT, TcpStream::connect(addr))
        .await
        .expect("停止後の接続試行がハングした");
    assert!(refused.is_err(), "停止後も接続できてしまう: {refused:?}");
}

// ---------------------------------------------------------------------------
// 4. トレース / 状態ディレクトリの異常入力
// ---------------------------------------------------------------------------

fn unique_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut p = std::env::temp_dir();
    p.push(format!("denno-4069-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).expect("temp dir");
    p
}

#[test]
fn trace_writer_rejects_bad_targets_without_panic() {
    // 空パス。
    let err = TraceWriter::open("").err().expect("空パスは Err");
    assert!(err.to_string().contains("empty"), "{err}");

    // 公開先がディレクトリ。
    let dir = unique_dir("target-dir");
    let err = TraceWriter::open(&dir).err().expect("ディレクトリは Err");
    assert!(err.to_string().contains("directory"), "{err}");

    // 親がファイル (ディレクトリではない)。
    let file_parent = unique_dir("file-parent");
    let as_file = file_parent.join("not-a-dir");
    std::fs::write(&as_file, b"x").expect("write file");
    let err = TraceWriter::open(as_file.join("trace.jsonl"))
        .err()
        .expect("親がファイルは Err");
    assert_eq!(err.kind(), std::io::ErrorKind::NotADirectory, "{err}");

    // 親が存在しない。
    let missing = unique_dir("missing-parent").join("no-such-subdir");
    let err = TraceWriter::open(missing.join("trace.jsonl"))
        .err()
        .expect("親が無いのは Err");
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "{err}");

    // 片付け。
    let _ = std::fs::remove_file(&as_file);
    let _ = std::fs::remove_dir_all(&file_parent);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn trace_writer_handles_read_only_dir_and_restores_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = unique_dir("readonly");
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).expect("chmod 0o555");

    let target = dir.join("trace.jsonl");
    let result = TraceWriter::open(&target);
    // 非特権なら Err (PermissionDenied)、root 等の特権環境では DAC を
    // 迂回して成功し得る。どちらでも panic しなければ契約違反ではない。
    match result {
        Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied, "{e}"),
        Ok(writer) => {
            // 特権環境: 書けてしまう。後片付けのためファイルを消す。
            drop(writer);
            let _ = std::fs::remove_file(&target);
        }
    }

    // 必ず権限を戻してから消す (後続テストを壊さない)。
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755))
        .expect("chmod 0o755 で復元");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 5. 起動 / 停止の繰り返し
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_startup_shutdown_cycles_do_not_leak_state() {
    let mut addrs = Vec::new();
    for i in 0..3 {
        let state = test_state();
        // 各サイクルの state は新規 = ready かつ drain していない。
        assert!(
            state.scheduler.lifecycle().is_ready(),
            "cycle {i}: not ready"
        );
        assert!(
            !state.scheduler.lifecycle().is_draining(),
            "cycle {i}: 前サイクルの drain 状態が漏れている"
        );

        let server = start(state).await;
        let addr = server.addr;
        let (status, body) = timeout(WAIT, http_get(addr, "/health"))
            .await
            .expect("cycle {i}: /health がハング");
        assert_eq!(status, 200, "cycle {i}: /health が 200 でない: {body}");

        timeout(WAIT, server.shutdown())
            .await
            .expect("cycle {i}: shutdown が期限を超えた");

        // 停止後、同じポートを即座に再 bind できる (listener が解放された)。
        let rebind = bind_listener(&addr.to_string()).await;
        assert!(
            rebind.is_ok(),
            "cycle {i}: 停止後に同じアドレスを再 bind できない: {rebind:?}"
        );
        drop(rebind);

        addrs.push(addr);
    }

    // 3 サイクルすべて別ポート (前の listener が残っていれば再利用され得る)。
    let unique: std::collections::HashSet<u16> = addrs.iter().map(|a| a.port()).collect();
    assert_eq!(unique.len(), addrs.len(), "ポートが再利用された: {addrs:?}");
}
