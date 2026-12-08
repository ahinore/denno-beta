//! task 5129: 認証ヘッダ / CORS プリフライト / 生 TCP HTTP フレーミング /
//! キュー容量超過バーストを **実ループバックソケット** で敵対的に監査する。
//!
//! 既存テストとの役割分担:
//! - `auth_cors_contract_3929` / `auth_edge_1159` / `auth_precedence_3216` は
//!   `Router::oneshot` (プロセス内) で認証の受理・拒否行列を固定している。
//! - `http_wire_edges_2801` / `http_smuggling_audit_3131` は生ソケットで
//!   フレーミングを固定しているが、認証・CORS とは組み合わせていない。
//! - `concurrency_limits_3924` は in-process でキュー飽和を固定している。
//!
//! 本ファイルは「生の HTTP/1.1 バイト列」に対して、
//! 1. `Authorization: Bearer` のスキーム大小文字・OWS、`x-api-key` の OWS、
//!    重複ヘッダ (先頭値のみ参照) が実ソケット越しでも同じ判定になること
//! 2. `Origin` の許可判定 (ループバック受理 / `null`・外部・重複・空の拒否) と
//!    プリフライトの 204 応答が、ヘッダを反射しないこと
//! 3. 重複 `Content-Length` / 矛盾 `Transfer-Encoding` + `Content-Length` /
//!    途中で切れたヘッダ / 不正メソッドが、パニックもハングもせず fail-closed
//!    になること (接続を閉じ、後続接続は正常)
//! 4. 実行中スロット + キュー容量を超えるバーストが **即座に** 503 で拒否され、
//!    解放後は待機していた要求が 200 で完了すること
//! を 1 テスト 1 性質で固定する。
//!
//! 監査結果: 実装 (`check_auth` / `cors_middleware` / `Scheduler::enqueue`) と
//! hyper のフレーミングに認証バイパス・CORS 反射・スマグリング・パニックは
//! 見つからなかった。`src/` は変更しない (詳細は REPORT_P5129.md)。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

const KEY: &str = "sk-5129-live-key";
const CANONICAL: &str = "denno-test";
const CTX: usize = 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------------------
// サーバ構築
// ---------------------------------------------------------------------------

fn build_state(model: Box<dyn Model>, api_key: Option<&str>, max_queue: usize) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn plain_app(api_key: Option<&str>, cors: CorsConfig) -> (Arc<AppState>, Router) {
    let state = build_state(Box::new(DummyModel), api_key, 8);
    let router = denno_server::router_with_rate_limit(state.clone(), cors, RateLimiter::disabled());
    (state, router)
}

/// 実 TCP ポートで serve する (バックグラウンドタスク)。
async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

// ---------------------------------------------------------------------------
// 生ソケットの読み書きヘルパ
// ---------------------------------------------------------------------------

struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "本文が JSON でない ({e}): {:?}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
}

struct Conn {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl Conn {
    async fn connect(addr: std::net::SocketAddr) -> Self {
        let stream = TcpStream::connect(addr).await.unwrap();
        Self {
            stream,
            buf: Vec::new(),
        }
    }

    async fn write(&mut self, bytes: &[u8]) {
        self.stream.write_all(bytes).await.unwrap();
    }

    async fn write_str(&mut self, s: &str) {
        self.write(s.as_bytes()).await;
    }

    /// 1 応答を読み切る。ヘッダ終端 (`\r\n\r\n`) と `Content-Length` を使う。
    /// ヘッダ終端前に EOF したら `None` (fail-closed な切断)。
    async fn read_response(&mut self) -> Option<Resp> {
        timeout(IO_TIMEOUT, self.read_response_inner())
            .await
            .unwrap_or_else(|_| panic!("{IO_TIMEOUT:?} 以内に応答が返らない"))
    }

    async fn read_response_inner(&mut self) -> Option<Resp> {
        let head_end = loop {
            if let Some(pos) = find_subslice(&self.buf, b"\r\n\r\n") {
                break pos;
            }
            let mut chunk = [0u8; 4096];
            let n = self.stream.read(&mut chunk).await.ok()?;
            if n == 0 {
                return None;
            }
            self.buf.extend_from_slice(&chunk[..n]);
        };

        let head = String::from_utf8_lossy(&self.buf[..head_end]).to_string();
        let mut lines = head.split("\r\n");
        let status_line = lines.next().unwrap_or_default();
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("不正なステータス行: {status_line:?}"));
        let headers: Vec<(String, String)> = lines
            .filter_map(|l| l.split_once(':'))
            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
            .collect();

        let body_start = head_end + 4;
        let no_body = status == 204 || status == 304 || status == 101;
        let len = if no_body {
            0
        } else {
            headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.parse::<usize>().ok())
                .unwrap_or(0)
        };
        while self.buf.len() < body_start + len {
            let mut chunk = [0u8; 4096];
            let n = self.stream.read(&mut chunk).await.ok()?;
            if n == 0 {
                break;
            }
            self.buf.extend_from_slice(&chunk[..n]);
        }
        let body = self.buf[body_start..(body_start + len).min(self.buf.len())].to_vec();
        self.buf
            .drain(..body_start + len.min(self.buf.len() - body_start));
        Some(Resp {
            status,
            headers,
            body,
        })
    }

    /// サーバ側が接続を閉じたか (閉じていれば true)。未クローズなら timeout で false。
    async fn is_closed(&mut self) -> bool {
        if !self.buf.is_empty() {
            return false;
        }
        let mut one = [0u8; 1];
        match timeout(Duration::from_secs(2), self.stream.read(&mut one)).await {
            Ok(Ok(0)) => true,
            Ok(Ok(_)) => false,
            _ => false,
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn get_models_req(auth: Option<&str>) -> String {
    let mut req = String::from("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n");
    if let Some(a) = auth {
        req.push_str(a);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");
    req
}

// ---------------------------------------------------------------------------
// 1. 認証: スキーム大小文字・OWS・重複ヘッダ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bearer_scheme_case_and_ows_are_accepted_over_raw_socket() {
    let (_state, app) = plain_app(Some(KEY), CorsConfig::default());
    let addr = serve(app).await;

    let accepted = [
        format!("Authorization: Bearer {KEY}"),
        format!("Authorization: bearer {KEY}"),
        format!("Authorization: bEaReR {KEY}"),
        // 資格情報の前後の OWS は trim される (RFC 7235 の OWS)。
        format!("Authorization: Bearer    {KEY}   "),
        format!("x-api-key: {KEY}"),
        format!("x-api-key:    {KEY}   "),
    ];
    for line in accepted {
        let mut conn = Conn::connect(addr).await;
        conn.write_str(&get_models_req(Some(&line))).await;
        let resp = conn.read_response().await.expect("応答が無い");
        assert_eq!(resp.status, 200, "受理されるべきヘッダ: {line:?}");
    }

    let rejected = [
        // スキーム違い / 資格情報の欠落
        format!("Authorization: Basic {KEY}"),
        "Authorization: Bearer".to_string(),
        "Authorization: Bearer ".to_string(),
        // キー本体は大文字小文字を区別する
        format!("x-api-key: {}", KEY.to_ascii_uppercase()),
        // 空白のみ
        "x-api-key:    ".to_string(),
        // 別キー
        "x-api-key: sk-5129-wrong".to_string(),
        // Bearer 形式を x-api-key に、素の鍵を Authorization に入れる
        format!("x-api-key: Bearer {KEY}"),
        format!("Authorization: {KEY}"),
    ];
    for line in rejected {
        let mut conn = Conn::connect(addr).await;
        conn.write_str(&get_models_req(Some(&line))).await;
        let resp = conn.read_response().await.expect("応答が無い");
        assert_eq!(resp.status, 401, "拒否されるべきヘッダ: {line:?}");
        // 401 本文に設定キーが漏れない。
        let body = String::from_utf8_lossy(&resp.body);
        assert!(!body.contains(KEY), "401 本文にキーが漏れている: {body}");
    }
}

#[tokio::test]
async fn duplicate_auth_headers_consult_only_the_first_value() {
    // task 3216 が固定した「同名ヘッダは先頭値のみ参照」を実ソケットでも確認する。
    // 先頭が誤りなら 2 本目が正しくても 401 (曖昧さを残さない)。
    let (_state, app) = plain_app(Some(KEY), CorsConfig::default());
    let addr = serve(app).await;

    let mut conn = Conn::connect(addr).await;
    conn.write_str(&format!(
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-5129-wrong\r\nx-api-key: {KEY}\r\n\r\n"
    ))
    .await;
    let resp = conn.read_response().await.expect("応答が無い");
    assert_eq!(
        resp.status, 401,
        "重複ヘッダで 2 本目を参照してしまっている"
    );

    let mut conn = Conn::connect(addr).await;
    conn.write_str(&format!(
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: {KEY}\r\nx-api-key: sk-5129-wrong\r\n\r\n"
    ))
    .await;
    let resp = conn.read_response().await.expect("応答が無い");
    assert_eq!(resp.status, 200, "先頭が正しい重複ヘッダは受理される");
}

// ---------------------------------------------------------------------------
// 2. CORS: Origin 検証とプリフライト
// ---------------------------------------------------------------------------

async fn get_health_with_origins(addr: std::net::SocketAddr, origins: &[&str]) -> Resp {
    let mut conn = Conn::connect(addr).await;
    let mut req = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    for o in origins {
        req.push_str(&format!("Origin: {o}\r\n"));
    }
    req.push_str("\r\n");
    conn.write_str(&req).await;
    conn.read_response().await.expect("応答が無い")
}

#[tokio::test]
async fn origin_validation_reflects_only_allowed_loopback_origins() {
    let (_state, app) = plain_app(None, CorsConfig::default());
    let addr = serve(app).await;

    let allowed = [
        "http://localhost:3000",
        "http://LOCALHOST:5173",
        "http://127.0.0.1:8080",
        "https://[::1]:9443",
        // 末尾スラッシュは正規化で落ちる (Origin には本来付かないが寛容)。
        "http://localhost:3000/",
    ];
    for origin in allowed {
        let resp = get_health_with_origins(addr, &[origin]).await;
        assert_eq!(resp.status, 200);
        assert_eq!(
            resp.header("access-control-allow-origin"),
            Some(origin),
            "許可オリジンが echo されない: {origin:?}"
        );
    }

    let rejected = [
        "http://evil.example",
        // ループバック名を接頭辞に持つだけの外部ホスト
        "http://localhost.evil.example",
        "http://127.0.0.1.evil.example",
        // 不透明オリジン
        "null",
        // 空
        "",
        // 複数オリジンを 1 行に詰める
        "http://localhost:3000, http://evil.example",
        // userinfo でループバックを騙る
        "http://localhost@evil.example",
    ];
    for origin in rejected {
        let resp = get_health_with_origins(addr, &[origin]).await;
        assert_eq!(resp.status, 200);
        assert_eq!(
            resp.header("access-control-allow-origin"),
            None,
            "不許可オリジンに CORS ヘッダが付いた: {origin:?}"
        );
    }

    // 重複 Origin はどれも判定に使わない (ヘッダ密輸対策)。
    let resp =
        get_health_with_origins(addr, &["http://localhost:3000", "http://evil.example"]).await;
    assert_eq!(
        resp.header("access-control-allow-origin"),
        None,
        "重複 Origin で反射した"
    );
}

async fn preflight(addr: std::net::SocketAddr, origins: &[&str], method: Option<&str>) -> Resp {
    let mut conn = Conn::connect(addr).await;
    let mut req = String::from("OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\n");
    for o in origins {
        req.push_str(&format!("Origin: {o}\r\n"));
    }
    if let Some(m) = method {
        req.push_str(&format!("Access-Control-Request-Method: {m}\r\n"));
        req.push_str("Access-Control-Request-Headers: content-type, x-api-key\r\n");
    }
    req.push_str("Content-Length: 0\r\n\r\n");
    conn.write_str(&req).await;
    conn.read_response().await.expect("応答が無い")
}

#[tokio::test]
async fn preflight_is_204_only_for_allowed_origins_and_never_reflects_foreign_origin() {
    let (_state, app) = plain_app(Some(KEY), CorsConfig::default());
    let addr = serve(app).await;

    let ok = preflight(addr, &["http://localhost:5173"], Some("POST")).await;
    assert_eq!(ok.status, 204);
    assert_eq!(
        ok.header("access-control-allow-origin"),
        Some("http://localhost:5173")
    );
    assert_eq!(
        ok.header("access-control-allow-methods"),
        Some("GET, POST, OPTIONS")
    );
    assert_eq!(ok.header("vary"), Some("Origin"));
    assert_eq!(ok.header("access-control-max-age"), Some("86400"));

    let foreign = preflight(addr, &["http://evil.example"], Some("POST")).await;
    assert_eq!(foreign.status, 204, "不許可でもプリフライト自体は 204");
    assert_eq!(foreign.header("access-control-allow-origin"), None);
    assert_eq!(foreign.header("access-control-allow-methods"), None);

    let opaque = preflight(addr, &["null"], Some("POST")).await;
    assert_eq!(opaque.status, 204);
    assert_eq!(opaque.header("access-control-allow-origin"), None);

    // `Access-Control-Request-Method` が無い OPTIONS はプリフライトではなく
    // 通常のルーティングに落ちる (405 + Allow)。
    let not_preflight = preflight(addr, &["http://localhost:5173"], None).await;
    assert_eq!(not_preflight.status, 405);
    assert!(
        not_preflight.header("allow").is_some(),
        "405 に Allow が無い"
    );

    // 認証はプリフライトに掛からない (ブラウザは資格情報なしで投げる)。
    assert_eq!(ok.header("access-control-allow-headers").is_some(), true);
}

// ---------------------------------------------------------------------------
// 3. 生 TCP フレーミング
// ---------------------------------------------------------------------------

fn chat_body() -> String {
    json!({
        "model": CANONICAL,
        "max_tokens": 4,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
    })
    .to_string()
}

async fn health_ok(addr: std::net::SocketAddr) {
    let mut conn = Conn::connect(addr).await;
    conn.write_str("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await;
    let resp = conn.read_response().await.expect("health 応答が無い");
    assert_eq!(resp.status, 200, "サーバが後続接続に応答しない");
}

#[tokio::test]
async fn conflicting_content_length_and_transfer_encoding_are_rejected_fail_closed() {
    let (_state, app) = plain_app(None, CorsConfig::default());
    let addr = serve(app).await;
    let body = chat_body();

    // 3 種の曖昧フレーム。いずれも 200 で処理してはならない。
    let frames: [(&str, Vec<u8>); 3] = [
        (
            "矛盾する重複 Content-Length",
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body.len() + 5,
                body
            )
            .into_bytes(),
        ),
        (
            "非数値 Content-Length",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 12abc\r\n\r\n{}"
                .to_vec(),
        ),
        (
            "不正な Transfer-Encoding",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunkedx\r\n\r\n0\r\n\r\n"
                .to_vec(),
        ),
    ];

    for (label, frame) in frames {
        let mut conn = Conn::connect(addr).await;
        conn.write(&frame).await;
        let resp = conn.read_response().await;
        match resp {
            Some(r) => assert!(
                (400..500).contains(&r.status),
                "{label}: 4xx で拒否されるべきが {} が返った",
                r.status
            ),
            // 応答前に切るのも fail-closed として許容する。
            None => {}
        }
        // どのケースでもサーバは生存している。
        health_ok(addr).await;
    }
}

#[tokio::test]
async fn chunked_with_content_length_does_not_smuggle_a_second_request() {
    let (_state, app) = plain_app(None, CorsConfig::default());
    let addr = serve(app).await;
    let body = chat_body();

    let mut frame = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
        body.len(),
        body.len()
    )
    .into_bytes();
    frame.extend_from_slice(body.as_bytes());
    frame.extend_from_slice(b"\r\n0\r\n\r\n");
    // 密輸を狙う 2 本目のリクエスト (1 本目のボディ残りとして解釈させたい)。
    frame.extend_from_slice(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");

    let mut conn = Conn::connect(addr).await;
    conn.write(&frame).await;
    let resp = conn.read_response().await.expect("1 本目の応答が無い");
    assert_eq!(resp.status, 200, "TE 優先で chunked ボディが処理されるべき");
    assert_eq!(resp.json()["object"], "chat.completion");
    // 曖昧さを残さないため接続は閉じる。密輸した 2 本目は処理されない。
    assert!(
        conn.is_closed().await,
        "TE + CL 同居後に接続が閉じられていない (密輸の余地)"
    );
    health_ok(addr).await;
}

#[tokio::test]
async fn partial_headers_and_invalid_methods_do_not_hang_or_panic() {
    let (_state, app) = plain_app(None, CorsConfig::default());
    let addr = serve(app).await;

    // ヘッダの途中でクライアントが書き込みを閉じる (slowloris の終端)。
    let mut conn = Conn::connect(addr).await;
    conn.write_str("POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n")
        .await;
    conn.stream.shutdown().await.unwrap();
    match conn.read_response().await {
        Some(r) => assert!(
            (400..500).contains(&r.status),
            "途中終端は 4xx か無応答のはずが {} が返った",
            r.status
        ),
        None => {}
    }
    health_ok(addr).await;

    // トークンとして不正なメソッド (空白入り) は 400。
    let mut conn = Conn::connect(addr).await;
    conn.write_str("GE T /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await;
    let resp = conn.read_response().await.expect("応答が無い");
    assert!(
        (400..500).contains(&resp.status),
        "不正メソッドが {} で通った",
        resp.status
    );
    health_ok(addr).await;

    // 構文としては正しいが未対応のメソッドは 405 + Allow。
    let mut conn = Conn::connect(addr).await;
    conn.write_str("GARBAGE /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await;
    let resp = conn.read_response().await.expect("応答が無い");
    assert_eq!(resp.status, 405, "未知メソッドは 405 のはず");
    assert!(resp.header("allow").is_some(), "405 に Allow が無い");
    health_ok(addr).await;
}

// ---------------------------------------------------------------------------
// 4. キュー容量超過バースト (実ソケット)
// ---------------------------------------------------------------------------

/// `forward` をテストが解放するまでブロックするバリア。
#[derive(Default)]
struct Barrier {
    open: Mutex<bool>,
    cv: Condvar,
    entered: AtomicUsize,
    armed: AtomicBool,
}

impl Barrier {
    fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }

    fn wait(&self) {
        if !self.armed.load(Ordering::SeqCst) {
            return;
        }
        let mut open = self.open.lock().unwrap();
        self.entered.fetch_add(1, Ordering::SeqCst);
        while !*open {
            open = self.cv.wait(open).unwrap();
        }
    }

    fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }
}

/// `forward` がバリアで止まる合成モデル。EOS を出さないので `max_tokens` まで走る。
struct BarrierModel {
    barrier: Arc<Barrier>,
}

impl Model for BarrierModel {
    fn context(&self) -> usize {
        CTX
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.barrier.wait();
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, Scheduler::max_active_sessions(), CTX)
    }
}

/// 期限まで条件をポーリングする (短い sleep に依存しない)。
async fn wait_until(label: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + IO_TIMEOUT;
    while Instant::now() < deadline {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("{label}: {IO_TIMEOUT:?} 以内に条件が満たされない");
}

#[tokio::test]
async fn burst_over_queue_capacity_fails_fast_with_503_and_recovers() {
    let barrier = Arc::new(Barrier::default());
    let active = Scheduler::max_active_sessions();
    let state = build_state(
        Box::new(BarrierModel {
            barrier: barrier.clone(),
        }),
        None,
        // 実行中スロットと同じだけ待ち行列を持たせる (held 要求が pull される
        // までの短い間も容量を食うため、ここを 1 にすると held 要求自身が
        // 弾かれてしまう)。
        active,
    );
    let app = denno_server::router_with_rate_limit(
        state.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
    );
    let addr = serve(app).await;

    let body = json!({
        "model": CANONICAL,
        "max_tokens": 200,
        "temperature": 0.0,
        "stream": false,
        "messages": [{"role": "user", "content": "t0 t1 t2 t3 t4 t5 t6 t7"}],
    })
    .to_string();
    let frame = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    // 以後の forward をすべてブロックして実行中スロットを確実に埋める。
    barrier.arm();

    let mut held = Vec::new();
    for _ in 0..active {
        let mut c = Conn::connect(addr).await;
        c.write_str(&frame).await;
        held.push(c);
    }
    // 単一ワーカーなので forward は 1 本ずつしか走らないが、4 本すべてが
    // admit 済み (in_flight == 4) になれば新規 admit は止まる。
    wait_until("実行中スロットが埋まらない", || {
        state.scheduler.in_flight() == active && barrier.entered() >= 1
    })
    .await;

    // 待ち行列を容量まで埋める (worker は 4 本の held で塞がっている)。
    let mut queued = Vec::new();
    for _ in 0..active {
        let mut c = Conn::connect(addr).await;
        c.write_str(&frame).await;
        queued.push(c);
    }
    wait_until("待ち行列が埋まらない", || {
        state.scheduler.pending() == active
    })
    .await;

    // 容量超過の 1 本は待たされず 503 + Retry-After。
    let mut overflow = Conn::connect(addr).await;
    overflow.write_str(&frame).await;
    let t0 = Instant::now();
    let resp = overflow.read_response().await.expect("飽和応答が無い");
    let elapsed = t0.elapsed();
    assert_eq!(resp.status, 503, "容量超過が 503 でない");
    assert!(
        elapsed < Duration::from_secs(5),
        "容量超過が即座に返らない ({elapsed:?})"
    );
    assert_eq!(resp.header("retry-after"), Some("1"), "Retry-After が無い");
    let v = resp.json();
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "overloaded_error");

    // 解放すると実行中 4 本 + 待機 4 本がすべて 200 で完了する。
    barrier.release();
    for c in held.iter_mut() {
        let r = c.read_response().await.expect("実行中の応答が無い");
        assert_eq!(
            r.status,
            200,
            "解放後の実行中要求が失敗: {:?}",
            String::from_utf8_lossy(&r.body)
        );
    }
    for c in queued.iter_mut() {
        let r = c.read_response().await.expect("待機要求の応答が無い");
        assert_eq!(
            r.status,
            200,
            "解放後の待機要求が失敗: {:?}",
            String::from_utf8_lossy(&r.body)
        );
    }

    // 飽和が解けたら新しい要求は通る。
    health_ok(addr).await;
}
