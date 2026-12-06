//! task 4574: CPU-only の実 loopback TCP で「同時受付キュー・切断後始末・
//! `/metrics` 会計」を横断監査する。
//!
//! 監査する契約 (実装 `src/scheduler.rs` の worker / admit_job / sweep と
//! `src/metrics.rs` の `/metrics`):
//!
//! 1. **有界キューの FIFO と容量**: `MAX_ACTIVE_SESSIONS` 本のスロットが埋まった
//!    状態で有界キュー (`max_queue`) に積んだ要求は受付順に prefill が始まる。
//!    キュー満杯の追加要求はプロトコル別の native 封筒 (429 / 503) で即座に返り、
//!    キュー容量もスロットも消費しない。
//! 2. **クロスリクエスト非混線**: 同時に走る別プロンプトの応答本文・トークン列が
//!    混ざらない (`/v1/completions` の raw prompt で各要求の続きを厳密一致で検査)。
//! 3. **切断後始末**: ストリーム途中の half-close (FIN) と abrupt RST のどちらでも
//!    当該 Run は会計から外れ、`in_flight` / `pending` / KV スロットが 0 に戻り、
//!    後続の 3 プロトコル要求が 200 で通る (漏れ・ゾンビ生成が無い)。
//! 4. **`/metrics` 会計**: 実行中も停止後も Prometheus text format として妥当で、
//!    ゲージは上限内・停止後は 0、カウンタは単調。0 出力トークンで完走した要求も
//!    `denno_requests_completed_total` / `denno_prompt_tokens_total` に計上される
//!    (`/ready` の `aborts.completed` と一致する)。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` / `stats()` /
//! スロット計数 / forward 回数を期限付きでポーリングする。モデルは EOS を出さず
//! 1 forward ごとに短い delay を挟む決定論ダミーで、切断しなければテスト中に
//! 完了しない長さの生成になる。実モデル・GPU・外部ネットワーク不要。
//!
//! プロセス全体の metrics 計器を差分で検査するため、このファイル内のテストは
//! `SERIAL` で直列化する。

#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler, MAX_ACTIVE_SESSIONS};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

/// ダミーモデルのコンテキスト長 (`KvCache::new(1, 4, CTX)` と一致させる)。
const CTX: usize = 256;
/// 切断しなければテスト中に完了しない生成上限。
const MAX_TOKENS: usize = 120;
/// 1 forward あたりの delay。
const DELAY_MS: u64 = 2;
/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(20);
/// 後続要求の完了を待つ上限。
const HEALTH: Duration = Duration::from_secs(20);

/// プロセス全体の metrics 計器を差分で検査するテストの直列化。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn serial() -> tokio::sync::MutexGuard<'static, ()> {
    SERIAL.lock().await
}

// ---------------------------------------------------------------------------
// 決定論ダミーモデル
// ---------------------------------------------------------------------------

/// logits は「直前トークン + 1」をピークにする (greedy で連番)。EOS は出さない。
/// 入力長 > 1 の forward (= prefill) のトークン列を記録し、受付〜実行順を観測する。
struct AuditModel {
    delay: Duration,
    forwards: Arc<AtomicUsize>,
    prefills: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl Model for AuditModel {
    fn context(&self) -> usize {
        CTX
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if tokens.len() > 1 {
            self.prefills.lock().unwrap().push(tokens.to_vec());
        }
        self.forwards.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.delay);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CTX)
    }
}

type Harness = (Arc<AppState>, Arc<AtomicUsize>, Arc<Mutex<Vec<Vec<u32>>>>);

fn test_app(max_queue: usize) -> Harness {
    let forwards = Arc::new(AtomicUsize::new(0));
    let prefills = Arc::new(Mutex::new(Vec::new()));
    let model = Box::new(AuditModel {
        delay: Duration::from_millis(DELAY_MS),
        forwards: forwards.clone(),
        prefills: prefills.clone(),
    });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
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
    (state, forwards, prefills)
}

async fn serve(state: Arc<AppState>) -> std::net::SocketAddr {
    let app: Router = denno_server::router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント
// ---------------------------------------------------------------------------

async fn post_raw(addr: std::net::SocketAddr, path: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    s
}

async fn get_raw(addr: std::net::SocketAddr, path: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = Vec::new();
    timeout(Duration::from_secs(10), s.read_to_end(&mut buf))
        .await
        .expect("GET が終わらない")
        .expect("GET 読み取り失敗");
    String::from_utf8_lossy(&buf).into_owned()
}

/// `SO_LINGER` を (on=1, linger=0) にすると close() で RST を送る。
#[cfg(target_os = "linux")]
fn set_linger_zero(s: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    #[repr(C)]
    struct Linger {
        l_onoff: i32,
        l_linger: i32,
    }
    extern "C" {
        fn setsockopt(
            fd: i32,
            level: i32,
            optname: i32,
            optval: *const core::ffi::c_void,
            optlen: u32,
        ) -> i32;
    }
    const SOL_SOCKET: i32 = 1;
    const SO_LINGER: i32 = 13;
    let l = Linger {
        l_onoff: 1,
        l_linger: 0,
    };
    // SAFETY: `l` はローカル値、`s` は有効な TcpStream で fd は生きており、
    // setsockopt は SO_LINGER にこの構造体を読むだけ。
    unsafe {
        let _ = setsockopt(
            s.as_raw_fd(),
            SOL_SOCKET,
            SO_LINGER,
            &l as *const Linger as *const core::ffi::c_void,
            std::mem::size_of::<Linger>() as u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn set_linger_zero(_s: &TcpStream) {}

/// クライアント側から強制切断 (RST)。FIN を待たずに接続を捨てる。
fn abrupt_close(s: TcpStream) {
    set_linger_zero(&s);
    drop(s);
}

// ---------------------------------------------------------------------------
// 3 プロトコルのストリーミング
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

impl Proto {
    fn path(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Proto::Anthropic => "anthropic/messages",
            Proto::OpenAi => "openai/chat",
            Proto::Ollama => "ollama/chat",
        }
    }

    fn body(self, max_tokens: usize) -> String {
        match self {
            Proto::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}]
            })
            .to_string(),
            Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}]
            })
            .to_string(),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": true,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens}
            })
            .to_string(),
        }
    }

    /// 受信済みバッファ内の「content chunk」数。
    fn chunks(self, buf: &str) -> usize {
        match self {
            Proto::Anthropic => buf.matches("event: content_block_delta").count(),
            Proto::OpenAi => complete_lines(buf)
                .filter_map(|l| l.trim_end_matches('\r').strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter(|v| {
                    v["choices"][0]["delta"]["content"]
                        .as_str()
                        .map(|t| !t.is_empty())
                        .unwrap_or(false)
                })
                .count(),
            Proto::Ollama => complete_lines(buf)
                .filter_map(|l| serde_json::from_str::<Value>(l.trim_end_matches('\r')).ok())
                .filter(|v| v["done"] == json!(false))
                .filter(|v| {
                    v["message"]["content"]
                        .as_str()
                        .map(|t| !t.is_empty())
                        .unwrap_or(false)
                })
                .count(),
        }
    }

    fn terminal(self) -> &'static str {
        match self {
            Proto::Anthropic => "event: message_stop",
            Proto::OpenAi => "data: [DONE]",
            Proto::Ollama => "\"done\":true",
        }
    }
}

/// バッファ内の完結した行だけを返す (末尾の途中行は捨てる)。
fn complete_lines(buf: &str) -> impl Iterator<Item = &str> {
    let mut lines: Vec<&str> = buf.split('\n').collect();
    if !buf.ends_with('\n') {
        lines.pop();
    }
    lines.into_iter()
}

/// `proto` の chunk が `want` 個届くまで読む (期限内に届かなければ false)。
async fn read_until_chunks(
    stream: &mut TcpStream,
    buf: &mut String,
    proto: Proto,
    want: usize,
    secs: u64,
) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut tmp = [0u8; 4096];
    while proto.chunks(buf) < want {
        let remain = deadline.saturating_duration_since(Instant::now());
        if remain.is_zero() {
            return false;
        }
        match timeout(remain, stream.read(&mut tmp)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => return false,
            Ok(Ok(n)) => buf.push_str(&String::from_utf8_lossy(&tmp[..n])),
        }
    }
    true
}

// ---------------------------------------------------------------------------
// 観測ヘルパ
// ---------------------------------------------------------------------------

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

async fn wait_until<F: Fn() -> bool>(what: &str, secs: u64, pred: F) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!("{what}: {secs}s 以内に条件が満たされない");
}

async fn wait_idle(state: &AppState, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0 {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "会計が 0 に戻らない ({}s 経過・in_flight = {} / pending = {})",
        secs,
        state.scheduler.in_flight(),
        state.scheduler.pending()
    );
}

fn assert_idle(state: &AppState, ctx: &str) {
    assert_eq!(state.scheduler.in_flight(), 0, "{ctx}: in_flight が残る");
    assert_eq!(state.scheduler.pending(), 0, "{ctx}: pending が残る");
    assert_eq!(slot_busy(state), 0, "{ctx}: KV スロットが busy のまま");
    assert_eq!(
        slot_reserved(state),
        0,
        "{ctx}: KV 予約トークンが残る"
    );
}

/// idle 復帰後に生成が続いていないこと (forward 回数が増えない)。
async fn assert_generation_stopped(forwards: &AtomicUsize, ctx: &str) {
    let at_rest = forwards.load(Ordering::SeqCst);
    sleep(Duration::from_millis(150)).await;
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        at_rest,
        "{ctx}: idle 復帰後も forward が増えている (生成が走り続けている)"
    );
}

fn parse_json_body(buf: &str) -> Value {
    let body = buf
        .split("\r\n\r\n")
        .nth(1)
        .expect("HTTP ヘッダとボディの区切りが無い");
    serde_json::from_str(body).expect("応答ボディが JSON ではない")
}

fn status_code(buf: &str) -> u16 {
    buf.split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

/// Prometheus 本文から系列の値を読む (`name` または `name{...}` 完全一致)。
fn metric_value(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let (k, v) = l.rsplit_once(' ')?;
            if k.trim() == series {
                v.trim().parse::<f64>().ok()
            } else {
                None
            }
        })
        .next()
}

/// text exposition format 0.0.4 として最低限妥当か検査する。
///
/// - 非コメント行は `name value` で value が有限数
/// - histogram の `_bucket` は同一 family 内で累積 (単調非減少)
/// - `_bucket{le="+Inf"}` は同 family の `_count` と一致
/// - 必須 family の HELP / TYPE が存在する
fn assert_prometheus_format(text: &str, ctx: &str) {
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "{ctx}: /metrics が 200 でない: {text}"
    );
    let body = text.split("\r\n\r\n").nth(1).expect("metrics 本文が無い");
    let mut help = 0usize;
    let mut ty = 0usize;
    let mut buckets: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut counts: BTreeMap<String, f64> = BTreeMap::new();
    let mut inf: BTreeMap<String, f64> = BTreeMap::new();
    for line in body.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# HELP ") {
            assert!(!rest.trim().is_empty(), "{ctx}: 空の HELP: {line}");
            help += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            assert!(!rest.trim().is_empty(), "{ctx}: 空の TYPE: {line}");
            ty += 1;
            continue;
        }
        assert!(!line.starts_with('#'), "{ctx}: 未知のコメント行: {line}");
        let (name, val) = line
            .rsplit_once(' ')
            .unwrap_or_else(|| panic!("{ctx}: サンプル行が壊れている: {line}"));
        let v: f64 = val
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{ctx}: 値が数値でない: {line}"));
        assert!(v.is_finite() && v >= 0.0, "{ctx}: 負/非有限の値: {line}");
        if let Some((fam, _)) = name.split_once("_bucket{") {
            buckets.entry(fam.to_string()).or_default().push(v);
            if name.contains("le=\"+Inf\"") {
                inf.insert(fam.to_string(), v);
            }
        } else if let Some(fam) = name.strip_suffix("_count") {
            counts.insert(fam.to_string(), v);
        }
    }
    assert!(help > 0 && ty > 0, "{ctx}: HELP/TYPE が無い");
    assert!(
        body.contains("# TYPE denno_requests_in_flight gauge"),
        "{ctx}: in_flight の TYPE が無い"
    );
    for (fam, vals) in &buckets {
        assert!(
            vals.windows(2).all(|w| w[0] <= w[1]),
            "{ctx}: {fam} のバケットが累積でない: {vals:?}"
        );
    }
    for (fam, n) in &counts {
        assert_eq!(
            inf.get(fam),
            Some(n),
            "{ctx}: {fam} の +Inf バケットと _count が不一致"
        );
    }
}

/// `/metrics` の in-flight / queued ゲージが 0 であること。
async fn assert_metrics_idle(addr: std::net::SocketAddr, ctx: &str) {
    let text = get_raw(addr, "/metrics").await;
    assert_prometheus_format(&text, ctx);
    assert_eq!(
        metric_value(&text, "denno_requests_in_flight"),
        Some(0.0),
        "{ctx}: denno_requests_in_flight が 0 でない:\n{text}"
    );
    assert_eq!(
        metric_value(&text, "denno_requests_queued"),
        Some(0.0),
        "{ctx}: denno_requests_queued が 0 でない:\n{text}"
    );
}

/// 後続の非ストリーム要求が 200 で完走すること (429 / 503 を返さない)。
async fn followup_ok(addr: std::net::SocketAddr, proto: Proto, ctx: &str) {
    let body = match proto {
        Proto::Anthropic => json!({
            "model": "denno-test", "max_tokens": 8, "temperature": 0.0, "stream": false,
            "messages": [{"role": "user", "content": "t0 t1 t2 t3"}]
        }),
        Proto::OpenAi => json!({
            "model": "denno-test", "max_tokens": 8, "temperature": 0.0, "stream": false,
            "messages": [{"role": "user", "content": "t0 t1 t2 t3"}]
        }),
        Proto::Ollama => json!({
            "model": "denno-test", "stream": false,
            "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
            "options": {"temperature": 0.0, "num_predict": 8}
        }),
    };
    let mut s = post_raw(addr, proto.path(), &body.to_string()).await;
    let mut buf = Vec::new();
    timeout(HEALTH, s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{} {ctx}: 後続要求が完了しない", proto.label()))
        .unwrap();
    let text = String::from_utf8_lossy(&buf);
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "{} {ctx}: 後続要求が 200 でない (429/503 の疑い): {text}",
        proto.label()
    );
    let v = parse_json_body(&text);
    match proto {
        Proto::Anthropic => assert_eq!(v["type"], "message", "body = {text}"),
        Proto::OpenAi => assert_eq!(v["object"], "chat.completion", "body = {text}"),
        Proto::Ollama => assert_eq!(v["done"], json!(true), "body = {text}"),
    }
}

// ---------------------------------------------------------------------------
// 1. 有界キューの FIFO・容量・クロスリクエスト非混線
// ---------------------------------------------------------------------------

fn completion_body(prompt: &str, max_tokens: usize) -> String {
    json!({
        "model": "denno-test",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false,
    })
    .to_string()
}

fn words(v: &Value) -> Vec<String> {
    v.as_str()
        .unwrap_or_default()
        .split_whitespace()
        .map(|s| s.to_string())
        .collect()
}

#[tokio::test]
async fn bounded_queue_is_fifo_and_full_queue_rejects_without_consuming_capacity() {
    let _guard = serial().await;
    // キュー容量 2。スロット 4 本を長い生成で埋めてから 2 本を待たせる。
    let (state, _forwards, prefills) = test_app(2);
    let addr = serve(state.clone()).await;
    let slots = MAX_ACTIVE_SESSIONS;

    // filler: 最後のトークンが t0 (prefill 列 [0, 0] で識別)。
    // キュー容量は 2 なので、1 本ずつ pull を待ってから次を積む
    // (一斉に積むと 3 本目以降がキュー満杯で拒否される)。
    let mut fillers = Vec::new();
    for i in 0..slots {
        let s = post_raw(addr, "/v1/completions", &completion_body("t0 t0", MAX_TOKENS)).await;
        fillers.push(s);
        let want = i + 1;
        wait_until("全スロット稼働", 10, || state.scheduler.in_flight() == want).await;
    }

    // 待ち行列へ A → B の順で積む (prefill 列で識別)。
    let mut a = post_raw(addr, "/v1/completions", &completion_body("t2 t3", 4)).await;
    wait_until("A が待ち行列に載る", 5, || state.scheduler.pending() == 1).await;
    let mut b = post_raw(addr, "/v1/completions", &completion_body("t5 t6", 4)).await;
    wait_until("B が待ち行列に載る", 5, || state.scheduler.pending() == 2).await;
    assert_eq!(state.scheduler.in_flight(), slots, "待ち行列中に pull された");

    // キュー満杯: 3 本目は即座に拒否され、容量を消費しない。
    let mut c = post_raw(addr, "/v1/completions", &completion_body("t0 t1", 4)).await;
    let mut cbuf = Vec::new();
    timeout(Duration::from_secs(10), c.read_to_end(&mut cbuf))
        .await
        .expect("キュー満杯の応答が返らない")
        .unwrap();
    let ctext = String::from_utf8_lossy(&cbuf);
    let code = status_code(&ctext);
    assert!(
        code == 429 || code == 503,
        "キュー満杯が native 封筒で返らない (status = {code}): {ctext}"
    );
    assert!(
        ctext.to_ascii_lowercase().contains("retry-after"),
        "キュー満杯の応答に Retry-After が無い: {ctext}"
    );
    assert_eq!(state.scheduler.pending(), 2, "拒否がキュー容量を消費した");
    assert_eq!(state.scheduler.in_flight(), slots, "拒否がスロットを消費した");

    // filler を RST で落とすと、ワーカーは空きスロットへ A → B の順で pull する。
    for s in fillers {
        abrupt_close(s);
    }

    let mut abuf = Vec::new();
    timeout(HEALTH, a.read_to_end(&mut abuf))
        .await
        .expect("A が完了しない")
        .unwrap();
    let mut bbuf = Vec::new();
    timeout(HEALTH, b.read_to_end(&mut bbuf))
        .await
        .expect("B が完了しない")
        .unwrap();
    let atext = String::from_utf8_lossy(&abuf).into_owned();
    let btext = String::from_utf8_lossy(&bbuf).into_owned();
    assert!(atext.starts_with("HTTP/1.1 200"), "A が 200 でない: {atext}");
    assert!(btext.starts_with("HTTP/1.1 200"), "B が 200 でない: {btext}");
    let av = parse_json_body(&atext);
    let bv = parse_json_body(&btext);
    // A: t2 t3 → t4 t5 t6 t7 / B: t5 t6 → t7 t8 t9 t10
    assert_eq!(words(&av["choices"][0]["text"]), ["t4", "t5", "t6", "t7"], "A = {av}");
    assert_eq!(
        words(&bv["choices"][0]["text"]),
        ["t7", "t8", "t9", "t10"],
        "B = {bv}"
    );
    assert_eq!(av["usage"]["prompt_tokens"], 2, "A = {av}");
    assert_eq!(bv["usage"]["prompt_tokens"], 2, "B = {bv}");

    // FIFO: A ([2,3]) の prefill が B ([5,6]) より先に記録される。
    let order = prefills.lock().unwrap().clone();
    let pos_a = order.iter().position(|p| p == &vec![2u32, 3]);
    let pos_b = order.iter().position(|p| p == &vec![5u32, 6]);
    let (pos_a, pos_b) = (
        pos_a.expect("A の prefill が記録されていない"),
        pos_b.expect("B の prefill が記録されていない"),
    );
    assert!(
        pos_a < pos_b,
        "待ち行列の開始順が受付順でない (A at {pos_a}, B at {pos_b}): {order:?}"
    );

    wait_idle(&state, WAIT.as_secs()).await;
    assert_idle(&state, "fifo");
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 2, "完了数が合わない: {st:?}");
    assert_eq!(st.aborted_disconnected, slots, "切断数が合わない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "期限超過に化けた: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラーに化けた: {st:?}");
    assert_metrics_idle(addr, "fifo").await;

    for p in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        followup_ok(addr, p, "fifo").await;
    }
    assert_idle(&state, "fifo followups");
}

// ---------------------------------------------------------------------------
// 2. 同時実行の応答本文が混線しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn concurrent_completions_do_not_leak_tokens_across_requests() {
    let _guard = serial().await;
    let (state, _forwards, _prefills) = test_app(16);
    let addr = serve(state.clone()).await;

    // 偶数は "t0 t1" (→ t2 t3 t4 t5)、奇数は "t5 t6" (→ t7 t8 t9 t10)。
    let mut tasks = Vec::new();
    for i in 0..8usize {
        let prompt = if i % 2 == 0 { "t0 t1" } else { "t5 t6" };
        let mut s = post_raw(addr, "/v1/completions", &completion_body(prompt, 4)).await;
        let expect: Vec<&str> = if i % 2 == 0 {
            vec!["t2", "t3", "t4", "t5"]
        } else {
            vec!["t7", "t8", "t9", "t10"]
        };
        tasks.push(tokio::spawn(async move {
            let mut buf = Vec::new();
            timeout(HEALTH, s.read_to_end(&mut buf))
                .await
                .expect("同時要求が完了しない")
                .unwrap();
            (i, expect, String::from_utf8_lossy(&buf).into_owned())
        }));
    }
    for t in tasks {
        let (i, expect, text) = t.await.unwrap();
        assert!(text.starts_with("HTTP/1.1 200"), "req {i} が 200 でない: {text}");
        let v = parse_json_body(&text);
        let got = words(&v["choices"][0]["text"]);
        assert_eq!(got, expect, "req {i}: 応答トークン列が混線した: {v}");
        assert_eq!(v["usage"]["prompt_tokens"], 2, "req {i}: {v}");
        // 他方の専有トークンが混ざっていないこと (明示)。
        if i % 2 == 0 {
            for tok in ["t7", "t8", "t9", "t10"] {
                assert!(!got.iter().any(|g| g == tok), "req {i}: 他要求の {tok} が混入: {v}");
            }
        } else {
            for tok in ["t2", "t3", "t4", "t5"] {
                assert!(!got.iter().any(|g| g == tok), "req {i}: 他要求の {tok} が混入: {v}");
            }
        }
    }

    wait_idle(&state, WAIT.as_secs()).await;
    assert_idle(&state, "isolation");
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 8, "完了数が合わない: {st:?}");
    assert_eq!(st.aborted_disconnected, 0, "切断に化けた: {st:?}");
    assert_metrics_idle(addr, "isolation").await;
}

// ---------------------------------------------------------------------------
// 3. ストリーム途中の half-close (FIN) / abrupt RST → 解放・非漏洩
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Disconnect {
    /// 書き込み側だけ閉じる (FIN)。読み取り側は開いたまま最後まで読む。
    HalfClose,
    /// SO_LINGER=0 で接続を捨てる (RST)。
    Rst,
}

async fn mid_stream_disconnect(proto: Proto, how: Disconnect) {
    let _guard = serial().await;
    let (state, forwards, _prefills) = test_app(8);
    let addr = serve(state.clone()).await;
    let ctx = format!("{} {:?}", proto.label(), how);

    let mut s = post_raw(addr, proto.path(), &proto.body(MAX_TOKENS)).await;
    let mut buf = String::new();
    assert!(
        read_until_chunks(&mut s, &mut buf, proto, 3, 15).await,
        "{ctx}: 最初の 3 chunk が届かない: {buf}"
    );
    assert!(
        !buf.contains(proto.terminal()),
        "{ctx}: 切断前に終端した: {buf}"
    );
    wait_until(&format!("{ctx}: in_flight"), 5, || {
        state.scheduler.in_flight() == 1
    })
    .await;

    let completed_stream;
    match how {
        Disconnect::Rst => {
            abrupt_close(s);
            completed_stream = false;
        }
        Disconnect::HalfClose => {
            // 書き込み側を閉じる。hyper が応答を畳むか最後まで流すかは実装依存なので、
            // どちらでも「漏れない・会計が合う」ことを契約にする。
            s.shutdown().await.expect("half-close に失敗");
            let mut rest = Vec::new();
            let _ = timeout(HEALTH, s.read_to_end(&mut rest)).await;
            buf.push_str(&String::from_utf8_lossy(&rest));
            completed_stream = buf.contains(proto.terminal());
        }
    }

    wait_idle(&state, WAIT.as_secs()).await;
    assert_idle(&state, &ctx);
    let st = state.scheduler.stats();
    if completed_stream {
        assert_eq!(st.completed, 1, "{ctx}: half-close 後も完走すべき: {st:?}");
        assert_eq!(st.aborted_disconnected, 0, "{ctx}: 完走が切断に化けた: {st:?}");
    } else {
        assert_eq!(st.completed, 0, "{ctx}: 途中切断が完了に化けた: {st:?}");
        assert_eq!(
            st.aborted_disconnected, 1,
            "{ctx}: 切断打ち切り数が合わない: {st:?}"
        );
    }
    assert_eq!(st.aborted_timeout, 0, "{ctx}: 期限超過に化けた: {st:?}");
    assert_eq!(st.aborted_error, 0, "{ctx}: エラーに化けた: {st:?}");
    assert_generation_stopped(&forwards, &ctx).await;
    assert_metrics_idle(addr, &ctx).await;

    let text = get_raw(addr, "/metrics").await;
    assert_prometheus_format(&text, &ctx);
    assert_eq!(
        metric_value(
            &text,
            "denno_requests_aborted_total{reason=\"disconnected\"}"
        ),
        Some(u8::from(!completed_stream) as f64),
        "{ctx}: 切断計数が合わない:\n{text}"
    );

    for p in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        followup_ok(addr, p, &ctx).await;
    }
    assert_idle(&state, &ctx);
}

#[tokio::test]
async fn anthropic_half_close_mid_stream_releases_everything() {
    mid_stream_disconnect(Proto::Anthropic, Disconnect::HalfClose).await;
}

#[tokio::test]
async fn openai_half_close_mid_stream_releases_everything() {
    mid_stream_disconnect(Proto::OpenAi, Disconnect::HalfClose).await;
}

#[tokio::test]
async fn ollama_half_close_mid_stream_releases_everything() {
    mid_stream_disconnect(Proto::Ollama, Disconnect::HalfClose).await;
}

#[tokio::test]
async fn anthropic_abrupt_rst_mid_stream_releases_everything() {
    mid_stream_disconnect(Proto::Anthropic, Disconnect::Rst).await;
}

#[tokio::test]
async fn openai_abrupt_rst_mid_stream_releases_everything() {
    mid_stream_disconnect(Proto::OpenAi, Disconnect::Rst).await;
}

#[tokio::test]
async fn ollama_abrupt_rst_mid_stream_releases_everything() {
    mid_stream_disconnect(Proto::Ollama, Disconnect::Rst).await;
}

// ---------------------------------------------------------------------------
// 4. /metrics / /health / /ready の「実行中」と「停止後」の会計
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_are_consistent_during_load_and_after_aborts() {
    let _guard = serial().await;
    let (state, _forwards, _prefills) = test_app(8);
    let addr = serve(state.clone()).await;
    let slots = MAX_ACTIVE_SESSIONS;

    let before = get_raw(addr, "/metrics").await;
    assert_prometheus_format(&before, "before");
    let before_completed =
        metric_value(&before, "denno_requests_completed_total").expect("completed_total が無い");
    let before_prompt =
        metric_value(&before, "denno_prompt_tokens_total").expect("prompt_tokens_total が無い");

    // 4 本でスロットを埋め、2 本を待ち行列に積む。
    let mut sockets = Vec::new();
    for _ in 0..slots {
        sockets.push(post_raw(addr, "/v1/chat/completions", &Proto::OpenAi.body(MAX_TOKENS)).await);
    }
    wait_until("全スロット稼働", 10, || state.scheduler.in_flight() == slots).await;
    for _ in 0..2 {
        sockets.push(post_raw(addr, "/v1/chat/completions", &Proto::OpenAi.body(MAX_TOKENS)).await);
    }
    wait_until("待ち行列に載る", 5, || state.scheduler.pending() >= 1).await;

    // 実行中の /health / /ready / /metrics。
    let health = get_raw(addr, "/health").await;
    assert!(health.starts_with("HTTP/1.1 200"), "/health が 200 でない: {health}");
    assert_eq!(parse_json_body(&health)["status"], "ok");

    let ready = get_raw(addr, "/ready").await;
    assert!(ready.starts_with("HTTP/1.1 200"), "/ready が 200 でない: {ready}");
    let rv = parse_json_body(&ready);
    assert_eq!(rv["ready"], json!(true), "/ready = {rv}");
    let r_in_flight = rv["in_flight"].as_u64().expect("in_flight が無い");
    let r_pending = rv["pending"].as_u64().expect("pending が無い");
    assert!(
        (1..=slots as u64).contains(&r_in_flight),
        "/ready in_flight が上限外: {rv}"
    );
    assert!(r_pending >= 1, "/ready pending が 0: {rv}");

    let during = get_raw(addr, "/metrics").await;
    assert_prometheus_format(&during, "during");
    let d_in_flight = metric_value(&during, "denno_requests_in_flight").expect("in_flight が無い");
    let d_queued = metric_value(&during, "denno_requests_queued").expect("queued が無い");
    assert!(
        d_in_flight >= 1.0 && d_in_flight <= slots as f64,
        "実行中の in_flight が上限外: {d_in_flight}\n{during}"
    );
    assert!(d_queued >= 1.0, "実行中の queued が 0: {d_queued}\n{during}");
    // 停止前からカウンタが減っていない (単調)。
    assert!(
        metric_value(&during, "denno_requests_completed_total").unwrap() >= before_completed,
        "completed_total が減った"
    );
    assert!(
        metric_value(&during, "denno_prompt_tokens_total").unwrap() >= before_prompt,
        "prompt_tokens_total が減った"
    );

    // 全クライアントを RST → 4 本 + 待ち行列 2 本が回収される。
    for s in sockets {
        abrupt_close(s);
    }
    wait_idle(&state, WAIT.as_secs()).await;
    assert_idle(&state, "during load");
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 0, "切断が完了に化けた: {st:?}");
    assert_eq!(
        st.aborted_disconnected,
        slots + 2,
        "切断数が合わない: {st:?}"
    );
    assert_eq!(st.aborted_timeout, 0, "期限超過に化けた: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラーに化けた: {st:?}");

    let after = get_raw(addr, "/metrics").await;
    assert_prometheus_format(&after, "after");
    assert_metrics_idle(addr, "after").await;
    assert_eq!(
        metric_value(
            &after,
            "denno_requests_aborted_total{reason=\"disconnected\"}"
        ),
        Some((slots + 2) as f64),
        "停止後の切断計数が合わない:\n{after}"
    );
    assert_eq!(
        metric_value(&after, "denno_requests_completed_total"),
        Some(before_completed),
        "切断で completed_total が動いた:\n{after}"
    );

    // /ready の aborts も同じ値。
    let ready = get_raw(addr, "/ready").await;
    let rv = parse_json_body(&ready);
    assert_eq!(rv["in_flight"], json!(0), "/ready in_flight が 0 でない: {rv}");
    assert_eq!(rv["pending"], json!(0), "/ready pending が 0 でない: {rv}");
    assert_eq!(
        rv["aborts"]["disconnected"],
        json!(slots + 2),
        "/ready の切断計数が合わない: {rv}"
    );

    for p in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        followup_ok(addr, p, "after").await;
    }
    assert_idle(&state, "after followups");
}

// ---------------------------------------------------------------------------
// 5. 0 出力トークンで完走した要求も会計に載る (completed_total のドリフト回帰)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_output_token_completion_is_counted_in_metrics() {
    let _guard = serial().await;
    let (state, _forwards, _prefills) = test_app(8);
    let addr = serve(state.clone()).await;

    let before = get_raw(addr, "/metrics").await;
    assert_prometheus_format(&before, "zero before");
    let before_completed =
        metric_value(&before, "denno_requests_completed_total").expect("completed_total が無い");
    let before_prompt =
        metric_value(&before, "denno_prompt_tokens_total").expect("prompt_tokens_total が無い");

    // プロンプトをコンテキスト長ちょうど (CTX トークン) にする → max_tokens が 0 に
    // クランプされ、prefill だけで完走する (output_tokens = 0)。
    let prompt = vec!["t1"; CTX].join(" ");
    let mut s = post_raw(addr, "/v1/completions", &completion_body(&prompt, 4)).await;
    let mut buf = Vec::new();
    timeout(HEALTH, s.read_to_end(&mut buf))
        .await
        .expect("0 トークン完走が返らない")
        .unwrap();
    let text = String::from_utf8_lossy(&buf).into_owned();
    assert!(text.starts_with("HTTP/1.1 200"), "0 トークン完走が 200 でない: {text}");
    let v = parse_json_body(&text);
    assert_eq!(v["usage"]["prompt_tokens"], CTX as u64, "body = {v}");
    assert_eq!(v["usage"]["completion_tokens"], 0, "body = {v}");
    assert_eq!(words(&v["choices"][0]["text"]), Vec::<String>::new(), "body = {v}");

    wait_idle(&state, WAIT.as_secs()).await;
    assert_idle(&state, "zero");
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 1, "完走が計上されていない: {st:?}");

    let after = get_raw(addr, "/metrics").await;
    assert_prometheus_format(&after, "zero after");
    let after_completed =
        metric_value(&after, "denno_requests_completed_total").expect("completed_total が無い");
    let after_prompt =
        metric_value(&after, "denno_prompt_tokens_total").expect("prompt_tokens_total が無い");
    assert_eq!(
        after_completed - before_completed,
        1.0,
        "0 トークン完走が completed_total に載っていない:\n{after}"
    );
    assert_eq!(
        after_prompt - before_prompt,
        CTX as f64,
        "0 トークン完走の prompt トークンが prompt_tokens_total に載っていない:\n{after}"
    );

    // /ready の aborts.completed (スケジューラ局所) と、このテスト中の
    // /metrics 完了計数の増分が一致する (ドリフトしない)。
    let ready = get_raw(addr, "/ready").await;
    let rv = parse_json_body(&ready);
    assert_eq!(rv["aborts"]["completed"], json!(1), "/ready = {rv}");
    assert_eq!(
        rv["aborts"]["completed"].as_f64(),
        Some(after_completed - before_completed),
        "/ready と /metrics の完了計数の増分がずれた: {rv}\n{after}"
    );
}
