//! task 3166: denno-view の `/chat` SSE プロキシ (上流 `/v1/messages`) の
//! ストリーミング素通しを 3 軸で監査する。
//!
//!   1. 応答ヘッダのサニタイズ: 上流の SSE 応答ヘッダのうち中継してよいのは
//!      `Content-Type` だけで、`Set-Cookie` / `Location` / `X-Internal-Host` /
//!      `X-Powered-By` / `Server` は落ちる。`Cache-Control` と
//!      `X-Accel-Buffering` はプロキシ側の固定値 (`no-cache` / `no`) で上書きし、
//!      上流が「キャッシュ可」「バッファ有効」を主張しても通さない。
//!   2. ヘッダ受信後の遅いチャンク (inter-token gap) が connect/header
//!      タイムアウト (`VIEW_API_TIMEOUT_MS`) に巻き込まれないこと。タイムアウトは
//!      「送信 + 応答ヘッダ受信」までに掛かり、本文ストリームには掛からない。
//!      最初のイベントはタイムアウト内に届き、タイムアウトを超えた遅い 2 個目も
//!      打ち切られずに最後まで流れることを、到着時刻と本文の両方で固定する。
//!   3. ストリーム途中の上流リセット (RST) がハングせず、固定文言の
//!      `event: error` フレームを流して下流を綺麗に閉じること (chunked の終端
//!      `0\r\n\r\n` が届き、内部情報を漏らさず、その後の要求も通る)。
//!
//! denno-view はバイナリ crate なので Router を統合テストからは組めない。
//! 本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。上流は 127.0.0.1 の
//! TCP モック (シナリオ別に応答を変える) を立てる。外部ネットワークは使わない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// 上流の connect/header タイムアウト (ms)。遅いチャンク試験の基準値。
const API_TIMEOUT_MS: u64 = 400;
/// ヘッダ受信後に上流が黙る時間 (ms)。タイムアウトより十分長く取り、
/// 本文ストリームがタイムアウトに巻き込まれていないことを確かめる。
const INTER_TOKEN_GAP_MS: u64 = 1200;

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

struct Raw {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    raw: Vec<u8>,
}

impl Raw {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn content_type(&self) -> &str {
        self.header("content-type").unwrap_or("")
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn parse(raw: Vec<u8>) -> Option<Raw> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Raw {
        status,
        headers,
        body,
        raw,
    })
}

/// `Connection: close` で 1 往復し、EOF まで読む (応答全体をまとめて見る)。
fn request(addr: &str, method: &str, target: &str, body: &str) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(raw).unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

/// 逐次読みの結果。chunked を復号した本文と到着時刻を保持する。
struct Streamed {
    status: u16,
    headers: Vec<(String, String)>,
    /// chunked を復号した本文 (Content-Length 経路なら生の本文)。
    body: Vec<u8>,
    /// chunked の終端 `0\r\n\r\n` まで到達したか (綺麗な終端の証拠)。
    clean_end: bool,
    /// 応答ヘッダを読み終えた時刻。
    t_head: Duration,
    /// 最初の `event:` が本文に現れた時刻 (無ければ None)。
    t_first_event: Option<Duration>,
    /// EOF までの総時間。
    t_total: Duration,
}

impl Streamed {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// POST /chat を投げ、応答ヘッダと本文を「届いた順」に観測する。
/// `stop_after_first_event` が false なら EOF まで読み切る。
fn stream_chat(addr: &str, body: &str) -> Streamed {
    stream_chat_with_read_size(addr, body, 4096, None)
}

/// `read_size` バイトずつ読む版。TCP の分割境界をテストから固定するために使う。
/// `gate` があれば、最初の `event:` を観測した時点で release する
/// (上流モックが RST を送るタイミングを下流の受信に同期させるため)。
fn stream_chat_with_read_size(
    addr: &str,
    body: &str,
    read_size: usize,
    gate: Option<&ResetGate>,
) -> Streamed {
    assert!(read_size > 0);
    let t0 = Instant::now();
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!(
        "POST /chat HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();

    let mut raw = Vec::new();
    let mut tmp = vec![0u8; read_size];

    // 1. ヘッダ終端まで読む。
    let (split, t_head) = loop {
        if let Some(pos) = find(&raw, b"\r\n\r\n") {
            break (pos, t0.elapsed());
        }
        let n = s.read(&mut tmp).expect("read head");
        if n == 0 {
            panic!("応答ヘッダ前に EOF: {:?}", String::from_utf8_lossy(&raw));
        }
        raw.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let chunked = headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));

    let mut encoded = raw[split + 4..].to_vec();
    let mut body_out = Vec::new();
    let mut clean_end = false;
    let mut t_first_event = None;
    let mut decoder = ChunkDecoder::new(chunked);

    // 2. EOF まで読み、chunked を逐次復号する。
    loop {
        // まず現在のバッファから復号できる分を吐き出す。
        let consumed = decoder.push(&encoded, &mut body_out, &mut clean_end);
        encoded.drain(..consumed);
        if t_first_event.is_none() && find(&body_out, b"event:").is_some() {
            t_first_event = Some(t0.elapsed());
            if let Some(gate) = gate {
                gate.release();
            }
        }
        let n = match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => panic!("応答本文の読み取りに失敗: {e}"),
        };
        encoded.extend_from_slice(&tmp[..n]);
    }
    let consumed = decoder.push(&encoded, &mut body_out, &mut clean_end);
    encoded.drain(..consumed);
    if t_first_event.is_none() && find(&body_out, b"event:").is_some() {
        t_first_event = Some(t0.elapsed());
        if let Some(gate) = gate {
            gate.release();
        }
    }
    let t_total = t0.elapsed();

    Streamed {
        status,
        headers,
        body: body_out,
        clean_end,
        t_head,
        t_first_event,
        t_total,
    }
}

/// chunked の増分デコーダ。`push` はバッファから消費したバイト数を返し、
/// 完成したチャンク本体を `out` へ足す。終端 `0\r\n\r\n` を見たら `clean` を立てる。
///
/// TCP は任意の境界で切れる。旧実装は `remaining == Some(0)` を「通常チャンクの
/// 末尾 CRLF 待ち」と「終端チャンクの CRLF 待ち」で兼用していたため、終端の
/// `0\r\n` と直後の `\r\n` が別の read で届くと、CRLF を通常チャンクの末尾と
/// みなして次のサイズ行を探し続け、`clean` が立たなかった。静かなホストでは
/// 1 回の read に収まるので出ず、負荷時にだけ落ちた。
/// `at_end` で「いま trailer の終端 CRLF を待っている」を明示して分ける。
struct ChunkDecoder {
    chunked: bool,
    /// 現在のチャンクの残り本体バイト数 (Some(0) = 直後の CRLF 待ち)。
    remaining: Option<usize>,
    /// `0` サイズ行を読んだ。次に消費する CRLF がストリームの終端。
    at_end: bool,
    /// 終端チャンクまで読み終えた。
    done: bool,
}

impl ChunkDecoder {
    fn new(chunked: bool) -> ChunkDecoder {
        ChunkDecoder {
            chunked,
            remaining: None,
            at_end: false,
            done: false,
        }
    }

    fn push(&mut self, buf: &[u8], out: &mut Vec<u8>, clean: &mut bool) -> usize {
        if !self.chunked {
            out.extend_from_slice(buf);
            return buf.len();
        }
        let mut i = 0;
        loop {
            if self.done {
                // 終端後は何も読まない (残りは無視する)。
                return buf.len();
            }
            if let Some(rem) = self.remaining {
                if rem == 0 {
                    // チャンク本体は読み終えた。直後の CRLF を待つ。終端チャンクなら
                    // これが trailer の終端で、ここでストリーム完了になる。
                    if buf.len() - i < 2 {
                        break;
                    }
                    i += 2;
                    self.remaining = None;
                    if self.at_end {
                        self.done = true;
                        *clean = true;
                        return i;
                    }
                    continue;
                }
                let avail = buf.len() - i;
                if avail == 0 {
                    break;
                }
                let take = rem.min(avail);
                out.extend_from_slice(&buf[i..i + take]);
                i += take;
                self.remaining = Some(rem - take);
                continue;
            }
            // サイズ行を探す。
            let Some(pos) = find(&buf[i..], b"\r\n") else {
                break;
            };
            let line = String::from_utf8_lossy(&buf[i..i + pos]).into_owned();
            let size_str = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_str, 16)
                .unwrap_or_else(|_| panic!("不正な chunk size: {line:?}"));
            i += pos + 2;
            if size == 0 {
                // 終端チャンク。trailer は無いので直後の CRLF だけ消費する。
                // CRLF がまだ届いていなければ `remaining == Some(0)` で待つ。
                self.at_end = true;
                self.remaining = Some(0);
                continue;
            }
            self.remaining = Some(size);
        }
        i
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

// ───────────────────────── 上流の TCP モック ─────────────────────────

fn read_request(s: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
            let mut lines = head.split("\r\n");
            let first = lines.next()?;
            let mut it = first.split_whitespace();
            let method = it.next()?.to_string();
            let target = it.next()?.to_string();
            let want = lines
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            let mut body = buf[pos + 4..].to_vec();
            while body.len() < want {
                let n = s.read(&mut tmp).ok()?;
                if n == 0 {
                    break;
                }
                body.extend_from_slice(&tmp[..n]);
            }
            body.truncate(want);
            return Some((method, target, body));
        }
    }
}

fn write_chunk(s: &mut TcpStream, data: &[u8]) {
    let head = format!("{:x}\r\n", data.len());
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(data);
    let _ = s.write_all(b"\r\n");
    let _ = s.flush();
}

/// 上流の 1 接続を処理する。要求を 1 本読み、本文の `mode` で応答を変える。
fn handle_conn(mut s: TcpStream, _port: u16, gate: Arc<ResetGate>) {
    s.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let Some((_method, target, body)) = read_request(&mut s) else {
        return;
    };
    // pump_upstream の WS ハンドシェイクは失敗させる (応答せず閉じる)。
    if target.starts_with("/v1/telemetry/ws") {
        return;
    }
    if target != "/v1/messages" {
        let _ = s.write_all(
            b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        let _ = s.flush();
        return;
    }
    let body = String::from_utf8_lossy(&body);
    if body.contains("sse_headers_leak") {
        // 上流が余計なヘッダ + キャッシュ可 + バッファ有効を主張する。
        let head = "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream\r\n\
             Cache-Control: public, max-age=3600\r\n\
             X-Accel-Buffering: yes\r\n\
             Set-Cookie: upstream_session=leak; Path=/\r\n\
             Location: http://127.0.0.1/admin\r\n\
             X-Internal-Host: internal-upstream-host\r\n\
             X-Powered-By: denno-internal\r\n\
             Server: internal-upstream\r\n\
             Transfer-Encoding: chunked\r\n\
             Connection: close\r\n\r\n";
        let _ = s.write_all(head.as_bytes());
        let _ = s.flush();
        write_chunk(
            &mut s,
            b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
        );
        write_chunk(
            &mut s,
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let _ = s.write_all(b"0\r\n\r\n");
        let _ = s.flush();
        return;
    }
    if body.contains("sse_slow_chunks") {
        // ヘッダは即返し、最初のイベントも即送る。2 個目はタイムアウトより
        // 十分長く待ってから送る (inter-token gap)。
        let head = "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\n\
             Transfer-Encoding: chunked\r\n\
             Connection: close\r\n\r\n";
        let _ = s.write_all(head.as_bytes());
        let _ = s.flush();
        write_chunk(
            &mut s,
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"first\"}}\n\n",
        );
        thread::sleep(Duration::from_millis(INTER_TOKEN_GAP_MS));
        write_chunk(
            &mut s,
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"second\"}}\n\n",
        );
        write_chunk(
            &mut s,
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let _ = s.write_all(b"0\r\n\r\n");
        let _ = s.flush();
        return;
    }
    if body.contains("sse_reset_midstream") {
        // ヘッダ + 途中までのイベントを送った直後に RST で接続を切る。
        let head = "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\n\
             Transfer-Encoding: chunked\r\n\
             Connection: close\r\n\r\n";
        let _ = s.write_all(head.as_bytes());
        let _ = s.flush();
        write_chunk(
            &mut s,
            b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
        );
        // task 4664: 下流 (プロキシ経由のクライアント) が message_start を
        // 実際に観測するまで待ってから RST を送る。待たずに RST すると、2-vCPU
        // ランナーのスケジューリング次第で RST がプロキシの recv バッファ drain
        // より先に着き、Linux が未読の message_start を捨ててしまう。
        gate.wait(Duration::from_secs(5));
        set_linger_zero(&s);
        drop(s); // RST
        return;
    }
    // 既定: 正常な SSE を最後まで流す。
    let stream_body = "event: message_start\ndata: {\"type\":\"message_start\"}\n\n\
         event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hi\"}}\n\n\
         event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{stream_body}",
        stream_body.len()
    );
    let _ = s.write_all(resp.as_bytes());
    let _ = s.flush();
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
    // SAFETY: `l` は Linger のローカル値、`s` は有効な TcpStream で fd は
    // 生きており、setsockopt は SO_LINGER にこの構造体を読むだけ。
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

/// task 4664: 「下流クライアントが最初のイベントを観測した」を上流モックへ
/// 伝える片方向ゲート。固定 sleep ではなく明示的な同期で RST のタイミングを
/// 決め、2-vCPU のスケジューリング揺らぎでも未読データを捨てない。
struct ResetGate {
    released: Mutex<bool>,
    cv: Condvar,
}

impl ResetGate {
    fn new() -> ResetGate {
        ResetGate {
            released: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    /// 下流が message_start を観測したら呼ぶ。
    fn release(&self) {
        let mut released = self.released.lock().unwrap_or_else(|e| e.into_inner());
        *released = true;
        self.cv.notify_all();
    }

    /// release されるまで待つ。上限に達したら false を返し、呼び出し側は
    /// RST を送ってテストを意味のある失敗に導く (ハングさせない)。
    fn wait(&self, limit: Duration) -> bool {
        let released = self.released.lock().unwrap_or_else(|e| e.into_inner());
        let (released, _) = self
            .cv
            .wait_timeout_while(released, limit, |r| !*r)
            .unwrap_or_else(|e| e.into_inner());
        *released
    }
}

struct Mock {
    port: u16,
    stop: Arc<AtomicBool>,
    gate: Arc<ResetGate>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    fn start() -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let gate = Arc::new(ResetGate::new());
        let gate2 = gate.clone();
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let gate = gate2.clone();
                        thread::spawn(move || handle_conn(stream, port, gate));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Mock {
            port,
            stop,
            gate,
            handle: Some(handle),
        }
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }

    /// 下流が最初のイベントを観測したことを上流モックへ知らせるためのゲート。
    fn gate(&self) -> Arc<ResetGate> {
        self.gate.clone()
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// ───────────────────────── denno-view 起動 ─────────────────────────

fn free_port() -> u16 {
    // OS に空きポートを選ばせる (port 0)。固定範囲 + プロセス内カウンタでは、
    // 範囲の 512 幅が隣り合うテストバイナリの base (16 刻み) を覆うため、別
    // バイナリの子プロセスと同じ番号を引きうる。ephemeral なら稼働中の
    // listener と重複しないので、子プロセスの bind 衝突も起きにくい。
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn post(&self, target: &str, body: &str) -> Raw {
        request(&self.addr(), "POST", target, body)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn try_probe(addr: &str) -> Option<Raw> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(raw)
}

fn start_view(mock: &Mock) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", mock.upstream())
            .env("VIEW_API_TIMEOUT_MS", API_TIMEOUT_MS.to_string())
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn denno-view binary");

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break;
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 && r.text().starts_with("<!DOCTYPE html>") {
                    return View { child, port };
                }
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve / on any candidate port");
}

// ───────────────────────── 監査ヘルパ ─────────────────────────

/// 応答全体 (ヘッダ + 本文) に内部エンドポイントの痕跡が無いこと。
fn assert_no_leak(label: &str, raw: &[u8], port: u16) {
    let all = String::from_utf8_lossy(raw).into_owned();
    let needles = [
        format!(":{port}"),
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "https://".to_string(),
        "ws://".to_string(),
        "internal-upstream".to_string(),
        "denno-internal".to_string(),
        "connection reset".to_string(),
        "Connection reset".to_string(),
        "os error".to_string(),
        "panicked at".to_string(),
        "RUST_BACKTRACE".to_string(),
    ];
    for needle in &needles {
        assert!(
            !all.contains(needle.as_str()),
            "{label} が内部情報 {needle:?} を漏らす: {all:?}"
        );
    }
}

fn assert_security_headers(label: &str, headers: &[(String, String)]) {
    let get = |n: &str| {
        headers
            .iter()
            .find(|(k, _)| k == n)
            .map(|(_, v)| v.as_str())
    };
    let csp = get("content-security-policy").unwrap_or_else(|| panic!("{label} に CSP が無い"));
    assert!(csp.contains("default-src"), "{label} の CSP: {csp}");
    assert_eq!(
        get("x-content-type-options"),
        Some("nosniff"),
        "{label} の x-content-type-options"
    );
}

// ───────────────────────── 1. 応答ヘッダのサニタイズ ─────────────────────────

#[test]
fn sse_response_headers_are_sanitized_and_cache_overridden() {
    let mock = Mock::start();
    let v = start_view(&mock);

    let r = v.post(
        "/chat",
        r#"{"model":"denno","stream":true,"mode":"sse_headers_leak"}"#,
    );
    assert_eq!(r.status, 200, "SSE の status が 200 でない: {:?}", r.text());
    assert!(
        r.content_type().starts_with("text/event-stream"),
        "SSE の Content-Type: {:?}",
        r.content_type()
    );

    // 上流の余計なヘッダは中継で落ちる。
    for forbidden in [
        "set-cookie",
        "location",
        "x-internal-host",
        "x-powered-by",
        "server",
    ] {
        assert!(
            r.header(forbidden).is_none(),
            "上流の {forbidden} が中継で漏れている: {:?}",
            r.header(forbidden)
        );
    }

    // キャッシュ・バッファ方針はプロキシ側の固定値で上流の主張を上書きする。
    assert_eq!(
        r.header("cache-control"),
        Some("no-cache"),
        "上流の Cache-Control が上書きされていない: {:?}",
        r.header("cache-control")
    );
    assert_eq!(
        r.header("x-accel-buffering"),
        Some("no"),
        "x-accel-buffering が no でない: {:?}",
        r.header("x-accel-buffering")
    );

    // 本文は素通しする。
    let text = r.text();
    assert!(
        text.contains("event: message_start"),
        "SSE 本文が欠けた: {text:?}"
    );
    assert!(
        text.contains("event: message_stop"),
        "SSE 本文が途中で切れた: {text:?}"
    );

    assert_security_headers("sse_headers_leak", &r.headers);
    assert_no_leak("sse_headers_leak", &r.raw, mock.port);
}

// ───────────────────── 2. 遅いチャンクはタイムアウトに巻き込まれない ─────────────────────

#[test]
fn slow_inter_token_chunks_survive_header_timeout() {
    let mock = Mock::start();
    let v = start_view(&mock);

    let s = stream_chat(
        &v.addr(),
        r#"{"model":"denno","stream":true,"mode":"sse_slow_chunks"}"#,
    );

    assert_eq!(s.status, 200, "SSE の status が 200 でない");
    assert!(
        s.header("content-type")
            .is_some_and(|c| c.starts_with("text/event-stream")),
        "SSE の Content-Type: {:?}",
        s.header("content-type")
    );

    // ヘッダ + 最初のイベントはタイムアウト窓 (API_TIMEOUT_MS) 内に届く。
    // send() のタイムアウトがヘッダ受信までに掛かっている証拠。
    assert!(
        s.t_head < Duration::from_millis(API_TIMEOUT_MS),
        "応答ヘッダがタイムアウト内に届いていない: {:?}",
        s.t_head
    );
    let t_first = s.t_first_event.expect("最初の event: が本文に現れなかった");
    assert!(
        t_first < Duration::from_millis(API_TIMEOUT_MS),
        "最初のイベントがタイムアウト内に届いていない: {t_first:?}"
    );

    // 2 個目のイベントはタイムアウトを超えてから届く。ストリームが
    // タイムアウトで打ち切られていれば t_total は API_TIMEOUT_MS 近傍で止まる。
    assert!(
        s.t_total >= Duration::from_millis(INTER_TOKEN_GAP_MS),
        "遅い 2 個目を待たずに終了した (本文がタイムアウトで切られた疑い): {:?}",
        s.t_total
    );
    let text = s.text();
    assert!(
        text.contains("\"first\"") && text.contains("\"second\""),
        "遅いチャンクが欠けた: {text:?}"
    );
    assert!(
        text.contains("event: message_stop"),
        "終端イベントが欠けた: {text:?}"
    );
    // 正常な遅延はエラーにしない。
    assert!(
        !text.contains("event: error"),
        "正常な遅いチャンクに error フレームが混ざった: {text:?}"
    );

    let mut raw = Vec::new();
    for (k, val) in &s.headers {
        raw.extend_from_slice(format!("{k}: {val}\r\n").as_bytes());
    }
    raw.extend_from_slice(&s.body);
    assert_no_leak("sse_slow_chunks", &raw, mock.port);
}

// ───────────────────── 3. ストリーム途中の上流リセット ─────────────────────

#[test]
fn midstream_upstream_reset_closes_cleanly_with_error_frame() {
    let mock = Mock::start();
    let v = start_view(&mock);

    let gate = mock.gate();
    let s = stream_chat_with_read_size(
        &v.addr(),
        r#"{"model":"denno","stream":true,"mode":"sse_reset_midstream"}"#,
        4096,
        Some(&gate),
    );

    // ヘッダは 200 のまま (ストリーム開始済み)。
    assert_eq!(s.status, 200, "リセット時もヘッダは 200");
    assert!(
        s.header("content-type")
            .is_some_and(|c| c.starts_with("text/event-stream")),
        "リセット時の Content-Type: {:?}",
        s.header("content-type")
    );

    let text = s.text();
    // リセット前に流れた部分データは保持する。
    assert!(
        text.contains("event: message_start"),
        "リセット前の部分データが消えた: {text:?}"
    );
    // 固定文言のエラーフレームを 1 本足す。
    assert!(
        text.contains("event: error"),
        "リセット時に error フレームが出ていない: {text:?}"
    );
    assert!(
        text.contains("upstream read error"),
        "error フレームの文言が固定でない: {text:?}"
    );

    // 下流は綺麗に閉じる (chunked の終端が届く / ハングしない)。
    assert!(
        s.clean_end,
        "下流の chunked 終端 0\\r\\n\\r\\n が届かず、切断が不潔: {text:?}"
    );
    assert!(
        s.t_total < Duration::from_secs(10),
        "リセット後に下流が閉じない (ハング): {:?}",
        s.t_total
    );

    // 内部情報 (RST の文言・宛先) を漏らさない。
    let mut raw = Vec::new();
    for (k, val) in &s.headers {
        raw.extend_from_slice(format!("{k}: {val}\r\n").as_bytes());
    }
    raw.extend_from_slice(&s.body);
    assert_no_leak("sse_reset_midstream", &raw, mock.port);

    // 陽性対照: リセットの後も正常な SSE が流れる (サーバーが生きている)。
    let ok = v.post(
        "/chat",
        r#"{"model":"denno","stream":true,"mode":"sse_ok"}"#,
    );
    assert_eq!(ok.status, 200, "リセット後に正常な SSE が通らない");
    assert!(
        ok.text().contains("event: message_stop"),
        "リセット後の正常 SSE が欠けた: {:?}",
        ok.text()
    );
}

// ───────────────── 3b. 同じリセットを 1 バイト読みで固定する ─────────────────

/// 負荷時に TCP が細切れで届いても、リセット時の下流終端が崩れないこと。
///
/// 旧デコーダは終端 `0\r\n\r\n` が read 境界で分割されると clean 終端を
/// 見失っていた。`read_size = 1` なら終端は必ず分割されるので、負荷を
/// かけずにその経路を決定的に踏める (負荷時にだけ落ちていた再現)。
#[test]
fn midstream_reset_is_clean_when_downstream_is_read_byte_by_byte() {
    let mock = Mock::start();
    let v = start_view(&mock);

    let gate = mock.gate();
    let s = stream_chat_with_read_size(
        &v.addr(),
        r#"{"model":"denno","stream":true,"mode":"sse_reset_midstream"}"#,
        1,
        Some(&gate),
    );

    assert_eq!(s.status, 200, "リセット時もヘッダは 200");
    assert!(
        s.header("content-type")
            .is_some_and(|c| c.starts_with("text/event-stream")),
        "リセット時の Content-Type: {:?}",
        s.header("content-type")
    );
    let text = s.text();
    assert!(
        text.contains("event: message_start"),
        "リセット前の部分データが消えた: {text:?}"
    );
    assert!(
        text.contains("upstream read error"),
        "error フレームの文言が固定でない: {text:?}"
    );
    assert!(
        s.clean_end,
        "1 バイト読みで chunked 終端 0\\r\\n\\r\\n を見失った: {text:?}"
    );
}

// ───────────────── 4. chunked デコーダ単体の分割耐性 ─────────────────

/// `chunks` を順に食わせたときの (復号本文, clean 終端)。
/// 実際の読み手と同じく、消費しきれなかった末尾は次の push へ持ち越す。
fn decode_chunks(chunks: &[&[u8]]) -> (Vec<u8>, bool) {
    let mut dec = ChunkDecoder::new(true);
    let mut body = Vec::new();
    let mut clean = false;
    let mut pending: Vec<u8> = Vec::new();
    for chunk in chunks {
        pending.extend_from_slice(chunk);
        let consumed = dec.push(&pending, &mut body, &mut clean);
        pending.drain(..consumed);
    }
    (body, clean)
}

/// 終端チャンクが read 境界で分割されても clean 終端を認識する。
/// 旧実装は `0\r\n` と `\r\n` が別 push になると `clean` を立てなかった。
#[test]
fn chunked_decoder_recognizes_terminal_chunk_split_across_reads() {
    let payload: &[u8] = b"5\r\nhello\r\n0\r\n\r\n";

    // 一括 (静かなホストで通っていた経路)。
    let (body, clean) = decode_chunks(&[payload]);
    assert_eq!(body, b"hello");
    assert!(clean, "一括で終端を認識しない");

    // 終端の CRLF をまたぐ分割。
    let (body, clean) = decode_chunks(&[b"5\r\nhello\r\n0\r\n", b"\r\n"]);
    assert_eq!(body, b"hello");
    assert!(clean, "終端 CRLF が分割されると clean 終端を認識しない");

    // 1 バイトずつ (負荷時の最悪の分割)。
    let bytes: Vec<[u8; 1]> = payload.iter().map(|b| [*b]).collect();
    let refs: Vec<&[u8]> = bytes.iter().map(|b| b.as_slice()).collect();
    let (body, clean) = decode_chunks(&refs);
    assert_eq!(body, b"hello");
    assert!(clean, "1 バイトずつ届くと clean 終端を認識しない");

    // 通常チャンクの末尾 CRLF が分割されても本文は欠けない。
    let (body, clean) = decode_chunks(&[b"5\r\nhello\r", b"\n0\r\n\r\n"]);
    assert_eq!(body, b"hello");
    assert!(clean, "通常チャンクの末尾 CRLF 分割で終端を落とした");
}
