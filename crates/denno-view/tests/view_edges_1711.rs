//! task 1711: denno-view の「端」の監査 — 空のテレメトリ列、不正なクエリ、
//! 壊れた WS メッセージ、履歴バッファの上限。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! `http_security_1209.rs` / `status_ux_1521.rs` と同じ方針で、本物のバイナリを
//! 空きポートで起動し、生の HTTP/1.1 と生の WebSocket フレームを喋って応答を
//! そのまま見る (reqwest 等の正規化を通さない)。
//!
//! 上流 (denno サーバー) は存在しない前提。VIEW_UPSTREAM は閉じたポートを指すので
//! pump は接続に失敗し続ける = テレメトリは 1 枚も来ない (空のストリーム)。
//!
//! 見ているもの:
//!   1. 空ストリームの UX: /status は frames=0 / bytes=0 / connected=false /
//!      stale=true / last_frame_age_ms=null。未設定の記録系 (/replay,
//!      /capture.bin, /tokenizer.json) は 404 + text/plain + no-store で、
//!      内部パスを本文に含めない。
//!   2. 不正なクエリ: 値が壊れていても 200/404 で返り 5xx にならない。
//!      /api/* は壊れたパーセント列だけを 400 (invalid_request_error) にし、
//!      上流 URL を本文へ漏らさない。正しい %xx は従来どおり上流へ渡る。
//!   3. 壊れた WS メッセージ: フレームでないバイナリは捨てて接続を保つ (Ping に
//!      Pong が返る)。プロトコル違反 (不正な UTF-8 / マスク無し) は Close 1002 を
//!      返して切る。どの場合もサーバーは生き続ける。
//!   4. 履歴バッファの上限: 配信 JS のリング / TopK 履歴 / 転送ログに上限があり、
//!      frames.mjs は壊れたフレームで止まって読めた分だけ返す。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

// ---- 生 HTTP -------------------------------------------------------------

struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn content_type(&self) -> &str {
        self.header("content-type").unwrap_or("")
    }

    fn cache_control(&self) -> String {
        self.header("cache-control").unwrap_or("").to_ascii_lowercase()
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない: {e}: {}", self.text()))
    }
}

fn parse(raw: &[u8], what: &str) -> Resp {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("no header terminator for {what}"));
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("bad status line for {what}: {status_line:?}"));
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Resp {
        status,
        headers,
        body,
    }
}

/// `raw_target` をそのままリクエスト行に載せる (`?x=%zz` を正規化させない)。
fn http_get(addr: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let req = format!("GET {raw_target} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, raw_target)
}

fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    // 並列に走るテスト同士が同じ番号を引くと、先に起動した子プロセスが相手の
    // 接続にも応答し、そのテスト終了時に相手側が RST / ConnectionRefused に
    // なる (bind に失敗した方は readiness 判定を通ってしまう)。
    // プロセス内カウンタで必ず別の番号を選び、bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 20000 + (std::process::id() % 400) as u16 * 16;
    for _ in 0..512 {
        let port = base + NEXT.fetch_add(1, Ordering::Relaxed) % 512;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    // 候補が全部埋まるのは異常時だけ。従来どおり OS 任せにフォールバックする。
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

    fn get(&self, target: &str) -> Resp {
        http_get(&self.addr(), target)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立てる。記録系の env は全部落とす (未設定の経路を見る)。
fn start_view() -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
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
            if TcpStream::connect(&addr).is_ok() {
                let r = http_get(&addr, "/");
                if r.status == 200 && r.text().starts_with("<!DOCTYPE html>") {
                    return View { child, port };
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve / on any candidate port");
}

// ---- 生 WebSocket --------------------------------------------------------

const OP_TEXT: u8 = 0x1;
const OP_BINARY: u8 = 0x2;
const OP_CLOSE: u8 = 0x8;
const OP_PING: u8 = 0x9;
const OP_PONG: u8 = 0xA;

struct Ws {
    s: TcpStream,
}

impl Ws {
    /// ハンドシェイクして 101 を確かめる。
    fn connect(addr: &str) -> Ws {
        let mut s = TcpStream::connect(addr).expect("connect ws");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        // Sec-WebSocket-Key は 16 バイトの base64。値そのものは検証されない。
        let req = format!(
            "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\n\
             Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            let n = s.read(&mut byte).expect("ws handshake read");
            assert_eq!(n, 1, "ws handshake closed early");
            head.push(byte[0]);
            assert!(head.len() < 8192, "ws handshake too long");
        }
        let text = String::from_utf8_lossy(&head).into_owned();
        assert!(
            text.starts_with("HTTP/1.1 101"),
            "ws handshake が 101 でない: {text:?}"
        );
        Ws { s }
    }

    fn send_masked(&mut self, opcode: u8, payload: &[u8]) {
        self.send_raw(opcode, payload, true);
    }

    fn send_unmasked(&mut self, opcode: u8, payload: &[u8]) {
        self.send_raw(opcode, payload, false);
    }

    fn send_raw(&mut self, opcode: u8, payload: &[u8], masked: bool) {
        let mask = [0x11u8, 0x22, 0x33, 0x44];
        let mut out = vec![0x80 | opcode];
        let len = payload.len();
        let mask_bit = if masked { 0x80 } else { 0x00 };
        if len < 126 {
            out.push(mask_bit | len as u8);
        } else if len < 65536 {
            out.push(mask_bit | 126);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            out.push(mask_bit | 127);
            out.extend_from_slice(&(len as u64).to_be_bytes());
        }
        if masked {
            out.extend_from_slice(&mask);
            out.extend(
                payload
                    .iter()
                    .enumerate()
                    .map(|(i, b)| b ^ mask[i % 4]),
            );
        } else {
            out.extend_from_slice(payload);
        }
        self.s.write_all(&out).expect("ws write");
        self.s.flush().unwrap();
    }

    /// サーバーフレームを timeout まで読む。戻り値 (opcode, payload) の列と、
    /// EOF で閉じたかどうか。
    fn read_frames(&mut self, timeout: Duration) -> (Vec<(u8, Vec<u8>)>, bool) {
        self.s.set_read_timeout(Some(timeout)).unwrap();
        let mut buf: Vec<u8> = Vec::new();
        let mut closed = false;
        let mut out = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            // 溜まっている分からフレームを切り出す。
            loop {
                if buf.len() < 2 {
                    break;
                }
                let op = buf[0] & 0x0f;
                let masked = buf[1] & 0x80 != 0;
                assert!(!masked, "サーバーフレームはマスクされない");
                let mut len = (buf[1] & 0x7f) as usize;
                let mut off = 2usize;
                if len == 126 {
                    if buf.len() < 4 {
                        break;
                    }
                    len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
                    off = 4;
                } else if len == 127 {
                    if buf.len() < 10 {
                        break;
                    }
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&buf[2..10]);
                    len = u64::from_be_bytes(b) as usize;
                    off = 10;
                }
                if buf.len() < off + len {
                    break;
                }
                let payload = buf[off..off + len].to_vec();
                out.push((op, payload));
                buf.drain(..off + len);
            }
            match self.s.read(&mut chunk) {
                Ok(0) => {
                    closed = true;
                    break;
                }
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    break
                }
                Err(e) => panic!("ws read error: {e}"),
            }
        }
        (out, closed)
    }
}

fn close_code(payload: &[u8]) -> u16 {
    assert!(payload.len() >= 2, "Close フレームが 2 バイト未満: {payload:?}");
    u16::from_be_bytes([payload[0], payload[1]])
}

// ---- 1. 空のテレメトリ列 -------------------------------------------------

#[test]
fn empty_stream_reports_zero_counters_and_plain_404_for_unconfigured_records() {
    let v = start_view();

    let r = v.get("/status");
    assert_eq!(r.status, 200, "GET /status");
    assert_eq!(r.cache_control(), "no-store", "/status は no-store");
    let j = r.json();
    assert_eq!(j["schema"], 1);
    assert_eq!(j["ok"], true);
    assert_eq!(j["frames"], 0, "フレームが来ていないので frames=0: {j}");
    assert_eq!(j["bytes"], 0, "bytes=0: {j}");
    assert_eq!(j["upstream"]["connected"], false);
    assert_eq!(j["upstream"]["stale"], true);
    assert!(
        j["upstream"]["last_frame_age_ms"].is_null(),
        "未受信は null (0 ではない): {}",
        j["upstream"]["last_frame_age_ms"]
    );

    // 未設定の記録系は 404 + text/plain + no-store。本文は設定方法の案内だけで、
    // 内部パスやホスト名を含まない。
    for (path, needle) in [
        ("/replay", "VIEW_REPLAY"),
        ("/capture.bin", "VIEW_CAPTURE"),
        ("/tokenizer.json", "VIEW_TOKENIZER"),
    ] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は 404");
        assert!(
            r.content_type().to_ascii_lowercase().starts_with("text/plain"),
            "GET {path} content-type: {:?}",
            r.content_type()
        );
        assert_eq!(r.cache_control(), "no-store", "GET {path} は no-store");
        let body = r.text();
        assert!(body.contains(needle), "GET {path} 本文: {body:?}");
        assert!(
            !body.contains(["/ho", "me/"].concat().as_str())
                && !body.contains("http://")
                && !body.contains("https://"),
            "GET {path} 本文が内部パス/URL を漏らす: {body:?}"
        );
    }

    // 上記の 404 を踏んだ後もサーバーは同じ応答を返し続ける (状態を持たない)。
    assert_eq!(v.get("/replay").status, 404);
    assert_eq!(v.get("/healthz").status, 200);
}

// ---- 2. 不正なクエリ -----------------------------------------------------

#[test]
fn invalid_query_params_are_ignored_or_400_but_never_5xx_or_leaky() {
    let v = start_view();

    // クエリを解釈しない経路は、壊れた値でも同じ 200/404 を返す。
    for target in [
        "/status?x=%zz",
        "/status?frames=999999999999999999999999999",
        "/status?x=%zz&frames=-1&cap=NaN",
        "/healthz?x=%zz",
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 200, "GET {target}");
        assert_eq!(r.json()["ok"], true, "GET {target}");
    }
    for target in ["/replay?limit=abc", "/capture.bin?x=%zz", "/tokenizer.json?x=%zz"] {
        let r = v.get(target);
        assert_eq!(r.status, 404, "GET {target} は 404 (5xx にしない)");
    }

    // /api/* の壊れたパーセント列は上流へ流す前に 400。本文に上流 URL を出さない。
    for target in [
        "/api/v1/model/shape?x=%zz",
        "/api/v1/model/shape?x=%",
        "/api/v1/model/shape?x=%2",
        "/api/v1/%zz",
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 400, "GET {target} は 400");
        let j = r.json();
        assert_eq!(
            j["error"]["type"], "invalid_request_error",
            "GET {target}: {j}"
        );
        let body = r.text();
        assert!(
            !body.contains("http://") && !body.contains("127.0.0.1"),
            "GET {target} が上流 URL を漏らす: {body}"
        );
    }

    // 正しい %xx は従来どおり上流へ渡る (上流は落ちているので 502 だが、
    // 400 にはならない = 400 分岐は「壊れた列」だけで発火する)。
    let r = v.get("/api/v1/model/shape?q=%41");
    assert_eq!(r.status, 502, "GET /api/v1/model/shape?q=%41 は 502");
    assert!(
        r.text().contains("upstream unreachable"),
        "502 の本文: {}",
        r.text()
    );

    assert_eq!(v.get("/healthz").status, 200, "400 の後もサーバーは生きている");
}

// ---- 3. 壊れた WS メッセージ --------------------------------------------

#[test]
fn malformed_ws_client_messages_are_dropped_or_closed_without_killing_the_server() {
    let v = start_view();

    // (a) フレームでないバイナリは捨てる。接続は保たれ、Ping に Pong が返る。
    let mut ws = Ws::connect(&v.addr());
    ws.send_masked(OP_BINARY, b"\x00\xffDNTLjunk-not-a-frame");
    ws.send_masked(OP_BINARY, &[0u8; 32]);
    ws.send_masked(OP_PING, b"ping-1711");
    // task 3579: Pong が来たことと「閉じていない」ことを確かめる窓。閉じる
    // 実装なら read_frames は EOF で即返るので、開いたままの待ちだけが残る。
    let (frames, closed) = ws.read_frames(Duration::from_millis(300));
    assert!(!closed, "バイナリを捨てただけで接続を切った");
    assert!(
        frames.iter().any(|(op, p)| *op == OP_PONG && p == b"ping-1711"),
        "Ping に Pong が返らない: {frames:?}"
    );
    drop(ws);

    // (b) 不正な UTF-8 のテキストはプロトコル違反 → Close 1002 で切る。
    let mut ws = Ws::connect(&v.addr());
    ws.send_masked(OP_TEXT, b"\xff\xfe bad utf8");
    let (frames, closed) = ws.read_frames(Duration::from_secs(3));
    assert!(closed, "プロトコル違反の後に接続が閉じない");
    let close = frames
        .iter()
        .find(|(op, _)| *op == OP_CLOSE)
        .unwrap_or_else(|| panic!("Close フレームが無い (1006 になる): {frames:?}"));
    assert_eq!(close_code(&close.1), 1002, "Close code: {close:?}");
    drop(ws);

    // (c) マスク無しのクライアントフレーム (RFC 違反) も Close 1002。
    let mut ws = Ws::connect(&v.addr());
    ws.send_unmasked(OP_TEXT, b"hello");
    let (frames, closed) = ws.read_frames(Duration::from_secs(3));
    assert!(closed, "マスク無しフレームの後に接続が閉じない");
    let close = frames
        .iter()
        .find(|(op, _)| *op == OP_CLOSE)
        .unwrap_or_else(|| panic!("Close フレームが無い: {frames:?}"));
    assert_eq!(close_code(&close.1), 1002, "Close code: {close:?}");
    drop(ws);

    // (d) 正しい Close で終わるクライアントはそのまま切断される (Pong 等は返さない)。
    let mut ws = Ws::connect(&v.addr());
    ws.send_masked(OP_CLOSE, &[0x03, 0xe8]);
    let (_frames, closed) = ws.read_frames(Duration::from_secs(3));
    assert!(closed, "クライアント Close の後に接続が閉じない");
    drop(ws);

    // どの壊れ方でもサーバーは生きていて、新しい WS クライアントを受け付ける。
    assert_eq!(v.get("/healthz").status, 200, "WS の後もサーバーが生きている");
    let mut ws = Ws::connect(&v.addr());
    ws.send_masked(OP_PING, b"after");
    let (frames, closed) = ws.read_frames(Duration::from_millis(300));
    assert!(!closed, "新しい接続が閉じられた");
    assert!(
        frames.iter().any(|(op, p)| *op == OP_PONG && p == b"after"),
        "新しい接続で Pong が返らない: {frames:?}"
    );
}

// ---- 4. 履歴バッファの上限 ----------------------------------------------

/// 配信アセットの静的監査。JS を実行せず、上限の式そのものが残っていることを見る
/// (上限を外す変更が入ればここで落ちる)。
#[test]
fn served_js_keeps_bounded_history_buffers() {
    let v = start_view();

    let dash = v.get("/dash.mjs");
    assert_eq!(dash.status, 200, "GET /dash.mjs");
    let dash = dash.text();
    for needle in [
        "export const MAX_RING_CAP = 65536",
        "Math.min(MAX_RING_CAP",
        "while (ring.values.length > c) ring.values.shift();",
        "while (s.length > cap) s.shift();",
    ] {
        assert!(dash.contains(needle), "/dash.mjs に上限の式が無い: {needle:?}");
    }

    let frames = v.get("/frames.mjs");
    assert_eq!(frames.status, 200, "GET /frames.mjs");
    let frames = frames.text();
    for needle in [
        "export function decodeFrames",
        "if (e instanceof FrameDecodeError && e.decoded.length === 0)",
        "e.decoded = out;",
        "throw e;",
    ] {
        assert!(
            frames.contains(needle),
            "/frames.mjs に「壊れた所で止める」式が無い: {needle:?}"
        );
    }

    let view2d = v.get("/view2d.mjs");
    assert_eq!(view2d.status, 200, "GET /view2d.mjs");
    let view2d = view2d.text();
    for needle in [
        "export function topkPush",
        "if (next.length > cap) next.splice(0, next.length - cap);",
        "if (st.hist[l].length > EXPERT_FREQ_WINDOW) st.hist[l].shift();",
    ] {
        assert!(view2d.contains(needle), "/view2d.mjs に上限の式が無い: {needle:?}");
    }

    // 2D の要求ログと 3D の転送ログにも上限がある。
    let page2d = v.get("/2d");
    assert_eq!(page2d.status, 200, "GET /2d");
    assert!(
        page2d.text().contains("requests.length > 200"),
        "/2d の要求ログに上限が無い"
    );
    let page3d = v.get("/3d");
    assert_eq!(page3d.status, 200, "GET /3d");
    assert!(
        page3d.text().contains("transfers.length >= TRANS_N"),
        "/3d の転送ログに上限が無い"
    );

    // 監査対象アセットに外部 CDN / デバッグ出力 / LAN IP / メールが無い。
    // 走査語は部品から組む (このテスト自身を素朴な grep 監査に引っかけないため)。
    let banned = [
        ["//cd", "n."].concat(),
        ["unpkg", ".com"].concat(),
        "jsdelivr".to_string(),
        ["console", ".log("].concat(),
        ["debug", "ger"].concat(),
        ["/ho", "me/"].concat(),
        ["mail", "to:"].concat(),
        ["@lo", "calhost"].concat(),
    ];
    let lan = [
        ["192", ".168."].concat(),
        ["172", ".16."].concat(),
        ["10.0", ".0."].concat(),
    ];
    for (path, body) in [
        ("/dash.mjs", dash),
        ("/frames.mjs", frames),
        ("/view2d.mjs", view2d),
        ("/2d", page2d.text()),
        ("/3d", page3d.text()),
    ] {
        for bad in &banned {
            assert!(
                !body.contains(bad.as_str()),
                "GET {path} に {bad:?} が含まれる"
            );
        }
        for prefix in &lan {
            assert!(
                !body.contains(prefix.as_str()),
                "GET {path} に LAN IP ({prefix}) が含まれる"
            );
        }
    }
}
