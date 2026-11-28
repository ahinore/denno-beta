//! task 2811: `denno chat` (対話 REPL = `chat::run`) のパイプ入力監査テスト。
//!
//! 本物の `denno` バイナリを子プロセスで起動し、stdin にバイト列を流す。HTTP は
//! このファイル内のモック (`std::net::TcpListener`) が受け、最後の user 発話と
//! user 数から決定的な応答を返す。
//!
//! 確かめること:
//!
//! 1. 空 stdin / 即 EOF で終了コード 0、HTTP を 1 本も出さない (model 解決は
//!    最初のターンまで遅延)。末尾に改行の無い最終行も 1 ターンとして送る
//! 2. 複数行の入力は 1 行 1 ターン。CJK / 絵文字 / ZWJ は本文でそのまま往復する
//! 3. 不正 UTF-8 の行は診断を 1 行出して捨て、REPL は続く。改行で終わらない
//!    不正行でも無限ループしない
//! 4. 上限 (`DENNO_CHAT_MAX_LINE_BYTES`) 超えの行は読み捨てて続行する
//!    (改行までを溜めない)
//! 5. スラッシュコマンドの境界 (未知 / 大文字 / 引数なし / 末尾空白) は
//!    1 行の診断で継続し、HTTP を送らない
//! 6. `/save` `/load` の `..` パスは既定で拒否、`DENNO_CHAT_ALLOW_PARENT_PATHS=1`
//!    で解除できる
//! 7. FIFO を `/load` `/save` しても固まらない (通常ファイル以外を拒否)
//! 8. stdout が先に閉じられた (`| head`) ときは EPIPE を診断にせず終了する
//! 9. stdout にはアシスタントのトークンだけ (プロンプトは stderr)

use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Clone, Debug)]
struct Req {
    method: String,
    path: String,
    body: String,
}

impl Req {
    fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or(serde_json::Value::Null)
    }
}

struct Mock {
    addr: SocketAddr,
    reqs: Arc<Mutex<Vec<Req>>>,
    stop: Arc<AtomicBool>,
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

impl Mock {
    fn start() -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let reqs = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let r = Arc::clone(&reqs);
        let s = Arc::clone(&stop);
        thread::spawn(move || {
            while !s.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        if let Ok(req) = read_request(&mut conn) {
                            r.lock().unwrap().push(req.clone());
                            let _ = respond(&mut conn, &req);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Mock { addr, reqs, stop }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn all_reqs(&self) -> usize {
        self.reqs.lock().unwrap().len()
    }

    fn paths(&self) -> Vec<String> {
        self.reqs
            .lock()
            .unwrap()
            .iter()
            .map(|r| format!("{} {}", r.method, r.path))
            .collect()
    }

    /// 会話 POST の本文 (JSON) を順に返す。
    fn chat_bodies(&self) -> Vec<serde_json::Value> {
        self.reqs
            .lock()
            .unwrap()
            .iter()
            .filter(|r| {
                r.method == "POST" && (r.path == "/v1/messages" || r.path == "/v1/chat/completions")
            })
            .map(|r| r.json())
            .collect()
    }

    /// 会話 POST の最後の user 発話を順に返す。
    fn user_texts(&self) -> Vec<String> {
        self.chat_bodies()
            .iter()
            .map(|b| {
                b["messages"]
                    .as_array()
                    .and_then(|m| m.iter().rev().find(|m| m["role"] == "user"))
                    .and_then(|m| m["content"].as_str())
                    .unwrap_or("")
                    .to_string()
            })
            .collect()
    }
}

fn read_request(conn: &mut TcpStream) -> std::io::Result<Req> {
    conn.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p + 4;
        }
        let n = conn.read_some(&mut tmp)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "eof before headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let method = first.next().unwrap_or("").to_string();
    let path = first.next().unwrap_or("").to_string();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    while buf.len() < header_end + content_length {
        let n = conn.read_some(&mut tmp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = String::from_utf8_lossy(&buf[header_end..]).to_string();
    Ok(Req { method, path, body })
}

/// `TcpStream::read` の小さなラッパ (use の並びを崩さないため)。
trait ReadSome {
    fn read_some(&mut self, buf: &mut [u8]) -> std::io::Result<usize>;
}

impl ReadSome for TcpStream {
    fn read_some(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        std::io::Read::read(self, buf)
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn respond(conn: &mut TcpStream, req: &Req) -> std::io::Result<()> {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => json_response(
            conn,
            r#"{"object":"list","data":[{"id":"mock-model","object":"model"}],"has_more":false}"#,
        ),
        ("GET", "/v1/steer") => json_response(conn, r#"{"epoch":1,"snapshots":[]}"#),
        ("POST", "/v1/messages") => sse(conn, &anthropic_sse(&req.body)),
        ("POST", "/v1/chat/completions") => sse(conn, &openai_sse(&req.body)),
        _ => {
            let body = format!(r#"{{"error":"no route {} {}"}}"#, req.method, req.path);
            let head = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            conn.write_all(head.as_bytes())?;
            conn.write_all(body.as_bytes())?;
            conn.flush()
        }
    }
}

fn json_response(conn: &mut TcpStream, body: &str) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    conn.write_all(head.as_bytes())?;
    conn.write_all(body.as_bytes())?;
    conn.flush()
}

fn sse(conn: &mut TcpStream, body: &str) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    conn.write_all(head.as_bytes())?;
    conn.write_all(body.as_bytes())?;
    conn.flush()
}

/// 最後の user 発話と user 数から決定的な応答テキストを作る。
fn expected_reply(body: &str) -> String {
    let v: serde_json::Value = serde_json::from_str(body).unwrap_or(serde_json::Value::Null);
    let msgs = v["messages"].as_array().cloned().unwrap_or_default();
    let users: Vec<&serde_json::Value> = msgs.iter().filter(|m| m["role"] == "user").collect();
    let last = users
        .last()
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    format!("echo:{}|turn:{}", last, users.len())
}

fn anthropic_sse(body: &str) -> String {
    let reply = expected_reply(body);
    let split = reply.find('|').unwrap_or(reply.len());
    let (a, b) = reply.split_at(split);
    let mut out = String::new();
    out.push_str("event: message_start\n");
    out.push_str(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"mock-model\",\"usage\":{\"input_tokens\":7,\"output_tokens\":0}}}\n\n",
    );
    for piece in [a, b] {
        if piece.is_empty() {
            continue;
        }
        out.push_str("event: content_block_delta\n");
        out.push_str(&format!(
            "data: {}\n\n",
            serde_json::json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": piece},
            })
        ));
    }
    out.push_str("event: message_delta\n");
    out.push_str(
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n",
    );
    out.push_str("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
    out
}

fn openai_sse(body: &str) -> String {
    let reply = expected_reply(body);
    let split = reply.find('|').unwrap_or(reply.len());
    let (a, b) = reply.split_at(split);
    let chunk = |text: &str, finish: serde_json::Value| {
        format!(
            "data: {}\n\n",
            serde_json::json!({
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "mock-model",
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}],
            })
        )
    };
    let mut out = String::new();
    for piece in [a, b] {
        if !piece.is_empty() {
            out.push_str(&chunk(piece, serde_json::Value::Null));
        }
    }
    out.push_str(&chunk("", serde_json::json!("stop")));
    out.push_str(
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":4}}\n\n",
    );
    out.push_str("data: [DONE]\n\n");
    out
}

struct Run<'a> {
    args: Vec<&'a str>,
    envs: Vec<(&'a str, &'a str)>,
    cwd: Option<&'a Path>,
}

impl<'a> Run<'a> {
    fn new() -> Run<'a> {
        Run {
            args: Vec::new(),
            envs: Vec::new(),
            cwd: None,
        }
    }

    fn arg(mut self, a: &'a str) -> Run<'a> {
        self.args.push(a);
        self
    }

    fn env(mut self, k: &'a str, v: &'a str) -> Run<'a> {
        self.envs.push((k, v));
        self
    }

    fn cwd(mut self, d: &'a Path) -> Run<'a> {
        self.cwd = Some(d);
        self
    }

    fn run(self, mock: &Mock, script: &[u8]) -> Output {
        let bin = env!("CARGO_BIN_EXE_denno");
        let mut cmd = Command::new("timeout");
        cmd.arg("30")
            .arg(bin)
            .arg("chat")
            .arg("--url")
            .arg(mock.url())
            .arg("--timeout")
            .arg("10");
        for a in &self.args {
            cmd.arg(a);
        }
        for (k, v) in &self.envs {
            cmd.env(k, v);
        }
        if let Some(d) = self.cwd {
            cmd.current_dir(d);
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn denno chat");
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(script)
            .expect("write stdin script");
        child.wait_with_output().expect("wait denno chat")
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("denno-chat-2811-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn empty_stdin_exits_zero_without_any_http() {
    // --model を渡さない: 旧実装は起動時に GET /v1/models を出していた。
    let mock = Mock::start();
    let out = Run::new().run(&mock, b"");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(stdout(&out).is_empty(), "stdout {}", stdout(&out));
    assert_eq!(mock.all_reqs(), 0, "requests {:?}", mock.paths());
    assert!(!se.contains("error:"), "stderr {se}");
    // プロンプトは 1 回だけ (EOF を読んで抜ける)。
    assert_eq!(se.matches("you> ").count(), 1, "stderr {se}");
}

#[test]
fn immediate_eof_keeps_the_last_unterminated_line() {
    let mock = Mock::start();
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .run(&mock, b"alpha");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert_eq!(mock.user_texts(), vec!["alpha".to_string()]);
    assert_eq!(stdout(&out), "echo:alpha|turn:1\n");
}

#[test]
fn multi_line_input_is_one_turn_per_line() {
    let mock = Mock::start();
    let script = b"first line\nsecond line\nthird\n";
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .run(&mock, script);
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert_eq!(
        mock.user_texts(),
        vec![
            "first line".to_string(),
            "second line".to_string(),
            "third".to_string()
        ]
    );
    assert_eq!(
        stdout(&out),
        "echo:first line|turn:1\necho:second line|turn:2\necho:third|turn:3\n"
    );
}

#[test]
fn cjk_emoji_and_zwj_prompt_roundtrip_unchanged() {
    let mock = Mock::start();
    let prompt = "日本語のプロンプト 🙂 家族👨\u{200d}👩\u{200d}👧\u{200d}👦 終わり";
    let script = format!("{prompt}\n/exit\n");
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .run(&mock, script.as_bytes());
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert_eq!(mock.user_texts(), vec![prompt.to_string()]);
    let so = std::str::from_utf8(&out.stdout).expect("stdout must stay valid UTF-8");
    assert_eq!(so, format!("echo:{prompt}|turn:1\n"));
}

#[test]
fn invalid_utf8_lines_are_skipped_without_loop_or_abort() {
    let mock = Mock::start();
    // 2 行目の不正バイト、3 行目は 2 バイト文字の途中で切れた行。
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .run(&mock, b"ok\n\xff\xfe\n\xc3\nok2\n");
    let se = stderr(&out);
    assert!(out.status.success(), "invalid UTF-8 must not abort: {se}");
    assert_eq!(
        se.matches("invalid UTF-8").count(),
        2,
        "one diagnostic per bad line: {se}"
    );
    assert_eq!(mock.user_texts(), vec!["ok".to_string(), "ok2".to_string()]);
    for body in mock.chat_bodies() {
        // 不正バイトは lossy 変換もされずに捨てられる (本文に化けない)。
        let raw = body.to_string();
        assert!(!raw.contains('\u{fffd}'), "replacement char leaked: {raw}");
        for m in body["messages"].as_array().unwrap() {
            let c = m["content"].as_str().unwrap_or("");
            assert!(
                c == "ok" || c == "ok2" || c.starts_with("echo:ok|turn:1"),
                "bad content leaked: {c:?}"
            );
        }
    }
}

#[test]
fn invalid_utf8_at_eof_without_newline_terminates() {
    let mock = Mock::start();
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .run(&mock, b"\xff\xfe\xfd");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert_eq!(se.matches("invalid UTF-8").count(), 1, "stderr {se}");
    assert_eq!(mock.all_reqs(), 0, "requests {:?}", mock.paths());
}

#[test]
fn overlong_line_is_dropped_and_next_line_still_runs() {
    let mock = Mock::start();
    let long = vec![b'a'; 4096];
    let mut script = long;
    script.push(b'\n');
    script.extend_from_slice(b"short\n");
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .env("DENNO_CHAT_MAX_LINE_BYTES", "1024")
        .run(&mock, &script);
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("longer than 1024 bytes"), "no diagnostic: {se}");
    assert_eq!(mock.user_texts(), vec!["short".to_string()]);
    assert_eq!(stdout(&out), "echo:short|turn:1\n");

    // 改行で終わらない上限超えの入力でも EOF まで読み捨てて終わる。
    let mock2 = Mock::start();
    let out2 = Run::new()
        .arg("--model")
        .arg("mock-model")
        .env("DENNO_CHAT_MAX_LINE_BYTES", "16")
        .run(&mock2, &vec![b'b'; 1024]);
    assert!(out2.status.success(), "stderr {}", stderr(&out2));
    assert_eq!(mock2.all_reqs(), 0, "requests {:?}", mock2.paths());
}

#[test]
fn slash_command_edges_never_send_http() {
    let mock = Mock::start();
    let out = Run::new().run(
        &mock,
        b"/bogus\n/SAVE x\n/\n/save   \n/load\t\n/help extra\n/stats now\n/exit now\n",
    );
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    for cmd in ["/bogus", "/SAVE", "/"] {
        assert!(
            se.contains(&format!("unknown command \"{cmd}\"")),
            "{cmd} missing: {se}"
        );
    }
    assert!(se.contains("usage: /save <file.json>"), "stderr {se}");
    assert!(se.contains("usage: /load <file.json>"), "stderr {se}");
    assert!(se.contains("slash commands:"), "/help extra: {se}");
    assert!(se.contains("no stats yet"), "stderr {se}");
    assert!(stdout(&out).is_empty(), "stdout {}", stdout(&out));
    assert_eq!(mock.all_reqs(), 0, "requests {:?}", mock.paths());
}

#[test]
fn slash_paths_tolerate_surrounding_whitespace() {
    let dir = temp_dir("ws");
    let conv = dir.join("conv.json");
    let mock = Mock::start();
    let script = format!(
        "hi\n/save   {}   \n/reset\n/load\t{}\t\n/exit\n",
        conv.display(),
        conv.display()
    );
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .run(&mock, script.as_bytes());
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("saved 2 messages"), "stderr {se}");
    assert!(se.contains("loaded 2 messages"), "stderr {se}");
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&conv).unwrap()).unwrap();
    assert_eq!(saved["messages"].as_array().unwrap().len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parent_dir_paths_are_refused_unless_env_allows() {
    let root = temp_dir("trav");
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let escape = root.join("escape2811.json");

    let mock = Mock::start();
    let out = Run::new().arg("--model").arg("mock-model").cwd(&work).run(
        &mock,
        b"/save ../escape2811.json\n/load ../../etc/passwd\n/save ok.json\n/exit\n",
    );
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert_eq!(
        se.matches("refusing path with '..'").count(),
        2,
        "both commands must refuse: {se}"
    );
    assert!(!escape.exists(), "traversal save must not write");
    assert!(work.join("ok.json").exists(), "plain save must work: {se}");
    assert_eq!(mock.all_reqs(), 0, "requests {:?}", mock.paths());

    // env を立てれば従来どおり親ディレクトリへ書ける。
    let mock2 = Mock::start();
    let out2 = Run::new()
        .arg("--model")
        .arg("mock-model")
        .env("DENNO_CHAT_ALLOW_PARENT_PATHS", "1")
        .cwd(&work)
        .run(&mock2, b"/save ../escape2811.json\n/exit\n");
    let se2 = stderr(&out2);
    assert!(out2.status.success(), "stderr {se2}");
    assert!(se2.contains("saved 0 messages"), "stderr {se2}");
    assert!(escape.exists(), "opt-in must write: {se2}");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn fifo_load_and_save_do_not_block() {
    let dir = temp_dir("fifo");
    let fifo = dir.join("conv.fifo");
    let st = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("run mkfifo");
    if !st.success() {
        eprintln!("mkfifo unavailable, skipping");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let mock = Mock::start();
    let script = format!(
        "/load {}\n/save {}\n/exit\n",
        fifo.display(),
        fifo.display()
    );
    let out = Run::new()
        .arg("--model")
        .arg("mock-model")
        .run(&mock, script.as_bytes());
    let se = stderr(&out);
    // timeout 30 が効いていれば「固まらない」の証明になる。
    assert!(out.status.success(), "REPL must not hang on FIFO: {se}");
    assert_eq!(
        se.matches("not a regular file").count(),
        2,
        "both must refuse: {se}"
    );
    assert!(fifo.exists(), "fifo must survive /save");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn broken_stdout_pipe_ends_session_without_diagnostics() {
    let mock = Mock::start();
    let bin = env!("CARGO_BIN_EXE_denno");
    let mut script = String::new();
    for i in 0..200 {
        script.push_str(&format!("turn{i}\n"));
    }
    script.push_str("/exit\n");
    let mut child = Command::new("bash")
        .arg("-c")
        .arg(format!(
            "set -o pipefail; timeout 30 '{}' chat --url '{}' --model mock-model | head -c 1",
            bin,
            mock.url()
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn pipeline");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write script");
    let out = child.wait_with_output().expect("wait pipeline");
    let se = stderr(&out);
    assert!(out.status.success(), "EPIPE must not fail: {se}");
    assert_eq!(out.stdout.len(), 1, "head -c 1 output: {:?}", out.stdout);
    assert!(!se.contains("Broken pipe"), "EPIPE leaked: {se}");
    assert!(!se.contains("error:"), "diagnostics on EPIPE: {se}");
}
