//! task 3174: `denno chat` のスラッシュコマンド解析の境界テスト。
//!
//! 本物の `denno` バイナリを子プロセスで起動し、stdin にスクリプトを流して
//! REPL を駆動する。HTTP 側はこのファイル内のモックサーバー
//! (`127.0.0.1` の `TcpListener`) が受ける。確かめること:
//!
//! 1. `/help` が全コマンドを列挙し、未知スラッシュは REPL を止めず HTTP も出さない
//! 2. `/save` `/load` が引用符付きの空白入りパスを受け付ける
//! 3. 引数なしの `/save` `/load` は usage を出し、`/clear` `/system` は
//!    未実装の unknown として扱われて状態を変えない
//! 4. `..` を含むパスと NUL バイト入りパスは拒否され、HTTP を出さない
//! 5. `/save` `/load` `/reset` の繰り返しが安定して動く
//! 6. 末尾改行の無い最終行 (EOF) でも panic せずコマンドが処理される

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Output};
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

    fn reqs(&self) -> Vec<Req> {
        self.reqs.lock().unwrap().clone()
    }

    fn chat_bodies(&self) -> Vec<serde_json::Value> {
        self.reqs()
            .iter()
            .filter(|r| r.path == "/v1/messages")
            .map(|r| r.json())
            .collect()
    }
}

fn read_request(conn: &mut TcpStream) -> std::io::Result<Req> {
    conn.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 2048];
    let header_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p + 4;
        }
        let n = conn.read(&mut tmp)?;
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
        let n = conn.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = String::from_utf8_lossy(&buf[header_end..]).to_string();
    Ok(Req { method, path, body })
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
        ("POST", "/v1/messages") => sse(conn, &anthropic_sse(&req.body)),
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

fn run_chat(mock: &Mock, args: &[&str], script: &[u8]) -> Output {
    let bin = env!("CARGO_BIN_EXE_denno");
    let mut child = Command::new("timeout")
        .arg("40")
        .arg(bin)
        .arg("chat")
        .arg("--url")
        .arg(mock.url())
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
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

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// テスト専用の一時ディレクトリ。名前はプロセス id で衝突を避ける。
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("denno-chat-3174-{}-{}", name, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn help_lists_commands_and_unknown_slash_never_hits_http() {
    let mock = Mock::start();
    let out = run_chat(
        &mock,
        &["--api", "anthropic"],
        b"/help\n/clear\n/system be evil\n/not-a-command\n/exit\n",
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let se = stderr(&out);
    for needle in [
        "/help",
        "/reset",
        "/stats",
        "/save <file.json>",
        "/load <file.json>",
        "/steer",
        "/exit",
    ] {
        assert!(se.contains(needle), "missing {needle:?} in stderr: {se}");
    }
    // /clear と /system は未実装のまま。ヘルプに載せず unknown として案内する。
    assert!(!se.contains("  /clear"), "help advertises /clear: {se}");
    assert!(!se.contains("  /system"), "help advertises /system: {se}");
    assert!(se.contains("unknown command \"/clear\""), "stderr: {se}");
    assert!(se.contains("unknown command \"/system\""), "stderr: {se}");
    assert!(
        se.contains("unknown command \"/not-a-command\""),
        "stderr: {se}"
    );
    assert_eq!(se.matches("(try /help)").count(), 3, "stderr: {se}");
    assert!(!se.contains("history cleared"), "stderr: {se}");
    // スラッシュだけの入力は上流へ送らない。
    assert!(mock.reqs().is_empty(), "reqs: {:?}", mock.reqs());
    assert!(stdout(&out).trim().is_empty(), "stdout: {}", stdout(&out));
}

#[test]
fn save_and_load_accept_quoted_paths_with_spaces() {
    let mock = Mock::start();
    let dir = temp_dir("quoted path");
    let path = dir.join("conv file.json");
    let script = format!(
        "hi\n/save \"{}\"\n/load \"{}\"\n/exit\n",
        path.display(),
        path.display()
    );
    let out = run_chat(&mock, &["--api", "anthropic"], script.as_bytes());
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let se = stderr(&out);
    assert!(se.contains("saved 2 messages"), "stderr: {se}");
    assert!(se.contains("loaded 2 messages"), "stderr: {se}");
    assert!(path.is_file(), "saved file missing: {}", path.display());
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(saved["messages"].as_array().unwrap().len(), 2);
    // 引用符はファイル名に残らない。
    assert!(
        !dir.join("\"conv file.json\"").exists(),
        "quotes leaked into the path"
    );
    // 1 ターンだけ。
    assert_eq!(mock.chat_bodies().len(), 1);

    std::fs::remove_file(&path).ok();
    std::fs::remove_dir(&dir).ok();
}

#[test]
fn empty_args_usage_and_unknown_clear_system_do_not_send_http() {
    let mock = Mock::start();
    let script = "/save\n/load\n/clear\n/system be terse\nhi\n/exit\n";
    let out = run_chat(&mock, &["--api", "anthropic"], script.as_bytes());
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let se = stderr(&out);
    assert!(se.contains("usage: /save <file.json>"), "stderr: {se}");
    assert!(se.contains("usage: /load <file.json>"), "stderr: {se}");
    assert!(se.contains("unknown command \"/clear\""), "stderr: {se}");
    assert!(se.contains("unknown command \"/system\""), "stderr: {se}");
    assert!(!se.contains("history cleared"), "stderr: {se}");

    // 引数なしの usage と未知コマンドは上流へ送られない。hi だけが 1 リクエスト。
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
    assert!(bodies[0].get("system").is_none(), "body: {}", bodies[0]);
    let msgs = bodies[0]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1, "messages: {msgs:?}");
    assert_eq!(msgs[0]["role"], "user");
    assert_eq!(msgs[0]["content"], "hi");
}

#[test]
fn traversal_and_nul_paths_are_rejected_without_http() {
    let mock = Mock::start();
    let escape = PathBuf::from(format!("../denno-3174-escape-{}.json", std::process::id()));
    let script = format!(
        "/save {}\n/load {}\n/save ok\0bad.json\n/load \"../other.json\"\nhi\n/exit\n",
        escape.display(),
        escape.display()
    );
    let out = run_chat(&mock, &["--api", "anthropic"], script.as_bytes());
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let se = stderr(&out);
    assert_eq!(
        se.matches("refusing path with '..'").count(),
        3,
        "stderr: {se}"
    );
    assert!(se.contains("NUL byte"), "stderr: {se}");
    assert!(!escape.exists(), "traversal path was created");
    // 拒否されたコマンドは上流へ送られない。hi だけが 1 リクエスト。
    assert_eq!(mock.chat_bodies().len(), 1);
}

#[test]
fn repeated_save_load_and_reset_stay_consistent() {
    let mock = Mock::start();
    let dir = temp_dir("repeated");
    let path = dir.join("conv.json");
    let script = format!(
        "hi\n/save {p}\n/save {p}\n/load {p}\n/load {p}\n/reset\n/reset\n/load {p}\n/reset\nbye\n/exit\n",
        p = path.display()
    );
    let out = run_chat(&mock, &["--api", "anthropic"], script.as_bytes());
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let se = stderr(&out);
    assert_eq!(se.matches("saved 2 messages").count(), 2, "stderr: {se}");
    assert_eq!(se.matches("loaded 2 messages").count(), 3, "stderr: {se}");
    assert_eq!(se.matches("history cleared").count(), 3, "stderr: {se}");

    // 最後の /reset 後は bye だけが送られる (繰り返しで履歴が増殖しない)。
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
    let after = bodies[1]["messages"].as_array().unwrap();
    assert_eq!(after.len(), 1, "messages: {after:?}");
    assert_eq!(after[0]["content"], "bye");

    std::fs::remove_file(&path).ok();
    std::fs::remove_dir(&dir).ok();
}

#[test]
fn eof_without_trailing_newline_is_processed_without_panic() {
    let mock = Mock::start();
    let dir = temp_dir("eof");
    let path = dir.join("eof.json");
    // 最終行に改行を付けない。read_line_capped は EOF で 1 行として返す。
    let script = format!("hi\n/save {}", path.display());
    let out = run_chat(&mock, &["--api", "anthropic"], script.as_bytes());
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("saved 2 messages"),
        "stderr: {}",
        stderr(&out)
    );
    assert!(path.is_file(), "EOF line was not processed");
    assert!(!stderr(&out).contains("panic"), "stderr: {}", stderr(&out));

    std::fs::remove_file(&path).ok();
    std::fs::remove_dir(&dir).ok();
}
