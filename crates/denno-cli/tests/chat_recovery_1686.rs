//! task 1686: `denno chat` のエラー復帰 (HTTP 401/429/500/503、途中で切れた
//! SSE、壊れた `/load`) と入力境界 (末尾改行なし・CRLF) の監査テスト。
//!
//! 本物の `denno` バイナリを子プロセスで起動し、stdin にスクリプトを流す。
//! HTTP はこのファイル内のモック (`std::net::TcpListener`) が受ける。どの
//! リクエストにも決定的な応答を返すので、同じ入力なら同じ結果になる。
//!
//! 確かめること:
//!
//! 1. 401/429/500/503 は stderr に 1 行出して REPL を続け、失敗ターンは履歴に残らない
//! 2. 429/503 の `Retry-After` はエラー行に添える
//! 3. エラー本文は 200 文字で切る (プロキシの HTML を丸ごと出さない)
//! 4. 終端イベントの無い SSE は成功にしない (部分 text は stdout、履歴と統計は不変)
//! 5. SSE の `error` イベントも 1 ターンの失敗として扱い、次のターンは通る
//! 6. 壊れた `/load` は既存の履歴を消さない
//! 7. `/save` の失敗は REPL を止めず、一時ファイルを残さない
//! 8. 末尾改行なしの最終行、CRLF の入力も 1 ターンとして送る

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

/// モックが返す 1 応答。
#[derive(Clone, Debug)]
struct Reply {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// `None` なら Content-Length を付けず close で終端する (SSE 用)。
    content_length: Option<usize>,
}

impl Reply {
    fn json(code: u16, reason: &'static str, body: &str) -> Reply {
        Reply {
            status: code,
            reason,
            content_type: "application/json",
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
            content_length: Some(body.len()),
        }
    }

    fn sse(body: &str) -> Reply {
        Reply {
            status: 200,
            reason: "OK",
            content_type: "text/event-stream",
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
            content_length: None,
        }
    }

    /// Content-Length を実際より大きく宣言して途中で切れた応答にする。
    fn sse_declaring(body: &str, declared: usize) -> Reply {
        Reply {
            content_length: Some(declared),
            ..Reply::sse(body)
        }
    }

    fn with_header(mut self, name: &str, value: &str) -> Reply {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }
}

type Handler = Arc<dyn Fn(&Req, usize) -> Reply + Send + Sync>;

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
    fn start(handler: Handler) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let reqs = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let r = Arc::clone(&reqs);
        let s = Arc::clone(&stop);
        thread::spawn(move || {
            let mut idx = 0usize;
            while !s.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        if let Ok(req) = read_request(&mut conn) {
                            r.lock().unwrap().push(req.clone());
                            let reply = handler(&req, idx);
                            idx += 1;
                            let _ = write_reply(&mut conn, &reply);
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
            .filter(|r| {
                r.method == "POST"
                    && (r.path == "/v1/messages" || r.path == "/v1/chat/completions")
            })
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

fn write_reply(conn: &mut TcpStream, reply: &Reply) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nConnection: close\r\n",
        reply.status, reply.reason, reply.content_type
    );
    if let Some(n) = reply.content_length {
        head.push_str(&format!("Content-Length: {n}\r\n"));
    }
    for (k, v) in &reply.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    conn.write_all(head.as_bytes())?;
    conn.write_all(&reply.body)?;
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
    let mut out = String::new();
    for piece in [a, b] {
        if piece.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "data: {}\n\n",
            serde_json::json!({
                "id": "c1",
                "object": "chat.completion.chunk",
                "model": "mock-model",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}],
            })
        ));
    }
    out.push_str(&format!(
        "data: {}\n\n",
        serde_json::json!({
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4},
        })
    ));
    out.push_str("data: [DONE]\n\n");
    out
}

fn run_chat(mock: &Mock, api: &str, script: &str) -> Output {
    let bin = env!("CARGO_BIN_EXE_denno");
    let mut child = Command::new("timeout")
        .arg("40")
        .arg(bin)
        .arg("chat")
        .arg("--url")
        .arg(mock.url())
        .arg("--api")
        .arg(api)
        .arg("--model")
        .arg("mock-model")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn denno chat");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write stdin script");
    child.wait_with_output().expect("wait denno chat")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("denno-chat-1686-{}-{}", name, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn http_status_errors_recover_and_keep_history_clean() {
    for (code, reason) in [
        (401u16, "Unauthorized"),
        (429, "Too Many Requests"),
        (500, "Internal Server Error"),
        (503, "Service Unavailable"),
    ] {
        let body = format!("{{\"error\":{{\"code\":{code},\"message\":\"upstream {reason}\"}}}}");
        let b = body.clone();
        let mock = Mock::start(Arc::new(move |req: &Req, idx: usize| {
            if idx == 0 {
                let mut r = Reply::json(code, reason, &b);
                if code == 429 || code == 503 {
                    r = r.with_header("Retry-After", "2");
                }
                r
            } else {
                Reply::sse(&anthropic_sse(&req.body))
            }
        }));
        let out = run_chat(&mock, "anthropic", "first\nsecond\n/exit\n");
        let se = stderr(&out);
        assert!(out.status.success(), "code {code}: stderr {se}");
        assert!(
            se.contains(&format!("HTTP {code}")),
            "code {code}: stderr {se}"
        );
        assert!(
            se.contains(&format!("upstream {reason}")),
            "code {code}: stderr {se}"
        );
        if code == 429 || code == 503 {
            assert!(
                se.contains("retry after 2"),
                "code {code}: Retry-After missing: {se}"
            );
        } else {
            assert!(
                !se.contains("retry after"),
                "code {code}: unexpected retry hint: {se}"
            );
        }
        // 失敗ターンは履歴に積まれないので、2 ターン目は user 1 件だけ。
        assert!(
            stdout(&out).contains("echo:second|turn:1"),
            "code {code}: stdout {}",
            stdout(&out)
        );
        let bodies = mock.chat_bodies();
        assert_eq!(bodies.len(), 2, "code {code}: bodies {bodies:?}");
        let msgs = bodies[1]["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 1, "code {code}: messages {msgs:?}");
        assert_eq!(msgs[0]["content"], "second");
    }
}

#[test]
fn long_error_body_is_truncated_in_stderr() {
    let long = format!("{}TAILMARKER", "x".repeat(5000));
    let mock = Mock::start(Arc::new(move |req: &Req, idx: usize| {
        if idx == 0 {
            Reply::json(500, "Internal Server Error", &long)
        } else {
            Reply::sse(&anthropic_sse(&req.body))
        }
    }));
    let out = run_chat(&mock, "anthropic", "one\ntwo\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("HTTP 500"), "stderr {se}");
    assert!(se.contains("..."), "expected truncation marker: {se}");
    assert!(!se.contains("TAILMARKER"), "body not truncated: {se}");
    assert!(se.len() < 2000, "stderr too long: {} bytes", se.len());
    assert!(
        stdout(&out).contains("echo:two|turn:1"),
        "stdout {}",
        stdout(&out)
    );
}

#[test]
fn truncated_anthropic_stream_is_error_and_not_committed() {
    let mock = Mock::start(Arc::new(|req: &Req, idx: usize| {
        if idx == 0 {
            // message_start + 1 delta の後、message_stop 無しで close。
            let mut s = String::new();
            s.push_str("event: message_start\n");
            s.push_str(
                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"usage\":{\"input_tokens\":3}}}\n\n",
            );
            s.push_str("event: content_block_delta\n");
            s.push_str("data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n");
            Reply::sse(&s)
        } else {
            Reply::sse(&anthropic_sse(&req.body))
        }
    }));
    let out = run_chat(&mock, "anthropic", "one\n/stats\ntwo\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("stream truncated"), "stderr {se}");
    assert!(se.contains("message_stop"), "stderr {se}");
    // 途中までの text は既に stdout へ出ている (逐次出力は変えない)。
    assert!(stdout(&out).contains("half"), "stdout {}", stdout(&out));
    // 統計も履歴も確定していない。
    assert!(se.contains("no stats yet"), "stderr {se}");
    assert!(
        stdout(&out).contains("echo:two|turn:1"),
        "stdout {}",
        stdout(&out)
    );
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    let msgs = bodies[1]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1, "messages {msgs:?}");
    assert_eq!(msgs[0]["content"], "two");
}

#[test]
fn truncated_openai_stream_is_error_even_with_finish_reason() {
    let mock = Mock::start(Arc::new(|req: &Req, idx: usize| {
        if idx == 0 {
            // finish_reason は来たが [DONE] が無い → 途中終端として扱う。
            let mut s = String::new();
            s.push_str("data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"half\"},\"finish_reason\":null}]}\n\n");
            s.push_str("data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
            Reply::sse(&s)
        } else {
            Reply::sse(&openai_sse(&req.body))
        }
    }));
    let out = run_chat(&mock, "openai", "one\ntwo\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("stream truncated"), "stderr {se}");
    assert!(se.contains("[DONE]"), "stderr {se}");
    assert!(stdout(&out).contains("half"), "stdout {}", stdout(&out));
    assert!(
        stdout(&out).contains("echo:two|turn:1"),
        "stdout {}",
        stdout(&out)
    );
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    assert_eq!(bodies[1]["messages"].as_array().unwrap().len(), 1);
}

#[test]
fn content_length_short_body_never_commits_turn() {
    let mock = Mock::start(Arc::new(|req: &Req, idx: usize| {
        if idx == 0 {
            // 宣言 4096、実体は 1 delta だけ。
            let mut s = String::new();
            s.push_str("event: content_block_delta\n");
            s.push_str("data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n");
            Reply::sse_declaring(&s, 4096)
        } else {
            Reply::sse(&anthropic_sse(&req.body))
        }
    }));
    let out = run_chat(&mock, "anthropic", "one\ntwo\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    // ureq の limited reader は宣言長に満たない EOF を read エラーにする
    // ("response body closed before all bytes were read")。こちらはそれを
    // "read SSE stream" の文脈付きで 1 ターンの失敗として扱う。
    assert!(se.contains("error:"), "stderr {se}");
    assert!(se.contains("read SSE stream"), "stderr {se}");
    assert!(stdout(&out).contains("half"), "stdout {}", stdout(&out));
    assert!(
        stdout(&out).contains("echo:two|turn:1"),
        "stdout {}",
        stdout(&out)
    );
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    assert_eq!(bodies[1]["messages"].as_array().unwrap().len(), 1);
}

#[test]
fn sse_error_event_is_reported_and_repl_continues() {
    let mock = Mock::start(Arc::new(|req: &Req, idx: usize| {
        if idx == 0 {
            let mut s = String::new();
            s.push_str("event: message_start\n");
            s.push_str("data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n");
            s.push_str("event: error\n");
            s.push_str("data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"overloaded\"}}\n\n");
            Reply::sse(&s)
        } else {
            Reply::sse(&anthropic_sse(&req.body))
        }
    }));
    let out = run_chat(&mock, "anthropic", "one\ntwo\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("server SSE error"), "stderr {se}");
    assert!(se.contains("overloaded"), "stderr {se}");
    assert!(
        stdout(&out).contains("echo:two|turn:1"),
        "stdout {}",
        stdout(&out)
    );
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    assert_eq!(bodies[1]["messages"].as_array().unwrap().len(), 1);
}

#[test]
fn steer_http_error_is_non_fatal() {
    let mock = Mock::start(Arc::new(|req: &Req, idx: usize| {
        if req.path == "/v1/steer" {
            Reply::json(503, "Service Unavailable", "{\"error\":\"steer busy\"}")
        } else if idx == 0 {
            Reply::sse(&anthropic_sse(&req.body))
        } else {
            Reply::sse(&anthropic_sse(&req.body))
        }
    }));
    let out = run_chat(&mock, "anthropic", "/steer\nhi\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("steer unavailable"), "stderr {se}");
    assert!(se.contains("HTTP 503"), "stderr {se}");
    assert!(
        stdout(&out).contains("echo:hi|turn:1"),
        "stdout {}",
        stdout(&out)
    );
}

#[test]
fn corrupted_load_files_keep_existing_history() {
    let dir = temp_dir("corrupt");
    let broken = dir.join("broken.json");
    std::fs::write(&broken, "{ this is not json").unwrap();
    let wrong_type = dir.join("wrong-type.json");
    std::fs::write(&wrong_type, "{\"messages\": 42}").unwrap();
    let truncated = dir.join("truncated.json");
    std::fs::write(
        &truncated,
        "{\"version\":1,\"messages\":[{\"role\":\"user\",\"content\":\"cut",
    )
    .unwrap();
    let bad_utf8 = dir.join("bad-utf8.json");
    std::fs::write(&bad_utf8, b"{\"messages\":[{\"role\":\"user\",\"content\":\"\xff\xfe\"}]}")
        .unwrap();
    let bad_role = dir.join("bad-role.json");
    std::fs::write(
        &bad_role,
        "{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
    )
    .unwrap();
    let no_messages = dir.join("no-messages.json");
    std::fs::write(&no_messages, "{\"note\":\"not a conversation\"}").unwrap();

    let script = format!(
        "alpha\n/load {}\n/load {}\n/load {}\n/load {}\n/load {}\n/load {}\nbeta\n/exit\n",
        broken.display(),
        wrong_type.display(),
        truncated.display(),
        bad_utf8.display(),
        bad_role.display(),
        no_messages.display()
    );
    let mock = Mock::start(Arc::new(|req: &Req, _idx: usize| {
        Reply::sse(&anthropic_sse(&req.body))
    }));
    let out = run_chat(&mock, "anthropic", &script);
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(
        se.matches("error:").count() >= 6,
        "expected 6 load errors, stderr {se}"
    );
    for name in [
        "broken.json",
        "wrong-type.json",
        "truncated.json",
        "bad-utf8.json",
        "bad-role.json",
        "no-messages.json",
    ] {
        assert!(se.contains(name), "{name} missing from stderr {se}");
    }
    // どの失敗でも alpha のターンは残り、beta は 2 ターン目として送られる。
    assert!(
        stdout(&out).contains("echo:beta|turn:2"),
        "stdout {}",
        stdout(&out)
    );
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    let msgs = bodies[1]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 3, "messages {msgs:?}");
    assert_eq!(msgs[0]["content"], "alpha");
    assert_eq!(msgs[2]["content"], "beta");

    for p in [
        broken,
        wrong_type,
        truncated,
        bad_utf8,
        bad_role,
        no_messages,
    ] {
        std::fs::remove_file(&p).ok();
    }
    std::fs::remove_dir(&dir).ok();
}

#[test]
fn save_failure_is_reported_and_leaves_no_temp_file() {
    let dir = temp_dir("savefail");
    let missing_parent = dir.join("no-such-dir").join("conv.json");
    let script = format!("/save {}\nhi\n/exit\n", missing_parent.display());
    let mock = Mock::start(Arc::new(|req: &Req, _idx: usize| {
        Reply::sse(&anthropic_sse(&req.body))
    }));
    let out = run_chat(&mock, "anthropic", &script);
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("error:"), "stderr {se}");
    assert!(
        stdout(&out).contains("echo:hi|turn:1"),
        "stdout {}",
        stdout(&out)
    );
    assert!(!missing_parent.exists(), "target must not exist");
    // ディレクトリには一時ファイルも残っていない。
    let leftovers: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert!(
        leftovers.iter().all(|n| !n.contains(".tmp-")),
        "leftover temp files: {leftovers:?}"
    );
    std::fs::remove_dir(&dir).ok();
}

#[test]
fn save_replaces_existing_file_atomically() {
    let dir = temp_dir("saveok");
    let path = dir.join("conv.json");
    std::fs::write(&path, "stale").unwrap();
    let script = format!("hi\n/save {}\n/exit\n", path.display());
    let mock = Mock::start(Arc::new(|req: &Req, _idx: usize| {
        Reply::sse(&anthropic_sse(&req.body))
    }));
    let out = run_chat(&mock, "anthropic", &script);
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("saved 2 messages"), "stderr {se}");
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(saved["messages"].as_array().unwrap().len(), 2);
    assert_eq!(saved["messages"][0]["content"], "hi");
    let leftovers: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(leftovers, vec!["conv.json".to_string()], "dir: {leftovers:?}");
    std::fs::remove_file(&path).ok();
    std::fs::remove_dir(&dir).ok();
}

#[test]
fn eof_without_trailing_newline_still_sends_last_turn() {
    let mock = Mock::start(Arc::new(|req: &Req, _idx: usize| {
        Reply::sse(&anthropic_sse(&req.body))
    }));
    let out = run_chat(&mock, "anthropic", "hello");
    assert!(out.status.success(), "stderr {}", stderr(&out));
    assert!(
        stdout(&out).contains("echo:hello|turn:1"),
        "stdout {}",
        stdout(&out)
    );
    assert_eq!(mock.chat_bodies().len(), 1);
}

#[test]
fn crlf_script_is_split_into_trimmed_turns() {
    let mock = Mock::start(Arc::new(|req: &Req, _idx: usize| {
        Reply::sse(&anthropic_sse(&req.body))
    }));
    let out = run_chat(&mock, "anthropic", "alpha\r\n  \r\nbeta\r\n/exit\r\n");
    assert!(out.status.success(), "stderr {}", stderr(&out));
    assert!(
        stdout(&out).contains("echo:beta|turn:2"),
        "stdout {}",
        stdout(&out)
    );
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    let first = bodies[0]["messages"].as_array().unwrap();
    assert_eq!(first[0]["content"], "alpha");
    let second = bodies[1]["messages"].as_array().unwrap();
    assert_eq!(second[2]["content"], "beta");
    // CR が本文に残っていない。
    assert!(!bodies[1].to_string().contains("\\r"));
}
