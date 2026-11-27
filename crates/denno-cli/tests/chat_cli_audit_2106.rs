//! task 2106: `denno chat` のスラッシュコマンド境界・壊れた `/load`・書けない
//! `/save` 先・空/空白だけの入力・非 TTY (パイプ) 入力の監査テスト。
//!
//! 本物の `denno` バイナリを子プロセスで起動し、stdin にスクリプトを流す。
//! HTTP はこのファイル内のモック (`std::net::TcpListener`) が受け、最後の user
//! 発話と user 数から決定的な応答を返す。
//!
//! 確かめること:
//!
//! 1. 壊れた / 途中で切れた / 型違いのセッションファイルはエラー表示だけで
//!    REPL を止めず、既存の履歴を消さない (ディレクトリや存在しないパスも同じ)
//! 2. `/save` の失敗 (親ディレクトリ無し・読み取り専用ディレクトリ・保存先が
//!    ディレクトリ・`.` や `/` のような不正パス) は一時ファイルを残さず、
//!    既存の保存先を壊さない
//! 3. 未知・大文字・引数過多のスラッシュコマンドは 1 行の診断で継続する
//! 4. 空行・空白だけの行は上流へ送らない (全角空白・CR も含む)
//! 5. 非 TTY のパイプ入力: 空 stdin / `/exit` のみ / 末尾改行なし / 不正 UTF-8
//!    バイト / 長大な 1 行
//! 6. stdout にはアシスタントのトークンだけ、プロンプトは stderr

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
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

#[derive(Clone, Debug)]
struct Reply {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
}

impl Reply {
    fn sse(body: &str) -> Reply {
        Reply {
            status: 200,
            reason: "OK",
            content_type: "text/event-stream",
            body: body.as_bytes().to_vec(),
        }
    }
}

type Handler = Arc<dyn Fn(&Req) -> Reply + Send + Sync>;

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
            while !s.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        if let Ok(req) = read_request(&mut conn) {
                            r.lock().unwrap().push(req.clone());
                            let reply = handler(&req);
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

    /// 常に決定的な Anthropic SSE を返すモック。
    fn echo() -> Mock {
        Mock::start(Arc::new(|req: &Req| Reply::sse(&anthropic_sse(&req.body))))
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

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

    fn all_reqs(&self) -> usize {
        self.reqs.lock().unwrap().len()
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
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nConnection: close\r\n\r\n",
        reply.status, reply.reason, reply.content_type
    );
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

/// `denno chat` を子プロセスで起動し、stdin にバイト列を流して終了を待つ。
fn run_chat_bytes(mock: &Mock, stdin_bytes: &[u8]) -> Output {
    let bin = env!("CARGO_BIN_EXE_denno");
    let mut child = Command::new("timeout")
        .arg("40")
        .arg(bin)
        .arg("chat")
        .arg("--url")
        .arg(mock.url())
        .arg("--api")
        .arg("anthropic")
        .arg("--model")
        .arg("mock-model")
        .arg("--timeout")
        .arg("5")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn denno chat");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(stdin_bytes)
        .expect("write stdin script");
    child.wait_with_output().expect("wait denno chat")
}

fn run_chat(mock: &Mock, script: &str) -> Output {
    run_chat_bytes(mock, script.as_bytes())
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("denno-chat-2106-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// ディレクトリ配下の名前を再帰的に集める (`.tmp-` の残骸検査用)。
fn names_under(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = match std::fs::read_dir(&d) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for e in entries.filter_map(|e| e.ok()) {
            let p = e.path();
            out.push(e.file_name().to_string_lossy().to_string());
            if p.is_dir() {
                stack.push(p);
            }
        }
    }
    out
}

fn assert_no_temp_files(dir: &Path) {
    let leftovers: Vec<String> = names_under(dir)
        .into_iter()
        .filter(|n| n.contains(".tmp-"))
        .collect();
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

/// 壊れたセッションファイルを 1 つ作る。
fn write_case(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

#[test]
fn corrupt_session_files_never_clobber_history() {
    let dir = temp_dir("corrupt");
    let cases: Vec<PathBuf> = vec![
        write_case(&dir, "garbage.json", b"{ this is not json"),
        write_case(
            &dir,
            "truncated.json",
            b"{\"version\":1,\"messages\":[{\"role\":\"user\",\"content\":\"cut",
        ),
        write_case(&dir, "wrong-type.json", b"{\"messages\": 42}"),
        write_case(&dir, "null-messages.json", b"{\"messages\": null}"),
        write_case(&dir, "empty.json", b""),
        write_case(
            &dir,
            "array.json",
            b"[{\"role\":\"user\",\"content\":\"x\"}]",
        ),
        write_case(
            &dir,
            "bad-utf8.json",
            b"{\"messages\":[{\"role\":\"user\",\"content\":\"\xff\xfe\"}]}",
        ),
        write_case(
            &dir,
            "bad-role.json",
            b"{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
        ),
        write_case(
            &dir,
            "no-messages.json",
            b"{\"note\":\"not a conversation\"}",
        ),
        // ディレクトリを渡しても read が失敗するだけで継続する。
        dir.join("a-directory"),
        dir.join("does-not-exist.json"),
    ];
    std::fs::create_dir_all(dir.join("a-directory")).unwrap();

    let mut script = String::from("alpha\n");
    for p in &cases {
        script.push_str(&format!("/load {}\n", p.display()));
    }
    script.push_str("beta\n/exit\n");

    let mock = Mock::echo();
    let out = run_chat(&mock, &script);
    let se = stderr(&out);
    assert!(
        out.status.success(),
        "REPL must survive corrupt loads: {se}"
    );
    let errors = se.matches("error:").count();
    assert_eq!(errors, cases.len(), "expected one error per load: {se}");
    for p in &cases {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        assert!(se.contains(&name), "{name} missing from stderr: {se}");
    }
    // 失敗した /load は履歴を消さない: alpha のターンが残ったまま beta が 2 ターン目。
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

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_failures_leave_no_temp_files_and_preserve_existing_files() {
    let dir = temp_dir("savefail");
    // 読み取り専用ディレクトリの中の既存ファイル。失敗しても中身は変わらない。
    let ro = dir.join("ro");
    std::fs::create_dir_all(&ro).unwrap();
    let ro_target = ro.join("conv.json");
    std::fs::write(&ro_target, "PRESERVED").unwrap();
    let original_perms = std::fs::metadata(&ro).unwrap().permissions();
    let mut ro_perms = original_perms.clone();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        ro_perms.set_mode(0o555);
    }
    #[cfg(not(unix))]
    ro_perms.set_readonly(true);
    std::fs::set_permissions(&ro, ro_perms).unwrap();
    // root で走っていると 0555 でも書けてしまうので、その場合はこの検査を飛ばす。
    let ro_enforced = std::fs::write(ro.join("probe"), b"x").is_err();
    if !ro_enforced {
        std::fs::remove_file(ro.join("probe")).ok();
    }

    // 保存先そのものが (空でない) ディレクトリ: rename が失敗する経路。
    let dir_target = dir.join("target-is-dir");
    std::fs::create_dir_all(dir_target.join("inner")).unwrap();
    std::fs::write(dir_target.join("inner").join("keep.txt"), "keep").unwrap();

    let missing_parent = dir.join("no-such-dir").join("conv.json");

    let script = format!(
        "hi\n/save {}\n/save {}\n/save {}\n/save .\n/save /\n/exit\n",
        ro_target.display(),
        dir_target.display(),
        missing_parent.display()
    );
    let mock = Mock::echo();
    let out = run_chat(&mock, &script);
    let se = stderr(&out);
    assert!(out.status.success(), "REPL must survive save errors: {se}");
    assert_eq!(se.matches("error:").count(), 5, "stderr {se}");
    assert!(se.contains("invalid save path ."), "stderr {se}");
    assert!(se.contains("invalid save path /"), "stderr {se}");
    // 保存先がディレクトリでも中身はそのまま。
    assert_eq!(
        std::fs::read_to_string(dir_target.join("inner").join("keep.txt")).unwrap(),
        "keep"
    );
    assert!(!missing_parent.exists(), "target must not be created");
    if ro_enforced {
        assert_eq!(std::fs::read_to_string(&ro_target).unwrap(), "PRESERVED");
    }
    assert_no_temp_files(&dir);

    std::fs::set_permissions(&ro, original_perms).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unknown_and_malformed_slash_commands_are_non_fatal() {
    let mock = Mock::echo();
    let out = run_chat(
        &mock,
        "/bogus\n/SAVE x\n/\n/helpx\n/save\n/load\n/help extra\n/stats\n/reset now\n/exit now\n",
    );
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    for cmd in ["/bogus", "/SAVE", "/helpx"] {
        assert!(
            se.contains(&format!("unknown command \"{cmd}\"")),
            "{cmd}: stderr {se}"
        );
    }
    assert!(se.contains("unknown command \"/\""), "bare slash: {se}");
    assert!(se.contains("(try /help)"), "no hint: {se}");
    assert!(se.contains("usage: /save <file.json>"), "stderr {se}");
    assert!(se.contains("usage: /load <file.json>"), "stderr {se}");
    assert!(se.contains("slash commands:"), "/help extra: {se}");
    assert!(se.contains("no stats yet"), "stderr {se}");
    assert!(se.contains("history cleared"), "/reset now: {se}");
    // どのスラッシュ入力も HTTP を送らない。
    assert_eq!(mock.all_reqs(), 0, "unexpected requests");
    assert!(stdout(&out).is_empty(), "stdout {}", stdout(&out));
}

#[test]
fn empty_and_whitespace_prompts_send_nothing() {
    let mock = Mock::echo();
    // 空行 / 半角空白 / タブ / 全角空白 / CR / 垂直タブ。
    let out = run_chat(&mock, "\n   \n\t\n\u{3000}\n\r\n\u{000b}\nhi\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 1, "whitespace prompts leaked: {bodies:?}");
    let msgs = bodies[0]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1, "messages {msgs:?}");
    assert_eq!(msgs[0]["content"], "hi");
    assert!(
        stdout(&out).contains("echo:hi|turn:1"),
        "stdout {}",
        stdout(&out)
    );
}

#[test]
fn empty_and_exit_only_stdin_exit_cleanly() {
    for script in ["", "/exit\n", "/exit now\n", "   \n"] {
        let mock = Mock::echo();
        let out = run_chat(&mock, script);
        assert!(
            out.status.success(),
            "script {script:?}: stderr {}",
            stderr(&out)
        );
        assert_eq!(mock.all_reqs(), 0, "script {script:?}: unexpected request");
        assert!(
            stdout(&out).is_empty(),
            "script {script:?}: stdout {}",
            stdout(&out)
        );
    }
}

#[test]
fn piped_stdout_contains_only_assistant_tokens() {
    let mock = Mock::echo();
    let out = run_chat(&mock, "hi\n/exit\n");
    assert!(out.status.success(), "stderr {}", stderr(&out));
    // プロンプト・統計・診断は stderr にだけ出る。
    assert_eq!(stdout(&out), "echo:hi|turn:1\n");
    assert!(
        stderr(&out).contains("you> "),
        "prompt must go to stderr: {}",
        stderr(&out)
    );
    assert!(!stdout(&out).contains("you> "));
}

#[test]
fn invalid_utf8_stdin_line_is_skipped_without_aborting() {
    let mock = Mock::echo();
    let out = run_chat_bytes(&mock, b"alpha\n\xff\xfe\nbeta\n/exit\n");
    let se = stderr(&out);
    assert!(out.status.success(), "invalid UTF-8 must not abort: {se}");
    assert!(se.contains("invalid UTF-8"), "no diagnostic: {se}");
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    assert_eq!(bodies[0]["messages"][0]["content"], "alpha");
    assert_eq!(bodies[1]["messages"][2]["content"], "beta");
    assert!(
        stdout(&out).contains("echo:beta|turn:2"),
        "stdout {}",
        stdout(&out)
    );
}

#[test]
fn long_prompt_line_is_sent_intact() {
    let mock = Mock::echo();
    let long = "a".repeat(64 * 1024);
    let script = format!("{long}\n/exit\n");
    let out = run_chat(&mock, &script);
    assert!(out.status.success(), "stderr {}", stderr(&out));
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 1, "bodies {}", bodies.len());
    let msgs = bodies[0]["messages"].as_array().unwrap();
    assert_eq!(msgs[0]["content"].as_str().unwrap().len(), long.len());
}

#[test]
fn save_then_load_roundtrip_across_processes() {
    let dir = temp_dir("roundtrip");
    let path = dir.join("conv.json");

    let mock = Mock::echo();
    let out = run_chat(
        &mock,
        &format!("one\ntwo\n/save {}\n/exit\n", path.display()),
    );
    assert!(out.status.success(), "stderr {}", stderr(&out));
    assert!(
        stderr(&out).contains("saved 4 messages"),
        "{}",
        stderr(&out)
    );
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(saved["messages"].as_array().unwrap().len(), 4);
    assert_eq!(saved["messages"][0]["role"], "user");
    assert_eq!(saved["messages"][1]["role"], "assistant");

    let mock2 = Mock::echo();
    let out2 = run_chat(&mock2, &format!("/load {}\nthree\n/exit\n", path.display()));
    let se2 = stderr(&out2);
    assert!(out2.status.success(), "stderr {se2}");
    assert!(se2.contains("loaded 4 messages"), "stderr {se2}");
    let bodies = mock2.chat_bodies();
    assert_eq!(bodies.len(), 1, "bodies {bodies:?}");
    let msgs = bodies[0]["messages"].as_array().unwrap();
    // Anthropic 経路は system をトップレベルへ移すので、履歴 4 + 新規 user の 5 件。
    assert_eq!(msgs.len(), 5, "messages {msgs:?}");
    assert_eq!(msgs[0]["content"], "one");
    assert_eq!(msgs[2]["content"], "two");
    assert_eq!(msgs[4]["content"], "three");
    assert_no_temp_files(&dir);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_tolerates_missing_optional_fields_and_extra_keys() {
    let dir = temp_dir("compat");
    let path = dir.join("min.json");
    std::fs::write(
        &path,
        r#"{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":"a"}],"extra":{"x":1}}"#,
    )
    .unwrap();
    let mock = Mock::echo();
    let out = run_chat(&mock, &format!("/load {}\nnext\n/exit\n", path.display()));
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("loaded 2 messages"), "stderr {se}");
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 1, "bodies {bodies:?}");
    let msgs = bodies[0]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 3, "messages {msgs:?}");
    assert_eq!(msgs[0]["content"], "u");
    assert_eq!(msgs[1]["content"], "a");
    assert_eq!(msgs[2]["content"], "next");

    let _ = std::fs::remove_dir_all(&dir);
}
