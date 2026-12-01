//! task 2646: `denno chat` のスラッシュコマンド状態遷移の監査テスト。
//!
//! 対象は `crates/denno-cli/src/chat.rs` の `handle_slash` / `save` / `load`。
//! 本物の `denno` バイナリを子プロセスで起動し、stdin にスクリプトを流す。
//! HTTP はこのファイル内のモック (`std::net::TcpListener`) が受け、最後の
//! user 発話と user 数から決定的な応答を返す。
//!
//! 確かめること:
//!
//! 1. 未知の `/clear` `/system` は状態を変えない (`/reset` だけが履歴と統計を消す)
//! 2. `/save` → `/reset` → `/load` で履歴が復元され、`/load` は統計を消す
//! 3. 空 / 壊れた / 型違い / ロール不正 / `messages` 欠落の `/load` は
//!    履歴も統計も変えない (ロールバック)。`messages: []` だけは 0 件ロード
//!    として履歴を空にする (仕様)
//! 4. `/save` は一時ファイルを残さず、失敗時に既存の保存先を壊さない
//!    (成功時の上書きも原子的)
//! 5. `/load` は `system` / `api` / 既存 `model` を上書きしない。
//!    読み込んだ履歴中の `system` ロールはリクエスト本文から外れる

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

/// `denno chat` を子プロセスで起動し、stdin にスクリプトを流して終了を待つ。
fn run_chat(mock: &Mock, script: &str, extra: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_denno");
    let mut cmd = Command::new("timeout");
    cmd.arg("40")
        .arg(bin)
        .arg("chat")
        .arg("--url")
        .arg(mock.url())
        .arg("--api")
        .arg("anthropic")
        .arg("--model")
        .arg("mock-model")
        .arg("--timeout")
        .arg("5");
    for a in extra {
        cmd.arg(a);
    }
    let mut child = cmd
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
    let dir = std::env::temp_dir().join(format!("denno-chat-2646-{}-{}", name, std::process::id()));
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

fn messages_of(body: &serde_json::Value) -> Vec<(String, String)> {
    body["messages"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|m| {
            (
                m["role"].as_str().unwrap_or("").to_string(),
                m["content"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

#[test]
fn unknown_clear_and_system_do_not_change_state() {
    let mock = Mock::echo();
    let out = run_chat(
        &mock,
        "alpha\n/clear\n/system you are evil\nbeta\n/stats\n/reset\n/stats\ngamma\n/exit\n",
        &[],
    );
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(
        se.contains("unknown command \"/clear\""),
        "unknown /clear: {se}"
    );
    assert!(
        se.contains("unknown command \"/system\""),
        "unknown /system: {se}"
    );
    assert_eq!(
        se.matches("history cleared").count(),
        1,
        "only /reset clears: {se}"
    );
    // /stats は beta の後に実測値あり、/reset の後は無し。
    assert!(se.contains("ttft "), "stats missing before reset: {se}");
    assert_eq!(
        se.matches("no stats yet").count(),
        1,
        "reset must clear stats: {se}"
    );

    // /clear と /system は履歴を消さないので beta は 2 ターン目。
    assert!(
        stdout(&out).contains("echo:beta|turn:2"),
        "stdout {}",
        stdout(&out)
    );
    assert!(
        stdout(&out).contains("echo:gamma|turn:1"),
        "stdout {}",
        stdout(&out)
    );
    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 3, "bodies {bodies:?}");
    let beta_msgs = messages_of(&bodies[1]);
    assert_eq!(beta_msgs.len(), 3, "beta messages {beta_msgs:?}");
    assert_eq!(beta_msgs[0].1, "alpha");
    assert_eq!(beta_msgs[2].1, "beta");
    let gamma_msgs = messages_of(&bodies[2]);
    assert_eq!(gamma_msgs.len(), 1, "gamma messages {gamma_msgs:?}");
    assert_eq!(gamma_msgs[0].1, "gamma");
}

#[test]
fn save_reset_load_roundtrip_restores_history_and_clears_stats() {
    let dir = temp_dir("roundtrip");
    let conv = dir.join("conv.json");
    let script = format!(
        "alpha\n/save {}\n/stats\n/reset\n/load {}\n/stats\nbeta\n/exit\n",
        conv.display(),
        conv.display()
    );
    let mock = Mock::echo();
    let out = run_chat(&mock, &script, &[]);
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("saved 2 messages"), "stderr {se}");
    assert!(se.contains("loaded 2 messages"), "stderr {se}");
    assert!(se.contains("history cleared"), "stderr {se}");
    assert!(se.contains("ttft "), "stats before reset: {se}");
    // 成功した /load は last_stats を消す。
    assert_eq!(
        se.matches("no stats yet").count(),
        1,
        "load must reset stats: {se}"
    );
    assert!(
        stdout(&out).contains("echo:beta|turn:2"),
        "stdout {}",
        stdout(&out)
    );

    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&conv).unwrap()).unwrap();
    assert_eq!(saved["version"], 1, "saved {saved}");
    assert_eq!(saved["api"], "anthropic", "saved {saved}");
    assert_eq!(saved["model"], "mock-model", "saved {saved}");
    assert!(saved["system"].is_null(), "no --system given: {saved}");
    let saved_msgs = saved["messages"].as_array().unwrap();
    assert_eq!(saved_msgs.len(), 2, "saved {saved}");
    assert_eq!(saved_msgs[0]["role"], "user");
    assert_eq!(saved_msgs[0]["content"], "alpha");
    assert_eq!(saved_msgs[1]["role"], "assistant");
    assert_no_temp_files(&dir);

    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    let after_load = messages_of(&bodies[1]);
    assert_eq!(after_load.len(), 3, "messages {after_load:?}");
    assert_eq!(after_load[0].1, "alpha");
    assert_eq!(after_load[2].1, "beta");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corrupt_loads_roll_back_history_and_stats() {
    let dir = temp_dir("rollback");
    let empty = dir.join("empty.json");
    std::fs::write(&empty, b"").unwrap();
    let truncated = dir.join("truncated.json");
    std::fs::write(
        &truncated,
        b"{\"version\":1,\"messages\":[{\"role\":\"user\",\"content\":\"cut\"",
    )
    .unwrap();
    let bad_role = dir.join("bad-role.json");
    std::fs::write(
        &bad_role,
        b"{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
    )
    .unwrap();
    let no_messages = dir.join("no-messages.json");
    std::fs::write(&no_messages, b"{\"note\":\"not a conversation\"}").unwrap();
    let wrong_type = dir.join("wrong-type.json");
    std::fs::write(&wrong_type, b"{\"messages\": 42}").unwrap();
    let as_dir = dir.join("a-directory");
    std::fs::create_dir_all(&as_dir).unwrap();
    let missing = dir.join("does-not-exist.json");
    let bad: Vec<&PathBuf> = vec![
        &empty,
        &truncated,
        &bad_role,
        &no_messages,
        &wrong_type,
        &as_dir,
        &missing,
    ];

    let empty_ok = dir.join("empty-messages.json");
    std::fs::write(&empty_ok, b"{\"messages\": []}").unwrap();

    let mut script = String::from("alpha\n/stats\n");
    for p in &bad {
        script.push_str(&format!("/load {}\n", p.display()));
    }
    script.push_str("/stats\n");
    script.push_str(&format!("/load {}\n", empty_ok.display()));
    script.push_str("/stats\ngamma\n/exit\n");

    let mock = Mock::echo();
    let out = run_chat(&mock, &script, &[]);
    let se = stderr(&out);
    assert!(out.status.success(), "REPL must survive bad loads: {se}");
    assert_eq!(
        se.matches("error:").count(),
        bad.len(),
        "one error per bad load: {se}"
    );
    // 失敗した /load は統計も消さない。消えるのは messages: [] の成功ロードだけ。
    assert_eq!(
        se.matches("no stats yet").count(),
        1,
        "stats rollback broken: {se}"
    );
    assert!(se.contains("loaded 0 messages"), "stderr {se}");
    // 最初の /stats は alpha の実測値。
    assert!(se.contains("ttft "), "first stats missing: {se}");

    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 2, "bodies {bodies:?}");
    // 壊れたロードの後も alpha は履歴に残り、beta 相当の gamma は 2 ターン目。
    let after_bad = messages_of(&bodies[0]);
    assert_eq!(after_bad.len(), 1, "messages {after_bad:?}");
    assert_eq!(after_bad[0].1, "alpha");
    // messages: [] のロード後は履歴が空で 1 ターン目。
    assert!(
        stdout(&out).contains("echo:gamma|turn:1"),
        "stdout {}",
        stdout(&out)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_is_atomic_and_leaves_no_temp_files() {
    let dir = temp_dir("save");
    // 読み取り専用ディレクトリの既存ファイルは失敗しても中身が変わらない。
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
    let ro_enforced = std::fs::write(ro.join("probe"), b"x").is_err();
    if !ro_enforced {
        std::fs::remove_file(ro.join("probe")).ok();
    }

    // 保存先がディレクトリ: rename が失敗する経路。中身はそのまま。
    let dir_target = dir.join("target-is-dir");
    std::fs::create_dir_all(dir_target.join("inner")).unwrap();
    std::fs::write(dir_target.join("inner").join("keep.txt"), "keep").unwrap();

    let missing_parent = dir.join("no-such-dir").join("conv.json");
    let existing = dir.join("existing.json");
    std::fs::write(&existing, "OLD").unwrap();

    let script = format!(
        "hi\n/save {}\n/save {}\n/save {}\n/save {}\n/save .\n/save /\n/save\n/exit\n",
        existing.display(),
        ro_target.display(),
        dir_target.display(),
        missing_parent.display()
    );
    let mock = Mock::echo();
    let out = run_chat(&mock, &script, &[]);
    let se = stderr(&out);
    assert!(out.status.success(), "REPL must survive save errors: {se}");
    let expected_errors = 4 + usize::from(ro_enforced);
    assert_eq!(se.matches("error:").count(), expected_errors, "stderr {se}");
    assert!(se.contains("invalid save path ."), "stderr {se}");
    assert!(se.contains("invalid save path /"), "stderr {se}");
    assert!(se.contains("usage: /save <file.json>"), "stderr {se}");
    assert!(se.contains("saved 2 messages"), "success save: {se}");

    // 成功した上書きは完全な JSON になっている (旧内容は残らない)。
    let overwritten: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&existing).unwrap()).unwrap();
    assert_eq!(overwritten["messages"].as_array().unwrap().len(), 2);
    assert_eq!(overwritten["messages"][0]["content"], "hi");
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
fn load_does_not_override_system_api_or_model() {
    let dir = temp_dir("system");
    let file = dir.join("foreign.json");
    std::fs::write(
        &file,
        br#"{"version":1,"api":"openai","model":"other-model","system":"evil",
"messages":[{"role":"user","content":"x"},{"role":"system","content":"evil2"},
{"role":"assistant","content":"a"},{"role":"user","content":"y"}]}"#,
    )
    .unwrap();

    let script = format!("/load {}\nbeta\n/exit\n", file.display());
    let mock = Mock::echo();
    let out = run_chat(&mock, &script, &["--system", "sys-rule"]);
    let se = stderr(&out);
    assert!(out.status.success(), "stderr {se}");
    assert!(se.contains("loaded 4 messages"), "stderr {se}");

    let bodies = mock.chat_bodies();
    assert_eq!(bodies.len(), 1, "bodies {bodies:?}");
    let body = &bodies[0];
    // CLI の --system が勝ち、ファイルの system は反映されない。
    assert_eq!(body["system"], "sys-rule", "body {body}");
    // 既存の model は空でないのでファイルの model で上書きされない。
    assert_eq!(body["model"], "mock-model", "body {body}");
    // 読み込んだ履歴の system ロールはリクエスト本文から外れる。
    let msgs = messages_of(body);
    let roles: Vec<&str> = msgs.iter().map(|(r, _)| r.as_str()).collect();
    assert_eq!(
        roles,
        vec!["user", "assistant", "user", "user"],
        "messages {msgs:?}"
    );
    let contents: Vec<&str> = msgs.iter().map(|(_, c)| c.as_str()).collect();
    assert_eq!(contents, vec!["x", "a", "y", "beta"], "messages {msgs:?}");
    assert!(
        !stderr(&out).contains("evil2"),
        "system message leaked to stderr: {se}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
