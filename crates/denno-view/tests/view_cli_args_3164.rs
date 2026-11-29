//! task 3164: denno-view バイナリの起動時引数・環境変数検証の監査。
//!
//! denno-view は CLI フラグではなく環境変数で設定する。ここでは本物の
//! バイナリを起動して、次の 4 点を固定する:
//!
//!   1. `--help` / `-h` / `--version` / `-V` は環境変数より先に処理され、
//!      サーバーを起動せず 0 で終了する。出力は毎回バイト単位で同一
//!      (不正な `VIEW_PORT` / `VIEW_UPSTREAM` が同時に設定されていても同じ)。
//!   2. 未知の引数 (フラグ・位置引数) は 2 で終了し、stdout には何も出さず、
//!      stderr に理由と `--help` の案内を出す。サーバーは起動しない。
//!   3. `VIEW_PORT` は 1-65535 の整数だけを受け付ける。未設定は既定 8093。
//!      不正値 (`abc` / `70000` / `-1` / 空 / 末尾ゴミ / `0`) は黙って既定へ
//!      戻さず 2 で起動を拒否する。`VIEW_UPSTREAM` は `ws://` / `wss://` の
//!      絶対 URL だけを受け付け、`http://` やホスト無しは 2 で拒否する。
//!   4. 存在しない `VIEW_TRACE_DIR` (および通常ファイルを指した場合) は
//!      起動自体は成功し、`GET /traces` が毎回同一の 404 JSON を返す。
//!      本文に絶対パス・OS エラー文字列・panic を漏らさない。
//!
//! ネットワークは 127.0.0.1 のループバックだけで、上流は閉じたポートを指す。
//! GPU・外部サービスは使わない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// バイナリを 1 回起動した結果。`status` は終了コード (signal 終了は None)。
struct Run {
    status: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

impl Run {
    fn stdout_str(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    fn stderr_str(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }
}

/// ホスト環境の `VIEW_*` を継承しない Command を作る。
fn base_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
    for key in [
        "VIEW_UPSTREAM",
        "VIEW_PORT",
        "VIEW_RECORD",
        "VIEW_REPLAY",
        "VIEW_CAPTURE",
        "VIEW_TRACE_DIR",
        "VIEW_TOKENIZER",
        "VIEW_SSE_KEEPALIVE_MS",
        "VIEW_API_TIMEOUT_MS",
        "VIEW_PROXY_MAX_BODY",
    ] {
        cmd.env_remove(key);
    }
    cmd
}

/// 引数と環境変数を渡して起動し、`timeout` 以内に終了しなければ kill して失敗する。
/// サーバーが起動してしまう回帰 (引数が無視される等) をハングではなく失敗にする。
fn run(args: &[&str], envs: &[(&str, &str)], timeout: Duration) -> Run {
    let mut cmd = base_cmd();
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn denno-view binary");
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait().expect("try_wait denno-view") {
            Some(_) => break,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("denno-view {args:?} did not exit within {timeout:?}");
            }
            None => std::thread::sleep(Duration::from_millis(10)),
        }
    }
    let out = child.wait_with_output().expect("collect denno-view output");
    Run {
        status: out.status.code(),
        stdout: out.stdout,
        stderr: out.stderr,
    }
}

fn run_quick(args: &[&str], envs: &[(&str, &str)]) -> Run {
    run(args, envs, Duration::from_secs(10))
}

fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    // 並列実行でも別プロセスのポートを掴まないよう、プロセス内カウンタで
    // 候補をずらしつつ bind 可否で確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 27000 + (std::process::id() % 400) as u16 * 16;
    for _ in 0..512 {
        let port = base + NEXT.fetch_add(1, Ordering::Relaxed) % 512;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

/// テスト用の一時ディレクトリ。Drop で丸ごと消す。
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "denno-view-3164-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create scratch dir");
        Scratch { root }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// 生の HTTP 応答。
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn parse(raw: &[u8]) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Resp {
        status,
        headers,
        body,
    })
}

fn request(addr: &str, target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let req = format!("GET {target} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for {target}"))
}

fn try_probe(addr: &str) -> Option<Resp> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET /healthz HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(&raw)
}

/// 起動中の denno-view。Drop で子プロセスを落とす。
struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn get(&self, target: &str) -> Resp {
        request(&self.addr(), target)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 明示ポートで本物のバイナリを立て、`/healthz` が 200 を返すまで待つ。
fn start_view(port: u16, envs: &[(&str, String)]) -> View {
    let mut cmd = base_cmd();
    cmd.env("VIEW_PORT", port.to_string())
        .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn denno-view binary");
    let addr = format!("127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            break;
        }
        if let Some(r) = try_probe(&addr) {
            if r.status == 200 {
                return View { child, port };
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
    panic!("denno-view did not serve /healthz on 127.0.0.1:{port}");
}

/// 4xx 本文が内部パス・OS エラー・panic を漏らさないこと。
fn assert_no_leak(r: &Resp, ctx: &str, secret: &str) {
    let body = r.text();
    assert!(!body.contains(secret), "{ctx}: 内部パスが漏れた: {body:?}");
    for needle in [
        "panicked at",
        "RUST_BACKTRACE",
        "No such file",
        "Permission denied",
        "os error",
        "/tmp/",
    ] {
        assert!(
            !body.contains(needle),
            "{ctx}: 本文が {needle:?} を含む: {body:?}"
        );
    }
}

// ---------------------------------------------------------------- 引数 (help)

#[test]
fn help_is_deterministic_and_skips_startup() {
    let first = run_quick(&["--help"], &[]);
    let second = run_quick(&["--help"], &[]);
    assert_eq!(first.status, Some(0), "--help は 0 で終了すべき");
    assert_eq!(second.status, Some(0));
    assert_eq!(first.stdout, second.stdout, "--help の出力が実行ごとに違う");
    assert!(!first.stdout.is_empty(), "--help の出力が空");
    let text = first.stdout_str();
    assert!(text.contains("Usage:"), "--help に Usage が無い: {text:?}");
    assert!(
        text.contains("VIEW_PORT") && text.contains("VIEW_UPSTREAM"),
        "--help に主要な環境変数が無い: {text:?}"
    );
    assert_eq!(first.stderr, Vec::<u8>::new(), "--help が stderr に書いた");

    // `-h` は `--help` と同一。
    let short = run_quick(&["-h"], &[]);
    assert_eq!(short.status, Some(0));
    assert_eq!(short.stdout, first.stdout, "-h と --help の出力が違う");

    // 不正な環境変数があっても引数が優先される (検証より前に処理)。
    let polluted = [("VIEW_PORT", "not-a-port"), ("VIEW_UPSTREAM", "garbage")];
    let third = run_quick(&["--help"], &polluted);
    assert_eq!(
        third.status,
        Some(0),
        "--help が環境変数の検証に巻き込まれた"
    );
    assert_eq!(
        third.stdout, first.stdout,
        "不正な環境変数があると --help の出力が変わる"
    );
}

#[test]
fn version_is_deterministic_and_skips_startup() {
    let expected = format!("denno-view {}\n", env!("CARGO_PKG_VERSION"));
    let first = run_quick(&["--version"], &[]);
    let second = run_quick(&["--version"], &[]);
    assert_eq!(first.status, Some(0), "--version は 0 で終了すべき");
    assert_eq!(
        first.stdout,
        expected.as_bytes(),
        "--version の出力形式が違う"
    );
    assert_eq!(first.stdout, second.stdout, "--version が非決定的");
    assert_eq!(first.stderr, Vec::<u8>::new());

    let short = run_quick(&["-V"], &[]);
    assert_eq!(short.status, Some(0));
    assert_eq!(short.stdout, first.stdout, "-V と --version の出力が違う");

    let polluted = [("VIEW_PORT", "0"), ("VIEW_UPSTREAM", "http://x/")];
    let third = run_quick(&["--version"], &polluted);
    assert_eq!(
        third.status,
        Some(0),
        "--version が環境変数の検証に巻き込まれた"
    );
    assert_eq!(third.stdout, first.stdout);
}

#[test]
fn unknown_arguments_are_rejected_without_starting_server() {
    for args in [
        &["--bogus"][..],
        &["serve"][..],
        &["--port", "8093"][..],
        &["--help=1"][..],
    ] {
        let r = run_quick(args, &[]);
        assert_eq!(
            r.status,
            Some(2),
            "{args:?}: 未知の引数は 2 で終了すべき (status {:?})",
            r.status
        );
        assert!(r.stdout.is_empty(), "{args:?}: stdout に書いた");
        let err = r.stderr_str();
        assert!(
            err.contains("unknown argument"),
            "{args:?}: stderr に理由が無い: {err:?}"
        );
        assert!(
            err.contains("--help"),
            "{args:?}: stderr に --help の案内が無い: {err:?}"
        );
    }
}

// ------------------------------------------------------- 環境変数 (port/upstream)

#[test]
fn invalid_view_port_is_rejected_instead_of_falling_back() {
    for value in ["abc", "70000", "-1", "", "8093x", "0", " 8093", "0x1f90"] {
        let r = run_quick(&[], &[("VIEW_PORT", value)]);
        assert_eq!(
            r.status,
            Some(2),
            "VIEW_PORT={value:?}: 不正値は 2 で拒否すべき (status {:?}, stderr {:?})",
            r.status,
            r.stderr_str()
        );
        assert!(r.stdout.is_empty(), "VIEW_PORT={value:?}: stdout に書いた");
        let err = r.stderr_str();
        assert!(
            err.contains("invalid VIEW_PORT"),
            "VIEW_PORT={value:?}: stderr に変数名が無い: {err:?}"
        );
    }
}

#[test]
fn invalid_view_upstream_is_rejected() {
    for value in [
        "not-a-url",
        "",
        "http://127.0.0.1:1/v1/telemetry/ws",
        "https://127.0.0.1:1/v1/telemetry/ws",
        "ws://",
        "ws:///v1/telemetry/ws",
        "ws://:8080/v1/telemetry/ws",
        "ws://127.0.0.1:1/v1/telemetry ws",
        " ws://127.0.0.1:1/v1/telemetry/ws",
    ] {
        let r = run_quick(&[], &[("VIEW_UPSTREAM", value)]);
        assert_eq!(
            r.status,
            Some(2),
            "VIEW_UPSTREAM={value:?}: 不正値は 2 で拒否すべき (status {:?}, stderr {:?})",
            r.status,
            r.stderr_str()
        );
        let err = r.stderr_str();
        assert!(
            err.contains("invalid VIEW_UPSTREAM"),
            "VIEW_UPSTREAM={value:?}: stderr に変数名が無い: {err:?}"
        );
    }
}

#[test]
fn valid_configuration_starts_server_on_requested_port() {
    for upstream in [
        "ws://127.0.0.1:1/v1/telemetry/ws",
        "wss://127.0.0.1:1/v1/telemetry/ws",
        "ws://127.0.0.1:1",
    ] {
        let port = free_port();
        let view = start_view(port, &[("VIEW_UPSTREAM", upstream.to_string())]);
        let health = view.get("/healthz");
        assert_eq!(health.status, 200, "{upstream}: /healthz が 200 でない");
        assert!(
            !view.addr().is_empty(),
            "{upstream}: 要求したポートで待ち受けていない"
        );
    }
}

// --------------------------------------------------------------- trace dir

#[test]
fn missing_trace_dir_serves_deterministic_404() {
    let scratch = Scratch::new("missing");
    let missing = scratch.root.join("no-such-dir");
    assert!(!missing.exists());
    let secret = scratch.root.display().to_string();

    let port = free_port();
    let view = start_view(port, &[("VIEW_TRACE_DIR", missing.display().to_string())]);

    // 起動は成功し、ヘルスチェックは通る。
    assert_eq!(view.get("/healthz").status, 200);

    let a = view.get("/traces");
    let b = view.get("/traces");
    assert_eq!(a.status, 404, "不在ディレクトリの /traces は 404 のはず");
    assert_eq!(b.status, 404);
    assert_eq!(a.body, b.body, "不在ディレクトリの /traces が非決定的");
    assert_eq!(
        a.header("content-type"),
        Some("application/json; charset=utf-8"),
        "不在ディレクトリの /traces が JSON でない"
    );
    let body = a.text();
    assert!(
        body.contains("trace directory not available"),
        "不在ディレクトリのエラー本文が違う: {body:?}"
    );
    assert!(
        body.contains("not_found_error"),
        "不在ディレクトリのエラー種別が違う: {body:?}"
    );
    assert_no_leak(&a, "missing trace dir /traces", &secret);

    let item = view.get("/traces/whatever.jsonl");
    assert_eq!(item.status, 404, "不在ディレクトリの /traces/<name> は 404");
    assert_no_leak(&item, "missing trace dir /traces/<name>", &secret);
}

#[test]
fn trace_dir_that_is_a_regular_file_serves_deterministic_404() {
    let scratch = Scratch::new("file");
    let file = scratch.root.join("traces.jsonl");
    std::fs::write(&file, b"{\"t\":1}\n").expect("write regular file");
    let secret = scratch.root.display().to_string();

    let port = free_port();
    let view = start_view(port, &[("VIEW_TRACE_DIR", file.display().to_string())]);

    let a = view.get("/traces");
    let b = view.get("/traces");
    assert_eq!(a.status, 404, "通常ファイルを指した /traces は 404");
    assert_eq!(a.body, b.body, "通常ファイルを指した /traces が非決定的");
    let body = a.text();
    assert!(
        body.contains("trace directory not available"),
        "通常ファイルのエラー本文が違う: {body:?}"
    );
    assert_no_leak(&a, "trace dir is a file", &secret);
    assert!(
        !body.contains("traces.jsonl"),
        "通常ファイル名が本文に漏れた: {body:?}"
    );
}
