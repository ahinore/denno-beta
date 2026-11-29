//! task 2956: denno-view `/traces` のシンボリックリンク脱出・特殊ファイル名・
//! 並行読み取りのセキュリティ監査。
//!
//! denno-view はバイナリ crate なので、`view_replay_trace_edges_2709.rs` と同じ方針で
//! 本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文を
//! そのまま見る (クライアント側の URL 正規化に頼らない)。
//!
//! 見ているもの:
//!   1. `VIEW_TRACE_DIR` の外を指すシンボリックリンク (`*.jsonl` 名) は 400/404 で
//!      拒否し、canary のバイト列を 1 バイトも返さない。一覧にも出さない
//!   2. ドットファイル (`.secret.jsonl`)、非 `.jsonl` ファイル (`notes.txt`)、
//!      サブディレクトリ (`evil.jsonl/`)、URL エンコードされたスラッシュ (`%2f`) は
//!      400/404 で拒否し、内部パスや OS エラーを漏らさない
//!   3. ファイル削除と並行した読み取りは 200/404 のどちらかで、panic も 5xx も出さず、
//!      サーバーは生き続ける

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// 生の HTTP 応答。ヘッダ名は小文字に落としてある。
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

/// `method` と生の `raw_target` をそのままリクエスト行に載せる。
fn request(addr: &str, method: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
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
            "denno-view-2956-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create scratch dir");
        Scratch { root }
    }

    fn traces(&self) -> PathBuf {
        let p = self.root.join("traces");
        std::fs::create_dir_all(&p).expect("create trace dir");
        p
    }

    fn write(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, bytes).expect("write scratch file");
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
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
        request(&self.addr(), "GET", target)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立て、`/healthz` が 200 を返すまで待つ。
fn start_view(envs: &[(&str, String)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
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
                break; // bind 失敗で即終了した個体
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 {
                    return View { child, port };
                }
                break; // 別プロセスが応答している — このポートは捨てる
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve /healthz on any candidate port");
}

/// 4xx は公開キャッシュ不可 (ヘッダを出すなら no-store のみ)。
fn assert_not_publicly_cacheable(r: &Resp, ctx: &str) {
    let cc = r.header("cache-control").unwrap_or("");
    let lower = cc.to_ascii_lowercase();
    assert!(
        !lower.contains("public") && !lower.contains("max-age"),
        "{ctx}: 4xx を公開キャッシュ可能にしてはいけない: {cc:?}"
    );
    if !cc.is_empty() {
        assert!(
            lower.contains("no-store"),
            "{ctx}: 4xx にキャッシュ指示を出すなら no-store のみ: {cc:?}"
        );
    }
}

/// 全応答に CSP と nosniff が付いていること (2111 の回帰防止)。
fn assert_security_headers(r: &Resp, ctx: &str) {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{ctx}: CSP ヘッダが無い"));
    assert!(
        csp.contains("default-src 'self'"),
        "{ctx}: CSP が default-src 'self' を許可していない: {csp:?}"
    );
    assert!(
        csp.contains("frame-ancestors 'none'"),
        "{ctx}: CSP が frame-ancestors 'none' でない: {csp:?}"
    );
    assert!(
        !csp.contains("unsafe-eval") && !csp.contains('*'),
        "{ctx}: CSP が eval / ワイルドカードを許可している: {csp:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{ctx}: x-content-type-options が nosniff でない"
    );
}

/// 応答本文がディレクトリ外のファイル内容・内部パス・panic を漏らさないこと。
fn assert_no_leak(r: &Resp, ctx: &str, sentinel: &str, scratch_root: &Path) {
    let body = r.text();
    assert!(
        !body.contains(sentinel),
        "{ctx}: 配信ディレクトリ外のファイル内容が漏れた: {body:?}"
    );
    let root = scratch_root.display().to_string();
    assert!(
        !body.contains(&root),
        "{ctx}: 内部の絶対パスが漏れた: {body:?}"
    );
    for needle in [
        "panicked at",
        "RUST_BACKTRACE",
        "No such file",
        "Permission denied",
    ] {
        assert!(
            !body.contains(needle),
            "{ctx}: 本文が {needle:?} を含む: {body:?}"
        );
    }
}

fn listing_names(body: &str) -> Vec<String> {
    let v: serde_json::Value = serde_json::from_str(body).expect("listing is JSON");
    v["traces"]
        .as_array()
        .expect("traces array")
        .iter()
        .map(|t| t["name"].as_str().expect("name string").to_string())
        .collect()
}

/// 1. シンボリックリンク脱出: 外を指すリンクは 400/404 で拒否し、canary を返さない。
///    一覧にも出さない。ディレクトリを指すリンクも脱出しない。
#[test]
fn symlink_escape_is_rejected_and_canary_never_leaks() {
    let scratch = Scratch::new("symlink");
    let traces = scratch.traces();
    let sentinel = "CANARY-2956-DO-NOT-SERVE";
    let canary = scratch.write("outside/canary.jsonl", sentinel.as_bytes());
    scratch.write("traces/ok.jsonl", b"{\"kind\":\"Step\"}\n");

    #[cfg(unix)]
    {
        // ディレクトリ外のファイルを指す `*.jsonl` リンク。
        std::os::unix::fs::symlink(&canary, traces.join("escape.jsonl"))
            .expect("create file symlink");
        // 拡張子なしのリンク。
        std::os::unix::fs::symlink(&canary, traces.join("escape-noext"))
            .expect("create file symlink");
        // ディレクトリ外を指すディレクトリリンク。
        std::os::unix::fs::symlink(scratch.root.join("outside"), traces.join("outdir"))
            .expect("create dir symlink");
    }

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    assert!(canary.exists());

    // 一覧はリンクを列挙しない (通常の .jsonl だけ)。
    let r = view.get("/traces");
    assert_eq!(r.status, 200);
    assert_eq!(
        listing_names(&r.text()),
        vec!["ok.jsonl".to_string()],
        "シンボリックリンクは一覧に出さない"
    );

    let attempts = [
        "/traces/escape.jsonl",
        "/traces/escape-noext",
        "/traces/outdir",
        "/traces/outdir/canary.jsonl",
    ];
    for target in attempts {
        let r = view.get(target);
        assert!(
            r.status == 400 || r.status == 403 || r.status == 404,
            "GET {target} は 400/403/404 で拒否する (実際: {})",
            r.status
        );
        assert_not_publicly_cacheable(&r, target);
        assert_security_headers(&r, target);
        assert!(
            r.content_type()
                .to_ascii_lowercase()
                .starts_with("application/json"),
            "GET {target}: 拒否は JSON のエラー封筒 (実際: {:?})",
            r.content_type()
        );
        assert_no_leak(&r, target, sentinel, &scratch.root);
    }

    // 正当な名前は依然として取れる。
    let r = view.get("/traces/ok.jsonl");
    assert_eq!(r.status, 200, "正当な名前は配信する");
    assert_eq!(r.body, b"{\"kind\":\"Step\"}\n");

    assert_eq!(view.get("/healthz").status, 200);
}

/// 2. ドットファイル / 非 jsonl / サブディレクトリ / エンコードされたスラッシュは
///    400/404 で拒否し、内容もパスも漏らさない。
#[test]
fn special_names_and_encoded_slashes_are_rejected() {
    let scratch = Scratch::new("special");
    let traces = scratch.traces();
    let sentinel = "HIDDEN-2956-SECRET";
    scratch.write("traces/ok.jsonl", b"{\"kind\":\"Step\"}\n");
    scratch.write("traces/.secret.jsonl", sentinel.as_bytes());
    scratch.write("traces/notes.txt", b"plain text not a trace\n");
    std::fs::create_dir_all(traces.join("evil.jsonl")).expect("create evil dir");
    scratch.write("traces/evil.jsonl/inner.jsonl", b"{\"kind\":\"Step\"}\n");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    // 一覧は .jsonl の通常ファイルだけ (ドットファイル / 非 jsonl / ディレクトリは出さない)。
    let r = view.get("/traces");
    assert_eq!(r.status, 200);
    assert_eq!(
        listing_names(&r.text()),
        vec!["ok.jsonl".to_string()],
        "一覧は通常の .jsonl だけ"
    );

    let attempts = [
        // ドットファイル
        "/traces/.secret.jsonl",
        "/traces/%2esecret.jsonl",
        // 非 jsonl 拡張子
        "/traces/notes.txt",
        "/traces/notes",
        // サブディレクトリ名 (ディレクトリは配信しない)
        "/traces/evil.jsonl",
        "/traces/evil.jsonl/inner.jsonl",
        "/traces/evil%2ejsonl/inner.jsonl",
        // URL エンコードされたスラッシュ
        "/traces/evil%2fjsonl",
        "/traces/%2fetc%2fpasswd",
        "/traces/%2Fetc%2Fpasswd",
        "/traces/%2e%2e%2foutside",
    ];
    for target in attempts {
        let r = view.get(target);
        assert!(
            r.status == 400 || r.status == 403 || r.status == 404,
            "GET {target} は 400/403/404 で拒否する (実際: {})",
            r.status
        );
        assert_not_publicly_cacheable(&r, target);
        assert_security_headers(&r, target);
        assert!(
            r.content_type()
                .to_ascii_lowercase()
                .starts_with("application/json"),
            "GET {target}: 拒否は JSON のエラー封筒 (実際: {:?})",
            r.content_type()
        );
        assert_no_leak(&r, target, sentinel, &scratch.root);
        assert!(
            !r.text().contains("plain text not a trace"),
            "GET {target}: 非 jsonl の内容を返した: {:?}",
            r.text()
        );
    }

    // 正当な名前は依然として取れる。
    let r = view.get("/traces/ok.jsonl");
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"{\"kind\":\"Step\"}\n");

    assert_eq!(view.get("/healthz").status, 200);
}

/// 3. ファイル削除と並行した読み取りは 200/404 のどちらかで、5xx も panic も出さない。
#[test]
fn concurrent_reads_during_deletion_are_clean() {
    let scratch = Scratch::new("concurrent");
    let traces = scratch.traces();
    let body = b"{\"kind\":\"Step\",\"ns\":1}\n{\"kind\":\"Token\",\"id\":2}\n";
    let file = scratch.write("traces/live.jsonl", body);

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let addr = Arc::new(view.addr());
    let stop = Arc::new(AtomicBool::new(false));
    let bad = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

    let mut readers = Vec::new();
    for _ in 0..8 {
        let addr = Arc::clone(&addr);
        let stop = Arc::clone(&stop);
        let bad = Arc::clone(&bad);
        readers.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let r = request(&addr, "GET", "/traces/live.jsonl");
                // 200 (読めた) か 404 (消えていた) だけを許す。
                if r.status != 200 && r.status != 404 {
                    bad.lock().unwrap().push(format!("status {}", r.status));
                }
                let text = r.text();
                for needle in ["panicked at", "RUST_BACKTRACE"] {
                    if text.contains(needle) {
                        bad.lock().unwrap().push(format!("leak {needle}"));
                    }
                }
            }
        }));
    }

    // 読み取りが回っている間に何度も消して作り直す。
    for _ in 0..20 {
        std::thread::sleep(Duration::from_millis(5));
        let _ = std::fs::remove_file(&file);
        std::thread::sleep(Duration::from_millis(5));
        let _ = std::fs::write(&file, body);
    }
    // 最後は消した状態で少し回す。
    let _ = std::fs::remove_file(&file);
    std::thread::sleep(Duration::from_millis(50));
    stop.store(true, Ordering::Relaxed);
    for h in readers {
        h.join().expect("reader thread");
    }

    let bad = bad.lock().unwrap();
    assert!(bad.is_empty(), "並行読み取りで不正な応答: {bad:?}");

    // サーバーは生きている。消えたファイルは 404、戻せば 200。
    assert_eq!(view.get("/healthz").status, 200);
    let r = view.get("/traces/live.jsonl");
    assert_eq!(r.status, 404, "削除済みは 404");
    scratch.write("traces/live.jsonl", body);
    let r = view.get("/traces/live.jsonl");
    assert_eq!(r.status, 200, "戻せば 200");
    assert_eq!(r.body, body);
}
