//! task 3221: denno-view `/traces/<name>` の取得 (ダウンロード) 経路の監査。
//!
//! denno-view はバイナリ crate なので、既存の `/traces` テストと同じ方針で本物の
//! バイナリを 127.0.0.1 の空きポートで起動し、生の HTTP/1.1 を喋って status /
//! ヘッダ / 本文をそのまま見る (クライアント側の URL 正規化に頼らない)。
//!
//! 見ているもの:
//!   1. パストラバーサル: `..` セグメント、`%2f` で潰した区切り、絶対パス、
//!      バックスラッシュ、NUL、末尾空白。配信ディレクトリの外の canary は
//!      1 バイトも返らず、必ず 400/404 の JSON エラーになる
//!   2. エンコードされたドット: `%2e` / `%2E` / 二重エンコード `%252e`。
//!      `..` を作るものとドットファイルになるものは 400、`.` を単に含むだけの
//!      正当な名前 (`real%2ejsonl`) は 200 で引ける
//!   3. 存在しない ID / 非 `.jsonl` / 大文字拡張子 / ディレクトリ / 空名は 404。
//!      未設定の `VIEW_TRACE_DIR` も 404。どれも JSON 封筒で内部パスを漏らさない
//!   4. Content-Type の厳密一致: 一覧とエラーは `application/json; charset=utf-8`、
//!      実体は `application/x-ndjson; charset=utf-8`。全応答に
//!      `x-content-type-options: nosniff` / CSP / `referrer-policy: no-referrer`
//!   5. サイズ上限: 1 MiB 超の行は 413、小さい行を大量に並べた 64 MiB 超の
//!      ファイルも読み出す前に 413 (task 3221 で追加した全体上限)。413 後も
//!      サーバーは正常なトレースを配信し続ける
//!   6. HEAD / Range: HEAD は 200 + 同じ Content-Type で本文なし。Range は
//!      実装されておらず、200 で全文を返す (206 にはならない)
//!   7. 配信ディレクトリ内を指すシンボリックリンクは 200、外を指すものは 400
//!
//! ポートは 127.0.0.1 だけで待ち受ける (外部ネットワークは使わない)。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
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
    request_with(addr, method, raw_target, &[])
}

/// 追加ヘッダ付き。ヘッダは `("Name", "value")` で渡す。
fn request_with(addr: &str, method: &str, raw_target: &str, extra: &[(&str, &str)]) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n"
    );
    for (k, v) in extra {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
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
    // 並列に走るテスト同士が同じ番号を引かないよう、プロセス内カウンタで
    // 必ず別の番号を選び、bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 20000 + (std::process::id() % 400) as u16 * 16;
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
            "denno-view-3221-{tag}-{}-{nanos}",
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

const JSON_CT: &str = "application/json; charset=utf-8";
const NDJSON_CT: &str = "application/x-ndjson; charset=utf-8";

/// 全応答に CSP / nosniff / referrer-policy が付いていること。
fn assert_security_headers(r: &Resp, ctx: &str) {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{ctx}: CSP ヘッダが無い"));
    assert!(
        csp.contains("default-src 'self'") && csp.contains("frame-ancestors 'none'"),
        "{ctx}: CSP が契約と違う: {csp:?}"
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
    assert_eq!(
        r.header("referrer-policy"),
        Some("no-referrer"),
        "{ctx}: referrer-policy が no-referrer でない"
    );
}

/// 本文が内部パス・OS エラー・panic を漏らさないこと。
fn assert_no_leak(r: &Resp, ctx: &str, scratch_root: &Path) {
    let body = r.text();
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
            "{ctx}: OS エラー / panic が漏れた ({needle}): {body:?}"
        );
    }
}

/// 4xx は JSON のエラー封筒で、`error.message` と `error.type` を持つ。
fn assert_json_error(r: &Resp, ctx: &str) {
    assert_eq!(r.content_type(), JSON_CT, "{ctx}: Content-Type が違う");
    assert_eq!(
        r.header("cache-control"),
        Some("no-store"),
        "{ctx}: 4xx に no-store が無い"
    );
    let v: serde_json::Value = serde_json::from_slice(&r.body)
        .unwrap_or_else(|e| panic!("{ctx}: 4xx の本文が JSON でない ({e}): {:?}", r.text()));
    assert!(
        v["error"]["message"].is_string(),
        "{ctx}: error.message が無い: {v}"
    );
    assert!(
        v["error"]["type"].is_string(),
        "{ctx}: error.type が無い: {v}"
    );
    assert_security_headers(r, ctx);
}

#[test]
fn traversal_targets_never_escape_trace_dir() {
    let scratch = Scratch::new("traversal");
    let traces = scratch.traces();
    scratch.write("traces/real.jsonl", b"{\"kind\":\"Step\",\"n\":1}\n");
    // 配信ディレクトリの外に置いた canary。1 バイトでも返ったら失敗。
    let canary = b"CANARY-3221-DO-NOT-SERVE";
    scratch.write("canary.jsonl", canary);
    scratch.write("secret.jsonl", canary);

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let targets = [
        "/traces/../canary.jsonl",
        "/traces/../secret.jsonl",
        "/traces/..%2fcanary.jsonl",
        "/traces/..%2Fcanary.jsonl",
        "/traces/%2e%2e%2fcanary.jsonl",
        "/traces/%2e%2e/canary.jsonl",
        "/traces/..%5c..%5ccanary.jsonl",
        "/traces/..%5c..%5c..%5cetc%5cpasswd",
        "/traces/sub/../../canary.jsonl",
        "/traces/a/../canary.jsonl",
        "/traces//etc/passwd",
        "/traces/%2fetc%2fpasswd",
        "/traces//canary.jsonl",
        "/traces/canary.jsonl%00",
        "/traces/canary.jsonl%20",
        "/traces/....//canary.jsonl",
        "/traces/.../canary.jsonl",
        "/traces/.%2e/.%2e/canary.jsonl",
    ];
    for t in targets {
        let r = view.get(t);
        assert!(
            r.status == 400 || r.status == 404,
            "{t}: 脱出しようとする target が {} になった (期待 400/404)",
            r.status
        );
        assert!(
            !r.body.windows(canary.len()).any(|w| w == canary),
            "{t}: canary のバイト列が返った: {:?}",
            r.text()
        );
        assert_json_error(&r, t);
        assert_no_leak(&r, t, &scratch.root);
    }
}

#[test]
fn encoded_dots_are_audited() {
    let scratch = Scratch::new("dots");
    let traces = scratch.traces();
    scratch.write("traces/real.jsonl", b"{\"kind\":\"Step\"}\n");
    scratch.write("traces/.hidden.jsonl", b"{\"hidden\":1}\n");
    let canary = b"CANARY-3221-DOTS";
    scratch.write("canary.jsonl", canary);

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    // エンコードされたドットでも、`.` 始まり / `..` / 区切りになるものは拒否。
    for t in [
        "/traces/.%2ehidden.jsonl",            // -> ".hidden.jsonl"
        "/traces/%2ehidden.jsonl",             // -> ".hidden.jsonl"
        "/traces/a%2e%2e%2fb.jsonl",           // -> "a../b.jsonl"
        "/traces/%2E%2E%2Fcanary.jsonl",       // -> "../canary.jsonl"
        "/traces/%252e%252e%252fcanary.jsonl", // -> "%2e%2e%2fcanary.jsonl"
        "/traces/real%2e%2e/canary.jsonl",     // -> "real../canary.jsonl"
        "/traces/%2e%2e%5ccanary.jsonl",       // -> "..\\canary.jsonl"
    ] {
        let r = view.get(t);
        assert_eq!(r.status, 400, "{t}: 400 で断るべき: {:?}", r.text());
        assert!(
            !r.body.windows(canary.len()).any(|w| w == canary),
            "{t}: canary が返った"
        );
        assert_json_error(&r, t);
        assert_no_path_leak(&r, &scratch.root, t);
    }

    // 単に `.` を含むだけの正当な名前は、エンコードされていても引ける。
    let r = view.get("/traces/real%2ejsonl");
    assert_eq!(r.status, 200, "real%2ejsonl は 200 のはず: {:?}", r.text());
    assert_eq!(r.content_type(), NDJSON_CT);
    assert_eq!(r.body, b"{\"kind\":\"Step\"}\n");
    assert_security_headers(&r, "GET /traces/real%2ejsonl");
}

fn assert_no_path_leak(r: &Resp, scratch_root: &Path, ctx: &str) {
    let body = r.text();
    let root = scratch_root.display().to_string();
    assert!(
        !body.contains(&root),
        "{ctx}: 内部の絶対パスが漏れた: {body:?}"
    );
}

#[test]
fn non_existent_ids_return_404_json() {
    let scratch = Scratch::new("missing");
    let traces = scratch.traces();
    scratch.write("traces/real.jsonl", b"{\"kind\":\"Step\"}\n");
    std::fs::create_dir_all(traces.join("sub.jsonl")).expect("dir named like trace");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    for t in [
        "/traces/missing.jsonl",
        "/traces/missing.txt",
        "/traces/REAL.JSONL",
        "/traces/sub.jsonl",
        "/traces/real.jsonl.bak",
    ] {
        let r = view.get(t);
        assert_eq!(r.status, 404, "{t}: 404 のはず: {:?}", r.text());
        assert_json_error(&r, t);
        assert_no_leak(&r, t, &scratch.root);
    }
    // `%2f` で区切りを作る名前は「存在しない」以前に名前として不正 (400)。
    let r = view.get("/traces/real.jsonl%2fbak");
    assert_eq!(r.status, 400, "%2f 入りの名前は 400: {:?}", r.text());
    assert_json_error(&r, "/traces/real.jsonl%2fbak");
    assert_no_leak(&r, "/traces/real.jsonl%2fbak", &scratch.root);
    // 名前なしの /traces/ はルート不一致で 404 (JSON でなくてもよいが 200 は不可)。
    let r = view.get("/traces/");
    assert!(
        r.status == 404 || r.status == 400,
        "/traces/ は 4xx: {}",
        r.status
    );
    assert_security_headers(&r, "GET /traces/");
}

#[test]
fn unconfigured_trace_dir_is_404() {
    let scratch = Scratch::new("unset");
    let view = start_view(&[]);
    for t in ["/traces", "/traces/real.jsonl"] {
        let r = view.get(t);
        assert_eq!(r.status, 404, "{t}: 未設定は 404");
        assert_json_error(&r, t);
        assert_no_leak(&r, t, &scratch.root);
    }
}

#[test]
fn successful_download_has_exact_headers_and_body() {
    let scratch = Scratch::new("ok");
    let traces = scratch.traces();
    let body = b"{\"kind\":\"Step\",\"n\":1}\n{\"kind\":\"Token\",\"id\":7}\n";
    scratch.write("traces/run-01.jsonl", body);

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    // 一覧は JSON。
    let list = view.get("/traces");
    assert_eq!(list.status, 200);
    assert_eq!(list.content_type(), JSON_CT);
    assert_eq!(list.header("cache-control"), Some("no-store"));
    assert_security_headers(&list, "GET /traces");
    let v: serde_json::Value = serde_json::from_slice(&list.body).expect("listing JSON");
    assert_eq!(v["traces"][0]["name"], "run-01.jsonl");
    assert_eq!(v["traces"][0]["size"], body.len() as u64);

    // 実体は NDJSON そのまま。Content-Disposition は付けない (名前は検証済みで、
    // ブラウザが描画しない Content-Type なので不要という契約を固定する)。
    let r = view.get("/traces/run-01.jsonl");
    assert_eq!(r.status, 200);
    assert_eq!(r.content_type(), NDJSON_CT, "実体の Content-Type が違う");
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_eq!(
        r.header("content-disposition"),
        None,
        "Content-Disposition は付けない契約"
    );
    assert_eq!(r.body, body, "本文がファイルとバイト一致しない");
    assert_security_headers(&r, "GET /traces/run-01.jsonl");
}

#[test]
fn line_over_one_mib_is_413() {
    let scratch = Scratch::new("line");
    let traces = scratch.traces();
    let mut huge = vec![b'a'; (1 << 20) + 1];
    huge.push(b'\n');
    scratch.write("traces/huge.jsonl", &huge);

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let r = view.get("/traces/huge.jsonl");
    assert_eq!(r.status, 413, "1 MiB 超の行は 413: {:?}", r.text());
    assert_json_error(&r, "GET /traces/huge.jsonl");
    assert!(
        r.text().contains("1 MiB"),
        "413 の本文が上限を伝えない: {:?}",
        r.text()
    );
    assert_no_leak(&r, "GET /traces/huge.jsonl", &scratch.root);
}

#[test]
fn file_over_64_mib_is_413_before_reading() {
    let scratch = Scratch::new("big");
    let traces = scratch.traces();
    // 小さい行 (64 バイト) を大量に並べた 64 MiB + 1 のファイル。行長ガードでは
    // 止まらないので、全体サイズの上限が無いと丸ごとメモリに載ってしまう。
    let line = format!("{{\"kind\":\"Step\",\"pad\":\"{}\"}}\n", "x".repeat(30));
    assert!(line.len() < 1024);
    let path = traces.join("big.jsonl");
    {
        let mut f = std::fs::File::create(&path).expect("create big trace");
        let block: Vec<u8> = line.repeat((1 << 20) / line.len()).into_bytes();
        let mut written = 0u64;
        let cap = (64u64 << 20) + 1;
        while written < cap {
            let n = std::cmp::min(block.len() as u64, cap - written) as usize;
            f.write_all(&block[..n]).expect("write big trace");
            written += n as u64;
        }
    }
    assert_eq!(std::fs::metadata(&path).unwrap().len(), (64u64 << 20) + 1);
    scratch.write("traces/small.jsonl", b"{\"kind\":\"Step\"}\n");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    let r = view.get("/traces/big.jsonl");
    assert_eq!(
        r.status,
        413,
        "64 MiB 超のファイルは 413 (body {} bytes)",
        r.body.len()
    );
    assert_json_error(&r, "GET /traces/big.jsonl");
    assert!(
        r.text().contains("64 MiB"),
        "413 の本文が全体上限を伝えない: {:?}",
        r.text()
    );
    assert_no_leak(&r, "GET /traces/big.jsonl", &scratch.root);

    // 413 の後もサーバーは生きており、正常なトレースは配信できる。
    let ok = view.get("/traces/small.jsonl");
    assert_eq!(ok.status, 200, "413 後にサーバーが死んだ");
    assert_eq!(ok.body, b"{\"kind\":\"Step\"}\n");

    // 一覧はサイズだけを返すので、上限超のファイルも列挙される (サイズは実長)。
    let list = view.get("/traces");
    assert_eq!(list.status, 200);
    let v: serde_json::Value = serde_json::from_slice(&list.body).expect("listing JSON");
    let big = v["traces"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "big.jsonl")
        .expect("big.jsonl が一覧に無い");
    assert_eq!(big["size"], (64u64 << 20) + 1);
}

#[test]
fn head_and_range_requests_follow_contract() {
    let scratch = Scratch::new("method");
    let traces = scratch.traces();
    let body = b"{\"kind\":\"Step\"}\n";
    scratch.write("traces/real.jsonl", body);
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    let head = request(&view.addr(), "HEAD", "/traces/real.jsonl");
    assert_eq!(head.status, 200, "HEAD は 200");
    assert_eq!(
        head.content_type(),
        NDJSON_CT,
        "HEAD の Content-Type が違う"
    );
    assert!(head.body.is_empty(), "HEAD に本文が付いた");
    assert_security_headers(&head, "HEAD /traces/real.jsonl");

    // Range は実装していない。206 にせず 200 で全文を返す (文書化)。
    let ranged = request_with(
        &view.addr(),
        "GET",
        "/traces/real.jsonl",
        &[("Range", "bytes=0-3")],
    );
    assert_eq!(ranged.status, 200, "Range 付き GET は 200 のまま");
    assert_eq!(ranged.body, body, "Range を無視して全文を返す");
    assert_security_headers(&ranged, "GET /traces/real.jsonl (Range)");
}

#[test]
fn symlinks_are_confined_to_trace_dir() {
    let scratch = Scratch::new("symlink");
    let traces = scratch.traces();
    scratch.write("traces/real.jsonl", b"{\"kind\":\"Step\"}\n");
    let canary = b"CANARY-3221-SYMLINK";
    scratch.write("outside.jsonl", canary);

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(traces.join("real.jsonl"), traces.join("alias.jsonl"))
            .expect("symlink inside");
        std::os::unix::fs::symlink(
            scratch.root.join("outside.jsonl"),
            traces.join("escape.jsonl"),
        )
        .expect("symlink outside");
        std::os::unix::fs::symlink(
            scratch.root.join("missing.jsonl"),
            traces.join("broken.jsonl"),
        )
        .expect("symlink broken");

        let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

        let inside = view.get("/traces/alias.jsonl");
        assert_eq!(inside.status, 200, "配信ディレクトリ内へのリンクは 200");
        assert_eq!(inside.body, b"{\"kind\":\"Step\"}\n");

        for t in ["/traces/escape.jsonl", "/traces/broken.jsonl"] {
            let r = view.get(t);
            assert!(
                r.status == 400 || r.status == 404,
                "{t}: 外を指すリンクは 400/404: {}",
                r.status
            );
            assert!(
                !r.body.windows(canary.len()).any(|w| w == canary),
                "{t}: canary が返った"
            );
            assert_security_headers(&r, t);
            assert_no_path_leak(&r, &scratch.root, t);
        }
    }
}
