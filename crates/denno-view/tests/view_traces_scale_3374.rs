//! task 3374: denno-view `/traces` のスケール / 異常ディレクトリ監査。
//!
//! 対象は `GET /traces` の列挙 (`trace_listing`) が、トレースディレクトリが
//! 不在・空・読めない・大量ファイルのときに、決定的で上限のある応答を返すこと。
//!
//! denno-view はバイナリ crate なので、3074 / 3154 / 3221 と同じ方針で本物の
//! バイナリを空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文を
//! そのまま見る。
//!
//! 見ているもの:
//!   1. `VIEW_TRACE_DIR` が不在、または通常ファイルを指す場合は 404。本文は
//!      JSON の not_found_error で、内部パスや OS エラー文字列を漏らさない。
//!      繰り返してもバイト単位で同一
//!   2. 空ディレクトリは正常系。200 + `{"traces":[]}` をそのまま返す
//!   3. 読めないディレクトリ (chmod 000) は 500 にせず 404。root 実行などで
//!      読めてしまう環境ではこの検査を飛ばす
//!   4. 500 ファイルのディレクトリは全件を名前順に列挙し、応答は有界。
//!      繰り返してもバイト単位で同一
//!   5. 500 件を超えるディレクトリは名前順の先頭 500 件だけを返す (上限)。
//!      返る集合は readdir 順ではなくソート後に決まるので常に同じ

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// 列挙上限 (src/main.rs の TRACE_MAX_ENTRIES と一致させる)。
const MAX_ENTRIES: usize = 500;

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

fn request(addr: &str, method: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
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
    // 並列テスト同士が同じ番号を引くと相手の子プロセスに接続してしまうので、
    // プロセス内カウンタで必ず別の番号を選び、bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 30000 + (std::process::id() % 400) as u16 * 16;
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
            "denno-view-3374-{tag}-{}-{nanos}",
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
        "Not a directory",
        "Permission denied",
        "Too many levels",
        "os error",
    ] {
        assert!(
            !body.contains(needle),
            "{ctx}: 本文が {needle:?} を含む: {body:?}"
        );
    }
}

/// 一覧 JSON を (name, size) に落とし、要素のキーが name/size だけであることも見る。
fn listing(body: &str) -> Vec<(String, u64)> {
    let v: serde_json::Value = serde_json::from_str(body).expect("listing is JSON");
    let arr = v["traces"].as_array().expect("traces array");
    arr.iter()
        .map(|t| {
            let obj = t.as_object().expect("trace entry object");
            let mut keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
            keys.sort_unstable();
            assert_eq!(keys, vec!["name", "size"], "一覧の要素は name と size だけ");
            (
                t["name"].as_str().expect("name string").to_string(),
                t["size"].as_u64().expect("size u64"),
            )
        })
        .collect()
}

fn listing_names(body: &str) -> Vec<String> {
    listing(body).into_iter().map(|(n, _)| n).collect()
}

/// 一覧を 5 回取ってバイト単位で同一であること (readdir 順に依存しない)。
fn assert_listing_is_deterministic(view: &View, ctx: &str) -> String {
    let first = view.get("/traces");
    assert_eq!(first.status, 200, "{ctx}: 一覧は 200");
    assert_eq!(
        first.content_type().to_ascii_lowercase(),
        "application/json; charset=utf-8",
        "{ctx}: content-type"
    );
    assert_eq!(first.header("cache-control"), Some("no-store"), "{ctx}");
    assert_security_headers(&first, ctx);
    // Content-Length は本文長と一致する (バッファやストリームの取りこぼしなし)。
    let cl: usize = first
        .header("content-length")
        .unwrap_or_else(|| panic!("{ctx}: content-length が無い"))
        .parse()
        .expect("content-length は数値");
    assert_eq!(cl, first.body.len(), "{ctx}: content-length と本文長");
    let baseline = first.body.clone();
    for i in 0..4 {
        let r = view.get("/traces");
        assert_eq!(r.status, 200, "{ctx}: 反復 {i} も 200");
        assert_eq!(r.body, baseline, "{ctx}: 反復 {i} で一覧が変わった");
    }
    first.text()
}

/// 404 の定型検査 (JSON / not_found_error / キャッシュ / セキュリティ / 漏洩なし)。
fn assert_404(r: &Resp, ctx: &str, scratch_root: &Path) {
    assert_eq!(r.status, 404, "{ctx}: 404 のはず");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json; charset=utf-8",
        "{ctx}: content-type"
    );
    assert_not_publicly_cacheable(r, ctx);
    assert_security_headers(r, ctx);
    assert_no_leak(r, ctx, scratch_root);
    let v: serde_json::Value = serde_json::from_str(&r.text()).expect("{ctx}: 404 は JSON");
    assert_eq!(
        v["error"]["type"], "not_found_error",
        "{ctx}: error.type は not_found_error"
    );
    assert!(
        r.body.len() < 1024,
        "{ctx}: 404 本文が大きすぎる ({} バイト)",
        r.body.len()
    );
}

/// 1. `VIEW_TRACE_DIR` が不在、または通常ファイルなら 404 を決定的に返す。
#[test]
fn missing_or_non_directory_trace_dir_returns_404() {
    let scratch = Scratch::new("missing");

    // 不在のディレクトリ。
    let missing = scratch.root.join("does-not-exist");
    assert!(!missing.exists());
    let view = start_view(&[("VIEW_TRACE_DIR", missing.display().to_string())]);
    let first = view.get("/traces");
    assert_404(&first, "GET /traces (missing dir)", &scratch.root);
    // 同じ応答を繰り返してもバイト単位で同一。
    for i in 0..3 {
        let r = view.get("/traces");
        assert_404(&r, "GET /traces (missing dir)", &scratch.root);
        assert_eq!(
            r.body, first.body,
            "不在ディレクトリ: 反復 {i} で本文が変わった"
        );
    }
    // 個別取得も 404 (ディレクトリ未解決)。
    let r = view.get("/traces/any.jsonl");
    assert_eq!(r.status, 404, "不在ディレクトリからの取得は 404");
    assert_no_leak(&r, "GET /traces/any.jsonl (missing dir)", &scratch.root);
    assert_eq!(view.get("/healthz").status, 200);
    drop(view);

    // 通常ファイルを `VIEW_TRACE_DIR` に指定した場合 (read_dir が ENOTDIR)。
    let file = scratch.write("not-a-dir", b"just a file\n");
    let view = start_view(&[("VIEW_TRACE_DIR", file.display().to_string())]);
    let r = view.get("/traces");
    assert_404(&r, "GET /traces (trace dir is a file)", &scratch.root);
    let r2 = view.get("/traces");
    assert_eq!(r.body, r2.body, "通常ファイル指定: 反復で本文が変わった");
    assert_eq!(view.get("/healthz").status, 200);
}

/// 2. 空ディレクトリは 200 + `{"traces":[]}` をそのまま返す。
#[test]
fn empty_trace_dir_returns_empty_list() {
    let scratch = Scratch::new("empty");
    let traces = scratch.traces();

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let body = assert_listing_is_deterministic(&view, "GET /traces (empty dir)");
    assert_eq!(
        body, "{\"traces\":[]}",
        "空ディレクトリは空配列をそのまま返す"
    );
    assert!(listing(&body).is_empty());
    assert_no_leak(
        &view.get("/traces"),
        "GET /traces (empty dir)",
        &scratch.root,
    );

    // 空ディレクトリ内の存在しない名前は 404。
    let r = view.get("/traces/nope.jsonl");
    assert_404(&r, "GET /traces/nope.jsonl (empty dir)", &scratch.root);
    assert_eq!(view.get("/healthz").status, 200);
}

/// 3. 読めないディレクトリは 500 にせず 404。root 実行などで読める環境は飛ばす。
#[cfg(unix)]
#[test]
fn unreadable_trace_dir_returns_404() {
    use std::os::unix::fs::PermissionsExt;

    let scratch = Scratch::new("unreadable");
    let traces = scratch.traces();
    // 中身はあっても列挙できないことを確かめたいので 1 件置いてから閉じる。
    std::fs::write(traces.join("hidden.jsonl"), b"{\"kind\":\"Step\"}\n").expect("write trace");

    std::fs::set_permissions(&traces, std::fs::Permissions::from_mode(0o000))
        .expect("chmod 000 trace dir");
    // 自分が読めてしまう環境 (root 実行など) では、読めない前提の検査を飛ばす。
    let unreadable = std::fs::read_dir(&traces).is_err();

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    if unreadable {
        let first = view.get("/traces");
        assert_404(&first, "GET /traces (unreadable dir)", &scratch.root);
        for i in 0..3 {
            let r = view.get("/traces");
            assert_404(&r, "GET /traces (unreadable dir)", &scratch.root);
            assert_eq!(
                r.body, first.body,
                "読めないディレクトリ: 反復 {i} で本文が変わった"
            );
        }
    } else {
        // 読めてしまう環境では、少なくとも 5xx にせず正常な一覧を返すことだけ見る。
        let r = view.get("/traces");
        assert_eq!(r.status, 200, "読める環境では 200 (5xx にしない)");
        assert!(std::str::from_utf8(&r.body).is_ok());
    }
    assert_eq!(view.get("/healthz").status, 200);
    drop(view);

    // 後片付けのため権限を戻す (Drop の remove_dir_all を確実にする)。
    let _ = std::fs::set_permissions(&traces, std::fs::Permissions::from_mode(0o755));
}

/// 4. 500 ファイルのディレクトリは全件を名前順に列挙し、応答は有界。
#[test]
fn five_hundred_files_are_listed_sorted_and_bounded() {
    let scratch = Scratch::new("scale500");
    let traces = scratch.traces();

    // わざと readdir 順と関係ない作成順にし、ソートを強制する。
    let mut names = Vec::new();
    for i in (0..MAX_ENTRIES).rev() {
        let name = format!("t{i:04}.jsonl");
        let body = format!("{{\"i\":{i}}}\n");
        std::fs::write(traces.join(&name), body.as_bytes()).expect("write trace");
        names.push(name);
    }
    names.sort();
    assert_eq!(names.len(), MAX_ENTRIES);

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let started = Instant::now();
    let body = assert_listing_is_deterministic(&view, "GET /traces (500 files)");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "500 件の列挙が遅すぎる: {:?}",
        started.elapsed()
    );

    let listed = listing(&body);
    assert_eq!(listed.len(), MAX_ENTRIES, "500 件すべてが出る");
    let listed_names: Vec<String> = listed.iter().map(|(n, _)| n.clone()).collect();
    assert_eq!(listed_names, names, "名前順 (昇順) に並ぶ");
    // サイズは各ファイルの実サイズと一致する。
    for (i, (name, size)) in listed.iter().enumerate() {
        let expected = format!("{{\"i\":{i}}}\n").len() as u64;
        assert_eq!(*size, expected, "{name} のサイズ");
    }
    // 応答は有界 (500 件でも 128 KiB 未満)。
    assert!(
        body.len() < 128 * 1024,
        "500 件の応答が大きすぎる: {} バイト",
        body.len()
    );
    assert_no_leak(
        &view.get("/traces"),
        "GET /traces (500 files)",
        &scratch.root,
    );

    // 先頭と末尾のファイルは個別取得できる。
    for name in [names.first().unwrap(), names.last().unwrap()] {
        let r = view.get(&format!("/traces/{name}"));
        assert_eq!(r.status, 200, "GET /traces/{name}");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/x-ndjson; charset=utf-8"
        );
        assert_no_leak(&r, "GET 500-file item", &scratch.root);
    }
    assert_eq!(view.get("/healthz").status, 200);
}

/// 5. 500 件を超えるディレクトリは名前順の先頭 500 件だけを返す (上限)。
#[test]
fn listing_is_capped_at_500_sorted_entries() {
    let scratch = Scratch::new("cap500");
    let traces = scratch.traces();

    // 700 件。ソート後の先頭 500 件 (t0000..t0499) だけが返るはず。
    const TOTAL: usize = 700;
    let mut all = Vec::new();
    for i in (0..TOTAL).rev() {
        let name = format!("t{i:04}.jsonl");
        std::fs::write(traces.join(&name), format!("{{\"i\":{i}}}\n").as_bytes())
            .expect("write trace");
        all.push(name);
    }
    all.sort();
    let expected: Vec<String> = all[..MAX_ENTRIES].to_vec();

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let body = assert_listing_is_deterministic(&view, "GET /traces (700 files)");
    let listed_names = listing_names(&body);
    assert_eq!(
        listed_names.len(),
        MAX_ENTRIES,
        "上限 500 件を超えて返さない (実際 {})",
        listed_names.len()
    );
    assert_eq!(listed_names, expected, "名前順の先頭 500 件を返す");
    assert!(
        !listed_names.contains(&"t0500.jsonl".to_string()),
        "501 件目以降は返さない"
    );
    // 有界であること。
    assert!(
        body.len() < 128 * 1024,
        "上限付き応答が大きすぎる: {} バイト",
        body.len()
    );
    assert_no_leak(
        &view.get("/traces"),
        "GET /traces (700 files)",
        &scratch.root,
    );
    assert_eq!(view.get("/healthz").status, 200);
}
