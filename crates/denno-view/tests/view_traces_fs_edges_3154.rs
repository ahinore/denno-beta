//! task 3154: denno-view `/traces` ディレクトリスキャナのファイルシステム境界監査。
//!
//! 対象は `GET /traces` の列挙 (`trace_listing`) が、実在するが配信してはいけない
//! ディレクトリエントリを安全に読み飛ばし、出力が常に決定的であること。
//!
//! denno-view はバイナリ crate なので、3074 / 2956 と同じ方針で本物のバイナリを
//! 空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文をそのまま見る。
//!
//! 見ているもの:
//!   1. ドットファイル (`.hidden.jsonl`, `.jsonl`) と `..` を含む名前は一覧に出ない。
//!      ドットディレクトリや通常のサブディレクトリも再帰しない
//!   2. シンボリックリンク (同ディレクトリのファイルへのリンク、壊れたリンク、
//!      自己参照ループ、`.` へのディレクトリリンク) は一覧に出ず、列挙が
//!      ハング・再帰・panic しない。名前は常に決定的
//!   3. 0 バイトの `.jsonl` は正常なトレースとして `size: 0` で一覧に出て、
//!      取得は 200 + 空ボディ
//!   4. 不正 UTF-8 のファイル名 (Linux で作成可能) は列挙時に静かに読み飛ばされ、
//!      応答は常に妥当な UTF-8 JSON。名前は ASCII の通常ファイルだけが出る
//!   5. 異常に長いファイル名は 128 バイト境界で一覧から落ちる (128 は出る、
//!      129 / 255 バイトは出ない)
//!   6. どのケースでも内部の絶対パス・OS エラー文字列・panic を本文に漏らさず、
//!      繰り返し列挙してもバイト単位で同一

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
    // 並列テスト同士が同じ番号を引くと相手の子プロセスに接続してしまうので、
    // プロセス内カウンタで必ず別の番号を選び、bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 26000 + (std::process::id() % 400) as u16 * 16;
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
            "denno-view-3154-{tag}-{}-{nanos}",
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
    let baseline = first.body.clone();
    for i in 0..4 {
        let r = view.get("/traces");
        assert_eq!(r.status, 200, "{ctx}: 反復 {i} も 200");
        assert_eq!(r.body, baseline, "{ctx}: 反復 {i} で一覧が変わった");
    }
    first.text()
}

/// 1. ドットファイル / `..` 名 / サブディレクトリは一覧に出ない。
#[test]
fn dotfiles_dot_dirs_and_subdirs_are_excluded() {
    let scratch = Scratch::new("dotfiles");
    let traces = scratch.traces();

    scratch.write("traces/visible.jsonl", b"{\"kind\":\"Step\"}\n");
    // 先頭ドットは valid_trace_name が落とす。
    scratch.write("traces/.hidden.jsonl", b"{\"hidden\":1}\n");
    scratch.write("traces/.jsonl", b"{\"hidden\":2}\n");
    // `..` を含む名前も落とす。
    scratch.write("traces/a..b.jsonl", b"{\"dots\":1}\n");
    // ドットディレクトリ・通常サブディレクトリの中身は再帰しない。
    scratch.write("traces/.hidden-dir/inside.jsonl", b"{\"inside\":1}\n");
    scratch.write("traces/nested/inside.jsonl", b"{\"inside\":2}\n");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let body = assert_listing_is_deterministic(&view, "GET /traces (dotfiles)");
    assert_eq!(
        listing_names(&body),
        vec!["visible.jsonl"],
        "通常ファイルの .jsonl だけが出る"
    );
    assert_no_leak(
        &view.get("/traces"),
        "GET /traces (dotfiles)",
        &scratch.root,
    );

    // ドットファイルは取得も 400 (名前検証で落ちる)。
    for bad in ["/.hidden.jsonl", "/.jsonl", "/a..b.jsonl"] {
        let r = view.get(&format!("/traces{bad}"));
        assert_eq!(r.status, 400, "GET {bad}: ドット/.. 名は 400");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/json; charset=utf-8"
        );
        assert_not_publicly_cacheable(&r, bad);
        assert_security_headers(&r, bad);
        assert_no_leak(&r, bad, &scratch.root);
    }

    // サブディレクトリ内のファイルは名前だけでは到達できない (404)。
    let r = view.get("/traces/inside.jsonl");
    assert_eq!(r.status, 404, "サブディレクトリ内は配信しない");
    assert_no_leak(&r, "nested inside", &scratch.root);

    assert_eq!(view.get("/healthz").status, 200);
}

/// 2. シンボリックリンク (同ディレクトリ / 壊れ / 自己ループ / ディレクトリループ) は
///    一覧に出ず、列挙がハングも再帰もしない。
#[cfg(unix)]
#[test]
fn symlinks_loops_and_broken_links_are_skipped() {
    use std::os::unix::fs::symlink;

    let scratch = Scratch::new("symlinks");
    let traces = scratch.traces();
    scratch.write("traces/real.jsonl", b"{\"kind\":\"Step\",\"n\":1}\n");

    // 同ディレクトリの通常ファイルへのリンク (解決先は配信対象内)。
    symlink(traces.join("real.jsonl"), traces.join("alias.jsonl")).expect("symlink alias");
    // 壊れたリンク。
    symlink(traces.join("missing.jsonl"), traces.join("broken.jsonl")).expect("symlink broken");
    // 自己参照ループ。canonicalize は ELOOP になる。
    symlink(traces.join("loop.jsonl"), traces.join("loop.jsonl")).expect("symlink self loop");
    // ディレクトリへのリンク (`.` を指す)。再帰したら無限になる形。
    symlink(&traces, traces.join("dir.jsonl")).expect("symlink dir");
    symlink(traces.join(".."), traces.join("parent.jsonl")).expect("symlink parent dir");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let started = Instant::now();
    let body = assert_listing_is_deterministic(&view, "GET /traces (symlinks)");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "リンク入りの列挙が遅すぎる (再帰/ハングの疑い): {:?}",
        started.elapsed()
    );

    assert_eq!(
        listing_names(&body),
        vec!["real.jsonl"],
        "シンボリックリンクは一覧に出さない"
    );
    let real_size = std::fs::metadata(traces.join("real.jsonl")).unwrap().len();
    assert_eq!(listing(&body)[0].1, real_size, "real.jsonl のサイズ");

    // 壊れたリンク・自己ループは取得も 404。
    for bad in ["/traces/broken.jsonl", "/traces/loop.jsonl"] {
        let r = view.get(bad);
        assert_eq!(r.status, 404, "GET {bad}: 解決不能リンクは 404");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/json; charset=utf-8"
        );
        assert_not_publicly_cacheable(&r, bad);
        assert_security_headers(&r, bad);
        assert_no_leak(&r, bad, &scratch.root);
    }
    // ディレクトリリンクをトレース名として読もうとしても 400 (解決先が配信
    // ディレクトリ自身で、親ディレクトリ一致検証に落ちる)。
    let r = view.get("/traces/dir.jsonl");
    assert_eq!(r.status, 400, "ディレクトリリンクは 400");
    assert_no_leak(&r, "dir link", &scratch.root);

    // 一覧に出ない同ディレクトリ内リンクは、取得は解決先が配信ディレクトリ直下の
    // 通常ファイルなので 200 になる (既存の親ディレクトリ検証どおり)。一覧との差は
    // 仕様として記録するだけで、脱出はできない。
    let r = view.get("/traces/alias.jsonl");
    assert_eq!(r.status, 200, "配信ディレクトリ内を指すリンクの取得は 200");
    assert_eq!(r.body, b"{\"kind\":\"Step\",\"n\":1}\n");

    assert_eq!(view.get("/healthz").status, 200);
}

/// 3. 0 バイトの `.jsonl` は size 0 で一覧に出て、取得は 200 + 空ボディ。
#[test]
fn zero_byte_jsonl_is_listed_and_served() {
    let scratch = Scratch::new("zerobyte");
    let traces = scratch.traces();
    scratch.write("traces/empty.jsonl", b"");
    scratch.write("traces/one.jsonl", b"{\"kind\":\"Step\"}\n");
    // 0 バイトだが拡張子違いは対象外。
    scratch.write("traces/empty.txt", b"");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let body = assert_listing_is_deterministic(&view, "GET /traces (zero byte)");
    let one_size = std::fs::metadata(traces.join("one.jsonl")).unwrap().len();
    assert_eq!(
        listing(&body),
        vec![
            ("empty.jsonl".to_string(), 0),
            ("one.jsonl".to_string(), one_size)
        ],
        "0 バイトも size 0 で出る。非 .jsonl は出ない"
    );

    let r = view.get("/traces/empty.jsonl");
    assert_eq!(r.status, 200, "0 バイトは正常なトレース");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/x-ndjson; charset=utf-8"
    );
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_eq!(r.body, b"", "空ボディをそのまま返す");
    assert_security_headers(&r, "empty.jsonl");
    assert_no_leak(&r, "empty.jsonl", &scratch.root);

    let r = view.get("/traces/empty.txt");
    assert_eq!(r.status, 404, "非 .jsonl は 404");
    assert_no_leak(&r, "empty.txt", &scratch.root);
}

/// 4. 不正 UTF-8 のファイル名は列挙で静かに読み飛ばされ、応答は妥当な JSON のまま。
#[cfg(unix)]
#[test]
fn invalid_utf8_filenames_are_skipped() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let scratch = Scratch::new("badname");
    let traces = scratch.traces();
    scratch.write("traces/good.jsonl", b"{\"ok\":1}\n");
    // 0xff は UTF-8 として不正。拡張子は .jsonl に見えるが `to_str()` が None。
    let bad = traces.join(OsStr::from_bytes(b"bad-\xff-name.jsonl"));
    std::fs::write(&bad, b"{\"bad\":1}\n").expect("write non-utf8 filename");
    // 名前自体が不正 UTF-8 で .jsonl で終わらないものも同様に落ちる。
    let bad2 = traces.join(OsStr::from_bytes(b"plain-\xfe"));
    std::fs::write(&bad2, b"x\n").expect("write non-utf8 filename 2");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let body = assert_listing_is_deterministic(&view, "GET /traces (non-utf8 name)");
    assert_eq!(
        listing_names(&body),
        vec!["good.jsonl"],
        "不正 UTF-8 名は一覧に出さない"
    );
    // 応答全体が妥当な UTF-8 JSON であること。
    assert!(std::str::from_utf8(&view.get("/traces").body).is_ok());
    assert_no_leak(
        &view.get("/traces"),
        "GET /traces (non-utf8 name)",
        &scratch.root,
    );

    // 不正 UTF-8 名をパーセントエンコードで要求しても、サーバーは落ちない。
    // (axum のパス抽出で 400、あるいは名前検証で 400/404。いずれも 5xx にしない)
    let r = view.get("/traces/bad-%FF-name.jsonl");
    assert!(
        (400..500).contains(&r.status),
        "不正 UTF-8 名の取得は 4xx (実際 {})",
        r.status
    );
    assert_no_leak(&r, "non-utf8 GET", &scratch.root);
    assert_eq!(view.get("/healthz").status, 200);
}

/// 5. 異常に長いファイル名は 128 バイト境界で一覧から落ちる。
#[test]
fn long_filenames_are_bounded_in_listing() {
    let scratch = Scratch::new("longname");
    let traces = scratch.traces();
    let ok_name = format!("{}.jsonl", "a".repeat(122)); // 128 バイト
    let too_long = format!("{}.jsonl", "b".repeat(123)); // 129 バイト
    let max_fs = format!("{}.jsonl", "c".repeat(249)); // 255 バイト (ext4 上限)
    assert_eq!(ok_name.len(), 128);
    assert_eq!(too_long.len(), 129);
    assert_eq!(max_fs.len(), 255);
    scratch.write(&format!("traces/{ok_name}"), b"{\"ok\":1}\n");
    scratch.write(&format!("traces/{too_long}"), b"{\"long\":1}\n");
    scratch.write(&format!("traces/{max_fs}"), b"{\"max\":1}\n");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let body = assert_listing_is_deterministic(&view, "GET /traces (long names)");
    assert_eq!(
        listing_names(&body),
        vec![ok_name.clone()],
        "128 バイトだけが出る"
    );

    let r = view.get(&format!("/traces/{ok_name}"));
    assert_eq!(r.status, 200, "128 バイト名は取得できる");
    assert_eq!(r.body, b"{\"ok\":1}\n");

    for name in [&too_long, &max_fs] {
        let r = view.get(&format!("/traces/{name}"));
        assert_eq!(r.status, 400, "{} バイト名は 400", name.len());
        assert_not_publicly_cacheable(&r, "long name");
        assert_security_headers(&r, "long name");
        assert_no_leak(&r, "long name", &scratch.root);
        assert!(
            !r.text().contains(&name[..64]),
            "エラー本文に入力名を反射しない"
        );
    }
    assert_eq!(view.get("/healthz").status, 200);
}
