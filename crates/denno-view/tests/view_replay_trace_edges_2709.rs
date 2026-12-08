//! task 2709: リプレイ / トレース配信 API の境界検査。
//!
//! denno-view はバイナリ crate なので、`routes_edge_1564.rs` と同じ方針で本物の
//! バイナリを空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文を
//! そのまま見る (クライアント側の URL 正規化に頼らない)。
//!
//! 見ているもの:
//!   1. `GET /traces` — 空ディレクトリは 200 + 空配列、`*.jsonl` だけを名前順に
//!      列挙し、サブディレクトリ / 非 jsonl / ドットファイルは出さない
//!   2. `GET /traces/<name>` — 正常な NDJSON は 200 + `application/x-ndjson`、
//!      末尾が途中で切れた行もそのまま返す (ブラウザ側パーサが途中まで読む)
//!   3. 壊れた入力 — 不正 UTF-8 は 400、1 MiB 超の行は 413。どちらも JSON の
//!      エラー封筒で、内部パスや OS エラー文字列を漏らさない
//!   4. パストラバーサル — `../`、`%2e%2e%2f`、バックスラッシュ、NUL、絶対パス、
//!      二重エンコード、ディレクトリ外を指すシンボリックリンクは 400/404 で拒否し、
//!      ディレクトリ外のファイル内容は 1 バイトも返らない
//!   5. セキュリティヘッダ — 200 でも 400/404/413 でも CSP と nosniff が付き、
//!      `/replay` と同様に `no-store` でキャッシュさせない
//!   6. 静的アセットの MIME / Cache-Control は従来どおり (壊さない)
//!   7. `VIEW_TRACE_DIR` 未設定なら `/traces` 系は 404 (列挙の手掛かりを出さない)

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
    // OS に空きポートを選ばせる (port 0)。固定範囲 + プロセス内カウンタでは、
    // 範囲の 512 幅が隣り合うテストバイナリの base (16 刻み) を覆うため、別
    // バイナリの子プロセスと同じ番号を引きうる。ephemeral なら稼働中の
    // listener と重複しないので、子プロセスの bind 衝突も起きにくい。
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
            "denno-view-2709-{tag}-{}-{nanos}",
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
fn assert_no_escape_leak(r: &Resp, ctx: &str, sentinel: &str, scratch_root: &Path) {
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
    for needle in ["panicked at", "RUST_BACKTRACE", "No such file"] {
        assert!(
            !body.contains(needle),
            "{ctx}: 4xx 本文が {needle:?} を含む: {body:?}"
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

#[test]
fn trace_listing_empty_dir_then_only_jsonl_sorted() {
    let scratch = Scratch::new("listing");
    let traces = scratch.traces();
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    // 空ディレクトリは正常系: 200 + 空配列。
    let r = view.get("/traces");
    assert_eq!(r.status, 200, "空ディレクトリの一覧は 200");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json; charset=utf-8"
    );
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_security_headers(&r, "GET /traces (empty)");
    assert_eq!(listing_names(&r.text()), Vec::<String>::new());

    // 並び順・拡張子・通常ファイルだけ、を固定する。
    scratch.write("traces/b-second.jsonl", b"{\"kind\":\"Step\"}\n");
    scratch.write("traces/a-first.jsonl", b"{\"kind\":\"Token\"}\n");
    scratch.write("traces/ignore.txt", b"not a trace\n");
    scratch.write("traces/.hidden.jsonl", b"{\"kind\":\"Step\"}\n");
    std::fs::create_dir_all(scratch.root.join("traces/nested.jsonl")).unwrap();

    let r = view.get("/traces");
    assert_eq!(r.status, 200);
    assert_eq!(
        listing_names(&r.text()),
        vec!["a-first.jsonl".to_string(), "b-second.jsonl".to_string()],
        "jsonl の通常ファイルだけを名前順に列挙する"
    );
    assert_security_headers(&r, "GET /traces (populated)");

    // 一覧に出た名前はそのまま取得できる。
    let r = view.get("/traces/a-first.jsonl");
    assert_eq!(r.status, 200, "一覧の名前は取得できる");
    assert_eq!(r.body, b"{\"kind\":\"Token\"}\n");
}

#[test]
fn trace_read_serves_valid_and_truncated_ndjson_as_is() {
    let scratch = Scratch::new("read");
    let traces = scratch.traces();
    let valid = b"{\"kind\":\"ServerInfo\",\"layers\":4}\n{\"kind\":\"Step\",\"ns\":10}\n";
    scratch.write("traces/valid.jsonl", valid);
    // 強制終了で末尾が切れた記録: 改行も閉じ括弧も無い。
    let truncated = b"{\"kind\":\"Step\",\"ns\":10}\n{\"kind\":\"TopK\",\"idx\":[1,2";
    scratch.write("traces/truncated.jsonl", truncated);
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    for (name, want) in [("valid.jsonl", &valid[..]), ("truncated.jsonl", &truncated[..])] {
        let r = view.get(&format!("/traces/{name}"));
        assert_eq!(r.status, 200, "GET /traces/{name}");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/x-ndjson; charset=utf-8",
            "GET /traces/{name} の Content-Type"
        );
        assert_eq!(r.header("cache-control"), Some("no-store"));
        assert_security_headers(&r, name);
        assert_eq!(r.body, want, "GET /traces/{name} はバイト単位でそのまま返す");
    }

    // 存在しない名前は 404 (列挙の手掛かりを増やさない)。
    let r = view.get("/traces/missing.jsonl");
    assert_eq!(r.status, 404);
    assert_not_publicly_cacheable(&r, "missing");
    assert_security_headers(&r, "missing");
}

#[test]
fn trace_read_rejects_invalid_utf8_and_huge_lines() {
    let scratch = Scratch::new("corrupt");
    let traces = scratch.traces();
    scratch.write("traces/binary.jsonl", &[0xff, 0xfe, 0x00, 0x0a]);
    // 1 MiB + 1 バイトの 1 行 (改行なし)。行長ガードで 413。
    let mut huge = vec![b'a'; (1 << 20) + 1];
    huge.push(b'\n');
    scratch.write("traces/huge.jsonl", &huge);
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    let r = view.get("/traces/binary.jsonl");
    assert_eq!(r.status, 400, "不正 UTF-8 は 400");
    assert_eq!(r.content_type().to_ascii_lowercase(), "application/json; charset=utf-8");
    assert_not_publicly_cacheable(&r, "invalid utf8");
    assert_security_headers(&r, "invalid utf8");
    assert!(
        r.text().contains("UTF-8"),
        "理由を返す (本文: {:?})",
        r.text()
    );

    let r = view.get("/traces/huge.jsonl");
    assert_eq!(r.status, 413, "1 MiB 超の行は 413");
    assert_not_publicly_cacheable(&r, "huge line");
    assert_security_headers(&r, "huge line");

    // 壊れた入力を浴びせた後もサーバーは生きている。
    assert_eq!(view.get("/healthz").status, 200);
}

#[test]
fn path_traversal_attempts_are_rejected_without_escape() {
    let scratch = Scratch::new("traversal");
    let traces = scratch.traces();
    let sentinel = "TOPSECRET-2709-DO-NOT-SERVE";
    scratch.write("outside/secret.jsonl", sentinel.as_bytes());
    scratch.write("traces/ok.jsonl", b"{\"kind\":\"Step\"}\n");
    // ディレクトリ内から外を指すシンボリックリンク (canonicalize で弾く)。
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        scratch.root.join("outside/secret.jsonl"),
        scratch.root.join("traces/link.jsonl"),
    )
    .expect("create symlink");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let sentinel_path = scratch.root.join("outside/secret.jsonl");
    assert!(sentinel_path.exists());

    // 生のターゲット。エンコード済み / 未エンコード / バックスラッシュ / NUL /
    // 絶対パス / 二重エンコード / シンボリックリンクを一通り。
    let attempts = [
        "/traces/../outside/secret.jsonl",
        "/traces/..%2foutside%2fsecret.jsonl",
        "/traces/%2e%2e%2foutside%2fsecret.jsonl",
        "/traces/%2E%2E%2Foutside%2Fsecret.jsonl",
        "/traces/..%5coutside%5csecret.jsonl",
        "/traces/%2e%2e%5coutside%5csecret.jsonl",
        "/traces/..%00.jsonl",
        "/traces/ok.jsonl%00",
        "/traces/%2fetc%2fpasswd",
        "/traces//etc/passwd",
        "/traces/%2Fetc%2Fpasswd",
        "/traces/....//outside/secret.jsonl",
        "/traces/%252e%252e%252foutside%252fsecret.jsonl",
        "/traces/link.jsonl",
        "/traces/C:%5cwindows%5csystem32",
        "/traces/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
    ];
    for target in attempts {
        let r = view.get(target);
        assert!(
            r.status == 400 || r.status == 404,
            "GET {target} は 400/404 で拒否する (実際: {})",
            r.status
        );
        assert_not_publicly_cacheable(&r, target);
        assert_security_headers(&r, target);
        assert_no_escape_leak(&r, target, sentinel, &scratch.root);
    }

    // 正当な名前は依然として取れる (拒否が過剰になっていない)。
    let r = view.get("/traces/ok.jsonl");
    assert_eq!(r.status, 200, "正当な名前は配信する");
    assert_eq!(r.body, b"{\"kind\":\"Step\"}\n");

    // サーバーは落ちていない。
    assert_eq!(view.get("/healthz").status, 200);
}

#[test]
fn security_and_cache_headers_hold_on_replay_and_static_assets() {
    let scratch = Scratch::new("headers");
    let traces = scratch.traces();
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    // /replay は未設定なら 404 + text/plain + no-store。CSP / nosniff は付く。
    let r = view.get("/replay");
    assert_eq!(r.status, 404);
    assert!(r.content_type().to_ascii_lowercase().starts_with("text/plain"));
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_not_publicly_cacheable(&r, "/replay");
    assert_security_headers(&r, "/replay");

    // 静的アセットの MIME とキャッシュ指示は従来どおり。
    let r = view.get("/vendor/three.module.js");
    assert_eq!(r.status, 200);
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "text/javascript; charset=utf-8"
    );
    assert_eq!(r.header("cache-control"), Some("public, max-age=3600"));
    assert_security_headers(&r, "/vendor/three.module.js");

    let r = view.get("/frames.mjs");
    assert_eq!(r.status, 200);
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "text/javascript; charset=utf-8"
    );
    assert_eq!(r.header("cache-control"), Some("no-cache"));
    assert_security_headers(&r, "/frames.mjs");

    // 未知のトレース名 (404) でも同じヘッダ。
    let r = view.get("/traces/nope.jsonl");
    assert_eq!(r.status, 404);
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_security_headers(&r, "/traces/nope.jsonl");
}

/// task 5069: `/replay` の 200 応答は生テレメトリの記録そのものなので、
/// 兄弟の `/capture.bin` と同じく `no-store` で共有キャッシュ / ブラウザに
/// 残さない (旧実装は 200 だけ Cache-Control を落としていた)。バイト透過と
/// CSP / nosniff も同時に固定する。スリープに頼らず、起動 probe ののち
/// 1 リクエストで判定する。
#[test]
fn replay_200_is_no_store_and_byte_transparent() {
    let scratch = Scratch::new("replay200");
    // magic "DNTL" + version + kind + 0x00/0xff: 文字列化すると落ちるバイト列。
    let want: Vec<u8> = b"DNTL\x01\x09\x03\x00\x00\xff".to_vec();
    let rec = scratch.write("rec.bin", &want);
    let view = start_view(&[("VIEW_REPLAY", rec.display().to_string())]);

    let r = view.get("/replay");
    assert_eq!(r.status, 200, "GET /replay (configured)");
    assert_eq!(r.content_type(), "application/octet-stream");
    assert_eq!(
        r.header("cache-control"),
        Some("no-store"),
        "/replay 200 が no-store でない (共有キャッシュに記録が残り得る): {:?}",
        r.header("cache-control")
    );
    // 公開キャッシュ指示 (public / max-age) を絶対に出さない。
    let cc = r.header("cache-control").unwrap_or("").to_ascii_lowercase();
    assert!(!cc.contains("public") && !cc.contains("max-age"), "cc={cc:?}");
    assert_security_headers(&r, "/replay 200");
    assert_eq!(r.body, want, "/replay 200 がバイト透過でない");
}

#[test]
fn unset_trace_dir_is_404_and_does_not_leak_paths() {
    let view = start_view(&[]);
    for target in ["/traces", "/traces/anything.jsonl", "/traces/../x"] {
        let r = view.get(target);
        assert_eq!(r.status, 404, "GET {target} は 404 (未設定)");
        assert_not_publicly_cacheable(&r, target);
        assert_security_headers(&r, target);
        assert!(
            !r.text().contains("panicked at"),
            "GET {target} で panic を漏らさない"
        );
    }
}
