//! task 3074: denno-view `/traces` の並び順決定性・ページング境界・破損/読めない
//! トレース・空ディレクトリ・パス漏れの監査。
//!
//! denno-view はバイナリ crate なので、`view_traces_security_2956.rs` と同じ方針で
//! 本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文を
//! そのまま見る (クライアント側の URL 正規化に頼らない)。
//!
//! 見ているもの:
//!   1. 空ディレクトリは 200 + `{"traces":[]}`。存在しないディレクトリ / 通常ファイルを
//!      指す `VIEW_TRACE_DIR` は 404 の JSON エラー封筒で、内部パスを漏らさない
//!   2. 一覧の並びは作成順・readdir 順に依存せず、毎回バイト順で同一。名前は一意なので
//!      並びは完全に決定的 (同一応答を 5 回バイト比較)
//!   3. ページング用のクエリ (`limit` / `offset` / `page` / `sort` / 負数 / 巨大値) は
//!      実装されていない。付けてもしない場合とバイト単位で同じ全件一覧を返し、
//!      切り詰めも 4xx も起きない (境界の文書化)
//!   4. 名前長の上限 128 バイト: 128 は一覧・取得とも通り、129 は一覧に出ず GET は 400
//!   5. 壊れた/読めないトレース: 不正 UTF-8 は 400、1 MiB 超の行は 413、パーミッション
//!      で読めないファイル・FIFO・ディレクトリ・壊れたリンクは 404。どれも JSON で
//!      内部パスや OS エラー文字列を漏らさず、サーバーは生き続ける
//!   6. 一覧の各要素は `name` と `size` だけ。`size` は実ファイル長と一致し、本文に
//!      スクラッチの絶対パスは現れない
//!   7. 一覧と並行してファイルを作成/削除しても 5xx も panic も出さず、返る一覧は
//!      常に整列済み・重複なしの JSON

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
            "denno-view-3074-{tag}-{}-{nanos}",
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
        // 読めないファイルを作っていても、親ディレクトリの書き込み権限があれば
        // unlink できるので remove_dir_all で片付く。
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
        "os error",
    ] {
        assert!(
            !body.contains(needle),
            "{ctx}: 本文が {needle:?} を含む: {body:?}"
        );
    }
}

fn listing(body: &str) -> Vec<(String, u64)> {
    let v: serde_json::Value = serde_json::from_str(body).expect("listing is JSON");
    let arr = v["traces"].as_array().expect("traces array");
    arr.iter()
        .map(|t| {
            // 余計なフィールドを増やしていないこと (パス等の漏れ口を作らない)。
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

/// 1. 空ディレクトリは正常系。不在 / 通常ファイルを指す設定は 404 でパスを漏らさない。
#[test]
fn empty_missing_and_non_dir_trace_roots_are_bounded() {
    // 空ディレクトリ: 200 + 空配列。本文はこれ以上何も足さない。
    let scratch = Scratch::new("empty");
    let traces = scratch.traces();
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let r = view.get("/traces");
    assert_eq!(r.status, 200, "空ディレクトリの一覧は 200");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json; charset=utf-8"
    );
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_security_headers(&r, "GET /traces (empty)");
    assert_eq!(r.text(), "{\"traces\":[]}", "空一覧の本文");
    assert_no_leak(&r, "GET /traces (empty)", &scratch.root);

    // 繰り返しても同じ (空一覧に状態が混ざらない)。
    for _ in 0..3 {
        assert_eq!(view.get("/traces").text(), "{\"traces\":[]}");
    }

    // 存在しないディレクトリ。
    let missing = scratch.root.join("does-not-exist");
    let view = start_view(&[("VIEW_TRACE_DIR", missing.display().to_string())]);
    let r = view.get("/traces");
    assert_eq!(r.status, 404, "不在ディレクトリは 404");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json; charset=utf-8"
    );
    assert_not_publicly_cacheable(&r, "GET /traces (missing dir)");
    assert_security_headers(&r, "GET /traces (missing dir)");
    assert_no_leak(&r, "GET /traces (missing dir)", &scratch.root);
    let v: serde_json::Value = serde_json::from_str(&r.text()).expect("404 も JSON");
    assert!(
        v["error"]["message"].is_string() && v["error"]["type"].is_string(),
        "404 はエラー封筒: {:?}",
        r.text()
    );

    // 通常ファイルを指す設定 (read_dir が失敗する)。
    let file_root = scratch.write("not-a-dir", b"not a directory\n");
    let view = start_view(&[("VIEW_TRACE_DIR", file_root.display().to_string())]);
    for target in ["/traces", "/traces/anything.jsonl"] {
        let r = view.get(target);
        assert_eq!(r.status, 404, "GET {target}: 通常ファイルを指す設定は 404");
        assert_not_publicly_cacheable(&r, target);
        assert_security_headers(&r, target);
        assert_no_leak(&r, target, &scratch.root);
    }
    assert_eq!(view.get("/healthz").status, 200);
}

/// 2. 一覧の並びは作成順・readdir 順に依存せず、毎回バイト順で同一。
#[test]
fn listing_order_is_byte_sorted_and_repeatable() {
    let scratch = Scratch::new("order");
    let traces = scratch.traces();
    // わざと辞書順と逆順・大小混在で作る。
    let names = [
        "zz-last.jsonl",
        "mid-9.jsonl",
        "A-upper.jsonl",
        "a-lower.jsonl",
        "0001.jsonl",
        "with_underscore.jsonl",
        "with-dash.jsonl",
        "dot.in.name.jsonl",
        "trace-10.jsonl",
        "trace-2.jsonl",
        "Trace.jsonl",
        "x.jsonl",
    ];
    let mut expected: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    expected.sort();
    for (i, name) in names.iter().enumerate() {
        scratch.write(
            &format!("traces/{name}"),
            format!("{{\"i\":{i}}}\n").as_bytes(),
        );
    }
    // 一覧に出ないもの: 非 jsonl / ドットファイル / ディレクトリ / 非 ASCII 名。
    scratch.write("traces/notes.txt", b"nope\n");
    scratch.write("traces/.hidden.jsonl", b"{}\n");
    scratch.write("traces/トレース.jsonl", b"{}\n");
    std::fs::create_dir_all(traces.join("sub.jsonl")).expect("create dir entry");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let first = view.get("/traces");
    assert_eq!(first.status, 200);
    assert_security_headers(&first, "GET /traces (order)");
    let got = listing_names(&first.text());
    assert_eq!(
        got, expected,
        "jsonl の通常ファイルだけをバイト順に列挙する"
    );

    // 5 回叩いて本文がバイト一致 (readdir 順の揺れを持ち込まない)。
    for round in 0..5 {
        let r = view.get("/traces");
        assert_eq!(r.status, 200);
        assert_eq!(
            r.body, first.body,
            "round {round}: 一覧の本文がバイト単位で変わった"
        );
    }

    // size は実ファイル長と一致する。
    for (name, size) in listing(&first.text()) {
        let meta = std::fs::metadata(traces.join(&name)).expect("metadata for listed file");
        assert_eq!(size, meta.len(), "{name}: size が実ファイル長と違う");
    }

    // 一覧に出た名前はそのまま取得できる。
    for (name, _) in listing(&first.text()) {
        let r = view.get(&format!("/traces/{name}"));
        assert_eq!(r.status, 200, "GET /traces/{name}");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/x-ndjson; charset=utf-8"
        );
    }
}

/// 3. ページング用クエリは未実装。付けてもしない場合とバイト単位で同じ全件一覧。
#[test]
fn pagination_query_params_are_ignored_without_truncation() {
    let scratch = Scratch::new("paging");
    let traces = scratch.traces();
    for name in ["a.jsonl", "b.jsonl", "c.jsonl"] {
        scratch.write(&format!("traces/{name}"), b"{\"kind\":\"Step\"}\n");
    }
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    let base = view.get("/traces");
    assert_eq!(base.status, 200);
    assert_eq!(
        listing_names(&base.text()),
        vec![
            "a.jsonl".to_string(),
            "b.jsonl".to_string(),
            "c.jsonl".to_string()
        ]
    );

    let queries = [
        "?limit=0",
        "?limit=1",
        "?limit=-1",
        "?limit=abc",
        "?limit=",
        "?offset=1",
        "?offset=999999999999999999999999",
        "?limit=1&offset=2",
        "?limit=1&limit=2",
        "?page=2&per_page=1",
        "?sort=size&order=desc",
        "?cursor=zzz",
        "?limit=18446744073709551616",
    ];
    for q in queries {
        let target = format!("/traces{q}");
        let r = view.get(&target);
        assert_eq!(r.status, 200, "GET {target}: クエリは一覧を壊さない");
        assert_eq!(r.header("cache-control"), Some("no-store"));
        assert_security_headers(&r, &target);
        assert_eq!(
            r.body, base.body,
            "GET {target}: 未実装のページングは無視され、全件を同じ順で返す"
        );
        assert_no_leak(&r, &target, &scratch.root);
    }

    // 個別取得側もクエリで挙動を変えない。
    let r = view.get("/traces/a.jsonl?limit=0&offset=1");
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"{\"kind\":\"Step\"}\n");

    assert_eq!(view.get("/healthz").status, 200);
}

/// 4. 名前長の上限 128 バイト。128 は通り、129 は一覧に出ず GET は 400。
#[test]
fn trace_name_length_bound_is_128_bytes() {
    let scratch = Scratch::new("namelen");
    let traces = scratch.traces();
    let ok_name = format!("{}.jsonl", "a".repeat(122)); // 128 バイト
    let long_name = format!("{}.jsonl", "b".repeat(123)); // 129 バイト
    assert_eq!(ok_name.len(), 128);
    assert_eq!(long_name.len(), 129);
    scratch.write(&format!("traces/{ok_name}"), b"{\"ok\":1}\n");
    scratch.write(&format!("traces/{long_name}"), b"{\"long\":1}\n");

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    let r = view.get("/traces");
    assert_eq!(r.status, 200);
    assert_eq!(
        listing_names(&r.text()),
        vec![ok_name.clone()],
        "129 バイトの名前は一覧に出さない"
    );

    let r = view.get(&format!("/traces/{ok_name}"));
    assert_eq!(r.status, 200, "128 バイトの名前は取得できる");
    assert_eq!(r.body, b"{\"ok\":1}\n");

    let r = view.get(&format!("/traces/{long_name}"));
    assert_eq!(r.status, 400, "129 バイトの名前は 400");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json; charset=utf-8"
    );
    assert_not_publicly_cacheable(&r, "long name");
    assert_security_headers(&r, "long name");
    assert_no_leak(&r, "long name", &scratch.root);

    // 極端に長い名前も同じく 400 で、本文は短い。
    let huge_name = format!("{}.jsonl", "c".repeat(4096));
    let r = view.get(&format!("/traces/{huge_name}"));
    assert_eq!(r.status, 400);
    assert!(
        r.body.len() < 512,
        "エラー本文に名前を echo しない (実際 {} バイト)",
        r.body.len()
    );
    assert!(
        !r.text().contains(&"c".repeat(64)),
        "エラー本文に入力名を反射しない"
    );

    assert_eq!(view.get("/healthz").status, 200);
}

/// 5. 壊れた / 読めない / 特殊なトレースは JSON で拒否し、パスも OS エラーも漏らさない。
#[test]
fn corrupted_and_unreadable_traces_are_rejected_cleanly() {
    let scratch = Scratch::new("corrupt");
    let traces = scratch.traces();
    scratch.write("traces/ok.jsonl", b"{\"kind\":\"Step\"}\n");
    // 不正 UTF-8。
    scratch.write("traces/binary.jsonl", &[0xff, 0xfe, 0x00, 0x0a]);
    // 1 MiB + 1 バイトの 1 行 (改行なし)。
    let mut huge = vec![b'a'; (1 << 20) + 1];
    huge.push(b'\n');
    scratch.write("traces/huge.jsonl", &huge);
    // ディレクトリ (名前は *.jsonl)。
    std::fs::create_dir_all(traces.join("dir.jsonl")).expect("create dir entry");
    // 壊れたシンボリックリンク。
    #[cfg(unix)]
    std::os::unix::fs::symlink(scratch.root.join("gone.jsonl"), traces.join("broken.jsonl"))
        .expect("create broken symlink");
    // FIFO。読むと永久にブロックするので、メタデータ判定で 404 になることを確かめる。
    #[cfg(unix)]
    {
        let fifo = traces.join("pipe.jsonl");
        let st = Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("run mkfifo");
        assert!(st.success(), "mkfifo が失敗した");
    }
    // 読めない通常ファイル。
    let unreadable = scratch.write("traces/locked.jsonl", b"{\"kind\":\"Step\"}\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 000");
    }
    // 自分が読めてしまう環境 (root 実行など) では、読めない前提の検査を飛ばす。
    let unreadable_is_unreadable = std::fs::read(&unreadable).is_err();

    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);

    // 一覧は通常ファイルの .jsonl だけ。ディレクトリ / リンク / FIFO は出さない。
    let r = view.get("/traces");
    assert_eq!(r.status, 200);
    let names = listing_names(&r.text());
    for absent in ["dir.jsonl", "broken.jsonl", "pipe.jsonl"] {
        assert!(
            !names.contains(&absent.to_string()),
            "{absent} は一覧に出さない (実際: {names:?})"
        );
    }
    for present in ["ok.jsonl", "binary.jsonl", "huge.jsonl", "locked.jsonl"] {
        assert!(
            names.contains(&present.to_string()),
            "{present} は一覧に出る (実際: {names:?})"
        );
    }
    assert_no_leak(&r, "GET /traces (corrupt)", &scratch.root);

    // 不正 UTF-8 は 400。
    let r = view.get("/traces/binary.jsonl");
    assert_eq!(r.status, 400, "不正 UTF-8 は 400");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json; charset=utf-8"
    );
    assert_not_publicly_cacheable(&r, "invalid utf8");
    assert_security_headers(&r, "invalid utf8");
    assert!(r.text().contains("UTF-8"), "理由を返す: {:?}", r.text());
    assert_no_leak(&r, "invalid utf8", &scratch.root);

    // 1 MiB 超の行は 413。
    let r = view.get("/traces/huge.jsonl");
    assert_eq!(r.status, 413, "1 MiB 超の行は 413");
    assert_not_publicly_cacheable(&r, "huge line");
    assert_security_headers(&r, "huge line");
    assert!(r.text().contains("1 MiB"), "上限を伝える: {:?}", r.text());
    assert_no_leak(&r, "huge line", &scratch.root);

    // ディレクトリ / 壊れたリンク / FIFO は 404。FIFO はブロックせず即応答する。
    for target in [
        "/traces/dir.jsonl",
        "/traces/broken.jsonl",
        "/traces/pipe.jsonl",
    ] {
        let started = Instant::now();
        let r = view.get(target);
        assert_eq!(r.status, 404, "GET {target} は 404");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "GET {target} が {target} でブロックした"
        );
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/json; charset=utf-8"
        );
        assert_not_publicly_cacheable(&r, target);
        assert_security_headers(&r, target);
        assert_no_leak(&r, target, &scratch.root);
    }

    // 読めないファイルは 404 (存在の手掛かりも増やさない)。
    let r = view.get("/traces/locked.jsonl");
    if unreadable_is_unreadable {
        assert_eq!(r.status, 404, "読めないファイルは 404");
        assert_not_publicly_cacheable(&r, "unreadable");
        assert_security_headers(&r, "unreadable");
        assert_no_leak(&r, "unreadable", &scratch.root);
    } else {
        // 読める環境では「内容を返す」以外の異常応答をしないことだけ固定する。
        assert!(
            r.status == 200 || r.status == 404,
            "読める環境では 200/404 のみ (実際: {})",
            r.status
        );
    }

    // 一通り叩いた後もサーバーは生きており、正常なトレースは取れる。
    assert_eq!(view.get("/healthz").status, 200);
    let r = view.get("/traces/ok.jsonl");
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"{\"kind\":\"Step\"}\n");
}

/// 6. 一覧と並行してファイルを作成/削除しても 5xx も panic も出さない。
#[test]
fn listing_stays_consistent_under_concurrent_churn() {
    let scratch = Scratch::new("churn");
    let traces = scratch.traces();
    let view = start_view(&[("VIEW_TRACE_DIR", traces.display().to_string())]);
    let addr = Arc::new(view.addr());
    let stop = Arc::new(AtomicBool::new(false));
    let bad = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

    let mut readers = Vec::new();
    for _ in 0..4 {
        let addr = Arc::clone(&addr);
        let stop = Arc::clone(&stop);
        let bad = Arc::clone(&bad);
        readers.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let r = request(&addr, "GET", "/traces");
                if r.status != 200 {
                    bad.lock().unwrap().push(format!("status {}", r.status));
                    continue;
                }
                let text = r.text();
                let v: serde_json::Value = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        bad.lock().unwrap().push(format!("bad json: {e}"));
                        continue;
                    }
                };
                let arr = match v["traces"].as_array() {
                    Some(a) => a,
                    None => {
                        bad.lock().unwrap().push("no traces array".to_string());
                        continue;
                    }
                };
                let mut prev: Option<String> = None;
                for t in arr {
                    let name = match t["name"].as_str() {
                        Some(n) => n.to_string(),
                        None => {
                            bad.lock().unwrap().push("entry without name".to_string());
                            continue;
                        }
                    };
                    if let Some(p) = &prev {
                        if *p >= name {
                            bad.lock()
                                .unwrap()
                                .push(format!("unsorted or duplicate: {p} -> {name}"));
                        }
                    }
                    prev = Some(name);
                }
                for needle in ["panicked at", "RUST_BACKTRACE"] {
                    if text.contains(needle) {
                        bad.lock().unwrap().push(format!("leak {needle}"));
                    }
                }
            }
        }));
    }

    for round in 0..30 {
        let name = format!("churn-{round:03}.jsonl");
        scratch.write(&format!("traces/{name}"), b"{\"kind\":\"Step\"}\n");
        std::thread::sleep(Duration::from_millis(3));
        if round % 2 == 0 {
            let _ = std::fs::remove_file(traces.join(&name));
        }
    }
    std::thread::sleep(Duration::from_millis(50));
    stop.store(true, Ordering::Relaxed);
    for h in readers {
        h.join().expect("reader thread");
    }

    let bad = bad.lock().unwrap();
    assert!(bad.is_empty(), "並行一覧で不正な応答: {bad:?}");

    // 最終状態は決定的: 偶数ラウンドは消してあるので 15 件。
    let r = view.get("/traces");
    assert_eq!(r.status, 200);
    let names = listing_names(&r.text());
    assert_eq!(names.len(), 15, "残っているトレース数 (実際: {names:?})");
    let mut sorted = names.clone();
    sorted.sort();
    assert_eq!(names, sorted, "最終一覧もバイト順");
    assert_eq!(view.get("/healthz").status, 200);
}
