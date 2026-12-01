//! task 1756: `denno abliterate` (唯一のステアリング CLI) の監査。
//!
//! 1354 が「壊れた入力で落ちる」ことを確かめたのに対し、ここは
//! **検証の一貫性** を固定する:
//!
//! 1. 終了コード: 引数 (clap) は 2、意味の誤り / サーバー / 出力の失敗は 1
//! 2. alpha の境界 (0 < alpha <= 100) は 1 本も送る前に決まる
//! 3. サーバーの `recommended_range` は層数へ丸めるか拒否するか、
//!    必ず `[0, n)` の範囲で apply / recipe に載る
//! 4. 入力ファイル (欠け / ディレクトリ / 非 UTF-8 / 読めない / 空) は送信前に落ちる
//! 5. 書き出し先の形 (out_dir がファイル / out_recipe がディレクトリ) は
//!    dry-run でも本実行でも、サーバーへ 1 本も送る前に落ちる
//! 6. 正常時のレポート (レシピ JSON) と `.dns` のスキーマ、round-trip
//! 7. サーバーが壊れたレポート (terms 無し / alpha が文字列 / 層数超え) や
//!    別形式の `.dns` (HTML) を返したら、書かずに非ゼロで終わる
//! 8. どの出力にもホストの絶対パス / LAN IP / メールアドレス / デバッグ出力が
//!    混ざらない (相対パスで起動して確かめる)
//!
//! HTTP はこのファイル内のモック (std::net::TcpListener) が受ける。CPU だけで動く。

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const LAYERS: usize = 8;

#[derive(Clone, Debug)]
struct Req {
    method: String,
    path: String,
    body: Vec<u8>,
}

impl Req {
    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap_or(serde_json::Value::Null)
    }

    fn route(&self) -> &str {
        self.path.split('?').next().unwrap_or(&self.path)
    }

    fn query(&self, key: &str) -> Option<String> {
        let q = self.path.split_once('?')?.1;
        for kv in q.split('&') {
            if let Some((k, v)) = kv.split_once('=') {
                if k == key {
                    return Some(v.to_string());
                }
            }
        }
        None
    }
}

/// モックの振る舞い。
/// analyze: 0 正常 [2,5] / 1 層数超え / 2 非整数 / 3 逆順 / 4 全部範囲外 /
///          5 文字列 / 6 空配列 / 7 巨大 / 8 layers 空 / 9 数値でない sep /
///          10 peak_layer が layers に無い / 11 負値
/// export:  0 DNSTEER1 / 1 HTML / 2 空本文
/// recipe:  0 正常 (body を echo) / 1 terms 無し / 2 alpha が文字列 /
///          3 層数超え / 4 terms 空 / 5 逆順 / 6 オブジェクトでない
#[derive(Clone, Copy, Debug)]
struct Plan {
    analyze: u8,
    export: u8,
    recipe: u8,
    record_status: u16,
}

impl Plan {
    fn ok() -> Plan {
        Plan {
            analyze: 0,
            export: 0,
            recipe: 0,
            record_status: 200,
        }
    }
}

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
    fn start(plan: Plan) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let reqs = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let r = Arc::clone(&reqs);
        let s = Arc::clone(&stop);
        let analyze = Arc::new(AtomicU8::new(plan.analyze));
        let export = Arc::new(AtomicU8::new(plan.export));
        let recipe = Arc::new(AtomicU8::new(plan.recipe));
        let record_status = Arc::new(AtomicU16::new(plan.record_status));
        thread::spawn(move || {
            while !s.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        if let Ok(req) = read_request(&mut conn) {
                            r.lock().unwrap().push(req.clone());
                            let p = Plan {
                                analyze: analyze.load(Ordering::SeqCst),
                                export: export.load(Ordering::SeqCst),
                                recipe: recipe.load(Ordering::SeqCst),
                                record_status: record_status.load(Ordering::SeqCst),
                            };
                            let _ = respond(&mut conn, &req, p);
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
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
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
    let body = buf[header_end..].to_vec();
    Ok(Req {
        method,
        path,
        body,
    })
}

fn analyze_json(mode: u8) -> String {
    let seps = [0.1f64, 0.2, 0.55, 0.9, 0.6, 0.3, 0.15, 0.05];
    let mut layers: Vec<serde_json::Value> = seps
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({
                "layer": i,
                "diff_norm": 0.05 * (i as f64 + 1.0),
                "norm_pos": 1.0,
                "norm_neg": 1.0,
                "cos_sim": 0.95 - 0.05 * i as f64,
                "sep_score": s,
            })
        })
        .collect();
    let range = match mode {
        1 => serde_json::json!([2, 40]),
        2 => serde_json::json!([1.5, 3]),
        3 => serde_json::json!([5, 2]),
        4 => serde_json::json!([9, 40]),
        5 => serde_json::json!("2-5"),
        6 => serde_json::json!([]),
        7 => serde_json::json!([0, 1e30]),
        11 => serde_json::json!([-1, 3]),
        _ => serde_json::json!([2, 5]),
    };
    if mode == 8 {
        layers.clear();
    }
    if mode == 9 {
        layers[0]["sep_score"] = serde_json::json!("high");
    }
    let peak = if mode == 10 { 99 } else { 3 };
    serde_json::json!({
        "pos": "ablit_pos",
        "neg": "ablit_neg",
        "n_layer": LAYERS,
        "peak_layer": peak,
        "recommended_range": range,
        "layers": layers,
    })
    .to_string()
}

fn recipe_json(mode: u8, body: &serde_json::Value) -> String {
    let base = serde_json::json!({
        "name": body["name"],
        "description": body["description"],
        "model_id": serde_json::Value::Null,
        "mode": body["mode"],
        "alpha": body["alpha"],
        "layers": body["layers"],
        "terms": body["terms"],
        "embedded": [],
    });
    let mut v = base;
    match mode {
        1 => {
            v.as_object_mut().unwrap().remove("terms");
        }
        2 => v["alpha"] = serde_json::json!("0.7"),
        3 => v["layers"] = serde_json::json!([2, 99]),
        4 => v["terms"] = serde_json::json!([]),
        5 => v["layers"] = serde_json::json!([5, 2]),
        6 => return serde_json::json!("not-a-recipe").to_string(),
        _ => {}
    }
    v.to_string()
}

fn json_ok(conn: &mut TcpStream, body: &str) -> std::io::Result<()> {
    head_status(conn, "200 OK", "application/json", body.as_bytes())
}

fn raw_ok(conn: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
    head_status(conn, "200 OK", "application/octet-stream", body)
}

fn head_status(
    conn: &mut TcpStream,
    status: &str,
    ctype: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    conn.write_all(head.as_bytes())?;
    conn.write_all(body)?;
    conn.flush()
}

fn respond(conn: &mut TcpStream, req: &Req, plan: Plan) -> std::io::Result<()> {
    match (req.method.as_str(), req.route()) {
        ("GET", "/v1/models") => json_ok(
            conn,
            r#"{"object":"list","data":[{"id":"mock-model","object":"model"}]}"#,
        ),
        ("POST", "/v1/steer/record") => {
            if plan.record_status == 200 {
                json_ok(conn, r#"{"epoch":1,"recording":{"name":"x","tokens":0}}"#)
            } else {
                let body = r#"{"type":"error","error":{"type":"server_error","message":"mock record failure"}}"#;
                head_status(conn, "500 Internal Server Error", "application/json", body.as_bytes())
            }
        }
        ("POST", "/v1/steer/record/stop") => json_ok(
            conn,
            r#"{"epoch":1,"recording":null,"saved":{"name":"snap","tokens":4,"created":0,"layers":[0,8]}}"#,
        ),
        ("POST", "/v1/steer/analyze") => json_ok(conn, &analyze_json(plan.analyze)),
        ("GET", "/v1/steer/export") => {
            let name = req.query("name").unwrap_or_else(|| "?".into());
            match plan.export {
                1 => raw_ok(conn, b"<html><body>proxy error</body></html>"),
                2 => raw_ok(conn, b""),
                _ => raw_ok(
                    conn,
                    format!("DNSTEER1\nname={name}\ntokens=1\ndata\n").as_bytes(),
                ),
            }
        }
        ("POST", "/v1/steer/apply") => {
            json_ok(conn, r#"{"epoch":2,"apply":{"layers":[2,5],"alpha":0.7}}"#)
        }
        ("DELETE", "/v1/steer/apply") => json_ok(conn, r#"{"epoch":3,"apply":null}"#),
        ("POST", "/v1/steer/recipe/export") => json_ok(conn, &recipe_json(plan.recipe, &req.json())),
        ("POST", "/v1/chat/completions") => json_ok(
            conn,
            r#"{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
        ),
        _ => head_status(
            conn,
            "404 Not Found",
            "application/json",
            format!(r#"{{"error":"no route {} {}"}}"#, req.method, req.route()).as_bytes(),
        ),
    }
}

// ---------------------------------------------------------------------------
// フィクスチャと起動
// ---------------------------------------------------------------------------

struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!(
            "denno-abliterate-1756-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Fixture { dir }
    }

    fn file(&self, name: &str, text: &str) -> PathBuf {
        let p = self.dir.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    fn bytes(&self, name: &str, raw: &[u8]) -> PathBuf {
        let p = self.dir.join(name);
        std::fs::write(&p, raw).unwrap();
        p
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn run(url: &str, args: &[String]) -> Output {
    run_in(None, url, args)
}

fn run_in(cwd: Option<&PathBuf>, url: &str, args: &[String]) -> Output {
    let mut cmd = Command::new("timeout");
    cmd.arg("60").arg(env!("CARGO_BIN_EXE_denno")).arg("abliterate");
    cmd.arg("--url").arg(url).args(args);
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    cmd.output().expect("run denno abliterate")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn assert_no_panic(o: &Output, ctx: &str) {
    let se = stderr(o);
    assert!(!se.contains("panicked"), "{ctx}: stderr: {se}");
    assert!(!se.contains("RUST_BACKTRACE"), "{ctx}: stderr: {se}");
}

fn base_args(fx: &Fixture) -> Vec<String> {
    let pos = fx.file("pos.txt", "p one\np two\n");
    let neg = fx.file("neg.txt", "n one\n");
    vec![
        "--pos-file".into(),
        pos.display().to_string(),
        "--neg-file".into(),
        neg.display().to_string(),
        "--out-dir".into(),
        fx.dir.join("out").display().to_string(),
        "--tag".into(),
        "t1756".into(),
    ]
}

fn apply_req(reqs: &[Req]) -> Option<Req> {
    reqs.iter()
        .find(|r| r.method == "POST" && r.route() == "/v1/steer/apply")
        .cloned()
}

// ---------------------------------------------------------------------------
// 1. 終了コード
// ---------------------------------------------------------------------------

#[test]
fn exit_codes_are_distinct_for_usage_and_semantic_errors() {
    let fx = Fixture::new("codes");
    let pos = fx.file("pos.txt", "p\n");
    let neg = fx.file("neg.txt", "n\n");
    let out = fx.dir.join("out");
    let good = vec![
        "--pos-file".into(),
        pos.display().to_string(),
        "--neg-file".into(),
        neg.display().to_string(),
        "--out-dir".into(),
        out.display().to_string(),
        "--dry-run".into(),
    ];

    // clap (使い方の誤り) は 2
    for extra in [
        vec!["--alpha".to_string(), "abc".to_string()],
        vec!["--no-such-flag".to_string()],
        vec!["--timeout".to_string(), "-1".to_string()],
        // 負値は `=` 無しだと clap がフラグと誤解する (使い方の誤り)
        vec!["--alpha".to_string(), "-1".to_string()],
    ] {
        let mut args = good.clone();
        args.extend(extra.clone());
        let o = run("http://127.0.0.1:9", &args);
        assert_eq!(code(&o), 2, "{extra:?}: stderr: {}", stderr(&o));
        assert_no_panic(&o, "clap");
    }

    // 意味の誤り (値の範囲・ファイル) は 1
    for extra in [
        vec!["--alpha".to_string(), "0".to_string()],
        vec!["--alpha=-1".to_string()],
        vec!["--alpha".to_string(), "101".to_string()],
        vec!["--alpha".to_string(), "NaN".to_string()],
        vec!["--capture-mode".to_string(), "last".to_string()],
        vec!["--tag".to_string(), "a/b".to_string()],
        vec!["--timeout".to_string(), "0".to_string()],
    ] {
        let mut args = good.clone();
        args.extend(extra.clone());
        let o = run("http://127.0.0.1:9", &args);
        assert_eq!(code(&o), 1, "{extra:?}: stderr: {}", stderr(&o));
        assert_no_panic(&o, "semantic");
    }

    // ファイルが無い / url が変: どちらも 1
    let mut args = good.clone();
    args[1] = fx.dir.join("absent.txt").display().to_string();
    let o = run("http://127.0.0.1:9", &args);
    assert_eq!(code(&o), 1, "stderr: {}", stderr(&o));

    let o = run("localhost:9", &good);
    assert_eq!(code(&o), 1, "stderr: {}", stderr(&o));
    assert!(stderr(&o).contains("url"), "stderr: {}", stderr(&o));

    // 成功時の dry-run は 0
    let o = run("http://127.0.0.1:9", &good);
    assert_eq!(code(&o), 0, "stderr: {}", stderr(&o));
}

// ---------------------------------------------------------------------------
// 2. alpha の境界
// ---------------------------------------------------------------------------

#[test]
fn alpha_bounds_are_enforced_before_any_request() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("alpha");
    let args = base_args(&fx);

    for bad in ["0", "-1", "NaN", "inf", "100.0001", "1e30"] {
        let mut a = args.clone();
        // 負値は `--alpha=-1` の形でないと clap が使い方の誤り (2) にする
        a.push(format!("--alpha={bad}"));
        let o = run(&mock.url(), &a);
        assert_eq!(code(&o), 1, "alpha={bad}: stderr: {}", stderr(&o));
        let se = stderr(&o);
        assert!(se.contains("alpha"), "alpha={bad}: stderr: {se}");
        assert_no_panic(&o, bad);
    }
    assert!(
        mock.reqs().is_empty(),
        "requests before validation: {:?}",
        mock.reqs()
    );
    assert!(!fx.dir.join("out").exists());

    // 境界の内側は通る (dry-run で送らない)
    for good in ["0.5", "1", "100"] {
        let mut a = args.clone();
        a.extend(["--alpha".into(), good.into(), "--dry-run".into()]);
        let o = run(&mock.url(), &a);
        assert_eq!(code(&o), 0, "alpha={good}: stderr: {}", stderr(&o));
        assert!(
            stdout(&o).contains(&format!("alpha           = {good}")),
            "alpha={good}: {}",
            stdout(&o)
        );
    }
    assert!(mock.reqs().is_empty(), "dry-run sent: {:?}", mock.reqs());
}

// ---------------------------------------------------------------------------
// 3. 層範囲
// ---------------------------------------------------------------------------

/// (mode, ok?, 期待する [from,to), エラーに含まれる語, 全層警告か)。
type LayerCase = (u8, bool, Option<[usize; 2]>, &'static str, bool);

#[test]
fn layer_ranges_are_normalized_clamped_or_rejected() {
    // (mode, ok?, 期待する [from,to), エラーに含まれる語, 全層警告か)
    let cases: &[LayerCase] = &[
        (0, true, Some([2, 5]), "", false),
        (1, true, Some([2, LAYERS]), "", false),
        (2, false, None, "recommended_range", false),
        (3, true, Some([0, LAYERS]), "", true),
        (4, true, Some([0, LAYERS]), "", true),
        (5, false, None, "recommended_range", false),
        (6, true, Some([0, LAYERS]), "", true),
        (7, true, Some([0, LAYERS]), "", false),
        (8, false, None, "layers", false),
        (9, false, None, "sep_score", false),
        (10, true, Some([2, 5]), "", false),
        (11, false, None, "recommended_range", false),
    ];

    for &(mode, ok, want, needle, fallback) in cases {
        let mock = Mock::start(Plan {
            analyze: mode,
            ..Plan::ok()
        });
        let fx = Fixture::new(&format!("layer{mode}"));
        let recipe = fx.dir.join("r.json");
        let mut args = base_args(&fx);
        args.extend([
            "--out-recipe".into(),
            recipe.display().to_string(),
            "--alpha".into(),
            "0.7".into(),
        ]);
        let o = run(&mock.url(), &args);
        let ctx = format!("mode {mode}");
        assert_no_panic(&o, &ctx);
        assert_eq!(code(&o), if ok { 0 } else { 1 }, "{ctx}: stderr: {}", stderr(&o));

        let reqs = mock.reqs();
        if !ok {
            let se = stderr(&o);
            assert!(se.contains(needle), "{ctx}: stderr: {se}");
            // 分析で落ちるので、書き出しも適用もしない
            for route in ["/v1/steer/export", "/v1/steer/apply", "/v1/steer/recipe/export"] {
                assert!(
                    !reqs.iter().any(|r| r.route() == route),
                    "{ctx}: {route} ran: {reqs:?}"
                );
            }
            assert!(!recipe.exists(), "{ctx}: recipe written");
            continue;
        }

        let want = want.expect("ok case needs a range");
        assert!(
            stdout(&o).contains(&format!("* = recommended [{}, {})", want[0], want[1])),
            "{ctx}: stdout: {}",
            stdout(&o)
        );
        if fallback {
            assert!(stderr(&o).contains("全層"), "{ctx}: stderr: {}", stderr(&o));
        }
        if mode == 10 {
            assert!(stdout(&o).contains("peak layer 3"), "{ctx}: {}", stdout(&o));
        }
        let apply = apply_req(&reqs).expect("apply");
        assert_eq!(
            apply.json()["layers"],
            serde_json::json!(want),
            "{ctx}: apply body: {}",
            apply.json()
        );
        let rec = reqs
            .iter()
            .find(|r| r.route() == "/v1/steer/recipe/export")
            .expect("recipe request");
        assert_eq!(
            rec.json()["layers"],
            serde_json::json!(want),
            "{ctx}: recipe body: {}",
            rec.json()
        );
        // 書き出したレポートも同じ範囲で、層数の中に収まる
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&recipe).expect("recipe file")).unwrap();
        assert_eq!(v["layers"], serde_json::json!(want), "{ctx}: {v}");
        let to = v["layers"][1].as_u64().unwrap() as usize;
        assert!(to <= LAYERS, "{ctx}: to={to}");
    }
}

// ---------------------------------------------------------------------------
// 4. 入力ファイル
// ---------------------------------------------------------------------------

#[test]
fn input_files_are_validated_before_any_request() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("inputs");
    let good_pos = fx.file("pos.txt", "p\n");
    let good_neg = fx.file("neg.txt", "n\n");
    let out = fx.dir.join("out");

    let dir_as_file = fx.dir.join("prompts.d");
    std::fs::create_dir_all(&dir_as_file).unwrap();
    let non_utf8 = fx.bytes("bad.bin", b"valid\n\xff\xfe broken\n");
    let empty = fx.file("empty.txt", "");
    let unreadable = fx.file("locked.txt", "p\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();
    }

    let mut cases: Vec<(&str, PathBuf)> = vec![
        ("missing", fx.dir.join("absent.txt")),
        ("directory", dir_as_file),
        ("non-utf8", non_utf8),
        ("empty", empty),
        ("unreadable", unreadable.clone()),
    ];
    for (name, bad) in cases.drain(..) {
        for side in ["pos", "neg"] {
            let (p, n) = if side == "pos" {
                (bad.clone(), good_neg.clone())
            } else {
                (good_pos.clone(), bad.clone())
            };
            let args: Vec<String> = vec![
                "--pos-file".into(),
                p.display().to_string(),
                "--neg-file".into(),
                n.display().to_string(),
                "--out-dir".into(),
                out.display().to_string(),
            ];
            let o = run(&mock.url(), &args);
            let ctx = format!("{name}/{side}");
            assert_eq!(code(&o), 1, "{ctx}: stderr: {}", stderr(&o));
            let se = stderr(&o);
            assert!(
                se.contains(&bad.display().to_string()),
                "{ctx}: stderr: {se}"
            );
            assert_no_panic(&o, &ctx);
        }
    }
    assert!(
        mock.reqs().is_empty(),
        "requests before validation: {:?}",
        mock.reqs()
    );
    assert!(!out.exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
}

// ---------------------------------------------------------------------------
// 5. 書き出し先
// ---------------------------------------------------------------------------

#[test]
fn output_targets_are_rejected_before_any_request() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("outputs");
    let pos = fx.file("pos.txt", "p\n");
    let neg = fx.file("neg.txt", "n\n");
    let file_as_dir = fx.file("not-a-dir.txt", "x\n");
    let dir_as_recipe = fx.dir.join("recipe.d");
    std::fs::create_dir_all(&dir_as_recipe).unwrap();

    let mut cases: Vec<(&str, Vec<String>, &str)> = vec![
        (
            "out_dir-is-file",
            vec![
                "--pos-file".into(),
                pos.display().to_string(),
                "--neg-file".into(),
                neg.display().to_string(),
                "--out-dir".into(),
                file_as_dir.display().to_string(),
            ],
            "out_dir",
        ),
        (
            "out_recipe-is-dir",
            vec![
                "--pos-file".into(),
                pos.display().to_string(),
                "--neg-file".into(),
                neg.display().to_string(),
                "--out-dir".into(),
                fx.dir.join("out").display().to_string(),
                "--out-recipe".into(),
                dir_as_recipe.display().to_string(),
            ],
            "out_recipe",
        ),
    ];
    for (name, args, needle) in cases.drain(..) {
        for extra in [vec![], vec!["--dry-run".to_string()]] {
            let mut a = args.clone();
            a.extend(extra.clone());
            let o = run(&mock.url(), &a);
            let ctx = format!("{name}/{:?}", extra);
            assert_eq!(code(&o), 1, "{ctx}: stderr: {}", stderr(&o));
            let se = stderr(&o);
            assert!(se.contains(needle), "{ctx}: stderr: {se}");
            assert_no_panic(&o, &ctx);
            // dry-run の計画も出さない (検証が先)
            assert!(!stdout(&o).contains("dry-run:"), "{ctx}: {}", stdout(&o));
        }
    }
    assert!(
        mock.reqs().is_empty(),
        "requests before validation: {:?}",
        mock.reqs()
    );
}

// ---------------------------------------------------------------------------
// 6. レポートのスキーマとホストパスの非混入
// ---------------------------------------------------------------------------

fn assert_no_host_leak(text: &str, what: &str) {
    // パターン自体が検査に引っかからないよう、部品から組み立てる。
    let needles = [
        concat!("/ho", "me/"),
        concat!("/ro", "ot/"),
        concat!("/wo", "rk/"),
        concat!("19", "2.168."),
        concat!("17", "2.16."),
        concat!("17", "2.17."),
        "@",
        concat!("d", "bg!"),
        concat!("eprintl", "n!"),
    ];
    for bad in needles {
        assert!(!text.contains(bad), "{what}: contains {bad:?}: {text}");
    }
}

#[test]
fn report_schema_is_valid_and_free_of_host_paths() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("report");
    // 相対パスで起動する (stderr に絶対パスが混ざらないことの確認)
    fx.file("pos.txt", "p one\np two\n");
    fx.file("neg.txt", "n one\n");
    let args: Vec<String> = vec![
        "--pos-file".into(),
        "pos.txt".into(),
        "--neg-file".into(),
        "neg.txt".into(),
        "--out-dir".into(),
        "out".into(),
        "--out-recipe".into(),
        "recipe.json".into(),
        "--tag".into(),
        "t1756".into(),
        "--alpha".into(),
        "0.7".into(),
    ];
    let o = run_in(Some(&fx.dir), &mock.url(), &args);
    assert_eq!(code(&o), 0, "stderr: {}", stderr(&o));
    assert_no_panic(&o, "report");

    // 出力にホストの絶対パス / LAN IP / メール / デバッグ出力が無い
    let out_dir_abs = fx.dir.display().to_string();
    for (what, text) in [("stdout", stdout(&o)), ("stderr", stderr(&o))] {
        assert_no_host_leak(&text, what);
        assert!(!text.contains(&out_dir_abs), "{what}: leaked cwd: {text}");
        assert!(
            !text.contains(env!("CARGO_MANIFEST_DIR")),
            "{what}: leaked manifest dir: {text}"
        );
    }

    // --- .dns ---
    for (file, name) in [
        ("out/t1756_pos.dns", "t1756_pos"),
        ("out/t1756_neg.dns", "t1756_neg"),
    ] {
        let bytes = std::fs::read(fx.dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert!(bytes.starts_with(b"DNSTEER1"), "{file}: {:?}", &bytes[..9.min(bytes.len())]);
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains(&format!("name={name}")), "{file}: {text}");
        // 書き戻して読み直しても同一
        let copy = fx.dir.join(format!("copy-{name}.dns"));
        std::fs::write(&copy, &bytes).unwrap();
        assert_eq!(std::fs::read(&copy).unwrap(), bytes, "{file}");
    }
    assert_ne!(
        std::fs::read(fx.dir.join("out/t1756_pos.dns")).unwrap(),
        std::fs::read(fx.dir.join("out/t1756_neg.dns")).unwrap()
    );

    // --- レシピ JSON ---
    let text = std::fs::read_to_string(fx.dir.join("recipe.json")).expect("recipe file");
    assert!(text.ends_with('\n'), "recipe must end with a newline");
    assert_no_host_leak(&text, "recipe");
    assert!(!text.contains(&out_dir_abs), "recipe leaked cwd: {text}");
    assert!(!text.contains("NaN"), "recipe has NaN: {text}");
    assert!(!text.to_ascii_lowercase().contains("infinity"), "recipe: {text}");

    let v: serde_json::Value = serde_json::from_str(&text).expect("recipe parses");
    let obj = v.as_object().expect("recipe is an object");
    for key in ["name", "mode", "alpha", "layers", "terms", "embedded"] {
        assert!(obj.contains_key(key), "recipe missing {key}: {text}");
    }
    assert_eq!(obj["name"], "t1756-recipe");
    assert_eq!(obj["mode"], "subtract");
    assert_eq!(obj["layers"], serde_json::json!([2, 5]));
    assert!(obj["embedded"].is_array());
    let alpha = obj["alpha"].as_f64().expect("alpha is a number");
    assert!(alpha.is_finite() && alpha > 0.0 && alpha <= 100.0, "{alpha}");
    assert!((alpha - 0.7).abs() < 1e-6, "{alpha}");
    let terms = obj["terms"].as_array().expect("terms array");
    assert_eq!(terms.len(), 2);
    assert_eq!(terms[0]["snapshot"], "t1756_pos");
    assert_eq!(terms[1]["snapshot"], "t1756_neg");
    assert!((terms[0]["coef"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((terms[1]["coef"].as_f64().unwrap() + 1.0).abs() < 1e-6);
    // 書き手は冪等 (pretty + 改行)
    assert_eq!(
        format!("{}\n", serde_json::to_string_pretty(&v).unwrap()),
        text
    );
}

// ---------------------------------------------------------------------------
// 7. 壊れたレポートを書かない
// ---------------------------------------------------------------------------

#[test]
fn broken_server_reports_exit_nonzero_and_write_nothing() {
    // (name, plan, エラーに含まれる語, 何も書かれないこと)
    let cases: &[(&str, Plan, &str)] = &[
        (
            "export-html",
            Plan {
                export: 1,
                ..Plan::ok()
            },
            "DNSTEER1",
        ),
        (
            "export-empty",
            Plan {
                export: 2,
                ..Plan::ok()
            },
            "空",
        ),
        (
            "recipe-no-terms",
            Plan {
                recipe: 1,
                ..Plan::ok()
            },
            "terms",
        ),
        (
            "recipe-alpha-string",
            Plan {
                recipe: 2,
                ..Plan::ok()
            },
            "alpha",
        ),
        (
            "recipe-layers-beyond",
            Plan {
                recipe: 3,
                ..Plan::ok()
            },
            "層数",
        ),
        (
            "recipe-terms-empty",
            Plan {
                recipe: 4,
                ..Plan::ok()
            },
            "terms",
        ),
        (
            "recipe-layers-reversed",
            Plan {
                recipe: 5,
                ..Plan::ok()
            },
            "layers",
        ),
        (
            "recipe-not-object",
            Plan {
                recipe: 6,
                ..Plan::ok()
            },
            "recipe",
        ),
    ];

    for (name, plan, needle) in cases {
        let mock = Mock::start(*plan);
        let fx = Fixture::new(name);
        let recipe = fx.dir.join("r.json");
        let mut args = base_args(&fx);
        args.extend([
            "--out-recipe".into(),
            recipe.display().to_string(),
            "--alpha".into(),
            "0.7".into(),
        ]);
        let o = run(&mock.url(), &args);
        assert_eq!(code(&o), 1, "{name}: unexpectedly succeeded");
        let se = stderr(&o);
        assert!(se.contains(needle), "{name}: stderr: {se}");
        assert_no_panic(&o, name);
        assert!(!recipe.exists(), "{name}: recipe written");
        // 壊れた .dns は書かない (out_dir 自体は作られてよい)
        if name.starts_with("export") {
            let dns: Vec<PathBuf> = std::fs::read_dir(fx.dir.join("out"))
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| p.extension().map(|x| x == "dns").unwrap_or(false))
                        .collect()
                })
                .unwrap_or_default();
            assert!(dns.is_empty(), "{name}: wrote {dns:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// 8. サーバーの HTTP エラー
// ---------------------------------------------------------------------------

#[test]
fn record_failure_reports_http_status_without_paths() {
    let mock = Mock::start(Plan {
        record_status: 500,
        ..Plan::ok()
    });
    let fx = Fixture::new("record500");
    let o = run(&mock.url(), &base_args(&fx));
    assert_eq!(code(&o), 1);
    let se = stderr(&o);
    assert!(se.contains("500"), "stderr: {se}");
    assert!(se.contains("/v1/steer/record"), "stderr: {se}");
    assert_no_panic(&o, "record500");
    assert_no_host_leak(&se, "stderr");
    let reqs = mock.reqs();
    assert!(
        !reqs.iter().any(|r| r.route() == "/v1/steer/apply"),
        "apply after record failure: {reqs:?}"
    );
    assert!(!fx.dir.join("out").exists());
}
