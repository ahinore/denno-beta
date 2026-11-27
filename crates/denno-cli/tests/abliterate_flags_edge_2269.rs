//! task 2269: `denno abliterate` の引数・入力ファイル・層範囲の境界。
//!
//! 1756 の監査 (終了コード / 出力スキーマ / round-trip) と 1354 の壊れた入力
//! (空 / 非 UTF-8 / ディレクトリ) を補い、ここでは次を固定する:
//!
//! 1. alpha は有限かつ `0 < alpha <= 100` だけを受ける。NaN / Inf / 範囲外は
//!    サーバーへ 1 本も送らず、終了コード 1 で落ちる (dry-run でも同じ)
//! 2. alpha の境界 (下限側の極小値 / 上限 100) は通る
//! 3. pos / neg / eval の入力ファイルが無いときは、書き出し先を一切作らず
//!    終了コード 1 で落ちる
//! 4. サーバーの `recommended_range` が壊れている (非整数 / 配列でない / 負値 /
//!    3 要素) ときは、`.dns` / レシピを書かずに終了コード 1 で落ちる
//! 5. 範囲外の `recommended_range` は層数へ丸められ、apply / recipe には
//!    `[0, n)` の値だけが載る
//! 6. 途中で失敗した実行は部分的な `.dns` / レシピを残さない
//!
//! HTTP はこのファイル内のモック (std::net::TcpListener) が受ける。CPU だけで動く。

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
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
/// analyze: 0 正常 [2,5] / 1 非整数 [1.5,3] / 2 配列でない / 3 負値 [-1,3] /
///          4 3 要素 / 5 逆順 [5,2] (全層へフォールバック) / 6 層数超え [2,40] /
///          7 空配列 (全層へフォールバック) / 8 layers 空 / 9 sep が文字列 /
///          10 巨大上限 [0,1e30] (丸めて全層)
/// export:  0 DNSTEER1 / 1 HTML (別形式)
#[derive(Clone, Copy, Debug)]
struct Plan {
    analyze: u8,
    export: u8,
}

impl Plan {
    fn ok() -> Plan {
        Plan {
            analyze: 0,
            export: 0,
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
        thread::spawn(move || {
            while !s.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        if let Ok(req) = read_request(&mut conn) {
                            r.lock().unwrap().push(req.clone());
                            let p = Plan {
                                analyze: analyze.load(Ordering::SeqCst),
                                export: export.load(Ordering::SeqCst),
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
    Ok(Req { method, path, body })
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
        1 => serde_json::json!([1.5, 3]),
        2 => serde_json::json!("2-5"),
        3 => serde_json::json!([-1, 3]),
        4 => serde_json::json!([0, 1, 2]),
        5 => serde_json::json!([5, 2]),
        6 => serde_json::json!([2, 40]),
        7 => serde_json::json!([]),
        10 => serde_json::json!([0, 1e30]),
        _ => serde_json::json!([2, 5]),
    };
    if mode == 8 {
        layers.clear();
    }
    if mode == 9 {
        layers[0]["sep_score"] = serde_json::json!("high");
    }
    serde_json::json!({
        "pos": "ablit_pos",
        "neg": "ablit_neg",
        "n_layer": LAYERS,
        "peak_layer": 3,
        "recommended_range": range,
        "layers": layers,
    })
    .to_string()
}

fn recipe_json(body: &serde_json::Value) -> String {
    serde_json::json!({
        "name": body["name"],
        "description": body["description"],
        "model_id": serde_json::Value::Null,
        "mode": body["mode"],
        "alpha": body["alpha"],
        "layers": body["layers"],
        "terms": body["terms"],
        "embedded": [],
    })
    .to_string()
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
            json_ok(conn, r#"{"epoch":1,"recording":{"name":"x","tokens":0}}"#)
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
        ("POST", "/v1/steer/recipe/export") => json_ok(conn, &recipe_json(&req.json())),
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
            "denno-abliterate-2269-{}-{}-{}",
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
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn run(url: &str, args: &[String]) -> Output {
    let mut cmd = Command::new("timeout");
    cmd.arg("60")
        .arg(env!("CARGO_BIN_EXE_denno"))
        .arg("abliterate");
    cmd.arg("--url").arg(url).args(args);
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
        "t2269".into(),
    ]
}

/// ディレクトリ配下の `.dns` を集める (部分書き出しの検出用)。
fn dns_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|x| x.to_str()) == Some("dns") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn routes(reqs: &[Req]) -> Vec<String> {
    reqs.iter().map(|r| r.route().to_string()).collect()
}

// ---------------------------------------------------------------------------
// 1. alpha の拒否 (サーバーへ送らず、出力も作らない)
// ---------------------------------------------------------------------------

#[test]
fn invalid_alpha_exits_one_without_requests_or_output_files() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("alpha-bad");
    let recipe = fx.dir.join("recipe.json");
    let out_dir = fx.dir.join("out");

    let bad = [
        "0", "-0.5", "100.0001", "100.5", "101", "NaN", "inf", "-inf", "infinity", "1e40",
    ];
    for a in bad {
        for dry in [false, true] {
            let mut args = base_args(&fx);
            args.push(format!("--alpha={a}"));
            args.extend(["--out-recipe".into(), recipe.display().to_string()]);
            if dry {
                args.push("--dry-run".into());
            }
            let o = run(&mock.url(), &args);
            let ctx = format!("alpha={a} dry={dry}");
            assert_eq!(code(&o), 1, "{ctx}: stderr: {}", stderr(&o));
            assert!(!o.status.success(), "{ctx}");
            let se = stderr(&o);
            assert!(se.contains("alpha"), "{ctx}: stderr: {se}");
            assert_no_panic(&o, &ctx);
            if dry {
                assert!(
                    !stdout(&o).contains("dry-run:"),
                    "{ctx}: plan printed: {}",
                    stdout(&o)
                );
            }
        }
    }

    assert!(mock.reqs().is_empty(), "requests: {:?}", mock.reqs());
    assert!(!out_dir.exists(), "out_dir must not be created");
    assert!(!recipe.exists(), "recipe must not be written");
    assert!(dns_files(&fx.dir).is_empty(), "no .dns files expected");
}

// ---------------------------------------------------------------------------
// 2. alpha の受理境界
// ---------------------------------------------------------------------------

#[test]
fn alpha_within_bounds_is_accepted_by_dry_run() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("alpha-good");
    for a in ["1e-6", "0.001", "1", "99.999", "100"] {
        let mut args = base_args(&fx);
        args.push(format!("--alpha={a}"));
        args.push("--dry-run".into());
        let o = run(&mock.url(), &args);
        assert_eq!(code(&o), 0, "alpha={a}: stderr: {}", stderr(&o));
        assert!(
            stdout(&o).contains("dry-run:"),
            "alpha={a}: stdout: {}",
            stdout(&o)
        );
        let echoed = a.parse::<f32>().unwrap().to_string();
        assert!(
            stdout(&o).contains(&format!("alpha           = {echoed}")),
            "alpha={a}: plan does not echo the value: {}",
            stdout(&o)
        );
        assert_no_panic(&o, "alpha-good");
    }
    assert!(mock.reqs().is_empty(), "dry-run must not send requests");
    assert!(
        !fx.dir.join("out").exists(),
        "dry-run must not create out_dir"
    );
}

// ---------------------------------------------------------------------------
// 3. 入力ファイルの欠落
// ---------------------------------------------------------------------------

#[test]
fn missing_input_files_exit_one_before_any_request_or_output() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("missing");
    let pos = fx.file("pos.txt", "p\n");
    let neg = fx.file("neg.txt", "n\n");
    let out_dir = fx.dir.join("out");
    let recipe = fx.dir.join("recipe.json");
    let missing = fx.dir.join("no-such.txt");

    let cases: Vec<(&str, Vec<String>)> = vec![
        (
            "pos",
            vec![
                "--pos-file".into(),
                missing.display().to_string(),
                "--neg-file".into(),
                neg.display().to_string(),
            ],
        ),
        (
            "neg",
            vec![
                "--pos-file".into(),
                pos.display().to_string(),
                "--neg-file".into(),
                missing.display().to_string(),
            ],
        ),
        (
            "eval",
            vec![
                "--pos-file".into(),
                pos.display().to_string(),
                "--neg-file".into(),
                neg.display().to_string(),
                "--eval-file".into(),
                missing.display().to_string(),
            ],
        ),
        (
            "nested-pos",
            vec![
                "--pos-file".into(),
                fx.dir.join("absent-dir/pos.txt").display().to_string(),
                "--neg-file".into(),
                neg.display().to_string(),
            ],
        ),
    ];

    for (name, files) in cases {
        for dry in [false, true] {
            let mut args = files.clone();
            args.extend(["--out-dir".into(), out_dir.display().to_string()]);
            args.extend(["--out-recipe".into(), recipe.display().to_string()]);
            if dry {
                args.push("--dry-run".into());
            }
            let o = run(&mock.url(), &args);
            let ctx = format!("{name} dry={dry}");
            assert_eq!(code(&o), 1, "{ctx}: stderr: {}", stderr(&o));
            let se = stderr(&o);
            assert!(se.contains("read prompts"), "{ctx}: stderr: {se}");
            assert_no_panic(&o, &ctx);
        }
    }

    assert!(mock.reqs().is_empty(), "requests: {:?}", mock.reqs());
    assert!(!out_dir.exists(), "out_dir must not be created");
    assert!(!recipe.exists(), "recipe must not be written");
    assert!(dns_files(&fx.dir).is_empty(), "no .dns files expected");
}

// ---------------------------------------------------------------------------
// 4. 壊れた recommended_range
// ---------------------------------------------------------------------------

#[test]
fn malformed_recommended_range_exits_one_without_writing_output() {
    let fx = Fixture::new("range-bad");
    let recipe = fx.dir.join("recipe.json");
    let out_dir = fx.dir.join("out");

    // 1 非整数 / 2 配列でない / 3 負値 / 4 3 要素 / 8 layers 空 / 9 sep が文字列
    for mode in [1u8, 2, 3, 4, 8, 9] {
        let mock = Mock::start(Plan {
            analyze: mode,
            export: 0,
        });
        let mut args = base_args(&fx);
        args.extend(["--out-recipe".into(), recipe.display().to_string()]);

        let o = run(&mock.url(), &args);
        let ctx = format!("mode {mode}");
        assert_eq!(code(&o), 1, "{ctx}: stderr: {}", stderr(&o));
        assert!(!o.status.success(), "{ctx}");
        let se = stderr(&o);
        let want = if mode >= 8 {
            "layers"
        } else {
            "recommended_range"
        };
        assert!(se.contains(want), "{ctx}: stderr: {se}");
        assert_no_panic(&o, &ctx);

        let reqs = mock.reqs();
        let rs = routes(&reqs);
        assert!(
            !rs.iter().any(|r| r == "/v1/steer/export"),
            "{ctx}: export ran: {rs:?}"
        );
        assert!(
            !rs.iter().any(|r| r == "/v1/steer/apply"),
            "{ctx}: apply ran: {rs:?}"
        );
        assert!(
            !rs.iter().any(|r| r == "/v1/steer/recipe/export"),
            "{ctx}: recipe export ran: {rs:?}"
        );
        assert!(!out_dir.exists(), "{ctx}: out_dir must not be created");
        assert!(!recipe.exists(), "{ctx}: recipe must not be written");
        assert!(
            dns_files(&fx.dir).is_empty(),
            "{ctx}: no .dns files expected"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 範囲外の recommended_range は層数へ丸める
// ---------------------------------------------------------------------------

#[test]
fn out_of_range_recommended_range_is_clamped_to_layer_count() {
    // mode 6 = [2, 40] → [2, 8]、mode 10 = [0, 1e30] → [0, 8]、
    // mode 5 = [5, 2] (空区間) → 全層 [0, 8]
    let cases: [(u8, [usize; 2]); 3] = [(6, [2, 8]), (10, [0, 8]), (5, [0, 8])];
    for (mode, want) in cases {
        let mock = Mock::start(Plan {
            analyze: mode,
            export: 0,
        });
        let fx = Fixture::new(&format!("clamp{mode}"));
        let recipe = fx.dir.join("recipe.json");
        let out_dir = fx.dir.join("out");
        let mut args = base_args(&fx);
        args.extend(["--out-recipe".into(), recipe.display().to_string()]);

        let o = run(&mock.url(), &args);
        let ctx = format!("mode {mode}");
        assert_eq!(code(&o), 0, "{ctx}: stderr: {}", stderr(&o));
        assert_no_panic(&o, &ctx);

        let reqs = mock.reqs();
        let apply = reqs
            .iter()
            .find(|r| r.method == "POST" && r.route() == "/v1/steer/apply")
            .unwrap_or_else(|| panic!("{ctx}: apply not sent"));
        assert_eq!(
            apply.json()["layers"],
            serde_json::json!(want),
            "{ctx}: apply layers"
        );
        let recipe_req = reqs
            .iter()
            .find(|r| r.method == "POST" && r.route() == "/v1/steer/recipe/export")
            .unwrap_or_else(|| panic!("{ctx}: recipe not requested"));
        assert_eq!(
            recipe_req.json()["layers"],
            serde_json::json!(want),
            "{ctx}: recipe layers"
        );

        let dns = dns_files(&fx.dir);
        assert_eq!(dns.len(), 2, "{ctx}: .dns files: {dns:?}");
        for p in &dns {
            let bytes = std::fs::read(p).unwrap();
            assert!(bytes.starts_with(b"DNSTEER1"), "{ctx}: {}", p.display());
        }
        assert!(out_dir.is_dir(), "{ctx}: out_dir must exist");
        assert!(recipe.is_file(), "{ctx}: recipe must be written");
        let text = std::fs::read_to_string(&recipe).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["layers"], serde_json::json!(want), "{ctx}: recipe file");
    }
}

// ---------------------------------------------------------------------------
// 6. 途中失敗で部分出力を残さない
// ---------------------------------------------------------------------------

#[test]
fn failed_export_leaves_no_partial_dns_or_recipe() {
    let mock = Mock::start(Plan {
        analyze: 0,
        export: 1,
    });
    let fx = Fixture::new("export-bad");
    let recipe = fx.dir.join("recipe.json");
    let mut args = base_args(&fx);
    args.extend(["--out-recipe".into(), recipe.display().to_string()]);

    let o = run(&mock.url(), &args);
    assert_eq!(code(&o), 1, "stderr: {}", stderr(&o));
    let se = stderr(&o);
    assert!(se.contains("DNSTEER1"), "stderr: {se}");
    assert_no_panic(&o, "export-bad");

    let reqs = mock.reqs();
    let rs = routes(&reqs);
    assert!(
        !rs.iter().any(|r| r == "/v1/steer/apply"),
        "apply must not run: {rs:?}"
    );
    assert!(
        !rs.iter().any(|r| r == "/v1/steer/recipe/export"),
        "recipe must not be requested: {rs:?}"
    );
    assert!(
        dns_files(&fx.dir).is_empty(),
        "no .dns files: {:?}",
        dns_files(&fx.dir)
    );
    assert!(!recipe.exists(), "recipe must not be written");
}
