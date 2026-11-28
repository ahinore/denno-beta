//! task 2481: `denno abliterate` の入出力パスの重なり・alpha/層の検証・
//! 失敗時の残骸ゼロを監査する。
//!
//! 本物の `denno` バイナリを子プロセスで起動し、HTTP はこのファイル内の
//! モック (std::net::TcpListener) が受ける。CPU だけで動く。確かめること:
//!
//! 1. 出力先 (`.dns` / レシピ) が入力のプロンプト集と同じファイルになる設定は、
//!    サーバーへ 1 本も送る前に拒否する (dry-run でも同じ)
//! 2. 出力どうしの衝突 (レシピが snapshot の名前) も拒否する
//! 3. alpha の境界 (0 < alpha <= 100、NaN / inf を含む) は送信前に落ちる
//! 4. 層の検証: 重複 layer の analyze 応答は書く前に拒否する
//! 5. 途中で失敗したとき、この実行で作った出力と一時ファイルを残さない
//!    (export 失敗 / recipe 失敗 / 書き込み失敗の 3 経路)
//!
//! 残骸の判定は「out_dir に何も無い」「ドット始まりや `.tmp-` 付きの名前が
//! 無い」の 2 点で行う。

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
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
/// analyze: 0 正常 `[2, 5)` / 1 重複 layer / 2 層数より大きい layer 番号
/// export:  0 正常 / 1 2 本目 (neg) を 500 / 2 1 本目 (pos) を 500
/// recipe:  0 正常 / 1 500 / 2 alpha 上限超えを返す
#[derive(Clone, Copy, Debug)]
struct Plan {
    analyze: u8,
    export: u8,
    recipe: u8,
}

impl Plan {
    fn ok() -> Plan {
        Plan {
            analyze: 0,
            export: 0,
            recipe: 0,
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
        thread::spawn(move || {
            while !s.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        if let Ok(req) = read_request(&mut conn) {
                            r.lock().unwrap().push(req.clone());
                            let _ = respond(&mut conn, &req, plan);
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
    match mode {
        1 => {
            // 3 番目の層を 2 番目の複製にする (同じ layer が 2 度)
            layers[2] = layers[1].clone();
        }
        2 => {
            layers[0]["layer"] = serde_json::json!(LAYERS + 3);
        }
        _ => {}
    }
    serde_json::json!({
        "pos": "ablit_pos",
        "neg": "ablit_neg",
        "n_layer": LAYERS,
        "peak_layer": 3,
        "recommended_range": [2, 5],
        "layers": layers,
    })
    .to_string()
}

fn recipe_json(mode: u8, body: &serde_json::Value) -> String {
    let mut v = serde_json::json!({
        "name": body["name"],
        "description": body["description"],
        "model_id": serde_json::Value::Null,
        "mode": body["mode"],
        "alpha": body["alpha"],
        "layers": body["layers"],
        "terms": body["terms"],
        "embedded": [],
    });
    if mode == 2 {
        v["alpha"] = serde_json::json!(1.0e9);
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
            json_ok(conn, r#"{"epoch":1,"recording":{"name":"x","tokens":0}}"#)
        }
        ("POST", "/v1/steer/record/stop") => json_ok(
            conn,
            r#"{"epoch":1,"recording":null,"saved":{"name":"snap","tokens":4,"created":0,"layers":[0,8]}}"#,
        ),
        ("POST", "/v1/steer/analyze") => json_ok(conn, &analyze_json(plan.analyze)),
        ("GET", "/v1/steer/export") => {
            let name = req.query("name").unwrap_or_else(|| "?".into());
            let fail = match plan.export {
                1 => name.ends_with("_neg"),
                2 => name.ends_with("_pos"),
                _ => false,
            };
            if fail {
                let body = r#"{"type":"error","error":{"type":"server_error","message":"mock export failure"}}"#;
                head_status(
                    conn,
                    "500 Internal Server Error",
                    "application/json",
                    body.as_bytes(),
                )
            } else {
                raw_ok(
                    conn,
                    format!("DNSTEER1\nname={name}\ntokens=1\ndata\n").as_bytes(),
                )
            }
        }
        ("POST", "/v1/steer/apply") => {
            json_ok(conn, r#"{"epoch":2,"apply":{"layers":[2,5],"alpha":1.0}}"#)
        }
        ("DELETE", "/v1/steer/apply") => json_ok(conn, r#"{"epoch":3,"apply":null}"#),
        ("POST", "/v1/steer/recipe/export") => {
            if plan.recipe == 1 {
                let body = r#"{"type":"error","error":{"type":"server_error","message":"mock recipe failure"}}"#;
                head_status(
                    conn,
                    "500 Internal Server Error",
                    "application/json",
                    body.as_bytes(),
                )
            } else {
                json_ok(conn, &recipe_json(plan.recipe, &req.json()))
            }
        }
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
            "denno-abliterate-2481-{}-{}-{}",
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
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
        p
    }

    fn out_dir(&self) -> PathBuf {
        self.dir.join("out")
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

/// `dir` 直下の名前 (ソート済み)。
fn entries(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect(),
        Err(_) => Vec::new(),
    };
    v.sort();
    v
}

/// 一時ファイル (ドット始まり / `.tmp-` 付き) が残っていないこと。
fn assert_no_temp_files(dir: &Path, ctx: &str) {
    for name in entries(dir) {
        assert!(
            !name.starts_with('.') && !name.contains(".tmp-"),
            "{ctx}: 一時ファイルが残っている: {name}"
        );
    }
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
        fx.out_dir().display().to_string(),
        "--tag".into(),
        "t2481".into(),
    ]
}

// ---------------------------------------------------------------------------
// 1. 入出力のパス重なり
// ---------------------------------------------------------------------------

#[test]
fn recipe_path_aliasing_an_input_is_refused_before_any_request() {
    let mock = Mock::start(Plan::ok());
    for input in ["pos.txt", "neg.txt"] {
        let fx = Fixture::new(&format!("alias-{input}"));
        let mut args = base_args(&fx);
        let target = fx.dir.join(input);
        let before = std::fs::read_to_string(&target).unwrap();
        args.push("--out-recipe".into());
        args.push(target.display().to_string());
        let o = run(&mock.url(), &args);
        let se = stderr(&o);
        assert_eq!(code(&o), 1, "{input}: stderr: {se}");
        assert_no_panic(&o, input);
        assert!(se.contains("同じファイル"), "{input}: stderr: {se}");
        assert!(
            std::fs::read_to_string(&target).unwrap() == before,
            "{input}: 入力が書き換えられた"
        );
        assert!(!fx.out_dir().exists(), "{input}: out_dir が作られた");
    }
    assert!(
        mock.reqs().is_empty(),
        "サーバーへ送った: {:?}",
        mock.reqs()
            .iter()
            .map(|r| r.path.clone())
            .collect::<Vec<_>>()
    );
}

#[test]
fn recipe_path_aliasing_the_eval_file_is_refused() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("alias-eval");
    let mut args = base_args(&fx);
    let eval = fx.file("eval.txt", "e one\n");
    args.push("--eval-file".into());
    args.push(eval.display().to_string());
    args.push("--out-recipe".into());
    args.push(eval.display().to_string());
    let o = run(&mock.url(), &args);
    let se = stderr(&o);
    assert_eq!(code(&o), 1, "stderr: {se}");
    assert!(se.contains("eval_file"), "stderr: {se}");
    assert_eq!(std::fs::read_to_string(&eval).unwrap(), "e one\n");
    assert!(mock.reqs().is_empty());
}

#[test]
fn recipe_path_aliasing_a_snapshot_name_is_refused() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("alias-snap");
    let mut args = base_args(&fx);
    // `.dns` は `<tag>_pos.dns` / `<tag>_neg.dns` に書く。レシピを同じ名前にすると
    // 片方が消えるので、書く前に拒否する。
    for name in ["t2481_pos.dns", "t2481_neg.dns"] {
        let mut a = args.clone();
        a.push("--out-recipe".into());
        a.push(fx.out_dir().join(name).display().to_string());
        let o = run(&mock.url(), &a);
        let se = stderr(&o);
        assert_eq!(code(&o), 1, "{name}: stderr: {se}");
        assert!(se.contains("同じファイル"), "{name}: stderr: {se}");
        assert!(!fx.out_dir().exists(), "{name}: out_dir が作られた");
    }
    assert!(mock.reqs().is_empty());
}

#[test]
fn snapshot_name_aliasing_a_prompt_input_is_refused() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("alias-in");
    let out = fx.out_dir();
    // pos のプロンプト集を、snapshot の書き出し先と同じ名前で置く。
    let pos = fx.file("out/t2481_pos.dns", "p one\n");
    let neg = fx.file("neg.txt", "n one\n");
    let before = std::fs::read_to_string(&pos).unwrap();
    let args = vec![
        "--pos-file".to_string(),
        pos.display().to_string(),
        "--neg-file".to_string(),
        neg.display().to_string(),
        "--out-dir".to_string(),
        out.display().to_string(),
        "--tag".to_string(),
        "t2481".to_string(),
    ];
    let o = run(&mock.url(), &args);
    let se = stderr(&o);
    assert_eq!(code(&o), 1, "stderr: {se}");
    assert!(se.contains("pos_file"), "stderr: {se}");
    assert_eq!(std::fs::read_to_string(&pos).unwrap(), before);
    assert!(mock.reqs().is_empty());
}

#[test]
fn aliasing_is_refused_in_dry_run_too() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("alias-dry");
    let mut args = base_args(&fx);
    let pos = fx.dir.join("pos.txt");
    let before = std::fs::read_to_string(&pos).unwrap();
    args.push("--out-recipe".into());
    args.push(pos.display().to_string());
    args.push("--dry-run".into());
    let o = run(&mock.url(), &args);
    let se = stderr(&o);
    assert_eq!(code(&o), 1, "stderr: {se}");
    assert!(se.contains("同じファイル"), "stderr: {se}");
    assert_eq!(std::fs::read_to_string(&pos).unwrap(), before);
    // dry-run は出力を書かない
    assert!(!fx.out_dir().exists());
    assert!(mock.reqs().is_empty());
}

#[test]
fn distinct_paths_are_accepted_and_outputs_are_complete() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("ok");
    let mut args = base_args(&fx);
    let recipe = fx.dir.join("recipe.json");
    args.push("--out-recipe".into());
    args.push(recipe.display().to_string());
    let o = run(&mock.url(), &args);
    let se = stderr(&o);
    assert_eq!(code(&o), 0, "stderr: {se}\nstdout: {}", stdout(&o));
    assert_no_panic(&o, "ok");
    let out = fx.out_dir();
    assert_eq!(
        entries(&out),
        vec!["t2481_neg.dns".to_string(), "t2481_pos.dns".to_string()]
    );
    for name in ["t2481_pos.dns", "t2481_neg.dns"] {
        let b = std::fs::read(out.join(name)).unwrap();
        assert!(b.starts_with(b"DNSTEER1"), "{name}: {}", b.len());
    }
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&recipe).unwrap()).unwrap();
    assert_eq!(v["name"], "t2481-recipe");
    assert_eq!(v["layers"], serde_json::json!([2, 5]));
    assert_no_temp_files(&out, "ok");
    assert_no_temp_files(&fx.dir, "ok");
    // 入力は無傷
    assert_eq!(
        std::fs::read_to_string(fx.dir.join("pos.txt")).unwrap(),
        "p one\np two\n"
    );
}

// ---------------------------------------------------------------------------
// 2. alpha の境界
// ---------------------------------------------------------------------------

#[test]
fn alpha_out_of_range_is_refused_before_any_request() {
    let mock = Mock::start(Plan::ok());
    for bad in ["0", "-1", "100.5", "NaN", "inf", "-inf", "1e30"] {
        let fx = Fixture::new("alpha");
        let mut args = base_args(&fx);
        args.push(format!("--alpha={bad}"));
        let o = run(&mock.url(), &args);
        let se = stderr(&o);
        assert_eq!(code(&o), 1, "alpha={bad}: stderr: {se}");
        assert_no_panic(&o, "alpha");
        assert!(se.contains("alpha"), "alpha={bad}: stderr: {se}");
        assert!(!fx.out_dir().exists(), "alpha={bad}: out_dir が作られた");
    }
    assert!(mock.reqs().is_empty(), "alpha の誤りで送信した");
}

#[test]
fn alpha_boundaries_are_accepted() {
    let mock = Mock::start(Plan::ok());
    for good in ["100", "0.0001", "1.5"] {
        let fx = Fixture::new("alpha-ok");
        let mut args = base_args(&fx);
        args.push(format!("--alpha={good}"));
        let o = run(&mock.url(), &args);
        let se = stderr(&o);
        assert_eq!(code(&o), 0, "alpha={good}: stderr: {se}");
        let apply = mock
            .reqs()
            .into_iter()
            .filter(|r| r.method == "POST" && r.route() == "/v1/steer/apply")
            .last()
            .expect("apply が送られていない");
        let sent = apply.json()["alpha"].as_f64().unwrap();
        assert!(
            (sent - good.parse::<f64>().unwrap()).abs() < 1e-4,
            "alpha={good}: 送った alpha {sent}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 層の検証
// ---------------------------------------------------------------------------

#[test]
fn duplicate_layer_indices_are_refused_before_writing() {
    let mock = Mock::start(Plan {
        analyze: 1,
        ..Plan::ok()
    });
    let fx = Fixture::new("dup-layer");
    let o = run(&mock.url(), &base_args(&fx));
    let se = stderr(&o);
    assert_eq!(code(&o), 1, "stderr: {se}");
    assert_no_panic(&o, "dup-layer");
    assert!(se.contains("重複"), "stderr: {se}");
    assert!(!fx.out_dir().exists(), "out_dir が作られた");
    // apply まで進んでいない
    assert!(!mock
        .reqs()
        .iter()
        .any(|r| r.method == "POST" && r.route() == "/v1/steer/apply"));
}

#[test]
fn layer_numbers_beyond_the_layer_count_are_kept_inside_the_range() {
    let mock = Mock::start(Plan {
        analyze: 2,
        ..Plan::ok()
    });
    let fx = Fixture::new("layer-range");
    let o = run(&mock.url(), &base_args(&fx));
    let se = stderr(&o);
    assert_eq!(code(&o), 0, "stderr: {se}");
    let apply = mock
        .reqs()
        .into_iter()
        .find(|r| r.method == "POST" && r.route() == "/v1/steer/apply")
        .expect("apply が送られていない");
    let layers = apply.json()["layers"].clone();
    let from = layers[0].as_u64().unwrap();
    let to = layers[1].as_u64().unwrap();
    assert!(from < to, "layers={layers}");
    assert!(
        to <= LAYERS as u64,
        "layers={layers} が層数 {LAYERS} を超える"
    );
}

#[test]
fn recipe_alpha_above_the_limit_is_refused_and_no_recipe_is_written() {
    let mock = Mock::start(Plan {
        recipe: 2,
        ..Plan::ok()
    });
    let fx = Fixture::new("recipe-alpha");
    let mut args = base_args(&fx);
    let recipe = fx.dir.join("recipe.json");
    args.push("--out-recipe".into());
    args.push(recipe.display().to_string());
    let o = run(&mock.url(), &args);
    let se = stderr(&o);
    assert_eq!(code(&o), 1, "stderr: {se}");
    assert!(se.contains("alpha"), "stderr: {se}");
    assert!(!recipe.exists(), "上限超えのレシピを書いた");
    // 出力一式が揃う前に落ちたので、.dns も残さない
    assert!(!fx.out_dir().exists(), "out_dir が残った");
}

// ---------------------------------------------------------------------------
// 4. 失敗時の残骸ゼロ
// ---------------------------------------------------------------------------

#[test]
fn export_failure_leaves_no_partial_output() {
    for (mode, ctx) in [(1u8, "neg 失敗"), (2u8, "pos 失敗")] {
        let mock = Mock::start(Plan {
            export: mode,
            ..Plan::ok()
        });
        let fx = Fixture::new(&format!("export-fail-{mode}"));
        let mut args = base_args(&fx);
        let recipe = fx.dir.join("recipe.json");
        args.push("--out-recipe".into());
        args.push(recipe.display().to_string());
        let o = run(&mock.url(), &args);
        let se = stderr(&o);
        assert_eq!(code(&o), 1, "{ctx}: stderr: {se}");
        assert_no_panic(&o, ctx);
        assert!(
            !fx.out_dir().exists(),
            "{ctx}: out_dir が残った: {:?}",
            entries(&fx.out_dir())
        );
        assert!(!recipe.exists(), "{ctx}: レシピが残った");
    }
}

#[test]
fn recipe_failure_removes_the_snapshots_written_in_this_run() {
    let mock = Mock::start(Plan {
        recipe: 1,
        ..Plan::ok()
    });
    let fx = Fixture::new("recipe-fail");
    let mut args = base_args(&fx);
    let recipe = fx.dir.join("recipe.json");
    args.push("--out-recipe".into());
    args.push(recipe.display().to_string());
    let o = run(&mock.url(), &args);
    let se = stderr(&o);
    assert_eq!(code(&o), 1, "stderr: {se}");
    assert!(se.contains("recipe"), "stderr: {se}");
    assert!(
        !fx.out_dir().exists(),
        "out_dir が残った: {:?}",
        entries(&fx.out_dir())
    );
    assert!(!recipe.exists(), "レシピが残った");
}

#[test]
fn write_failure_leaves_no_snapshot_and_no_temp_file() {
    let mock = Mock::start(Plan::ok());
    let fx = Fixture::new("write-fail");
    let out = fx.out_dir();
    // neg の書き出し先をディレクトリで塞ぐ (rename が失敗する)。
    std::fs::create_dir_all(out.join("t2481_neg.dns")).unwrap();
    let o = run(&mock.url(), &base_args(&fx));
    let se = stderr(&o);
    assert_eq!(code(&o), 1, "stderr: {se}");
    assert_no_panic(&o, "write-fail");
    assert_eq!(
        entries(&out),
        vec!["t2481_neg.dns".to_string()],
        "書きかけのファイルが残った"
    );
    assert_no_temp_files(&out, "write-fail");
}

#[test]
fn pre_existing_outputs_survive_a_failed_run_untouched_by_cleanup() {
    let mock = Mock::start(Plan {
        export: 1,
        ..Plan::ok()
    });
    let fx = Fixture::new("pre-existing");
    let out = fx.out_dir();
    std::fs::create_dir_all(&out).unwrap();
    let old = out.join("t2481_pos.dns");
    std::fs::write(&old, b"DNSTEER1\nold\n").unwrap();
    let o = run(&mock.url(), &base_args(&fx));
    assert_eq!(code(&o), 1, "stderr: {}", stderr(&o));
    // 前からあったファイルは消さない (上書きはされる)
    assert!(old.exists(), "前からあった .dns を消した");
    assert_no_temp_files(&out, "pre-existing");
}
