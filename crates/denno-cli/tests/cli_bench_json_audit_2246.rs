//! task 2246: `denno bench` のレポート JSON 往復・`--compare` の閾値と終了コード・
//! 出力ファイルの原子的な置換を実バイナリで監査する (CPU のみ、モデル不要)。
//!
//! 見るもの:
//!
//! 1. `--json` で書いたレポートが `--compare` でそのまま読め、自分自身との比較が
//!    退行 0・md5 MATCH・終了 0 になること (往復)。
//! 2. 空ファイル / 空オブジェクト / 未知のフィールド / 非有限リテラル (NaN,
//!    Infinity, 1e400) / null を base と new の両方で受けたときの挙動。
//!    壊れた入力は panic せず、パスを含むエラーで終了 1。
//! 3. `--fail-on-regress-pct` の負値 (絶対値として扱う) と境界 (閾値ちょうどは
//!    Flat) の終了コード。
//! 4. Markdown 表の決定性 (同じ入力なら同じバイト列) と行順 (base 順 → new のみ)。
//! 5. `--compare-json` の書き出しが原子的 (既存ファイルを置換し、`.tmp-` の
//!    残骸を残さない)。失敗時も残骸を残さない。
//!
//! ベンチの数値そのものは検証しない (モックの応答は固定で、時間は測れない)。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

static SEQ: AtomicUsize = AtomicUsize::new(0);

const H1: &str = "0123456789abcdef0123456789abcdef";
const H2: &str = "ffffffffffffffffffffffffffffffff";

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "denno2246_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.join(name);
        std::fs::write(&p, text).expect("write fixture");
        p
    }

    /// `.tmp-` を含むエントリ (書きかけの残骸) の名前。
    fn tmp_leftovers(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&self.path) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.contains(".tmp-") {
                    out.push(name);
                }
            }
        }
        out.sort();
        out
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn denno(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.env_remove("NO_COLOR");
    cmd.env("NO_COLOR", "1");
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// `bench [extra...] --compare BASE NEW [--compare-json PATH]`
fn compare_cmd(base: &Path, new: &Path, extra: &[&str], json_out: Option<&Path>) -> Output {
    let mut owned: Vec<String> = vec!["bench".to_string()];
    owned.extend(extra.iter().map(|s| s.to_string()));
    owned.push("--compare".to_string());
    owned.push(base.to_string_lossy().into_owned());
    owned.push(new.to_string_lossy().into_owned());
    if let Some(p) = json_out {
        owned.push("--compare-json".to_string());
        owned.push(p.to_string_lossy().into_owned());
    }
    let args: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
    denno(&args)
}

// ---------------------------------------------------------------------------
// フィクスチャ
// ---------------------------------------------------------------------------

fn stats(n: u64, v: f64) -> serde_json::Value {
    serde_json::json!({
        "n": n, "mean": v, "median": v, "min": v, "max": v,
        "stddev": 0.0, "p90": v, "p99": v,
    })
}

/// 正常値のレポート (pp 2 行 / tg 1 行 / turn2 / determinism)。
fn base_report() -> serde_json::Value {
    serde_json::json!({
        "url": "http://127.0.0.1:8098",
        "api": "anthropic",
        "model": "fixture-model",
        "rounds": 3,
        "seed": 801,
        "pp": [
            {"pp_tokens": 512, "depth": 0, "total_tokens": 512,
             "ttft_ms": 4.0, "pp_tok_s": 1000.0, "ttft_runs_ms": [4.0, 4.1]},
            {"pp_tokens": 2048, "depth": 0, "total_tokens": 2048,
             "ttft_ms": 16.0, "pp_tok_s": 800.0, "ttft_runs_ms": [16.0]},
        ],
        "tg": [{"depth": 0, "gen_tokens": 128, "prompt_tokens": 0,
                "ttft_ms": 10.0, "tpot_ms": stats(2, 20.0), "itl_ms": stats(2, 21.0),
                "tg_tok_s": 50.0, "runs_tok_s": [50.0]}],
        "turn2": {"depth": 2048, "cold_ttft_ms": 800.0, "reuse_ttft_ms": 400.0,
                  "speedup": 2.0},
        "determinism": {"tokens": 64, "gen_tokens": 16, "md5": H1, "verified": true,
                        "round_md5": [H1, H1]},
        "errors": [],
    })
}

// ---------------------------------------------------------------------------
// モックサーバー (Anthropic Messages API + /v1/models)
// ---------------------------------------------------------------------------

struct MockServer {
    url: String,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MockServer {
    fn start(context_length: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let handle = std::thread::spawn(move || {
            while !stop2.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((sock, _)) => {
                        let _ = handle_conn(sock, context_length);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
        });
        MockServer {
            url: format!("http://{addr}"),
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn read_request(sock: &mut TcpStream) -> (String, serde_json::Value) {
    sock.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    let header_end;
    loop {
        let n = sock.read(&mut tmp).expect("read request");
        assert!(n > 0, "connection closed before headers");
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut content_length = 0usize;
    let mut path = String::new();
    for (i, line) in head.split("\r\n").enumerate() {
        if i == 0 {
            path = line.split(' ').nth(1).unwrap_or("/").to_string();
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }
    while buf.len() < header_end + content_length {
        let n = sock.read(&mut tmp).expect("read body");
        assert!(n > 0, "connection closed before body");
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = String::from_utf8_lossy(&buf[header_end..header_end + content_length]).to_string();
    let json: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
    (path, json)
}

fn write_chunk(sock: &mut TcpStream, s: &str) -> std::io::Result<()> {
    write!(sock, "{:x}\r\n{}\r\n", s.len(), s)?;
    sock.flush()
}

fn mock_tokens(body: &serde_json::Value) -> usize {
    let text = body["messages"]
        .get(0)
        .and_then(|m| m["content"].as_str())
        .unwrap_or_default();
    text.split_whitespace().count().max(1)
}

fn handle_conn(mut sock: TcpStream, context_length: usize) -> std::io::Result<()> {
    sock.set_nodelay(true).ok();
    let (path, body) = read_request(&mut sock);
    if path.starts_with("/v1/models") {
        let payload = serde_json::json!({
            "object": "list",
            "data": [{"id": "mock-model", "context_length": context_length}],
        })
        .to_string();
        write!(
            sock,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            payload.len(),
            payload
        )?;
        return Ok(());
    }

    let stream = body["stream"].as_bool().unwrap_or(false);
    let max_tokens = body["max_tokens"].as_u64().unwrap_or(1) as usize;
    let in_tokens = mock_tokens(&body);
    let pieces = max_tokens.clamp(1, 16);

    if !stream {
        let payload = serde_json::json!({
            "type": "message", "role": "assistant", "model": "mock-model",
            "content": [{"type": "text", "text": "mock output"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": in_tokens, "output_tokens": pieces},
        })
        .to_string();
        write!(
            sock,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            payload.len(),
            payload
        )?;
        return Ok(());
    }

    write!(
        sock,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    )?;
    sock.flush()?;
    let start = serde_json::json!({
        "type": "message_start",
        "message": {"model": "mock-model", "usage": {"input_tokens": in_tokens, "output_tokens": 0}},
    });
    write_chunk(
        &mut sock,
        &format!("event: message_start\ndata: {start}\n\n"),
    )?;
    write_chunk(
        &mut sock,
        &format!(
            "event: content_block_start\ndata: {}\n\n",
            serde_json::json!({"type": "content_block_start", "index": 0,
                "content_block": {"type": "text", "text": ""}})
        ),
    )?;
    for i in 0..pieces {
        let ev = serde_json::json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": format!("mock{i} ")},
        });
        write_chunk(
            &mut sock,
            &format!("event: content_block_delta\ndata: {ev}\n\n"),
        )?;
    }
    write_chunk(
        &mut sock,
        &format!(
            "event: content_block_stop\ndata: {}\n\n",
            serde_json::json!({"type": "content_block_stop", "index": 0})
        ),
    )?;
    write_chunk(
        &mut sock,
        &format!(
            "event: message_delta\ndata: {}\n\n",
            serde_json::json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": pieces}})
        ),
    )?;
    write_chunk(
        &mut sock,
        &format!(
            "event: message_stop\ndata: {}\n\n",
            serde_json::json!({"type": "message_stop"})
        ),
    )?;
    write!(sock, "0\r\n\r\n")?;
    sock.flush()?;
    Ok(())
}

/// モック相手の最小ベンチ (--json の書き出し先つき)。
fn bench_args(url: &str, json_out: &Path) -> Vec<String> {
    vec![
        "bench".to_string(),
        "--url".to_string(),
        url.to_string(),
        "--api".to_string(),
        "anthropic".to_string(),
        "--pp".to_string(),
        "16".to_string(),
        "--tg".to_string(),
        "4".to_string(),
        "--depths".to_string(),
        "0".to_string(),
        "--rounds".to_string(),
        "2".to_string(),
        "--no-flush".to_string(),
        "--seed".to_string(),
        "11".to_string(),
        "--det-tokens".to_string(),
        "4".to_string(),
        "--reuse-depth".to_string(),
        "16".to_string(),
        "--timeout".to_string(),
        "20".to_string(),
        "--json".to_string(),
        json_out.to_string_lossy().into_owned(),
    ]
}

// ---------------------------------------------------------------------------
// 1. --json レポートの往復
// ---------------------------------------------------------------------------

#[test]
fn json_report_roundtrips_through_compare() {
    let server = MockServer::start(64);
    let td = TempDir::new("roundtrip");
    let out = td.join("bench.json");
    let args = bench_args(&server.url, &out);
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let o = denno(&refs);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let raw = std::fs::read_to_string(&out).expect("report written");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("report is valid JSON");
    // 非有限値は JSON に literal で出さない (null へ畳む)。
    assert!(!raw.contains("NaN"), "NaN in report:\n{raw}");
    assert!(!raw.to_lowercase().contains("inf"), "inf in report:\n{raw}");
    assert_eq!(v["model"], "mock-model");
    assert_eq!(v["seed"], 11);
    assert!(v["pp"].as_array().map(|a| !a.is_empty()).unwrap_or(false));

    // 書き出したレポートをそのまま比較する: 自分自身なので退行 0 / md5 MATCH。
    let o2 = compare_cmd(&out, &out, &["--fail-on-regress-pct", "0"], None);
    assert_eq!(o2.status.code(), Some(0), "stderr:\n{}", stderr(&o2));
    let t = stdout(&o2);
    assert!(t.contains("determinism md5"), "no determinism row:\n{t}");
    assert!(
        t.contains("| MATCH |"),
        "md5 not MATCH after roundtrip:\n{t}"
    );
    assert!(t.contains("regressions: 0"), "unexpected regressions:\n{t}");
    assert!(t.contains("missing: 0"), "unexpected missing rows:\n{t}");
    assert!(
        t.contains(&format!("base: `mock-model` {}", server.url)),
        "base header lost model/url:\n{t}"
    );

    // --compare-json も同じ結論を機械可読に出す。
    let summary = td.join("summary.json");
    let o3 = compare_cmd(&out, &out, &[], Some(&summary));
    assert_eq!(o3.status.code(), Some(0), "stderr:\n{}", stderr(&o3));
    let sv: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&summary).unwrap()).unwrap();
    assert_eq!(sv["schema"], "denno.bench.compare/1");
    assert_eq!(sv["exit_fail"], false);
    assert_eq!(sv["determinism"], "match");
    assert_eq!(sv["regressions"], 0);
    assert_eq!(
        sv["rows"].as_array().unwrap().len(),
        v["pp"].as_array().unwrap().len() + 1
    );
    assert!(
        td.tmp_leftovers().is_empty(),
        "temp files left behind: {:?}",
        td.tmp_leftovers()
    );
}

// ---------------------------------------------------------------------------
// 2. 空 / 未知 / 非有限 / null
// ---------------------------------------------------------------------------

#[test]
fn empty_file_is_rejected_for_base_and_new() {
    let td = TempDir::new("empty");
    let good = td.write("good.json", &base_report().to_string());
    let empty = td.write("empty.json", "");

    for (base, new, which) in [(&empty, &good, "base"), (&good, &empty, "new")] {
        let o = compare_cmd(base, new, &[], None);
        assert_ne!(o.status.code(), Some(0), "{which}: empty file must fail");
        let e = stderr(&o);
        assert!(e.contains("parse"), "{which}: no parse context:\n{e}");
        assert!(
            e.contains("empty.json"),
            "{which}: error must name the file:\n{e}"
        );
        assert!(!e.contains("panicked"), "{which}: panicked:\n{e}");
        assert!(stdout(&o).is_empty(), "{which}: no table on failure");
    }
}

#[test]
fn empty_object_compares_as_defaults() {
    let td = TempDir::new("emptyobj");
    let a = td.write("a.json", "{}");
    let b = td.write("b.json", "{}");
    let o = compare_cmd(&a, &b, &["--fail-on-regress-pct", "5"], None);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);
    assert!(t.contains("regressions: 0"), "no summary line:\n{t}");
    assert!(
        t.contains("missing: 0"),
        "defaults must not count as missing:\n{t}"
    );
    assert!(
        t.contains("| turn-2 KV reuse @ d0 | - | - | - | - |"),
        "turn2 row missing:\n{t}"
    );
    assert!(
        t.contains("| determinism md5 | - | - | - | missing |"),
        "det row:\n{t}"
    );
}

#[test]
fn unknown_extra_fields_are_ignored() {
    let td = TempDir::new("extra");
    let mut v = base_report();
    v["future_top_level"] = serde_json::json!({"nested": [1, 2, 3]});
    v["pp"][0]["future_metric"] = serde_json::json!(42.5);
    v["tg"][0]["tpot_ms"]["future_stat"] = serde_json::json!("x");
    let text = v.to_string();
    let a = td.write("a.json", &text);
    let b = td.write("b.json", &text);
    let o = compare_cmd(&a, &b, &["--fail-on-regress-pct", "0"], None);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);
    assert!(
        t.contains("| pp512 @ d0 | pp_tok_s | 1000.000 | 1000.000 |"),
        "pp row:\n{t}"
    );
    assert!(
        t.contains("| tg128 @ d0 | tg_tok_s | 50.000 | 50.000 |"),
        "tg row:\n{t}"
    );
    assert!(t.contains("regressions: 0"), "unexpected regressions:\n{t}");
}

#[test]
fn non_finite_json_literals_are_rejected_gracefully() {
    let td = TempDir::new("nonfinite");
    let good = td.write("good.json", &base_report().to_string());
    // serde_json は NaN / Infinity を literal として受けない (RFC 8259)。
    // 1e400 は桁あふれでエラー。どれも panic せずパス付きで落ちる。
    let cases = [
        (
            "nan.json",
            r#"{"model":"x","pp":[{"pp_tokens":512,"depth":0,"pp_tok_s":NaN}]}"#,
        ),
        (
            "inf.json",
            r#"{"model":"x","pp":[{"pp_tokens":512,"depth":0,"pp_tok_s":Infinity}]}"#,
        ),
        (
            "overflow.json",
            r#"{"model":"x","pp":[{"pp_tokens":512,"depth":0,"pp_tok_s":1e400}]}"#,
        ),
    ];
    for (name, body) in cases {
        let bad = td.write(name, body);
        let o = compare_cmd(&bad, &good, &[], None);
        assert_ne!(o.status.code(), Some(0), "{name}: must fail");
        let e = stderr(&o);
        assert!(e.contains("parse"), "{name}: no parse context:\n{e}");
        assert!(e.contains(name), "{name}: error must name the file:\n{e}");
        assert!(!e.contains("panicked"), "{name}: panicked:\n{e}");
    }
}

#[test]
fn null_metrics_are_no_value_and_never_inf() {
    let td = TempDir::new("nulls");
    let mut v = base_report();
    v["pp"][0]["pp_tok_s"] = serde_json::Value::Null;
    v["tg"][0]["tg_tok_s"] = serde_json::Value::Null;
    v["turn2"]["speedup"] = serde_json::Value::Null;
    v["determinism"] = serde_json::json!({});
    let text = v.to_string();
    let a = td.write("a.json", &text);
    let b = td.write("b.json", &text);

    let o = compare_cmd(&a, &b, &["--fail-on-regress-pct", "5"], None);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);
    assert!(!t.contains("inf"), "inf leaked:\n{t}");
    assert!(!t.contains("NaN"), "NaN leaked:\n{t}");
    assert!(
        t.contains("| pp512 @ d0 | pp_tok_s | 0.000 | 0.000 | - | - |"),
        "null pp row:\n{t}"
    );
    assert!(
        t.contains("| tg128 @ d0 | tg_tok_s | 0.000 | 0.000 | - | - |"),
        "null tg row:\n{t}"
    );
    assert!(t.contains("regressions: 0"), "unexpected regressions:\n{t}");
}

#[test]
fn missing_input_file_reports_read_error() {
    let td = TempDir::new("missing");
    let good = td.write("good.json", &base_report().to_string());
    let gone = td.join("nope.json");
    let o = compare_cmd(&gone, &good, &[], None);
    assert_ne!(o.status.code(), Some(0), "missing file must fail");
    let e = stderr(&o);
    assert!(e.contains("read"), "no read context:\n{e}");
    assert!(e.contains("nope.json"), "path not named:\n{e}");
    assert!(!e.contains("panicked"), "panicked:\n{e}");
}

// ---------------------------------------------------------------------------
// 3. 閾値 (負値と境界)
// ---------------------------------------------------------------------------

#[test]
fn negative_threshold_is_used_as_magnitude() {
    let td = TempDir::new("negth");
    let base = base_report();
    let a = td.write("a.json", &base.to_string());

    // 20% 悪化 (1000 -> 800)。閾値 -5 は絶対値 5 として効く。
    let mut worse = base.clone();
    worse["pp"][0]["pp_tok_s"] = serde_json::json!(800.0);
    let b = td.write("worse.json", &worse.to_string());
    let o = compare_cmd(&a, &b, &["--fail-on-regress-pct", "-5"], None);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);
    assert!(
        t.contains("regression threshold: 5.00%"),
        "negative threshold not normalized:\n{t}"
    );
    assert!(t.contains("| REGRESS |"), "no REGRESS row:\n{t}");

    // 2% 悪化 (1000 -> 980) は閾値 5 の中。
    let mut slight = base.clone();
    slight["pp"][0]["pp_tok_s"] = serde_json::json!(980.0);
    let c = td.write("slight.json", &slight.to_string());
    let o = compare_cmd(&a, &c, &["--fail-on-regress-pct", "-5"], None);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).contains("| ok |"), "no ok row:\n{}", stdout(&o));
}

#[test]
fn threshold_boundary_is_flat_not_regress() {
    let td = TempDir::new("boundary");
    let a = td.write("a.json", &base_report().to_string());
    // 1000 -> 500 はちょうど -50% (f64 で厳密)。閾値 50 と等しいので Flat。
    let mut half = base_report();
    half["pp"][0]["pp_tok_s"] = serde_json::json!(500.0);
    let b = td.write("half.json", &half.to_string());

    let o = compare_cmd(&a, &b, &["--fail-on-regress-pct", "50"], None);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);
    assert!(t.contains("| -50.00% | ok |"), "boundary not flat:\n{t}");
    assert!(t.contains("regressions: 0"), "boundary counted:\n{t}");

    // 閾値 49.9 なら同じ差が退行になる。
    let o2 = compare_cmd(&a, &b, &["--fail-on-regress-pct", "49.9"], None);
    assert_eq!(o2.status.code(), Some(1), "stderr:\n{}", stderr(&o2));
    assert!(
        stdout(&o2).contains("| REGRESS |"),
        "no REGRESS:\n{}",
        stdout(&o2)
    );
}

// ---------------------------------------------------------------------------
// 4. Markdown の決定性と行順
// ---------------------------------------------------------------------------

#[test]
fn markdown_is_deterministic_and_keeps_base_order() {
    let td = TempDir::new("md");
    let base = base_report();
    let a = td.write("a.json", &base.to_string());

    // new: base の 2 行を逆順に並べ、new にしか無い pp4096 を足す。
    let mut new = base.clone();
    let pp = new["pp"].as_array_mut().unwrap();
    pp.reverse();
    pp.push(
        serde_json::json!({"pp_tokens": 4096, "depth": 0, "total_tokens": 4096,
        "ttft_ms": 64.0, "pp_tok_s": 600.0}),
    );
    let b = td.write("b.json", &new.to_string());

    let o1 = compare_cmd(&a, &b, &["--fail-on-regress-pct", "5"], None);
    let o2 = compare_cmd(&a, &b, &["--fail-on-regress-pct", "5"], None);
    assert_eq!(o1.status.code(), Some(0), "stderr:\n{}", stderr(&o1));
    assert_eq!(stdout(&o1), stdout(&o2), "markdown is not deterministic");

    let t = stdout(&o1);
    assert!(
        t.contains("| test | metric | base | new | delta | status |\n|---|---|---|---|---|---|"),
        "header changed:\n{t}"
    );
    let i512 = t.find("| pp512 @ d0 |").expect("pp512 row");
    let i2048 = t.find("| pp2048 @ d0 |").expect("pp2048 row");
    let i4096 = t.find("| pp4096 @ d0 |").expect("new-only row");
    assert!(i512 < i2048, "base order not preserved:\n{t}");
    assert!(i2048 < i4096, "new-only row must come last:\n{t}");
    assert!(
        t.contains("| pp4096 @ d0 | pp_tok_s | - | 600.000 | - | missing |"),
        "extra row:\n{t}"
    );

    // 数値の書式は固定 (値 3 桁、delta 2 桁 + 符号)。
    assert!(
        t.contains("| pp2048 @ d0 | pp_tok_s | 800.000 | 800.000 | 0.00% | ok |"),
        "row format:\n{t}"
    );
    // 値行の列数は 6 (パイプ 7 本)。
    for line in t
        .lines()
        .filter(|l| l.starts_with("| pp") || l.starts_with("| tg"))
    {
        assert_eq!(line.matches('|').count(), 7, "column count drifted: {line}");
    }
}

// ---------------------------------------------------------------------------
// 5. 出力ファイルの原子的な置換
// ---------------------------------------------------------------------------

#[test]
fn compare_json_replaces_existing_file_without_leftovers() {
    let td = TempDir::new("atomic");
    let base = base_report();
    let a = td.write("a.json", &base.to_string());
    let mut worse = base.clone();
    worse["pp"][0]["pp_tok_s"] = serde_json::json!(700.0);
    let b = td.write("b.json", &worse.to_string());
    let out = td.write("summary.json", "STALE CONTENT THAT MUST BE REPLACED");

    let o = compare_cmd(&a, &b, &["--fail-on-regress-pct", "5"], Some(&out));
    // 退行なので終了 1。それでも要約は完全な JSON で書かれていること。
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let raw = std::fs::read_to_string(&out).expect("summary written");
    assert!(!raw.contains("STALE"), "old content survived:\n{raw}");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("complete JSON");
    assert_eq!(v["exit_fail"], true);
    assert_eq!(v["regressions"], 1);
    assert!(
        td.tmp_leftovers().is_empty(),
        "temp files left behind: {:?}",
        td.tmp_leftovers()
    );
}

#[test]
fn compare_json_to_directory_fails_without_leftovers() {
    let td = TempDir::new("atomicfail");
    let a = td.write("a.json", &base_report().to_string());
    let b = td.write("b.json", &base_report().to_string());
    let dir_target = td.join("out_dir");
    std::fs::create_dir(&dir_target).expect("create dir target");

    let o = compare_cmd(&a, &b, &[], Some(&dir_target));
    assert_ne!(o.status.code(), Some(0), "writing onto a dir must fail");
    let e = stderr(&o);
    assert!(e.contains("out_dir"), "target not named:\n{e}");
    assert!(
        td.tmp_leftovers().is_empty(),
        "temp files left behind: {:?}",
        td.tmp_leftovers()
    );
    assert!(dir_target.is_dir(), "target dir was replaced by a file");
}
