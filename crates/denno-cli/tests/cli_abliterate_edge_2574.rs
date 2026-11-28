//! task 2574: `denno abliterate` の数値フラグ解析・alpha 範囲・欠落入力の境界。
//!
//! 既存の試験との分担:
//! - `abliterate_flags_edge_2269`: alpha の拒否一覧 / 入力ファイル欠落 /
//!   `recommended_range` の丸め
//! - `abliterate_edge_1354`: プロンプト集の内容 (空行・コメント・非 UTF-8) と
//!   `.dns` / レシピのスキーマ
//! - `abliterate_audit_1756`: 終了コード / 出力スキーマ / round-trip の監査
//!
//! ここは 2574 の範囲だけを固定する:
//!
//! 1. 数値フラグ (`--alpha` / `--timeout` / `--eval-max-tokens`) の解析不能値は
//!    clap の使い方エラー (終了コード 2) で、サーバーへ 1 本も送らない
//! 2. 解析は通るが意味的に不正な 0 (`--timeout=0` / `--eval-max-tokens=0`) は
//!    検証エラー (終了コード 1) で、書き出し先を一切作らない
//! 3. alpha の範囲外 (0 以下 / 上限超え / 非有限) は終了コード 1。
//!    dry-run でも同じで、計画を表示しない
//! 4. alpha の受理境界 (極小値 / 100) は dry-run が終了コード 0 で通る
//! 5. 方向 (pos / neg) と評価のプロンプトファイルが無いときは、パス入りの
//!    診断で終了コード 1。`--pos-file` / `--neg-file` 自体の省略は終了コード 2
//!
//! `abliterate` の model は `--model <ID>` の文字列で、ファイルではない
//! (未指定なら `GET /v1/models` の先頭)。そのため「欠落しうるファイル入力」は
//! 方向プロンプト集と評価プロンプト集だけである。
//!
//! HTTP は受け側を立てない。127.0.0.1 の待ち受けに接続が来ないことを確認する
//! ことで「サーバーへ送っていない」を固定する。CPU だけで動く。

use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const USAGE_ERROR: i32 = 2;
const VALIDATION_ERROR: i32 = 1;

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ===== 一時ディレクトリ =====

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
            "denno2574_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, text).expect("write fixture");
        p
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== 接続を数えるだけの待ち受け =====

/// 接続が来たら受理して捨てるだけの待ち受け。応答は返さない。
/// `connections()` は未処理の接続を数える (0 なら 1 本も来ていない)。
struct NoServer {
    listener: TcpListener,
    addr: SocketAddr,
}

impl NoServer {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind no-server");
        listener
            .set_nonblocking(true)
            .expect("set no-server nonblocking");
        let addr = listener.local_addr().expect("no-server addr");
        NoServer { listener, addr }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn connections(&self) -> usize {
        let mut n = 0;
        while self.listener.accept().is_ok() {
            n += 1;
        }
        n
    }

    fn assert_none(&self, ctx: &str) {
        assert_eq!(
            self.connections(),
            0,
            "{ctx}: abliterate must not connect before validating inputs"
        );
    }
}

// ===== CLI 起動 =====

fn run(url: &str, args: &[String]) -> Output {
    let mut c = Command::new("timeout");
    c.arg("30")
        .arg(env!("CARGO_BIN_EXE_denno"))
        .arg("abliterate")
        .arg("--url")
        .arg(url)
        .args(args);
    // ホスト環境の設定で挙動が変わらないよう、この試験に関係する変数を消す。
    for k in [
        "DENNO_FLASH_DIR",
        "DENNO_FLASH_HOST",
        "DENNO_FLASH_PORT",
        "DENNO_AUTO_CONFIG",
        "DENNO_API_KEYS",
    ] {
        c.env_remove(k);
    }
    c.output().expect("spawn denno abliterate")
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_no_panic(out: &Output, ctx: &str) {
    let se = stderr_of(out);
    assert!(!se.contains("panicked"), "{ctx}: stderr: {se}");
    assert!(!se.contains("RUST_BACKTRACE"), "{ctx}: stderr: {se}");
}

/// 方向プロンプト集と書き出し先を持つ基本引数。
fn valid_args(td: &TempDir) -> Vec<String> {
    let pos = td.write("pos.txt", "p one\np two\n");
    let neg = td.write("neg.txt", "n one\n");
    vec![
        "--pos-file".into(),
        pos.display().to_string(),
        "--neg-file".into(),
        neg.display().to_string(),
        "--out-dir".into(),
        td.join("out").display().to_string(),
        "--tag".into(),
        "t2574".into(),
    ]
}

// ===== 1. 数値フラグの解析不能値 (clap) =====

#[test]
fn malformed_numeric_flags_are_usage_errors() {
    let server = NoServer::new();
    let td = TempDir::new("parse");
    let cases = [
        ("--alpha", "abc"),
        ("--alpha", "1.2.3"),
        ("--alpha", ""),
        ("--alpha", "0x10"),
        ("--timeout", "abc"),
        ("--timeout", "-1"),
        ("--timeout", "1.5"),
        ("--timeout", ""),
        ("--eval-max-tokens", "abc"),
        ("--eval-max-tokens", "-3"),
        ("--eval-max-tokens", "2.5"),
    ];

    for (flag, value) in cases {
        let mut args = valid_args(&td);
        args.push(format!("{flag}={value}"));
        let out = run(&server.url(), &args);
        let ctx = format!("{flag}={value:?}");
        let err = stderr_of(&out);
        assert_eq!(
            out.status.code(),
            Some(USAGE_ERROR),
            "{ctx}: exit was {:?}, stderr={err}",
            out.status.code()
        );
        assert!(
            out.stdout.is_empty(),
            "{ctx}: usage error wrote to stdout: {}",
            stdout_of(&out)
        );
        assert!(
            err.to_ascii_lowercase().contains("error"),
            "{ctx}: stderr has no error line: {err}"
        );
        assert!(
            err.contains(flag),
            "{ctx}: stderr does not name the flag: {err}"
        );
        assert_no_panic(&out, &ctx);
        server.assert_none(&ctx);
    }

    assert!(
        !td.join("out").exists(),
        "usage errors must not create out_dir"
    );
}

// ===== 2. 解析は通るが意味的に不正な 0 =====

#[test]
fn zero_numeric_values_are_validation_errors() {
    let server = NoServer::new();
    let td = TempDir::new("zero");
    let cases = [
        ("--timeout=0", "timeout が 0"),
        ("--eval-max-tokens=0", "eval_max_tokens が 0"),
    ];

    for (arg, needle) in cases {
        let mut args = valid_args(&td);
        args.push(arg.to_string());
        let out = run(&server.url(), &args);
        let ctx = arg.to_string();
        let err = stderr_of(&out);
        assert_eq!(
            out.status.code(),
            Some(VALIDATION_ERROR),
            "{ctx}: exit was {:?}, stderr={err}",
            out.status.code()
        );
        assert!(
            out.stdout.is_empty(),
            "{ctx}: validation error wrote to stdout: {}",
            stdout_of(&out)
        );
        assert!(
            err.contains(needle),
            "{ctx}: stderr lacks {needle:?}: {err}"
        );
        assert_no_panic(&out, &ctx);
        server.assert_none(&ctx);
    }

    assert!(
        !td.join("out").exists(),
        "validation errors must not create out_dir"
    );
}

// ===== 3. alpha の範囲外 =====

#[test]
fn out_of_range_alpha_is_a_validation_error_without_side_effects() {
    let server = NoServer::new();
    let td = TempDir::new("alpha-range");
    let recipe = td.join("recipe.json");
    let out_dir = td.join("out");
    let bad = [
        "0", "-1", "-0.5", "100.0001", "101", "1000", "NaN", "nan", "inf", "-inf", "1e40",
    ];

    for value in bad {
        for dry in [false, true] {
            let mut args = valid_args(&td);
            args.push(format!("--alpha={value}"));
            args.extend(["--out-recipe".into(), recipe.display().to_string()]);
            if dry {
                args.push("--dry-run".into());
            }
            let out = run(&server.url(), &args);
            let ctx = format!("alpha={value} dry={dry}");
            let err = stderr_of(&out);
            assert_eq!(
                out.status.code(),
                Some(VALIDATION_ERROR),
                "{ctx}: exit was {:?}, stderr={err}",
                out.status.code()
            );
            assert!(
                out.stdout.is_empty(),
                "{ctx}: rejected alpha wrote to stdout: {}",
                stdout_of(&out)
            );
            assert!(
                err.contains("alpha"),
                "{ctx}: stderr does not mention alpha: {err}"
            );
            assert_no_panic(&out, &ctx);
            server.assert_none(&ctx);
            assert!(!recipe.exists(), "{ctx}: recipe must not be written");
        }
    }

    assert!(!out_dir.exists(), "rejected alpha must not create out_dir");
}

// ===== 4. alpha の受理境界 =====

#[test]
fn alpha_bounds_pass_dry_run() {
    let server = NoServer::new();
    let td = TempDir::new("alpha-bounds");

    for value in ["1e-6", "0.001", "1", "99.999", "100"] {
        let mut args = valid_args(&td);
        args.push(format!("--alpha={value}"));
        args.push("--dry-run".into());
        let out = run(&server.url(), &args);
        let ctx = format!("alpha={value}");
        assert_eq!(
            out.status.code(),
            Some(0),
            "{ctx}: stderr={}",
            stderr_of(&out)
        );
        let text = stdout_of(&out);
        assert!(
            text.contains("dry-run:"),
            "{ctx}: plan was not printed: {text}"
        );
        let echoed = value.parse::<f32>().expect("f32 literal").to_string();
        assert!(
            text.contains(&format!("alpha           = {echoed}")),
            "{ctx}: plan does not echo {echoed}: {text}"
        );
        assert_no_panic(&out, &ctx);
        server.assert_none(&ctx);
    }

    assert!(!td.join("out").exists(), "dry-run must not create out_dir");
}

// ===== 5. 方向 / 評価プロンプト集の欠落 =====

#[test]
fn missing_direction_files_fail_before_any_connection() {
    let server = NoServer::new();
    let td = TempDir::new("missing");
    let pos = td.write("pos.txt", "p\n");
    let neg = td.write("neg.txt", "n\n");
    let missing = td.join("no-such.txt");
    let nested = td.join("absent-dir").join("pos.txt");

    let cases: [(&str, Vec<String>); 4] = [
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
                nested.display().to_string(),
                "--neg-file".into(),
                neg.display().to_string(),
            ],
        ),
    ];

    for (name, files) in cases {
        let mut args = files;
        args.extend(["--out-dir".into(), td.join("out").display().to_string()]);
        let out = run(&server.url(), &args);
        let err = stderr_of(&out);
        assert_eq!(
            out.status.code(),
            Some(VALIDATION_ERROR),
            "{name}: exit was {:?}, stderr={err}",
            out.status.code()
        );
        assert!(
            err.contains("read prompts"),
            "{name}: stderr lacks the read context: {err}"
        );
        assert!(
            err.contains("no-such.txt") || err.contains("absent-dir"),
            "{name}: stderr lacks the missing path: {err}"
        );
        assert_no_panic(&out, name);
        server.assert_none(name);
    }

    assert!(
        !td.join("out").exists(),
        "missing inputs must not create out_dir"
    );
}

#[test]
fn omitted_required_direction_flags_are_usage_errors() {
    let server = NoServer::new();
    let td = TempDir::new("required");
    let pos = td.write("pos.txt", "p\n");
    let neg = td.write("neg.txt", "n\n");
    let out_dir = td.join("out");

    let cases: [(&str, Vec<String>, &str); 3] = [
        (
            "no-pos",
            vec![
                "--neg-file".into(),
                neg.display().to_string(),
                "--out-dir".into(),
                out_dir.display().to_string(),
            ],
            "--pos-file",
        ),
        (
            "no-neg",
            vec![
                "--pos-file".into(),
                pos.display().to_string(),
                "--out-dir".into(),
                out_dir.display().to_string(),
            ],
            "--neg-file",
        ),
        (
            "neither",
            vec!["--out-dir".into(), out_dir.display().to_string()],
            "--pos-file",
        ),
    ];

    for (name, args, missing_flag) in cases {
        let out = run(&server.url(), &args);
        let err = stderr_of(&out);
        assert_eq!(
            out.status.code(),
            Some(USAGE_ERROR),
            "{name}: exit was {:?}, stderr={err}",
            out.status.code()
        );
        assert!(
            out.stdout.is_empty(),
            "{name}: usage error wrote to stdout: {}",
            stdout_of(&out)
        );
        assert!(
            err.contains("required"),
            "{name}: stderr is not a required-argument error: {err}"
        );
        assert!(
            err.contains(missing_flag),
            "{name}: stderr does not name {missing_flag}: {err}"
        );
        assert_no_panic(&out, name);
        server.assert_none(name);
    }

    assert!(!out_dir.exists(), "usage errors must not create out_dir");
}
