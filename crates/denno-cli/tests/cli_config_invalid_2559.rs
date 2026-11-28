//! task 2559: `denno serve-flash --print-config` の壊れた TOML / env と
//! 秘密名キーの伏せ字を、実バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! GPU もネットワークも使わない。`--print-config` は解決結果を出すだけで
//! サーバーを起動しないため、モデルファイルも要らない。
//!
//! 確かめること:
//! 1. 秘密名のキー (`api_key` / `hf_token` / `db-password` など) の値が
//!    構文エラーになっても、stderr に値そのものが出ず `<redacted>` になる。
//!    行番号は残る。
//! 2. 秘密名のキーが未知キーでも、エラーは名前だけを出して値を出さない。
//! 3. 壊れた env (整数キーに非整数 / 範囲外) は名前と値付きで非ゼロ終了し、
//!    秘密名の env は警告されるが値は出ない。
//! 4. 正しい設定ファイルの `--print-config` は 2 回で完全一致し、キー順は
//!    `config::KEYS` の順、出力はそのまま設定ファイルとして読み直せる。
//!
//! 値の伏せ字は「名前だけで判定する」規約 (`config::diag::is_secret_name`) に
//! 従う。ここでは sentinel 文字列を埋めて、stdout / stderr のどこにも
//! 現れないことを直接確かめる。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// 補助
// ---------------------------------------------------------------------------

/// テストごとの一時ディレクトリ。Drop で丸ごと消す。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("denno2559_{}_{}_{}", std::process::id(), n, tag));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write config");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// `denno` を最小 env で起動する。`env_clear` で親の `DENNO_*` を落とし、
/// 出力がホスト環境に左右されないようにする。
fn denno(cwd: &Path, tmp: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(cwd);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("TMPDIR", tmp);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn run(envs: &[(&str, &str)], args: &[&str]) -> Output {
    let cwd = TempDir::new("cwd");
    let tmp = TempDir::new("tmp");
    denno(&cwd.path, &tmp.path, envs, args)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn config_arg(path: &Path) -> String {
    path.to_str().expect("temp path is UTF-8").to_string()
}

fn assert_no_panic(o: &Output, what: &str) {
    let e = stderr(o);
    assert!(!e.contains("panicked at"), "{what} panicked:\n{e}");
}

/// `key = value  # source: ...` の行からキーだけを順に取り出す。
/// コメント行 (`# ...`) は無視する。
fn key_order(out: &str) -> Vec<String> {
    let mut keys = Vec::new();
    for line in out.lines().skip(1) {
        if line.starts_with('#') {
            continue;
        }
        let Some((key, _)) = line.split_once(" = ") else {
            continue;
        };
        keys.push(key.to_string());
    }
    keys
}

/// `key = value  # source: ...` から `key = value` だけを残す。
/// 出所コメントは設定ファイルのパスを含むため、読み直し比較では落とす。
fn value_lines(out: &str) -> Vec<String> {
    let mut v = Vec::new();
    for line in out.lines().skip(1) {
        if line.starts_with('#') {
            continue;
        }
        let Some((body, _)) = line.split_once("  # source: ") else {
            continue;
        };
        v.push(body.to_string());
    }
    v
}

// ---------------------------------------------------------------------------
// 1. 秘密名キーの構文エラーで値が漏れない
// ---------------------------------------------------------------------------

#[test]
fn malformed_secret_key_value_is_redacted_in_stderr() {
    // (キー, 設定ファイル本文, エラーに残るはずの断片, `<redacted>` が出るか)
    let cases: [(&str, &str, &str, bool); 5] = [
        ("api_key", "api_key = zq2559sentinel1\n", "未対応", true),
        (
            "hf_token",
            "hf_token = \"zq2559sentinel2\" trailing\n",
            "余分な文字",
            true,
        ),
        ("db-password", "db-password = 12.5\n", "未対応", true),
        ("x-api-key", "x-api-key = 'zq2559sentinel3\n", "閉じ", false),
        (
            "client_secret",
            "client_secret = \"zq2559sentinel4\n",
            "閉じ",
            false,
        ),
    ];

    for (key, body, want_err, want_redacted) in cases {
        let td = TempDir::new("secretparse");
        // 1 行目は正常なキー。エラーは 2 行目に出る (行番号が固定される)。
        let cfg = td.write("bad.toml", &format!("dir = \"/models/2559\"\n{body}"));
        let o = run(
            &[],
            &[
                "serve-flash",
                "--print-config",
                "--config",
                &config_arg(&cfg),
            ],
        );
        assert_no_panic(&o, key);
        assert_eq!(
            o.status.code(),
            Some(1),
            "{key}: expected non-zero exit\nstderr:\n{}",
            stderr(&o)
        );
        assert!(stdout(&o).is_empty(), "{key}: stdout not empty");
        let e = stderr(&o);
        assert!(e.contains(":2:"), "{key}: missing line number:\n{e}");
        assert!(e.contains(want_err), "{key}: missing {want_err:?}:\n{e}");
        // 値そのものは絶対に出さない。
        for sentinel in [
            "zq2559sentinel1",
            "zq2559sentinel2",
            "zq2559sentinel3",
            "zq2559sentinel4",
        ] {
            assert!(!e.contains(sentinel), "{key}: leaked {sentinel}:\n{e}");
        }
        assert!(!e.contains("12.5"), "{key}: leaked numeric value:\n{e}");
        if want_redacted {
            assert!(e.contains("<redacted>"), "{key}: no <redacted>:\n{e}");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 秘密名の未知キーは名前だけを出す
// ---------------------------------------------------------------------------

#[test]
fn unknown_secret_key_shows_name_but_not_value() {
    let td = TempDir::new("unknownsecret");
    let cfg = td.write(
        "unknown.toml",
        "dir = \"/models/2559\"\nhf_token = \"zq2559sentinel5\"\n",
    );
    let o = run(
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &config_arg(&cfg),
        ],
    );
    assert_no_panic(&o, "unknown secret key");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).is_empty());
    let e = stderr(&o);
    assert!(e.contains("未知のキー `hf_token`"), "{e}");
    assert!(e.contains(":2:"), "{e}");
    assert!(!e.contains("zq2559sentinel5"), "leaked value:\n{e}");
}

// ---------------------------------------------------------------------------
// 3. 壊れた env の報告と、秘密 env の伏せ字
// ---------------------------------------------------------------------------

#[test]
fn malformed_env_integer_reports_name_and_value() {
    // 非秘密の整数キーは、原因究明のため値も出してよい。
    for (env, value, want) in [
        ("DENNO_FLASH_PORT", "http", "http"),
        ("DENNO_FLASH_MAX_TOKENS", "0", "範囲は 1..="),
        ("DENNO_FLASH_MAX_CTX", "-3", "整数 1..="),
    ] {
        let o = run(&[(env, value)], &["serve-flash", "--print-config"]);
        assert_no_panic(&o, env);
        assert_eq!(o.status.code(), Some(1), "{env}: stderr:\n{}", stderr(&o));
        assert!(stdout(&o).is_empty(), "{env}: stdout not empty");
        let e = stderr(&o);
        assert!(e.contains(env), "{env}: name missing:\n{e}");
        assert!(e.contains(want), "{env}: expected {want:?}:\n{e}");
    }
}

#[test]
fn secret_env_value_is_not_leaked_in_diagnostics() {
    let envs = [
        ("DENNO_API_KEY", "zq2559sentinel6"),
        ("DENNO_HF_TOKEN", "zq2559sentinel7"),
        ("DENNO_DB_PASSWORD", "zq2559sentinel8"),
    ];
    let o = run(&envs, &["serve-flash", "--print-config"]);
    assert_no_panic(&o, "secret env");
    // 未知の DENNO_* は警告だけ。--print-config は 0 で終わる。
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let out = stdout(&o);
    let err = stderr(&o);
    assert!(
        out.starts_with("# denno serve-flash resolved config"),
        "{out}"
    );
    for (name, sentinel) in envs {
        assert!(
            err.contains(name),
            "{name}: 警告に名前が無い (読まれない env は報告する規約):\n{err}"
        );
        assert!(!out.contains(sentinel), "{name}: leaked to stdout:\n{out}");
        assert!(!err.contains(sentinel), "{name}: leaked to stderr:\n{err}");
    }

    // 診断行の並びも 2 回で一致する (BTreeMap 由来の安定順)。
    let again = run(&envs, &["serve-flash", "--print-config"]);
    assert_eq!(again.status.code(), Some(0));
    assert_eq!(stdout(&again), out, "stdout differs between runs");
    assert_eq!(stderr(&again), err, "stderr differs between runs");
}

// ---------------------------------------------------------------------------
// 4. 正しい設定は決定的に表示され、そのまま読み直せる
// ---------------------------------------------------------------------------

const VALID_CONFIG: &str = "# 2559: 全キーを埋めた設定\n\
dir = \"/models/2559\"\n\
host = \"127.0.0.1\"\n\
port = 9319\n\
max_ctx = 4096\n\
name = \"cfg-name\"\n\
max_tokens = 256\n\
mtp_path = \"/models/2559/mtp.safetensors\"\n\
kv_slots = 3\n\
steer_recipe = \"/models/2559/recipe.json\"\n\
vram_budget = \"auto\"\n";

#[test]
fn valid_config_prints_deterministically() {
    let td = TempDir::new("valid");
    let cfg = td.write("valid.toml", VALID_CONFIG);
    let args = [
        "serve-flash",
        "--print-config",
        "--config",
        &config_arg(&cfg),
    ];

    let first = run(&[], &args);
    let second = run(&[], &args);
    assert_no_panic(&first, "valid config");
    assert_eq!(first.status.code(), Some(0), "stderr:\n{}", stderr(&first));
    assert_eq!(second.status.code(), Some(0));

    let out1 = stdout(&first);
    let out2 = stdout(&second);
    assert_eq!(out1, out2, "print-config is not deterministic");
    assert_eq!(
        stderr(&first),
        stderr(&second),
        "stderr differs between runs"
    );
    // 正しい設定 + 空 env では警告が無い。
    assert!(
        stderr(&first).is_empty(),
        "unexpected stderr:\n{}",
        stderr(&first)
    );

    // 非 TTY 向けの素のテキスト。
    assert!(out1.ends_with('\n'), "missing trailing newline:\n{out1}");
    assert!(!out1.contains('\r'), "CR in output");
    assert!(!out1.contains("\u{1b}["), "ANSI escape in output");

    // キー順は config::KEYS の順で固定。
    let want_keys = [
        "dir",
        "host",
        "port",
        "max_ctx",
        "name",
        "max_tokens",
        "mtp_path",
        "kv_slots",
        "steer_recipe",
        "vram_budget",
    ];
    assert_eq!(
        key_order(&out1),
        want_keys.iter().map(|k| k.to_string()).collect::<Vec<_>>(),
        "key order changed:\n{out1}"
    );

    // 全キーが設定ファイル由来で、値もそのまま。
    let src = format!("config {}", cfg.display());
    let got = value_lines(&out1);
    assert_eq!(got.len(), want_keys.len(), "{out1}");
    for (line, key) in got.iter().zip(want_keys) {
        assert!(line.starts_with(&format!("{key} = ")), "{line}");
    }
    for needle in [
        "dir = \"/models/2559\"",
        "port = 9319",
        "name = \"cfg-name\"",
        "kv_slots = 3",
        "vram_budget = \"auto\"",
    ] {
        assert!(out1.contains(needle), "missing {needle:?}:\n{out1}");
    }
    for line in out1.lines().skip(1) {
        assert!(line.ends_with(&format!("  # source: {src}")), "{line}");
    }
}

#[test]
fn rendered_config_can_be_read_back_as_config() {
    let td = TempDir::new("roundtrip");
    let cfg = td.write("valid.toml", VALID_CONFIG);
    let o = run(
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &config_arg(&cfg),
        ],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let rendered = stdout(&o);
    assert!(!rendered.is_empty());

    // 表示結果をそのまま設定ファイルとして読み直す (コメント付きでも通る)。
    let again = td.write("rendered.toml", &rendered);
    let o2 = run(
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &config_arg(&again),
        ],
    );
    assert_no_panic(&o2, "round-trip");
    assert_eq!(o2.status.code(), Some(0), "stderr:\n{}", stderr(&o2));
    assert!(stderr(&o2).is_empty(), "stderr:\n{}", stderr(&o2));

    // 出所コメントだけが変わり、`key = value` は完全一致する。
    assert_eq!(
        value_lines(&stdout(&o2)),
        value_lines(&rendered),
        "rendered config does not round-trip:\n{rendered}"
    );
}
