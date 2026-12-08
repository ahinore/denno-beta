//! task 4914: CPU-only 監査 — `denno` サブコマンドの引数 / 環境変数 / パス境界と
//! 機械可読出力を、実バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! 既存の試験 (4734 / 2369 / 4844 など) との重複を避け、次の「壊れ方」だけを見る:
//!
//! 1. 引数・環境変数の境界: ポート範囲外 / 負・0 の数値 / 空文字 / 非常に長い
//!    引数 / 衝突するフラグは、panic (終了 101) せず clap (終了 2) か
//!    実行時エラー (終了 1) で止まり、stderr にフラグ名が出る。
//! 2. パスとシンボリックリンク: 存在しないディレクトリ / 通常ファイル /
//!    壊れた・循環シンボリックリンク / 読めないディレクトリ / 空白・Unicode の
//!    パスで panic しない。`models` はキャッシュ根がファイルでも panic しない。
//! 3. 機械可読出力: `--json` は制御文字・引用符・Unicode を含む環境変数でも
//!    妥当な JSON 1 個のまま (生の制御バイトを stdout に出さない)。
//!    `--print-config` は値を 1 行に畳み、制御文字を TOML エスケープにする
//!    (task 4914 で修正: 以前は BEL / ESC / DEL が生のまま出ていた)。
//!    設定ファイルのパスに改行があっても `# source:` コメントで行が増殖しない。
//! 4. 秘密の伏せ字: `DENNO_API_KEY` の値と、秘密名を含む設定行の値は
//!    stdout / stderr のどちらにも出ない。
//!
//! モデル / ネットワーク / GPU は触らない (合成の一時ファイルだけ)。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

const CLAP_ERROR: i32 = 2;
const RUNTIME_ERROR: i32 = 1;
const TOKENIZE_PATH_ERROR: i32 = 3;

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
            "denno4914_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== CLI 起動 (環境を隔離する) =====

/// 子プロセスの環境を丸ごと差し替える。ホストの `DENNO_*` / `HOME` /
/// `RUST_LOG` で挙動が変わらないようにするため `env_clear` を使う。
fn run_in(args: &[&str], envs: &[(&str, &str)], home: &Path) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.env_clear();
    cmd.env("HOME", home);
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("NO_COLOR", "1");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn denno")
}

/// 既定の隔離環境 (HOME は空の一時ディレクトリ)。
fn denno(home: &Path, args: &[&str]) -> Output {
    run_in(args, &[], home)
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("stdout utf8")
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

// ===== 共通の契約 =====

/// panic (終了 101) でもシグナル死でもないこと。
fn assert_no_panic(out: &Output, what: &str) {
    let code = out
        .status
        .code()
        .unwrap_or_else(|| panic!("{what}: 終了コードが無い (シグナルで死んだ?)"));
    assert_ne!(code, 101, "{what}: exit 101 = panic\n{}", stderr_of(out));
    assert!(
        !stderr_of(out).contains("panicked"),
        "{what}: stderr に panic\n{}",
        stderr_of(out)
    );
}

/// 実行時エラー (終了 1) の契約: stderr に 1 行以上、stdout は空。
fn assert_runtime_error(out: &Output, what: &str) {
    assert_no_panic(out, what);
    assert_eq!(
        out.status.code(),
        Some(RUNTIME_ERROR),
        "{what}: 終了コード (stderr={})",
        stderr_of(out)
    );
    assert!(
        !stderr_of(out).trim().is_empty(),
        "{what}: stderr が空 (構造化メッセージが無い)"
    );
    assert!(
        out.stdout.is_empty(),
        "{what}: stdout は空のはず: {:?}",
        stdout_of(out)
    );
}

/// stdout に生の制御バイト (改行を除く) / DEL が無いこと。機械可読出力の前提。
fn assert_no_raw_controls(bytes: &[u8], what: &str) {
    for (i, b) in bytes.iter().enumerate() {
        assert!(
            *b == b'\n' || (*b >= 0x20 && *b != 0x7f),
            "{what}: 生の制御バイト {b:#04x} が stdout の {i} バイト目にある"
        );
    }
}

fn json_of(out: &Output) -> serde_json::Value {
    let s = stdout_of(out);
    serde_json::from_str(s.trim())
        .unwrap_or_else(|e| panic!("stdout が JSON 1 個でない: {e}\n{s}"))
}

// ===== 1. 引数・環境変数の境界 =====

#[test]
fn argument_bounds_fail_cleanly_with_flag_name() {
    let td = TempDir::new("args");
    let home = td.as_path();

    // (args, 期待する終了コード, stderr に必ず出る文字列)
    let cases: &[(&[&str], i32, &str)] = &[
        // ポート範囲外 / 負値は clap が値として弾く (フラグ名がエラーに出る)。
        (&["serve", "repo/x", "--port", "70000"], CLAP_ERROR, "--port"),
        (&["serve", "repo/x", "--port", "-1"], CLAP_ERROR, "--port"),
        (
            &["serve-flash", "--print-config", "--port", "65536"],
            CLAP_ERROR,
            "--port",
        ),
        (
            &["serve-flash", "--print-config", "--max-ctx", "-1"],
            CLAP_ERROR,
            "--max-ctx",
        ),
        // 範囲検査は clap の後 (config 解決) で行う。終了 1 + キー名。
        (
            &["serve-flash", "--print-config", "--max-ctx", "0"],
            RUNTIME_ERROR,
            "max_ctx",
        ),
        (
            &["serve-flash", "--print-config", "--max-tokens", "0"],
            RUNTIME_ERROR,
            "max_tokens",
        ),
        (
            &["serve-flash", "--print-config", "--kv-slots", "9"],
            RUNTIME_ERROR,
            "kv_slots",
        ),
        (
            &["serve-flash", "--print-config", "--vram-budget", "bogus"],
            RUNTIME_ERROR,
            "vram_budget",
        ),
        (
            &["serve-flash", "--print-config", "--name", ""],
            RUNTIME_ERROR,
            "--name",
        ),
        // bench: 空要素は clap、0 は実行時検査。
        (&["bench", "--pp", ""], CLAP_ERROR, "--pp"),
        (&["bench", "--pp", "0"], RUNTIME_ERROR, "--pp"),
        (
            &["bench", "--pp", "1", "--rounds", "0"],
            RUNTIME_ERROR,
            "--rounds",
        ),
        (&["bench", "--tg", "0"], RUNTIME_ERROR, "--tg"),
        (
            &["bench", "--compare-json", "x.json"],
            RUNTIME_ERROR,
            "--compare-json",
        ),
        (
            &["bench", "--fail-on-regress-pct", "5"],
            RUNTIME_ERROR,
            "--fail-on-regress-pct",
        ),
        // NaN の閾値は退行検出を黙って無効にするので拒否する。
        (
            &[
                "bench",
                "--compare",
                "a.json",
                "b.json",
                "--fail-on-regress-pct",
                "NaN",
            ],
            RUNTIME_ERROR,
            "finite",
        ),
        // 非有限 / 負のサンプリング値は送信前に止める。
        (
            &["chat", "--temperature", "NaN"],
            RUNTIME_ERROR,
            "--temperature",
        ),
        (
            &[
                "generate",
                "repo/x",
                "--prompt",
                "hi",
                "--temperature",
                "NaN",
            ],
            RUNTIME_ERROR,
            "--temperature",
        ),
        (
            &[
                "generate",
                "repo/x",
                "--prompt",
                "hi",
                "--repetition-penalty",
                "inf",
            ],
            RUNTIME_ERROR,
            "--repetition-penalty",
        ),
        (
            &[
                "generate",
                "repo/x",
                "--prompt",
                "hi",
                "--no-repeat-ngram-size",
                "1",
            ],
            RUNTIME_ERROR,
            "--no-repeat-ngram-size",
        ),
        // 衝突するフラグ / 必須引数の欠落。
        (
            &["tokenize", "--dir", "x", "--text", "a", "--stdin"],
            CLAP_ERROR,
            "cannot be used with",
        ),
        (&["pull"], CLAP_ERROR, "required"),
        (&["info"], CLAP_ERROR, "required"),
        (&["doctor", "--json", "--bogus"], CLAP_ERROR, "--bogus"),
    ];

    for (args, code, needle) in cases {
        let what = args.join(" ");
        let out = denno(home, args);
        assert_no_panic(&out, &what);
        assert_eq!(
            out.status.code(),
            Some(*code),
            "{what}: 終了コード (stderr={})",
            stderr_of(&out)
        );
        assert!(
            stderr_of(&out).contains(needle),
            "{what}: stderr に {needle:?} が無い: {}",
            stderr_of(&out)
        );
        assert!(
            out.stdout.is_empty(),
            "{what}: stdout は空のはず: {:?}",
            stdout_of(&out)
        );
    }

    // 非常に長い引数でも panic しない (終了コードは問わない)。
    let long_host = "h".repeat(100_000);
    let out = denno(
        home,
        &["serve-flash", "--print-config", "--host", &long_host],
    );
    assert_no_panic(&out, "very long --host");
    if out.status.success() {
        assert_eq!(
            stdout_of(&out).lines().count(),
            11,
            "長い host でも 1 キー 1 行"
        );
    }
}

// ===== 2. パスとシンボリックリンク =====

#[test]
fn path_and_symlink_edges_fail_cleanly() {
    let td = TempDir::new("paths");
    let home = td.as_path();

    // 存在しないディレクトリ / 通常ファイル。
    let missing = td.join("nope");
    for dir in [missing.clone(), td.write("plain.txt", b"x")] {
        let out = denno(home, &["doctor", "--dir", &dir.to_string_lossy()]);
        assert_runtime_error(&out, "doctor --dir (not a directory)");
        assert!(
            stderr_of(&out).contains("を読めない"),
            "stderr: {}",
            stderr_of(&out)
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::{symlink, PermissionsExt};

        // 壊れたシンボリックリンク / 循環シンボリックリンク。
        let broken = td.join("broken.gguf");
        symlink(td.join("does-not-exist"), &broken).expect("symlink broken");
        let loop_a = td.join("loopA");
        let loop_b = td.join("loopB");
        symlink(&loop_b, &loop_a).expect("symlink loopA");
        symlink(&loop_a, &loop_b).expect("symlink loopB");

        for (what, path) in [("broken", &broken), ("circular", &loop_a)] {
            let out = denno(home, &["inspect", &path.to_string_lossy()]);
            assert_runtime_error(&out, &format!("inspect {what} symlink"));
            assert!(
                stderr_of(&out).contains("stat"),
                "inspect {what}: stderr: {}",
                stderr_of(&out)
            );

            let out = denno(home, &["doctor", "--dir", &path.to_string_lossy()]);
            assert_runtime_error(&out, &format!("doctor --dir {what} symlink"));
            assert!(
                stderr_of(&out).contains("を読めない"),
                "doctor {what}: stderr: {}",
                stderr_of(&out)
            );
        }

        // `info` の repo 引数が壊れたシンボリックリンクでも panic しない。
        let out = denno(home, &["info", &broken.to_string_lossy()]);
        assert_runtime_error(&out, "info broken symlink");

        // 読めないディレクトリ (root で走ると読めてしまうので、読めたら skip)。
        let locked = td.join("locked");
        std::fs::create_dir(&locked).expect("mkdir locked");
        std::fs::write(locked.join("m.gguf"), b"GGUF").expect("write locked");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 000");
        if std::fs::read_dir(&locked).is_err() {
            let out = denno(home, &["doctor", "--dir", &locked.to_string_lossy()]);
            assert_runtime_error(&out, "doctor --dir (unreadable)");
            assert!(
                stderr_of(&out).contains("を読めない"),
                "stderr: {}",
                stderr_of(&out)
            );
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 755");
    }

    // `tokenize --dir` が無い/辿れないディレクトリは終了 3 (使い方でも GGUF でもない)。
    let out = denno(
        home,
        &[
            "tokenize",
            "--dir",
            &td.join("missing-dir").to_string_lossy(),
            "--text",
            "x",
        ],
    );
    assert_no_panic(&out, "tokenize missing dir");
    assert_eq!(
        out.status.code(),
        Some(TOKENIZE_PATH_ERROR),
        "stderr={}",
        stderr_of(&out)
    );

    // 空白 / Unicode を含む設定ファイルのパスはそのまま開ける。
    let cfg = td.write("sp ace/設定 ファイル.toml", b"host = \"127.0.0.1\"\n");
    let out = denno(
        home,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &cfg.to_string_lossy(),
        ],
    );
    assert_no_panic(&out, "config path with spaces/unicode");
    assert!(
        out.status.success(),
        "stderr={}",
        stderr_of(&out)
    );
    assert!(
        stdout_of(&out).contains("host = \"127.0.0.1\""),
        "{}",
        stdout_of(&out)
    );
}

#[test]
fn models_survives_hostile_cache_root() {
    // キャッシュ根が通常ファイル: 中身は列挙できないが panic しない。
    let td = TempDir::new("models");
    std::fs::create_dir_all(td.join(".cache/denno")).expect("mkdir cache");
    std::fs::write(td.join(".cache/denno/hub"), b"not a dir").expect("write hub");
    let out = denno(td.as_path(), &["models"]);
    assert_no_panic(&out, "models with file as hub");
    assert_eq!(
        out.status.code(),
        Some(RUNTIME_ERROR),
        "stderr={}",
        stderr_of(&out)
    );
    assert!(
        !stderr_of(&out).trim().is_empty(),
        "models: stderr が空 (構造化メッセージが無い)"
    );

    // 正常なキャッシュ根: Unicode のモデル名を 1 行で出す。
    let td = TempDir::new("models-ok");
    let hub = td.join(".cache/denno/hub");
    std::fs::create_dir_all(hub.join("models--org--モデル")).expect("mkdir model");
    let out = denno(td.as_path(), &["models"]);
    assert_no_panic(&out, "models ok");
    assert!(out.status.success(), "stderr={}", stderr_of(&out));
    assert_eq!(
        stdout_of(&out).trim(),
        "org/モデル",
        "stdout={:?}",
        stdout_of(&out)
    );
}

// ===== 3. 機械可読出力 (`--json` / `--print-config`) =====

/// 制御文字・引用符・バックスラッシュ・Unicode を全部含む値。
const HOSTILE: &str = "a\u{07}b\tc\nd\"e\\f \u{1b}[31mred é\u{85}g";

#[test]
fn json_output_is_valid_and_escaped_under_hostile_env() {
    let td = TempDir::new("json");
    let home = td.as_path();
    let secret = "SECRET-VALUE-4914";

    let out = run_in(
        &["doctor", "--json"],
        &[
            ("DENNO_FLASH_NAME", HOSTILE),
            ("DENNO_API_KEY", secret),
            ("DENNO_MAX_TOKENS", "4096"),
            ("RUST_LOG", "trace"),
        ],
        home,
    );
    assert_no_panic(&out, "doctor --json hostile env");
    assert!(out.status.success(), "stderr={}", stderr_of(&out));
    // 生の制御バイト (改行以外) を stdout に出さない。RUST_LOG=trace でも
    // ログが stdout に混ざって JSON を壊さないことの確認でもある。
    assert_no_raw_controls(&out.stdout, "doctor --json");
    let v = json_of(&out);

    let entries = v["env"]["entries"].as_array().expect("env.entries");
    let name = entries
        .iter()
        .find(|e| e["key"] == "DENNO_FLASH_NAME")
        .expect("DENNO_FLASH_NAME entry");
    assert_eq!(name["value"], HOSTILE, "値は往復して一致する");
    assert_eq!(name["redacted"], false);

    // 秘密は値も名前も出さない (名前は redacted_keys にだけ出る)。
    let raw = stdout_of(&out);
    assert!(!raw.contains(secret), "API キーの値が漏れた:\n{raw}");
    let redacted = v["env"]["redacted_keys"]
        .as_array()
        .expect("redacted_keys");
    assert!(
        redacted.iter().any(|k| k == "DENNO_API_KEY"),
        "DENNO_API_KEY が redacted_keys に無い: {redacted:?}"
    );
    let api = entries
        .iter()
        .find(|e| e["key"] == "DENNO_API_KEY")
        .expect("DENNO_API_KEY entry");
    assert_eq!(api["value"], "<redacted>");
    assert_eq!(api["redacted"], true);

    // `version --json` も 1 個の妥当な JSON。
    let out = run_in(&["version", "--json"], &[("RUST_LOG", "trace")], home);
    assert_no_panic(&out, "version --json");
    assert!(out.status.success(), "stderr={}", stderr_of(&out));
    assert_no_raw_controls(&out.stdout, "version --json");
    let v = json_of(&out);
    assert!(v["version"].is_string(), "version={}", v["version"]);
    assert!(v["profile"].is_string(), "profile={}", v["profile"]);
}

/// `render()` の 1 キー 1 行を崩さない行だけか。
fn assert_print_config_shape(text: &str, what: &str) {
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 11, "{what}: 行数 (header + 10 keys):\n{text}");
    for line in &lines[1..] {
        let ok = line.starts_with("# ")
            || line
                .split_once(" = ")
                .is_some_and(|(key, _)| !key.is_empty() && !key.contains(char::is_whitespace));
        assert!(ok, "{what}: 設定行の形でない: {line:?}");
    }
}

#[test]
fn print_config_escapes_controls_and_roundtrips() {
    let td = TempDir::new("printcfg");
    let home = td.as_path();

    let out = run_in(
        &["serve-flash", "--print-config"],
        &[("DENNO_FLASH_NAME", HOSTILE)],
        home,
    );
    assert_no_panic(&out, "print-config hostile env");
    assert!(out.status.success(), "stderr={}", stderr_of(&out));
    assert_no_raw_controls(&out.stdout, "print-config");
    let text = stdout_of(&out);
    assert_print_config_shape(&text, "print-config hostile env");

    // 制御文字は TOML エスケープになる (BEL / ESC / NEL)。改行 / タブも従来どおり。
    for needle in ["\\u0007", "\\u001B", "\\u0085", "\\n", "\\t"] {
        assert!(text.contains(needle), "{needle:?} が無い:\n{text}");
    }
    // 引用符とバックスラッシュは文字列としてエスケープされる。
    assert!(text.contains("\\\""), "引用符のエスケープが無い:\n{text}");
    assert!(text.contains("\\\\"), "バックスラッシュのエスケープが無い:\n{text}");

    // 出力をそのまま設定ファイルとして読み戻すと、同じ値に戻る。
    let cfg = td.write("roundtrip.toml", text.as_bytes());
    let back = denno(
        home,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &cfg.to_string_lossy(),
        ],
    );
    assert_no_panic(&back, "print-config roundtrip");
    assert!(back.status.success(), "stderr={}", stderr_of(&back));
    let back_text = stdout_of(&back);
    assert_print_config_shape(&back_text, "print-config roundtrip");
    let name_value = |s: &str| {
        let line = s
            .lines()
            .find(|l| l.starts_with("name = "))
            .expect("name line");
        // `# source:` 以降は出所表示なので値の比較から外す。
        line.split_once("  # source:").map_or(line, |(v, _)| v).to_string()
    };
    assert_eq!(
        name_value(&text),
        name_value(&back_text),
        "name の往復が一致しない"
    );

    // 設定ファイルのパスに改行があっても `# source:` で行が増殖しない。
    let weird_dir = td.join("cfg\ndir");
    std::fs::create_dir_all(&weird_dir).expect("mkdir weird");
    let weird = weird_dir.join("x.toml");
    std::fs::write(&weird, b"host = \"127.0.0.1\"\n").expect("write weird");
    let out = denno(
        home,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &weird.to_string_lossy(),
        ],
    );
    assert_no_panic(&out, "print-config path with newline");
    assert!(out.status.success(), "stderr={}", stderr_of(&out));
    assert_no_raw_controls(&out.stdout, "print-config path with newline");
    let text = stdout_of(&out);
    assert_print_config_shape(&text, "print-config path with newline");
    let source = text
        .lines()
        .find(|l| l.starts_with("host = "))
        .expect("host line");
    assert!(
        source.contains("# source: config") && source.contains("\\n"),
        "改行がエスケープされていない: {source:?}"
    );
}

// ===== 4. 秘密の伏せ字 =====

/// `\uXXXX` の読み戻しは task 4844 の NUL 拒否を迂回できない。
#[test]
fn unicode_escape_does_not_bypass_nul_ban() {
    let td = TempDir::new("uesc");
    let home = td.as_path();

    let run_cfg = |body: &str, what: &str| {
        let cfg = td.write("c.toml", body.as_bytes());
        let out = denno(
            home,
            &[
                "serve-flash",
                "--print-config",
                "--config",
                &cfg.to_string_lossy(),
            ],
        );
        assert_no_panic(&out, what);
        out
    };

    // `\u0000` は NUL。設定ファイルに NUL を置けない契約 (task 4844) を守る。
    let out = run_cfg("name = \"a\\u0000b\"\n", "config escaped NUL");
    assert_runtime_error(&out, "config escaped NUL");
    assert!(
        stderr_of(&out).contains("NUL"),
        "stderr: {}",
        stderr_of(&out)
    );
    assert!(
        !stderr_of(&out).as_bytes().contains(&0),
        "stderr に生の NUL が漏れた"
    );

    // サロゲート / 桁不足は行番号付きのエラー。
    let out = run_cfg("name = \"a\\uD800b\"\n", "config surrogate");
    assert_runtime_error(&out, "config surrogate");
    assert!(
        stderr_of(&out).contains("Unicode スカラ値ではない"),
        "stderr: {}",
        stderr_of(&out)
    );
    let out = run_cfg("name = \"a\\u00\"\n", "config short escape");
    assert_runtime_error(&out, "config short escape");
    assert!(
        stderr_of(&out).contains("4 桁"),
        "stderr: {}",
        stderr_of(&out)
    );

    // 正常な `\uXXXX` は読み戻せる (BMP の非制御文字)。
    let out = run_cfg("name = \"a\\u00E9b\"\n", "config BMP escape");
    assert_no_panic(&out, "config BMP escape");
    assert!(out.status.success(), "stderr={}", stderr_of(&out));
    assert!(
        stdout_of(&out).contains("name = \"aéb\""),
        "stdout: {}",
        stdout_of(&out)
    );
}

#[test]
fn secret_looking_config_lines_are_redacted_in_errors() {
    let td = TempDir::new("redact");
    let home = td.as_path();
    let secret = "SUPERSECRETVALUE";

    // `key = value` の形でない行は、値らしきものをそのまま出さない。
    let cfg = td.write("bad-line.toml", format!("api_key \"{secret}\"\n").as_bytes());
    let out = denno(
        home,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &cfg.to_string_lossy(),
        ],
    );
    assert_runtime_error(&out, "config bad line");
    let err = stderr_of(&out);
    assert!(!err.contains(secret), "秘密が漏れた:\n{err}");
    assert!(err.contains("<redacted>"), "伏せ字が無い:\n{err}");

    // 未知のキーでも、秘密名の値は出さない。
    let cfg = td.write("bad-value.toml", format!("api_key = {secret}\n").as_bytes());
    let out = denno(
        home,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &cfg.to_string_lossy(),
        ],
    );
    assert_runtime_error(&out, "config bad value");
    let err = stderr_of(&out);
    assert!(!err.contains(secret), "秘密が漏れた:\n{err}");
}
