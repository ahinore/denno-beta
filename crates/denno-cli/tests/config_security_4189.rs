//! task 4189: 設定ファイルの壊れ方・型違い・未知キー・巨大入力・秘密漏れを固定する。
//!
//! 既存の `config_roundtrip_3889.rs` (往復 / 解決順) と `cli_config_invalid_2559.rs`
//! (秘密名キーの構文エラー) を繰り返さず、次を足す:
//!
//! 1. 構文エラー / 途中で切れた TOML / JSON 風の 1 行 / 空ファイル / コメントのみ
//! 2. 型違い (数値キーに文字列)、負数、NaN / Inf / 指数 / 小数、i64 を超える整数
//! 3. 未知キー (トップレベル / ドット区切り / セクション / JSON オブジェクト)
//! 4. 巨大ファイル (コメント 1.2MB / 1 行 200KB) で出力が溢れない
//! 5. `--config` がディレクトリ / 存在しないパス / 非 UTF-8 バイト列
//! 6. `--print-config` の秘密 (設定ファイル / env / CLI フラグ) が本文に出ない
//! 7. 非 UTF-8 の環境変数があっても panic しない (task 4189 で修正した経路)
//!
//! GPU・ネットワーク・モデル重みには触れない。すべて `--print-config` で完結する。

#[path = "../src/config.rs"]
mod config;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use config::parse_str;

/// 監査用 sentinel。実在の鍵とは無関係。
const SECRETS: [&str; 10] = [
    "sk-4189-FILE-A",
    "sk-4189-FILE-B",
    "sk-4189-FILE-C",
    "sk-4189-FILE-D",
    "sk-4189-ENV-A",
    "sk-4189-ENV-B",
    "sk-4189-ENV-C",
    "sk-4189-CLI-A",
    "sk-4189-CLI-B",
    "sk-4189-NONUTF",
];

// ---------------------------------------------------------------- 補助

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("denno4189_{}_{}_{}", tag, std::process::id(), n));
        std::fs::create_dir_all(&path).expect("temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write file");
        p
    }

    fn write_bytes(&self, name: &str, body: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write bytes");
        p
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn denno_os(cwd: &Path, envs: &[(&OsStr, &OsStr)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.current_dir(cwd);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let os: Vec<(&OsStr, &OsStr)> = envs
        .iter()
        .map(|(k, v)| (OsStr::new(*k), OsStr::new(*v)))
        .collect();
    denno_os(cwd, &os, args)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_no_panic(o: &Output, what: &str) {
    let e = stderr(o);
    assert!(!e.contains("panicked at"), "{what} panicked:\n{e}");
    assert!(
        !e.contains("RUST_BACKTRACE"),
        "{what} printed a backtrace hint:\n{e}"
    );
    assert_ne!(
        o.status.code(),
        Some(101),
        "{what}: 終了コード 101 (panic)\n{e}"
    );
}

/// 失敗してよい: 非ゼロ + stdout 空 + stderr 非空 + panic 無し。
fn assert_failed_cleanly(o: &Output, what: &str) {
    assert_no_panic(o, what);
    let code = o.status.code();
    assert!(
        matches!(code, Some(c) if c != 0),
        "{what}: 非ゼロで終わらなかった (code={code:?})\nstderr:\n{}",
        stderr(o)
    );
    assert!(
        stdout(o).trim().is_empty(),
        "{what}: 失敗なのに stdout へ出た:\n{}",
        stdout(o)
    );
    assert!(
        !stderr(o).trim().is_empty(),
        "{what}: 失敗したがメッセージが無い"
    );
}

fn assert_no_secret(hay: &str, what: &str) {
    for s in SECRETS {
        assert!(!hay.contains(s), "{what} に秘密が漏れた: {s}\n{hay}");
    }
}

fn config_args<'a>(cfg: &'a Path) -> Vec<&'a str> {
    vec![
        "serve-flash",
        "--print-config",
        "--config",
        cfg.to_str().expect("utf-8 temp path"),
    ]
}

// ------------------------------------------- 1. 構文エラー / 途中で切れた入力

#[test]
fn syntax_and_truncation_errors_are_clean() {
    // (本文, stderr に残るはずの断片)
    let cases: [(&str, &str); 9] = [
        ("dir = \"/models\n", "閉じ `\"` が無い"),
        ("name = 'abc\n", "閉じ `'` が無い"),
        ("name = \"abc\\", "エスケープが行末で切れている"),
        ("{\"port\": 9001}\n", "`key = value` の形になっていない"),
        (
            "{\"port\": 9001, \"name\": \"x\"\n",
            "`key = value` の形になっていない",
        ),
        ("host 127.0.0.1\n", "`key = value` の形になっていない"),
        ("= 1\n", "キーが空"),
        ("[serve]\nport = 1\n", "セクション"),
        ("serve.port = 1\n", "に使える文字"),
    ];

    for (body, want) in cases {
        let td = TmpDir::new("syntax");
        let cfg = td.write("x.toml", body);
        let o = denno(td.path(), &[], &config_args(&cfg));
        assert_failed_cleanly(&o, body);
        let e = stderr(&o);
        assert_eq!(o.status.code(), Some(1), "{body:?}: {e}");
        assert!(e.contains("x.toml:1"), "{body:?}: 行番号が無い:\n{e}");
        assert!(e.contains(want), "{body:?}: {want:?} が無い:\n{e}");
    }
}

// ------------------------------------- 2. 空ファイル / コメントのみ = 既定値

#[test]
fn empty_and_comment_only_files_resolve_to_defaults() {
    let cases: [(&str, &str); 3] = [
        ("empty.toml", ""),
        ("comment.toml", "# only a comment\n"),
        (
            "indented.toml",
            "\n   # indented comment\n\t# tab comment\n\n",
        ),
    ];
    for (name, body) in cases {
        let td = TmpDir::new("empty");
        let cfg = td.write(name, body);
        let o = denno(td.path(), &[], &config_args(&cfg));
        assert_no_panic(&o, name);
        assert_eq!(o.status.code(), Some(0), "{name}: stderr:\n{}", stderr(&o));
        assert!(stderr(&o).trim().is_empty(), "{name}: {}\n", stderr(&o));
        let out = stdout(&o);
        assert!(
            out.starts_with("# denno serve-flash resolved config"),
            "{name}:\n{out}"
        );
        assert!(
            out.contains("port = 8098  # source: default"),
            "{name}: 既定値が無い:\n{out}"
        );
        assert!(
            out.contains("# dir = <unset>"),
            "{name}: dir が未設定でない:\n{out}"
        );
    }
}

// ------------------------------------- 3. 設定ファイルの非 UTF-8 バイト列

#[test]
fn invalid_utf8_config_bytes_are_a_clean_load_error() {
    let cases: [(&str, &[u8]); 2] = [
        ("u.toml", b"dir = \"/m\"\n\xff\xfe\n"),
        ("lone.toml", b"\x80"),
    ];
    for (name, body) in cases {
        let td = TmpDir::new("utf8");
        let cfg = td.write_bytes(name, body);
        let o = denno(td.path(), &[], &config_args(&cfg));
        assert_failed_cleanly(&o, name);
        assert_eq!(o.status.code(), Some(1), "{name}: {}", stderr(&o));
        let e = stderr(&o);
        assert!(e.contains("読めない"), "{name}:\n{e}");
        assert!(e.contains(name), "{name}: パスが無い:\n{e}");
        assert!(e.contains("UTF-8"), "{name}: 原因が無い:\n{e}");
    }
}

// ------------------------------------- 4. 型違い / 負数 / NaN / Inf

#[test]
fn type_mismatches_name_the_offending_field() {
    // (本文, stderr に残るはずの断片, 「10 進整数」を要求するか)
    let cases: [(&str, &str, bool); 10] = [
        ("port = \"9001\"\n", "`port` は整数", false),
        ("max_ctx = \"2048\"\n", "`max_ctx` は整数", false),
        ("port = -1\n", "`port` は 0 以上", false),
        ("max_ctx = -5\n", "`max_ctx` は 0 以上", false),
        ("port = nan\n", "`port` の値", true),
        ("port = inf\n", "`port` の値", true),
        ("max_ctx = -inf\n", "`max_ctx` の値", true),
        ("max_ctx = 1e9\n", "`max_ctx` の値", true),
        ("port = 1.5\n", "`port` の値", true),
        ("port = 99999999999999999999999\n", "`port` の値", false),
    ];

    for (body, want, wants_decimal) in cases {
        let td = TmpDir::new("types");
        let cfg = td.write("x.toml", body);
        let o = denno(td.path(), &[], &config_args(&cfg));
        assert_failed_cleanly(&o, body);
        let e = stderr(&o);
        assert_eq!(o.status.code(), Some(1), "{body:?}: {e}");
        assert!(e.contains(want), "{body:?}: {want:?} が無い:\n{e}");
        if wants_decimal {
            assert!(e.contains("10 進整数"), "{body:?}:\n{e}");
        }
    }
}

// ------------------------------------- 5. 未知キー (トップ / 入れ子)

#[test]
fn unknown_and_nested_keys_are_rejected_without_panic() {
    let cases: [(&str, &str); 5] = [
        ("max_ctxx = 1\n", "もしかして: max_ctx"),
        ("serve = 1\n", "未知のキー `serve`"),
        ("serve.port = 1\n", "`serve.port`"),
        ("[serve]\n", "セクション"),
        ("{\"serve\": {\"port\": 1}}\n", "`key = value` の形"),
    ];
    for (body, want) in cases {
        let td = TmpDir::new("unknown");
        let cfg = td.write("x.toml", body);
        let o = denno(td.path(), &[], &config_args(&cfg));
        assert_failed_cleanly(&o, body);
        assert_eq!(o.status.code(), Some(1), "{body:?}: {}", stderr(&o));
        assert!(
            stderr(&o).contains(want),
            "{body:?}: {want:?} が無い:\n{}",
            stderr(&o)
        );
    }
}

// ------------------------------------- 6. 巨大ファイルでも出力が溢れない

#[test]
fn huge_config_files_load_or_fail_without_flooding_output() {
    // (a) コメント 1.2MB + 有効な 1 行 -> 既定どおり読める。
    let td = TmpDir::new("hugeok");
    let mut body = "# pad\n".repeat(200_000);
    body.push_str("dir = \"/m\"\n");
    let cfg = td.write("big.toml", &body);
    let o = denno(td.path(), &[], &config_args(&cfg));
    assert_no_panic(&o, "huge valid");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).contains("dir = \"/m\""), "{}", stdout(&o));

    // (b) 1 行 200KB の壊れた行 -> エラー本文は 120 文字 + `...` に切られる。
    let td = TmpDir::new("hugebad");
    let long = format!("{}\n", "x".repeat(200_000));
    let cfg = td.write("long.toml", &long);
    let o = denno(td.path(), &[], &config_args(&cfg));
    assert_failed_cleanly(&o, "huge invalid");
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("long.toml:1"), "{e}");
    assert!(e.contains("..."), "切り詰められていない:\n{e}");
    assert!(e.len() < 2_000, "エラーが長すぎる ({} bytes)", e.len());
}

// ------------------------------------- 7. --config のパス異常

#[test]
fn config_path_missing_or_directory_is_actionable() {
    let td = TmpDir::new("paths");

    let missing = td.path().join("nope.toml");
    let o = denno(td.path(), &[], &config_args(&missing));
    assert_failed_cleanly(&o, "missing");
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("読めない"), "{e}");
    assert!(e.contains("nope.toml"), "{e}");

    let dir = td.path().join("cfgdir");
    std::fs::create_dir(&dir).expect("mkdir");
    let o = denno(td.path(), &[], &config_args(&dir));
    assert_failed_cleanly(&o, "directory");
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("読めない"), "{e}");
    assert!(e.contains("cfgdir"), "{e}");
}

// ------------------------------------- 8. --print-config の秘密漏れ

#[test]
fn print_config_redacts_secret_values_from_file_env_and_cli() {
    // (a) 設定ファイルの秘密名キー: 名前は出すが値は出さない。
    let file_cases: [(&str, &str); 4] = [
        ("api_key", SECRETS[0]),
        ("bearer_token", SECRETS[1]),
        ("authorization", SECRETS[2]),
        ("client_secret", SECRETS[3]),
    ];
    for (key, secret) in file_cases {
        let td = TmpDir::new("secrets");
        let cfg = td.write("secret.toml", &format!("{key} = \"{secret}\"\n"));
        let o = denno(td.path(), &[], &config_args(&cfg));
        assert_failed_cleanly(&o, key);
        assert_eq!(o.status.code(), Some(1), "{key}: {}", stderr(&o));
        let e = stderr(&o);
        assert!(e.contains(&format!("未知のキー `{key}`")), "{key}: {e}");
        assert!(!e.contains(secret), "{key}: 秘密が stderr に漏れた:\n{e}");
        assert!(
            !stdout(&o).contains(secret),
            "{key}: 秘密が stdout に漏れた"
        );
    }

    // (b) env 経由の秘密は解決に使われず、値も出ない (名前だけ警告)。
    let env_cases: [(&str, &str); 3] = [
        ("DENNO_API_KEY", SECRETS[4]),
        ("DENNO_BEARER_TOKEN", SECRETS[5]),
        ("DENNO_FLASH_API_KEY", SECRETS[6]),
    ];
    for (name, secret) in env_cases {
        let td = TmpDir::new("envsecret");
        let o = denno(
            td.path(),
            &[(name, secret)],
            &["serve-flash", "--print-config"],
        );
        assert_no_panic(&o, name);
        assert_eq!(o.status.code(), Some(0), "{name}: {}", stderr(&o));
        let combined = format!("{}{}", stdout(&o), stderr(&o));
        assert_no_secret(&combined, name);
        assert!(stderr(&o).contains(name), "{name}: 名前の警告が無い");
    }

    // (c) CLI フラグ: serve-flash は `--api-key` を取らない。clap のエラーが
    //     値を復唱しないことを固定する。
    let td = TmpDir::new("clisecret");
    let eq_form = format!("--bearer-token={}", SECRETS[8]);
    let cases: [(&[&str], &str); 2] = [
        (
            &["serve-flash", "--print-config", "--api-key", SECRETS[7]],
            "--api-key",
        ),
        (
            &["serve-flash", "--print-config", eq_form.as_str()],
            "--bearer-token",
        ),
    ];
    for (args, flag) in cases {
        let o = denno(td.path(), &[], args);
        assert_no_panic(&o, flag);
        assert_eq!(o.status.code(), Some(2), "{flag}: {}", stderr(&o));
        let combined = format!("{}{}", stdout(&o), stderr(&o));
        assert_no_secret(&combined, flag);
        assert!(
            stderr(&o).contains(flag),
            "{flag}: フラグ名が無い:\n{}",
            stderr(&o)
        );
    }
}

// ------------------------------------- 9. 非 UTF-8 の環境変数 (panic しない)

#[cfg(unix)]
#[test]
fn non_utf8_environment_variables_do_not_panic() {
    use std::os::unix::ffi::OsStrExt;

    let os = |b: &'static [u8]| OsStr::from_bytes(b);
    let td = TmpDir::new("nonutf8");
    let args = ["serve-flash", "--print-config"];

    // 無関係な非 UTF-8 env が 1 本あるだけで `std::env::vars()` は panic していた。
    let o = denno_os(td.path(), &[(os(b"FOO"), os(b"bad\xffvalue"))], &args);
    assert_no_panic(&o, "unrelated non-utf8 env");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert!(!stdout(&o).trim().is_empty());

    // 既知の文字列キーは lossy 変換で表示され、起動は止まらない。
    let o = denno_os(
        td.path(),
        &[(os(b"DENNO_FLASH_NAME"), os(b"bad\xffname"))],
        &args,
    );
    assert_no_panic(&o, "non-utf8 name");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert!(
        stdout(&o).contains("bad\u{fffd}name"),
        "lossy 値が表示されていない:\n{}",
        stdout(&o)
    );

    // 既知の整数キーが非 UTF-8 なら、解析エラーとして非ゼロで止まる。
    let o = denno_os(
        td.path(),
        &[(os(b"DENNO_FLASH_PORT"), os(b"90\xff"))],
        &args,
    );
    assert_no_panic(&o, "non-utf8 port");
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert!(
        stderr(&o).contains("DENNO_FLASH_PORT"),
        "変数名が無い:\n{}",
        stderr(&o)
    );
    assert_no_secret(&format!("{}{}", stdout(&o), stderr(&o)), "non-utf8 port");
}

// ------------------------------------- 10. パーサは任意入力で panic しない

#[test]
fn parser_never_panics_on_adversarial_input() {
    let mut cases: Vec<String> = vec![
        String::new(),
        "\u{feff}".to_string(),
        "\u{feff}port = 1\n".to_string(),
        "#".to_string(),
        "=".to_string(),
        "=1\n".to_string(),
        "\"".to_string(),
        "'".to_string(),
        "\\".to_string(),
        "a=b".to_string(),
        "port=".to_string(),
        "port = \"".to_string(),
        "port = '".to_string(),
        "port = \\".to_string(),
        "port == 1\n".to_string(),
        "port = 1 2\n".to_string(),
        "port = 1 # tail\n".to_string(),
        "port = \"a\\q\"\n".to_string(),
        "port = \"a\\".to_string(),
        "dir = \"/m\"\u{0}\n".to_string(),
        "p\u{f6}rt = 1\n".to_string(),
        "port = 999999999999999999999999999\n".to_string(),
        "port = -99999999999999999999999999\n".to_string(),
        "port = 1\r\nport = 2\r\n".to_string(),
        "[".to_string(),
        "[]".to_string(),
        "\n\n\n".to_string(),
    ];
    cases.push("a".repeat(1_000_000));
    cases.push(format!("dir = \"{}\"\n", "x".repeat(1_000_000)));

    for body in cases {
        // panic すればテストが落ちる。戻り値の正誤はここでは問わない。
        let _ = parse_str(&body, "fuzz.toml");
    }
}
