//! task 2369: `denno serve` / `denno serve-flash` の不正フラグ・不正な bind 指定・
//! `--print-config` の秘密伏せ字を実バイナリで固定する。
//!
//! `config_doctor_audit_1851.rs` (設定解決の監査) の補完として、ここでは
//! プロセスの外側から見える契約だけを扱う。ネットワーク・GPU・モデルファイルには
//! 触れない (`--print-config` は bind もロードもしない)。
//!
//! 固定する契約:
//!
//! 1. `serve-flash --print-config` の stdout は解決結果だけで、秘密 env の値は
//!    出ない。区切りが `-` / `_` のどちらの秘密名も診断に名前だけを残す。
//! 2. 設定ファイルの解析エラーは行番号付きで、秘密名のキーの値は `<redacted>`
//!    に置き換わる (引用符なし・後ろに余分な文字、の両方)。
//! 3. 壊れた設定 (範囲外 / 未知キー / 存在しないファイル) は exit 1・stdout 空で、
//!    秘密値を echo しない。
//! 4. `--port` の範囲外・非整数・空・負値は clap の解析段で exit 2。
//!    0 と 65535 は通り、0 は「OS 任せ」として受理される。
//! 5. `--max-ctx` の非整数・負値・桁あふれは exit 2、0 と u32 超過は解決段で
//!    exit 1 (範囲 1..=4294967295)。境界の 1 / 4294967295 は通る。
//! 6. `serve` / `serve-flash` の未知フラグ・値なしフラグ・必須引数欠落は exit 2。
//!    bind アドレスの不正はポート側が clap で落ち、ホスト文字列の検証は
//!    `--print-config` では行われない (bind はモデルロード後)。
//!
//! 終了コードは clap が 2、main の anyhow 経路が 1。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const CLAP_ERROR: i32 = 2;
const RUNTIME_ERROR: i32 = 1;
const PANIC: i32 = 101;

/// 監査で使う秘密のダミー値。実在の鍵とは無関係。
const SECRETS: [&str; 4] = ["tokZZZ42", "hunter2ZZZ", "BearerZZZvalue", "pwZZZ9001"];

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ。Drop で丸ごと消す。
struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "denno2369_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write config");
        p
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// ホスト側の `DENNO_*` に左右されないよう env を空にしてから起動する。
fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.current_dir(cwd);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("denno を起動できない")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_no_panic(o: &Output, what: &str) {
    let err = stderr(o);
    assert_ne!(
        o.status.code(),
        Some(PANIC),
        "{what}: 子プロセスが panic した: stderr=\n{err}"
    );
    for needle in ["panicked at", "stack backtrace:", "RUST_BACKTRACE"] {
        assert!(
            !err.contains(needle),
            "{what}: stderr に {needle:?} がある:\n{err}"
        );
    }
}

fn assert_no_secret(hay: &str, what: &str) {
    for s in SECRETS {
        assert!(!hay.contains(s), "{what} に秘密が漏れた: {s}\n{hay}");
    }
}

/// clap の解析エラー共通形: exit 2、stdout 空、stderr 1 行目が `error:`。
fn assert_clap_error(o: &Output, what: &str) {
    assert_no_panic(o, what);
    assert_eq!(
        o.status.code(),
        Some(CLAP_ERROR),
        "{what}: exit が clap の 2 でない: stderr=\n{}",
        stderr(o)
    );
    assert_eq!(stdout(o), "", "{what}: clap エラーで stdout に出た");
    let err = stderr(o);
    assert!(
        err.starts_with("error:"),
        "{what}: stderr が `error:` で始まらない:\n{err}"
    );
}

/// anyhow 経路の実行時エラー: exit 1、stdout 空、stderr 空でない。
fn assert_runtime_error(o: &Output, what: &str) {
    assert_no_panic(o, what);
    assert_eq!(
        o.status.code(),
        Some(RUNTIME_ERROR),
        "{what}: exit が 1 でない: stderr=\n{}",
        stderr(o)
    );
    assert_eq!(stdout(o), "", "{what}: 実行時エラーで stdout に出た");
    assert!(
        !stderr(o).trim().is_empty(),
        "{what}: 実行時エラーの stderr が空"
    );
}

// ------------------------------------------------------------ print-config の伏せ字

#[test]
fn print_config_redacts_hyphenated_and_underscored_secret_env() {
    let td = TmpDir::new("pc_secret");
    let envs = [
        // 区切りが `-` の秘密名
        ("DENNO_X-API-KEY", SECRETS[0]),
        // 区切りが `_` の秘密名
        ("DENNO_SERVICE_TOKEN", SECRETS[2]),
        ("DENNO_DB_PASSWORD", SECRETS[3]),
        // allowlist 済みの非秘密名は値が出る (伏せすぎない)
        ("DENNO_FLASH_MAX_TOKENS", "321"),
    ];

    let o = denno(td.path(), &envs, &["serve-flash", "--print-config"]);
    assert_no_panic(&o, "serve-flash --print-config (secret env)");
    assert_eq!(o.status.code(), Some(0), "stderr=\n{}", stderr(&o));
    let out = stdout(&o);
    assert!(
        out.starts_with("# denno serve-flash resolved config"),
        "{out}"
    );
    assert!(
        out.contains("max_tokens = 321  # source: env DENNO_FLASH_MAX_TOKENS"),
        "allowlist 名の値が出ない:\n{out}"
    );
    assert!(out.contains("port = 8098  # source: default"), "{out}");
    assert_no_secret(&out, "print-config stdout");
    assert_no_secret(&stderr(&o), "print-config stderr");

    // 診断は名前だけを残す (値は出さない)
    let err = stderr(&o);
    for name in [
        "DENNO_X-API-KEY",
        "DENNO_SERVICE_TOKEN",
        "DENNO_DB_PASSWORD",
    ] {
        assert!(err.contains(name), "診断に {name} が無い:\n{err}");
    }
}

// -------------------------------------------------- 設定ファイル: 秘密名の値は出さない

#[test]
fn config_secret_keys_are_redacted_in_parse_errors() {
    let td = TmpDir::new("cfg_secret");
    // (本文, 期待するマーカー)。どれも 1 行目で落ちる。
    let cases: [(&str, &str); 4] = [
        // 区切り `-` + 引用符なし
        ("x-api-key = tokZZZ42\n", "未対応"),
        // 区切り `_` + 引用符なし
        ("api_key = hunter2ZZZ\n", "未対応"),
        // 区切り `-` + 閉じた文字列の後ろに余分な文字
        ("x-api-key = \"x\" tokZZZ42\n", "余分な文字"),
        // 区切り `_` + 後ろに余分な文字
        ("api_key = 'x' hunter2ZZZ\n", "余分な文字"),
    ];
    for (i, (body, marker)) in cases.iter().enumerate() {
        let p = td.write(&format!("bad{i}.toml"), body);
        let o = denno(
            td.path(),
            &[],
            &[
                "serve-flash",
                "--config",
                p.to_str().expect("utf8 path"),
                "--print-config",
            ],
        );
        let what = format!("config secret case {i}");
        assert_runtime_error(&o, &what);
        let e = stderr(&o);
        assert!(e.contains(":1:"), "{what}: 行番号が無い:\n{e}");
        assert!(e.contains("<redacted>"), "{what}: 伏せ字が無い:\n{e}");
        assert!(e.contains(marker), "{what}: `{marker}` が無い:\n{e}");
        assert_no_secret(&e, &what);
    }
}

#[test]
fn invalid_config_reports_path_and_line_without_secret_values() {
    let td = TmpDir::new("cfg_invalid");

    // 範囲外のポート。秘密 env を一緒に置いても値は出ない。
    let p = td.write("bad_port.toml", "port = 70000\n");
    let o = denno(
        td.path(),
        &[
            ("DENNO_DB_PASSWORD", SECRETS[3]),
            ("DENNO_X-API-KEY", SECRETS[0]),
        ],
        &[
            "serve-flash",
            "--config",
            p.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_runtime_error(&o, "config bad port");
    let e = stderr(&o);
    assert!(e.contains("bad_port.toml:1:"), "{e}");
    assert!(e.contains("0..=65535"), "{e}");
    assert_no_secret(&e, "config bad port stderr");

    // 未知の秘密キー (区切り `_`)。名前だけを出し、引用符付きの値は出さない。
    let p = td.write("unknown_us.toml", "api_key = \"hunter2ZZZ\"\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            p.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_runtime_error(&o, "config unknown api_key");
    let e = stderr(&o);
    assert!(e.contains("未知のキー `api_key`"), "{e}");
    assert_no_secret(&e, "config unknown api_key stderr");

    // 未知の秘密キー (区切り `-`)。同じく名前だけ。
    let p = td.write("unknown_hy.toml", "x-api-key = \"tokZZZ42\"\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            p.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_runtime_error(&o, "config unknown x-api-key");
    let e = stderr(&o);
    assert!(e.contains("未知のキー `x-api-key`"), "{e}");
    assert_no_secret(&e, "config unknown x-api-key stderr");

    // 存在しないファイルは名前を出して exit 1、stdout は空。
    let missing = td.path().join("definitely-missing-2369.toml");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            missing.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_runtime_error(&o, "config missing file");
    assert!(
        stderr(&o).contains("definitely-missing-2369.toml"),
        "stderr がパスを名指ししない:\n{}",
        stderr(&o)
    );
}

// ---------------------------------------------------------------- 不正な --port

#[test]
fn invalid_port_values_are_rejected_by_clap() {
    let td = TmpDir::new("port_bad");
    // 70000 / 65536 は u16 範囲外、abc / 1.5 / 空は整数として読めない。
    for v in ["70000", "65536", "abc", "1.5", ""] {
        let o = denno(
            td.path(),
            &[],
            &["serve-flash", "--port", v, "--print-config"],
        );
        let what = format!("serve-flash --port {v:?}");
        assert_clap_error(&o, &what);
        assert!(
            stderr(&o).contains("--port"),
            "{what}: stderr が --port を名指ししない:\n{}",
            stderr(&o)
        );
    }

    // 負値は clap がフラグと誤認する (どちらにせよ exit 2)。
    let o = denno(
        td.path(),
        &[],
        &["serve-flash", "--port", "-1", "--print-config"],
    );
    assert_clap_error(&o, "serve-flash --port -1");

    // 値なしは「値が必要」で exit 2。
    let o = denno(td.path(), &[], &["serve-flash", "--port"]);
    assert_clap_error(&o, "serve-flash --port (no value)");
    assert!(stderr(&o).contains("a value is required"), "{}", stderr(&o));
}

#[test]
fn port_boundaries_zero_and_max_are_accepted() {
    let td = TmpDir::new("port_ok");
    // 0 は OS 任せのポート (従来の `--port 0` を壊さない)。
    for v in ["0", "65535"] {
        let o = denno(
            td.path(),
            &[],
            &["serve-flash", "--port", v, "--print-config"],
        );
        assert_no_panic(&o, &format!("serve-flash --port {v}"));
        assert_eq!(
            o.status.code(),
            Some(0),
            "--port {v}: stderr=\n{}",
            stderr(&o)
        );
        assert!(
            stdout(&o).contains(&format!("port = {v}  # source: cli")),
            "--port {v}:\n{}",
            stdout(&o)
        );
    }
}

// -------------------------------------------------------------- 不正な --max-ctx

#[test]
fn invalid_max_ctx_values_are_rejected() {
    let td = TmpDir::new("ctx_bad");

    // clap 段: 非整数・負値・usize の桁あふれ・空。
    for v in ["abc", "1.5", "-1", "99999999999999999999999", ""] {
        let o = denno(
            td.path(),
            &[],
            &["serve-flash", "--max-ctx", v, "--print-config"],
        );
        assert_clap_error(&o, &format!("serve-flash --max-ctx {v:?}"));
    }

    // 解決段: 0 は下限 1 を割り、4294967296 は上限 u32::MAX を超える。
    for v in ["0", "4294967296"] {
        let o = denno(
            td.path(),
            &[],
            &["serve-flash", "--max-ctx", v, "--print-config"],
        );
        let what = format!("serve-flash --max-ctx {v}");
        assert_runtime_error(&o, &what);
        let e = stderr(&o);
        assert!(e.contains("max_ctx"), "{what}: キー名が無い:\n{e}");
        assert!(e.contains("1..=4294967295"), "{what}: 範囲が無い:\n{e}");
        assert_no_secret(&e, &what);
    }

    // 設定ファイル経由でも同じ範囲検査を通る。
    let p = td.write("ctx0.toml", "max_ctx = 0\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            p.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_runtime_error(&o, "config max_ctx = 0");
    assert!(stderr(&o).contains("1..=4294967295"), "{}", stderr(&o));
}

#[test]
fn max_ctx_boundaries_one_and_u32_max_are_accepted() {
    let td = TmpDir::new("ctx_ok");
    for v in ["1", "4294967295"] {
        let o = denno(
            td.path(),
            &[],
            &["serve-flash", "--max-ctx", v, "--print-config"],
        );
        assert_no_panic(&o, &format!("serve-flash --max-ctx {v}"));
        assert_eq!(
            o.status.code(),
            Some(0),
            "--max-ctx {v}: stderr=\n{}",
            stderr(&o)
        );
        assert!(
            stdout(&o).contains(&format!("max_ctx = {v}  # source: cli")),
            "--max-ctx {v}:\n{}",
            stdout(&o)
        );
    }
}

// ------------------------------------------------ serve / serve-flash のフラグ境界

#[test]
fn serve_and_serve_flash_reject_bad_flags() {
    let td = TmpDir::new("flags");

    // serve: ポート範囲外は clap で落ちる (モデルディレクトリの検査より前)。
    let o = denno(td.path(), &[], &["serve", "repo/x", "--port", "70000"]);
    assert_clap_error(&o, "serve --port 70000");
    assert!(stderr(&o).contains("--port"), "{}", stderr(&o));

    // serve: 未知フラグ。
    let o = denno(td.path(), &[], &["serve", "repo/x", "--bogus"]);
    assert_clap_error(&o, "serve --bogus");
    assert!(stderr(&o).contains("--bogus"), "{}", stderr(&o));

    // serve: 必須引数 (repo) の欠落。
    let o = denno(td.path(), &[], &["serve"]);
    assert_clap_error(&o, "serve (no repo)");
    assert!(stderr(&o).contains("required arguments"), "{}", stderr(&o));

    // serve-flash: 未知フラグ。
    let o = denno(
        td.path(),
        &[],
        &["serve-flash", "--bogus", "--print-config"],
    );
    assert_clap_error(&o, "serve-flash --bogus");
    assert!(stderr(&o).contains("--bogus"), "{}", stderr(&o));

    // serve-flash: 値なしの --max-ctx。
    let o = denno(td.path(), &[], &["serve-flash", "--max-ctx"]);
    assert_clap_error(&o, "serve-flash --max-ctx (no value)");
    assert!(stderr(&o).contains("a value is required"), "{}", stderr(&o));
}

#[test]
fn bad_bind_address_components_fail_before_any_bind() {
    let td = TmpDir::new("bind");

    // アドレスのポート側の不正は clap で落ち、bind まで到達しない。
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--host",
            "127.0.0.1",
            "--port",
            "70000",
            "--print-config",
        ],
    );
    assert_clap_error(&o, "serve-flash bad bind port");

    // ホスト文字列そのものは `--print-config` では検証されない (bind は
    // モデルロード後)。ここでは「bind しないこと」だけを固定する。
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--host",
            "not a bind address",
            "--print-config",
        ],
    );
    assert_no_panic(&o, "serve-flash bad host print-config");
    assert_eq!(o.status.code(), Some(0), "stderr=\n{}", stderr(&o));
    assert!(
        stdout(&o).contains("host = \"not a bind address\"  # source: cli"),
        "{}",
        stdout(&o)
    );

    // serve: モデル未取得なら bind より前に exit 1 で止まる (ハングしない)。
    let o = denno(td.path(), &[], &["serve", "repo/x", "--host", ""]);
    assert_runtime_error(&o, "serve repo/x --host ''");
    assert!(stderr(&o).contains("not cached"), "{}", stderr(&o));
}
