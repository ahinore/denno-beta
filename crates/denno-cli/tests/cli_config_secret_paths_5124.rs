//! task 5124: denno-cli の設定読み込み / 秘密の伏せ字 / パス境界を、実バイナリ
//! (`CARGO_BIN_EXE_denno`) で監査する CPU-only のブラックボックス統合テスト。
//!
//! 対象:
//! 1. `--config` に「通常ファイルでない」パス (FIFO / デバイス / ディレクトリ) を
//!    渡しても、ブロック / OOM せず終了 1 で fail-closed に止まること。
//! 2. 循環 symlink は終了 1 (panic 101 でない)。実体を指す symlink は従来どおり
//!    読めること (過剰拒否していないことの対照)。
//! 3. 上限を超える設定ファイルは黙って読まず終了 1。上限内の大きめファイルは
//!    従来どおり読めること。
//! 4. 非 UTF-8 のパスを `--config` に渡しても panic しないこと。
//! 5. 秘密 (API キー / bearer / HF token) が `doctor` (text / json)、
//!    `--print-config` の診断、設定ファイルのエラー文、`serve --api-key` の
//!    エラーに一切出ないこと。名前だけは出ること。
//! 6. 壊れた / 深い / 重複した設定行は行番号付きで終了 1。
//! 7. 重複フラグは clap が終了 2 で拒否すること。
//! 8. `doctor --dir` の周辺: ファイルを渡すと終了 1、`.gguf` で終わる
//!    ディレクトリはシャードと誤認しない (欠けとして fail-closed)。
//! 9. `<dir>/config.json` が FIFO でも `info` はブロックしないこと。
//!
//! サーバーは起動しない (`--print-config` / `doctor` / `info` / 引数エラーだけ)。
//! 子プロセスは env を clear し専用 HOME / cwd を渡すのでホスト非依存。

use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const CLAP_ERROR: i32 = 2;
const RUNTIME_ERROR: i32 = 1;
const PANIC: i32 = 101;

static SEQ: AtomicUsize = AtomicUsize::new(0);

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
            "denno5124_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn mkdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::create_dir_all(&p).expect("mkdir");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== 子プロセス起動 (env を隔離) =====

fn base_cmd(t: &TempDir) -> Command {
    let home = t.join("home");
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(t.path());
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    cmd.env("TMPDIR", t.path());
    cmd.stdin(Stdio::null());
    cmd
}

/// 子プロセスを起動し、`secs` 秒以内に終わらなければ kill して panic する。
/// 「直ったはずのハング」を回帰させないための番犬。
fn run_with_watchdog(mut cmd: Command, secs: u64, what: &str) -> Output {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn denno");
    let start = Instant::now();
    loop {
        if child.try_wait().expect("try_wait").is_some() {
            break;
        }
        if start.elapsed() > Duration::from_secs(secs) {
            let _ = child.kill();
            let out = child.wait_with_output().expect("wait");
            panic!(
                "{what}: {secs}s 経っても終わらない (ハング)。stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    child.wait_with_output().expect("wait_with_output")
}

fn denno(t: &TempDir, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = base_cmd(t);
    cmd.args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    run_with_watchdog(cmd, 20, &format!("denno {args:?}"))
}

fn denno_os(t: &TempDir, args: &[&OsStr]) -> Output {
    let mut cmd = base_cmd(t);
    cmd.args(args);
    run_with_watchdog(cmd, 20, "denno (os args)")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// panic していないこと (終了コード 101 でない / "panicked" が無い)。
fn assert_no_panic(o: &Output, what: &str) {
    assert_ne!(o.status.code(), Some(PANIC), "{what}: panic した\n{}", stderr(o));
    let all = format!("{}{}", stdout(o), stderr(o));
    assert!(
        !all.contains("panicked at") && !all.contains("RUST_BACKTRACE"),
        "{what}: panic の痕跡:\n{all}"
    );
}

fn config_args(path: &Path) -> Vec<OsString> {
    vec![
        OsString::from("serve-flash"),
        OsString::from("--config"),
        path.as_os_str().to_os_string(),
        OsString::from("--print-config"),
    ]
}

fn run_config(t: &TempDir, path: &Path) -> Output {
    let args = config_args(path);
    let refs: Vec<&OsStr> = args.iter().map(|a| a.as_os_str()).collect();
    denno_os(t, &refs)
}

fn mkfifo(p: &Path) -> bool {
    Command::new("mkfifo")
        .arg(p)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

// ===== 1. 通常ファイルでない --config =====

#[test]
fn config_fifo_device_and_directory_fail_closed_without_blocking() {
    let td = TempDir::new("nonfile");

    // FIFO: 以前は open がブロックして起動が返らなかった。
    let fifo = td.join("pipe.toml");
    if mkfifo(&fifo) {
        let o = run_config(&td, &fifo);
        assert_no_panic(&o, "fifo config");
        assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
        let e = stderr(&o);
        assert!(e.contains("読めない"), "{e}");
        assert!(e.contains("通常ファイルでない"), "{e}");
        assert!(e.contains("pipe.toml"), "{e}");
    }

    // キャラクタデバイス (/dev/zero): 以前は無限に読んで OOM し得た。
    let zero = Path::new("/dev/zero");
    if zero.exists() {
        let o = run_config(&td, zero);
        assert_no_panic(&o, "device config");
        assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
        assert!(stderr(&o).contains("通常ファイルでない"), "{}", stderr(&o));
    }

    // デバイスを指す symlink も実体で判定する。
    let link = td.join("zero-link.toml");
    if zero.exists() && std::os::unix::fs::symlink(zero, &link).is_ok() {
        let o = run_config(&td, &link);
        assert_no_panic(&o, "device symlink config");
        assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
        assert!(stderr(&o).contains("通常ファイルでない"), "{}", stderr(&o));
    }

    // ディレクトリ: 従来どおり終了 1 (文言は既存テスト互換の「読めない」)。
    let dir = td.mkdir("cfgdir");
    let o = run_config(&td, &dir);
    assert_no_panic(&o, "directory config");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("読めない"), "{}", stderr(&o));
    assert!(stderr(&o).contains("cfgdir"), "{}", stderr(&o));
}

// ===== 2. symlink の境界 =====

#[test]
fn config_symlink_loop_fails_cleanly_but_symlink_to_file_works() {
    let td = TempDir::new("symlink");

    // a -> b -> a の循環。metadata は ELOOP を返す。無限ループ / panic にしない。
    let a = td.join("a.toml");
    let b = td.join("b.toml");
    std::os::unix::fs::symlink(&b, &a).expect("symlink a");
    std::os::unix::fs::symlink(&a, &b).expect("symlink b");
    let o = run_config(&td, &a);
    assert_no_panic(&o, "symlink loop config");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("読めない"), "{}", stderr(&o));

    // 対照: 実体を指す symlink は従来どおり読める (過剰拒否していない)。
    let real = td.write("real.toml", b"dir = \"/models/x\"\n");
    let ok = td.join("ok.toml");
    std::os::unix::fs::symlink(&real, &ok).expect("symlink ok");
    let o = run_config(&td, &ok);
    assert_no_panic(&o, "symlink to file config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).contains("dir = \"/models/x\""), "{}", stdout(&o));
}

// ===== 3. 設定ファイルのサイズ上限 =====

#[test]
fn config_size_limit_is_enforced_but_large_files_still_load() {
    let td = TempDir::new("size");

    // 上限 (64 MiB) 超え: スパースファイルで実体を作らずに len だけ大きくする。
    // サイズ検査が read より先なので、巨大な実 IO は発生しない。
    let huge = td.join("huge.toml");
    let f = std::fs::File::create(&huge).expect("create sparse");
    f.set_len(70 << 20).expect("set_len");
    drop(f);
    let o = run_config(&td, &huge);
    assert_no_panic(&o, "oversized config");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("大きすぎる"), "{}", stderr(&o));

    // 上限内 (約 2 MiB のコメント + 有効行) は従来どおり読める。
    let mut body = "# pad\n".repeat(350_000); // 約 2.1 MiB
    body.push_str("dir = \"/m\"\n");
    let ok = td.write("big.toml", body.as_bytes());
    let o = run_config(&td, &ok);
    assert_no_panic(&o, "large but valid config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).contains("dir = \"/m\""), "{}", stdout(&o));
}

// ===== 4. 非 UTF-8 のパス =====

#[test]
fn non_utf8_config_path_does_not_panic() {
    let td = TempDir::new("nonutf8");
    let mut name = td.path().as_os_str().to_os_string().into_vec();
    name.extend_from_slice(b"/bad\xff.toml");
    let raw = OsString::from_vec(name);
    let path = PathBuf::from(&raw);
    std::fs::write(&path, b"dir = \"/x\"\n").expect("write non-utf8 path");

    let args: Vec<OsString> = vec![
        OsString::from("serve-flash"),
        OsString::from("--config"),
        raw.clone(),
        OsString::from("--print-config"),
    ];
    let refs: Vec<&OsStr> = args.iter().map(|a| a.as_os_str()).collect();
    let o = denno_os(&td, &refs);
    assert_no_panic(&o, "non-utf8 config path");
    // ファイルは実在し読める。パスは lossy 表示されるが panic しない。
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).contains("dir = \"/x\""), "{}", stdout(&o));
}

// ===== 5. 秘密の非漏洩 =====

const CANARY: &str = "sk-CANARY-5124-do-not-leak";

#[test]
fn secrets_never_appear_in_doctor_or_diagnostics() {
    let td = TempDir::new("secrets");
    let envs: &[(&str, &str)] = &[
        ("DENNO_API_KEY", CANARY),
        ("DENNO_HF_TOKEN", "hf-CANARY-5124"),
        ("DENNO_AUTH_HEADER", "Bearer CANARY-5124"),
        ("DENNO_BEARER_TOKEN", "bt-CANARY-5124"),
        ("DENNO_FLASH_API_KEY", "flash-CANARY-5124"),
    ];

    // doctor --json: 値は出さず、名前だけ出す。
    let o = denno(&td, envs, &["doctor", "--json"]);
    assert_no_panic(&o, "doctor json");
    let out = format!("{}{}", stdout(&o), stderr(&o));
    for needle in [
        CANARY,
        "hf-CANARY-5124",
        "CANARY-5124",
        "flash-CANARY-5124",
    ] {
        assert!(!out.contains(needle), "doctor --json に秘密 {needle} が漏れた:\n{out}");
    }
    for key in [
        "DENNO_API_KEY",
        "DENNO_HF_TOKEN",
        "DENNO_AUTH_HEADER",
        "DENNO_BEARER_TOKEN",
        "DENNO_FLASH_API_KEY",
    ] {
        assert!(out.contains(key), "doctor --json に名前 {key} が無い:\n{out}");
    }
    assert!(out.contains("<redacted>"), "伏せ字が無い:\n{out}");

    // doctor (text) も同様。
    let o = denno(&td, envs, &["doctor"]);
    assert_no_panic(&o, "doctor text");
    let out = format!("{}{}", stdout(&o), stderr(&o));
    assert!(!out.contains(CANARY), "doctor text に秘密が漏れた:\n{out}");
    assert!(out.contains("DENNO_API_KEY"), "{}", out);

    // --print-config の起動前診断 (stderr) にも値は出ない (名前だけ)。
    let o = denno(&td, envs, &["serve-flash", "--print-config"]);
    assert_no_panic(&o, "print-config with secrets");
    let out = format!("{}{}", stdout(&o), stderr(&o));
    assert!(!out.contains(CANARY), "print-config に秘密が漏れた:\n{out}");
    assert!(!out.contains("hf-CANARY-5124"), "{out}");
}

#[test]
fn secrets_in_config_errors_and_serve_args_are_redacted() {
    let td = TempDir::new("secrets2");

    // 未知キー (秘密名) の値はエラー文に出さない。
    let cfg = td.write("s.toml", format!("api_key = \"{CANARY}\"\n").as_bytes());
    let o = run_config(&td, &cfg);
    assert_no_panic(&o, "unknown secret key");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(!e.contains(CANARY), "設定エラーに秘密が漏れた:\n{e}");
    assert!(e.contains("api_key"), "名前は出すべき: {e}");
    assert!(e.contains("未知のキー"), "{e}");

    // 未クォートの秘密値 (構文エラー経由) も行ごと伏せる。
    let cfg = td.write("s2.toml", format!("token = {CANARY}\n").as_bytes());
    let o = run_config(&td, &cfg);
    assert_no_panic(&o, "unquoted secret value");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    assert!(!stderr(&o).contains(CANARY), "{}", stderr(&o));

    // `serve --api-key` は起動失敗のエラーに値を出さない。
    let o = denno(
        &td,
        &[],
        &["serve", "/nonexistent-repo-5124", "--api-key", CANARY],
    );
    assert_no_panic(&o, "serve api-key");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    let out = format!("{}{}", stdout(&o), stderr(&o));
    assert!(!out.contains(CANARY), "serve のエラーに api-key が漏れた:\n{out}");
}

// ===== 6. 壊れた / 深い / 重複した設定 =====

#[test]
fn malformed_and_nested_configs_fail_closed() {
    let td = TempDir::new("malformed");

    // 深いネスト (セクション非対応)。再帰せず 1 行で弾く。
    let mut deep = String::new();
    deep.push_str(&"[".repeat(2000));
    deep.push_str(&"]".repeat(2000));
    deep.push('\n');
    let cfg = td.write("deep.toml", deep.as_bytes());
    let o = run_config(&td, &cfg);
    assert_no_panic(&o, "deep nesting");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("セクション"), "{}", stderr(&o));

    // 未クォートの文字列 / 末尾の余分な文字 / 重複キー: 行番号付きで拒否。
    let cases: &[(&str, &str)] = &[
        ("dir = /tmp/x\n", "未対応"),
        ("dir = \"x\" extra\n", "余分な文字"),
        ("port = 1\nport = 2\n", "重複"),
        ("name = \"unterminated\n", "閉じ"),
    ];
    for (i, (body, want)) in cases.iter().enumerate() {
        let cfg = td.write(&format!("case{i}.toml"), body.as_bytes());
        let o = run_config(&td, &cfg);
        assert_no_panic(&o, body);
        assert_eq!(
            o.status.code(),
            Some(RUNTIME_ERROR),
            "{body:?}: {}\n{}",
            want,
            stderr(&o)
        );
        let e = stderr(&o);
        assert!(e.contains(want), "{body:?}: {want:?} が無い:\n{e}");
        assert!(
            e.contains(&format!("case{i}.toml:")),
            "{body:?}: 行番号付きのファイル名が無い:\n{e}"
        );
    }
}

// ===== 7. 重複フラグ =====

#[test]
fn duplicate_flags_are_rejected_by_clap() {
    let td = TempDir::new("dupflags");

    let o = denno(
        &td,
        &[],
        &["serve-flash", "--port", "1111", "--port", "2222", "--print-config"],
    );
    assert_no_panic(&o, "duplicate --port");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("--port"), "{}", stderr(&o));

    let a = td.write("a.toml", b"dir = \"/a\"\n");
    let b = td.write("b.toml", b"dir = \"/b\"\n");
    let o = denno(
        &td,
        &[],
        &[
            "serve-flash",
            "--config",
            a.to_str().unwrap(),
            "--config",
            b.to_str().unwrap(),
            "--print-config",
        ],
    );
    assert_no_panic(&o, "duplicate --config");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("--config"), "{}", stderr(&o));
}

// ===== 8. doctor --dir の境界 =====

#[test]
fn doctor_dir_edges_are_fail_closed() {
    let td = TempDir::new("doctor");

    // ファイルを --dir に渡す -> 終了 1、panic しない。
    let file = td.write("notadir.gguf", b"abc");
    let o = denno(&td, &[], &["doctor", "--dir", file.to_str().unwrap()]);
    assert_no_panic(&o, "doctor --dir file");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("読めない"), "{}", stderr(&o));

    // `.gguf` で終わるディレクトリはシャードとして数えない (以前は fail-open)。
    // 00002 だけ実ファイルで置き、00001 をディレクトリにする。
    let dir = td.mkdir("model");
    std::fs::create_dir(dir.join("m-00001-of-00002.gguf")).expect("mkdir fake shard");
    std::fs::write(dir.join("m-00002-of-00002.gguf"), b"xyz").expect("write real shard");

    let o = denno(&td, &[], &["doctor", "--dir", dir.to_str().unwrap(), "--json"]);
    assert_no_panic(&o, "doctor fake shard dir");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    let v: serde_json::Value = serde_json::from_str(stdout(&o).trim())
        .unwrap_or_else(|e| panic!("doctor JSON が壊れている: {e}\n{}", stdout(&o)));
    let model = &v["model"];
    assert_eq!(model["ok"], false, "{model}");
    let missing: Vec<&str> = model["missing_shards"]
        .as_array()
        .expect("missing_shards")
        .iter()
        .map(|x| x.as_str().unwrap_or(""))
        .collect();
    assert_eq!(missing, vec!["00001"], "ディレクトリをシャードと誤認した: {model}");
    let shards: Vec<&str> = model["shards"]
        .as_array()
        .expect("shards")
        .iter()
        .map(|s| s["name"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(shards, vec!["m-00002-of-00002.gguf"], "{model}");

    // 対照: 実体を指す symlink のシャードは従来どおり数える。
    let dir2 = td.mkdir("model_link");
    let real = td.write("real-shard.gguf", b"12345");
    std::os::unix::fs::symlink(&real, dir2.join("m.gguf")).expect("symlink shard");
    let o = denno(&td, &[], &["doctor", "--dir", dir2.to_str().unwrap(), "--json"]);
    assert_no_panic(&o, "doctor symlinked shard");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let v: serde_json::Value = serde_json::from_str(stdout(&o).trim()).expect("json");
    assert_eq!(v["model"]["ok"], true, "{}", v["model"]);
}

// ===== 9. info の config.json もブロックしない =====

#[test]
fn info_config_json_fifo_does_not_block() {
    let td = TempDir::new("info");
    let dir = td.mkdir("model");
    let fifo = dir.join("config.json");
    if !mkfifo(&fifo) {
        return; // mkfifo が無い環境ではスキップ
    }
    let o = denno(&td, &[], &["info", dir.to_str().unwrap()]);
    assert_no_panic(&o, "info fifo config.json");
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("config.json"), "{e}");
    assert!(!e.contains("panicked"), "{e}");
}
