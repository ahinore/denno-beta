//! task 3231: `denno serve-flash --config` のファイル経路まわりの黒箱監査。
//!
//! 対象は `config::load` と `--print-config` の組み合わせ。GPU / ネットワークは
//! 使わない (`--print-config` は解決結果を出すだけでサーバーを起動しない)。
//!
//! 確かめること:
//! 1. 読めない設定ファイル (パーミッション 000 / 非 UTF-8 / 親ディレクトリ 000)
//!    は panic せず終了コード 1 で、パスと理由を stderr に出す。stdout は空。
//! 2. シンボリックリンク: 実体ファイルへのリンクは読める。壊れたリンク /
//!    ディレクトリへのリンク / 自己ループは終了コード 1 で、リンクのパスを名指しする。
//! 3. 相対パスの `--config` は cwd 基準で読まれ、出所表示も渡した相対パスのまま
//!    (絶対パスに化けない)。
//! 4. 設定ファイルの `dir` / `mtp_path` / `steer_recipe` は**そのまま**の文字列で
//!    解決される。設定ファイルの置き場所を基準に join しない (cwd 基準)。
//! 5. `$HOME` / `${X}` / `$(cmd)` / `~` は展開されない (字面のまま)。
//! 6. `dir` が決まらないときのエラーは、指定方法 3 つを案内する。

use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// 補助
// ---------------------------------------------------------------------------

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
            "denno3231_{}_{}_{}_{}",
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

    fn write(&self, name: &str, body: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir -p");
        }
        std::fs::write(&p, body).expect("write file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // パーミッションを落としたエントリを消せるように戻す。
        if let Ok(rd) = std::fs::read_dir(&self.path) {
            for e in rd.flatten() {
                let p = e.path();
                let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755));
            }
        }
        let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o755));
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// `denno` を最小 env で起動する。`env_clear` で親の `DENNO_*` を落とす。
fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(cwd);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn print_config(cwd: &Path, envs: &[(&str, &str)], config: &Path) -> Output {
    denno(
        cwd,
        envs,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            config.to_str().expect("temp path is UTF-8"),
        ],
    )
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_no_panic(o: &Output, what: &str) {
    let e = stderr(o);
    assert_ne!(o.status.code(), Some(101), "{what}: panicked\n{e}");
    assert!(!e.contains("panicked at"), "{what}: panic in stderr\n{e}");
}

/// 終了コード 1 + stdout 空 + stderr にパス断片と `読めない` を含む。
fn assert_unreadable(o: &Output, what: &str, path_fragment: &str) {
    assert_no_panic(o, what);
    assert_eq!(
        o.status.code(),
        Some(1),
        "{what}: expected exit 1, got {:?}\nstderr:\n{}",
        o.status.code(),
        stderr(o)
    );
    assert!(
        stdout(o).is_empty(),
        "{what}: stdout must be empty:\n{}",
        stdout(o)
    );
    let e = stderr(o);
    assert!(
        e.contains(path_fragment),
        "{what}: stderr must name {path_fragment:?}\n{e}"
    );
    assert!(
        e.contains("読めない"),
        "{what}: stderr must say 読めない\n{e}"
    );
    // 設定ファイル経路の失敗は「`--config` <path>: 読めない: <os error>」の 1 行。
    assert!(
        e.contains("--config"),
        "{what}: missing `--config` prefix\n{e}"
    );
}

fn skip_if_root() -> bool {
    // SAFETY: `geteuid` は引数も副作用も無い単純な libc 呼び出し。
    unsafe { libc::geteuid() == 0 }
}

/// `key = value` 行からキーの値部分 (引用符込み) を取り出す。
fn value_of(out: &str, key: &str) -> Option<String> {
    for line in out.lines() {
        if line.starts_with('#') {
            continue;
        }
        let (body, _) = line.split_once("  # source: ")?;
        if let Some(rest) = body.strip_prefix(&format!("{key} = ")) {
            return Some(rest.to_string());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 1. 読めない設定ファイル
// ---------------------------------------------------------------------------

#[test]
fn unreadable_config_file_permission_denied_is_a_clean_error() {
    if skip_if_root() {
        return;
    }
    let td = TempDir::new("perm");
    let cfg = td.write("flash.toml", b"dir = \"/models/3231\"\n");
    std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o000)).expect("chmod 000");

    let o = print_config(td.path(), &[], &cfg);

    std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o644)).expect("restore");
    assert_unreadable(&o, "chmod 000 config", "flash.toml");
    assert!(
        stderr(&o).contains("Permission denied") || stderr(&o).contains("permission denied"),
        "os error should be surfaced:\n{}",
        stderr(&o)
    );
}

#[test]
fn config_under_unreadable_parent_directory_is_a_clean_error() {
    if skip_if_root() {
        return;
    }
    let td = TempDir::new("permdir");
    let sub = td.path().join("sealed");
    std::fs::create_dir_all(&sub).expect("mkdir");
    let cfg = sub.join("flash.toml");
    std::fs::write(&cfg, "dir = \"/models/3231\"\n").expect("write");
    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000)).expect("chmod dir 000");

    let o = print_config(td.path(), &[], &cfg);

    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755)).expect("restore");
    assert_unreadable(&o, "unreadable parent dir", "flash.toml");
}

#[test]
fn non_utf8_config_bytes_are_a_clean_error_not_a_panic() {
    let td = TempDir::new("nonutf8");
    // 0xFF は UTF-8 として不正。`dir` 行としては読めない。
    let mut body = b"dir = \"/models/3231\"\n".to_vec();
    body.extend_from_slice(&[0xFF, 0xFE, 0x00]);
    let cfg = td.write("binary.toml", &body);

    let o = print_config(td.path(), &[], &cfg);
    assert_unreadable(&o, "non-UTF-8 config", "binary.toml");
}

// ---------------------------------------------------------------------------
// 2. シンボリックリンク
// ---------------------------------------------------------------------------

#[test]
fn symlink_to_valid_config_file_loads() {
    let td = TempDir::new("linkok");
    let real = td.write("real.toml", b"dir = \"/models/3231\"\nport = 9321\n");
    let link = td.path().join("link.toml");
    symlink(&real, &link).expect("symlink");

    let o = print_config(td.path(), &[], Path::new("link.toml"));
    assert_no_panic(&o, "symlink -> file");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(value_of(&out, "dir").as_deref(), Some("\"/models/3231\""));
    assert_eq!(value_of(&out, "port").as_deref(), Some("9321"));
    // 出所は渡したリンクのパス (実体 `real.toml` に解決しない)。
    assert!(
        out.contains("source: config link.toml"),
        "origin must stay the link path:\n{out}"
    );
    assert!(
        !out.contains("real.toml"),
        "origin must not follow the link:\n{out}"
    );
}

#[test]
fn broken_symlink_config_is_a_clean_error() {
    let td = TempDir::new("linkbroken");
    let link = td.path().join("broken.toml");
    symlink(td.path().join("does-not-exist-3231"), &link).expect("symlink");

    let o = print_config(td.path(), &[], &link);
    assert_unreadable(&o, "broken symlink config", "broken.toml");
}

#[test]
fn symlink_to_directory_config_is_a_clean_error() {
    let td = TempDir::new("linkdir");
    let link = td.path().join("dirlink.toml");
    symlink(td.path(), &link).expect("symlink");

    let o = print_config(td.path(), &[], &link);
    assert_unreadable(&o, "symlink -> dir config", "dirlink.toml");
}

#[test]
fn symlink_loop_config_is_a_clean_error() {
    let td = TempDir::new("linkloop");
    let link = td.path().join("loop.toml");
    symlink(&link, &link).expect("self symlink");

    let o = print_config(td.path(), &[], &link);
    assert_unreadable(&o, "symlink loop config", "loop.toml");
}

// ---------------------------------------------------------------------------
// 3. 相対パスの `--config`
// ---------------------------------------------------------------------------

#[test]
fn relative_config_path_is_read_from_cwd_and_kept_relative_in_origin() {
    let td = TempDir::new("relcfg");
    td.write(
        "flash.toml",
        b"dir = \"/models/3231\"\nname = \"rel-name\"\n",
    );

    // cwd = td、`--config flash.toml` (相対)。
    let o = print_config(td.path(), &[], Path::new("flash.toml"));
    assert_no_panic(&o, "relative config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let out = stdout(&o);
    assert_eq!(value_of(&out, "name").as_deref(), Some("\"rel-name\""));
    // 出所表示は渡した相対パスのまま (一時ディレクトリの絶対パスを漏らさない)。
    assert!(
        out.contains("source: config flash.toml"),
        "origin must stay relative:\n{out}"
    );
    let abs = td.path().to_str().expect("utf8 path");
    assert!(
        !out.contains(abs),
        "absolute temp path leaked into output:\n{out}"
    );
}

// ---------------------------------------------------------------------------
// 4. 相対のモデルパスは cwd 基準 (設定ファイル基準で join しない)
// ---------------------------------------------------------------------------

#[test]
fn relative_model_dir_is_resolved_verbatim_not_against_config_location() {
    let td = TempDir::new("relmodel");
    // 設定ファイルはサブディレクトリに置く。もし config 基準で join するなら
    // 値は `cfgdir/models/x` に化ける。
    let cfg = td.write(
        "cfg/flash.toml",
        b"dir = \"models/x\"\nmtp_path = \"weights/mtp.bin\"\n",
    );
    let cwd = td.path().join("work");
    std::fs::create_dir_all(&cwd).expect("mkdir cwd");

    let o = print_config(&cwd, &[], &cfg);
    assert_no_panic(&o, "relative model dir");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let out = stdout(&o);
    assert_eq!(
        value_of(&out, "dir").as_deref(),
        Some("\"models/x\""),
        "relative dir must stay verbatim:\n{out}"
    );
    assert_eq!(
        value_of(&out, "mtp_path").as_deref(),
        Some("\"weights/mtp.bin\""),
        "relative mtp_path must stay verbatim:\n{out}"
    );
    assert!(
        !out.contains("cfg/models/x"),
        "must not join against config dir:\n{out}"
    );
}

// ---------------------------------------------------------------------------
// 5. `$` / `~` は展開しない (字面のまま)
// ---------------------------------------------------------------------------

#[test]
fn dollar_and_tilde_values_are_literal_not_expanded() {
    let td = TempDir::new("dollar");
    let cfg = td.write(
        "flash.toml",
        b"dir = \"$HOME/models\"\n\
          mtp_path = \"${MTP_ROOT}/mtp.bin\"\n\
          steer_recipe = \"$(whoami)/recipe.json\"\n\
          name = \"~/names/flash\"\n",
    );
    // 展開されたら現れる sentinel。HOME を差し替えて混入を検出する。
    let home_sentinel = "/denno3231-expanded-home-sentinel";
    let envs = [
        ("HOME", home_sentinel),
        ("MTP_ROOT", "/denno3231-expanded-mtp-sentinel"),
    ];

    let o = print_config(td.path(), &envs, &cfg);
    assert_no_panic(&o, "dollar literal");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let out = stdout(&o);
    assert_eq!(value_of(&out, "dir").as_deref(), Some("\"$HOME/models\""));
    assert_eq!(
        value_of(&out, "mtp_path").as_deref(),
        Some("\"${MTP_ROOT}/mtp.bin\"")
    );
    assert_eq!(
        value_of(&out, "steer_recipe").as_deref(),
        Some("\"$(whoami)/recipe.json\"")
    );
    assert_eq!(value_of(&out, "name").as_deref(), Some("\"~/names/flash\""));

    // どの出力にも展開後の値が現れない。
    let err = stderr(&o);
    for sentinel in [home_sentinel, "/denno3231-expanded-mtp-sentinel"] {
        assert!(
            !out.contains(sentinel),
            "expanded {sentinel} leaked:\n{out}"
        );
        assert!(
            !err.contains(sentinel),
            "expanded {sentinel} leaked to stderr:\n{err}"
        );
    }
}

#[test]
fn dollar_sign_survives_a_render_reparse_round_trip() {
    let td = TempDir::new("dollarround");
    let cfg = td.write("flash.toml", b"dir = \"$DENNO_FLASH_DIR/models\"\n");

    let first = print_config(td.path(), &[], &cfg);
    assert_eq!(first.status.code(), Some(0), "stderr:\n{}", stderr(&first));
    let rendered = stdout(&first);
    assert!(
        rendered.contains("dir = \"$DENNO_FLASH_DIR/models\""),
        "rendered config lost the literal `$`:\n{rendered}"
    );

    // 表示結果を設定ファイルとして読み直しても同じ値 (二重展開しない)。
    let again = td.write("rendered.toml", rendered.as_bytes());
    let second = print_config(td.path(), &[], &again);
    assert_eq!(
        second.status.code(),
        Some(0),
        "stderr:\n{}",
        stderr(&second)
    );
    assert_eq!(
        value_of(&stdout(&second), "dir").as_deref(),
        Some("\"$DENNO_FLASH_DIR/models\"")
    );
}

// ---------------------------------------------------------------------------
// 6. `dir` 未指定時の案内
// ---------------------------------------------------------------------------

#[test]
fn missing_dir_error_names_all_three_ways_to_set_it() {
    let td = TempDir::new("nodir");
    // 設定ファイルはあるが `dir` が無い。--print-config を外すと起動経路に入る。
    let cfg = td.write("flash.toml", b"port = 9322\n");

    let o = denno(
        td.path(),
        &[],
        &["serve-flash", "--config", cfg.to_str().expect("utf8 path")],
    );
    assert_no_panic(&o, "missing dir");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("`dir` が決まらない"), "{e}");
    for needle in ["--dir", "DENNO_FLASH_DIR", "dir = "] {
        assert!(
            e.contains(needle),
            "diagnostic must mention {needle:?}:\n{e}"
        );
    }
}
