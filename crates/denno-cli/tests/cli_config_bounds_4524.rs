//! task 4524: denno-cli の引数解析・env 優先順位・モデルパス解決・終了コードの
//! CPU 境界監査を実バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! 対象:
//! 1. `--help` / `--version` / `version` が終了 0 で、stdout が非空。
//! 2. 未知フラグ / 未知サブコマンド / 必須引数欠落は clap の終了 2 で止まり、
//!    panic も backtrace も出さない。
//! 3. 数値境界: `--port 0 / 65536 / -1 / abc`、`--max-ctx 0 / u64::MAX /
//!    u32::MAX+1 / abc`、`--threads 0 / 999999`、`--temperature NaN / -1`。
//!    0 は `--port` の既存契約 (OS 任せの一時ポート) として受理し、それ以外の
//!    範囲外は clap (2) か設定解決 (1) で人間向けの stderr を出して止まる。
//! 4. モデルパス: 存在しない / ディレクトリ / `.gguf` の無いディレクトリ /
//!    壊れたシンボリックリンク / 壊れた (magic 不正・空) ファイル / `..` を含む
//!    相対パス / 非 ASCII (UTF-8) のディレクトリ・ファイル名。
//! 5. CLI フラグ > 環境変数 > 設定ファイル > 既定値。明示フラグは env を上書きし、
//!    不正な env は panic せず (上書き時は警告、単独時は非 0) 診断に名前を出す。
//!
//! CPU のみ。GPU・ネットワーク・実モデルの重み・待ち受けソケットは使わない。
//! 各子プロセスは env を clear し、専用 HOME/cwd を渡すのでホスト状態に依存しない。

use std::os::unix::fs::symlink;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

/// clap の解析エラー (使い方の誤り)。
const CLAP_ERROR: i32 = 2;
/// tokenize の自前エラー (GGUF / 入力ファイル)。
const TOKENIZE_INPUT_ERROR: i32 = 3;
/// Rust の panic。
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
            "denno4524_{}_{}_{}_{}",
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

    fn home(&self) -> PathBuf {
        self.path.join("home")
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

// ===== 子プロセス起動 (env を隔離) =====

fn denno(t: &TempDir, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let home = t.home();
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.current_dir(t.path());
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    cmd.env("TMPDIR", t.path());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    // chat の REPL が stdin を待たないように閉じる。
    cmd.stdin(Stdio::null());
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn what(args: &[&str]) -> String {
    format!("denno {}", args.join(" "))
}

/// panic / backtrace の痕跡が無いこと。
fn assert_no_panic(o: &Output, ctx: &str) {
    let err = stderr(o);
    assert_ne!(
        o.status.code(),
        Some(PANIC),
        "{ctx}: 子プロセスが panic した:\n{err}"
    );
    for needle in ["panicked at", "stack backtrace:", "RUST_BACKTRACE"] {
        assert!(!err.contains(needle), "{ctx}: stderr に {needle:?}:\n{err}");
    }
}

/// clap の解析エラー共通形: 終了 2、stdout 空、`error:` 前置き、直し方つき。
fn assert_clap_error(o: &Output, ctx: &str, needles: &[&str]) {
    assert_no_panic(o, ctx);
    assert_eq!(
        o.status.code(),
        Some(CLAP_ERROR),
        "{ctx}: stderr=\n{}",
        stderr(o)
    );
    assert_eq!(stdout(o), "", "{ctx}: 解析エラーで stdout に何か出た");
    let err = stderr(o);
    assert!(
        err.lines().next().unwrap_or("").starts_with("error:"),
        "{ctx}: stderr 1 行目が `error:` で始まらない:\n{err}"
    );
    assert!(
        err.contains("Usage:") || err.contains("For more information, try '--help'"),
        "{ctx}: stderr に直し方が無い:\n{err}"
    );
    for n in needles {
        assert!(err.contains(n), "{ctx}: stderr に {n:?} が無い:\n{err}");
    }
}

/// 実行時エラー共通形: 非 0、panic 無し、非空 stderr、ANSI エスケープ無し。
fn assert_clean_failure(o: &Output, ctx: &str, code: i32, needles: &[&str]) -> String {
    assert_no_panic(o, ctx);
    assert_eq!(o.status.code(), Some(code), "{ctx}: stderr=\n{}", stderr(o));
    let err = stderr(o);
    assert!(!err.trim().is_empty(), "{ctx}: stderr が空");
    assert!(
        !err.contains('\u{1b}'),
        "{ctx}: stderr に ANSI エスケープ:\n{err:?}"
    );
    for n in needles {
        assert!(err.contains(n), "{ctx}: stderr に {n:?} が無い:\n{err}");
    }
    err
}

fn assert_ok(o: &Output, ctx: &str) -> String {
    assert_no_panic(o, ctx);
    assert!(
        o.status.success(),
        "{ctx}: 終了コード {:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        stdout(o),
        stderr(o)
    );
    stdout(o)
}

/// root ではパーミッションを無視して読めるので、その確認だけ飛ばす。
fn skip_if_root() -> bool {
    // SAFETY: `geteuid` は引数も副作用も無い単純な libc 呼び出し。
    unsafe { libc::geteuid() == 0 }
}

// ===== 合成 GGUF (inspect / tokenize が通る最小構成) =====

enum Kv<'a> {
    Str(&'a str),
    StrArr(&'a [String]),
    U32Arr(&'a [u32]),
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const T_F32: u32 = 0;

type TensorSpec = (&'static str, Vec<u64>, u32, u64);

fn gguf_bytes(kvs: &[(&str, Kv)], tensors: &[TensorSpec], data_len: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(0x4655_4747u32.to_le_bytes()); // "GGUF"
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        w_str(&mut b, k);
        match v {
            Kv::Str(s) => {
                b.extend(GT_STRING.to_le_bytes());
                w_str(&mut b, s);
            }
            Kv::StrArr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_STRING.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    w_str(&mut b, it);
                }
            }
            Kv::U32Arr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_U32.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    b.extend(it.to_le_bytes());
                }
            }
        }
    }
    for (name, dims, ty, off) in tensors {
        w_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
    }
    let data_start = b.len().div_ceil(32) * 32;
    b.resize(data_start + data_len as usize, 0);
    b
}

/// GPT-2 / llama.cpp の byte → unicode 写像 (全 256 バイト)。
fn byte_level_map() -> Vec<char> {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(0x21u32..=0x7E);
    bs.extend(0xA1u32..=0xAD);
    bs.extend(0xAEu32..=0xFF);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = vec![' '; 256];
    for i in 0..bs.len() {
        map[bs[i] as usize] = char::from_u32(cs[i]).expect("mapped char");
    }
    map
}

fn bl(s: &str, map: &[char]) -> String {
    s.as_bytes().iter().map(|&b| map[b as usize]).collect()
}

fn valid_gguf() -> Vec<u8> {
    let map = byte_level_map();
    let tokens = vec![bl("a", &map), bl("ab", &map), bl("b", &map)];
    let merges = vec![format!("{} {}", bl("a", &map), bl("b", &map))];
    let types = vec![1u32, 1, 1];
    let kvs = vec![
        ("general.architecture", Kv::Str("qwen4exp")),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen35")),
        ("tokenizer.ggml.tokens", Kv::StrArr(&tokens)),
        ("tokenizer.ggml.merges", Kv::StrArr(&merges)),
        ("tokenizer.ggml.token_type", Kv::U32Arr(&types)),
    ];
    let tensors: Vec<TensorSpec> = vec![("token_embd.weight", vec![8, 4], T_F32, 0)];
    gguf_bytes(&kvs, &tensors, 0)
}

// ===== 1. help / version =====

#[test]
fn help_and_version_exit_zero_with_nonempty_stdout() {
    let t = TempDir::new("help");
    for args in [
        &["--help"][..],
        &["--version"][..],
        &["version"][..],
        &["version", "--json"][..],
        &["serve-flash", "--help"][..],
        &["serve", "--help"][..],
        &["generate", "--help"][..],
    ] {
        let o = denno(&t, &[], args);
        let out = assert_ok(&o, &what(args));
        assert!(!out.trim().is_empty(), "{}: stdout が空", what(args));
    }
}

// ===== 2. 未知フラグ / 未知サブコマンド / 必須引数欠落 =====

#[test]
fn unknown_flags_and_subcommands_exit_two_cleanly() {
    let t = TempDir::new("unknown");
    let cases: &[(&[&str], &str)] = &[
        (
            &["--definitely-not-a-flag-4524"],
            "--definitely-not-a-flag-4524",
        ),
        (&["definitely-not-a-sub-4524"], "definitely-not-a-sub-4524"),
        (
            &["serve", "repo/x", "--definitely-not-a-flag-4524"],
            "--definitely-not-a-flag-4524",
        ),
        (
            &["serve-flash", "--definitely-not-a-flag-4524"],
            "--definitely-not-a-flag-4524",
        ),
        (
            &[
                "generate",
                "repo/x",
                "--prompt",
                "p",
                "--definitely-not-a-flag-4524",
            ],
            "--definitely-not-a-flag-4524",
        ),
    ];
    for (args, token) in cases {
        let o = denno(&t, &[], args);
        assert_clap_error(&o, &what(args), &[token]);
    }
}

#[test]
fn missing_required_arguments_exit_two_cleanly() {
    let t = TempDir::new("missing");
    let cases: &[&[&str]] = &[
        &[],
        &["pull"],
        &["info"],
        &["serve"],
        &["generate"],
        &["generate", "repo/x"],
        &["inspect"],
        &["tokenize"],
    ];
    for args in cases {
        let o = denno(&t, &[], args);
        if args.is_empty() {
            // サブコマンド必須。clap は help を stderr に出して終了 2 で、
            // `error:` 前置きではなく Usage 一覧を出す (task 3979 の既存契約)。
            assert_clean_failure(&o, &what(args), CLAP_ERROR, &["Usage:"]);
            assert_eq!(stdout(&o), "", "denno: 解析エラーで stdout に何か出た");
        } else {
            assert_clap_error(&o, &what(args), &[]);
        }
    }

    // `tokenize --dir` は入力源の欠落を自前の使い方エラー (終了 2) で報告する
    // (clap の `error:` 前置きではなく `denno tokenize:` 前置き)。
    let args = ["tokenize", "--dir", "m.gguf"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        &what(&args),
        CLAP_ERROR,
        &["--text", "--stdin"],
    );
}

// ===== 3. 数値境界 =====

#[test]
fn port_boundaries_are_clean() {
    let t = TempDir::new("port");
    // 範囲外 / 非数値は clap が 2 で拒否し、フラグ名を出す。
    for args in [
        &["serve-flash", "--port", "-1", "--print-config"][..],
        &["serve-flash", "--port", "65536", "--print-config"][..],
        &["serve-flash", "--port", "abc", "--print-config"][..],
        &["serve", "repo/x", "--port", "-1"][..],
        &["serve", "repo/x", "--port", "65536"][..],
        &["serve", "repo/x", "--port", "abc"][..],
    ] {
        let o = denno(&t, &[], args);
        assert_clap_error(&o, &what(args), &["--port"]);
    }

    // 0 は「OS 任せの一時ポート」の既存契約。ソケットを開かない
    // --print-config では 0 で終わり、表示にも port = 0 が出る。
    let args = ["serve-flash", "--port", "0", "--print-config"];
    let out = assert_ok(&denno(&t, &[], &args), &what(&args));
    assert!(out.contains("port = 0"), "port 0 が表示されない:\n{out}");
}

#[test]
fn max_ctx_boundaries_are_clean() {
    let t = TempDir::new("maxctx");

    // 0 / u64::MAX / u32::MAX+1 は clap を通り、設定解決の範囲検査で終了 1。
    for value in ["0", "18446744073709551615", "4294967296"] {
        let args = ["serve-flash", "--max-ctx", value, "--print-config"];
        let err = assert_clean_failure(
            &denno(&t, &[], &args),
            &what(&args),
            1,
            &["max_ctx", "1..=4294967295", "--max-ctx"],
        );
        assert!(
            err.contains(value),
            "指定値 {value} が stderr に無い:\n{err}"
        );
    }

    // 非数値は clap が 2。
    let args = ["serve-flash", "--max-ctx", "abc", "--print-config"];
    assert_clap_error(&denno(&t, &[], &args), &what(&args), &["--max-ctx"]);

    // 下限 1 は通る (max_tokens との警告は出るが終了 0)。
    let args = ["serve-flash", "--max-ctx", "1", "--print-config"];
    let out = assert_ok(&denno(&t, &[], &args), &what(&args));
    assert!(out.contains("max_ctx = 1"), "max_ctx = 1 が無い:\n{out}");
}

#[test]
fn max_tokens_and_kv_slots_boundaries_are_clean() {
    let t = TempDir::new("maxtok");
    let args = ["serve-flash", "--max-tokens", "0", "--print-config"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        &what(&args),
        1,
        &["max_tokens", "1..=4294967295"],
    );

    let args = ["serve-flash", "--kv-slots", "9", "--print-config"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        &what(&args),
        1,
        &["kv_slots", "0..=8"],
    );
}

#[test]
fn threads_flag_does_not_exist_and_is_rejected_cleanly() {
    // denno に --threads は無い (スレッド数は RAYON_NUM_THREADS と論理 CPU から
    // 自動決定)。0 / 999999 も「未知フラグ」として終了 2。
    let t = TempDir::new("threads");
    for value in ["0", "999999"] {
        let args = ["generate", "repo/x", "--prompt", "p", "--threads", value];
        let o = denno(&t, &[], &args);
        assert_clap_error(&o, &what(&args), &["unexpected argument", "--threads"]);
    }
}

#[test]
fn temperature_boundaries_are_clean() {
    let t = TempDir::new("temperature");

    // 非有限は値として通り、送信前の引数エラー (終了 1) で止まる。
    for args in [
        &[
            "generate",
            "repo/x",
            "--prompt",
            "p",
            "--temperature",
            "NaN",
        ][..],
        &[
            "generate",
            "repo/x",
            "--prompt",
            "p",
            "--temperature",
            "inf",
        ][..],
        &["chat", "--temperature", "NaN"][..],
        &["chat", "--temperature", "inf"][..],
    ] {
        let o = denno(&t, &[], args);
        assert_clean_failure(&o, &what(args), 1, &["--temperature"]);
    }

    // 負値は clap がフラグ位置のトークンとして拒否する (終了 2)。
    for args in [
        &["generate", "repo/x", "--prompt", "p", "--temperature", "-1"][..],
        &["chat", "--temperature", "-1"][..],
    ] {
        let o = denno(&t, &[], args);
        assert_clap_error(&o, &what(args), &["-1"]);
    }
}

// ===== 4. 同時指定 / 前提フラグ / 値の検証順 =====

#[test]
fn conflicting_and_dependent_options_fail_cleanly() {
    let t = TempDir::new("conflict");

    let args = ["tokenize", "--dir", "m.gguf", "--text", "a", "--stdin"];
    assert_clap_error(
        &denno(&t, &[], &args),
        &what(&args),
        &["cannot be used with", "--text", "--stdin"],
    );

    let args = ["bench", "--compare", "a.json"];
    assert_clap_error(&denno(&t, &[], &args), &what(&args), &["--compare"]);

    let args = ["bench", "--fail-on-regress-pct", "5"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        &what(&args),
        1,
        &["--fail-on-regress-pct requires --compare"],
    );

    // フラグ検証はモデルの有無より先 (task 3769 の契約)。
    let args = ["serve", "repo/x", "--quant", "bogus"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        &what(&args),
        1,
        &["--quant", "bogus"],
    );

    let args = ["serve", "repo/x", "--temperature-cap", "NaN"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        &what(&args),
        1,
        &["--temperature-cap"],
    );
}

// ===== 5. モデルパス境界 =====

#[test]
fn inspect_path_edge_cases_fail_cleanly() {
    let t = TempDir::new("insp_paths");
    std::fs::create_dir_all(t.join("empty")).expect("mkdir empty");
    std::fs::create_dir_all(t.join("only_safetensors")).expect("mkdir st");
    std::fs::write(t.join("only_safetensors/model.safetensors"), b"x").expect("write st");

    // 存在しない / ディレクトリ / 壊れたシンボリックリンク。
    for (path, needles) in [
        (t.join("nope.gguf"), vec!["nope.gguf"]),
        (t.join("empty"), vec!["ディレクトリ"]),
        (t.join("only_safetensors"), vec!["ディレクトリ"]),
        (t.join("broken.gguf"), vec!["broken.gguf"]),
    ] {
        if path.ends_with("broken.gguf") {
            symlink(t.join("gone-4524"), &path).expect("symlink");
        }
        let ps = path.to_string_lossy().to_string();
        let args = ["inspect", &ps];
        assert_clean_failure(&denno(&t, &[], &args), &what(&args), 1, &needles);
    }

    // 壊れた中身 (magic 不正 / 空) も panic せず非 0。
    for (name, body) in [("bad.gguf", &b"not a gguf"[..]), ("zero.gguf", &b""[..])] {
        let p = t.write(name, body);
        let ps = p.to_string_lossy().to_string();
        let args = ["inspect", &ps];
        assert_clean_failure(&denno(&t, &[], &args), &what(&args), 1, &[]);
    }
}

#[test]
fn tokenize_and_serve_flash_directory_edges_fail_cleanly() {
    let t = TempDir::new("dir_edges");
    std::fs::create_dir_all(t.join("empty")).expect("mkdir empty");
    std::fs::create_dir_all(t.join("nogguf")).expect("mkdir nogguf");
    std::fs::write(t.join("nogguf/readme.txt"), b"hi").expect("write");

    for dir in ["empty", "nogguf", "missing"] {
        let ds = t.join(dir).to_string_lossy().to_string();

        let args = ["tokenize", "--dir", &ds, "--text", "a"];
        assert_clean_failure(
            &denno(&t, &[], &args),
            &what(&args),
            TOKENIZE_INPUT_ERROR,
            &[],
        );

        let args = ["serve-flash", "--dir", &ds];
        assert_clean_failure(&denno(&t, &[], &args), &what(&args), 1, &["--dir"]);
    }
}

#[test]
fn relative_path_with_parent_component_resolves() {
    // `sub/../bad.gguf` は `bad.gguf` に解決され、magic 不正として読まれる
    // (パス解決に失敗して「存在しない」になるのではない)。
    let t = TempDir::new("relpath");
    std::fs::create_dir_all(t.join("sub")).expect("mkdir sub");
    t.write("bad.gguf", b"not a gguf");
    let args = ["inspect", "sub/../bad.gguf"];
    assert_clean_failure(&denno(&t, &[], &args), &what(&args), 1, &["bad magic"]);
}

#[test]
fn unreadable_file_and_directory_fail_cleanly() {
    if skip_if_root() {
        return;
    }
    let t = TempDir::new("perm");

    let file = t.write("m.gguf", &valid_gguf());
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).expect("chmod file");
    let fs = file.to_string_lossy().to_string();
    let args = ["inspect", &fs];
    assert_clean_failure(&denno(&t, &[], &args), &what(&args), 1, &[]);
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).expect("restore file");

    let dir = t.join("locked");
    std::fs::create_dir_all(&dir).expect("mkdir locked");
    std::fs::write(dir.join("m.gguf"), valid_gguf()).expect("write in locked");
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o000)).expect("chmod dir");
    let ds = dir.to_string_lossy().to_string();
    let args = ["tokenize", "--dir", &ds, "--text", "a"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        &what(&args),
        TOKENIZE_INPUT_ERROR,
        &[],
    );
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).expect("restore dir");
}

#[test]
fn non_ascii_utf8_paths_work_and_fail_cleanly() {
    let t = TempDir::new("utf8");

    // 非 ASCII のディレクトリ / ファイル名でも、正しい GGUF は開ける。
    let dir = t.join("モデル-4524");
    std::fs::create_dir_all(&dir).expect("mkdir utf8");
    let file = dir.join("テスト.gguf");
    std::fs::write(&file, valid_gguf()).expect("write utf8 gguf");

    let fs = file.to_string_lossy().to_string();
    let args = ["inspect", &fs];
    let out = assert_ok(&denno(&t, &[], &args), &what(&args));
    assert!(out.contains("path:"), "inspect のレポートが無い:\n{out}");

    let ds = dir.to_string_lossy().to_string();
    let args = ["tokenize", "--dir", &ds, "--text", "ab"];
    let out = assert_ok(&denno(&t, &[], &args), &what(&args));
    assert!(!out.trim().is_empty(), "tokenize の出力が空");

    // 非 ASCII の存在しないパスも panic せず非 0。
    let missing = dir.join("無い.gguf");
    let ms = missing.to_string_lossy().to_string();
    let args = ["inspect", &ms];
    assert_clean_failure(&denno(&t, &[], &args), &what(&args), 1, &[]);
}

// ===== 6. CLI > env > 設定ファイル > 既定値 =====

/// `--print-config` 出力から `key = value` 行を探す。
fn config_line<'a>(out: &'a str, key: &str) -> Option<&'a str> {
    out.lines()
        .find(|l| l.starts_with(&format!("{key} = ")) || l.starts_with(&format!("# {key} = ")))
}

#[test]
fn cli_flag_overrides_env_and_reports_source() {
    let t = TempDir::new("precedence");

    // env だけなら env が採用される。
    let args = ["serve-flash", "--print-config"];
    let out = assert_ok(
        &denno(&t, &[("DENNO_FLASH_PORT", "9999")], &args),
        &what(&args),
    );
    let line = config_line(&out, "port").expect("port 行");
    assert!(line.contains("port = 9999"), "{line}");
    assert!(line.contains("source: env DENNO_FLASH_PORT"), "{line}");

    // 明示フラグは env を上書きし、出所は cli になる。
    let args = ["serve-flash", "--port", "8081", "--print-config"];
    let o = denno(&t, &[("DENNO_FLASH_PORT", "9999")], &args);
    let out = assert_ok(&o, &what(&args));
    let line = config_line(&out, "port").expect("port 行");
    assert!(line.contains("port = 8081"), "{line}");
    assert!(line.contains("source: cli"), "{line}");
    // 使われない env は警告に名前を出す (黙って無視しない)。
    assert!(
        stderr(&o).contains("DENNO_FLASH_PORT"),
        "上書きした env の警告が無い:\n{}",
        stderr(&o)
    );

    // 設定ファイル < env < CLI の全段。
    let cfg = t.write("c.toml", b"port = 7000\n");
    let cs = cfg.to_string_lossy().to_string();
    let args = [
        "serve-flash",
        "--config",
        &cs,
        "--port",
        "8081",
        "--print-config",
    ];
    let out = assert_ok(
        &denno(&t, &[("DENNO_FLASH_PORT", "9999")], &args),
        &what(&args),
    );
    let line = config_line(&out, "port").expect("port 行");
    assert!(
        line.contains("port = 8081") && line.contains("source: cli"),
        "{line}"
    );
}

#[test]
fn invalid_env_does_not_panic_and_is_named() {
    let t = TempDir::new("bad_env");

    // 不正な env は単独では非 0 で止まり、名前と値を診断に出す。
    let args = ["serve-flash", "--print-config"];
    let o = denno(&t, &[("DENNO_FLASH_PORT", "abc")], &args);
    assert_clean_failure(&o, &what(&args), 1, &["DENNO_FLASH_PORT", "abc"]);
    assert!(stdout(&o).is_empty(), "失敗時に stdout へ設定が出た");

    // CLI が上書きするなら終了 0。それでも不正 env は [error] として報告する
    // (黙って握り潰さない)。
    let args = ["serve-flash", "--max-ctx", "2048", "--print-config"];
    let o = denno(&t, &[("DENNO_FLASH_MAX_CTX", "bad")], &args);
    let out = assert_ok(&o, &what(&args));
    assert!(out.contains("max_ctx = 2048"), "{out}");
    let err = stderr(&o);
    assert!(err.contains("DENNO_FLASH_MAX_CTX"), "{err}");
    assert!(err.contains("[error]"), "{err}");

    // 範囲外の env も同じ (panic しない)。
    let o = denno(
        &t,
        &[("DENNO_FLASH_MAX_CTX", "18446744073709551615")],
        &["serve-flash", "--print-config"],
    );
    assert_clean_failure(&o, "env max_ctx overflow", 1, &["DENNO_FLASH_MAX_CTX"]);
}

#[test]
fn same_invalid_argv_is_deterministic() {
    let t = TempDir::new("determinism");
    let args = ["serve-flash", "--max-ctx", "0", "--print-config"];
    let a = denno(&t, &[], &args);
    let b = denno(&t, &[], &args);
    assert_eq!(a.status.code(), b.status.code(), "終了コードが揺れた");
    assert_eq!(stderr(&a), stderr(&b), "stderr が揺れた");
}
