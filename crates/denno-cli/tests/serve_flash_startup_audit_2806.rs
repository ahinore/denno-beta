//! task 2806: `denno serve-flash` の起動 / 停止まわりの診断の監査。
//!
//! 確かめること:
//!
//! 1. 起動に失敗する入力 (dir 未指定 / 存在しない dir / .gguf の無い dir /
//!    dir が普通のファイル / 読めない dir / 不正な --host / 使用中のポート) は
//!    **パニックせず** 終了コード 1 で落ち、stderr に原因と次の手が 1 行で出る。
//! 2. ポート衝突と --host の失敗は**モデルの読み込みより前**に起きる
//!    (以前は 27B を読み終えてから bind していた)。
//! 3. `DENNO_FLASH_*` の解釈は、空 / 空白のみ / 負 / 0 / 桁あふれ / 前後の
//!    空白 / 大文字小文字のどれでも決定的 (既定へ落ちるか、そのまま読むか)。
//! 4. 失敗した起動は一時ファイルを残さない (カレントにも dir の中にも)。
//!
//! denno-cli は bin クレートなので crate 内部へは触れない。純関数は
//! `#[path]` で実ファイルを取り込んで実物を叩き (既存の
//! `tests/flash_batch_edge_1606.rs` / `tests/serve_flash_limits_audit_2641.rs`
//! と同じ流儀)、プロセス全体の挙動は実バイナリ (`CARGO_BIN_EXE_denno`) で見る。
//!
//! GPU もネットワークも使わない。ポートは ephemeral (bind 済みの 0 番) だけで、
//! 8098 は触らない。数値経路 (decode / prefill) には触れない。

#[path = "../src/serve_flash_env.rs"]
mod flash_env;

#[path = "../src/flash_batch.rs"]
mod flash_batch;

#[allow(dead_code)]
#[path = "../src/serve_flash_http.rs"]
mod http_req;

use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use flash_batch::{max_batch_from, DEFAULT_MAX_BATCH, MAX_BATCH};
use flash_env::{
    aux_ctx_enabled, aux_ctx_max_tok, aux_ctx_ratio, kv_slot_max_tok, kv_slots_from,
    model_reuse_enabled, prefix_splice_enabled, KV_SLOTS_MAX,
};
use http_req::{
    ReqLimits, DEFAULT_MAX_BODY, DEFAULT_MAX_HEADERS, DEFAULT_MAX_LINE, ENV_MAX_BODY,
    ENV_MAX_HEADERS, ENV_MAX_LINE,
};

/// 起動がハングしたら失敗にする粗い上限 (ベンチマークではない)。
const HANG_GUARD: Duration = Duration::from_secs(30);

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
        let path = std::env::temp_dir().join(format!(
            "denno2806_{}_{}_{}",
            std::process::id(),
            n,
            tag
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write temp file");
        p
    }

    /// 中身のファイル名 (昇順)。漏れの検出に使う。
    fn entries(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.path)
            .expect("read temp dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        v.sort();
        v
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// env を触るテストの直列化 (同一バイナリ内だけ排他すれば足りる)。
fn env_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// 親の `DENNO_*` を落とした env (テストの出力をホストの設定に左右させない)。
fn clean_env(extra: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| !k.starts_with("DENNO_"))
        .collect();
    for (k, val) in extra {
        v.push(((*k).to_string(), (*val).to_string()));
    }
    v
}

/// `denno` を `cwd` で起動する。ハングしたら殺して失敗にする。
fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args)
        .current_dir(cwd)
        .env_clear()
        .envs(clean_env(envs))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn denno");
    let started = Instant::now();
    loop {
        match child.try_wait().expect("wait denno") {
            Some(_) => break,
            None if started.elapsed() > HANG_GUARD => {
                let _ = child.kill();
                let out = child.wait_with_output().expect("collect denno");
                panic!(
                    "denno {args:?} が {:?} 以内に終わらない\nstderr:\n{}",
                    HANG_GUARD,
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            None => std::thread::sleep(Duration::from_millis(10)),
        }
    }
    child.wait_with_output().expect("collect denno")
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).to_string()
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).to_string()
}

/// 失敗の共通契約: 終了コード 1、パニック無し、原因の語を含む。
fn assert_clean_failure(out: &Output, needles: &[&str]) {
    let err = stderr_of(out);
    assert_eq!(
        out.status.code(),
        Some(1),
        "終了コードが 1 でない (パニックは 101)\nstderr:\n{err}"
    );
    assert!(
        !err.contains("panicked at"),
        "パニックした\nstderr:\n{err}"
    );
    for n in needles {
        assert!(
            err.contains(n),
            "stderr に {n:?} が無い\nstderr:\n{err}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. env の解釈 (純関数を実物で固定)
// ---------------------------------------------------------------------------

/// 真偽フラグ 3 つ (`AUX_CTX` / `MODEL_REUSE` / `PREFIX_SPLICE`) は同じ規約
/// (task 3754)。既定 true、`0` / `false` / `no` / `off` だけ false。前後の
/// 空白は無視し、大文字小文字は区別しない。未知の値は既定 true。
#[test]
fn flag_env_truth_table_is_deterministic() {
    let cases: &[(Option<&str>, bool)] = &[
        (None, true),
        (Some(""), true),
        (Some(" "), true),
        (Some("   "), true),
        (Some("0"), false),
        (Some("false"), false),
        (Some("no"), false),
        (Some("off"), false),
        (Some("1"), true),
        (Some("true"), true),
        (Some("yes"), true),
        (Some("on"), true),
        // 空白付き・大文字も同じ綴りとして読む。
        (Some(" 0 "), false),
        (Some("FALSE"), false),
        (Some("No"), false),
        (Some(" OFF "), false),
        (Some(" ON "), true),
        (Some("00"), true),
        (Some("-1"), true),
        (Some("18446744073709551616"), true),
        (Some("null"), true),
    ];
    for &(input, want) in cases {
        assert_eq!(aux_ctx_enabled(input), want, "AUX_CTX input={input:?}");
        assert_eq!(model_reuse_enabled(input), want, "MODEL_REUSE input={input:?}");
        assert_eq!(
            prefix_splice_enabled(input),
            want,
            "PREFIX_SPLICE input={input:?}"
        );
    }
}

/// task 3515/3754: `DENNO_CUDA_FAST_INIT` は既定 on。`0` / `false` / `off` /
/// `no` だけが off。空は未設定と同じ (既定 on)、未知の値も既定 on。
#[test]
fn fast_init_env_truth_table_is_deterministic() {
    use denno_engine::model::start_warm::fast_init_from;
    // task 3515: 既定 on になった (起動時の二重構築 1.07 s を消すだけ)。
    let cases: &[(Option<&str>, bool)] = &[
        (None, true),
        (Some(""), true),
        (Some(" "), true),
        (Some("0"), false),
        (Some("false"), false),
        (Some("no"), false),
        (Some("off"), false),
        (Some("1"), true),
        (Some("true"), true),
        (Some("on"), true),
        (Some("ON"), true),
        (Some("yes"), true),
        (Some(" 1 "), true),
        (Some("2"), true),
    ];
    for &(input, want) in cases {
        assert_eq!(fast_init_from(input), want, "FAST_INIT input={input:?}");
    }
}

/// 数値 env の境界: 空 / 空白 / 負 / 0 / 桁あふれ / 末尾ゴミは既定へ、
/// 前後の空白と先頭の `+` は数として読む。
#[test]
fn numeric_env_truth_table_is_deterministic() {
    // (入力, aux_ctx_max_tok, aux_ctx_ratio, kv_slots_from)
    let cases: &[(Option<&str>, usize, usize, usize)] = &[
        (None, 2048, 4, 2),
        (Some(""), 2048, 4, 2),
        (Some("   "), 2048, 4, 2),
        (Some("0"), 8, 0, 2),          // AUX_TOK は 8 に丸め、RATIO は 0 を保つ
        (Some("-1"), 2048, 4, 2),      // 負は usize として読めない = 既定
        (Some("-0"), 2048, 4, 2),
        (Some("+16"), 16, 16, 2),      // 先頭の + は通る
        (Some(" 64 "), 64, 64, 2),     // 前後の空白は無視
        (Some("1"), 8, 1, 1),          // AUX_TOK は下限 8、KV_SLOTS は 1
        (Some("8"), 8, 8, 8),
        (Some("9"), 9, 9, 2),          // KV_SLOTS は上限 8 を超えたら既定 2
        (Some("2x"), 2048, 4, 2),      // 末尾ゴミは非数
        (Some("2.0"), 2048, 4, 2),
        (Some("0x10"), 2048, 4, 2),
        (Some("18446744073709551615"), usize::MAX, usize::MAX, 2), // usize::MAX は読める
        (Some("18446744073709551616"), 2048, 4, 2),                // 1 桁多い = 桁あふれ
        (Some("99999999999999999999999999"), 2048, 4, 2),
    ];
    for &(input, want_tok, want_ratio, want_slots) in cases {
        assert_eq!(aux_ctx_max_tok(input), want_tok, "AUX_TOK input={input:?}");
        assert_eq!(aux_ctx_ratio(input), want_ratio, "AUX_RATIO input={input:?}");
        assert_eq!(kv_slots_from(input), want_slots, "KV_SLOTS input={input:?}");
    }
    assert_eq!(KV_SLOTS_MAX, 8);
}

/// `DENNO_KV_SLOT_TOK`: 8 未満・非数・空は「文脈長まで」、読めた値は
/// `max_ctx` で頭打ち。
#[test]
fn kv_slot_tok_env_truth_table_is_deterministic() {
    let cases: &[(Option<&str>, usize)] = &[
        (None, 4096),
        (Some(""), 4096),
        (Some(" "), 4096),
        (Some("0"), 4096),
        (Some("-1"), 4096),
        (Some("7"), 4096),
        (Some("8"), 8),
        (Some(" 1024 "), 1024),
        (Some("+512"), 512),
        (Some("4096"), 4096),
        (Some("999999"), 4096), // max_ctx で頭打ち
        (Some("18446744073709551616"), 4096),
    ];
    for &(input, want) in cases {
        assert_eq!(kv_slot_max_tok(input, 4096), want, "input={input:?}");
    }
}

/// `DENNO_FLASH_MAX_BATCH`: 既定 1、0/負/typo は 1、上限 8 で丸める。
#[test]
fn max_batch_env_truth_table_is_deterministic() {
    let cases: &[(Option<&str>, usize)] = &[
        (None, 1),
        (Some(""), 1),
        (Some("   "), 1),
        (Some("0"), 1),
        (Some("-1"), 1),
        (Some("+2"), 2),
        (Some(" 4 "), 4),
        (Some("8"), 8),
        (Some("9"), 8),
        (Some("18446744073709551616"), 1),
        (Some("many"), 1),
    ];
    for &(input, want) in cases {
        assert_eq!(max_batch_from(input), want, "input={input:?}");
    }
    assert_eq!(DEFAULT_MAX_BATCH, 1);
    assert_eq!(MAX_BATCH, 8);
}

/// (env 3 つ, 期待する (line, headers, body))。
type EnvCase = ([Option<&'static str>; 3], (usize, usize, usize));

/// `DENNO_FLASH_MAX_LINE` / `MAX_HEADERS` / `MAX_BODY` は本番の読み手
/// (`ReqLimits::from_env`) で確かめる。0 / 負 / 非数 / 空 / 桁あふれは既定。
#[test]
fn http_limit_env_truth_table_is_deterministic() {
    let _g = env_lock();
    let keys = [ENV_MAX_LINE, ENV_MAX_HEADERS, ENV_MAX_BODY];
    let defaults = (DEFAULT_MAX_LINE, DEFAULT_MAX_HEADERS, DEFAULT_MAX_BODY);
    let restore: Vec<(String, Option<String>)> = keys
        .iter()
        .map(|k| ((*k).to_string(), std::env::var(k).ok()))
        .collect();
    let set = |vals: [Option<&str>; 3]| {
        for (k, v) in keys.iter().zip(vals.iter()) {
            match v {
                Some(s) => std::env::set_var(k, s),
                None => std::env::remove_var(k),
            }
        }
    };
    let read = || {
        let l = ReqLimits::from_env();
        (l.max_line, l.max_headers, l.max_body)
    };

    let cases: &[EnvCase] = &[
        ([None, None, None], defaults),
        ([Some(""), Some(""), Some("")], defaults),
        ([Some("   "), Some("\t"), Some("\n")], defaults),
        ([Some("0"), Some("0"), Some("0")], defaults),
        ([Some("-1"), Some("-8"), Some("-64")], defaults),
        ([Some("abc"), Some("1e3"), Some("0x10")], defaults),
        (
            [Some("18446744073709551616"); 3],
            defaults,
        ),
        (
            [Some(" 4096 "), Some("+16"), Some(" 1024 ")],
            (4096, 16, 1024),
        ),
    ];
    for (vals, want) in cases {
        set(*vals);
        assert_eq!(read(), *want, "inputs={vals:?}");
    }

    for (k, old) in restore {
        match old {
            Some(v) => std::env::set_var(&k, v),
            None => std::env::remove_var(&k),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 起動失敗の診断 (実バイナリ)
// ---------------------------------------------------------------------------

/// `--dir` も `DENNO_FLASH_DIR` も無い: 何を渡せばよいかを名指しで言う。
#[test]
fn missing_dir_names_the_three_sources() {
    let cwd = TempDir::new("cwd_missing_dir");
    // port 0 (ephemeral) を渡す: 既定 8098 だと、同じバイナリの並列テストが
    // 先に listen していて「dir の診断」より前に address in use で落ちる。
    let out = denno(cwd.path(), &[], &["serve-flash", "--port", "0"]);
    assert_clean_failure(&out, &["`dir` が決まらない", "--dir", "DENNO_FLASH_DIR"]);
    // 一時ファイルを残さない。
    assert_eq!(cwd.entries(), Vec::<String>::new(), "cwd にファイルが残った");
}

/// 存在しない dir。
#[test]
fn nonexistent_dir_is_reported_with_path() {
    let cwd = TempDir::new("cwd_missing_path");
    let missing = cwd.path().join("no-such-dir");
    let arg = missing.to_string_lossy().to_string();
    let out = denno(cwd.path(), &[], &["serve-flash", "--dir", &arg, "--port", "0"]);
    assert_clean_failure(&out, &["を読めない", "no-such-dir"]);
    // 失敗した起動はディレクトリを作らない / 残さない。
    assert_eq!(cwd.entries(), Vec::<String>::new(), "残骸: {:?}", cwd.entries());
}

/// dir はあるが .gguf が 1 つも無い: 中身は触らない (漏れゼロ)。
#[test]
fn dir_without_gguf_is_reported_and_left_untouched() {
    let d = TempDir::new("nogguf");
    d.write("notes.txt", "hello\n");
    d.write("model.bin", "not a gguf\n");
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--dir",
            &d.path().to_string_lossy(),
            "--port",
            "0",
        ],
    );
    assert_clean_failure(&out, &["に .gguf が無い"]);
    assert_eq!(
        d.entries(),
        vec!["model.bin".to_string(), "notes.txt".to_string()],
        "dir の中身が変わった"
    );
}

/// dir に .gguf の拡張子だけのファイル (中身は GGUF でない): 開く段で
/// 非ゼロ終了し、パニックしない。ここは失敗の種類を問わず「診断が出る」こと
/// だけを固定する (どの層で落ちるかは実装の詳細)。
#[test]
fn fake_gguf_file_fails_without_panic() {
    let d = TempDir::new("fakegguf");
    d.write("model-00001-of-00001.gguf", "GGUF not really\n");
    let out = denno(
        d.path(),
        &[],
        &["serve-flash", "--dir", &d.path().to_string_lossy(), "--port", "0"],
    );
    let err = stderr_of(&out);
    assert!(
        !err.contains("panicked at"),
        "パニックした\nstderr:\n{err}"
    );
    assert_ne!(out.status.code(), Some(0), "壊れた GGUF で 0 終了した\nstderr:\n{err}");
    assert!(
        err.contains("Error:"),
        "診断の行が無い\nstderr:\n{err}"
    );
}

/// dir に普通のファイルを渡した場合。
#[test]
fn dir_pointing_at_a_file_is_reported() {
    let d = TempDir::new("dirisfile");
    let f = d.write("a.txt", "hi\n");
    let out = denno(
        d.path(),
        &[],
        &["serve-flash", "--dir", &f.to_string_lossy(), "--port", "0"],
    );
    assert_clean_failure(&out, &["を読めない", "a.txt"]);
    assert_eq!(d.entries(), vec!["a.txt".to_string()]);
}

/// 読めない dir (パーミッション 000)。root で走っているときは意味が無いので飛ばす。
#[cfg(unix)]
#[test]
fn unreadable_dir_is_reported() {
    use std::os::unix::fs::PermissionsExt;
    let d = TempDir::new("unreadable");
    let sub = d.path().join("locked");
    std::fs::create_dir_all(&sub).expect("mkdir");
    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000)).expect("chmod");
    if std::fs::read_dir(&sub).is_ok() {
        // root などで読めてしまう環境。契約は「読めないときに診断が出る」なので
        // ここでは何も主張しない。
        eprintln!("skip: 0o000 の dir が読めてしまう (root?)");
        let _ = std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755));
        return;
    }
    let out = denno(
        d.path(),
        &[],
        &["serve-flash", "--dir", &sub.to_string_lossy(), "--port", "0"],
    );
    let _ = std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755));
    assert_clean_failure(&out, &["を読めない", "locked"]);
    assert_eq!(d.entries(), vec!["locked".to_string()]);
}

/// 解決できない / 割り当てできない --host は、モデルを読む前に落ちる。
#[test]
fn invalid_host_fails_before_model_load() {
    let d = TempDir::new("badhost");
    // dir は .gguf を持たない = もし bind より後に dir を読むなら
    // 「.gguf が無い」が先に出るはず。ここでは host の失敗だけが出ることを見る。
    let dir = d.path().to_string_lossy().to_string();
    // (host, stderr に出るはずの語)
    for (host, needle) in [
        ("192.0.2.1", "Cannot assign requested address"),
        ("bad host!", "を listen できない"),
    ] {
        let out = denno(
            d.path(),
            &[],
            &["serve-flash", "--dir", &dir, "--host", host, "--port", "0"],
        );
        assert_clean_failure(&out, &["を listen できない", host, needle]);
        let err = stderr_of(&out);
        assert!(
            !err.contains(".gguf が無い"),
            "--host={host} で dir の検査が先に走った (bind がモデル読み込みより後)\nstderr:\n{err}"
        );
    }
}

/// 使用中のポート (テストが ephemeral に押さえた 0 番) は、モデルを読む前に
/// 「listen できない」で落ちる。
#[test]
fn occupied_port_fails_fast_and_names_the_port() {
    let d = TempDir::new("occupied");
    let held = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let port = held.local_addr().expect("addr").port();
    let dir = d.path().to_string_lossy().to_string();
    let port_s = port.to_string();
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--dir",
            &dir,
            "--host",
            "127.0.0.1",
            "--port",
            &port_s,
        ],
    );
    assert_clean_failure(&out, &["を listen できない", &port_s, "Address already in use"]);
    // dir は空のまま (何も書かない)。
    assert_eq!(d.entries(), Vec::<String>::new(), "dir にファイルが残った");
    drop(held);
}

/// 同じポートを空ければ起動は先へ進む (= 失敗の原因がポートだけであること)。
/// モデルが無いので、次に出るのは dir の診断。
#[test]
fn same_port_succeeds_to_bind_then_reports_the_dir() {
    let d = TempDir::new("freeport");
    let held = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let port = held.local_addr().expect("addr").port();
    drop(held);
    let dir = d.path().to_string_lossy().to_string();
    let port_s = port.to_string();
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--dir",
            &dir,
            "--host",
            "127.0.0.1",
            "--port",
            &port_s,
        ],
    );
    assert_clean_failure(&out, &["に .gguf が無い"]);
    assert!(
        !stderr_of(&out).contains("を listen できない"),
        "空いているポートで bind が失敗した\nstderr:\n{}",
        stderr_of(&out)
    );
}

// ---------------------------------------------------------------------------
// 3. `DENNO_FLASH_STRICT_ENV` の真偽表 (実バイナリ)
// ---------------------------------------------------------------------------

/// 厳格モードは trim + 小文字化した `1` / `true` / `on` / `yes` だけ真。
/// 真のときは警告 1 件で起動を中止し、中止したことと直し方を言う。
#[test]
fn strict_env_truth_table_and_abort_message() {
    let d = TempDir::new("strict");
    let dir = d.path().to_string_lossy().to_string();
    // 警告を 1 件作る (typo の env 名)。
    let typo = ("DENNO_FLASH_MAX_TOKEN", "8");

    for (v, strict) in [
        ("1", true),
        ("true", true),
        (" TRUE ", true),
        ("on", true),
        ("yes", true),
        ("", false),
        ("   ", false),
        ("0", false),
        ("false", false),
        ("maybe", false),
    ] {
        let out = denno(
            d.path(),
            &[("DENNO_FLASH_STRICT_ENV", v), typo],
            &["serve-flash", "--dir", &dir, "--port", "0"],
        );
        let err = stderr_of(&out);
        if strict {
            assert_clean_failure(&out, &["--strict-env", "起動を中止した"]);
        } else {
            assert_clean_failure(&out, &["に .gguf が無い"]);
            assert!(
                !err.contains("起動を中止した"),
                "STRICT_ENV={v:?} で中止した\nstderr:\n{err}"
            );
        }
    }
}

/// `--strict-env` フラグも同じ経路 (env が空でも CLI で強制できる)。
#[test]
fn strict_env_flag_matches_the_env_form() {
    let d = TempDir::new("strictflag");
    let dir = d.path().to_string_lossy().to_string();
    let out = denno(
        d.path(),
        &[("DENNO_FLASH_MAX_TOKEN", "8")],
        &["serve-flash", "--dir", &dir, "--port", "0", "--strict-env"],
    );
    assert_clean_failure(&out, &["--strict-env", "起動を中止した"]);
}

/// `--print-config` は厳格モードでも止まらない (表示だけが仕事)。
#[test]
fn print_config_does_not_abort_under_strict_env() {
    let d = TempDir::new("strictprint");
    let out = denno(
        d.path(),
        &[("DENNO_FLASH_STRICT_ENV", "1"), ("DENNO_FLASH_MAX_TOKEN", "8")],
        &["serve-flash", "--print-config"],
    );
    let err = stderr_of(&out);
    assert_eq!(out.status.code(), Some(0), "stderr:\n{err}");
    assert!(
        !err.contains("起動を中止した"),
        "--print-config が中止した\nstderr:\n{err}"
    );
    let so = stdout_of(&out);
    assert!(so.contains("dir"), "解決結果が出ていない\nstdout:\n{so}");
}

/// 数値キーの env が範囲外 / 非数なら、`--print-config` でも非ゼロで止まり、
/// どの env が悪いかを言う (黙って既定に落ちない)。
#[test]
fn invalid_numeric_config_env_fails_with_the_env_name() {
    let d = TempDir::new("badnum");
    let cases: &[(&str, &str)] = &[
        ("DENNO_FLASH_PORT", "70000"),
        ("DENNO_FLASH_PORT", "-1"),
        ("DENNO_FLASH_PORT", "8098x"),
        ("DENNO_FLASH_MAX_CTX", "-5"),
        ("DENNO_FLASH_MAX_CTX", "18446744073709551616"),
        ("DENNO_FLASH_MAX_TOKENS", "abc"),
    ];
    for (k, v) in cases {
        let out = denno(d.path(), &[(k, v)], &["serve-flash", "--print-config"]);
        let err = stderr_of(&out);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{k}={v:?} が通った\nstderr:\n{err}\nstdout:\n{}",
            stdout_of(&out)
        );
        assert!(
            !err.contains("panicked at"),
            "{k}={v:?} でパニック\nstderr:\n{err}"
        );
        assert!(err.contains(k), "{k}={v:?} の名前が stderr に無い\nstderr:\n{err}");
    }
    assert_eq!(d.entries(), Vec::<String>::new(), "一時ファイルが残った");
}

// ---------------------------------------------------------------------------
// 4. 出力の安定性 (同じ入力なら同じ診断)
// ---------------------------------------------------------------------------

/// 空文字の env は「未設定」として扱う (警告 1 行 + 既定値)。ここだけは
/// 非ゼロ終了にしない、という規約も固定しておく。
#[test]
fn empty_config_env_warns_and_uses_the_default() {
    let d = TempDir::new("emptyenv");
    let out = denno(d.path(), &[("DENNO_FLASH_PORT", "")], &["serve-flash", "--print-config"]);
    let err = stderr_of(&out);
    assert_eq!(out.status.code(), Some(0), "stderr:\n{err}");
    assert!(
        err.contains("空値は未設定として扱う"),
        "空値の警告が無い\nstderr:\n{err}"
    );
    assert!(
        stdout_of(&out).contains("port = 8098"),
        "既定の port に戻っていない\nstdout:\n{}",
        stdout_of(&out)
    );
}

/// 同じ失敗を 2 回起こすと、stderr の最終行 (Error: ...) が完全一致する。
/// 診断に時刻・乱数・pid を混ぜていないことの確認。
#[test]
fn failure_diagnostics_are_reproducible() {
    let d = TempDir::new("repro");
    let dir = d.path().to_string_lossy().to_string();
    let run = || {
        let out = denno(d.path(), &[], &["serve-flash", "--dir", &dir, "--port", "0"]);
        assert_clean_failure(&out, &["に .gguf が無い"]);
        let err = stderr_of(&out);
        err.lines()
            .filter(|l| l.starts_with("Error:"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let a = run();
    let b = run();
    assert!(!a.is_empty(), "Error 行が無い");
    assert_eq!(a, b, "同じ失敗の診断が 2 回で変わった");
}

// ---------------------------------------------------------------------------
// 5. 起動ログの体裁 (bind の 1 行は成功時だけ)
// ---------------------------------------------------------------------------

/// 失敗した起動では「listening on」を出さない (出したら嘘になる)。
#[test]
fn no_listening_line_on_failure() {
    let d = TempDir::new("nolog");
    let out = denno(
        d.path(),
        &[],
        &["serve-flash", "--dir", &d.path().to_string_lossy(), "--port", "0"],
    );
    assert_clean_failure(&out, &["に .gguf が無い"]);
    assert!(
        !stderr_of(&out).contains("listening on"),
        "失敗したのに listening を出した\nstderr:\n{}",
        stderr_of(&out)
    );
}

/// stdout は空 (診断は stderr に集約)。パイプで読む側が空を待たない。
#[test]
fn diagnostics_go_to_stderr_not_stdout() {
    let d = TempDir::new("stdout");
    let out = denno(d.path(), &[], &["serve-flash", "--print-config"]);
    // --print-config だけは stdout に出す (仕様)。ここでは失敗経路を見る。
    let out2 = denno(d.path(), &[], &["serve-flash", "--port", "0"]);
    assert_clean_failure(&out2, &["`dir` が決まらない"]);
    assert!(
        stdout_of(&out2).is_empty(),
        "失敗の診断が stdout に出た\nstdout:\n{}",
        stdout_of(&out2)
    );
    // 成功経路の --print-config は stdout に出す。
    assert_eq!(out.status.code(), Some(0));
    assert!(!stdout_of(&out).is_empty(), "--print-config の出力が空");
}

/// 大きな --dir 文字列でも診断が壊れない (パスはそのまま引用される)。
#[test]
fn long_dir_argument_is_echoed_verbatim() {
    let d = TempDir::new("longpath");
    let long = d.path().join("x".repeat(200));
    let arg = long.to_string_lossy().to_string();
    let out = denno(d.path(), &[], &["serve-flash", "--dir", &arg, "--port", "0"]);
    assert_clean_failure(&out, &["を読めない", &"x".repeat(200)]);
}

/// 使っていない: 一時ファイルの書き出し補助が消えていないことの確認用
/// (テストが 1 本もファイルを作らないと `write` が dead code になる)。
#[test]
fn tempdir_helper_writes_and_cleans_up() {
    let d = TempDir::new("helper");
    let p = d.write("probe.txt", "x");
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&p)
        .expect("open probe");
    f.write_all(b"y").expect("append probe");
    assert_eq!(d.entries(), vec!["probe.txt".to_string()]);
}
