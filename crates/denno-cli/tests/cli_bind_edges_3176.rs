//! task 3176: `denno serve-flash` の bind 境界の監査。
//!
//! 確かめること:
//!
//! 1. bind 用アドレスの組み立て: IPv6 リテラルは角括弧で包む。`--host ::1` は
//!    `ToSocketAddrs` のフォールバックで以前から bind できていたが、診断に出る
//!    文字列が `::1:8098` のままだった。IPv4 / ホスト名 / 既に角括弧付き /
//!    前後の空白も固定する。
//! 2. `--port 0` (ephemeral) は bind 後の実ポートを表示に使う。
//! 3. 使用中ポート (EADDRINUSE) は**モデルの読み込みより前**に 1 行で落ちる
//!    (P2806 の修正を維持していること)。IPv4 / IPv6 / wildcard の 3 通り。
//! 4. 不正な bind アドレスはパニックせず終了コード 1 で、`--host` の値を
//!    そのまま引用した診断を出す。ポートの範囲外は clap が終了コード 2 で弾く。
//! 5. IPv4 / IPv6 の loopback は bind に成功し、次の診断 (dir の .gguf) まで進む。
//! 6. SIGTERM / SIGINT は graceful に終わる: パニックせず、drain の 1 行を出して
//!    終了コード 0。drain 待ちの共通部品 (`denno_server::wait_for_idle`) の
//!    境界 (即 idle / 上限 0 / 途中で idle / 上限超過) も固定する。
//!
//! denno-cli は bin クレートなので crate 内部へは触れない。純関数は `#[path]` で
//! 実ファイルを取り込み (既存の `serve_flash_startup_audit_2806.rs` /
//! `cli_startup_summary_3029.rs` と同じ流儀)、プロセス全体の挙動は実バイナリ
//! (`CARGO_BIN_EXE_denno`) で見る。
//!
//! GPU も GPU ラボも使わない。ポートは 127.0.0.1 / ::1 の ephemeral (0 番) だけで、
//! 8097 / 8098 は触らない。数値経路 (decode / prefill) には触れない。

#[path = "../src/serve_flash_bind.rs"]
// task 3186: 実ファイルには本番用の関数が全部入っている。この試験が使わない
// ぶんは dead_code になるので、取り込み側だけで黙らせる (実装は変えない)。
#[allow(dead_code)]
mod bind_mod;

use std::io::Read;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bind_mod::{bind_addr, display_addr};

/// 起動がハングしたら失敗にする粗い上限 (ベンチマークではない)。
const HANG_GUARD: Duration = Duration::from_secs(30);

/// 詰まった子プロセスに signal を送ってから待つ上限。
const SIGNAL_GUARD: Duration = Duration::from_secs(20);

/// stderr パイプを詰まらせるための .gguf の本数。1 行が
/// `[flash] N 分割ファイル: ["...", ...]` で約 26 バイト/本なので、
/// 8000 本 = 約 200 KiB (Linux のパイプ既定 64 KiB の 3 倍)。
const STALL_FILES: usize = 8000;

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
            std::env::temp_dir().join(format!("denno3176_{}_{}_{}", std::process::id(), n, tag));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write temp file");
        p
    }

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

fn base_cmd(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args)
        .current_dir(cwd)
        .env_clear()
        .envs(clean_env(envs))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd
}

/// `denno` を `cwd` で起動して終わるまで待つ。ハングしたら殺して失敗にする。
fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut child = base_cmd(cwd, envs, args).spawn().expect("spawn denno");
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
    assert!(!err.contains("panicked at"), "パニックした\nstderr:\n{err}");
    for n in needles {
        assert!(err.contains(n), "stderr に {n:?} が無い\nstderr:\n{err}");
    }
    assert!(
        stdout_of(out).is_empty(),
        "失敗の診断が stdout に出た\nstdout:\n{}",
        stdout_of(out)
    );
}

/// この環境で IPv6 の loopback が使えるか (使えないなら v6 のテストは飛ばす)。
fn ipv6_loopback_available() -> bool {
    TcpListener::bind("[::1]:0").is_ok()
}

/// 127.0.0.1 / ::1 の ephemeral ポートを押さえた listener。
fn hold_loopback(v6: bool) -> TcpListener {
    if v6 {
        TcpListener::bind("[::1]:0").expect("bind [::1]:0")
    } else {
        TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0")
    }
}

fn port_of(l: &TcpListener) -> u16 {
    l.local_addr().expect("local_addr").port()
}

// ---------------------------------------------------------------------------
// 1. bind 用アドレスの組み立て (純関数を実物で固定)
// ---------------------------------------------------------------------------

/// IPv6 リテラルは角括弧で包む。付け忘れると `::1:8098` になり、
/// `TcpListener::bind` は通っても診断のアドレスが不正な文字列になる。
#[test]
fn bind_addr_wraps_ipv6_literals() {
    // (host, port, 期待する文字列)
    let cases: &[(&str, u16, &str)] = &[
        ("127.0.0.1", 8098, "127.0.0.1:8098"),
        ("0.0.0.0", 0, "0.0.0.0:0"),
        ("localhost", 8098, "localhost:8098"),
        // IPv6 リテラル (角括弧なし) は包む。
        ("::1", 8098, "[::1]:8098"),
        ("::", 0, "[::]:0"),
        ("fe80::1", 443, "[fe80::1]:443"),
        ("2001:db8::1", 65535, "[2001:db8::1]:65535"),
        // 既に角括弧付きなら二重にしない。
        ("[::1]", 8098, "[::1]:8098"),
        ("[::]", 0, "[::]:0"),
        // 前後の空白は落とす (env / 設定ファイルの写し間違いを「解決できない
        // ホスト」にしない)。
        (" 127.0.0.1 ", 8098, "127.0.0.1:8098"),
        ("\t::1\n", 8098, "[::1]:8098"),
        // 解釈できない値はそのまま (run() が `... を listen できない` で返す)。
        ("", 8098, ":8098"),
        ("   ", 8098, ":8098"),
        ("bad host!", 8098, "bad host!:8098"),
        // ポート込みの値を host に渡した場合は二重になる (黙って直さない)。
        ("127.0.0.1:9000", 8098, "127.0.0.1:9000:8098"),
        // zone id は Ipv6Addr として読めない = 角括弧を付けない (未対応のまま)。
        ("fe80::1%eth0", 8098, "fe80::1%eth0:8098"),
    ];
    for &(host, port, want) in cases {
        assert_eq!(bind_addr(host, port), want, "host={host:?} port={port}");
    }
}

/// 組み立てた文字列は実際に bind できる (IPv4 / wildcard / ホスト名 / IPv6)。
/// ポート 0 は OS 任せなので、bind 後は 0 以外の実ポートになる。
#[test]
fn bind_addr_output_is_bindable() {
    for host in ["127.0.0.1", "0.0.0.0", "localhost"] {
        let addr = bind_addr(host, 0);
        let l = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("bind {addr:?} に失敗: {e}"));
        let local = l.local_addr().expect("local_addr");
        assert_ne!(local.port(), 0, "{addr:?} の実ポートが 0 のまま");
        drop(l);
    }
    if ipv6_loopback_available() {
        for host in ["::1", "[::1]"] {
            let addr = bind_addr(host, 0);
            let l =
                TcpListener::bind(&addr).unwrap_or_else(|e| panic!("bind {addr:?} に失敗: {e}"));
            let local = l.local_addr().expect("local_addr");
            assert_ne!(local.port(), 0, "{addr:?} の実ポートが 0 のまま");
            assert!(local.is_ipv6(), "{addr:?} が IPv6 でない: {local}");
            drop(l);
        }
    } else {
        eprintln!("skip: ::1 を bind できない環境");
    }
}

/// `--port 0` の表示は要求値の `0` ではなく、bind 済みの実ポート。
/// IPv6 は角括弧付き (`http://[::1]:PORT`) でないと URL として壊れる。
#[test]
fn ephemeral_port_is_reported_after_bind() {
    let l = hold_loopback(false);
    let local = l.local_addr().expect("local_addr");
    let shown = display_addr(&bind_addr("127.0.0.1", 0), Some(local));
    assert_eq!(shown, format!("127.0.0.1:{}", local.port()));
    assert!(!shown.ends_with(":0"), "要求値の 0 を出した: {shown}");
    drop(l);

    if ipv6_loopback_available() {
        let l = hold_loopback(true);
        let local = l.local_addr().expect("local_addr");
        let shown = display_addr(&bind_addr("::1", 0), Some(local));
        assert_eq!(shown, format!("[::1]:{}", local.port()));
        assert!(shown.starts_with("[::1]:"), "IPv6 が角括弧でない: {shown}");
        drop(l);
    } else {
        eprintln!("skip: ::1 を bind できない環境");
    }
}

// ---------------------------------------------------------------------------
// 2. 使用中ポート (EADDRINUSE) はモデル読み込みより前に落ちる
// ---------------------------------------------------------------------------

/// 押さえたポートを serve-flash に渡す。dir は空 (.gguf が無い) なので、
/// bind さえ通れば次に出るのは dir の診断。bind が先ならポートの診断だけが出る。
fn occupied_port_run(d: &Path, host: &str, port: u16) -> Output {
    let dir = d.to_string_lossy().to_string();
    let port_s = port.to_string();
    let started = Instant::now();
    let out = denno(
        d,
        &[],
        &[
            "serve-flash",
            "--dir",
            &dir,
            "--host",
            host,
            "--port",
            &port_s,
        ],
    );
    // モデル (27B 級) を読み始めていれば秒単位かかる。bind の失敗は即時。
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "--host {host} --port {port_s} の失敗に {:?} かかった (モデルを読み始めた疑い)",
        started.elapsed()
    );
    let err = stderr_of(&out);
    // P2806: bind はモデルの読み込みより前。dir の .gguf 検査は bind の後。
    assert!(
        !err.contains(".gguf が無い"),
        "--host {host} --port {port_s} で dir の検査が先に走った (bind が後)\nstderr:\n{err}"
    );
    assert!(
        !err.contains("load ok"),
        "--host {host} --port {port_s} でモデルを読み始めた\nstderr:\n{err}"
    );
    out
}

/// IPv4 loopback の使用中ポート: 原因 (アドレス + ポート + OS の文言) を 1 行で出す。
#[test]
fn occupied_ipv4_port_fails_fast_before_model_load() {
    let d = TempDir::new("busy4");
    let held = hold_loopback(false);
    let port = port_of(&held);
    let out = occupied_port_run(d.path(), "127.0.0.1", port);
    let port_s = port.to_string();
    assert_clean_failure(
        &out,
        &["を listen できない", &port_s, "Address already in use"],
    );
    // 診断は 1 本 (Error: 行が増殖しない)。
    assert_eq!(
        stderr_of(&out)
            .lines()
            .filter(|l| l.starts_with("Error:"))
            .count(),
        1,
        "Error 行が 1 本でない\nstderr:\n{}",
        stderr_of(&out)
    );
    assert_eq!(d.entries(), Vec::<String>::new(), "dir にファイルが残った");
    drop(held);
}

/// IPv6 loopback の使用中ポート。EADDRINUSE が 1 行で出ることと、診断に出る
/// アドレスが `[::1]:PORT` (正しいリテラル) であることを固定する。
/// 角括弧なしの `::1:PORT` でも `ToSocketAddrs` のフォールバックで bind は
/// 通るが、その形はアドレスとしても URL としても不正なので出さない。
#[test]
fn occupied_ipv6_port_fails_with_address_already_in_use() {
    if !ipv6_loopback_available() {
        eprintln!("skip: ::1 を bind できない環境");
        return;
    }
    let d = TempDir::new("busy6");
    let held = hold_loopback(true);
    let port = port_of(&held);
    let out = occupied_port_run(d.path(), "::1", port);
    let port_s = port.to_string();
    assert_clean_failure(
        &out,
        &[
            "を listen できない",
            &format!("[::1]:{port_s}"),
            "Address already in use",
        ],
    );
    // 角括弧なしの `::1:PORT` を診断に出さない (解決できない形を案内しない)。
    assert!(
        !stderr_of(&out).contains(&format!("::1:{port_s} ")),
        "角括弧の無い IPv6 アドレスを出した\nstderr:\n{}",
        stderr_of(&out)
    );
    drop(held);
}

/// wildcard (0.0.0.0) は loopback で押さえたポートとも衝突する。
#[test]
fn wildcard_bind_conflicts_with_a_loopback_listener() {
    let d = TempDir::new("busywild");
    let held = hold_loopback(false);
    let port = port_of(&held);
    let out = occupied_port_run(d.path(), "0.0.0.0", port);
    let port_s = port.to_string();
    assert_clean_failure(
        &out,
        &[
            "を listen できない",
            &format!("0.0.0.0:{port_s}"),
            "Address already in use",
        ],
    );
    drop(held);
}

// ---------------------------------------------------------------------------
// 3. 不正な bind アドレス / ポート範囲
// ---------------------------------------------------------------------------

/// 解釈できない / 割り当てできない --host は、dir の検査より前に落ちる。
/// 診断は組み立て後のアドレスをそのまま引用する (何を直せばよいか分かる)。
#[test]
fn invalid_hosts_fail_cleanly_before_the_dir_check() {
    let d = TempDir::new("badhosts");
    let dir = d.path().to_string_lossy().to_string();
    // (host, stderr に出るはずのアドレス, 追加で探す語)
    let cases: &[(&str, &str, Option<&str>)] = &[
        (
            "192.0.2.1",
            "192.0.2.1:0",
            Some("Cannot assign requested address"),
        ),
        ("bad host!", "bad host!:0", None),
        ("127.0.0.1:9999", "127.0.0.1:9999:0", None),
        ("[::1", "[::1:0", None),
        ("::1]", "::1]:0", None),
        ("256.0.0.1", "256.0.0.1:0", None),
        ("", ":0", None),
        ("   ", ":0", None),
    ];
    for &(host, want_addr, extra) in cases {
        let out = denno(
            d.path(),
            &[],
            &["serve-flash", "--dir", &dir, "--host", host, "--port", "0"],
        );
        let mut needles: Vec<&str> = vec!["を listen できない", want_addr];
        if let Some(x) = extra {
            needles.push(x);
        }
        assert_clean_failure(&out, &needles);
        assert!(
            !stderr_of(&out).contains(".gguf が無い"),
            "--host={host:?} で dir の検査が先に走った\nstderr:\n{}",
            stderr_of(&out)
        );
    }
    assert_eq!(d.entries(), Vec::<String>::new(), "一時ファイルが残った");
}

/// ポートの範囲外 / 非数は clap が終了コード 2 で弾く (bind まで行かない)。
#[test]
fn out_of_range_port_is_rejected_by_the_parser() {
    let d = TempDir::new("badport");
    let dir = d.path().to_string_lossy().to_string();
    for port in ["65536", "abc", "0x10"] {
        let out = denno(
            d.path(),
            &[],
            &["serve-flash", "--dir", &dir, "--port", port],
        );
        let err = stderr_of(&out);
        assert_eq!(
            out.status.code(),
            Some(2),
            "--port {port} が clap に弾かれない\nstderr:\n{err}"
        );
        assert!(
            err.contains("port") || err.contains("PORT"),
            "--port {port} の診断にフラグ名が無い\nstderr:\n{err}"
        );
        assert!(!err.contains("panicked at"), "パニックした\nstderr:\n{err}");
        assert!(
            !err.contains("を listen できない"),
            "--port {port} で bind まで進んだ\nstderr:\n{err}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. loopback の bind 成功 (次の診断まで進む)
// ---------------------------------------------------------------------------

/// 空いている loopback なら bind は通り、次の診断 (dir に .gguf が無い) が出る。
#[test]
fn loopback_bind_succeeds_and_reaches_the_dir_check() {
    let d = TempDir::new("loopok");
    let dir = d.path().to_string_lossy().to_string();
    let mut hosts = vec!["127.0.0.1"];
    if ipv6_loopback_available() {
        hosts.push("::1");
    } else {
        eprintln!("skip: ::1 を bind できない環境");
    }
    for host in hosts {
        let out = denno(
            d.path(),
            &[],
            &["serve-flash", "--dir", &dir, "--host", host, "--port", "0"],
        );
        let err = stderr_of(&out);
        assert_clean_failure(&out, &["に .gguf が無い"]);
        assert!(
            !err.contains("を listen できない"),
            "--host {host} で空いているポートの bind が失敗した\nstderr:\n{err}"
        );
        // 失敗した起動は listening 行を出さない。
        assert!(
            !err.contains("listening on"),
            "--host {host} が失敗したのに listening を出した\nstderr:\n{err}"
        );
    }
    assert_eq!(d.entries(), Vec::<String>::new(), "一時ファイルが残った");
}

// ---------------------------------------------------------------------------
// 5. graceful な signal 終了 (SIGTERM / SIGINT)
// ---------------------------------------------------------------------------

/// stderr パイプが詰まって止まっている子プロセスを 1 つ作る。
///
/// `--dir` に大量の .gguf を置くと、bind の後・モデル読み込みの前にある
/// `[flash] N 分割ファイル: [...]` の 1 行がパイプのバッファ (Linux の既定
/// 64 KiB) を超え、子は eprintln でブロックする。ここは SIGTERM ハンドラ
/// (run() の先頭で仕掛ける) より後の地点なので、signal が graceful 経路に入る。
///
/// パイプが詰まらない環境 (バッファが 200 KiB 以上) では子が先に終わる。
/// そのときは `None` を返してテストを飛ばす (環境依存の失敗にしない)。
fn spawn_blocked_in_startup(d: &Path) -> Option<(TempDir, Child)> {
    let many = TempDir::new("manygguf");
    for i in 0..STALL_FILES {
        many.write(&format!("m-{i:05}-of-{STALL_FILES:05}.gguf"), "");
    }
    let dir = many.path().to_string_lossy().to_string();
    let mut child = base_cmd(d, &[], &["serve-flash", "--dir", &dir, "--port", "0"])
        .spawn()
        .expect("spawn denno");
    // 起動 (env 診断 + bind + handler 設置 + parts 一覧の整形) を待つ。
    // 固定 sleep では負荷の高いホストで「まだ handler 設置前」「もう一覧を
    // 書き終えて open_split へ進んだ」のどちらにも転ぶ (exit 1 で flaky)。
    // Linux では子が stderr (fd 2) への write でブロックしたことを /proc で
    // 観測してから返す — これが「handler 設置済み + 起動が詰まった」の
    // 明示的な同期点になる。
    if !wait_until_stderr_blocked(&mut child, HANG_GUARD) {
        if child.try_wait().expect("try_wait").is_some() {
            let out = child.wait_with_output().expect("collect");
            eprintln!(
                "skip: stderr パイプが詰まらずに終わった (rc={:?})\nstderr 末尾:\n{}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
                    .lines()
                    .rev()
                    .take(3)
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            return None;
        }
        let _ = child.kill();
        let _ = child.wait();
        panic!("起動が {:?} 以内に stderr で詰まらなかった", HANG_GUARD);
    }
    // 詰まった状態を保ったまま返す (呼び側が signal を送ってから読み始める)。
    // TempDir も一緒に返す: 子がブロックしている間に dir を消すと、signal の
    // あとで子が「開けない」で早く終わり、drain の exit(0) と競合する。
    Some((many, child))
}

/// 子が stderr (fd 2) への write でブロックするまで待つ。
///
/// Linux の `/proc/<pid>/syscall` はブロック中の syscall 番号と第 1 引数
/// (fd) を出す。write (1) + fd 2 なら「起動ログの巨大な 1 行でパイプが
/// 詰まった」状態で、SIGTERM/SIGINT ハンドラは既に設置済み。
/// それ以外の OS は従来どおり固定 sleep にフォールバックする。
#[cfg(target_os = "linux")]
fn wait_until_stderr_blocked(child: &mut Child, timeout: Duration) -> bool {
    let path = format!("/proc/{}/syscall", child.id());
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(s) = std::fs::read_to_string(&path) {
            let mut it = s.split_whitespace();
            let nr = it.next().unwrap_or("");
            let fd = it.next().unwrap_or("");
            if nr == "1" && fd == "0x2" {
                return true;
            }
        }
        if child.try_wait().map(|s| s.is_some()).unwrap_or(true) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    false
}

#[cfg(all(unix, not(target_os = "linux")))]
fn wait_until_stderr_blocked(child: &mut Child, timeout: Duration) -> bool {
    std::thread::sleep(Duration::from_millis(500).min(timeout));
    child.try_wait().map(|s| s.is_none()).unwrap_or(false)
}

/// signal を送り、stderr を読み切って終了コードを返す。上限を超えたら殺す。
fn signal_and_collect(mut child: Child, sig: i32) -> (Option<i32>, String, bool) {
    let pid = child.id() as libc::pid_t;
    // SAFETY: 自分が spawn した子の pid にだけ送る。
    let rc = unsafe { libc::kill(pid, sig) };
    assert_eq!(rc, 0, "kill({pid}, {sig}) が失敗した (子は既に居ない?)");
    // ここから読み始める = 詰まっていた eprintln が進む。
    let mut err = child.stderr.take().expect("stderr を取れない");
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err.read_to_end(&mut buf);
        buf
    });
    let started = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(s) => break s,
            None if started.elapsed() > SIGNAL_GUARD => {
                let _ = child.kill();
                timed_out = true;
                break child.wait().expect("wait");
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    let stderr = String::from_utf8_lossy(&reader.join().expect("reader")).to_string();
    (status.code(), stderr, timed_out)
}

/// graceful 終了の共通契約: パニックせず、drain の 1 行を出し、終了コード 0。
fn assert_graceful(code: Option<i32>, err: &str, timed_out: bool, sig_name: &str) {
    assert!(
        !timed_out,
        "{sig_name} で {:?} 以内に終わらない",
        SIGNAL_GUARD
    );
    assert!(
        !err.contains("panicked at"),
        "{sig_name} でパニックした\nstderr:\n{err}"
    );
    assert!(
        err.contains(&format!("[flash] {sig_name}: drain 開始")),
        "{sig_name} の drain 行が無い (ハンドラが仕掛かっていない)\nstderr:\n{err}"
    );
    assert!(
        err.contains("新規 POST は 503"),
        "{sig_name} の drain 行に契約 (新規 POST は 503) が無い\nstderr:\n{err}"
    );
    assert_eq!(
        code,
        Some(0),
        "{sig_name} の終了コードが 0 でない (drain してから終わる)\nstderr 末尾:\n{}",
        err.lines().rev().take(5).collect::<Vec<_>>().join("\n")
    );
}

#[cfg(unix)]
#[test]
fn sigterm_during_startup_drains_and_exits_zero() {
    let d = TempDir::new("sigterm");
    let Some((_many, child)) = spawn_blocked_in_startup(d.path()) else {
        return;
    };
    let (code, err, timed_out) = signal_and_collect(child, libc::SIGTERM);
    assert_graceful(code, &err, timed_out, "SIGTERM");
    // モデルは読んでいない (load ok は出ない)。
    assert!(
        !err.contains("[flash] load ok"),
        "モデルを読んでから止まった\nstderr:\n{err}"
    );
}

#[cfg(unix)]
#[test]
fn sigint_during_startup_drains_and_exits_zero() {
    let d = TempDir::new("sigint");
    let Some((_many, child)) = spawn_blocked_in_startup(d.path()) else {
        return;
    };
    let (code, err, timed_out) = signal_and_collect(child, libc::SIGINT);
    assert_graceful(code, &err, timed_out, "SIGINT");
}

/// SIGTERM ハンドラが使う drain 待ちの共通部品 (`denno_server::wait_for_idle`) の
/// 境界。即 idle / 上限 0 で busy / 途中で idle / 上限超過 の 4 通り。
#[test]
fn drain_helper_waits_bounded() {
    use std::sync::atomic::{AtomicUsize, Ordering as AOrd};
    use std::sync::Arc;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("tokio runtime");
    let poll = Duration::from_millis(denno_server::DRAIN_POLL_MS);

    // 1. 即 idle なら待たない。
    let t = Instant::now();
    assert!(rt.block_on(denno_server::wait_for_idle(
        || true,
        Duration::from_secs(5),
        poll
    )));
    assert!(
        t.elapsed() < poll,
        "即 idle なのに {:?} 待った",
        t.elapsed()
    );

    // 2. 上限 0 + busy は待たずに打ち切る (境界: 0 は「待たない」)。
    let t = Instant::now();
    assert!(!rt.block_on(denno_server::wait_for_idle(|| false, Duration::ZERO, poll)));
    assert!(t.elapsed() < poll, "上限 0 なのに {:?} 待った", t.elapsed());

    // 3. 途中で idle になったら true。
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let t = Instant::now();
    let ok = rt.block_on(denno_server::wait_for_idle(
        move || c.fetch_add(1, AOrd::SeqCst) >= 2,
        Duration::from_secs(5),
        poll,
    ));
    assert!(ok, "2 回目で idle になったのに false");
    assert!(
        t.elapsed() < Duration::from_secs(5),
        "idle になっているのに上限まで待った"
    );

    // 4. idle にならなければ false (上限で打ち切る)。
    let t = Instant::now();
    let ok = rt.block_on(denno_server::wait_for_idle(
        || false,
        Duration::from_millis(120),
        poll,
    ));
    let dt = t.elapsed();
    assert!(!ok, "busy のままなのに true");
    assert!(
        dt >= Duration::from_millis(120),
        "上限より早く打ち切った: {dt:?}"
    );
    assert!(dt < Duration::from_secs(5), "上限を大きく超えた: {dt:?}");
}
