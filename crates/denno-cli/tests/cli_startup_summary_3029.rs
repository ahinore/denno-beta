//! task 3029: `denno serve-flash` 起動サマリの整形 / 待ち受けアドレス表示 /
//! 秘密値の非漏洩を固定する。
//!
//! 確かめること:
//!
//! 1. `--print-config` (テキストの起動サマリ) は
//!    ヘッダ 1 行 + `KEYS` 10 行の固定順で、値・出所が 1 行ずつ読める。
//!    値の中の改行 / 引用符 / タブで行数は増えない。
//! 2. 待ち受けアドレスの表示は**実際に bind できた** `SocketAddr` を使う
//!    (`--port 0` の実ポート、`localhost` の解決結果、IPv6 の角括弧)。
//!    取得できないときだけ要求値に落ちる。
//! 3. モデル名の制御文字はエスケープされ、`listening on ...` の 1 行が
//!    増殖しない (ログ行の偽造不可)。
//! 4. 秘密値はどこにも出ない: 秘密名の env は名前だけ、設定ファイルの
//!    秘密値は `<redacted>`、`--api-key=...` の clap エラーもフラグ名だけ。
//! 5. serve-flash に認証は無い = `--api-key` / `--api-keys` / JSON サマリは
//!    受け付けない (終了コード 2)。「キー本数の報告」という面自体が無いことを
//!    明示的に固定する。
//!
//! denno-cli は bin クレートなので crate 内部へは触れない。純関数は
//! `#[path]` で実ファイルを取り込み (既存の `serve_flash_startup_audit_2806.rs`
//! と同じ流儀)、プロセス全体の挙動は実バイナリ (`CARGO_BIN_EXE_denno`) で見る。
//!
//! GPU もネットワークも使わない (bind もしない)。8097 / 8098 は触らない。

#[path = "../src/serve_flash_bind.rs"]
// task 3186: 実ファイルには本番用の関数が全部入っている。この試験が使わない
// ぶんは dead_code になるので、取り込み側だけで黙らせる (実装は変えない)。
#[allow(dead_code)]
mod bind_display;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bind_display::{display_addr, escape_controls};

/// `KEYS` の順 (config.rs の `SPEC`)。サマリの並びはこの順で固定。
const KEYS: [&str; 10] = [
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

const HEADER: &str = "# denno serve-flash resolved config (cli > env > config > default)";

/// 秘密値の番人。どの出力にもこの文字列が出たら漏洩。
const SENTINEL: &str = "SENTINEL-3029-DO-NOT-PRINT";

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
        let path =
            std::env::temp_dir().join(format!("denno3029_{}_{}_{}", std::process::id(), n, tag));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write temp file");
        p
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

/// サマリ本文から `key` の行を 1 本だけ取る (無ければ panic)。
fn line_for<'a>(body: &'a str, key: &str) -> &'a str {
    let hits: Vec<&str> = body
        .lines()
        .filter(|l| l.starts_with(&format!("{key} = ")) || *l == format!("# {key} = <unset>"))
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "`{key}` の行が {} 本ある\nbody:\n{body}",
        hits.len()
    );
    hits[0]
}

// ---------------------------------------------------------------------------
// 1. テキストの起動サマリ (--print-config)
// ---------------------------------------------------------------------------

/// ヘッダ + 10 キーの固定順。各行は「キー = 値  # source: ...」か
/// 「# キー = <unset>」のどちらかで、余計な行を足さない。
#[test]
fn text_summary_is_complete_and_ordered() {
    let d = TempDir::new("summary");
    let out = denno(d.path(), &[], &["serve-flash", "--print-config"]);
    assert_eq!(out.status.code(), Some(0), "stderr:\n{}", stderr_of(&out));
    assert_eq!(stderr_of(&out), "", "成功時に stderr が空でない");
    let body = stdout_of(&out);
    assert!(body.ends_with('\n'), "末尾に改行が無い:\n{body}");

    let lines: Vec<&str> = body.lines().collect();
    assert_eq!(lines.len(), 11, "行数が 11 (ヘッダ + 10) でない:\n{body}");
    assert_eq!(lines[0], HEADER);

    for (i, key) in KEYS.iter().enumerate() {
        let line = lines[i + 1];
        let ok = line.starts_with(&format!("{key} = ")) || *line == format!("# {key} = <unset>");
        assert!(ok, "{i} 行目が `{key}` の行でない: {line:?}\nbody:\n{body}");
    }

    // 既定値はそのまま読める形で出る (引用符・整数)。
    assert_eq!(
        line_for(&body, "host"),
        "host = \"127.0.0.1\"  # source: default"
    );
    assert_eq!(line_for(&body, "port"), "port = 8098  # source: default");
    assert_eq!(
        line_for(&body, "name"),
        "name = \"qwen3.8-flash-next\"  # source: default"
    );
    assert_eq!(
        line_for(&body, "max_tokens"),
        "max_tokens = 512  # source: default"
    );
    // 既定の無いキーは「未設定」と明示する。
    assert_eq!(line_for(&body, "dir"), "# dir = <unset>");
    assert_eq!(line_for(&body, "kv_slots"), "# kv_slots = <unset>");
}

/// CLI で渡した host / port は、そのまま (丸めず・別名にせず) 出る。
/// `--port 0` は「OS 任せ」の意味なので 0 のまま出す (実ポートは listening 行)。
#[test]
fn cli_host_and_port_are_reported_verbatim() {
    let d = TempDir::new("hostport");
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--host",
            "127.0.0.1",
            "--port",
            "18098",
        ],
    );
    assert_eq!(out.status.code(), Some(0), "stderr:\n{}", stderr_of(&out));
    let body = stdout_of(&out);
    assert_eq!(
        line_for(&body, "host"),
        "host = \"127.0.0.1\"  # source: cli"
    );
    assert_eq!(line_for(&body, "port"), "port = 18098  # source: cli");
    assert_eq!(body.lines().count(), 11, "行数が増えた:\n{body}");

    let zero = denno(
        d.path(),
        &[],
        &["serve-flash", "--print-config", "--port", "0"],
    );
    assert_eq!(zero.status.code(), Some(0), "stderr:\n{}", stderr_of(&zero));
    let body0 = stdout_of(&zero);
    assert_eq!(line_for(&body0, "port"), "port = 0  # source: cli");

    // IPv6 のホストも文字列としてそのまま (角括弧は付けない。表示は listening 行)。
    let v6 = denno(
        d.path(),
        &[],
        &["serve-flash", "--print-config", "--host", "::1"],
    );
    assert_eq!(v6.status.code(), Some(0), "stderr:\n{}", stderr_of(&v6));
    assert_eq!(
        line_for(&stdout_of(&v6), "host"),
        "host = \"::1\"  # source: cli"
    );
}

/// 値の中の改行 / タブ / 引用符 / バックスラッシュで行数は変わらない
/// (1 キー = 1 行。サマリを読む側が行でパースできる)。
#[test]
fn values_with_control_chars_stay_on_one_line() {
    let d = TempDir::new("escape");
    let weird_name = "a\nb\tc\"d\\e";
    let weird_dir = "x\ny";
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--name",
            weird_name,
            "--dir",
            weird_dir,
        ],
    );
    assert_eq!(out.status.code(), Some(0), "stderr:\n{}", stderr_of(&out));
    let body = stdout_of(&out);
    assert_eq!(body.lines().count(), 11, "行数が増えた:\n{body}");
    assert_eq!(
        line_for(&body, "name"),
        "name = \"a\\nb\\tc\\\"d\\\\e\"  # source: cli"
    );
    assert_eq!(line_for(&body, "dir"), "dir = \"x\\ny\"  # source: cli");
    // 生の制御文字が本文に混ざっていない。
    assert!(!body.contains('\t'), "タブが生のまま出た:\n{body}");
}

/// 同じ入力なら stdout / stderr がバイト一致する (時刻・pid・乱数を混ぜない)。
#[test]
fn text_summary_is_byte_deterministic() {
    let d = TempDir::new("determinism");
    let args = ["serve-flash", "--print-config", "--port", "18099"];
    let a = denno(d.path(), &[], &args);
    let b = denno(d.path(), &[], &args);
    assert_eq!(a.status.code(), Some(0));
    assert_eq!(a.status.code(), b.status.code());
    assert_eq!(stdout_of(&a), stdout_of(&b), "stdout が 2 回で変わった");
    assert_eq!(stderr_of(&a), stderr_of(&b), "stderr が 2 回で変わった");
}

// ---------------------------------------------------------------------------
// 2. 待ち受けアドレスの表示 (純関数を実物で固定)
// ---------------------------------------------------------------------------

/// `--port 0` のときは要求値の `0` ではなく、bind 済みの実ポートを出す。
#[test]
fn display_addr_prefers_the_bound_port() {
    let local: SocketAddr = "127.0.0.1:54321".parse().expect("addr");
    assert_eq!(display_addr("127.0.0.1:0", Some(local)), "127.0.0.1:54321");
    // 要求値と実アドレスが同じなら同じ文字列。
    let same: SocketAddr = "127.0.0.1:8098".parse().expect("addr");
    assert_eq!(display_addr("127.0.0.1:8098", Some(same)), "127.0.0.1:8098");
}

/// `--host localhost` は名前解決の結果 (実アドレス) を出す。
/// 表示が `localhost:...` のままでも接続はできるが、実際に待っている
/// アドレスを出すほうが「どこに繋がるか」を取り違えない。
#[test]
fn display_addr_uses_the_resolved_host() {
    let local: SocketAddr = "127.0.0.1:8098".parse().expect("addr");
    assert_eq!(
        display_addr("localhost:8098", Some(local)),
        "127.0.0.1:8098"
    );
    let wildcard: SocketAddr = "0.0.0.0:8098".parse().expect("addr");
    assert_eq!(display_addr("0.0.0.0:8098", Some(wildcard)), "0.0.0.0:8098");
}

/// IPv6 は `SocketAddr` の `Display` が角括弧を付ける。付けないと
/// `http://::1:40000` になり URL として壊れる。
#[test]
fn display_addr_brackets_ipv6() {
    let local: SocketAddr = "[::1]:40000".parse().expect("addr");
    let shown = display_addr("[::1]:0", Some(local));
    assert_eq!(shown, "[::1]:40000");
    assert!(
        shown.starts_with('['),
        "IPv6 が角括弧で包まれていない: {shown}"
    );
    // 角括弧なしの曖昧な形は出さない。
    assert!(!shown.starts_with("::1:"), "角括弧の無い IPv6: {shown}");
}

/// local_addr が取れない (理論上) ときだけ要求値へ落ちる。空文字にもならない。
#[test]
fn display_addr_falls_back_to_the_request() {
    assert_eq!(display_addr("127.0.0.1:8098", None), "127.0.0.1:8098");
    assert_eq!(display_addr("[::1]:8098", None), "[::1]:8098");
    assert!(!display_addr("127.0.0.1:0", None).is_empty());
}

// ---------------------------------------------------------------------------
// 3. 起動サマリ 1 行の防衛 (モデル名の制御文字)
// ---------------------------------------------------------------------------

/// 改行 / 復帰 / タブは可視のエスケープへ。生の制御文字は残さない。
#[test]
fn escape_controls_keeps_the_summary_on_one_line() {
    assert_eq!(escape_controls("a\nb"), "a\\nb");
    assert_eq!(escape_controls("a\rb"), "a\\rb");
    assert_eq!(escape_controls("a\tb"), "a\\tb");
    assert_eq!(escape_controls("a\r\nb"), "a\\r\\nb");
    // その他の制御文字は \u{..}。
    assert_eq!(escape_controls("a\u{0}b"), "a\\u{0}b");
    assert_eq!(escape_controls("a\u{7}b"), "a\\u{7}b");
    // 偽造の材料 (改行 + それらしい行) が 1 行に潰れる。
    let forged = "x\n[flash] listening on http://0.0.0.0:1 model=evil";
    let escaped = escape_controls(forged);
    assert!(!escaped.contains('\n'), "改行が残った: {escaped:?}");
    assert_eq!(escaped.lines().count(), 1);
}

/// 制御文字以外 (非 ASCII / 引用符 / バックスラッシュ) は変えない。
/// エスケープの二重掛け (`\\n` が `\\\\n` になる) も無い。
#[test]
fn escape_controls_leaves_printable_text_alone() {
    for s in [
        "qwen3.8-flash-next",
        "qwen-日本語-モデル",
        "a\"b",
        "a\\nb", // 既にエスケープ済みの文字列はそのまま
        "a b",
        "",
    ] {
        assert_eq!(escape_controls(s), s, "input={s:?}");
    }
}

// ---------------------------------------------------------------------------
// 4. 秘密値の非漏洩
// ---------------------------------------------------------------------------

/// 秘密名の env は「読まれない」と名前だけで警告し、値は一切出さない。
#[test]
fn secret_env_values_never_appear() {
    let d = TempDir::new("envsecret");
    let names = [
        "DENNO_API_KEY",
        "DENNO_API_KEYS",
        "DENNO_AUTH_TOKEN",
        "DENNO_PASSWORD",
        "DENNO_SECRET",
        "DENNO_FLASH_API_KEY",
    ];
    let envs: Vec<(&str, &str)> = names.iter().map(|n| (*n, SENTINEL)).collect();
    let out = denno(d.path(), &envs, &["serve-flash", "--print-config"]);
    assert_eq!(out.status.code(), Some(0), "stderr:\n{}", stderr_of(&out));
    let body = stdout_of(&out);
    let err = stderr_of(&out);

    for text in [&body, &err] {
        assert!(!text.contains(SENTINEL), "秘密値が出力に出た:\n{text}");
        assert!(!text.contains("SENTINEL"), "秘密値の断片が出た:\n{text}");
    }
    // 黙って消えるのではなく、名前だけで 1 行ずつ報告する。
    for n in names {
        assert!(err.contains(n), "`{n}` の警告が無い\nstderr:\n{err}");
    }
    assert_eq!(
        err.lines()
            .filter(|l| l.contains("未知の `DENNO_*`"))
            .count(),
        names.len(),
        "警告の本数が名前の数と違う\nstderr:\n{err}"
    );
    // サマリ本体に認証関連のキーは 1 つも無い。
    assert_eq!(body.lines().count(), 11, "サマリの行数が増えた:\n{body}");
    for bad in ["api_key", "api-keys", "auth", "keys ="] {
        assert!(
            !body.to_ascii_lowercase().contains(bad),
            "サマリに {bad:?} が出た:\n{body}"
        );
    }
}

/// 設定ファイルの秘密値は、未知キーでも `<redacted>` で伏せる。
#[test]
fn secret_config_file_values_are_redacted() {
    let d = TempDir::new("filesecret");

    // 引用符付き: 未知キーとして弾くが、キー名だけを出す。
    let quoted = d.write("quoted.toml", &format!("api_key = \"{SENTINEL}\"\n"));
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            &quoted.to_string_lossy(),
            "--print-config",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "stderr:\n{}", stderr_of(&out));
    let err = stderr_of(&out);
    assert!(err.contains("未知のキー `api_key`"), "stderr:\n{err}");
    assert!(!err.contains(SENTINEL), "秘密値がエラーに出た:\n{err}");
    assert!(
        !err.contains("SENTINEL"),
        "秘密値の断片がエラーに出た:\n{err}"
    );
    assert!(!err.contains("panicked at"), "パニックした:\n{err}");

    // 裸の値 (未対応の書き方): 値は丸ごと伏せる。
    let bare = d.write("bare.toml", &format!("api_key = {SENTINEL}\n"));
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            &bare.to_string_lossy(),
            "--print-config",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "stderr:\n{}", stderr_of(&out));
    let err = stderr_of(&out);
    assert!(err.contains("<redacted>"), "値が伏されていない:\n{err}");
    assert!(!err.contains(SENTINEL), "秘密値がエラーに出た:\n{err}");

    // 正しい設定ファイルは値だけを出し、秘密は混ざらない。
    let good = d.write(
        "good.toml",
        &format!("host = \"127.0.0.1\"\nport = 18100\nmax_tokens = 64\n# {SENTINEL}\n"),
    );
    let out = denno(
        d.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            &good.to_string_lossy(),
            "--print-config",
        ],
    );
    assert_eq!(out.status.code(), Some(0), "stderr:\n{}", stderr_of(&out));
    let body = stdout_of(&out);
    // `# source: config <path>` の形 (出所はファイルパスまで出す)。
    assert!(
        line_for(&body, "port").starts_with("port = 18100  # source: config"),
        "port 行: {:?}",
        line_for(&body, "port")
    );
    assert!(
        line_for(&body, "max_tokens").starts_with("max_tokens = 64  # source: config"),
        "max_tokens 行: {:?}",
        line_for(&body, "max_tokens")
    );
    assert!(
        !body.contains("SENTINEL"),
        "コメントの秘密値がサマリに出た:\n{body}"
    );
}

// ---------------------------------------------------------------------------
// 5. serve-flash に認証は無い (キー本数の報告という面が無い)
// ---------------------------------------------------------------------------

/// `--help` に認証 / JSON の口が無い。`--print-config` はある。
#[test]
fn help_has_no_auth_or_json_flags() {
    let d = TempDir::new("help");
    let out = denno(d.path(), &[], &["serve-flash", "--help"]);
    assert_eq!(out.status.code(), Some(0), "stderr:\n{}", stderr_of(&out));
    let text = stdout_of(&out);
    assert!(
        text.contains("--print-config"),
        "help に --print-config が無い:\n{text}"
    );
    for absent in ["--api-key", "--api-keys", "--json", "auth"] {
        assert!(
            !text
                .to_ascii_lowercase()
                .contains(&absent.to_ascii_lowercase()),
            "help に {absent:?} がある (serve-flash に認証 / JSON サマリは無い):\n{text}"
        );
    }
}

/// `--api-key=...` / `--api-keys=...` は未知の引数として終了コード 2。
/// clap のエラーはフラグ名だけで、値はエコーしない。
#[test]
fn auth_flags_are_rejected_without_echoing_the_value() {
    let d = TempDir::new("authflag");
    for arg in [
        format!("--api-key={SENTINEL}"),
        format!("--api-keys={SENTINEL},{SENTINEL}"),
    ] {
        let flag = arg.split('=').next().expect("flag");
        let out = denno(d.path(), &[], &["serve-flash", &arg, "--print-config"]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{arg} が 2 で落ちない\nstderr:\n{}",
            stderr_of(&out)
        );
        let err = stderr_of(&out);
        assert!(err.contains(flag), "stderr に {flag:?} が無い:\n{err}");
        assert!(
            err.contains("unexpected argument"),
            "clap の未知引数エラーでない:\n{err}"
        );
        assert!(!err.contains(SENTINEL), "値がエラーにエコーされた:\n{err}");
        assert!(
            stdout_of(&out).is_empty(),
            "失敗時に stdout へ出た:\n{}",
            stdout_of(&out)
        );
    }
}

/// JSON の起動サマリは未対応。`--print-config --json` は終了コード 2。
#[test]
fn json_summary_is_not_supported() {
    let d = TempDir::new("json");
    let out = denno(d.path(), &[], &["serve-flash", "--print-config", "--json"]);
    assert_eq!(out.status.code(), Some(2), "stderr:\n{}", stderr_of(&out));
    let err = stderr_of(&out);
    assert!(
        err.contains("unexpected argument '--json'"),
        "stderr:\n{err}"
    );
    assert!(stdout_of(&out).is_empty(), "stdout:\n{}", stdout_of(&out));
}

/// 起動サマリはテキスト 1 系統だけ = 認証キーの本数を数えて出す行は無い。
/// `--print-config` の全文に "key" / "auth" の語が現れないことを固定する
/// (現れたら「本数報告」を足したことになるので、このテストを見直す)。
#[test]
fn no_auth_key_count_line_in_the_summary() {
    let d = TempDir::new("nokeycount");
    let out = denno(
        d.path(),
        &[("DENNO_API_KEYS", "a,b,c")],
        &["serve-flash", "--print-config"],
    );
    assert_eq!(out.status.code(), Some(0), "stderr:\n{}", stderr_of(&out));
    let body = stdout_of(&out).to_ascii_lowercase();
    assert!(!body.contains("key"), "サマリに key の語が出た:\n{body}");
    assert!(!body.contains("auth"), "サマリに auth の語が出た:\n{body}");
}
