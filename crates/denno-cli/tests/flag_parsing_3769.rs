//! task 3769: `serve` / `serve-flash` のフラグと `DENNO_*` の起動時解釈。
//!
//! 見ていること:
//!
//! 1. **不正な値は必ず非 0 で止まる**。空・数値でない・負・範囲外・未知の
//!    フラグを各フラグに与え、stderr がそのフラグ名 (`--max-ctx` など) を
//!    名指しすること、パニック (終了 101 / `panicked at`) が無いこと、
//!    既定値へ黙って落ちて終了 0 にならないことを固定する。
//! 2. **`--help` / `docs/QUICK_REFERENCE.md` の既定値が実効値と一致する**。
//!    `serve-flash` は `--print-config` の `# source: default` 行 (解決器が
//!    実際に使う値) と突き合わせ、`serve` は clap の `[default: ...]` を
//!    ドキュメント表と突き合わせる。
//! 3. **同じものを制御するフラグと `DENNO_*`** の対応を `docs/ENV_GATES.md`
//!    と `--help` の両方で確認する。不正な env は env 名を名指しして非 0。
//!
//! モデルは読まない (停止点は引数 / 設定の解析まで)。GPU・ネットワークは
//! 使わない。`serve` の有効値ケースは未キャッシュ repo で「not cached」まで
//! 進むことを確認する (フラグ解析を通った証拠)。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// 補助
// ---------------------------------------------------------------------------

/// テストごとの一時ディレクトリ (Drop で消す。リポジトリも /tmp も汚さない)。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno3769_{}_{}_{}",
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

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// 親の `DENNO_*` を落として `denno` を起動する。`HOME` は存在しないパスに
/// 固定する (キャッシュを読ませない)。
fn denno(args: &[String], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", "/nonexistent-denno3769-home");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn args(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// 失敗の共通契約: 非 0 (clap は 2、実行時は 1)、パニック無し、フラグ名が出る。
fn assert_rejected(out: &Output, flag: &str, ctx: &str) {
    let err = stderr_of(out);
    assert!(
        !err.contains("panicked at") && out.status.code() != Some(101),
        "{ctx}: パニックした\nstderr:\n{err}"
    );
    assert_ne!(
        out.status.code(),
        Some(0),
        "{ctx}: 不正な値なのに終了 0 (既定へ黙って落ちた)\nstdout:\n{}\nstderr:\n{err}",
        stdout_of(out)
    );
    assert!(
        err.contains(flag),
        "{ctx}: stderr にフラグ名 {flag:?} が無い\nstderr:\n{err}"
    );
}

/// `serve` の有効値: フラグ解析を通り、モデルが見つからない所まで進む。
fn assert_parsed_through(out: &Output, ctx: &str) {
    let err = stderr_of(out);
    assert!(
        !err.contains("panicked at") && out.status.code() != Some(101),
        "{ctx}: パニックした\nstderr:\n{err}"
    );
    assert!(
        err.contains("not cached"),
        "{ctx}: 有効値なのに解析で止まった\nstderr:\n{err}"
    );
    assert!(
        !err.contains("invalid value") && !err.contains("unexpected argument"),
        "{ctx}: 有効値が clap に拒否された\nstderr:\n{err}"
    );
}

fn assert_ok(out: &Output, ctx: &str) {
    let err = stderr_of(out);
    assert!(
        out.status.success(),
        "{ctx}: 終了コード {:?}\nstdout:\n{}\nstderr:\n{err}",
        out.status.code(),
        stdout_of(out)
    );
    assert!(!err.contains("panicked at"), "{ctx}: パニック\n{err}");
}

// ---------------------------------------------------------------------------
// `--help` の解析
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct HelpOpt {
    desc: String,
    default: Option<String>,
}

fn help_of(sub: &str) -> String {
    let out = denno(&args(&[sub, "--help"]), &[]);
    assert_ok(&out, &format!("denno {sub} --help"));
    stdout_of(&out)
}

/// Options 節をフラグごとのブロックに分ける (clap の折り返しに依存しない)。
fn parse_help(out: &str) -> BTreeMap<String, HelpOpt> {
    let lines: Vec<&str> = out.lines().collect();
    let start = lines
        .iter()
        .position(|l| l.trim() == "Options:")
        .unwrap_or_else(|| panic!("Options: 節が無い\n{out}"));
    let body = &lines[start + 1..];

    let is_start = |l: &str| {
        let t = l.trim_start();
        t.starts_with("--") || t.starts_with("-h,") || t.starts_with("-V,")
    };

    let mut blocks: Vec<Vec<&str>> = Vec::new();
    for l in body {
        if is_start(l) {
            blocks.push(vec![l]);
        } else if let Some(last) = blocks.last_mut() {
            last.push(l);
        }
    }

    let mut map = BTreeMap::new();
    for block in blocks {
        let full = block
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let Some(pos) = full.find("--") else { continue };
        let after = &full[pos + 2..];
        let name: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        if name.is_empty() {
            continue;
        }
        let mut rest = &after[name.len()..];
        loop {
            rest = rest.trim_start();
            if rest.starts_with('<') {
                match rest.find('>') {
                    Some(e) => rest = &rest[e + 1..],
                    None => break,
                }
            } else {
                break;
            }
        }
        let desc = rest.trim().to_string();
        let default = extract_default_bracket(&desc);
        map.insert(name, HelpOpt { desc, default });
    }
    assert!(
        map.len() >= 5,
        "フラグを 5 個以上取り出せない ({})\n{out}",
        map.len()
    );
    map
}

fn extract_default_bracket(desc: &str) -> Option<String> {
    let p = desc.find("[default: ")?;
    let rest = &desc[p + "[default: ".len()..];
    let end = rest.find(']')?;
    Some(rest[..end].trim().to_string())
}

/// 日本語の説明文から「既定 <値>」を抜く (`既定 8098。` → `8098`)。
/// 値は英数字 / `.` / `-` / `_` だけで、句読点で終わる。
fn prose_default(desc: &str) -> Option<String> {
    let p = desc.find("既定 ")?;
    let rest = &desc[p + "既定 ".len()..];
    let tok: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':'))
        .collect();
    if tok.is_empty() {
        None
    } else {
        Some(tok)
    }
}

// ---------------------------------------------------------------------------
// ドキュメントの解析
// ---------------------------------------------------------------------------

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

fn read_doc(name: &str) -> String {
    let p = repo_root().join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// `docs/QUICK_REFERENCE.md` の Server flags 表から (sub, flag) -> 既定値。
fn quick_reference_defaults() -> BTreeMap<(String, String), String> {
    let text = read_doc("docs/QUICK_REFERENCE.md");
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if !line.starts_with('|') {
            continue;
        }
        let cells: Vec<String> = line
            .trim_matches('|')
            .split('|')
            .map(|c| c.trim().replace('`', ""))
            .collect();
        if cells.len() < 4 {
            continue;
        }
        let sub = cells[0].trim();
        if sub != "serve" && sub != "serve-flash" {
            continue;
        }
        let flags: Vec<String> = cells[1]
            .split(" / ")
            .filter_map(|seg| {
                let p = seg.find("--")?;
                let name: String = seg[p + 2..]
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
                    .collect();
                (!name.is_empty()).then_some(name)
            })
            .collect();
        let defaults: Vec<String> = cells[2]
            .split(" / ")
            // `256 (accepted, unused)` のような注記は既定値ではない。
            .map(|s| s.split(" (").next().unwrap_or(s).trim().to_string())
            .collect();
        if flags.len() == defaults.len() {
            for (f, d) in flags.into_iter().zip(defaults) {
                out.insert((sub.to_string(), f), d);
            }
        }
    }
    assert!(
        out.len() >= 15,
        "QUICK_REFERENCE のフラグ表を解析できない ({})",
        out.len()
    );
    out
}

// ---------------------------------------------------------------------------
// 1. serve-flash: 不正値はフラグ名を名指しして非 0
// ---------------------------------------------------------------------------

#[test]
fn serve_flash_bad_values_are_rejected_naming_the_flag() {
    let td = TempDir::new("sf_bad");
    let dir = td.path().to_string_lossy().to_string();
    let missing = td.path().join("no-such-dir");
    let missing = missing.to_string_lossy().to_string();
    let missing_cfg = td.path().join("no-such.toml");
    let missing_cfg = missing_cfg.to_string_lossy().to_string();

    // (引数, エラーに出るべきフラグ)
    let cases: Vec<(Vec<String>, &str)> = vec![
        // 空値 (PathBuf は clap が、String はこちらの検査が弾く)
        (args(&["serve-flash", "--dir", "", "--print-config"]), "--dir"),
        // 空の host は bind 段で失敗し、そのメッセージが --host を名指しする
        // (既存の cli_bind_edges_3176 と同じ契約)。
        (args(&["serve-flash", "--dir", &dir, "--host", "", "--port", "0"]), "--host"),
        (args(&["serve-flash", "--port", "", "--print-config"]), "--port"),
        (args(&["serve-flash", "--max-ctx", "", "--print-config"]), "--max-ctx"),
        (args(&["serve-flash", "--name", "", "--print-config"]), "--name"),
        (args(&["serve-flash", "--max-tokens", "", "--print-config"]), "--max-tokens"),
        (args(&["serve-flash", "--mtp-path", "", "--print-config"]), "--mtp-path"),
        (args(&["serve-flash", "--kv-slots", "", "--print-config"]), "--kv-slots"),
        (args(&["serve-flash", "--steer-recipe", "", "--print-config"]), "--steer-recipe"),
        (args(&["serve-flash", "--vram-budget", "", "--print-config"]), "--vram-budget"),
        (args(&["serve-flash", "--config", "", "--print-config"]), "--config"),
        // 数値でない
        (args(&["serve-flash", "--port", "abc", "--print-config"]), "--port"),
        (args(&["serve-flash", "--max-ctx", "abc", "--print-config"]), "--max-ctx"),
        (args(&["serve-flash", "--max-tokens", "abc", "--print-config"]), "--max-tokens"),
        (args(&["serve-flash", "--kv-slots", "abc", "--print-config"]), "--kv-slots"),
        // 負 (フラグ自身の不正値として出る)
        (args(&["serve-flash", "--port", "-1", "--print-config"]), "--port"),
        (args(&["serve-flash", "--max-ctx", "-1", "--print-config"]), "--max-ctx"),
        (args(&["serve-flash", "--max-tokens", "-1", "--print-config"]), "--max-tokens"),
        (args(&["serve-flash", "--kv-slots", "-1", "--print-config"]), "--kv-slots"),
        (args(&["serve-flash", "--vram-budget", "-1", "--print-config"]), "--vram-budget"),
        // 0 が意味を持たない数値
        (args(&["serve-flash", "--max-ctx", "0", "--print-config"]), "--max-ctx"),
        (args(&["serve-flash", "--max-tokens", "0", "--print-config"]), "--max-tokens"),
        (args(&["serve-flash", "--vram-budget", "0", "--print-config"]), "--vram-budget"),
        // 範囲外のサイズ / 桁あふれ
        (args(&["serve-flash", "--port", "70000", "--print-config"]), "--port"),
        (args(&["serve-flash", "--max-ctx", "4294967296", "--print-config"]), "--max-ctx"),
        (args(&["serve-flash", "--max-ctx", "99999999999999999999", "--print-config"]), "--max-ctx"),
        (args(&["serve-flash", "--kv-slots", "9", "--print-config"]), "--kv-slots"),
        // 綴りが不正 (黙って auto に落ちない)
        (args(&["serve-flash", "--vram-budget", "bogus", "--print-config"]), "--vram-budget"),
        // 読めない dir / 設定ファイル
        (args(&["serve-flash", "--dir", &missing, "--port", "0"]), "--dir"),
        (args(&["serve-flash", "--config", &missing_cfg, "--print-config"]), "--config"),
        // 未知のフラグ
        (
            args(&["serve-flash", "--definitely-not-a-flag-3769", "--print-config"]),
            "--definitely-not-a-flag-3769",
        ),
    ];

    for (a, flag) in cases {
        let out = denno(&a, &[]);
        assert_rejected(&out, flag, &format!("denno {}", a.join(" ")));
    }
}

#[test]
fn serve_flash_valid_values_are_accepted() {
    let td = TempDir::new("sf_ok");
    let cfg = td.write("ok.toml", "port = 8099\nmax_ctx = 4096\n");
    let cfg = cfg.to_string_lossy().to_string();
    let dir = td.path().to_string_lossy().to_string();

    let cases: Vec<Vec<String>> = vec![
        args(&["serve-flash", "--print-config"]),
        args(&["serve-flash", "--host", "127.0.0.1", "--print-config"]),
        args(&["serve-flash", "--port", "8099", "--print-config"]),
        args(&["serve-flash", "--max-ctx", "4096", "--print-config"]),
        args(&["serve-flash", "--name", "m", "--print-config"]),
        args(&["serve-flash", "--max-tokens", "512", "--print-config"]),
        args(&["serve-flash", "--kv-slots", "3", "--print-config"]),
        // 0 は「未指定 (既定 2)」の旧来の書き方として有効。
        args(&["serve-flash", "--kv-slots", "0", "--print-config"]),
        args(&["serve-flash", "--vram-budget", "auto", "--print-config"]),
        args(&["serve-flash", "--vram-budget", "12000", "--print-config"]),
        args(&["serve-flash", "--dir", &dir, "--print-config"]),
        args(&["serve-flash", "--mtp-path", "/tmp/x.safetensors", "--print-config"]),
        args(&["serve-flash", "--steer-recipe", "/tmp/x.json", "--print-config"]),
        args(&["serve-flash", "--config", &cfg, "--print-config"]),
        args(&["serve-flash", "--strict-env", "--print-config"]),
    ];
    for a in cases {
        let out = denno(&a, &[]);
        assert_ok(&out, &format!("denno {}", a.join(" ")));
    }
}

// ---------------------------------------------------------------------------
// 2. serve: 不正値はフラグ名を名指しして非 0 / 有効値は解析を通る
// ---------------------------------------------------------------------------

const UNCACHED: &str = "definitely-not-cached-3769";

#[test]
fn serve_bad_values_are_rejected_naming_the_flag() {
    let td = TempDir::new("serve_bad");
    let missing = td.path().join("no-such.toml");
    let missing = missing.to_string_lossy().to_string();

    let cases: Vec<(Vec<String>, &str)> = vec![
        // 空値
        // (空の --host はモデル / bind 段の失敗が --host を名指しする。既存の
        //  cli_serve_flags_2369 / cli_bind_edges_3176 と同じ契約なのでここでは
        //  扱わない。)
        (args(&["serve", "--port", "", UNCACHED]), "--port"),
        (args(&["serve", "--name", "", UNCACHED]), "--name"),
        (args(&["serve", "--max-tokens", "", UNCACHED]), "--max-tokens"),
        (args(&["serve", "--seed", "", UNCACHED]), "--seed"),
        (args(&["serve", "--prefix-cache-tokens", "", UNCACHED]), "--prefix-cache-tokens"),
        (args(&["serve", "--quant", "", UNCACHED]), "--quant"),
        (args(&["serve", "--max-queue-depth", "", UNCACHED]), "--max-queue-depth"),
        (args(&["serve", "--request-timeout-secs", "", UNCACHED]), "--request-timeout-secs"),
        (args(&["serve", "--repetition-penalty", "", UNCACHED]), "--repetition-penalty"),
        (args(&["serve", "--temperature-cap", "", UNCACHED]), "--temperature-cap"),
        (args(&["serve", "--log-format", "", UNCACHED]), "--log-format"),
        (args(&["serve", "--max-body-mb", "", UNCACHED]), "--max-body-mb"),
        // 数値でない
        (args(&["serve", "--port", "abc", UNCACHED]), "--port"),
        (args(&["serve", "--max-tokens", "abc", UNCACHED]), "--max-tokens"),
        (args(&["serve", "--seed", "abc", UNCACHED]), "--seed"),
        (args(&["serve", "--max-queue-depth", "abc", UNCACHED]), "--max-queue-depth"),
        (args(&["serve", "--repetition-penalty", "abc", UNCACHED]), "--repetition-penalty"),
        (args(&["serve", "--max-body-mb", "abc", UNCACHED]), "--max-body-mb"),
        // 負
        (args(&["serve", "--port", "-1", UNCACHED]), "--port"),
        (args(&["serve", "--max-tokens", "-1", UNCACHED]), "--max-tokens"),
        (args(&["serve", "--seed", "-1", UNCACHED]), "--seed"),
        (args(&["serve", "--prefix-cache-tokens", "-1", UNCACHED]), "--prefix-cache-tokens"),
        (args(&["serve", "--max-queue-depth", "-1", UNCACHED]), "--max-queue-depth"),
        (args(&["serve", "--request-timeout-secs", "-1", UNCACHED]), "--request-timeout-secs"),
        (args(&["serve", "--repetition-penalty", "-1", UNCACHED]), "--repetition-penalty"),
        (args(&["serve", "--temperature-cap", "-1", UNCACHED]), "--temperature-cap"),
        (args(&["serve", "--max-body-mb", "-1", UNCACHED]), "--max-body-mb"),
        // 0 が意味を持たない数値
        (args(&["serve", "--repetition-penalty", "0", UNCACHED]), "--repetition-penalty"),
        (args(&["serve", "--max-body-mb", "0", UNCACHED]), "--max-body-mb"),
        // 非有限
        (args(&["serve", "--repetition-penalty", "NaN", UNCACHED]), "--repetition-penalty"),
        (args(&["serve", "--temperature-cap", "NaN", UNCACHED]), "--temperature-cap"),
        (args(&["serve", "--temperature-cap", "inf", UNCACHED]), "--temperature-cap"),
        // 範囲外のサイズ
        (args(&["serve", "--port", "70000", UNCACHED]), "--port"),
        // 列挙値 / 綴り
        (args(&["serve", "--log-format", "xml", UNCACHED]), "--log-format"),
        (args(&["serve", "--quant", "bogus", UNCACHED]), "--quant"),
        // 読めない設定ファイル
        (args(&["serve", "--config", &missing, UNCACHED]), "--config"),
        // 未知のフラグ
        (args(&["serve", "--definitely-not-a-flag-3769", UNCACHED]), "--definitely-not-a-flag-3769"),
    ];

    for (a, flag) in cases {
        let out = denno(&a, &[]);
        assert_rejected(&out, flag, &format!("denno {}", a.join(" ")));
    }
}

#[test]
fn serve_valid_values_parse_through() {
    let cases: Vec<Vec<String>> = vec![
        args(&["serve", UNCACHED]),
        args(&["serve", "--host", "127.0.0.1", UNCACHED]),
        args(&["serve", "--port", "8099", UNCACHED]),
        args(&["serve", "--name", "m", UNCACHED]),
        args(&["serve", "--max-tokens", "128", UNCACHED]),
        args(&["serve", "--seed", "42", UNCACHED]),
        args(&["serve", "--prefix-cache-tokens", "1024", UNCACHED]),
        args(&["serve", "--quant", "int8", UNCACHED]),
        // 0 と上限超えは「丸める」と文書化済み (エラーではない)。
        args(&["serve", "--max-queue-depth", "0", UNCACHED]),
        args(&["serve", "--max-queue-depth", "999999", UNCACHED]),
        args(&["serve", "--request-timeout-secs", "30", UNCACHED]),
        args(&["serve", "--repetition-penalty", "1.05", UNCACHED]),
        args(&["serve", "--temperature-cap", "0.7", UNCACHED]),
        args(&["serve", "--log-format", "json", UNCACHED]),
        args(&["serve", "--cors-origin", "*", UNCACHED]),
        args(&["serve", "--max-body-mb", "8", UNCACHED]),
        args(&["serve", "--max-body-mb", "5000", UNCACHED]),
    ];
    for a in cases {
        let out = denno(&a, &[]);
        assert_parsed_through(&out, &format!("denno {}", a.join(" ")));
    }
}

// ---------------------------------------------------------------------------
// 3. `--help` の既定値 == 実効値 == ドキュメント
// ---------------------------------------------------------------------------

/// `serve-flash --print-config` の `# source: default` 行。
fn print_config_defaults() -> BTreeMap<String, String> {
    let out = denno(&args(&["serve-flash", "--print-config"]), &[]);
    assert_ok(&out, "serve-flash --print-config");
    let mut map = BTreeMap::new();
    for line in stdout_of(&out).lines() {
        if !line.contains("# source: default") {
            continue;
        }
        let (left, _) = line.split_once("  # source: default").expect("source 行");
        let (key, value) = left.split_once(" = ").expect("key = value");
        let value = value.trim().trim_matches('"').to_string();
        map.insert(key.trim().to_string(), value);
    }
    map
}

#[test]
fn serve_flash_help_defaults_match_the_resolved_defaults() {
    let help = parse_help(&help_of("serve-flash"));
    let actual = print_config_defaults();
    let docs = quick_reference_defaults();

    // 説明文に「既定 <値>」があるフラグは、解決器の既定値と一致する。
    let prose_flags = ["host", "port", "max-ctx", "name", "max-tokens", "kv-slots"];
    for flag in prose_flags {
        let opt = help
            .get(flag)
            .unwrap_or_else(|| panic!("--help に --{flag} が無い"));
        let shown = prose_default(&opt.desc)
            .unwrap_or_else(|| panic!("--{flag} の説明に「既定 <値>」が無い: {}", opt.desc));
        let doc = docs
            .get(&("serve-flash".to_string(), flag.to_string()))
            .unwrap_or_else(|| panic!("QUICK_REFERENCE に serve-flash --{flag} が無い"));

        if flag == "kv-slots" {
            // 実行時の既定は 2 (未指定 → kv_slots_from(None) = 2)。print-config は
            // 「未設定」を出すので、明示 2 がそのまま解決されることを確かめる。
            assert_eq!(shown, "2", "--kv-slots の help 既定値");
            assert_eq!(doc, "2", "QUICK_REFERENCE の --kv-slots 既定値");
            let out = denno(
                &args(&["serve-flash", "--kv-slots", "2", "--print-config"]),
                &[],
            );
            assert_ok(&out, "--kv-slots 2");
            assert!(
                stdout_of(&out).contains("kv_slots = 2  # source: cli"),
                "--kv-slots 2 が 2 として解決されない\n{}",
                stdout_of(&out)
            );
            continue;
        }

        let key = flag.replace('-', "_");
        let want = actual
            .get(&key)
            .unwrap_or_else(|| panic!("--{flag} の既定値が print-config に無い"));
        assert_eq!(
            &shown, want,
            "--{flag}: --help の既定値 {shown:?} と実効値 {want:?} が違う"
        );
        assert_eq!(
            &shown, doc,
            "--{flag}: --help の既定値 {shown:?} とドキュメント {doc:?} が違う"
        );
    }

    // 既定値を持たないフラグは print-config で「未設定」になる。
    for flag in ["dir", "mtp-path", "steer-recipe", "vram-budget"] {
        let opt = help
            .get(flag)
            .unwrap_or_else(|| panic!("--help に --{flag} が無い"));
        assert!(
            prose_default(&opt.desc).is_none(),
            "--{flag} に既定値があるなら比較を足す: {}",
            opt.desc
        );
        assert!(
            !actual.contains_key(flag),
            "--{flag} は未設定のはずが既定値が出た: {:?}",
            actual.get(flag)
        );
    }
}

#[test]
fn serve_help_defaults_match_the_documented_defaults() {
    let help = parse_help(&help_of("serve"));
    let docs = quick_reference_defaults();

    // clap が `[default: ...]` を出すフラグは、ドキュメント表と一致する。
    let with_default = ["host", "port", "max-tokens", "quant", "log-format"];
    for flag in with_default {
        let opt = help
            .get(flag)
            .unwrap_or_else(|| panic!("--help に --{flag} が無い"));
        let shown = opt
            .default
            .as_ref()
            .unwrap_or_else(|| panic!("--{flag} に [default: ...] が無い: {}", opt.desc));
        let doc = docs
            .get(&("serve".to_string(), flag.to_string()))
            .unwrap_or_else(|| panic!("QUICK_REFERENCE に serve --{flag} が無い"));
        assert_eq!(
            shown, doc,
            "--{flag}: --help の既定値 {shown:?} とドキュメント {doc:?} が違う"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. フラグと DENNO_* の対応 (ENV_GATES.md / --help)
// ---------------------------------------------------------------------------

/// (subcommand, フラグ, 同じものを制御する env)
const FLAG_ENV: [(&str, &str, &str); 16] = [
    ("serve-flash", "dir", "DENNO_FLASH_DIR"),
    ("serve-flash", "host", "DENNO_FLASH_HOST"),
    ("serve-flash", "port", "DENNO_FLASH_PORT"),
    ("serve-flash", "max-ctx", "DENNO_FLASH_MAX_CTX"),
    ("serve-flash", "name", "DENNO_FLASH_NAME"),
    ("serve-flash", "max-tokens", "DENNO_FLASH_MAX_TOKENS"),
    ("serve-flash", "mtp-path", "DENNO_MTP_PATH"),
    ("serve-flash", "kv-slots", "DENNO_KV_SLOTS"),
    ("serve-flash", "steer-recipe", "DENNO_STEER_RECIPE"),
    ("serve-flash", "vram-budget", "DENNO_AUTO_CONFIG"),
    ("serve", "max-queue-depth", "DENNO_MAX_QUEUE_DEPTH"),
    ("serve", "request-timeout-secs", "DENNO_REQUEST_TIMEOUT_SECS"),
    ("serve", "max-body-mb", "DENNO_MAX_BODY_MB"),
    ("serve", "cors-origin", "DENNO_CORS_ORIGIN"),
    ("serve", "api-keys", "DENNO_API_KEYS"),
    ("serve", "prefix-cache-tokens", "DENNO_PREFIX_CACHE_MAX_TOKENS"),
];

#[test]
fn flag_and_env_pairs_are_documented_and_named_in_help() {
    let gates = read_doc("docs/ENV_GATES.md");
    let sf_help = parse_help(&help_of("serve-flash"));
    let sv_help = parse_help(&help_of("serve"));

    for (sub, flag, env) in FLAG_ENV {
        let help = if sub == "serve-flash" { &sf_help } else { &sv_help };
        let opt = help
            .get(flag)
            .unwrap_or_else(|| panic!("{sub} --help に --{flag} が無い"));
        assert!(
            opt.desc.contains(env),
            "{sub} --{flag} の説明が {env} を名指ししていない: {}",
            opt.desc
        );
        assert!(
            gates.contains(&format!("`{env}`")),
            "docs/ENV_GATES.md に {env} が無い"
        );
    }
}

/// 同じものを制御する env の不正値は、env 名を名指しして非 0 で止まる。
#[test]
fn bad_env_values_for_flagged_settings_are_rejected() {
    let cases: [(&str, &str, &str); 6] = [
        ("DENNO_FLASH_PORT", "abc", "DENNO_FLASH_PORT"),
        ("DENNO_FLASH_PORT", "70000", "DENNO_FLASH_PORT"),
        ("DENNO_FLASH_MAX_CTX", "0", "DENNO_FLASH_MAX_CTX"),
        ("DENNO_FLASH_MAX_TOKENS", "0", "DENNO_FLASH_MAX_TOKENS"),
        ("DENNO_KV_SLOTS", "9", "DENNO_KV_SLOTS"),
        ("DENNO_KV_SLOTS", "-1", "DENNO_KV_SLOTS"),
    ];
    for (name, value, needle) in cases {
        let out = denno(&args(&["serve-flash", "--print-config"]), &[(name, value)]);
        assert_rejected(&out, needle, &format!("{name}={value:?}"));
    }
}
