//! task 3394: `denno serve` と `denno serve-flash` が共有する CLI フラグ /
//! 環境変数の「名前・既定値・--help の説明」の食い違い (drift) を実バイナリで
//! 監査する。
//!
//! ネットワーク・GPU・実モデルファイルには触れない。`serve-flash` 側は
//! `--print-config` (bind もロードもしない) だけを使い、`serve` 側は `--help`
//! と clap の解析結果だけを見る。各子プロセスは `DENNO_*` を落とした隔離環境で
//! 起動するので、ホストの env に依存しない。
//!
//! 固定する契約:
//!
//! 1. 共有フラグ `--host` / `--port` / `--name` / `--max-tokens` は両方に
//!    同じ綴り・同じ値プレースホルダで存在する。長オプションは kebab-case で、
//!    snake_case の別名 (`--max_tokens` 等) は持たない。
//! 2. `serve-flash --help` の「既定 X」の散文は `--print-config` が返す
//!    実効既定値と一致する (help と config SPEC の drift を検出する)。
//! 3. `serve-flash` の共有フラグは、実際に読む `DENNO_FLASH_*` を help に
//!    明記する。env は解決結果の `# source: env NAME` に現れ、CLI が env に勝つ。
//! 4. 汎用名 `DENNO_HOST` / `DENNO_PORT` / `DENNO_NAME` / `DENNO_MAX_TOKENS` は
//!    flash では読まれない (既定のまま)。名前の取り違えを黙って受理しない。
//! 5. `serve --help` の既定値表記は clap の実値 (`127.0.0.1` / `8080` / `256`)
//!    と一致し、`--max-tokens` がサーバーへ渡らないこと・実際の既定 (1024) と
//!    clamp (4096) を説明する。env を読むフラグは env 名と上限を明記する。
//! 6. 設定ファイルのキーは snake_case (`max_tokens`)、CLI フラグは kebab-case
//!    (`--max-tokens`)。逆を書くとそれぞれ「未知のキー」/ clap エラーになる。
//! 7. 排他の面: `serve` は flash 専用の `--config` / `--print-config` /
//!    `--strict-env` / `--max-ctx` を、`serve-flash` は serve 専用の
//!    `--max-body-mb` を受理しない (どちらも終了コード 2)。共有面が意図せず
//!    広がっていないことを固定する。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const CLAP_ERROR: i32 = 2;
const RUNTIME_ERROR: i32 = 1;
const PANIC: i32 = 101;

/// 共有フラグと値プレースホルダ。両サブコマンドで同じ綴りでなければならない。
const SHARED: [(&str, &str); 4] = [
    ("--host", "<HOST>"),
    ("--port", "<PORT>"),
    ("--name", "<NAME>"),
    ("--max-tokens", "<MAX_TOKENS>"),
];

static SEQ: AtomicUsize = AtomicUsize::new(0);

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
            "denno3394_{}_{}_{}_{}",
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

/// `DENNO_*` を落とした隔離環境で denno を起動する。
fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", cwd);
    cmd.current_dir(cwd);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.stdin(std::process::Stdio::null());
    cmd.output().expect("denno を起動できない")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_no_panic(o: &Output, what: &str) {
    assert_ne!(
        o.status.code(),
        Some(PANIC),
        "{what}: panic した: stderr=\n{}",
        stderr(o)
    );
    for needle in ["panicked at", "stack backtrace:", "RUST_BACKTRACE"] {
        assert!(
            !stderr(o).contains(needle),
            "{what}: stderr に {needle:?} がある:\n{}",
            stderr(o)
        );
    }
}

/// `--help` を 0 で返し、stdout だけに本文を出すこと。
fn help_text(sub: &str) -> String {
    let td = TmpDir::new("help");
    let o = denno(td.path(), &[], &[sub, "--help"]);
    assert_no_panic(&o, &format!("{sub} --help"));
    assert_eq!(
        o.status.code(),
        Some(0),
        "{sub} --help: stderr=\n{}",
        stderr(&o)
    );
    assert_eq!(stderr(&o), "", "{sub} --help: stderr に出た");
    let out = stdout(&o);
    assert!(!out.is_empty(), "{sub} --help: stdout が空");
    assert!(
        !out.contains('\u{1b}'),
        "{sub} --help: ANSI エスケープが混ざった"
    );
    out
}

/// help のオプション行から「長オプション名 → 説明 (折り返しを 1 行に結合)」を作る。
///
/// serve は「オプション行 + 10 スペース字下げの説明」、serve-flash は
/// 「オプション行の右側に説明 + 折り返し」という 2 つのレイアウトを取る。
/// どちらも「6 スペース字下げで `-` 始まり」がオプション行の目印。
fn option_blocks(help: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut cur: Option<(String, String)> = None;
    for line in help.lines() {
        let body = line.trim_start();
        let indent = line.len() - body.len();
        if indent == 6 && body.starts_with('-') {
            let long = body
                .split_whitespace()
                .find(|t| t.starts_with("--"))
                .map(|t| t.trim_end_matches(',').to_string());
            if let Some(long) = long {
                if let Some((name, text)) = cur.take() {
                    out.insert(name, text);
                }
                cur = Some((long, body.to_string()));
            }
            continue;
        }
        if indent >= 10 {
            if let Some((_, text)) = cur.as_mut() {
                text.push(' ');
                text.push_str(body);
            }
        }
    }
    if let Some((name, text)) = cur {
        out.insert(name, text);
    }
    out
}

fn block<'a>(blocks: &'a BTreeMap<String, String>, flag: &str, sub: &str) -> &'a str {
    blocks
        .get(flag)
        .map(|s| s.as_str())
        .unwrap_or_else(|| panic!("{sub} --help に {flag} が無い"))
}

/// `serve-flash --print-config` の `key = value  # source: ...` を読む。
fn print_config(envs: &[(&str, &str)], args: &[&str]) -> BTreeMap<String, (String, String)> {
    let td = TmpDir::new("printcfg");
    let mut argv = vec!["serve-flash", "--print-config"];
    argv.extend_from_slice(args);
    let o = denno(td.path(), envs, &argv);
    assert_no_panic(
        &o,
        &format!("serve-flash --print-config {}", args.join(" ")),
    );
    assert_eq!(
        o.status.code(),
        Some(0),
        "serve-flash --print-config: stderr=\n{}",
        stderr(&o)
    );
    let out = stdout(&o);
    assert!(
        out.starts_with("# denno serve-flash resolved config"),
        "print-config の見出しが変わった:\n{out}"
    );
    let mut map = BTreeMap::new();
    for line in out.lines() {
        let Some((left, source)) = line.split_once("  # source: ") else {
            continue;
        };
        let Some((key, value)) = left.split_once(" = ") else {
            continue;
        };
        // 文字列値は引用符付きで出る (`host = "127.0.0.1"`)。比較しやすいよう外す。
        let value = value.trim();
        let value = value
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .unwrap_or(value);
        map.insert(key.to_string(), (value.to_string(), source.to_string()));
    }
    assert!(!map.is_empty(), "print-config を解析できなかった:\n{out}");
    map
}

// ===== 1. 共有フラグの綴りと値プレースホルダ =====

#[test]
fn shared_flags_have_identical_names_and_placeholders() {
    let serve = help_text("serve");
    let flash = help_text("serve-flash");
    let serve_blocks = option_blocks(&serve);
    let flash_blocks = option_blocks(&flash);

    for (flag, placeholder) in SHARED {
        let s = block(&serve_blocks, flag, "serve");
        let f = block(&flash_blocks, flag, "serve-flash");
        assert!(
            s.contains(placeholder),
            "serve の {flag} に {placeholder} が無い: {s}"
        );
        assert!(
            f.contains(placeholder),
            "serve-flash の {flag} に {placeholder} が無い: {f}"
        );
    }

    // 長オプションは kebab-case のみ。snake_case の別名を生やさない。
    for (sub, blocks) in [("serve", &serve_blocks), ("serve-flash", &flash_blocks)] {
        for name in blocks.keys() {
            assert!(
                !name.contains('_'),
                "{sub} の長オプション {name} が snake_case"
            );
        }
    }
}

// ===== 2. flash の help 散文の既定値 vs 実解決 =====

#[test]
fn flash_help_prose_defaults_match_resolved_defaults() {
    let flash = help_text("serve-flash");
    let blocks = option_blocks(&flash);
    let resolved = print_config(&[], &[]);

    // (フラグ, 設定キー, 既定値)。help の「既定 X」と print-config を突き合わせる。
    let cases: [(&str, &str, &str); 5] = [
        ("--host", "host", "127.0.0.1"),
        ("--port", "port", "8098"),
        ("--max-ctx", "max_ctx", "4096"),
        ("--name", "name", "qwen3.8-flash-next"),
        ("--max-tokens", "max_tokens", "512"),
    ];
    for (flag, key, default) in cases {
        let text = block(&blocks, flag, "serve-flash");
        assert!(
            text.contains(&format!("既定 {default}")),
            "{flag} の help が既定 {default} を書いていない: {text}"
        );
        let (value, source) = resolved
            .get(key)
            .unwrap_or_else(|| panic!("print-config に {key} が無い"));
        assert_eq!(value, default, "{key} の実効既定値が help と違う");
        assert_eq!(source, "default", "{key} の出所が default でない: {source}");
    }
}

// ===== 3. flash の共有フラグ: help の env 名と実解決 =====

#[test]
fn flash_shared_flags_document_the_env_they_actually_read() {
    let flash = help_text("serve-flash");
    let blocks = option_blocks(&flash);

    let envs: [(&str, &str, &str); 4] = [
        ("--host", "DENNO_FLASH_HOST", "192.0.2.10"),
        ("--port", "DENNO_FLASH_PORT", "18098"),
        ("--name", "DENNO_FLASH_NAME", "parity-model-3394"),
        ("--max-tokens", "DENNO_FLASH_MAX_TOKENS", "777"),
    ];
    let keys = ["host", "port", "name", "max_tokens"];

    for ((flag, env, value), key) in envs.iter().zip(keys) {
        let text = block(&blocks, flag, "serve-flash");
        assert!(
            text.contains(env),
            "{flag} の help が {env} を書いていない: {text}"
        );

        let resolved = print_config(&[(env, value)], &[]);
        let (got, source) = resolved
            .get(key)
            .unwrap_or_else(|| panic!("print-config に {key} が無い"));
        assert_eq!(got, value, "{env} が {key} に効いていない");
        assert_eq!(
            source,
            &format!("env {env}"),
            "{key} の出所が env {env} でない: {source}"
        );
    }
}

#[test]
fn flash_cli_beats_env_and_env_names_are_case_exact() {
    // CLI > env。help の解決順の記述どおり。
    let resolved = print_config(&[("DENNO_FLASH_PORT", "18098")], &["--port", "18099"]);
    let (value, source) = resolved.get("port").expect("port");
    assert_eq!(value, "18099");
    assert_eq!(source, "cli");

    // 小文字の env 名は読まれない (大文字小文字の取り違えを黙って受理しない)。
    let resolved = print_config(&[("denno_flash_port", "18097")], &[]);
    let (value, source) = resolved.get("port").expect("port");
    assert_eq!(value, "8098");
    assert_eq!(source, "default");
}

// ===== 4. 汎用名は flash では読まれない =====

#[test]
fn generic_env_names_do_not_leak_into_flash_resolution() {
    let envs: [(&str, &str); 4] = [
        ("DENNO_HOST", "192.0.2.11"),
        ("DENNO_PORT", "18096"),
        ("DENNO_NAME", "generic-model"),
        ("DENNO_MAX_TOKENS", "999"),
    ];
    let resolved = print_config(&envs, &[]);
    let expected: [(&str, &str); 4] = [
        ("host", "127.0.0.1"),
        ("port", "8098"),
        ("name", "qwen3.8-flash-next"),
        ("max_tokens", "512"),
    ];
    for (key, default) in expected {
        let (value, source) = resolved
            .get(key)
            .unwrap_or_else(|| panic!("print-config に {key} が無い"));
        assert_eq!(value, default, "汎用 env が flash の {key} を変えた");
        assert_eq!(source, "default", "{key} の出所が default でない: {source}");
    }
}

// ===== 5. serve の help: 既定値・未使用フラグ・env 名 =====

#[test]
fn serve_help_defaults_match_clap_and_explain_max_tokens() {
    let serve = help_text("serve");
    let blocks = option_blocks(&serve);

    // clap の既定値表記。
    for (flag, default) in [
        ("--host", "[default: 127.0.0.1]"),
        ("--port", "[default: 8080]"),
    ] {
        let text = block(&blocks, flag, "serve");
        assert!(text.contains(default), "{flag} に {default} が無い: {text}");
    }
    let text = block(&blocks, "--max-tokens", "serve");
    assert!(text.contains("[default: 256]"), "{text}");
    // 解析のみでサーバーへ渡らないこと、実効既定と clamp を説明する。
    for needle in ["渡さない", "1024", "4096"] {
        assert!(
            text.contains(needle),
            "--max-tokens の help に {needle:?} が無い: {text}"
        );
    }

    // --name の既定は positional の repo 名。
    let text = block(&blocks, "--name", "serve");
    assert!(text.contains("repo"), "--name の help: {text}");

    // env を読むフラグは env 名と丸め上限を明記する。
    let cases: [(&str, &str, &[&str]); 5] = [
        ("--api-keys", "DENNO_API_KEYS", &[]),
        (
            "--prefix-cache-tokens",
            "DENNO_PREFIX_CACHE_MAX_TOKENS",
            &[],
        ),
        ("--max-queue-depth", "DENNO_MAX_QUEUE_DEPTH", &["65536"]),
        (
            "--request-timeout-secs",
            "DENNO_REQUEST_TIMEOUT_SECS",
            &["86400"],
        ),
        ("--max-body-mb", "DENNO_MAX_BODY_MB", &["4096", "16 MiB"]),
    ];
    for (flag, env, extra) in cases {
        let text = block(&blocks, flag, "serve");
        assert!(text.contains(env), "{flag} の help に {env} が無い: {text}");
        for needle in extra {
            assert!(
                text.contains(needle),
                "{flag} の help に {needle:?} が無い: {text}"
            );
        }
    }
}

#[test]
fn all_env_names_in_help_are_upper_case_denno_prefixed() {
    for sub in ["serve", "serve-flash"] {
        let help = help_text(sub);
        // `denno_` / `Denno_` のような取り違えが help に混ざっていないこと。
        for bad in ["denno_", "Denno_", "DENNO_flash"] {
            assert!(
                !help.contains(bad),
                "{sub} --help に env 名の取り違え {bad:?} がある"
            );
        }
        // `DENNO_` の直後は大文字・数字・アンダースコアだけ (ワイルドカードの
        // `DENNO_*` は許す)。
        let bytes = help.as_bytes();
        let mut i = 0;
        while let Some(pos) = help[i..].find("DENNO_") {
            let start = i + pos + "DENNO_".len();
            let mut end = start;
            while end < bytes.len()
                && (bytes[end].is_ascii_uppercase()
                    || bytes[end].is_ascii_digit()
                    || bytes[end] == b'_')
            {
                end += 1;
            }
            if end < bytes.len() {
                assert!(
                    !bytes[end].is_ascii_lowercase(),
                    "{sub} --help の env 名に小文字が続く: {}",
                    &help[i + pos..(end + 1).min(help.len())]
                );
            }
            i = end.max(start);
            if i >= help.len() {
                break;
            }
        }
    }
}

// ===== 6. 設定ファイルは snake_case、CLI は kebab-case =====

#[test]
fn config_keys_are_snake_case_and_flags_are_kebab_case() {
    let td = TmpDir::new("naming");

    // 正: 設定ファイルのキーは snake_case。--print-config に値と出所が出る。
    let p = td.write("ok.toml", "max_tokens = 77\nport = 18097\n");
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
    assert_no_panic(&o, "config snake_case");
    assert_eq!(o.status.code(), Some(0), "stderr=\n{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("max_tokens = 77  # source: config "), "{out}");
    assert!(out.contains("port = 18097  # source: config "), "{out}");

    // 誤: kebab-case のキーは「未知のキー」で exit 1。stdout は空。
    let p = td.write("bad.toml", "max-tokens = 77\n");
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
    assert_no_panic(&o, "config kebab key");
    assert_eq!(
        o.status.code(),
        Some(RUNTIME_ERROR),
        "stderr=\n{}",
        stderr(&o)
    );
    assert_eq!(stdout(&o), "");
    assert!(
        stderr(&o).contains("未知のキー `max-tokens`"),
        "stderr=\n{}",
        stderr(&o)
    );

    // 誤: CLI の snake_case は clap の未知オプション (exit 2)。
    let o = denno(td.path(), &[], &["serve-flash", "--max_tokens", "77"]);
    assert_no_panic(&o, "flash --max_tokens");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr=\n{}", stderr(&o));
    assert_eq!(stdout(&o), "");
    assert!(
        stderr(&o).contains("--max_tokens"),
        "stderr=\n{}",
        stderr(&o)
    );
}

// ===== 7. 排他の面 (共有面が意図せず広がっていない) =====

#[test]
fn subcommand_exclusive_flags_stay_exclusive() {
    let td = TmpDir::new("exclusive");

    // serve は flash 専用フラグを受理しない。
    for flag in ["--config", "--print-config", "--strict-env"] {
        let args: Vec<&str> = if flag == "--config" {
            vec!["serve", "repo/x", flag, "x.toml"]
        } else {
            vec!["serve", "repo/x", flag]
        };
        let o = denno(td.path(), &[], &args);
        let what = format!("serve {flag}");
        assert_no_panic(&o, &what);
        assert_eq!(
            o.status.code(),
            Some(CLAP_ERROR),
            "{what}: stderr=\n{}",
            stderr(&o)
        );
        assert_eq!(stdout(&o), "", "{what}: stdout に出た");
        assert!(
            stderr(&o).contains(flag),
            "{what}: stderr が {flag} を名指ししない:\n{}",
            stderr(&o)
        );
    }

    // serve は flash 専用の --max-ctx を受理しない。
    let o = denno(td.path(), &[], &["serve", "repo/x", "--max-ctx", "4096"]);
    assert_no_panic(&o, "serve --max-ctx");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr=\n{}", stderr(&o));
    assert!(stderr(&o).contains("--max-ctx"), "{}", stderr(&o));

    // serve-flash は serve 専用の --max-body-mb を受理しない。
    let o = denno(td.path(), &[], &["serve-flash", "--max-body-mb", "32"]);
    assert_no_panic(&o, "serve-flash --max-body-mb");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr=\n{}", stderr(&o));
    assert!(stderr(&o).contains("--max-body-mb"), "{}", stderr(&o));
}
