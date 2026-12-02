//! task 3889: `denno serve-flash --print-config` の往復と不正値の拒否を固定する。
//!
//! ラボ運用では `--print-config` の出力をそのまま設定ファイルとして保存し、
//! TOML 設定 + `DENNO_*` env + CLI フラグを混ぜて起動を再現する。ここで固定する
//! のは次の 5 点:
//!
//! 1. 既定値だけ / 設定ファイル / env 上書き / CLI フラグの各組み合わせで
//!    `--print-config` が終了 0 で構造化出力を出し、その本文がそのまま
//!    `config::parse_str` で読み直せる (値が往復する)。
//! 2. 引用符・バックスラッシュ・改行・`#`・非 ASCII を含む値でも往復する。
//! 3. `summary_json` (`render_json`) が JSON として読み直せ、値が text 出力と
//!    一致する。
//! 4. 壊れた設定ファイル / 未知キー / 範囲外・型違い / 不正ポートは panic せず
//!    非ゼロで終わり、行番号付きの直し方が出る。CLI / env の不正値も同じ。
//! 5. 秘密 (API キー) の値は設定ファイル経由でも env 経由でも本文に出ない。
//!
//! GPU・ネットワーク・モデル重みには触れない。`--print-config` は読み取りだけで
//! 完結し、`dir` が無くても表示して終わる。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use config::{default_value, parse_str, resolve, Kind, Source, Value, KEYS};

/// 監査用 sentinel。実在の鍵とは無関係。
const SECRETS: [&str; 3] = ["sk-3889-AAAA", "hf_3889_BBBB", "pw3889CCCC"];

// ---------------------------------------------------------------- 補助

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("denno3889_{}_{}_{}", tag, std::process::id(), n));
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
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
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
}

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

/// `--print-config` の 1 行から (値, 出所) を取る。`<unset>` 行は None。
fn line_of(out: &str, key: &str) -> Option<(String, String)> {
    for l in out.lines() {
        let l = l.trim_start();
        if let Some(rest) = l.strip_prefix(&format!("{key} = ")) {
            return Some(match rest.split_once("  # source: ") {
                Some((v, s)) => (v.to_string(), s.to_string()),
                None => (rest.to_string(), String::new()),
            });
        }
    }
    None
}

/// 表示本文を設定ファイルとして読み直し、値がそのまま解決されることを確かめる。
fn assert_roundtrips(body: &str, what: &str) -> config::Resolved {
    let file = parse_str(body, "print-config.toml")
        .unwrap_or_else(|e| panic!("{what}: print-config の出力が読み直せない: {e}\n---\n{body}"));
    let again = resolve(&[], &BTreeMap::new(), Some(&file))
        .unwrap_or_else(|e| panic!("{what}: 読み直した設定が解決できない: {e}"));
    for key in KEYS {
        let before = line_of(body, key).map(|(v, _)| v);
        let after = again.slot(key).map(|s| match config_kind(key) {
            Kind::Int { .. } => Value::Int(s.value.trim().parse::<i64>().expect("int")),
            _ => Value::Str(s.value.clone()),
        });
        // 表示本文を 1 行の設定として読み直した値と、再解決した値を比べる。
        // 引用規則 (バックスラッシュ / 改行 / タブ) は config.rs 側と同じ経路。
        if let (Some(b), Some(a)) = (&before, &after) {
            let reparsed = parse_str(&format!("{key} = {b}\n"), "value.toml")
                .unwrap_or_else(|e| panic!("{what}: `{key}` の値が読めない: {e}\n{b}"));
            let shown = reparsed.get(key).expect("value").clone();
            assert_eq!(
                shown,
                a.clone(),
                "{what}: `{key}` の値が往復で変わった\n---\n{body}"
            );
        }
    }
    again
}

fn config_kind(key: &str) -> Kind {
    // 表示上の型は config.rs の SPEC と同じ。テスト側で二重管理しないよう
    // 既知の整数キーだけ列挙する (追加時はここも更新する)。
    match key {
        "port" | "max_ctx" | "max_tokens" | "kv_slots" => Kind::Int {
            min: 0,
            max: u64::MAX,
        },
        _ => Kind::Str,
    }
}

fn assert_no_secret(hay: &str, what: &str) {
    for s in SECRETS {
        assert!(!hay.contains(s), "{what} に秘密が漏れた: {s}\n{hay}");
    }
}

// ------------------------------------------- 1. 既定値の --print-config

#[test]
fn default_print_config_is_complete_and_roundtrips() {
    let td = TmpDir::new("default");
    let o = denno(td.path(), &[], &["serve-flash", "--print-config"]);
    assert_no_panic(&o, "default print-config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let out = stdout(&o);
    assert!(
        out.starts_with("# denno serve-flash resolved config"),
        "{out}"
    );
    // 10 キーすべてが「値」か「未設定コメント」として現れる。
    for key in KEYS {
        assert!(
            line_of(&out, key).is_some() || out.contains(&format!("# {key} = <unset>")),
            "`{key}` が表示に無い:\n{out}"
        );
    }
    // 既定値を持つキーは default 段。
    for key in ["host", "port", "max_ctx", "name", "max_tokens"] {
        let (value, source) = line_of(&out, key).unwrap_or_else(|| panic!("{key} 無し:\n{out}"));
        assert_eq!(source, "default", "{key}: {out}");
        let expected = default_value(key).expect("default");
        let expected_text = match config_kind(key) {
            Kind::Int { .. } => expected.to_string(),
            _ => format!("\"{expected}\""),
        };
        assert_eq!(value, expected_text, "{key}: {out}");
    }
    // 既定値を持たないキーは未設定として出る。
    for key in ["dir", "mtp_path", "kv_slots", "steer_recipe", "vram_budget"] {
        assert!(
            out.contains(&format!("# {key} = <unset>")),
            "`{key}` が未設定として出ていない:\n{out}"
        );
    }

    let r = assert_roundtrips(&out, "default");
    assert_eq!(r.source("port"), Some(Source::Config));
    assert_eq!(r.number("port").unwrap(), Some(8098));
}

// ----------------------------------------- 2. 設定ファイルの往復

const FULL_BODY: &str = "\
dir = \"/cfg/models\"
host = \"cfg-host\"
port = 9001
max_ctx = 2048
name = \"cfg-name\"
max_tokens = 128
mtp_path = \"/cfg/mtp.bin\"
kv_slots = 3
steer_recipe = \"/cfg/steer.json\"
vram_budget = \"auto\"
";

#[test]
fn config_file_values_roundtrip_through_print_config() {
    let td = TmpDir::new("file");
    let cfg = td.write("full.toml", FULL_BODY);
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().unwrap(),
        ],
    );
    assert_no_panic(&o, "config file print-config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let out = stdout(&o);
    let src = format!("config {}", cfg.display());
    for (key, value) in [
        ("dir", "\"/cfg/models\""),
        ("host", "\"cfg-host\""),
        ("port", "9001"),
        ("max_ctx", "2048"),
        ("name", "\"cfg-name\""),
        ("max_tokens", "128"),
        ("mtp_path", "\"/cfg/mtp.bin\""),
        ("kv_slots", "3"),
        ("steer_recipe", "\"/cfg/steer.json\""),
        ("vram_budget", "\"auto\""),
    ] {
        assert_eq!(
            line_of(&out, key),
            Some((value.to_string(), src.clone())),
            "{key}:\n{out}"
        );
    }

    let r = assert_roundtrips(&out, "config file");
    assert_eq!(r.string("dir").as_deref(), Some("/cfg/models"));
    assert_eq!(r.number("port").unwrap(), Some(9001));
    assert_eq!(r.string("vram_budget").as_deref(), Some("auto"));
}

#[test]
fn integer_vram_budget_from_file_roundtrips_as_string() {
    let td = TmpDir::new("vramint");
    let cfg = td.write("v.toml", "dir = \"/m\"\nvram_budget = 1024\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().unwrap(),
        ],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(
        line_of(&out, "vram_budget").map(|(v, _)| v),
        Some("\"1024\"".to_string()),
        "{out}"
    );
    let r = assert_roundtrips(&out, "integer vram_budget");
    assert_eq!(r.string("vram_budget").as_deref(), Some("1024"));
}

// ------------------------------- 3. env / CLI の上書きと往復

#[test]
fn env_and_cli_overrides_roundtrip_with_correct_precedence() {
    let td = TmpDir::new("prec");
    let cfg = td.write("full.toml", FULL_BODY);
    let cfg_arg = cfg.to_str().unwrap();
    let envs = [
        ("DENNO_FLASH_DIR", "/env/models"),
        ("DENNO_FLASH_HOST", "env-host"),
        ("DENNO_FLASH_PORT", "9002"),
        ("DENNO_FLASH_MAX_CTX", "1024"),
        ("DENNO_MTP_PATH", "/env/mtp.bin"),
    ];

    // 段 1: CLI が最優先。
    let o = denno(
        td.path(),
        &envs,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg_arg,
            "--dir",
            "/cli/models",
            "--host",
            "cli-host",
            "--port",
            "9003",
            "--max-ctx",
            "512",
            "--mtp-path",
            "/cli/mtp.bin",
        ],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    for (key, value) in [
        ("dir", "\"/cli/models\""),
        ("host", "\"cli-host\""),
        ("port", "9003"),
        ("max_ctx", "512"),
        ("mtp_path", "\"/cli/mtp.bin\""),
    ] {
        assert_eq!(
            line_of(&out, key),
            Some((value.to_string(), "cli".to_string())),
            "{key}:\n{out}"
        );
    }
    // 残りは設定ファイル段のまま。
    assert_eq!(
        line_of(&out, "name"),
        Some((
            "\"cfg-name\"".to_string(),
            format!("config {}", cfg.display())
        )),
        "{out}"
    );
    assert_roundtrips(&out, "cli layer");

    // 段 2: CLI を外すと env。
    let o = denno(
        td.path(),
        &envs,
        &["serve-flash", "--print-config", "--config", cfg_arg],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    for (key, value, env_name) in [
        ("dir", "\"/env/models\"", "DENNO_FLASH_DIR"),
        ("host", "\"env-host\"", "DENNO_FLASH_HOST"),
        ("port", "9002", "DENNO_FLASH_PORT"),
        ("max_ctx", "1024", "DENNO_FLASH_MAX_CTX"),
        ("mtp_path", "\"/env/mtp.bin\"", "DENNO_MTP_PATH"),
    ] {
        assert_eq!(
            line_of(&out, key),
            Some((value.to_string(), format!("env {env_name}"))),
            "{key}:\n{out}"
        );
    }
    assert_roundtrips(&out, "env layer");
}

#[test]
fn special_characters_survive_the_roundtrip() {
    let td = TmpDir::new("chars");
    // 引用符・バックスラッシュ・改行・タブ・`#`・非 ASCII を含む値。
    let body = "name = \"a\\\"b\\\\c\\nd\\te # f\"\nhost = \"h#1\"\ndir = \"/m x/名前\"\n";
    let cfg = td.write("chars.toml", body);
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().unwrap(),
        ],
    );
    assert_no_panic(&o, "special chars");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));

    let out = stdout(&o);
    // 生の改行が本文に漏れていない (1 値 1 行を保つ)。
    assert_eq!(
        out.lines().filter(|l| l.starts_with("name = ")).count(),
        1,
        "{out}"
    );
    let r = assert_roundtrips(&out, "special chars");
    assert_eq!(r.string("name").as_deref(), Some("a\"b\\c\nd\te # f"));
    assert_eq!(r.string("host").as_deref(), Some("h#1"));
    assert_eq!(r.string("dir").as_deref(), Some("/m x/名前"));
}

#[test]
fn unicode_env_value_roundtrips() {
    let td = TmpDir::new("uni");
    let o = denno(
        td.path(),
        &[("DENNO_FLASH_NAME", "モデル 名 #1")],
        &["serve-flash", "--print-config"],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    let r = assert_roundtrips(&out, "unicode env");
    assert_eq!(r.string("name").as_deref(), Some("モデル 名 #1"));
    assert_eq!(
        line_of(&out, "name"),
        Some((
            "\"モデル 名 #1\"".to_string(),
            "env DENNO_FLASH_NAME".to_string()
        )),
        "{out}"
    );
}

// ------------------------------------- 4. 構造化 JSON の往復

#[test]
fn summary_json_roundtrips_and_matches_text_values() {
    let file = parse_str(FULL_BODY, "audit.toml").expect("valid config");
    let r = resolve(&[], &BTreeMap::new(), Some(&file)).unwrap();
    let text = r.render();
    let json = r.render_json();
    let v: serde_json::Value = serde_json::from_str(&json).expect("render_json is valid JSON");
    let obj = v.as_object().expect("object");

    // キーは KEYS と完全一致 (serde_json::Map の既定で名前順に並ぶ)。
    let mut got: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
    got.sort_unstable();
    let mut want: Vec<&str> = KEYS.to_vec();
    want.sort_unstable();
    assert_eq!(got, want, "{json}");

    for key in KEYS {
        let entry = &obj[key];
        assert_eq!(entry["set"], serde_json::json!(true), "{key}: {json}");
        let text_value = line_of(&text, key)
            .unwrap_or_else(|| panic!("{key}: text 出力に無い"))
            .0;
        let json_value = match entry["value"].as_u64() {
            Some(n) => n.to_string(),
            None => {
                let s = entry["value"].as_str().expect("string value");
                format!("\"{s}\"")
            }
        };
        assert_eq!(
            text_value, json_value,
            "{key}: text と JSON が食い違う\n{text}\n{json}"
        );
        assert_eq!(
            entry["source"],
            serde_json::json!("config"),
            "{key}: {json}"
        );
    }
}

// --------------------------- 5. 壊れた設定ファイルは非ゼロで止まる

#[test]
fn malformed_config_files_exit_nonzero_without_panic() {
    // (本文, stderr に残るはずの断片)
    let cases: [(&str, &str); 10] = [
        ("porrt = 1\n", "未知のキー `porrt`"),
        ("host 127.0.0.1\n", "`key = value` の形になっていない"),
        ("[serve]\nport = 1\n", "セクション"),
        ("port = 1\nport = 2\n", "重複"),
        ("port = \"abc\"\n", "`port` は整数"),
        ("max_ctx = 2048.5\n", "未対応"),
        ("port = 65536\n", "0..=65535"),
        ("port = -1\n", "0 以上 65535 以下"),
        ("max_ctx = 0\n", "`max_ctx`"),
        ("kv_slots = 9\n", "0..=8"),
    ];

    for (body, want) in cases {
        let td = TmpDir::new("bad");
        let cfg = td.write("bad.toml", body);
        let o = denno(
            td.path(),
            &[],
            &[
                "serve-flash",
                "--print-config",
                "--config",
                cfg.to_str().unwrap(),
            ],
        );
        assert_failed_cleanly(&o, body);
        let e = stderr(&o);
        assert!(e.contains("bad.toml:"), "{body:?}: 行番号が無い:\n{e}");
        assert!(e.contains(want), "{body:?}: {want:?} が無い:\n{e}");
    }

    // 未知キーは有効なキー一覧と綴り候補まで出す。
    let td = TmpDir::new("typo");
    let cfg = td.write("typo.toml", "porrt = 1\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().unwrap(),
        ],
    );
    let e = stderr(&o);
    assert!(e.contains("もしかして: port"), "{e}");
    for key in KEYS {
        assert!(e.contains(key), "有効キー {key} が無い:\n{e}");
    }
}

#[test]
fn unreadable_config_path_exits_nonzero_without_panic() {
    let td = TmpDir::new("missing");
    let missing = td.path().join("nope.toml");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            missing.to_str().unwrap(),
        ],
    );
    assert_failed_cleanly(&o, "missing config");
    assert!(stderr(&o).contains("読めない"), "{}", stderr(&o));

    // ディレクトリを渡しても panic しない。
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            td.path().to_str().unwrap(),
        ],
    );
    assert_failed_cleanly(&o, "directory as config");
}

// ------------------------------- 6. CLI / env の不正値も非ゼロ

#[test]
fn invalid_cli_values_exit_nonzero_cleanly() {
    let td = TmpDir::new("clicli");
    // (引数, 終了コード, stderr の断片)
    let cases: [(&[&str], i32, &str); 8] = [
        (&["--port", "70000"], 2, "port"),
        (&["--port", "abc"], 2, "port"),
        (&["--port", "-1"], 2, "port"),
        (&["--max-ctx", "0"], 1, "max_ctx"),
        (&["--max-ctx", "-1"], 2, "max-ctx"),
        (&["--max-tokens", "0"], 1, "max_tokens"),
        (&["--kv-slots", "9"], 1, "kv_slots"),
        (&["--vram-budget", "bogus"], 1, "vram_budget"),
    ];

    for (args, code, want) in cases {
        let mut full = vec!["serve-flash", "--print-config"];
        full.extend_from_slice(args);
        let o = denno(td.path(), &[], &full);
        assert_failed_cleanly(&o, &format!("{args:?}"));
        assert_eq!(
            o.status.code(),
            Some(code),
            "{args:?}: 終了コード\nstderr:\n{}",
            stderr(&o)
        );
        assert!(
            stderr(&o).contains(want),
            "{args:?}: {want:?} が無い:\n{}",
            stderr(&o)
        );
    }

    // 空のモデル ID は拒否する (空のまま起動しない)。
    let o = denno(
        td.path(),
        &[],
        &["serve-flash", "--print-config", "--name", ""],
    );
    assert_failed_cleanly(&o, "empty name");
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains("--name"), "{}", stderr(&o));
}

#[test]
fn invalid_env_values_exit_nonzero_cleanly() {
    let td = TmpDir::new("envbad");
    let cases: [(&str, &str, &str); 4] = [
        ("DENNO_FLASH_PORT", "70000", "0..=65535"),
        ("DENNO_FLASH_PORT", "abc", "整数"),
        ("DENNO_FLASH_MAX_CTX", "0", "max_ctx"),
        ("DENNO_FLASH_MAX_TOKENS", "0", "max_tokens"),
    ];
    for (name, value, want) in cases {
        let o = denno(
            td.path(),
            &[(name, value)],
            &["serve-flash", "--print-config"],
        );
        assert_failed_cleanly(&o, &format!("{name}={value}"));
        assert_eq!(o.status.code(), Some(1), "{name}: stderr:\n{}", stderr(&o));
        assert!(
            stderr(&o).contains(want),
            "{name}={value}: {want:?} が無い:\n{}",
            stderr(&o)
        );
    }
}

#[test]
fn strict_env_unknown_key_aborts_without_printing_a_config() {
    let td = TmpDir::new("strict");
    // `--print-config` を付けない起動経路で strict の中断を固定する
    // (print-config は警告を出すだけで止まらない契約)。
    let o = denno(
        td.path(),
        &[("DENNO_FLASH_PORTT", "9000")],
        &["serve-flash", "--strict-env"],
    );
    assert_failed_cleanly(&o, "strict env");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("--strict-env"), "{e}");
    assert!(e.contains("DENNO_FLASH_PORTT"), "{e}");

    // print-config では同じ警告でも表示して終了 0 (値は出さない)。
    let o = denno(
        td.path(),
        &[("DENNO_FLASH_PORTT", "9000")],
        &["serve-flash", "--print-config", "--strict-env"],
    );
    assert_no_panic(&o, "strict env print-config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(!stdout(&o).is_empty());
}

// --------------------------- 7. API キーの値は本文に出ない

#[test]
fn api_key_values_are_never_printed_in_plain_text() {
    let td = TmpDir::new("secret");

    // 設定ファイルの未知キー `api_key` は値ごと伏せる。
    for (key, secret) in [
        ("api_key", SECRETS[0]),
        ("x-api-key", SECRETS[1]),
        ("auth_token", SECRETS[2]),
    ] {
        let cfg = td.write("secret.toml", &format!("{key} = \"{secret}\"\n"));
        let o = denno(
            td.path(),
            &[],
            &[
                "serve-flash",
                "--print-config",
                "--config",
                cfg.to_str().unwrap(),
            ],
        );
        assert_failed_cleanly(&o, key);
        assert_eq!(o.status.code(), Some(1), "{key}: stderr:\n{}", stderr(&o));
        let e = stderr(&o);
        assert!(e.contains(&format!("未知のキー `{key}`")), "{key}: {e}");
        assert!(!e.contains(secret), "{key}: 秘密値が漏れた:\n{e}");
        assert!(
            !stdout(&o).contains(secret),
            "{key}: 秘密値が stdout に漏れた"
        );
    }

    // env 経由の API キーは解決に使われず、本文にも値が出ない。
    let o = denno(
        td.path(),
        &[
            ("DENNO_API_KEYS", SECRETS[0]),
            ("DENNO_FLASH_API_KEY", SECRETS[1]),
        ],
        &["serve-flash", "--print-config"],
    );
    assert_no_panic(&o, "secret env print-config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let combined = format!("{}{}", stdout(&o), stderr(&o));
    assert_no_secret(&combined, "env api key");

    // 設定に書いた秘密値も、有効な設定全体の表示に混ざらない。
    let cfg = td.write(
        "ok.toml",
        &format!("dir = \"/m\"\napi_key = \"{}\"\n", SECRETS[2]),
    );
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().unwrap(),
        ],
    );
    assert_failed_cleanly(&o, "secret with valid dir");
    assert_no_secret(&stdout(&o), "valid dir + secret stdout");
    assert_no_secret(&stderr(&o), "valid dir + secret stderr");
}

// ------------------- 8. 出力の安定性 (同じ入力なら同じ本文)

#[test]
fn print_config_is_deterministic_for_the_same_inputs() {
    let td = TmpDir::new("det");
    let cfg = td.write("full.toml", FULL_BODY);
    let args = [
        "serve-flash",
        "--print-config",
        "--config",
        cfg.to_str().unwrap(),
    ];
    let a = denno(td.path(), &[], &args);
    let b = denno(td.path(), &[], &args);
    assert_eq!(a.status.code(), Some(0));
    assert_eq!(b.status.code(), Some(0));
    assert_eq!(stdout(&a), stdout(&b), "同じ入力で出力が変わった");
}
