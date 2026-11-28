//! task 2554: `denno doctor` のテキスト / `--json` 決定性、秘密の伏せ字、
//! env 隔離、副作用的なファイル生成ゼロの検証。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を `env_clear` した最小 env で起動し、
//! GPU もネットワークも使わずに次を確かめる:
//!
//! 1. 合成した `DENNO_*` env を渡したとき、`--json` は単一の妥当な JSON で、
//!    2 回実行してもトップレベルのキー順と全キーの出現順が一致する。
//! 2. テキスト出力も 2 回で一致する (メモリ空き・ディスク空きのような
//!    実行ごとに動く値だけを除いた「安定行」で比較する)。
//! 3. 秘密名の値は stdout / stderr / テキストのどこにも現れず、JSON では
//!    `<redacted>` + `redacted=true`、`redacted_keys` と一致する。
//!    非秘密の許可名は値をそのまま出す。
//! 4. env は隔離されている: 渡した `DENNO_*` だけが載り、`DENNO_` 以外の
//!    秘密名 (`AWS_SECRET_ACCESS_KEY` など) や親プロセスの env は載らない。
//! 5. 実行してもカレントにも `TMPDIR` にもファイルを 1 個も作らない。

use std::collections::BTreeMap;
use std::ffi::OsString;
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
            "denno2554_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn os(v: &str) -> OsString {
    OsString::from(v)
}

/// `denno` を `dir` で最小 env 起動する。`env_clear` で親プロセスの `DENNO_*`
/// や `LD_LIBRARY_PATH` を落とし、出力がホスト env に左右されないようにする。
fn denno_in(dir: &Path, tmp: &Path, envs: &[(&str, OsString)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(dir);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("TMPDIR", tmp);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn denno(envs: &[(&str, OsString)], args: &[&str]) -> Output {
    let td = TempDir::new("cwd");
    let tmp = TempDir::new("tmp");
    denno_in(td.as_path(), tmp.as_path(), envs, args)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn parse_json(o: &Output) -> serde_json::Value {
    let s = stdout(o);
    serde_json::from_str(&s).unwrap_or_else(|e| {
        panic!(
            "stdout is not a single JSON document: {e}\n--- stdout ---\n{s}\n--- stderr ---\n{}",
            stderr(o)
        )
    })
}

fn assert_clean_success(o: &Output) {
    let err = stderr(o);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{err}");
    assert!(!err.contains("panicked at"), "denno panicked:\n{err}");
    assert!(err.is_empty(), "unexpected stderr:\n{err}");
}

fn assert_text_is_plain(t: &str) {
    assert!(!t.contains('\r'), "CR in non-TTY text output:\n{t}");
    assert!(!t.contains("\u{1b}["), "ANSI escape in text output:\n{t}");
    assert!(t.ends_with('\n'), "text output does not end with a newline");
}

/// `"key":` の出現順を出力テキストから取り出す (文字列値の中は見ない)。
/// doctor の JSON のキーはすべて `[A-Za-z0-9_]+` を想定する。
fn key_order(raw: &str) -> Vec<String> {
    let b = raw.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'"' {
            i += 1;
            continue;
        }
        let start = i + 1;
        let mut j = start;
        let mut esc = false;
        while j < b.len() {
            let c = b[j];
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                break;
            }
            j += 1;
        }
        let token = &raw[start..j.min(raw.len())];
        let mut k = j + 1;
        while k < b.len() && (b[k] as char).is_ascii_whitespace() {
            k += 1;
        }
        if k < b.len() && b[k] == b':' && !token.is_empty() {
            out.push(token.to_string());
        }
        i = j + 1;
    }
    out
}

/// ルート直下 (depth 1) のキーだけを出現順に返す。
fn top_level_key_order(raw: &str) -> Vec<String> {
    let b = raw.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => {
                let start = i + 1;
                let mut j = start;
                let mut esc = false;
                while j < b.len() {
                    let c = b[j];
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        break;
                    }
                    j += 1;
                }
                let mut k = j + 1;
                while k < b.len() && (b[k] as char).is_ascii_whitespace() {
                    k += 1;
                }
                if depth == 1 && k < b.len() && b[k] == b':' {
                    out.push(raw[start..j.min(raw.len())].to_string());
                }
                i = j + 1;
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    out
}

/// env 一覧を key -> (value, redacted) にする。
fn env_entries(v: &serde_json::Value) -> BTreeMap<String, (String, bool)> {
    let mut out = BTreeMap::new();
    for e in v["env"]["entries"]
        .as_array()
        .unwrap_or_else(|| panic!("env.entries not array: {}", v["env"]))
    {
        let key = e["key"].as_str().expect("key string").to_string();
        let value = e["value"].as_str().expect("value string").to_string();
        let redacted = e["redacted"].as_bool().expect("redacted bool");
        assert!(
            out.insert(key.clone(), (value, redacted)).is_none(),
            "duplicate env key {key}"
        );
    }
    out
}

fn redacted_keys(v: &serde_json::Value) -> Vec<String> {
    v["env"]["redacted_keys"]
        .as_array()
        .expect("redacted_keys array")
        .iter()
        .map(|x| x.as_str().expect("redacted key string").to_string())
        .collect()
}

/// テキスト出力の env 行 (`  KEY=VALUE...`) を key -> 値本文にする。
fn text_env_lines(t: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in t.lines() {
        let Some(rest) = line.strip_prefix("  DENNO_") else {
            continue;
        };
        let Some((key, value)) = rest.split_once('=') else {
            continue;
        };
        out.insert(format!("DENNO_{key}"), value.to_string());
    }
    out
}

/// 実行ごとに動きうる行 (メモリ/ディスクの空き、GiB 表記の推奨) を落とした
/// 「安定行」だけを返す。決定性の比較はこの上で行う。
fn stable_text_lines(t: &str) -> Vec<String> {
    t.lines()
        .filter(|l| {
            let volatile = l.contains("空き (available)")
                || l.starts_with("  空き            ")
                || l.starts_with("  搭載            ")
                || l.starts_with("  - ")
                || l.starts_with("  上限 (soft)")
                || l.starts_with("  上限 (hard)");
            !volatile
        })
        .map(|l| l.to_string())
        .collect()
}

/// ディレクトリ配下の全エントリ (相対パス, 種別) を昇順で返す。
fn snapshot(root: &Path) -> Vec<(String, &'static str)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, &'static str)>) {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(_) => return,
        };
        for e in rd.flatten() {
            let p = e.path();
            let rel = p
                .strip_prefix(root)
                .map(|x| x.to_string_lossy().to_string())
                .unwrap_or_default();
            let kind = match e.file_type() {
                Ok(ft) if ft.is_dir() => "dir",
                Ok(ft) if ft.is_symlink() => "link",
                _ => "file",
            };
            out.push((rel, kind));
            if kind == "dir" {
                walk(root, &p, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

// 合成 env: 秘密 10 本 (sentinel は互いに部分文字列にならない) と可視 3 本。
const SECRET_ENVS: [(&str, &str); 10] = [
    ("DENNO_API_KEY", "s2554-tok-api"),
    ("DENNO_API_KEYS", "s2554-akeys-a,s2554-akeys-b"),
    ("DENNO_HF_TOKEN", "s2554-htok"),
    ("DENNO_DB_PASSWORD", "s2554-dbpw"),
    ("DENNO_CLIENT_SECRET", "s2554-csec"),
    ("DENNO_WEBHOOK_KEY_FILE", "s2554-whkf"),
    ("DENNO_CUSTOM_SUFFIX_KEY", "s2554-csk"),
    ("DENNO_API-KEY", "s2554-hyapi"),
    ("DENNO_DB-PASSWORD", "s2554-hydb"),
    ("DENNO_X-SECRET-TOKEN", "s2554-hysec"),
];

const VISIBLE_ENVS: [(&str, &str); 3] = [
    ("DENNO_FLASH_MAX_TOKENS", "512"),
    ("DENNO_MAX_TOKENS", "256"),
    ("DENNO_FLASH_PORT", "18098"),
];

/// `DENNO_` で始まらない秘密名。doctor の env 一覧には載ってはいけない。
const FOREIGN_SECRETS: [(&str, &str); 4] = [
    ("AWS_SECRET_ACCESS_KEY", "s2554-aws"),
    ("GITHUB_TOKEN", "s2554-ghtok"),
    ("OPENAI_API_KEY", "s2554-oai"),
    ("SSH_AUTH_SOCK", "/nonexistent/s2554-agent.sock"),
];

fn synthetic_env() -> Vec<(&'static str, OsString)> {
    let mut v: Vec<(&'static str, OsString)> =
        SECRET_ENVS.iter().map(|(k, val)| (*k, os(val))).collect();
    v.extend(VISIBLE_ENVS.iter().map(|(k, val)| (*k, os(val))));
    v
}

// ---------------------------------------------------------------------------
// 1. JSON の妥当性と決定性
// ---------------------------------------------------------------------------

#[test]
fn json_is_valid_and_deterministic() {
    let envs = synthetic_env();
    let td = TempDir::new("json-cwd");
    let tmp = TempDir::new("json-tmp");
    let first = denno_in(td.as_path(), tmp.as_path(), &envs, &["doctor", "--json"]);
    let second = denno_in(td.as_path(), tmp.as_path(), &envs, &["doctor", "--json"]);
    assert_clean_success(&first);
    assert_clean_success(&second);

    let v = parse_json(&first);
    let w = parse_json(&second);
    let raw1 = stdout(&first);
    let raw2 = stdout(&second);

    // トップレベルのキー順は構造体の定義順で固定。
    let want_top = [
        "cpu",
        "memory",
        "gpu",
        "model",
        "disk",
        "fd_limits",
        "env",
        "recommendations",
    ];
    assert_eq!(
        top_level_key_order(&raw1),
        want_top.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        "top-level key order changed:\n{raw1}"
    );
    // 全階層のキー出現順が 2 回で一致する。
    assert_eq!(
        key_order(&raw1),
        key_order(&raw2),
        "key order is not deterministic"
    );

    // 実行ごとに動く値 (メモリ/ディスクの空き) 以外は完全一致。
    assert_eq!(v["cpu"], w["cpu"], "cpu differs between runs");
    assert_eq!(v["model"], w["model"], "model differs between runs");
    assert_eq!(v["fd_limits"], w["fd_limits"], "fd_limits differ");
    assert_eq!(v["env"], w["env"], "env differs between runs");
    assert_eq!(
        v["memory"]["total_bytes"], w["memory"]["total_bytes"],
        "memory total differs"
    );
    assert_eq!(
        v["disk"]["total_bytes"], w["disk"]["total_bytes"],
        "disk total differs"
    );
    assert_eq!(v["disk"]["path"], w["disk"]["path"], "disk path differs");
    assert!(v["memory"]["available_bytes"].is_u64() || v["memory"]["available_bytes"].is_null());
    assert!(v["disk"]["available_bytes"].is_u64() || v["disk"]["available_bytes"].is_null());

    // 単一ドキュメント + 末尾改行 1 個、CR なし。
    assert!(raw1.ends_with("}\n"), "missing trailing newline:\n{raw1}");
    assert!(!raw1.contains('\r'), "CR in JSON output");
}

// ---------------------------------------------------------------------------
// 2. テキスト出力の決定性
// ---------------------------------------------------------------------------

#[test]
fn text_output_is_stable_across_runs() {
    let envs = synthetic_env();
    let td = TempDir::new("text-cwd");
    let tmp = TempDir::new("text-tmp");
    let first = denno_in(td.as_path(), tmp.as_path(), &envs, &["doctor"]);
    let second = denno_in(td.as_path(), tmp.as_path(), &envs, &["doctor"]);
    assert_clean_success(&first);
    assert_clean_success(&second);

    let t1 = stdout(&first);
    let t2 = stdout(&second);
    assert_text_is_plain(&t1);
    assert_text_is_plain(&t2);

    // セクション見出しの並びは固定。
    let headers: Vec<&str> = t1
        .lines()
        .filter(|l| l.starts_with('[') && l.ends_with(']'))
        .collect();
    assert_eq!(
        headers,
        vec![
            "[CPU]",
            "[メモリ]",
            "[ディスク]",
            "[ファイル記述子]",
            "[GPU]",
            "[モデル]",
            "[環境変数 (DENNO_*)]",
            "[推奨]",
        ],
        "text sections changed:\n{t1}"
    );

    // 動く値を除けば 2 回で同一。env セクションは丸ごと同一であること。
    assert_eq!(
        stable_text_lines(&t1),
        stable_text_lines(&t2),
        "text output is not deterministic:\n--- run1 ---\n{t1}\n--- run2 ---\n{t2}"
    );
    assert_eq!(
        text_env_lines(&t1),
        text_env_lines(&t2),
        "env text section differs between runs"
    );

    // テキストと JSON の env は同じ key 集合。
    let oj = denno_in(td.as_path(), tmp.as_path(), &envs, &["doctor", "--json"]);
    assert_clean_success(&oj);
    let v = parse_json(&oj);
    let json_keys: Vec<String> = env_entries(&v).keys().cloned().collect();
    let text_keys: Vec<String> = text_env_lines(&t1).keys().cloned().collect();
    assert_eq!(json_keys, text_keys, "text/JSON env key sets differ");
}

// ---------------------------------------------------------------------------
// 3. 秘密の伏せ字
// ---------------------------------------------------------------------------

#[test]
fn secrets_are_redacted_in_text_and_json() {
    let envs = synthetic_env();
    let oj = denno(&envs, &["doctor", "--json"]);
    let ot = denno(&envs, &["doctor"]);
    assert_clean_success(&oj);
    assert_clean_success(&ot);

    let raw_out = stdout(&oj);
    let raw_err = stderr(&oj);
    let t = stdout(&ot);
    for (name, sentinel) in SECRET_ENVS {
        assert!(
            !raw_out.contains(sentinel),
            "{name} leaked to stdout:\n{raw_out}"
        );
        assert!(!raw_err.contains(sentinel), "{name} leaked to stderr");
        assert!(!t.contains(sentinel), "{name} leaked to text:\n{t}");
    }

    let v = parse_json(&oj);
    let entries = env_entries(&v);
    for (name, _) in SECRET_ENVS {
        let (value, redacted) = entries
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from env list: {entries:?}"));
        assert_eq!(value, "<redacted>", "{name} value not redacted");
        assert!(*redacted, "{name} redacted=false");
    }

    // redacted_keys は entries の redacted=true と完全一致 (昇順)。
    let mut want: Vec<String> = entries
        .iter()
        .filter(|(_, (_, r))| *r)
        .map(|(k, _)| k.clone())
        .collect();
    want.sort();
    assert_eq!(redacted_keys(&v), want, "redacted_keys mismatch");

    // テキスト側も同じ伏せ字 + 注記。
    let lines = text_env_lines(&t);
    for (name, _) in SECRET_ENVS {
        let line = lines
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from text env lines:\n{t}"));
        assert!(
            line.starts_with("<redacted>") && line.contains("(値は非表示)"),
            "{name} text line: {line}"
        );
    }
    assert_eq!(
        t.matches("(値は非表示)").count(),
        SECRET_ENVS.len(),
        "redaction marks:\n{t}"
    );

    // 非秘密の許可名は値をそのまま出す (JSON とテキスト両方)。
    for (name, want_value) in VISIBLE_ENVS {
        let (value, redacted) = entries
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing: {entries:?}"));
        assert_eq!(value, want_value, "{name} value");
        assert!(!redacted, "{name} was redacted");
        let line = lines
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from text:\n{t}"));
        assert!(
            line.starts_with(want_value) && !line.contains("(値は非表示)"),
            "{name} text line: {line}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. env 隔離
// ---------------------------------------------------------------------------

#[test]
fn env_is_isolated_to_explicitly_passed_denno_vars() {
    let mut envs = synthetic_env();
    envs.extend(FOREIGN_SECRETS.iter().map(|(k, val)| (*k, os(val))));
    let oj = denno(&envs, &["doctor", "--json"]);
    assert_clean_success(&oj);
    let v = parse_json(&oj);
    let entries = env_entries(&v);

    // 載るのは明示的に渡した `DENNO_*` だけ。親プロセスやホストの env は
    // `env_clear` で落ちているので、件数も key 集合も完全一致する。
    let mut want: Vec<String> = SECRET_ENVS
        .iter()
        .chain(VISIBLE_ENVS.iter())
        .map(|(k, _)| k.to_string())
        .collect();
    want.sort();
    let got: Vec<String> = entries.keys().cloned().collect();
    assert_eq!(got, want, "env list is not isolated to passed DENNO_* vars");

    // `DENNO_` 以外の秘密名は一覧に載らない (prefix フィルタ)。
    for (name, sentinel) in FOREIGN_SECRETS {
        assert!(
            !entries.contains_key(name),
            "{name} must not appear in the DENNO_* list"
        );
        assert!(
            !stdout(&oj).contains(sentinel),
            "{name} value leaked to stdout"
        );
    }

    // `DENNO_*` が 1 本も無ければ entries は空 (ホスト env を拾わない)。
    let empty = denno(&[], &["doctor", "--json"]);
    assert_clean_success(&empty);
    let ev = parse_json(&empty);
    assert_eq!(
        ev["env"]["entries"].as_array().map(Vec::len),
        Some(0),
        "host DENNO_* env leaked into an isolated run"
    );
    assert_eq!(ev["env"]["redacted_keys"].as_array().map(Vec::len), Some(0));
}

// ---------------------------------------------------------------------------
// 5. 余計なファイルを作らない
// ---------------------------------------------------------------------------

#[test]
fn doctor_creates_no_stray_files() {
    let envs = synthetic_env();
    let td = TempDir::new("stray-cwd");
    let tmp = TempDir::new("stray-tmp");
    // 比較対象を空でない状態から始める (doctor が既存ファイルを消さないことも見る)。
    std::fs::write(td.as_path().join("keep.txt"), b"keep").expect("write keep");
    std::fs::create_dir_all(td.as_path().join("sub")).expect("mkdir sub");

    let before_cwd = snapshot(td.as_path());
    let before_tmp = snapshot(tmp.as_path());

    let oj = denno_in(td.as_path(), tmp.as_path(), &envs, &["doctor", "--json"]);
    let ot = denno_in(td.as_path(), tmp.as_path(), &envs, &["doctor"]);
    assert_clean_success(&oj);
    assert_clean_success(&ot);

    assert_eq!(
        snapshot(td.as_path()),
        before_cwd,
        "doctor created/removed files in the working directory"
    );
    assert_eq!(
        snapshot(tmp.as_path()),
        before_tmp,
        "doctor created/removed files in TMPDIR"
    );
    assert_eq!(
        std::fs::read(td.as_path().join("keep.txt")).expect("read keep"),
        b"keep",
        "doctor modified an existing file"
    );
}
