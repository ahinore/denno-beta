//! task 2014: `denno doctor --json` のオフライン境界試験。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を隔離した env と cwd で起動し、
//! ネットワークも GPU も使わずに次を確かめる:
//!
//! 1. 出力が単一の妥当な JSON で、キー構造 (トップレベル / 各セクション /
//!    env entry) が既知の集合と一致し、同じ入力の 2 回実行で型構造が変わらない。
//! 2. `DENNO_*` の合成 env (ダミーの API key を含む) を渡しても、秘密の生値が
//!    stdout / stderr / テキスト出力のどこにも出ず、`<redacted>` に置き換わる。
//!    非秘密の許可名 (`DENNO_FLASH_MAX_TOKENS`) は値が出る。
//! 3. 実行が cwd と `--dir` にファイルを 1 つも作らない (読み取り専用の診断)。
//! 4. 空値 / 制御文字 / 引用符 / バックスラッシュ / 長い値 / 非 UTF-8 値でも
//!    panic せず、JSON として読める (テキストは 1 変数 1 行を保つ)。
//! 5. 存在しない `--dir`、ファイルを指す `--dir`、未知フラグでも panic せず、
//!    終了コードが定義済みの値 (1 / 2) になる。
//!
//! GPU 検出値はホスト依存なので、値ではなくキー集合と型だけを見る。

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
            "denno2014_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn as_path(&self) -> &Path {
        &self.path
    }

    fn as_str(&self) -> &str {
        self.path.to_str().expect("temp dir path is UTF-8")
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

/// `denno` を `dir` で最小 env 起動する。`env_clear` でホストの `DENNO_*` と
/// `LD_LIBRARY_PATH` を落とし、出力が親プロセスの env に左右されないようにする。
fn denno_in(dir: &Path, envs: &[(&str, OsString)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(dir);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn denno(envs: &[(&str, OsString)], args: &[&str]) -> Output {
    let td = TempDir::new("cwd");
    denno_in(td.as_path(), envs, args)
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

fn sorted_keys(v: &serde_json::Value) -> Vec<String> {
    let mut k: Vec<String> = v
        .as_object()
        .unwrap_or_else(|| panic!("not an object: {v}"))
        .keys()
        .cloned()
        .collect();
    k.sort_unstable();
    k
}

/// 値の「型構造」を正規化した文字列にする (値そのものは含めない)。
/// 同じ入力の 2 回実行で構造が揺れないことの比較に使う。
fn shape(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(_) => "bool".to_string(),
        serde_json::Value::Number(n) => {
            if n.is_u64() {
                "u64".to_string()
            } else if n.is_i64() {
                "i64".to_string()
            } else {
                "f64".to_string()
            }
        }
        serde_json::Value::String(_) => "string".to_string(),
        serde_json::Value::Array(a) => {
            let inner = a.first().map(shape).unwrap_or_default();
            format!("[{inner}]")
        }
        serde_json::Value::Object(m) => {
            let mut parts: Vec<String> =
                m.iter().map(|(k, x)| format!("{k}:{}", shape(x))).collect();
            parts.sort_unstable();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// `env` 一覧を key → (value, redacted) にする。
fn env_entries(v: &serde_json::Value) -> BTreeMap<String, (String, bool)> {
    let mut out = BTreeMap::new();
    for e in v["env"]["entries"]
        .as_array()
        .unwrap_or_else(|| panic!("env.entries not array: {}", v["env"]))
    {
        let key = e["key"].as_str().expect("key string").to_string();
        let value = e["value"].as_str().expect("value string").to_string();
        let redacted = e["redacted"].as_bool().expect("redacted bool");
        out.insert(key, (value, redacted));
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

/// ディレクトリ配下の全エントリを (相対パス, "dir" | "file:<len>") で返す。
/// 実行前後で比較すれば「書き込みが無い」ことをパス単位で言える。
fn snapshot(root: &Path) -> BTreeMap<String, String> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<String, String>) {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(_) => return,
        };
        for e in rd.flatten() {
            let p = e.path();
            let rel = p
                .strip_prefix(base)
                .expect("entry under base")
                .to_string_lossy()
                .to_string();
            match e.file_type() {
                Ok(t) if t.is_dir() => {
                    out.insert(rel, "dir".to_string());
                    walk(base, &p, out);
                }
                Ok(t) if t.is_file() => {
                    let len = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                    out.insert(rel, format!("file:{len}"));
                }
                _ => {
                    out.insert(rel, "other".to_string());
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn assert_no_panic(o: &Output) {
    let err = stderr(o);
    assert!(
        !err.contains("panicked at"),
        "denno panicked: code={:?}\n{err}",
        o.status.code()
    );
    assert!(
        !err.contains("RUST_BACKTRACE"),
        "backtrace marker in stderr:\n{err}"
    );
}

/// 合成 env: 秘密 6 種 + 非秘密 3 種。ダミー値は判別用の sentinel。
fn synthetic_env() -> Vec<(&'static str, OsString)> {
    vec![
        ("DENNO_API_KEY", os("dummy-2014-key-A")),
        ("DENNO_API_KEYS", os("dummy-2014-key-B,dummy-2014-key-C")),
        ("DENNO_SECRET", os("dummy-2014-secret-D")),
        ("DENNO_AUTH_TOKEN", os("dummy-2014-token-E")),
        ("DENNO_WEBHOOK_PASSWORD", os("dummy-2014-password-F")),
        ("DENNO_CUSTOM_KEY", os("dummy-2014-key-G")),
        ("DENNO_FLASH_MAX_TOKENS", os("512")),
        ("DENNO_MAX_CTX", os("8192")),
        ("DENNO_FLASH_PORT", os("18098")),
    ]
}

const SECRET_SENTINELS: [&str; 7] = [
    "dummy-2014-key-A",
    "dummy-2014-key-B",
    "dummy-2014-key-C",
    "dummy-2014-secret-D",
    "dummy-2014-token-E",
    "dummy-2014-password-F",
    "dummy-2014-key-G",
];

// ---------------------------------------------------------------------------
// 1. JSON の妥当性と決定的なキー構造
// ---------------------------------------------------------------------------

#[test]
fn json_output_is_single_valid_document_with_stable_shape() {
    let envs = synthetic_env();
    let td = TempDir::new("shape");
    let first = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    let second = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    for o in [&first, &second] {
        assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(o));
        assert_no_panic(o);
        assert!(o.stderr.is_empty(), "unexpected stderr:\n{}", stderr(o));
    }

    let v = parse_json(&first);
    let w = parse_json(&second);

    // トップレベルは既知の 8 セクションで固定。
    assert_eq!(
        sorted_keys(&v),
        vec![
            "cpu",
            "disk",
            "env",
            "fd_limits",
            "gpu",
            "memory",
            "model",
            "recommendations"
        ],
        "top-level sections changed: {v}"
    );

    // 各セクションのキー集合も固定 (追加・改名は自動化側の破壊)。
    assert_eq!(
        sorted_keys(&v["cpu"]),
        vec!["arch", "logical_cores", "physical_cores", "simd"],
        "cpu: {}",
        v["cpu"]
    );
    assert_eq!(
        sorted_keys(&v["memory"]),
        vec!["available_bytes", "total_bytes"],
        "memory: {}",
        v["memory"]
    );
    assert_eq!(
        sorted_keys(&v["gpu"]),
        vec![
            "cuda_driver",
            "gpu_devices",
            "level_zero_intel_driver",
            "level_zero_loader",
            "nvidia_kernel_driver"
        ],
        "gpu: {}",
        v["gpu"]
    );
    assert_eq!(
        sorted_keys(&v["model"]),
        vec![
            "dir",
            "expected_shards",
            "missing_shards",
            "ok",
            "shards",
            "total_bytes",
            "zero_byte_shards"
        ],
        "model: {}",
        v["model"]
    );
    assert_eq!(
        sorted_keys(&v["disk"]),
        vec!["available_bytes", "path", "total_bytes"],
        "disk: {}",
        v["disk"]
    );
    assert_eq!(
        sorted_keys(&v["fd_limits"]),
        vec!["hard", "hard_unlimited", "soft", "soft_unlimited"],
        "fd_limits: {}",
        v["fd_limits"]
    );
    assert_eq!(
        sorted_keys(&v["env"]),
        vec!["entries", "redacted_keys"],
        "env: {}",
        v["env"]
    );

    // entry のキーも固定で、key は必ず `DENNO_` 接頭辞。
    for e in v["env"]["entries"].as_array().expect("entries array") {
        assert_eq!(
            sorted_keys(e),
            vec!["key", "redacted", "value"],
            "env entry: {e}"
        );
        assert!(e["key"].as_str().unwrap_or("").starts_with("DENNO_"), "{e}");
        assert!(e["redacted"].is_boolean(), "{e}");
        assert!(e["value"].is_string(), "{e}");
    }

    // 型契約: null か u64 のどちらかで、負数や文字列は入らない。
    for (section, key) in [
        ("cpu", "physical_cores"),
        ("memory", "total_bytes"),
        ("memory", "available_bytes"),
        ("model", "expected_shards"),
        ("disk", "total_bytes"),
        ("disk", "available_bytes"),
        ("fd_limits", "soft"),
        ("fd_limits", "hard"),
    ] {
        let x = &v[section][key];
        assert!(
            x.is_u64() || x.is_null(),
            "{section}.{key} = {x} (expected u64 or null)"
        );
    }
    for (section, key) in [
        ("fd_limits", "soft_unlimited"),
        ("fd_limits", "hard_unlimited"),
    ] {
        assert!(
            v[section][key].is_boolean(),
            "{section}.{key} = {}",
            v[section][key]
        );
    }
    assert!(v["cpu"]["arch"].is_string(), "{}", v["cpu"]["arch"]);
    assert!(
        v["cpu"]["logical_cores"].is_u64(),
        "{}",
        v["cpu"]["logical_cores"]
    );
    for key in ["simd", "gpu_devices"] {
        let section = if key == "simd" { "cpu" } else { "gpu" };
        let a = v[section][key].as_array().expect("array");
        for x in a {
            assert!(x.is_string(), "{section}.{key} entry: {x}");
        }
    }
    for key in ["missing_shards", "zero_byte_shards", "shards"] {
        assert!(
            v["model"][key].is_array(),
            "model.{key}: {}",
            v["model"][key]
        );
    }
    assert!(v["model"]["ok"].is_boolean(), "{}", v["model"]["ok"]);
    for r in v["recommendations"]
        .as_array()
        .expect("recommendations array")
    {
        assert!(r.is_string(), "recommendation entry: {r}");
    }

    // 同じ入力なら型構造は完全に一致する (決定的)。値はメモリ空き等で揺れうる。
    assert_eq!(shape(&v), shape(&w), "shape is not deterministic");

    // env 一覧は key 昇順で、集合も一致する。
    let keys: Vec<String> = v["env"]["entries"]
        .as_array()
        .expect("entries array")
        .iter()
        .map(|e| e["key"].as_str().expect("key").to_string())
        .collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(keys, sorted, "env entries are not sorted by key");

    // 合成 env の非秘密キーが漏れなく載る。
    let entries = env_entries(&v);
    for key in [
        "DENNO_FLASH_MAX_TOKENS",
        "DENNO_MAX_CTX",
        "DENNO_FLASH_PORT",
    ] {
        assert!(entries.contains_key(key), "{key} missing: {entries:?}");
    }
}

// ---------------------------------------------------------------------------
// 2. 秘密の伏せ字
// ---------------------------------------------------------------------------

#[test]
fn secret_values_are_redacted_everywhere() {
    let envs = synthetic_env();
    let o = denno(&envs, &["doctor", "--json"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert_no_panic(&o);

    let raw_out = stdout(&o);
    let raw_err = stderr(&o);
    for s in SECRET_SENTINELS {
        assert!(
            !raw_out.contains(s),
            "secret leaked to stdout: {s}\n{raw_out}"
        );
        assert!(!raw_err.contains(s), "secret leaked to stderr: {s}");
    }

    let v = parse_json(&o);
    let entries = env_entries(&v);
    let secrets = [
        "DENNO_API_KEY",
        "DENNO_API_KEYS",
        "DENNO_SECRET",
        "DENNO_AUTH_TOKEN",
        "DENNO_WEBHOOK_PASSWORD",
        "DENNO_CUSTOM_KEY",
    ];
    for key in secrets {
        let (value, redacted) = entries
            .get(key)
            .unwrap_or_else(|| panic!("{key} missing from env list: {entries:?}"));
        assert_eq!(value, "<redacted>", "{key} value: {value}");
        assert!(*redacted, "{key} redacted=false");
    }

    // 非秘密は値をそのまま出す (伏せすぎて監査不能にしない)。
    for (key, want) in [
        ("DENNO_FLASH_MAX_TOKENS", "512"),
        ("DENNO_MAX_CTX", "8192"),
        ("DENNO_FLASH_PORT", "18098"),
    ] {
        let (value, redacted) = entries.get(key).expect("non-secret entry");
        assert_eq!(value, want, "{key}");
        assert!(!redacted, "{key} was redacted");
    }

    // redacted_keys は entries の redacted=true と一致し、昇順。
    let mut want_redacted: Vec<String> = entries
        .iter()
        .filter(|(_, (_, r))| *r)
        .map(|(k, _)| k.clone())
        .collect();
    want_redacted.sort_unstable();
    let got_redacted = redacted_keys(&v);
    assert_eq!(got_redacted, want_redacted, "redacted_keys mismatch");
    let want: Vec<String> = [
        "DENNO_API_KEY",
        "DENNO_API_KEYS",
        "DENNO_AUTH_TOKEN",
        "DENNO_CUSTOM_KEY",
        "DENNO_SECRET",
        "DENNO_WEBHOOK_PASSWORD",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(got_redacted, want, "unexpected redacted key set");

    // テキストモードでも生値は出ず、伏せ字とマークが出る。
    let t = stdout(&denno(&envs, &["doctor"]));
    for s in SECRET_SENTINELS {
        assert!(!t.contains(s), "secret leaked to text output: {s}\n{t}");
    }
    assert!(
        t.contains("DENNO_API_KEY=<redacted>"),
        "no redaction mark:\n{t}"
    );
    assert!(t.contains("(値は非表示)"), "no redaction note:\n{t}");
    assert!(
        t.contains("DENNO_MAX_CTX=8192"),
        "non-secret value missing:\n{t}"
    );
}

// ---------------------------------------------------------------------------
// 3. ファイルを書かない
// ---------------------------------------------------------------------------

#[test]
fn doctor_creates_no_files_in_cwd_or_model_dir() {
    let cwd = TempDir::new("cwd_ro");
    let model = TempDir::new("model_ro");
    model.write("solo.gguf", b"gguf-bytes");
    model.write("notes.txt", b"not a shard");

    let cwd_before = snapshot(cwd.as_path());
    let model_before = snapshot(model.as_path());
    assert_eq!(cwd_before.len(), 0, "temp cwd must start empty");

    // --dir 無し: cwd がディスク検査対象になる。cwd に何も作らない。
    let o = denno_in(cwd.as_path(), &[], &["doctor", "--json"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert_no_panic(&o);
    let v = parse_json(&o);
    assert_eq!(v["disk"]["path"], cwd.as_str(), "{}", v["disk"]);
    assert_eq!(
        snapshot(cwd.as_path()),
        cwd_before,
        "cwd changed after doctor"
    );

    // --dir 有り: モデルディレクトリも読むだけで、書き込みは無い。
    let o = denno_in(
        cwd.as_path(),
        &[("DENNO_FLASH_DIR", os(model.as_str()))],
        &["doctor", "--json", "--dir", model.as_str()],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert_no_panic(&o);
    let v = parse_json(&o);
    assert_eq!(v["model"]["dir"], model.as_str(), "{}", v["model"]);
    assert_eq!(snapshot(model.as_path()), model_before, "model dir changed");
    assert_eq!(
        snapshot(cwd.as_path()),
        cwd_before,
        "cwd changed after doctor --dir"
    );
}

// ---------------------------------------------------------------------------
// 4. 変な env 値でも panic しない
// ---------------------------------------------------------------------------

#[test]
fn weird_env_values_stay_valid_json_and_text() {
    let long_value = "L".repeat(8192);
    let td = TempDir::new("weird");
    let envs: Vec<(&str, OsString)> = vec![
        ("DENNO_EMPTY", os("")),
        ("DENNO_CONTROL", os("a\nb\tc\rd")),
        ("DENNO_QUOTED", os(r#"he said "hi" \ bye"#)),
        ("DENNO_UNICODE", os("模型-値-2014")),
        ("DENNO_LONG", OsString::from(long_value.clone())),
        ("DENNO_LEADING_SPACE", os("  padded  ")),
        ("DENNO_API_KEY", os("dummy-weird-key")),
    ];
    let o = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert_no_panic(&o);
    let v = parse_json(&o);
    let entries = env_entries(&v);

    assert_eq!(entries.get("DENNO_EMPTY").expect("empty").0, "");
    assert_eq!(
        entries.get("DENNO_CONTROL").expect("control").0,
        "a\nb\tc\rd",
        "JSON must preserve the value verbatim"
    );
    assert_eq!(
        entries.get("DENNO_QUOTED").expect("quoted").0,
        r#"he said "hi" \ bye"#
    );
    assert_eq!(
        entries.get("DENNO_UNICODE").expect("unicode").0,
        "模型-値-2014"
    );
    assert_eq!(
        entries.get("DENNO_LONG").expect("long").0.len(),
        8192,
        "long value truncated"
    );
    assert_eq!(
        entries.get("DENNO_LEADING_SPACE").expect("space").0,
        "  padded  "
    );
    assert_eq!(
        entries.get("DENNO_API_KEY").expect("secret").0,
        "<redacted>"
    );
    assert!(!stdout(&o).contains("dummy-weird-key"), "secret leaked");

    // テキスト出力は制御文字を空白へ潰し、1 変数 1 行を保つ。
    let t = stdout(&denno_in(td.as_path(), &envs, &["doctor"]));
    let control_lines: Vec<&str> = t
        .lines()
        .filter(|l| l.trim_start().starts_with("DENNO_CONTROL="))
        .collect();
    assert_eq!(control_lines.len(), 1, "control chars split the line:\n{t}");
    assert!(
        control_lines[0].ends_with("=a b c d"),
        "{:?}",
        control_lines[0]
    );
    // 生値の改行断片が単独行として現れない
    assert!(!t.lines().any(|l| l == "b"), "raw newline leaked:\n{t}");
}

#[cfg(unix)]
#[test]
fn non_utf8_env_value_does_not_panic() {
    use std::os::unix::ffi::OsStringExt;
    let td = TempDir::new("nonutf8");
    let bad = OsString::from_vec(vec![b'x', 0xff, 0xfe, b'y']);
    let o = denno_in(
        td.as_path(),
        &[
            ("DENNO_RAW_BYTES", bad),
            ("DENNO_API_KEY", os("dummy-nonutf8-key")),
        ],
        &["doctor", "--json"],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert_no_panic(&o);
    let v = parse_json(&o);
    let entries = env_entries(&v);
    let (value, redacted) = entries.get("DENNO_RAW_BYTES").expect("entry");
    assert!(!redacted, "non-secret key was redacted");
    // lossy 変換なので U+FFFD になるが、JSON としては読める。
    assert!(
        value.contains('\u{FFFD}'),
        "lossy replacement missing: {value:?}"
    );
    assert_eq!(
        entries.get("DENNO_API_KEY").expect("secret").0,
        "<redacted>"
    );
    assert!(!stdout(&o).contains("dummy-nonutf8-key"), "secret leaked");
}

// ---------------------------------------------------------------------------
// 5. 異常入力の終了コード (panic しない)
// ---------------------------------------------------------------------------

#[test]
fn missing_dir_and_bad_flags_exit_without_panic() {
    let td = TempDir::new("errors");
    let missing = td.as_path().join("no-such-dir-2014");

    // 存在しない --dir: レポートを出さず非 0。
    let o = denno_in(
        td.as_path(),
        &[],
        &["doctor", "--json", "--dir", missing.to_str().unwrap()],
    );
    assert_no_panic(&o);
    assert_ne!(o.status.code(), Some(0), "missing dir must fail");
    assert_eq!(
        o.status.code(),
        Some(1),
        "unexpected exit: {:?}",
        o.status.code()
    );
    assert!(
        stdout(&o).trim().is_empty(),
        "partial report emitted:\n{}",
        stdout(&o)
    );
    assert!(!stderr(&o).trim().is_empty(), "no error message");

    // ファイルを指す --dir: read_dir が失敗するだけ。panic しない。
    let file = td.write("not_a_dir.gguf", b"gguf");
    let o = denno_in(
        td.as_path(),
        &[],
        &["doctor", "--json", "--dir", file.to_str().unwrap()],
    );
    assert_no_panic(&o);
    assert_eq!(
        o.status.code(),
        Some(1),
        "unexpected exit: {:?}",
        o.status.code()
    );
    assert!(
        stdout(&o).trim().is_empty(),
        "partial report emitted:\n{}",
        stdout(&o)
    );

    // 未知フラグ: clap が使い方エラー (2) で終わる。
    let o = denno_in(td.as_path(), &[], &["doctor", "--definitely-not-a-flag"]);
    assert_no_panic(&o);
    assert_eq!(
        o.status.code(),
        Some(2),
        "clap usage exit changed: {:?}",
        o.status.code()
    );
    assert!(!stderr(&o).trim().is_empty(), "no usage message");

    // `doctor` の引数なしはテキストで成功する (--json は任意)。
    let o = denno_in(td.as_path(), &[], &["doctor"]);
    assert_no_panic(&o);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(
        stdout(&o).contains("[CPU]"),
        "text report missing:\n{}",
        stdout(&o)
    );

    // 失敗した実行もファイルを作らない。
    assert_eq!(snapshot(td.as_path()).len(), 1, "stray files in temp dir");
}
