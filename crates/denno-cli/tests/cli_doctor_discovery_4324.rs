//! task 4324: denno-cli のモデル探索・GGUF パス解決・壊れ/空/切り詰め GGUF の
//! 扱い・`denno doctor` の出力契約を実バイナリ (`CARGO_BIN_EXE_denno`) で黒箱監査する。
//!
//! GPU もネットワークも使わない。すべて tempdir 上で決定的に動く。
//!
//! 確かめること:
//! 1. 壊れた / 空 / 切り詰めの `.gguf` がモデルディレクトリにあっても、
//!    `doctor` (text/json) と `inspect` は panic しない。
//! 2. 存在しない / ディレクトリでない / 読めないモデルパスは、panic backtrace を
//!    出さず、非 0 終了 + 原因を名指しする stderr を返す。
//! 3. `doctor` の JSON / text 出力は妥当なスキーマで、`API_KEY` / `TOKEN` /
//!    `SECRET` 系の canary を一切漏らさない (非 `DENNO_` の key 名も出さない)。
//! 4. モデル探索 (`models`) とパス解決 (空白 / 非 UTF-8 / シンボリックリンク /
//!    分割シャード命名 `00001-of-00003`) が決定的に動く。
//!
//! 既存のアサーションは変更しない。このファイルは追加のみ。

use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// tempdir / プロセス起動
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
            "denno4324_{}_{}_{}_{}",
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
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir parent");
        }
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn mkdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::create_dir_all(&p).expect("mkdir");
        p
    }

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // 0o000 に落としたディレクトリ/ファイルも消せるように戻す。
        fn restore(p: &Path) {
            let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755));
            if let Ok(rd) = std::fs::read_dir(p) {
                for e in rd.flatten() {
                    let c = e.path();
                    let _ = std::fs::set_permissions(&c, std::fs::Permissions::from_mode(0o755));
                }
            }
        }
        restore(&self.path);
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// `denno` を最小 env (`PATH` だけ) で `dir` から起動する。ホストの `DENNO_*`
/// / `HOME` / `LD_LIBRARY_PATH` は `env_clear` で落とし、出力を親 env から切り離す。
fn denno_in(dir: &Path, envs: &[(&str, OsString)], args: &[&OsStr]) -> Output {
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

fn args(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

fn run(dir: &Path, list: &[&str]) -> Output {
    let owned = args(list);
    let refs: Vec<&OsStr> = owned.iter().map(|s| s.as_os_str()).collect();
    denno_in(dir, &[], &refs)
}

fn run_env(dir: &Path, envs: &[(&str, OsString)], list: &[&str]) -> Output {
    let owned = args(list);
    let refs: Vec<&OsStr> = owned.iter().map(|s| s.as_os_str()).collect();
    denno_in(dir, envs, &refs)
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
            "stdout is not a single valid JSON document: {e}\n--- stdout ---\n{s}\n--- stderr ---\n{}",
            stderr(o)
        )
    })
}

fn assert_no_panic(o: &Output, what: &str) {
    assert_ne!(
        o.status.code(),
        Some(101),
        "{what}: panicked (exit 101)\nstderr:\n{}",
        stderr(o)
    );
    let err = stderr(o);
    assert!(
        !err.contains("panicked at"),
        "{what}: panic in stderr:\n{err}"
    );
    assert!(
        !err.contains("stack backtrace"),
        "{what}: backtrace leaked to stderr:\n{err}"
    );
}

fn assert_fails_cleanly(o: &Output, what: &str, code: i32) {
    assert_no_panic(o, what);
    assert_eq!(
        o.status.code(),
        Some(code),
        "{what}: expected exit {code}, got {:?}\nstderr:\n{}",
        o.status.code(),
        stderr(o)
    );
    assert!(
        !stderr(o).trim().is_empty(),
        "{what}: failure must explain itself on stderr"
    );
}

fn skip_if_root() -> bool {
    // SAFETY: `geteuid` は引数も副作用も無い単純な libc 呼び出し。
    unsafe { libc::geteuid() == 0 }
}

// ---------------------------------------------------------------------------
// 合成 GGUF
// ---------------------------------------------------------------------------

enum Kv<'a> {
    Str(&'a str),
    U32(u32),
    StrArr(&'a [String]),
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

fn gguf_bytes(kvs: &[(&str, Kv)], tensor_count: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(0x4655_4747u32.to_le_bytes()); // "GGUF"
    b.extend(3u32.to_le_bytes()); // version 3
    b.extend(tensor_count.to_le_bytes());
    b.extend((kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        w_str(&mut b, k);
        match v {
            Kv::Str(s) => {
                b.extend(GT_STRING.to_le_bytes());
                w_str(&mut b, s);
            }
            Kv::U32(x) => {
                b.extend(GT_U32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Kv::StrArr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_STRING.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    w_str(&mut b, it);
                }
            }
        }
    }
    b
}

/// ヘッダだけで tensor 0 / kv 0 の妥当な GGUF (inspect が成功する最小形)。
fn valid_min_gguf() -> Vec<u8> {
    gguf_bytes(&[], 0)
}

/// `denno info` が config.json 無しで次元を読める GGUF。
fn dims_gguf() -> Vec<u8> {
    let tokens = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen3")),
        ("qwen3.block_count", Kv::U32(5)),
        ("qwen3.embedding_length", Kv::U32(64)),
        ("qwen3.context_length", Kv::U32(2048)),
        ("tokenizer.ggml.tokens", Kv::StrArr(&tokens)),
    ];
    gguf_bytes(&kvs, 0)
}

// ---------------------------------------------------------------------------
// 1. 壊れ / 空 / 切り詰め GGUF: doctor は panic しない
// ---------------------------------------------------------------------------

#[test]
fn doctor_corrupt_gguf_dir_no_panic_and_json_valid() {
    let td = TempDir::new("doc_corrupt");
    let dir = td.mkdir("models");
    std::fs::write(dir.join("bad_magic.gguf"), b"NOTGGUF-not-a-model").expect("write");
    std::fs::write(dir.join("truncated.gguf"), b"GG").expect("write");
    std::fs::write(dir.join("random.gguf"), [0u8; 33]).expect("write");

    let dir_s = dir.to_str().expect("utf8").to_string();
    let text = run(td.as_path(), &["doctor", "--dir", &dir_s]);
    assert_no_panic(&text, "doctor corrupt text");
    assert_eq!(
        text.status.code(),
        Some(0),
        "non-empty single GGUF files should pass the shard check\nstderr:\n{}",
        stderr(&text)
    );

    let js = run(td.as_path(), &["doctor", "--json", "--dir", &dir_s]);
    assert_no_panic(&js, "doctor corrupt json");
    let v = parse_json(&js);
    let model = v.get("model").expect("model section");
    let shards = model
        .get("shards")
        .and_then(|s| s.as_array())
        .expect("model.shards array");
    let names: Vec<&str> = shards
        .iter()
        .filter_map(|s| s.get("name").and_then(|n| n.as_str()))
        .collect();
    assert_eq!(
        names,
        vec!["bad_magic.gguf", "random.gguf", "truncated.gguf"],
        "corrupt files must still be listed deterministically"
    );
    for s in shards {
        assert!(s.get("bytes").and_then(|b| b.as_u64()).is_some());
    }
    assert_eq!(model.get("ok").and_then(|b| b.as_bool()), Some(true));
}

#[test]
fn doctor_empty_gguf_reports_zero_byte_and_exits_nonzero() {
    let td = TempDir::new("doc_empty");
    let dir = td.mkdir("models");
    std::fs::write(dir.join("empty.gguf"), b"").expect("write");
    let dir_s = dir.to_str().expect("utf8").to_string();

    let js = run(td.as_path(), &["doctor", "--json", "--dir", &dir_s]);
    assert_fails_cleanly(&js, "doctor empty gguf", 1);
    // 失敗してもレポートは stdout に残る (自動化が読める)。
    let v = parse_json(&js);
    let model = v.get("model").expect("model section");
    let zero: Vec<&str> = model
        .get("zero_byte_shards")
        .and_then(|z| z.as_array())
        .expect("zero_byte_shards")
        .iter()
        .filter_map(|x| x.as_str())
        .collect();
    assert_eq!(zero, vec!["empty.gguf"]);
    assert_eq!(model.get("ok").and_then(|b| b.as_bool()), Some(false));
    assert!(
        stderr(&js).contains("0 バイト 1"),
        "stderr must summarize the zero-byte shard\nstderr:\n{}",
        stderr(&js)
    );
}

#[test]
fn doctor_truncated_gguf_does_not_panic() {
    let td = TempDir::new("doc_trunc");
    let dir = td.mkdir("models");
    // マジックだけの切り詰めファイル (パースすれば EOF になるが doctor は大きさしか見ない)。
    std::fs::write(dir.join("m-00001-of-00001.gguf"), b"GGUF").expect("write");
    let dir_s = dir.to_str().expect("utf8").to_string();

    let text = run(td.as_path(), &["doctor", "--dir", &dir_s]);
    assert_no_panic(&text, "doctor truncated");
    assert_eq!(text.status.code(), Some(0), "{}", stderr(&text));
    assert!(
        stdout(&text).contains("状態            OK"),
        "truncated-but-nonempty shard should not be flagged by doctor\n{}",
        stdout(&text)
    );
}

// ---------------------------------------------------------------------------
// 2. 存在しない / ファイル / 読めないモデルパス: 明確な非 0 + stderr
// ---------------------------------------------------------------------------

#[test]
fn doctor_missing_dir_clean_error() {
    let td = TempDir::new("doc_missing");
    let missing = td.as_path().join("no_such_model_dir_4324");
    let missing_s = missing.to_str().expect("utf8").to_string();
    let o = run(td.as_path(), &["doctor", "--dir", &missing_s]);
    assert_fails_cleanly(&o, "doctor missing dir", 1);
    let err = stderr(&o);
    assert!(
        err.contains("を読めない") && err.contains("no_such_model_dir_4324"),
        "stderr must name the unreadable path\nstderr:\n{err}"
    );
}

#[test]
fn doctor_dir_is_regular_file_clean_error() {
    let td = TempDir::new("doc_file_dir");
    let file = td.write("model.gguf", b"GGUF");
    let file_s = file.to_str().expect("utf8").to_string();
    let o = run(td.as_path(), &["doctor", "--dir", &file_s]);
    assert_fails_cleanly(&o, "doctor --dir file", 1);
    assert!(
        stderr(&o).contains("を読めない"),
        "stderr must explain the failure\nstderr:\n{}",
        stderr(&o)
    );
}

#[test]
fn doctor_unreadable_dir_clean_error() {
    if skip_if_root() {
        return;
    }
    let td = TempDir::new("doc_unreadable");
    let dir = td.mkdir("locked");
    std::fs::write(dir.join("m.gguf"), b"GGUF").expect("write");
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o000)).expect("chmod");
    let dir_s = dir.to_str().expect("utf8").to_string();
    let o = run(td.as_path(), &["doctor", "--dir", &dir_s]);
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).expect("restore");
    assert_fails_cleanly(&o, "doctor unreadable dir", 1);
    assert!(
        stderr(&o).contains("を読めない"),
        "stderr must explain the unreadable directory\nstderr:\n{}",
        stderr(&o)
    );
}

#[test]
fn info_missing_config_and_corrupt_gguf_clean_error() {
    let td = TempDir::new("info_bad");
    let dir = td.mkdir("model");
    std::fs::write(dir.join("m.gguf"), b"GGUF-not-valid").expect("write");
    let dir_s = dir.to_str().expect("utf8").to_string();
    let o = run(td.as_path(), &["info", &dir_s]);
    assert_fails_cleanly(&o, "info corrupt no config", 1);
    assert!(
        stderr(&o).contains("config.json"),
        "stderr must name the missing config\nstderr:\n{}",
        stderr(&o)
    );
}

// ---------------------------------------------------------------------------
// 3. 秘密の非漏洩 / 出力スキーマ
// ---------------------------------------------------------------------------

const CANARY_API: &str = "CANARY4324-API-7f3a91";
const CANARY_TOKEN: &str = "CANARY4324-TOKEN-9b1c22";
const CANARY_SECRET: &str = "CANARY4324-SECRET-2d5e33";
const CANARY_PASS: &str = "CANARY4324-PASS-4a6f44";
const CANARY_PLAIN_API: &str = "CANARY4324-PLAINAPI-5b7g55";
const CANARY_PLAIN_TOKEN: &str = "CANARY4324-PLAINTOKEN-6c8h66";
const CANARY_PLAIN_SECRET: &str = "CANARY4324-PLAINSECRET-7d9i77";

fn canary_env() -> Vec<(&'static str, OsString)> {
    vec![
        ("DENNO_API_KEY", OsString::from(CANARY_API)),
        ("DENNO_TOKEN", OsString::from(CANARY_TOKEN)),
        ("DENNO_SECRET", OsString::from(CANARY_SECRET)),
        ("DENNO_DB_PASSWORD", OsString::from(CANARY_PASS)),
        ("API_KEY", OsString::from(CANARY_PLAIN_API)),
        ("TOKEN", OsString::from(CANARY_PLAIN_TOKEN)),
        ("SECRET", OsString::from(CANARY_PLAIN_SECRET)),
    ]
}

fn assert_no_canary(where_: &str, text: &str) {
    for (name, sentinel) in [
        ("DENNO_API_KEY", CANARY_API),
        ("DENNO_TOKEN", CANARY_TOKEN),
        ("DENNO_SECRET", CANARY_SECRET),
        ("DENNO_DB_PASSWORD", CANARY_PASS),
        ("API_KEY", CANARY_PLAIN_API),
        ("TOKEN", CANARY_PLAIN_TOKEN),
        ("SECRET", CANARY_PLAIN_SECRET),
    ] {
        assert!(
            !text.contains(sentinel),
            "{name} canary leaked into {where_}:\n{text}"
        );
    }
}

#[test]
fn doctor_secret_canaries_never_leak_text_or_json() {
    let td = TempDir::new("doc_secret");
    let envs = canary_env();

    let text = run_env(td.as_path(), &envs, &["doctor"]);
    assert_no_panic(&text, "doctor secret text");
    assert_eq!(text.status.code(), Some(0), "{}", stderr(&text));
    assert_no_canary("text stdout", &stdout(&text));
    assert_no_canary("text stderr", &stderr(&text));
    let t = stdout(&text);
    for key in [
        "DENNO_API_KEY",
        "DENNO_TOKEN",
        "DENNO_SECRET",
        "DENNO_DB_PASSWORD",
    ] {
        assert!(
            t.contains(&format!("{key}=<redacted>")),
            "redacted {key} line missing:\n{t}"
        );
    }
    // 非 DENNO_ の key 名自体を列挙しない。
    for key in ["API_KEY", "TOKEN", "SECRET"] {
        assert!(
            !t.lines()
                .any(|l| l.trim_start().starts_with(&format!("{key}="))),
            "non-DENNO {key} listed:\n{t}"
        );
    }

    let js = run_env(td.as_path(), &envs, &["doctor", "--json"]);
    assert_no_panic(&js, "doctor secret json");
    assert_eq!(js.status.code(), Some(0), "{}", stderr(&js));
    assert_no_canary("json stdout", &stdout(&js));
    assert_no_canary("json stderr", &stderr(&js));
    let v = parse_json(&js);
    let entries = v
        .get("env")
        .and_then(|e| e.get("entries"))
        .and_then(|e| e.as_array())
        .expect("env.entries");
    for e in entries {
        assert_eq!(
            e.get("value").and_then(|x| x.as_str()),
            Some("<redacted>"),
            "every listed DENNO_* canary must be redacted: {e}"
        );
    }
}

#[test]
fn doctor_json_schema_valid_for_corrupt_model_dir() {
    let td = TempDir::new("doc_schema");
    let dir = td.mkdir("models");
    std::fs::write(dir.join("a-00001-of-00002.gguf"), b"GGUF").expect("write");
    std::fs::write(dir.join("b.gguf"), b"").expect("write");
    let dir_s = dir.to_str().expect("utf8").to_string();

    let js = run(td.as_path(), &["doctor", "--json", "--dir", &dir_s]);
    assert_no_panic(&js, "doctor schema");
    let v = parse_json(&js);
    let top = v.as_object().expect("top-level object");
    let mut keys: Vec<&str> = top.keys().map(|s| s.as_str()).collect();
    keys.sort_unstable();
    let mut want = vec![
        "cpu",
        "memory",
        "gpu",
        "model",
        "disk",
        "fd_limits",
        "env",
        "recommendations",
    ];
    want.sort_unstable();
    assert_eq!(keys, want, "top-level key set changed");

    let model = v.get("model").expect("model");
    for k in [
        "dir",
        "shards",
        "expected_shards",
        "missing_shards",
        "zero_byte_shards",
        "total_bytes",
        "ok",
    ] {
        assert!(model.get(k).is_some(), "model.{k} missing: {model}");
    }
    assert!(model.get("shards").unwrap().is_array());
    assert!(model.get("missing_shards").unwrap().is_array());
    assert!(model.get("zero_byte_shards").unwrap().is_array());
    assert_eq!(
        model.get("expected_shards").and_then(|x| x.as_u64()),
        Some(2)
    );
    let missing: Vec<&str> = model
        .get("missing_shards")
        .and_then(|x| x.as_array())
        .unwrap()
        .iter()
        .filter_map(|x| x.as_str())
        .collect();
    assert_eq!(missing, vec!["00002"]);
    assert_eq!(model.get("ok").and_then(|x| x.as_bool()), Some(false));

    let raw = stdout(&js);
    for bad in ["NaN", "Infinity", "-Infinity"] {
        assert!(
            !raw.contains(bad),
            "non-finite token {bad:?} in JSON:\n{raw}"
        );
    }
    assert!(
        !stderr(&js).contains("panicked at"),
        "doctor must not panic on mixed corrupt shards"
    );
}

#[test]
fn doctor_text_env_value_control_chars_are_sanitized() {
    let td = TempDir::new("doc_control");
    let envs = vec![("DENNO_WEIRD_VALUE", OsString::from("line1\nline2\tend"))];
    let text = run_env(td.as_path(), &envs, &["doctor"]);
    assert_no_panic(&text, "doctor control chars");
    assert_eq!(text.status.code(), Some(0), "{}", stderr(&text));
    let t = stdout(&text);
    // 値の改行/タブは空白へ潰され、1 変数 1 行のまま。
    let line = t
        .lines()
        .find(|l| l.trim_start().starts_with("DENNO_WEIRD_VALUE="))
        .expect("DENNO_WEIRD_VALUE line");
    assert_eq!(
        line, "  DENNO_WEIRD_VALUE=line1 line2 end",
        "control chars must be sanitized in text mode"
    );
    assert!(
        !t.contains("line2\tend") && !t.contains("\nline2"),
        "raw control characters must not survive text rendering:\n{t}"
    );
}

// ---------------------------------------------------------------------------
// 4. inspect: 壊れた GGUF / パス解決
// ---------------------------------------------------------------------------

#[test]
fn inspect_corrupt_variants_exit_nonzero_without_panic() {
    let td = TempDir::new("insp_corrupt");
    let cases: &[(&str, Vec<u8>)] = &[
        ("empty.gguf", Vec::new()),
        ("trunc_magic.gguf", b"GG".to_vec()),
        ("trunc_version.gguf", b"GGUF".to_vec()),
        ("bad_magic.gguf", b"NOT-A-GGUF-FILE".to_vec()),
        // magic は正しいが kv_count が非現実的に大きい (アロケーション攻撃の形)。
        ("huge_counts.gguf", {
            let mut b = Vec::new();
            b.extend(0x4655_4747u32.to_le_bytes());
            b.extend(3u32.to_le_bytes());
            b.extend(u64::MAX.to_le_bytes());
            b.extend(u64::MAX.to_le_bytes());
            b
        }),
    ];
    for (name, bytes) in cases {
        let p = td.write(name, bytes);
        let o = run(td.as_path(), &["inspect", p.to_str().expect("utf8")]);
        assert_fails_cleanly(&o, &format!("inspect {name}"), 1);
        assert!(
            !stdout(&o).contains("path:"),
            "inspect {name}: corrupt file must not produce a report\nstdout:\n{}",
            stdout(&o)
        );
    }
}

#[test]
fn inspect_space_and_non_utf8_paths_succeed() {
    let td = TempDir::new("insp_paths");
    let gguf = valid_min_gguf();

    // 空白入りのパス。
    let spaced = td.write("a dir/m y.gguf", &gguf);
    let o = run(
        td.as_path(),
        &["inspect", spaced.to_str().expect("utf8"), "--json"],
    );
    assert_no_panic(&o, "inspect space path");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let v = parse_json(&o);
    assert_eq!(v.get("gguf_version").and_then(|x| x.as_u64()), Some(3));

    // 非 UTF-8 のファイル名 (Unix)。開けなければならない。
    let raw = b"n\xff.gguf".to_vec();
    let name = OsStr::from_bytes(&raw);
    let path = td.as_path().join(name);
    std::fs::write(&path, &gguf).expect("write non-utf8");
    let owned = vec![
        OsString::from("inspect"),
        path.as_os_str().to_os_string(),
        OsString::from("--json"),
    ];
    let refs: Vec<&OsStr> = owned.iter().map(|s| s.as_os_str()).collect();
    let o2 = denno_in(td.as_path(), &[], &refs);
    assert_no_panic(&o2, "inspect non-utf8 path");
    assert_eq!(o2.status.code(), Some(0), "{}", stderr(&o2));
    let v2 = parse_json(&o2);
    assert_eq!(v2.get("gguf_version").and_then(|x| x.as_u64()), Some(3));
}

#[test]
fn inspect_symlink_file_ok_and_broken_symlink_clean_error() {
    let td = TempDir::new("insp_link");
    let real = td.write("real.gguf", &valid_min_gguf());
    let link = td.as_path().join("link.gguf");
    symlink(&real, &link).expect("symlink");
    let o = run(td.as_path(), &["inspect", link.to_str().expect("utf8")]);
    assert_no_panic(&o, "inspect symlink->file");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert!(stdout(&o).contains("path:"));

    let broken = td.as_path().join("broken.gguf");
    symlink(td.as_path().join("gone-4324"), &broken).expect("symlink");
    let ob = run(td.as_path(), &["inspect", broken.to_str().expect("utf8")]);
    assert_fails_cleanly(&ob, "inspect broken symlink", 1);
}

// ---------------------------------------------------------------------------
// 5. models: キャッシュ探索
// ---------------------------------------------------------------------------

fn models_env(home: &Path) -> Vec<(&'static str, OsString)> {
    vec![("HOME", home.as_os_str().to_os_string())]
}

#[test]
fn models_lists_cache_dirs_ignores_files_and_missing_root() {
    let td = TempDir::new("models_list");
    let home = td.mkdir("home");
    let hub = home.join(".cache/denno/hub");
    std::fs::create_dir_all(hub.join("models--org--name")).expect("mkdir");
    std::fs::create_dir_all(hub.join("models--a--b")).expect("mkdir");
    std::fs::write(hub.join("not_a_model_file"), b"x").expect("write");

    let envs = models_env(&home);
    let o = run_env(td.as_path(), &envs, &["models"]);
    assert_no_panic(&o, "models list");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines, vec!["org/name", "a/b"], "unexpected listing:\n{out}");

    // キャッシュが無いときは空メッセージで 0。
    let empty_home = td.mkdir("empty_home");
    let envs = models_env(&empty_home);
    let o2 = run_env(td.as_path(), &envs, &["models"]);
    assert_no_panic(&o2, "models empty");
    assert_eq!(o2.status.code(), Some(0), "{}", stderr(&o2));
    assert!(
        stdout(&o2).contains("cache is empty"),
        "empty cache must say so:\n{}",
        stdout(&o2)
    );
}

#[test]
fn models_non_utf8_dir_name_lossy_no_panic() {
    let td = TempDir::new("models_nonutf8");
    let home = td.mkdir("home");
    let hub = home.join(".cache/denno/hub");
    std::fs::create_dir_all(&hub).expect("mkdir");
    let raw = b"models--x--\xff";
    let name = OsStr::from_bytes(raw);
    std::fs::create_dir_all(hub.join(name)).expect("mkdir non-utf8");

    let envs = models_env(&home);
    let o = run_env(td.as_path(), &envs, &["models"]);
    assert_no_panic(&o, "models non-utf8");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    // stdout は lossy 変換済みの妥当な UTF-8。
    assert!(
        std::str::from_utf8(&o.stdout).is_ok(),
        "stdout must be UTF-8"
    );
    let out = stdout(&o);
    assert!(
        out.contains("x/"),
        "lossy name should keep the ASCII prefix:\n{out}"
    );
}

// ---------------------------------------------------------------------------
// 6. info: GGUF 次元解決 / 壊れた GGUF の無視
// ---------------------------------------------------------------------------

fn info_field<'a>(out: &'a str, key: &str) -> &'a str {
    out.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}:")))
        .map(|v| v.trim())
        .unwrap_or_else(|| panic!("missing {key}: in\n{out}"))
}

#[test]
fn info_resolves_gguf_dims_without_config() {
    let td = TempDir::new("info_dims");
    let dir = td.mkdir("model dir");
    std::fs::write(dir.join("m.gguf"), dims_gguf()).expect("write");
    let o = run(td.as_path(), &["info", dir.to_str().expect("utf8")]);
    assert_no_panic(&o, "info dims");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(info_field(&out, "layers"), "5");
    assert_eq!(info_field(&out, "hidden"), "64");
    assert_eq!(info_field(&out, "vocab"), "3");
    assert_eq!(info_field(&out, "context"), "2048");
    // config.json が無いので family は `?` (GGUF の arch 名は family ではない)。
    assert_eq!(info_field(&out, "family"), "?");
}

#[test]
fn info_with_config_ignores_corrupt_gguf() {
    let td = TempDir::new("info_cfg");
    let dir = td.mkdir("model");
    std::fs::write(dir.join("m.gguf"), b"GGUF-but-broken").expect("write");
    std::fs::write(
        dir.join("config.json"),
        br#"{"model_type":"qwen3","num_hidden_layers":2,"hidden_size":16,"vocab_size":8}"#,
    )
    .expect("write");
    let o = run(td.as_path(), &["info", dir.to_str().expect("utf8")]);
    assert_no_panic(&o, "info cfg");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(info_field(&out, "family"), "qwen3");
    assert_eq!(info_field(&out, "layers"), "2");
    assert_eq!(info_field(&out, "hidden"), "16");
    assert_eq!(info_field(&out, "vocab"), "8");
    // 壊れた GGUF の quant は `?` で、panic しない。
    assert_eq!(info_field(&out, "quant"), "?");
}
