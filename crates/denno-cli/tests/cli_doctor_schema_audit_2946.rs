//! task 2946: `denno doctor` の出力スキーマ・終了コード・秘密非漏洩の監査。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を最小 env で起動し、GPU もネットワークも
//! 使わずに次を確かめる:
//!
//! 1. `DENNO_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` に canary を
//!    入れても、`doctor` と `doctor --json` の stdout / stderr のどこにも
//!    生値が出ない。doctor が列挙するのは `DENNO_*` だけなので、非 `DENNO_`
//!    の canary は key 名すら出ないことも確かめる。
//! 2. `--json` は厳密に妥当な JSON 1 文書で、連続 2 回の実行でキーの集合と
//!    出現順が一致する (決定的)。数値フィールドはすべて有限で負でない。
//! 3. 不正/余分なフラグは fail-closed: 非ゼロ終了・stdout 空・panic なし。
//!
//! GPU の有無やホストの空きメモリは環境依存なので、値そのものではなく
//! 型・有限性・キー構造だけを見る。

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
            "denno2946_{}_{}_{}_{}",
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

fn assert_clean_success(o: &Output) {
    let err = stderr(o);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{err}");
    assert!(!err.contains("panicked at"), "denno panicked:\n{err}");
    assert!(err.is_empty(), "unexpected stderr:\n{err}");
}

// ---------------------------------------------------------------------------
// canary
// ---------------------------------------------------------------------------

/// canary の生値。互いに部分文字列にならず、doctor の固定文字列とも衝突しない。
const DENNO_CANARY: &str = "CANARY2946-DENNO-7f3a91";
const OPENAI_CANARY: &str = "CANARY2946-OPENAI-9b1c22";
const ANTHROPIC_CANARY: &str = "CANARY2946-ANTHROPIC-2d5e33";

fn canary_env() -> Vec<(&'static str, OsString)> {
    vec![
        ("DENNO_API_KEY", os(DENNO_CANARY)),
        ("OPENAI_API_KEY", os(OPENAI_CANARY)),
        ("ANTHROPIC_API_KEY", os(ANTHROPIC_CANARY)),
    ]
}

fn assert_no_canary(where_: &str, text: &str) {
    for (name, sentinel) in [
        ("DENNO_API_KEY", DENNO_CANARY),
        ("OPENAI_API_KEY", OPENAI_CANARY),
        ("ANTHROPIC_API_KEY", ANTHROPIC_CANARY),
    ] {
        assert!(
            !text.contains(sentinel),
            "{name} leaked into {where_}:\n{text}"
        );
    }
}

// ---------------------------------------------------------------------------
// JSON キー走査
// ---------------------------------------------------------------------------

/// JSON 文字列の外にある `"key":` のキー名を出現順に集める。文字列値の中身は
/// 見ない (値に `":` が入っても誤検出しない)。doctor のキーはすべて
/// `[A-Za-z0-9_]` なので、これで集合と順序の両方を比較できる。
fn json_key_sequence(raw: &str) -> Vec<String> {
    let b = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'"' {
            i += 1;
            continue;
        }
        // 文字列を読み切る。エスケープを考慮する。
        let start = i + 1;
        let mut j = start;
        let mut escaped = false;
        while j < b.len() {
            let c = b[j];
            if escaped {
                escaped = false;
                j += 1;
                continue;
            }
            if c == b'\\' {
                escaped = true;
                j += 1;
                continue;
            }
            if c == b'"' {
                break;
            }
            j += 1;
        }
        if j >= b.len() {
            break;
        }
        // 閉じ引用符の後、空白を飛ばして `:` が来ればキー。
        let mut k = j + 1;
        while k < b.len() && b[k].is_ascii_whitespace() {
            k += 1;
        }
        if k < b.len() && b[k] == b':' {
            out.push(raw[start..j].to_string());
        }
        i = j + 1;
    }
    out
}

/// すべての数値が有限で負でないことを再帰的に確かめる。キーのパスを返す。
fn assert_numbers_finite(v: &serde_json::Value, path: &str) {
    match v {
        serde_json::Value::Number(n) => {
            let f = n
                .as_f64()
                .unwrap_or_else(|| panic!("number at {path} does not fit f64"));
            assert!(f.is_finite(), "non-finite number at {path}: {n}");
            assert!(f >= 0.0, "negative number at {path}: {n}");
        }
        serde_json::Value::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                assert_numbers_finite(x, &format!("{path}[{i}]"));
            }
        }
        serde_json::Value::Object(m) => {
            for (k, x) in m {
                let p = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                assert_numbers_finite(x, &p);
            }
        }
        _ => {}
    }
}

fn obj<'a>(v: &'a serde_json::Value, key: &str) -> &'a serde_json::Value {
    v.get(key)
        .unwrap_or_else(|| panic!("missing key {key} in {v}"))
}

fn num_u64(v: &serde_json::Value) -> Option<u64> {
    v.as_u64()
}

// ---------------------------------------------------------------------------
// 1. canary の非漏洩
// ---------------------------------------------------------------------------

#[test]
fn canary_secrets_never_leak_text_or_json() {
    let td = TempDir::new("canary");
    let envs = canary_env();

    let text = denno_in(td.as_path(), &envs, &["doctor"]);
    assert_clean_success(&text);
    assert_no_canary("text stdout", &stdout(&text));
    assert_no_canary("text stderr", &stderr(&text));

    let js = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    assert_clean_success(&js);
    assert_no_canary("json stdout", &stdout(&js));
    assert_no_canary("json stderr", &stderr(&js));

    // テキスト側: DENNO_API_KEY は伏せ字で 1 行出る。
    let t = stdout(&text);
    assert!(
        t.contains("DENNO_API_KEY=<redacted>"),
        "redacted DENNO_API_KEY line missing:\n{t}"
    );
    // 非 DENNO_ の key 名自体が出ない (doctor は DENNO_* だけを列挙する)。
    assert!(!t.contains("OPENAI_API_KEY"), "OPENAI_API_KEY listed:\n{t}");
    assert!(
        !t.contains("ANTHROPIC_API_KEY"),
        "ANTHROPIC_API_KEY listed:\n{t}"
    );

    // JSON 側: env.entries は DENNO_API_KEY だけ、redacted=true。
    let v = parse_json(&js);
    let entries = obj(&v, "env")
        .get("entries")
        .and_then(|e| e.as_array())
        .expect("env.entries array");
    assert_eq!(entries.len(), 1, "unexpected env entries: {entries:?}");
    let e0 = &entries[0];
    assert_eq!(e0.get("key").and_then(|x| x.as_str()), Some("DENNO_API_KEY"));
    assert_eq!(e0.get("value").and_then(|x| x.as_str()), Some("<redacted>"));
    assert_eq!(e0.get("redacted").and_then(|x| x.as_bool()), Some(true));
    let redacted_keys = obj(&v, "env")
        .get("redacted_keys")
        .and_then(|x| x.as_array())
        .expect("env.redacted_keys array");
    assert_eq!(
        redacted_keys
            .iter()
            .filter_map(|x| x.as_str())
            .collect::<Vec<_>>(),
        vec!["DENNO_API_KEY"]
    );
}

// ---------------------------------------------------------------------------
// 2. JSON スキーマ・決定性・有限性
// ---------------------------------------------------------------------------

#[test]
fn json_is_strict_and_deterministic_with_finite_numbers() {
    let td = TempDir::new("schema");
    let envs = canary_env();

    let first = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    let second = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    assert_clean_success(&first);
    assert_clean_success(&second);

    // 厳密に 1 文書: 前後の空白以外に JSON 以外の文字が無い。
    let raw1 = stdout(&first);
    let trimmed = raw1.trim();
    assert!(trimmed.starts_with('{'), "stdout does not start with '{{':\n{raw1}");
    assert!(trimmed.ends_with('}'), "stdout does not end with '}}':\n{raw1}");

    let v = parse_json(&first);
    let w = parse_json(&second);

    // トップレベルのキー集合と順序 (構造体定義順で固定)。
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
    let top: Vec<&str> = v
        .as_object()
        .expect("top level is an object")
        .keys()
        .map(|s| s.as_str())
        .collect();
    // serde_json::Map は既定で BTreeMap なので、ここでは集合だけを確認する。
    let mut top_sorted = top.clone();
    top_sorted.sort_unstable();
    let mut want_sorted = want_top.to_vec();
    want_sorted.sort_unstable();
    assert_eq!(top_sorted, want_sorted, "top-level key set changed: {top:?}");

    // 出現順は生テキストから取る (Value の Map は順序を保持しない)。
    let keys1 = json_key_sequence(&raw1);
    let keys2 = json_key_sequence(&stdout(&second));
    assert_eq!(
        keys1, keys2,
        "JSON key sequence is not deterministic across runs"
    );
    assert!(!keys1.is_empty(), "no keys found in JSON output:\n{raw1}");

    // トップレベルの並びが定義順であること (構造体シリアライズ順)。
    let first_level: Vec<String> = keys1
        .iter()
        .filter(|k| want_top.contains(&k.as_str()))
        .cloned()
        .collect();
    assert_eq!(
        first_level,
        want_top.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        "top-level key order changed:\n{raw1}"
    );

    // 数値はすべて有限で負でない。
    assert_numbers_finite(&v, "");
    assert_numbers_finite(&w, "");

    // 代表的な数値フィールドの型 (null か非負整数)。0 を事実として出さない
    // 設計なので、値の存在はホスト依存 — 型だけを固定する。
    let cpu = obj(&v, "cpu");
    assert!(
        num_u64(obj(cpu, "logical_cores")).map(|n| n >= 1).unwrap_or(false),
        "cpu.logical_cores must be a positive integer: {cpu}"
    );
    for section in ["memory", "disk", "fd_limits"] {
        let s = obj(&v, section);
        for (k, val) in s.as_object().expect("section object") {
            assert!(
                val.is_null() || val.is_u64() || val.is_boolean() || val.is_string(),
                "{section}.{k} has unexpected type: {val}"
            );
        }
    }
    // 数値の生テキストに NaN/Infinity が混ざっていない。
    for bad in ["NaN", "Infinity", "-Infinity", "nan", "inf"] {
        assert!(
            !raw1.contains(bad),
            "non-finite token {bad:?} in JSON output:\n{raw1}"
        );
    }

    // 構造 (キー列) が 2 回で一致することを、階層も含めて確認する。
    // 値はホスト状態で変わりうるので比較しない。
    let a = json_key_sequence(&raw1);
    let b = json_key_sequence(&stdout(&second));
    assert_eq!(a.len(), b.len());
}

// ---------------------------------------------------------------------------
// 3. 不正/余分なフラグは fail-closed
// ---------------------------------------------------------------------------

/// clap の使い方エラー: exit 2、stdout 空、stderr に `error:`、panic なし。
fn assert_usage_error(o: &Output, case: &str) {
    let err = stderr(o);
    assert_eq!(
        o.status.code(),
        Some(2),
        "[{case}] expected exit 2, got {:?}\nstderr:\n{err}",
        o.status.code()
    );
    assert!(
        stdout(o).trim().is_empty(),
        "[{case}] usage error wrote to stdout:\n{}",
        stdout(o)
    );
    assert!(
        err.contains("error:"),
        "[{case}] stderr has no clap error line:\n{err}"
    );
    assert!(!err.contains("panicked at"), "[{case}] denno panicked:\n{err}");
}

#[test]
fn invalid_and_extra_flags_fail_closed() {
    let td = TempDir::new("flags");
    let envs = canary_env();

    // clap が弾くべき使い方エラー。
    let usage_cases: &[&[&str]] = &[
        &["doctor", "--bogus"],
        &["doctor", "-j"],
        &["doctor", "--jso"],
        &["doctor", "extra"],
        &["doctor", "--json", "extra"],
        &["doctor", "--json=1"],
        &["doctor", "--json", "--json"],
        &["doctor", "--dir"],
        &["doctor", "--dir", "--json"],
        &["doctor", "--version"],
        &["doctor", "-V"],
        &["doctor", "--", "--json"],
        &["doctor", "--json", "--bogus"],
    ];
    for case in usage_cases {
        let o = denno_in(td.as_path(), &envs, case);
        assert_usage_error(&o, &case.join(" "));
        assert_no_canary("usage-error stderr", &stderr(&o));
    }

    // フラグ自体は妥当だが実行時に失敗するケース: 非ゼロ終了・panic なし。
    // (`--dir` の先が無い = モデル検査不能。ここは JSON の有無を要求しない)
    let missing = denno_in(
        td.as_path(),
        &envs,
        &["doctor", "--json", "--dir", "/nonexistent_denno2946_dir"],
    );
    assert_ne!(
        missing.status.code(),
        Some(0),
        "nonexistent --dir must not succeed"
    );
    assert!(
        !stderr(&missing).contains("panicked at"),
        "denno panicked on nonexistent --dir:\n{}",
        stderr(&missing)
    );
    assert_no_canary("missing-dir stderr", &stderr(&missing));
    assert_no_canary("missing-dir stdout", &stdout(&missing));
}

// ---------------------------------------------------------------------------
// 4. 有効なフラグの組み合わせは成功する (fail-closed が過剰でないこと)
// ---------------------------------------------------------------------------

#[test]
fn valid_flag_combinations_still_succeed() {
    let td = TempDir::new("valid");
    let envs = canary_env();

    let text = denno_in(td.as_path(), &envs, &["doctor"]);
    assert_clean_success(&text);
    assert!(!stdout(&text).is_empty(), "text output is empty");

    let js = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    assert_clean_success(&js);
    let _ = parse_json(&js);

    // `--dir` にカレント (空のディレクトリ) を渡す: .gguf が 0 本なので
    // モデル検査は NG で exit 1 だが、panic せずレポートは出る。
    let dir = td.as_path().to_str().expect("utf8 temp path").to_string();
    let o = denno_in(td.as_path(), &envs, &["doctor", "--dir", &dir, "--json"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "empty --dir should report NG with exit 1, stderr:\n{}",
        stderr(&o)
    );
    assert!(
        !stderr(&o).contains("panicked at"),
        "denno panicked on empty --dir:\n{}",
        stderr(&o)
    );
    // レポートは stdout に JSON として残る (自動化が読める)。
    let v = parse_json(&o);
    let model = obj(&v, "model");
    assert_eq!(
        model.get("dir").and_then(|x| x.as_str()),
        Some(dir.as_str())
    );
    assert_eq!(model.get("ok").and_then(|x| x.as_bool()), Some(false));
    assert_no_canary("empty-dir stdout", &stdout(&o));
}
