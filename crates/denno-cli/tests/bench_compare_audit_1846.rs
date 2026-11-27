//! task 1846: `denno bench --compare` のオフライン経路を監査する。
//!
//! 対象はベンチを実行しない比較経路だけ (サーバーも GPU もモデルも使わない):
//!
//! 1. 変化率の算術 (`(new - base) / base * 100`) と 2 桁丸めの表示を固定する。
//! 2. 基準 0 / -0.0 の除算が NaN / Inf / panic にならず「値なし」になる。
//! 3. 非有限 (NaN / Inf) の `--fail-on-regress-pct` は黙って無効化せず拒否する。
//! 4. 必須フィールド欠落はファイル名とフィールド名を含む明確なパースエラーになる。
//! 5. 同じ入力からは同じバイト列が出る (表と `--compare-json` の両方)。
//! 6. 壊れた JSON / 欠落ファイル / ディレクトリ / 競合フラグは panic せず非 0 で終わる。
//!
//! レポートは手書きの最小 JSON を一時ディレクトリに置く。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ。Drop で再帰削除する。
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
            "denno1846_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, text).expect("write fixture");
        p
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn mkdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::create_dir_all(&p).expect("create subdir");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// pp / tg / turn-2 の 3 行だけを持つ最小レポート。determinism は省く。
fn report(pp_tok_s: &str, tg_tok_s: &str, speedup: &str) -> String {
    format!(
        r#"{{
  "url": "http://127.0.0.1:8098",
  "api": "anthropic",
  "model": "fixture-model",
  "rounds": 3,
  "pp": [{{"pp_tokens": 512, "depth": 0, "pp_tok_s": {pp_tok_s}}}],
  "tg": [{{"depth": 0, "gen_tokens": 128, "tg_tok_s": {tg_tok_s}}}],
  "turn2": {{"depth": 2048, "speedup": {speedup}}}
}}"#
    )
}

fn denno(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.env_remove("NO_COLOR");
    cmd.env("NO_COLOR", "1");
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// `bench [extra...] --compare BASE NEW`
fn compare(base: &Path, new: &Path, extra: &[&str]) -> Output {
    let mut owned: Vec<String> = vec!["bench".to_string()];
    owned.extend(extra.iter().map(|s| s.to_string()));
    owned.push("--compare".to_string());
    owned.push(base.to_string_lossy().into_owned());
    owned.push(new.to_string_lossy().into_owned());
    let args: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
    denno(&args)
}

fn assert_no_panic(o: &Output, tag: &str) {
    let e = stderr(o);
    assert!(
        !e.contains("panicked at") && !e.contains("RUST_BACKTRACE"),
        "{tag}: must not panic:\n{e}"
    );
}

fn assert_no_non_finite(text: &str, tag: &str) {
    for bad in ["NaN", "nan", "inf", "Infinity"] {
        assert!(!text.contains(bad), "{tag}: {bad} leaked:\n{text}");
    }
}

/// `| a | b |` → ["a", "b"]
fn cells(line: &str) -> Vec<String> {
    line.trim_matches('|')
        .split('|')
        .map(|c| c.trim().to_string())
        .collect()
}

fn find_row<'a>(text: &'a str, case: &str) -> Vec<String> {
    text.lines()
        .find(|l| l.starts_with('|') && l.contains(case))
        .map(cells)
        .unwrap_or_else(|| panic!("no row for {case}:\n{text}"))
}

fn summary_json(td: &TempDir, base: &Path, new: &Path, name: &str) -> serde_json::Value {
    let out = td.join(name);
    let o = {
        let mut owned: Vec<String> = vec!["bench".to_string()];
        owned.push("--compare".to_string());
        owned.push(base.to_string_lossy().into_owned());
        owned.push(new.to_string_lossy().into_owned());
        owned.push("--compare-json".to_string());
        owned.push(out.to_string_lossy().into_owned());
        let args: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        denno(&args)
    };
    assert_eq!(
        o.status.code(),
        Some(0),
        "compare-json run failed\nstderr:\n{}",
        stderr(&o)
    );
    let raw = std::fs::read_to_string(&out).expect("summary written");
    serde_json::from_str(&raw).expect("summary is valid JSON")
}

// ---------------------------------------------------------------------------
// 1. 変化率の算術と丸め
// ---------------------------------------------------------------------------

#[test]
fn percentage_delta_is_exact_and_rounded_to_two_decimals() {
    let td = TempDir::new("math");
    // 800 -> 900 = +12.5%、7 -> 8 = +14.2857...%、3 -> 4 = +33.3333...%
    let base = td.write("base.json", &report("800.0", "7.0", "3.0"));
    let new = td.write("new.json", &report("900.0", "8.0", "4.0"));

    let o = compare(&base, &new, &[]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);

    let pp = find_row(&t, "pp512 @ d0");
    assert_eq!(pp.len(), 6, "unexpected pp row: {pp:?}\n{t}");
    assert_eq!(pp[2], "800.000");
    assert_eq!(pp[3], "900.000");
    assert_eq!(pp[4], "+12.50%", "exact +12.5% expected:\n{t}");

    let tg = find_row(&t, "tg128 @ d0");
    assert_eq!(tg[4], "+14.29%", "7 -> 8 must round to +14.29%:\n{t}");

    let turn2 = find_row(&t, "turn-2 KV reuse @ d2048");
    assert_eq!(turn2[2], "4.000");
    assert_eq!(turn2[3], "+33.33%", "3 -> 4 must round to +33.33%:\n{t}");

    // 同じ算術が要約 JSON にもそのまま出る (丸めない)。
    let v = summary_json(&td, &base, &new, "math.json");
    let rows = v["rows"].as_array().expect("rows");
    assert_eq!(rows.len(), 2);
    assert!((rows[0]["delta_pct"].as_f64().unwrap() - 12.5).abs() < 1e-12);
    assert!((rows[1]["delta_pct"].as_f64().unwrap() - 100.0 / 7.0).abs() < 1e-12);
    assert!(
        (v["turn2"]["delta_pct"].as_f64().unwrap() - 100.0 / 3.0).abs() < 1e-12,
        "turn2 delta: {}",
        v["turn2"]["delta_pct"]
    );
    assert_no_non_finite(&t, "math");
    assert_no_panic(&o, "math");
}

#[test]
fn threshold_classification_uses_the_same_delta_sign() {
    let td = TempDir::new("verdict");
    // pp +12.5% は改善、tg -25% は退行、turn2 は不変。
    let base = td.write("base.json", &report("800.0", "40.0", "2.0"));
    let new = td.write("new.json", &report("900.0", "30.0", "2.0"));

    let o = compare(&base, &new, &["--fail-on-regress-pct", "5"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "a -25% regression must exit non-zero\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    assert_eq!(find_row(&t, "pp512 @ d0")[5], "improve");
    assert_eq!(find_row(&t, "tg128 @ d0")[5], "REGRESS");
    assert_eq!(find_row(&t, "turn-2 KV reuse")[4], "ok");
    assert!(t.contains("regressions: 1"), "wrong count:\n{t}");
    assert!(stderr(&o).contains("1 regression(s)"), "stderr:\n{}", stderr(&o));
    assert_no_panic(&o, "verdict");

    // 閾値ちょうどは退行にしない (-25% は 25% 閾値の内側)。
    let o = compare(&base, &new, &["--fail-on-regress-pct", "25"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert_eq!(find_row(&stdout(&o), "tg128 @ d0")[5], "ok");
}

// ---------------------------------------------------------------------------
// 2. 基準 0 / -0.0 の除算ガード
// ---------------------------------------------------------------------------

#[test]
fn zero_and_negative_zero_baseline_are_no_value() {
    let td = TempDir::new("zerobase");
    // -0.0 は JSON の数値として通り、f64 では 0.0 と等しい。除算してはならない。
    let base = td.write("base.json", &report("0.0", "-0.0", "0.0"));
    let new = td.write("new.json", &report("1000.0", "50.0", "2.0"));

    // 閾値 0 でも「値なし」は退行ではない。
    let o = compare(&base, &new, &["--fail-on-regress-pct", "0"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "zero baseline must not fail\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    for case in ["pp512 @ d0", "tg128 @ d0"] {
        let row = find_row(&t, case);
        assert_eq!(row[4], "-", "{case}: delta must be '-' for a zero base:\n{t}");
        assert_eq!(row[5], "-", "{case}: verdict must be NoValue:\n{t}");
    }
    let turn2 = find_row(&t, "turn-2 KV reuse");
    assert_eq!(turn2[3], "-", "turn2 delta must be '-':\n{t}");
    assert!(t.contains("regressions: 0"), "invented a regression:\n{t}");
    assert_no_non_finite(&t, "zero-base");
    assert_no_panic(&o, "zero-base");

    let v = summary_json(&td, &base, &new, "zerobase.json");
    for r in v["rows"].as_array().expect("rows") {
        assert!(r["delta_pct"].is_null(), "delta must be null: {r}");
        assert_eq!(r["verdict"], "-");
    }
    assert!(v["turn2"]["delta_pct"].is_null());
    assert_eq!(v["exit_fail"], false);
    let raw = std::fs::read_to_string(td.join("zerobase.json")).unwrap();
    assert_no_non_finite(&raw, "zero-base json");
}

// ---------------------------------------------------------------------------
// 3. 非有限の閾値は拒否する (task 1846 の修正点)
// ---------------------------------------------------------------------------

#[test]
fn non_finite_threshold_is_rejected_instead_of_silently_disabling() {
    let td = TempDir::new("badthreshold");
    // 1000 -> 1 は -99.9%。有限の閾値なら必ず退行する。
    let base = td.write("base.json", &report("1000.0", "50.0", "2.0"));
    let new = td.write("new.json", &report("1.0", "0.5", "0.02"));

    for value in ["nan", "NaN", "inf", "Infinity", "1e400"] {
        let o = compare(&base, &new, &["--fail-on-regress-pct", value]);
        assert_ne!(
            o.status.code(),
            Some(0),
            "--fail-on-regress-pct {value} must be rejected\nstdout:\n{}\nstderr:\n{}",
            stdout(&o),
            stderr(&o)
        );
        assert!(
            stdout(&o).trim().is_empty(),
            "no table may be printed for a rejected threshold ({value}):\n{}",
            stdout(&o)
        );
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{value}: no error line:\n{e}");
        assert!(
            e.contains("--fail-on-regress-pct") && e.contains("finite"),
            "{value}: error must name the flag and require a finite number:\n{e}"
        );
        assert_no_panic(&o, value);
    }

    // 有限の負値は従来どおり絶対値として扱う (退行検出は生きている)。
    let o = compare(&base, &new, &["--fail-on-regress-pct=-5"]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).contains("| REGRESS |"), "stdout:\n{}", stdout(&o));
}

// ---------------------------------------------------------------------------
// 4. 必須フィールド欠落のエラーメッセージ
// ---------------------------------------------------------------------------

#[test]
fn missing_required_field_names_field_and_file() {
    let td = TempDir::new("missingfield");
    let base = td.write("base.json", &report("1000.0", "50.0", "2.0"));

    for (file, body, field) in [
        (
            "no_pp_tokens.json",
            r#"{"model":"x","pp":[{"depth":0,"pp_tok_s":1.0}]}"#,
            "pp_tokens",
        ),
        (
            "no_pp_depth.json",
            r#"{"model":"x","pp":[{"pp_tokens":512,"pp_tok_s":1.0}]}"#,
            "depth",
        ),
        (
            "no_tg_depth.json",
            r#"{"model":"x","tg":[{"gen_tokens":128,"tg_tok_s":1.0}]}"#,
            "depth",
        ),
    ] {
        let bad = td.write(file, body);
        let o = compare(&base, &bad, &[]);
        assert_eq!(
            o.status.code(),
            Some(1),
            "{file} must be a parse error\nstdout:\n{}",
            stdout(&o)
        );
        assert!(
            stdout(&o).trim().is_empty(),
            "{file}: no table on a parse error"
        );
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{file}: no error line:\n{e}");
        assert!(
            e.contains(file),
            "{file}: error must name the file:\n{e}"
        );
        assert!(
            e.contains("missing field") && e.contains(field),
            "{file}: error must name the missing field `{field}`:\n{e}"
        );
        assert_no_panic(&o, file);
    }

    // 逆に、既定値を持つ数値フィールドの省略はエラーではなく 0.0 になる。
    let partial = td.write(
        "partial.json",
        r#"{"model":"fixture-model","pp":[{"pp_tokens":512,"depth":0}],
            "tg":[{"depth":0,"gen_tokens":128}]}"#,
    );
    let o = compare(&base, &partial, &["--fail-on-regress-pct", "5"]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);
    let pp = find_row(&t, "pp512 @ d0");
    assert_eq!(pp[3], "0.000", "omitted pp_tok_s defaults to 0.0:\n{t}");
    assert_eq!(pp[4], "-100.00%");
    assert_eq!(pp[5], "REGRESS");
}

// ---------------------------------------------------------------------------
// 5. 出力の決定性
// ---------------------------------------------------------------------------

#[test]
fn output_is_byte_identical_across_runs() {
    let td = TempDir::new("determinism");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0"));
    let new = td.write("new.json", &report("900.0", "30.0", "2.5"));
    let bs = base.to_string_lossy().into_owned();
    let ns = new.to_string_lossy().into_owned();

    let a = compare(&base, &new, &["--fail-on-regress-pct", "5"]);
    let b = compare(&base, &new, &["--fail-on-regress-pct", "5"]);
    assert_eq!(a.status.code(), b.status.code());
    assert_eq!(
        stdout(&a),
        stdout(&b),
        "compare stdout must be byte-identical across runs"
    );
    assert_eq!(stderr(&a), stderr(&b), "stderr must be identical too");

    let t = stdout(&a);
    assert!(
        t.starts_with("### denno bench compare\n\n"),
        "unexpected heading:\n{t}"
    );
    assert!(
        t.contains("| test | metric | base | new | delta | status |\n|---|---|---|---|---|---|"),
        "table header changed:\n{t}"
    );
    assert!(
        t.contains("| check | base | new | delta | status |\n|---|---|---|---|---|"),
        "check table header changed:\n{t}"
    );

    // --compare-json も 2 回で同じバイト列。
    let ja = td.join("a.json");
    let jb = td.join("b.json");
    for path in [&ja, &jb] {
        let o = denno(&[
            "bench",
            "--compare",
            &bs,
            &ns,
            "--compare-json",
            &path.to_string_lossy(),
        ]);
        assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    }
    let ta = std::fs::read(&ja).expect("a written");
    let tb = std::fs::read(&jb).expect("b written");
    assert_eq!(ta, tb, "compare-json must be byte-identical across runs");
}

// ---------------------------------------------------------------------------
// 6. 壊れた入力・欠落・競合フラグは panic せず非 0
// ---------------------------------------------------------------------------

#[test]
fn malformed_and_unreadable_inputs_fail_without_panicking() {
    let td = TempDir::new("malformed");
    let base = td.write("base.json", &report("1000.0", "50.0", "2.0"));

    let truncated = td.write("truncated.json", r#"{"model": "fixture-model","#);
    let empty = td.write("empty.json", "");
    let garbage = td.write("garbage.json", "not json at all");
    let missing = td.join("absent.json");
    let dir = td.mkdir("a_directory");

    for (label, path) in [
        ("truncated", &truncated),
        ("empty", &empty),
        ("garbage", &garbage),
        ("missing", &missing),
        ("directory", &dir),
    ] {
        let o = compare(&base, path, &[]);
        assert_eq!(
            o.status.code(),
            Some(1),
            "{label}: unreadable input must exit 1\nstdout:\n{}\nstderr:\n{}",
            stdout(&o),
            stderr(&o)
        );
        assert!(
            stdout(&o).trim().is_empty(),
            "{label}: no table may be printed:\n{}",
            stdout(&o)
        );
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{label}: no error line:\n{e}");
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        assert!(e.contains(&name), "{label}: error must name {name}:\n{e}");
        assert_no_panic(&o, label);
    }
}

#[test]
fn conflicting_flags_are_rejected_cleanly() {
    let td = TempDir::new("flags");
    let base = td.write("base.json", &report("1000.0", "50.0", "2.0"));
    let new = td.write("new.json", &report("1000.0", "50.0", "2.0"));
    let bs = base.to_string_lossy().into_owned();
    let ns = new.to_string_lossy().into_owned();
    let out = td.join("x.json");
    let os = out.to_string_lossy().into_owned();

    // --json は --compare では黙って無視せず拒否する。
    let o = denno(&["bench", "--json", &os, "--compare", &bs, &ns]);
    assert_ne!(o.status.code(), Some(0), "stdout:\n{}", stdout(&o));
    let e = stderr(&o);
    assert!(
        e.contains("--json") && e.contains("--compare-json"),
        "error must point at --compare-json:\n{e}"
    );
    assert!(!out.exists(), "--json must not create a file in compare mode");
    assert_no_panic(&o, "--json with --compare");

    // --compare-json は --compare が必須。
    let o = denno(&["bench", "--compare-json", &os]);
    assert_ne!(o.status.code(), Some(0));
    assert!(
        stderr(&o).contains("--compare-json requires --compare"),
        "stderr:\n{}",
        stderr(&o)
    );
    assert_no_panic(&o, "--compare-json alone");

    // 閾値も --compare が必須。
    let o = denno(&["bench", "--fail-on-regress-pct", "5"]);
    assert_ne!(o.status.code(), Some(0));
    assert!(
        stderr(&o).contains("--fail-on-regress-pct requires --compare"),
        "stderr:\n{}",
        stderr(&o)
    );
    assert_no_panic(&o, "threshold alone");

    // --compare はちょうど 2 値。1 値 / 3 値は usage エラー。
    for args in [
        vec!["bench", "--compare", bs.as_str()],
        vec!["bench", "--compare", bs.as_str(), ns.as_str(), bs.as_str()],
    ] {
        let o = denno(&args);
        assert_ne!(o.status.code(), Some(0), "args={args:?}");
        assert!(!stderr(&o).trim().is_empty(), "args={args:?}: no error text");
        assert_no_panic(&o, "arg count");
    }
}
