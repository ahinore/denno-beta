//! task 2359: `denno bench --compare` の境界・欠落フィールド・終了コードの端を固定する。
//!
//! `bench_compare_audit_1846.rs` の補完。ベンチ本体は実行せず、手書きの最小 JSON
//! レポートを一時ディレクトリに置いて CLI バイナリだけを動かす (GPU / ネットワーク /
//! モデルファイル不要)。
//!
//! 対象:
//! 1. 完全に同一の base/new は 0.00% かつ exit 0 (閾値 0 でも退行にしない)。
//! 2. 欠落ファイルは panic せず exit 1、ファイル名を含むエラー。
//! 3. 非 JSON (空 / 平文 / JSON 配列 / 壊れた JSON) も exit 1。
//! 4. `--fail-on-regress-pct` の閾値ちょうど / 直外の判定と、非有限値 (nan/inf) の拒否。
//! 5. `--compare-json` の有効な JSON 出力 (ファイル / `-` / 退行時も書く)。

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
            "denno2359_{}_{}_{}_{}",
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
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// pp / tg / turn-2 / determinism を持つ最小レポート。
fn report(pp_tok_s: &str, tg_tok_s: &str, speedup: &str, md5: &str) -> String {
    format!(
        r#"{{
  "url": "http://127.0.0.1:8098",
  "api": "anthropic",
  "model": "fixture-model",
  "rounds": 3,
  "pp": [{{"pp_tokens": 512, "depth": 0, "pp_tok_s": {pp_tok_s}}}],
  "tg": [{{"depth": 0, "gen_tokens": 128, "tg_tok_s": {tg_tok_s}}}],
  "turn2": {{"depth": 2048, "speedup": {speedup}}},
  "determinism": {{"tokens": 512, "gen_tokens": 16, "md5": "{md5}", "verified": true}}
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

fn find_row(text: &str, case: &str) -> Vec<String> {
    text.lines()
        .find(|l| l.starts_with('|') && l.contains(case))
        .map(cells)
        .unwrap_or_else(|| panic!("no row for {case}:\n{text}"))
}

/// `--compare-json -` の stdout から、表の後ろに付く要約 JSON を取り出す。
fn json_from_stdout(text: &str) -> serde_json::Value {
    // 表の後ろに pretty JSON が続く。先頭行が `{` の最後のブロックを取る。
    let start = text
        .rfind("\n{\n")
        .unwrap_or_else(|| panic!("no summary JSON in stdout:\n{text}"))
        + 1;
    serde_json::from_str(&text[start..]).expect("summary JSON parses")
}

// ---------------------------------------------------------------------------
// 1. 同一レポート: 0.00% / exit 0
// ---------------------------------------------------------------------------

#[test]
fn identical_reports_are_zero_delta_and_exit_zero() {
    let td = TempDir::new("identical");
    let body = report("800.0", "40.0", "2.0", "deadbeefdeadbeefdeadbeefdeadbeef");
    let base = td.write("base.json", &body);
    let new = td.write("new.json", &body);

    // 閾値なし。
    let o = compare(&base, &new, &[]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "identical reports must exit 0\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    for case in ["pp512 @ d0", "tg128 @ d0"] {
        let row = find_row(&t, case);
        assert_eq!(row[2], row[3], "{case}: base/new must match:\n{t}");
        assert_eq!(
            row[4], "0.00%",
            "{case}: zero delta must not carry a sign:\n{t}"
        );
        assert_eq!(row[5], "ok", "{case}: identical must be ok:\n{t}");
    }
    let turn2 = find_row(&t, "turn-2 KV reuse");
    assert_eq!(turn2[3], "0.00%");
    assert_eq!(turn2[4], "ok");
    assert!(t.contains("regressions: 0"), "invented regression:\n{t}");
    assert!(t.contains("MATCH"), "same md5 must match:\n{t}");
    assert_no_non_finite(&t, "identical");
    assert_no_panic(&o, "identical");

    // 閾値 0 でも「変化なし」は退行ではない (境界の下限)。
    let o = compare(&base, &new, &["--fail-on-regress-pct", "0"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "threshold 0 on identical input must exit 0\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    assert!(stdout(&o).contains("regressions: 0"));
    assert_no_panic(&o, "identical threshold 0");
}

// ---------------------------------------------------------------------------
// 2. 欠落ファイル
// ---------------------------------------------------------------------------

#[test]
fn missing_files_exit_one_and_name_the_path() {
    let td = TempDir::new("missing");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let absent = td.join("absent.json");

    // base 欠落 / new 欠落 / 両方欠落。
    for (label, b, n, named) in [
        ("base", absent.as_path(), base.as_path(), "absent.json"),
        ("new", base.as_path(), absent.as_path(), "absent.json"),
        ("both", absent.as_path(), absent.as_path(), "absent.json"),
    ] {
        let o = compare(b, n, &[]);
        assert_eq!(
            o.status.code(),
            Some(1),
            "{label}: missing file must exit 1\nstdout:\n{}\nstderr:\n{}",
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
        assert!(e.contains(named), "{label}: error must name {named}:\n{e}");
        assert_no_panic(&o, label);
    }
}

// ---------------------------------------------------------------------------
// 3. 非 JSON 入力
// ---------------------------------------------------------------------------

#[test]
fn non_json_inputs_exit_one_without_a_table() {
    let td = TempDir::new("nonjson");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));

    let cases: [(&str, &str); 4] = [
        ("empty.json", ""),
        ("plain.json", "not json at all\n"),
        ("array.json", "[1, 2, 3]"),
        ("truncated.json", r#"{"model": "fixture-model","#),
    ];

    for (name, body) in cases {
        let bad = td.write(name, body);
        let o = compare(&base, &bad, &[]);
        assert_eq!(
            o.status.code(),
            Some(1),
            "{name}: non-JSON must exit 1\nstdout:\n{}\nstderr:\n{}",
            stdout(&o),
            stderr(&o)
        );
        assert!(
            stdout(&o).trim().is_empty(),
            "{name}: no table may be printed:\n{}",
            stdout(&o)
        );
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{name}: no error line:\n{e}");
        assert!(e.contains(name), "{name}: error must name the file:\n{e}");
        assert_no_panic(&o, name);
    }
}

// ---------------------------------------------------------------------------
// 4. 閾値の境界と非有限値
// ---------------------------------------------------------------------------

#[test]
fn threshold_boundary_is_inclusive_flat() {
    let td = TempDir::new("boundary");
    // pp 800 -> 900 = +12.5% (厳密)。tg は不変にして pp の境界だけを見る。
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let new = td.write("new.json", &report("900.0", "40.0", "2.0", "aaaa"));

    // ちょうど閾値は「超えていない」ので Flat、exit 0。
    let o = compare(&base, &new, &["--fail-on-regress-pct", "12.5"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "exact +12.5% with 12.5% threshold must not fail\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    assert_eq!(find_row(&t, "pp512 @ d0")[5], "ok", "delta:\n{t}");
    assert_eq!(find_row(&t, "pp512 @ d0")[4], "+12.50%", "delta:\n{t}");
    assert_eq!(find_row(&t, "tg128 @ d0")[5], "ok");
    assert!(t.contains("regressions: 0"), "no regression expected:\n{t}");
    assert_no_panic(&o, "exact threshold");
}

#[test]
fn threshold_just_below_delta_flips_the_verdict() {
    let td = TempDir::new("justbelow");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let new = td.write("new.json", &report("900.0", "30.0", "2.0", "aaaa"));

    // pp は +12.5%: 12.49 なら改善、12.5 なら Flat。
    let o = compare(&base, &new, &["--fail-on-regress-pct", "12.49"]);
    let t = stdout(&o);
    assert_eq!(find_row(&t, "pp512 @ d0")[5], "improve", "delta:\n{t}");

    // tg は -25%: 25 なら Flat (exit 0)、24.99 なら退行 (exit 1)。
    let o = compare(&base, &new, &["--fail-on-regress-pct", "25"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "exact -25% with 25% threshold must not fail\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    assert_eq!(find_row(&stdout(&o), "tg128 @ d0")[5], "ok");

    let o = compare(&base, &new, &["--fail-on-regress-pct", "24.99"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "just past the threshold must fail\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    assert_eq!(find_row(&stdout(&o), "tg128 @ d0")[5], "REGRESS");
    assert!(
        stderr(&o).contains("1 regression(s)"),
        "stderr:\n{}",
        stderr(&o)
    );
    assert_no_panic(&o, "24.99");
}

#[test]
fn non_finite_threshold_values_are_rejected() {
    let td = TempDir::new("nonfinite");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let new = td.write("new.json", &report("400.0", "20.0", "1.0", "aaaa"));

    for value in ["nan", "NaN", "inf", "-inf", "Infinity", "1e400"] {
        let arg = format!("--fail-on-regress-pct={value}");
        let o = compare(&base, &new, &[arg.as_str()]);
        assert_ne!(
            o.status.code(),
            Some(0),
            "{value}: non-finite threshold must be rejected\nstdout:\n{}\nstderr:\n{}",
            stdout(&o),
            stderr(&o)
        );
        assert!(
            stdout(&o).trim().is_empty(),
            "{value}: no table may be printed:\n{}",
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

    // 有限の巨大値は受理され、-50% はその内側なので exit 0。
    let o = compare(&base, &new, &["--fail-on-regress-pct=1e308"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "finite huge threshold must be accepted\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    assert_eq!(find_row(&stdout(&o), "tg128 @ d0")[5], "ok");
    assert_no_non_finite(&stdout(&o), "1e308");
}

// ---------------------------------------------------------------------------
// 5. `--compare-json` の有効な JSON 出力
// ---------------------------------------------------------------------------

#[test]
fn compare_json_file_is_valid_and_matches_the_table() {
    let td = TempDir::new("jsonfile");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let new = td.write("new.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let out = td.join("summary.json");

    let o = denno(&[
        "bench",
        "--compare",
        &base.to_string_lossy(),
        &new.to_string_lossy(),
        "--compare-json",
        &out.to_string_lossy(),
    ]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(
        stderr(&o).contains("wrote"),
        "stderr must confirm the write:\n{}",
        stderr(&o)
    );

    let raw = std::fs::read_to_string(&out).expect("summary written");
    assert_no_non_finite(&raw, "summary json");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("summary is valid JSON");

    assert_eq!(v["schema"], "denno.bench.compare/1");
    assert_eq!(v["base"]["model"], "fixture-model");
    assert_eq!(v["new"]["model"], "fixture-model");
    assert_eq!(v["threshold_pct"], serde_json::Value::Null);
    assert_eq!(v["determinism"], "match");
    assert_eq!(v["regressions"], 0);
    assert_eq!(v["missing"], 0);
    assert_eq!(v["exit_fail"], false);

    let rows = v["rows"].as_array().expect("rows array");
    assert_eq!(rows.len(), 2, "rows: {rows:?}");
    for r in rows {
        assert_eq!(r["delta_pct"].as_f64(), Some(0.0), "row: {r}");
        assert_eq!(r["verdict"], "ok");
    }
    let turn2 = &v["turn2"];
    assert_eq!(turn2["delta_pct"].as_f64(), Some(0.0));
    assert_eq!(turn2["verdict"], "ok");

    // 閾値を渡すと threshold_pct に反映される。
    let out2 = td.join("summary_threshold.json");
    let o = denno(&[
        "bench",
        "--compare",
        &base.to_string_lossy(),
        &new.to_string_lossy(),
        "--fail-on-regress-pct",
        "5",
        "--compare-json",
        &out2.to_string_lossy(),
    ]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out2).expect("summary written"))
            .expect("valid JSON");
    assert_eq!(v["threshold_pct"].as_f64(), Some(5.0));
}

#[test]
fn compare_json_dash_writes_valid_json_to_stdout() {
    let td = TempDir::new("jsondash");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let new = td.write("new.json", &report("900.0", "30.0", "2.0", "aaaa"));

    let o = denno(&[
        "bench",
        "--compare",
        &base.to_string_lossy(),
        &new.to_string_lossy(),
        "--compare-json",
        "-",
        "--fail-on-regress-pct",
        "5",
    ]);
    // tg -25% は退行なので exit 1。JSON はその前に stdout へ書かれる。
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let v = json_from_stdout(&stdout(&o));
    assert_eq!(v["schema"], "denno.bench.compare/1");
    assert_eq!(v["regressions"], 1);
    assert_eq!(v["exit_fail"], true);
    let tg = v["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .find(|r| r["case"].as_str().unwrap_or("").starts_with("tg128"))
        .expect("tg row");
    assert_eq!(tg["verdict"], "REGRESS");
    assert_eq!(tg["delta_pct"].as_f64(), Some(-25.0));
    assert_no_non_finite(&stdout(&o), "dash json");
}

#[test]
fn compare_json_is_written_even_when_the_run_fails() {
    let td = TempDir::new("jsonfail");
    let base = td.write("base.json", &report("800.0", "40.0", "2.0", "aaaa"));
    let new = td.write("new.json", &report("400.0", "20.0", "1.0", "aaaa"));
    let out = td.join("failing.json");

    let o = denno(&[
        "bench",
        "--compare",
        &base.to_string_lossy(),
        &new.to_string_lossy(),
        "--fail-on-regress-pct",
        "5",
        "--compare-json",
        &out.to_string_lossy(),
    ]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(
        out.exists(),
        "summary must be written before the non-zero exit\nstderr:\n{}",
        stderr(&o)
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).expect("summary written"))
            .expect("valid JSON");
    assert_eq!(v["schema"], "denno.bench.compare/1");
    assert_eq!(v["threshold_pct"].as_f64(), Some(5.0));
    assert_eq!(v["exit_fail"], true);
    assert!(v["regressions"].as_u64().unwrap_or(0) >= 1);
    assert_no_panic(&o, "json on failure");
}
