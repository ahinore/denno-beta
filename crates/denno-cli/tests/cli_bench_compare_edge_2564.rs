//! task 2564: `denno bench --compare` の数値境界を実バイナリで固定する。
//!
//! `bench_compare_1064.rs` / `bench_compare_audit_1846.rs` /
//! `cli_bench_edge_2359.rs` の補完。ベンチ本体は実行せず、手書きの最小 JSON
//! レポートを一時ディレクトリに置いて CLI だけを動かす (GPU / ネットワーク /
//! モデルファイル不要)。
//!
//! 対象:
//! 1. 基準 0 は「値なし」で退行にしない (逆向きの 0 は -100% の本物の退行)。
//! 2. 完全に同一のファイルは閾値 0 でも 0.00% / Flat / exit 0。
//! 3. 閾値ちょうどは Flat、その 1 段外側だけが REGRESS / improve になる。
//! 4. NaN / Inf の閾値はレポートを読む前に拒否する (有限値は従来どおり通す)。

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
            "denno2564_{}_{}_{}_{}",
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

const H1: &str = "0123456789abcdef0123456789abcdef";
const H2: &str = "ffffffffffffffffffffffffffffffff";

// ---------------------------------------------------------------------------
// 1. 基準 0 は比較不能 ("-") で退行にしない
// ---------------------------------------------------------------------------

#[test]
fn zero_baseline_is_no_value_not_a_regression() {
    let td = TempDir::new("zerobase");
    let base = td.write("base.json", &report("0.0", "0.0", "0.0", H1));
    let new = td.write("new.json", &report("1000.0", "50.0", "2.0", H1));

    // 閾値 0 でも、除算できない行は退行ではない。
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
        assert_eq!(
            row[4], "-",
            "{case}: delta must be '-' for a zero base:\n{t}"
        );
        assert_eq!(row[5], "-", "{case}: verdict must be NoValue:\n{t}");
    }
    let turn2 = find_row(&t, "turn-2 KV reuse");
    assert_eq!(turn2[3], "-", "turn2 delta must be '-':\n{t}");
    assert_eq!(turn2[4], "-", "turn2 verdict must be NoValue:\n{t}");
    assert!(t.contains("regressions: 0"), "invented a regression:\n{t}");
    assert_no_non_finite(&t, "zero-base");
    assert_no_panic(&o, "zero-base");

    // 逆向き: new が 0 なら -100% の本物の退行 (0 除算ガードと混同しない)。
    let zero = td.write("zero.json", &report("0.0", "0.0", "0.0", H1));
    let o = compare(&new, &zero, &["--fail-on-regress-pct", "5"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "0 in the new report is a -100% regression\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    let pp = find_row(&t, "pp512 @ d0");
    assert_eq!(pp[4], "-100.00%", "new=0 must be -100%:\n{t}");
    assert_eq!(pp[5], "REGRESS", "new=0 must be a regression:\n{t}");
    assert_no_non_finite(&t, "zero-new");
    assert_no_panic(&o, "zero-new");
}

// ---------------------------------------------------------------------------
// 2. 同一ファイルは閾値 0 でも Flat / exit 0
// ---------------------------------------------------------------------------

#[test]
fn identical_files_are_flat_at_zero_threshold() {
    let td = TempDir::new("identical");
    let body = report("800.0", "40.0", "2.0", H2);
    let base = td.write("base.json", &body);
    let new = td.write("new.json", &body);

    let o = compare(&base, &new, &["--fail-on-regress-pct", "0"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "identical reports with threshold 0 must exit 0\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    for case in ["pp512 @ d0", "tg128 @ d0"] {
        let row = find_row(&t, case);
        assert_eq!(row[2], row[3], "{case}: base/new must match:\n{t}");
        assert_eq!(row[4], "0.00%", "{case}: zero delta has no sign:\n{t}");
        assert_eq!(row[5], "ok", "{case}: identical must be ok:\n{t}");
    }
    let turn2 = find_row(&t, "turn-2 KV reuse");
    assert_eq!(turn2[3], "0.00%");
    assert_eq!(turn2[4], "ok");
    assert!(t.contains("regressions: 0"), "invented regression:\n{t}");
    assert!(t.contains("| MATCH |"), "same md5 must match:\n{t}");
    assert_no_non_finite(&t, "identical");
    assert_no_panic(&o, "identical");

    // 同じ入力は 2 回でも同じ出力 (表に実行ごとの揺れを持ち込まない)。
    let again = compare(&base, &new, &["--fail-on-regress-pct", "0"]);
    assert_eq!(stdout(&o), stdout(&again), "stdout must be deterministic");

    // --compare-json でも delta は 0.0、exit_fail は false。
    let out = td.join("summary.json");
    let os = out.to_string_lossy().into_owned();
    let bs = base.to_string_lossy().into_owned();
    let ns = new.to_string_lossy().into_owned();
    let j = denno(&[
        "bench",
        "--compare",
        &bs,
        &ns,
        "--compare-json",
        &os,
        "--fail-on-regress-pct",
        "0",
    ]);
    assert_eq!(j.status.code(), Some(0), "stderr:\n{}", stderr(&j));
    let raw = std::fs::read_to_string(&out).expect("summary written");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("summary is valid JSON");
    assert_eq!(v["exit_fail"], false);
    assert_eq!(v["regressions"], 0);
    assert_eq!(v["determinism"], "match");
    for row in v["rows"].as_array().expect("rows") {
        assert_eq!(row["delta_pct"].as_f64(), Some(0.0), "row: {row}");
        assert_eq!(row["verdict"], "ok", "row: {row}");
    }
    assert_no_non_finite(&raw, "summary");
}

// ---------------------------------------------------------------------------
// 3. 閾値ちょうどは Flat、1 段外側だけが判定を変える
// ---------------------------------------------------------------------------

#[test]
fn exact_threshold_is_flat_and_one_step_past_changes_verdict() {
    let td = TempDir::new("boundary");
    // pp だけ動かす。1000 -> 950 は厳密に -5.0%、949 は -5.1%。
    let base = td.write("base.json", &report("1000.0", "50.0", "2.0", H1));

    let exact_down = td.write("down_exact.json", &report("950.0", "50.0", "2.0", H1));
    let o = compare(&base, &exact_down, &["--fail-on-regress-pct", "5"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "exactly -5.0% with a 5% threshold must not fail\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    let pp = find_row(&t, "pp512 @ d0");
    assert_eq!(pp[4], "-5.00%", "delta must be exact:\n{t}");
    assert_eq!(pp[5], "ok", "boundary is inclusive (Flat):\n{t}");
    assert!(
        t.contains("regressions: 0"),
        "no regression at the boundary:\n{t}"
    );
    assert_no_panic(&o, "exact-down");

    let past_down = td.write("down_past.json", &report("949.0", "50.0", "2.0", H1));
    let o = compare(&base, &past_down, &["--fail-on-regress-pct", "5"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "one step past the threshold must fail\nstdout:\n{}\nstderr:\n{}",
        stdout(&o),
        stderr(&o)
    );
    let t = stdout(&o);
    let pp = find_row(&t, "pp512 @ d0");
    assert_eq!(pp[4], "-5.10%", "delta must be -5.1%:\n{t}");
    assert_eq!(pp[5], "REGRESS", "past the threshold is a regression:\n{t}");
    assert!(
        stderr(&o).contains("1 regression(s)"),
        "stderr:\n{}",
        stderr(&o)
    );
    assert_no_panic(&o, "past-down");

    // 改善方向も同じ規則: ちょうど +5.0% は ok、+5.1% で improve (exit 0)。
    let exact_up = td.write("up_exact.json", &report("1050.0", "50.0", "2.0", H1));
    let o = compare(&base, &exact_up, &["--fail-on-regress-pct", "5"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let pp = find_row(&stdout(&o), "pp512 @ d0");
    assert_eq!(pp[4], "+5.00%");
    assert_eq!(pp[5], "ok", "exact +5% is still Flat:\n{}", stdout(&o));

    let past_up = td.write("up_past.json", &report("1051.0", "50.0", "2.0", H1));
    let o = compare(&base, &past_up, &["--fail-on-regress-pct", "5"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);
    let pp = find_row(&t, "pp512 @ d0");
    assert_eq!(pp[4], "+5.10%", "delta must be +5.1%:\n{t}");
    assert_eq!(
        pp[5], "improve",
        "past the threshold is an improvement:\n{t}"
    );
    assert!(
        t.contains("regressions: 0"),
        "improve is not a regression:\n{t}"
    );
    assert_no_non_finite(&t, "past-up");
    assert_no_panic(&o, "past-up");
}

// ---------------------------------------------------------------------------
// 4. NaN / Inf の閾値はレポート読み込みより前に拒否する
// ---------------------------------------------------------------------------

#[test]
fn non_finite_threshold_is_rejected_before_reading_reports() {
    let td = TempDir::new("nonfinite");
    // 存在しないパスを渡す。非有限の拒否がファイル読み込みより先なら、
    // エラーはパス名ではなく閾値の話になる。
    let absent_base = td.join("absent_base.json");
    let absent_new = td.join("absent_new.json");

    for value in ["nan", "NaN", "inf", "-inf", "Infinity", "1e400"] {
        let arg = format!("--fail-on-regress-pct={value}");
        let o = compare(&absent_base, &absent_new, &[arg.as_str()]);
        assert_eq!(
            o.status.code(),
            Some(1),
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
        assert!(
            !e.contains("absent_base.json"),
            "{value}: threshold must be validated before file IO:\n{e}"
        );
        assert_no_panic(&o, value);
    }

    // 対照: 有限の閾値は通り、同じ欠落パスの読み込みエラーになる。
    let o = compare(&absent_base, &absent_new, &["--fail-on-regress-pct", "5"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "finite threshold must pass validation"
    );
    let e = stderr(&o);
    assert!(
        e.contains("absent_base.json"),
        "finite threshold must reach file IO:\n{e}"
    );
    assert!(
        !e.contains("finite number"),
        "finite threshold must not be rejected:\n{e}"
    );
    assert_no_panic(&o, "finite-control");
}
