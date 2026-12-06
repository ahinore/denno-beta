//! task 4629: `denno bench --compare` の JSON 出力境界を実バイナリで監査する。
//!
//! `crates/denno-cli/tests/cli_bench_json_audit_2246.rs` (task 2246) は
//! 非有限リテラル (NaN / Infinity / 1e400) と閾値の終了コードを広く覆う。
//! 本ファイルは「空 / ゼロ / 巨大な有限値」という統計の境界に絞り、次を固定する:
//!
//! 1. `pp` / `tg` が空のレポート同士でも panic せず、`--compare-json` が
//!    妥当な JSON (schema / rows / regressions=0) を書くこと。
//! 2. base が 0 の速度は変化率を出さず (delta null, verdict "-")、退行に
//!    数えないこと (0 除算の経路が無いこと)。
//! 3. null の f64 フィールド (finite_f64 が非有限を null で書いた形) と
//!    巨大な有限値を読んでも panic せず、出力 JSON に NaN / Infinity が
//!    一切現れないこと。
//! 4. determinism の md5 不一致は行が空でも終了 1 (決定論の退行は閾値に依らない)。
//!
//! ベンチの数値そのものは測らない (モック応答は固定で時間は測れない)。
//! CPU-only・モデル不要。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

const H1: &str = "0123456789abcdef0123456789abcdef";
const H2: &str = "ffffffffffffffffffffffffffffffff";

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
            "denno4629_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, value: &serde_json::Value) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, serde_json::to_string_pretty(value).unwrap()).expect("write fixture");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn denno(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.env_remove("NO_COLOR");
    cmd.env("NO_COLOR", "1");
    cmd.output().expect("spawn denno")
}

fn compare(base: &Path, new: &Path, json_out: &Path) -> Output {
    denno(&[
        "bench",
        "--compare",
        &base.to_string_lossy(),
        &new.to_string_lossy(),
        "--compare-json",
        &json_out.to_string_lossy(),
    ])
}

/// 空の pp / tg を持つ最小レポート。
fn empty_report(model: &str) -> serde_json::Value {
    serde_json::json!({
        "url": "http://127.0.0.1:8098",
        "api": "anthropic",
        "model": model,
        "rounds": 1,
        "seed": 4629,
        "pp": [],
        "tg": [],
        "errors": [],
    })
}

fn read_json(path: &Path) -> serde_json::Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    // 非有限リテラルが混じれば serde_json はここで失敗する。
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}\n{text}", path.display()))
}

/// 出力テキストに非有限リテラルが無いこと。
fn assert_no_nonfinite(text: &str) {
    for bad in ["NaN", "Infinity", "-Infinity"] {
        assert!(!text.contains(bad), "{bad} を含む:\n{text}");
    }
}

#[test]
fn empty_reports_produce_valid_compare_json() {
    let td = TempDir::new("empty");
    let base = td.write("base.json", &empty_report("m"));
    let new = td.write("new.json", &empty_report("m"));
    let out = td.path.join("cmp.json");

    let o = compare(&base, &new, &out);
    assert!(
        o.status.success(),
        "exit={:?} stderr={}",
        o.status,
        String::from_utf8_lossy(&o.stderr)
    );

    let text = std::fs::read_to_string(&out).expect("read compare json");
    assert_no_nonfinite(&text);
    let v = read_json(&out);
    assert_eq!(v["schema"], "denno.bench.compare/1");
    assert_eq!(v["regressions"], 0);
    assert_eq!(v["missing"], 0);
    assert_eq!(v["exit_fail"], false);
    assert!(
        v["rows"].as_array().unwrap().is_empty(),
        "rows={}",
        v["rows"]
    );
    assert_eq!(v["determinism"], "missing");
}

#[test]
fn zero_baseline_is_not_a_regression_and_delta_is_null() {
    let td = TempDir::new("zero");
    let base = td.write(
        "base.json",
        &serde_json::json!({
            "model": "m", "seed": 1,
            "pp": [{"pp_tokens": 512, "depth": 0, "total_tokens": 512,
                    "ttft_ms": 0.0, "pp_tok_s": 0.0, "ttft_runs_ms": [0.0]}],
            "tg": [],
        }),
    );
    let new = td.write(
        "new.json",
        &serde_json::json!({
            "model": "m", "seed": 1,
            "pp": [{"pp_tokens": 512, "depth": 0, "total_tokens": 512,
                    "ttft_ms": 4.0, "pp_tok_s": 1000.0, "ttft_runs_ms": [4.0]}],
            "tg": [],
        }),
    );
    let out = td.path.join("cmp.json");

    let o = compare(&base, &new, &out);
    // base=0 は比較不能 (NoValue) なので退行にしない → 終了 0。
    assert!(
        o.status.success(),
        "exit={:?} stderr={}",
        o.status,
        String::from_utf8_lossy(&o.stderr)
    );

    let text = std::fs::read_to_string(&out).expect("read compare json");
    assert_no_nonfinite(&text);
    let v = read_json(&out);
    let rows = v["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "rows={rows:?}");
    let row = &rows[0];
    assert_eq!(row["metric"], "pp_tok_s");
    assert!(row["delta_pct"].is_null(), "delta_pct={}", row["delta_pct"]);
    assert_eq!(row["verdict"], "-");
    assert_eq!(row["base"], 0.0);
    assert_eq!(row["new"], 1000.0);
    assert_eq!(v["regressions"], 0);
}

#[test]
fn null_and_huge_finite_values_parse_without_nonfinite_output() {
    let td = TempDir::new("nulls");
    // finite_f64 は非有限を null で書く。巨大な有限値 (1e300) も読める。
    let base = td.write(
        "base.json",
        &serde_json::json!({
            "model": "m", "seed": 7,
            "pp": [{"pp_tokens": 512, "depth": 0, "total_tokens": 512,
                    "ttft_ms": null, "pp_tok_s": 1e300, "ttft_runs_ms": [null]}],
            "tg": [],
        }),
    );
    let new = td.write(
        "new.json",
        &serde_json::json!({
            "model": "m", "seed": 7,
            "pp": [{"pp_tokens": 512, "depth": 0, "total_tokens": 512,
                    "ttft_ms": null, "pp_tok_s": 2e300, "ttft_runs_ms": [null]}],
            "tg": [],
        }),
    );
    let out = td.path.join("cmp.json");

    let o = compare(&base, &new, &out);
    // 1e300 -> 2e300 は +100% だが higher_is_better なので退行ではない。
    assert!(
        o.status.success(),
        "exit={:?} stderr={}",
        o.status,
        String::from_utf8_lossy(&o.stderr)
    );

    let text = std::fs::read_to_string(&out).expect("read compare json");
    assert_no_nonfinite(&text);
    let v = read_json(&out);
    let row = &v["rows"].as_array().unwrap()[0];
    // 巨大値でも変化率は有限 (100%) に収まる。
    let delta = row["delta_pct"].as_f64().expect("delta_pct は有限");
    assert!((delta - 100.0).abs() < 1e-6, "delta={delta}");
}

#[test]
fn determinism_mismatch_fails_even_with_empty_rows() {
    let td = TempDir::new("det");
    let base = td.write(
        "base.json",
        &serde_json::json!({
            "model": "m", "seed": 1, "pp": [], "tg": [],
            "determinism": {"tokens": 64, "gen_tokens": 16, "md5": H1,
                            "verified": true, "round_md5": [H1]},
        }),
    );
    let new = td.write(
        "new.json",
        &serde_json::json!({
            "model": "m", "seed": 1, "pp": [], "tg": [],
            "determinism": {"tokens": 64, "gen_tokens": 16, "md5": H2,
                            "verified": true, "round_md5": [H2]},
        }),
    );
    let out = td.path.join("cmp.json");

    let o = compare(&base, &new, &out);
    assert_eq!(
        o.status.code(),
        Some(1),
        "md5 不一致は終了 1: stderr={}",
        String::from_utf8_lossy(&o.stderr)
    );

    let text = std::fs::read_to_string(&out).expect("read compare json");
    assert_no_nonfinite(&text);
    let v = read_json(&out);
    assert_eq!(v["determinism"], "mismatch");
    assert_eq!(v["exit_fail"], true);
}
