//! task 3704: `build_ptx.sh` の target 一覧・名前表・収録 `.ptx`・読み込み側の一致。
//!
//! `targets_all` は長い 1 行だったので、カーネルを 1 本足すたびに並列ブランチが
//! 同じ行で衝突していた。ここではスクリプトを **読むだけ** (nvcc は無い) で、
//!   1. `targets_all` に同じ target が 2 回出ない
//!   2. `targets_all` の全 target に `spec()` の名前表の行がある (逆も重複しない)
//!   3. Rust が埋め込む / 実行時に読む `.ptx` は、どれかの target が作る名前
//! を検査する。`.cu` / `.ptx` は触らない (再生成は lab の仕事)。
//!
//! 直し方はスクリプト側: target を足すときは `targets_all` と `spec()` の両方に
//! 1 行ずつ足す。`.ptx` を読む側を足したのに target が無いときは
//! `bash build_ptx.sh --list` に出る名前と揃える。

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const BUILD_PTX_SH: &str = include_str!("../kernels/build_ptx.sh");

/// 意図的な例外: target ではない `.ptx` 名が Rust に現れてよいもの。
/// 現時点では 1 本も無い (全参照が target 由来)。将来「門番テスト用のダミー名」
/// などを足すときだけ 1 行増やす。空のままでも下の古い行の検査は効く。
const PTX_ALLOW: &[(&str, &str)] = &[];

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// `targets_all=( ... )` を順序どおり返す。1 行でも 1 target 1 行でも読める。
fn targets_all() -> Vec<String> {
    let start = BUILD_PTX_SH
        .find("targets_all=(")
        .expect("build_ptx.sh に targets_all が無い");
    let rest = &BUILD_PTX_SH[start + "targets_all=(".len()..];
    let end = rest.find(')').expect("targets_all の閉じ括弧が無い");
    let mut out = Vec::new();
    for line in rest[..end].lines() {
        // 行内コメント (`# ...`) は target ではない。
        let body = match line.find('#') {
            Some(i) => &line[..i],
            None => line,
        };
        out.extend(body.split_whitespace().map(str::to_string));
    }
    out
}

/// `spec()` の `name) echo "src|mode[|arch]"` 行を (name, src) で返す。
/// 重複した case 行も落とさずに残す (重複そのものを検査する)。
fn spec_rows() -> Vec<(String, String)> {
    let mut rows = Vec::new();
    for line in BUILD_PTX_SH.lines() {
        let t = line.trim_start();
        let Some(rp) = t.find(')') else { continue };
        let name = &t[..rp];
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let rest = &t[rp + 1..];
        let Some(q) = rest.find("echo \"") else {
            continue;
        };
        let body = &rest[q + "echo \"".len()..];
        let Some(end) = body.find('"') else { continue };
        let spec = &body[..end];
        let src = spec.split('|').next().unwrap_or("");
        rows.push((name.to_string(), src.to_string()));
    }
    rows
}

fn spec_map() -> BTreeMap<String, String> {
    spec_rows().into_iter().collect()
}

/// 文字列リテラルの中身を集める (`\"` のエスケープだけ考慮)。
fn string_literals(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    let mut esc = false;
    for c in src.chars() {
        if !in_str {
            if c == '"' {
                in_str = true;
                cur.clear();
            }
            continue;
        }
        if esc {
            cur.push(c);
            esc = false;
        } else if c == '\\' {
            esc = true;
        } else if c == '"' {
            out.push(std::mem::take(&mut cur));
            in_str = false;
        } else {
            cur.push(c);
        }
    }
    out
}

/// `crates/denno-engine/src` 配下の `.rs` が文字列で参照する `kernels_*.ptx`。
fn referenced_ptx() -> BTreeSet<String> {
    fn walk(dir: &Path, out: &mut BTreeSet<String>) {
        let entries =
            fs::read_dir(dir).unwrap_or_else(|e| panic!("{} を読めない: {e}", dir.display()));
        for entry in entries {
            let path = entry.expect("read_dir の要素").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("{} を読めない: {e}", path.display()));
                for lit in string_literals(&text) {
                    if !lit.ends_with(".ptx") {
                        continue;
                    }
                    let file = lit.rsplit('/').next().unwrap_or(&lit);
                    if file.starts_with("kernels_") {
                        out.insert(file.to_string());
                    }
                }
            }
        }
    }
    let mut out = BTreeSet::new();
    walk(&manifest_dir().join("src"), &mut out);
    out
}

/// 1. `targets_all` に重複が無い。
#[test]
fn targets_all_has_no_duplicates() {
    let targets = targets_all();
    assert!(!targets.is_empty(), "targets_all が空");
    let mut seen = BTreeSet::new();
    let mut dups = Vec::new();
    for t in &targets {
        if !seen.insert(t.clone()) {
            dups.push(t.clone());
        }
    }
    assert!(
        dups.is_empty(),
        "targets_all に同じ target が 2 回出る: {dups:?} (1 本ずつに直す)"
    );
}

/// 2. `targets_all` の全 target に `spec()` の行がある。名前表側の重複も無い。
#[test]
fn every_target_has_one_spec_row() {
    let rows = spec_rows();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (name, _) in &rows {
        *counts.entry(name.as_str()).or_default() += 1;
    }
    let dup: Vec<&str> = counts
        .iter()
        .filter(|(_, &n)| n > 1)
        .map(|(&k, _)| k)
        .collect();
    assert!(
        dup.is_empty(),
        "spec() の名前表に同じ target が 2 行ある: {dup:?} (case は先勝ちなので 2 行目は死んでいる)"
    );

    let specs = spec_map();
    let missing: Vec<String> = targets_all()
        .into_iter()
        .filter(|t| !specs.contains_key(t))
        .collect();
    assert!(
        missing.is_empty(),
        "targets_all にあるが spec() に無い target: {missing:?} (build_ptx.sh の名前表に足す)"
    );

    // 名前表の src は kernels/ に実在すること (typo をここで止める)。
    let kernels = manifest_dir().join("kernels");
    let missing_src: Vec<String> = specs
        .iter()
        .filter(|(_, src)| !kernels.join(src).is_file())
        .map(|(t, src)| format!("{t} -> {src}"))
        .collect();
    assert!(
        missing_src.is_empty(),
        "spec() のソースが kernels/ に無い: {missing_src:?}"
    );
}

/// 3. Rust が参照する `.ptx` は、どれかの target が作る名前。
#[test]
fn every_referenced_ptx_is_produced_by_a_target() {
    let produced: BTreeSet<String> = spec_map()
        .keys()
        .map(|t| format!("kernels_{t}.ptx"))
        .collect();
    let referenced = referenced_ptx();
    assert!(
        referenced.contains("kernels_moe_v3.ptx"),
        "src の .ptx 参照を 1 本も拾えていない (走査が壊れている)"
    );

    let allowed: BTreeSet<&str> = PTX_ALLOW.iter().map(|(n, _)| *n).collect();
    let unknown: Vec<&String> = referenced
        .iter()
        .filter(|n| !produced.contains(*n) && !allowed.contains(n.as_str()))
        .collect();
    assert!(
        unknown.is_empty(),
        "target が作らない .ptx を Rust が読んでいる: {unknown:?} \
         (build_ptx.sh に target を足すか、読み込み側を直す)"
    );

    // allow-list が古くなっていないこと (参照が消えたら行も消す)。
    let stale: Vec<&str> = allowed
        .iter()
        .copied()
        .filter(|n| !referenced.contains(*n))
        .collect();
    assert!(
        stale.is_empty(),
        "PTX_ALLOW の名前がもう参照されていない: {stale:?} (allow-list から消す)"
    );
}

/// 4. 収録 `.ptx` はすべて target が作る名前 (孤立ファイルを許さない)。
///    ここだけは「ファイル -> target」の向き。legacy の A/B 用も target を持つ。
#[test]
fn every_shipped_ptx_has_a_target() {
    let produced: BTreeSet<String> = spec_map()
        .keys()
        .map(|t| format!("kernels_{t}.ptx"))
        .collect();
    let dir = manifest_dir().join("kernels");
    let mut orphans = Vec::new();
    let mut n = 0usize;
    for entry in fs::read_dir(&dir).expect("kernels/ を読めない") {
        let path = entry.expect("read_dir の要素").path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.ends_with(".ptx") {
            continue;
        }
        n += 1;
        if !produced.contains(name) {
            orphans.push(name.to_string());
        }
    }
    assert!(n > 0, "kernels/ に .ptx が 1 本も無い");
    assert!(
        orphans.is_empty(),
        "どの target も作らない .ptx が収録されている: {orphans:?}"
    );
}
