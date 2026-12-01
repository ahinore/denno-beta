//! task 3689: `docs/ENV_GATES.md` の件数 (Total 行と各 `## PREFIX (N)` 見出し) の検査。
//!
//! `env_gate_consistency_3584.rs` は名前の集合だけを見るので、Total 行や見出しの
//! 数字がずれていても通ってしまう。ここでは文書の構造そのものを固定する:
//!
//! (a) `Total: N names.` の N が表のデータ行数と一致する。
//! (b) 各 `## PREFIX (N)` の N が、その見出し直下のデータ行数と一致する。
//! (c) 各行の名前がその節の接頭辞 (`DENNO_<PREFIX>_...` または `DENNO_<PREFIX>`) を持つ。
//! (d) 節が文書順 (行数の降順、同数は接頭辞の昇順) に並んでいる。
//!
//! 名前の重複と節外の行も併せて検出する。数字を直すだけで通るが、ずれた数字は
//! どの節が何行ずれているかまでメッセージに出す。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

struct Section {
    name: String,
    count: usize,
    line: usize,
    rows: Vec<String>,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない")
}

/// `| `DENNO_..` | ... |` 形式のデータ行から名前を取り出す。
fn row_name(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("| `")?;
    let end = rest.find('`')?;
    let name = &rest[..end];
    if name.starts_with("DENNO_") {
        Some(name)
    } else {
        None
    }
}

/// `## PREFIX (N)` 見出しを (接頭辞, N) に分解する。
fn header(line: &str) -> Option<(&str, usize)> {
    let rest = line.strip_prefix("## ")?;
    let open = rest.rfind(" (")?;
    let close = rest.strip_suffix(')')?;
    let name = &rest[..open];
    let n = close.get(open + 2..)?.parse::<usize>().ok()?;
    if name.is_empty() || name.contains(' ') {
        return None;
    }
    Some((name, n))
}

fn parse(text: &str) -> (Option<usize>, Vec<Section>, Vec<String>) {
    let mut total = None;
    let mut sections: Vec<Section> = Vec::new();
    let mut stray: Vec<String> = Vec::new();

    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        if let Some(rest) = line.strip_prefix("Total: ") {
            if let Some(n) = rest
                .strip_suffix(" names.")
                .and_then(|n| n.parse::<usize>().ok())
            {
                total = Some(n);
            }
            continue;
        }
        if let Some((name, n)) = header(line) {
            sections.push(Section {
                name: name.to_string(),
                count: n,
                line: line_no,
                rows: Vec::new(),
            });
            continue;
        }
        if let Some(row) = row_name(line) {
            match sections.last_mut() {
                Some(s) => s.rows.push(row.to_string()),
                None => stray.push(format!("{line_no}: {row}")),
            }
        }
    }
    (total, sections, stray)
}

#[test]
fn env_gates_doc_counts_match_rows() {
    let path = root().join("docs/ENV_GATES.md");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (total, sections, stray) = parse(&text);

    assert!(
        !sections.is_empty(),
        "docs/ENV_GATES.md に `## PREFIX (N)` 見出しが無い"
    );

    // (b) 見出しの数字 vs その節の行数。
    let mut bad_headers = Vec::new();
    for s in &sections {
        if s.count != s.rows.len() {
            bad_headers.push(format!(
                "  line {}: ## {} ({}) だが実際は {} 行",
                s.line,
                s.name,
                s.count,
                s.rows.len()
            ));
        }
    }
    assert!(
        bad_headers.is_empty(),
        "節の見出し件数が行数と一致しない:\n{}",
        bad_headers.join("\n")
    );

    // (a) Total 行 vs データ行数。
    let rows_total: usize = sections.iter().map(|s| s.rows.len()).sum();
    let total = total.expect("`Total: N names.` 行が無い、または N が数値でない");
    assert_eq!(
        total, rows_total,
        "Total 行の {total} が表のデータ行数 {rows_total} と一致しない"
    );

    // 節外のデータ行 (Total には数えるが、どの節にも属さない)。
    assert!(
        stray.is_empty(),
        "節の外にある表の行 (先頭の `## PREFIX (N)` より前など):\n  {}",
        stray.join("\n  ")
    );

    // (c) 各行がその節の接頭辞を持つ。
    let mut bad_prefix = Vec::new();
    for s in &sections {
        for row in &s.rows {
            let body = &row["DENNO_".len()..];
            let ok = body == s.name || body.starts_with(&format!("{}_", s.name));
            if !ok {
                bad_prefix.push(format!("  ## {}: {row}", s.name));
            }
        }
    }
    assert!(
        bad_prefix.is_empty(),
        "節と接頭辞が合わない行:\n{}",
        bad_prefix.join("\n")
    );

    // 名前の重複 (Total は行数なので、重複すると件数だけ合って中身がずれる)。
    let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
    let mut dups = Vec::new();
    for s in &sections {
        for row in &s.rows {
            if let Some(prev) = seen.insert(row.as_str(), s.name.as_str()) {
                dups.push(format!("  {row}: ## {prev} と ## {}", s.name));
            }
        }
    }
    assert!(dups.is_empty(), "重複した名前:\n{}", dups.join("\n"));

    // (d) 文書順 = 行数の降順、同数は接頭辞の昇順。
    let mut bad_order = Vec::new();
    for w in sections.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let ordered = a.count > b.count || (a.count == b.count && a.name < b.name);
        if !ordered {
            bad_order.push(format!(
                "  line {}: ## {} ({}) の後に ## {} ({})",
                b.line, a.name, a.count, b.name, b.count
            ));
        }
    }
    assert!(
        bad_order.is_empty(),
        "節の並びが「行数の降順、同数は接頭辞の昇順」になっていない:\n{}",
        bad_order.join("\n")
    );
}
