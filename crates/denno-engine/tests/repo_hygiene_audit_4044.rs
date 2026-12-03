//! task 4044: ワークスペース衛生の不変条件を固定する。
//!
//! 複数エージェントのコミットが積み上がる中で、私設 LAN IP、実 `/home/<user>` パス、
//! 本番 `src/` に残った `dbg!`、不正 UTF-8 / NUL 混入、`Cargo.toml` の members と
//! `crates/` 配下の実体のずれを、決定論的な CPU テストで検出する。
//!
//! 対象は追跡済みのワークスペースソース (`crates/*/src/**/*.rs`、`docs/ENV_GATES.md`、
//! `Cargo.toml`)。除外は「明示的なテスト/カナリア」だけに限る:
//!
//! - `src/` 配下でも `tests/` ディレクトリ配下、`tests.rs` / `test_*.rs` / `*_test.rs`
//!   という名前のファイルは対象外
//! - `#[cfg(test)]` が付いたモジュール/項目の本体はマスクする。マスク時は文字列・
//!   文字リテラル・行/ブロックコメントを読み飛ばして波括弧の対応を取るので、
//!   テスト本体に `{` を含む JSON 文字列などがあっても本番コードを巻き込まない
//! - 行に `hygiene-audit: allow` を含む場合は明示的なカナリア用オプトアウトとして
//!   その行だけ検査しない (理由をコメントで添えること)
//!
//! 失敗時はファイル・行番号・該当行を出す。数値経路や既定値には一切触れない。

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// リポジトリルート。統合テストの `CARGO_MANIFEST_DIR` は `crates/denno-engine`。
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない")
}

fn rel(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// `dir` 以下の `.rs` を再帰的に集め、パス順に並べて返す (決定論的)。
fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return,
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// 本番ソースの `.rs`。テスト/カナリア用のファイルは明示的に除く。
fn production_src_files(root: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    let crates = root.join("crates");
    let mut crate_dirs: Vec<PathBuf> = fs::read_dir(&crates)
        .expect("crates/ が読めない")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    crate_dirs.sort();
    for crate_dir in crate_dirs {
        let src = crate_dir.join("src");
        if src.is_dir() {
            collect_rs(&src, &mut all);
        }
    }
    all.retain(|path| {
        let text = path.to_string_lossy().replace('\\', "/");
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        !text.contains("/src/tests/")
            && !text.contains("/src/test/")
            && name != "tests.rs"
            && !name.starts_with("test_")
            && !name.ends_with("_test.rs")
    });
    all
}

fn docs_markdown_files(root: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(root.join("docs"))
        .expect("docs/ が読めない")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md"))
        .collect();
    out.sort();
    out
}

/// `#[cfg(test)]` 付きの項目本体を空白で置き換える。改行は残すので行番号は保たれる。
fn mask_cfg_test(src: &str) -> String {
    const ATTR: &str = "#[cfg(test)]";
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut pending = false;
    let mut masking = false;
    let mut depth = 0i32;

    while i < b.len() {
        if !masking && b[i..].starts_with(ATTR.as_bytes()) {
            pending = true;
            out.push_str(&" ".repeat(ATTR.len()));
            i += ATTR.len();
            continue;
        }

        if masking {
            match b[i] {
                b'\n' => {
                    out.push('\n');
                    i += 1;
                }
                b'{' => {
                    depth += 1;
                    out.push(' ');
                    i += 1;
                }
                b'}' => {
                    depth -= 1;
                    out.push(' ');
                    i += 1;
                    if depth == 0 {
                        masking = false;
                    }
                }
                _ => {
                    // 文字列/文字/コメント内の波括弧で深さを狂わせない。
                    let skipped = skip_non_code(b, i);
                    out.push_str(&" ".repeat(skipped));
                    i += skipped;
                }
            }
            continue;
        }

        if pending {
            match b[i] {
                b'{' => {
                    masking = true;
                    pending = false;
                    depth = 1;
                    out.push(' ');
                    i += 1;
                    continue;
                }
                b';' => {
                    // `#[cfg(test)] use ...;` のような本体なし項目。
                    pending = false;
                    out.push(';');
                    i += 1;
                    continue;
                }
                b'\n' => {
                    out.push('\n');
                    i += 1;
                    continue;
                }
                _ => {
                    out.push(' ');
                    i += 1;
                    continue;
                }
            }
        }

        // 通常領域。波括弧の対応は mask 中だけ見ればよいので素通し。
        let ch_len = utf8_len(b[i]);
        out.push_str(&src[i..i + ch_len]);
        i += ch_len;
    }
    out
}

/// コード外 (文字列・文字リテラル・コメント) の開始位置なら、その範囲の長さを返す。
/// それ以外は 1。`mask_cfg_test` のマスク中にだけ使う。
fn skip_non_code(b: &[u8], i: usize) -> usize {
    match b[i] {
        b'/' if b.get(i + 1) == Some(&b'/') => {
            let mut j = i;
            while j < b.len() && b[j] != b'\n' {
                j += 1;
            }
            j - i
        }
        b'/' if b.get(i + 1) == Some(&b'*') => {
            let mut j = i + 2;
            let mut depth = 1;
            while j < b.len() && depth > 0 {
                if b[j..].starts_with(b"/*") {
                    depth += 1;
                    j += 2;
                } else if b[j..].starts_with(b"*/") {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            j - i
        }
        b'"' => {
            let mut j = i + 1;
            while j < b.len() {
                match b[j] {
                    b'\\' => j += 2,
                    b'"' => {
                        j += 1;
                        break;
                    }
                    _ => j += 1,
                }
            }
            j.min(b.len()) - i
        }
        b'\'' => {
            // 文字リテラル `'x'` / `'\n'`。ライフタイム `'a` は 1 バイト扱い。
            if b.get(i + 1) == Some(&b'\\') {
                let mut j = i + 2;
                while j < b.len() && b[j] != b'\'' {
                    j += 1;
                }
                (j + 1).min(b.len()) - i
            } else if b.get(i + 2) == Some(&b'\'') {
                3
            } else {
                1
            }
        }
        _ => 1,
    }
}

fn utf8_len(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}

/// 私設 LAN IP の開始位置を探す。`192.168.`、`10.0.`、`172.16.`-`172.31.` のみ。
fn find_private_ip(s: &str) -> Option<String> {
    let b = s.as_bytes();
    // 直前が数字/ドットなら IP の途中 (例: 110.0.1.2 の "10.0.") なので拾わない。
    let starts_token = |i: usize| i == 0 || !(b[i - 1].is_ascii_digit() || b[i - 1] == b'.');
    for i in 0..b.len() {
        if !starts_token(i) {
            continue;
        }
        if b[i..].starts_with(b"192.168.") {
            return Some("192.168.".to_string());
        }
        if b[i..].starts_with(b"10.0.") {
            return Some("10.0.".to_string());
        }
        if b[i..].starts_with(b"172.") {
            let mut j = i + 4;
            let start = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > start && b.get(j) == Some(&b'.') {
                let oct: u32 = s[start..j].parse().unwrap_or(0);
                if (16..=31).contains(&oct) {
                    return Some(format!("172.{oct}."));
                }
            }
        }
    }
    None
}

/// `/home/<user>` 形式の実ユーザーパス。`/home/` 単体や URL 内の言及は拾わない。
fn find_home_path(s: &str) -> Option<String> {
    let b = s.as_bytes();
    for i in 0..b.len() {
        if b[i..].starts_with(b"/home/") {
            let next = b.get(i + 6).copied();
            if let Some(c) = next {
                if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b'.' {
                    return Some("/home/".to_string());
                }
            }
        }
    }
    None
}

/// 行単位で検査し、`path:line: 理由: 該当行` を集める。
fn scan_lines(
    label: &str,
    path: &Path,
    text: &str,
    mut check: impl FnMut(&str) -> Option<String>,
) -> Vec<String> {
    let mut hits = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.contains("hygiene-audit: allow") {
            continue;
        }
        if let Some(reason) = check(line) {
            let trimmed = line.trim();
            let shown: String = trimmed.chars().take(160).collect();
            hits.push(format!(
                "{label}:{}:{}: {reason}: {shown}",
                path.display(),
                idx + 1
            ));
        }
    }
    hits
}

#[test]
fn production_sources_have_no_private_ip_or_home_paths() {
    let root = root();
    let mut hits = Vec::new();
    for path in production_src_files(&root) {
        let bytes = fs::read(&path).expect("ソースが読めない");
        let text = String::from_utf8_lossy(&bytes);
        let masked = mask_cfg_test(&text);
        hits.extend(scan_lines("private-ip", &path, &masked, |line| {
            find_private_ip(line).map(|m| format!("私設 IP {m}"))
        }));
        hits.extend(scan_lines("home-path", &path, &masked, |line| {
            find_home_path(line).map(|m| format!("実ユーザーパス {m}"))
        }));
    }

    // docs/ENV_GATES.md は生成物だが、公開ドキュメントなので同じ基準で見る。
    let env_gates = root.join("docs/ENV_GATES.md");
    let text = fs::read_to_string(&env_gates).expect("docs/ENV_GATES.md が読めない");
    hits.extend(scan_lines("private-ip", &env_gates, &text, |line| {
        find_private_ip(line).map(|m| format!("私設 IP {m}"))
    }));
    hits.extend(scan_lines("home-path", &env_gates, &text, |line| {
        find_home_path(line).map(|m| format!("実ユーザーパス {m}"))
    }));

    assert!(
        hits.is_empty(),
        "本番ソース/公開ドキュメントに私設 IP か実ユーザーパスが混入している ({} 件):\n{}",
        hits.len(),
        hits.join("\n")
    );
}

#[test]
fn production_sources_have_no_dbg_macros() {
    let root = root();
    let mut hits = Vec::new();
    for path in production_src_files(&root) {
        let bytes = fs::read(&path).expect("ソースが読めない");
        let text = String::from_utf8_lossy(&bytes);
        let masked = mask_cfg_test(&text);
        hits.extend(scan_lines("dbg", &path, &masked, |line| {
            let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
            compact
                .contains("dbg!(")
                .then(|| "本番コードに dbg!".to_string())
        }));
    }
    assert!(
        hits.is_empty(),
        "本番 src/ に dbg! が残っている ({} 件):\n{}",
        hits.len(),
        hits.join("\n")
    );
}

#[test]
fn sources_and_docs_are_valid_utf8_without_nul_bytes() {
    let root = root();
    let mut problems = Vec::new();

    let mut files = production_src_files(&root);
    files.extend(docs_markdown_files(&root));
    files.push(root.join("docs/ENV_GATES.md"));
    files.sort();
    files.dedup();

    for path in files {
        let bytes = fs::read(&path).expect("ファイルが読めない");
        if let Some(at) = bytes.iter().position(|&b| b == 0) {
            problems.push(format!("{}: NUL バイト (offset {at})", path.display()));
            continue;
        }
        if let Err(err) = std::str::from_utf8(&bytes) {
            problems.push(format!(
                "{}: 不正 UTF-8 (offset {}, {})",
                path.display(),
                err.valid_up_to(),
                err
            ));
        }
    }

    assert!(
        problems.is_empty(),
        "不正 UTF-8 / NUL 混入 ({} 件):\n{}",
        problems.len(),
        problems.join("\n")
    );
}

/// `Cargo.toml` の `members = [...]` から引用符内のパスを集める。
fn workspace_members(manifest: &str) -> Vec<String> {
    let mut members = Vec::new();
    let mut in_members = false;
    for line in manifest.lines() {
        let trimmed = line.trim();
        if !in_members {
            if trimmed.starts_with("members") && trimmed.contains('[') {
                in_members = true;
            } else {
                continue;
            }
        }
        let mut rest = trimmed;
        if let Some(start) = rest.find('[') {
            rest = &rest[start + 1..];
        }
        // 引用符で分割し、奇数番目 (引用符の内側) だけを members とみなす。
        for (idx, part) in rest.split('"').enumerate() {
            if idx % 2 == 1 {
                members.push(part.to_string());
            }
        }
        if trimmed.contains(']') {
            break;
        }
    }
    members
}

#[test]
fn cargo_workspace_members_match_crates_on_disk() {
    let root = root();
    let manifest_path = root.join("Cargo.toml");
    let manifest = fs::read_to_string(&manifest_path).expect("Cargo.toml が読めない");
    let members: BTreeSet<String> = workspace_members(&manifest).into_iter().collect();
    assert!(
        !members.is_empty(),
        "Cargo.toml の workspace members を 1 件も解釈できなかった"
    );

    let mut problems = Vec::new();
    for member in &members {
        let dir = root.join(member);
        if !dir.join("Cargo.toml").is_file() {
            problems.push(format!(
                "members にある {member} が存在しない (Cargo.toml 無し)"
            ));
        }
    }

    let mut crate_dirs: Vec<String> = fs::read_dir(root.join("crates"))
        .expect("crates/ が読めない")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("Cargo.toml").is_file())
        .map(|p| rel(&root, &p))
        .collect();
    crate_dirs.sort();
    for dir in &crate_dirs {
        if !members.contains(dir) {
            problems.push(format!(
                "{dir} が Cargo.toml の workspace members に無い (未追跡の crate ドリフト)"
            ));
        }
    }

    assert!(
        problems.is_empty(),
        "workspace members と crates/ の実体がずれている ({} 件):\n{}",
        problems.len(),
        problems.join("\n")
    );
}

#[cfg(test)]
mod audit_helper_tests {
    use super::*;

    #[test]
    fn private_ip_detector_covers_exactly_the_private_ranges() {
        for hit in [
            "192.168.1.20",
            "http://10.0.5.9:8080",
            "172.16.0.1",
            "172.31.255.254",
        ] {
            assert!(find_private_ip(hit).is_some(), "{hit} を検出できていない");
        }
        for miss in [
            "172.15.0.1",
            "172.32.0.1",
            "8.8.8.8",
            "110.0.1.2",
            "192.169.1.1",
        ] {
            assert!(find_private_ip(miss).is_none(), "{miss} を誤検出している");
        }
    }

    #[test]
    fn home_path_detector_ignores_generic_mentions() {
        assert!(find_home_path("/home/alice/work").is_some());
        assert!(find_home_path("cd /home/bob_2/x").is_some());
        assert!(find_home_path("see /home/ docs").is_none());
        assert!(find_home_path("/homepage/x").is_none());
    }

    #[test]
    fn cfg_test_module_is_masked_but_neighbours_survive() {
        let src = concat!(
            "fn prod() { let a = 1; }\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    fn t() { let json = \"{ brace }\"; dbg!(json); }\n",
            "    fn u() { /* } */ let c = '}'; }\n",
            "}\n",
            "fn after() { let ok = true; }\n",
        );
        let masked = mask_cfg_test(src);
        assert!(
            !masked.contains("dbg!"),
            "テスト本体がマスクされていない:\n{masked}"
        );
        assert!(
            masked.contains("fn prod()"),
            "本番コードが消えた:\n{masked}"
        );
        assert!(
            masked.contains("fn after()"),
            "後続の本番コードが消えた:\n{masked}"
        );
        assert_eq!(
            masked.lines().count(),
            src.lines().count(),
            "行数が変わっている"
        );
    }

    #[test]
    fn cfg_test_attribute_without_body_only_skips_the_item() {
        let src = "#[cfg(test)]\nuse std::sync::Once;\nfn prod() {}\n";
        let masked = mask_cfg_test(src);
        assert!(masked.contains("fn prod()"));
        assert!(
            !masked.contains("Once"),
            "属性付き use が残っている:\n{masked}"
        );
    }

    #[test]
    fn workspace_members_parser_reads_the_array() {
        let manifest = "[workspace]\nmembers = [\n    \"crates/a\",\n    \"crates/b\",\n]\n";
        assert_eq!(workspace_members(manifest), vec!["crates/a", "crates/b"]);
    }
}
