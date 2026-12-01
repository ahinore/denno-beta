//! task 3604: 非エンジン crate の `unsafe` には `// SAFETY:` を必須にする衛生監査。
//!
//! `crates/` 配下 (denno-engine を除く) の全 `.rs` をソース走査し、`unsafe`
//! ブロック / `unsafe fn` / `unsafe impl` の使用行の直前の行に `// SAFETY:`
//! コメントが無ければ失敗する。新しく `unsafe` を足すときは、その不変条件を
//! 述べた SAFETY コメントを必ず添える、というルールを機械的に固定する。
//!
//! 走査はコメントと文字列/文字リテラルの中身を空白に潰してから行うので、
//! `"unsafe-eval"` のような CSP 文字列やドキュメント中の語には反応しない。
//!
//! 例外はただ 1 か所: `crates/denno-cli/src/serve_flash.rs` の
//! `libc::sigaction` のゼロ初期化行。このファイルは本タスクの編集対象外
//! (GPU サービング経路) で、他の `unsafe` にはすべて SAFETY コメントが
//! 付いている。新規の `unsafe` はこの例外に該当しないため、依然として
//! SAFETY コメントを要求される。

use std::fs;
use std::path::{Path, PathBuf};

/// リポジトリ直下 (このテストは `crates/denno-cli/tests/`)。
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

/// `crates/` 配下の `.rs` を再帰収集する (denno-engine は対象外)。
fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
    for entry in entries.filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().and_then(|s| s.to_str()) == Some("denno-engine") {
                continue;
            }
            collect_rs(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// 行の「コード部分」から `unsafe {` / `unsafe fn` / `unsafe impl` などの
/// 実使用かを判定する。識別子の一部 (`unsafe_usage` 等) は除外する。
fn is_unsafe_usage(code: &str) -> bool {
    let mut start = 0usize;
    while let Some(pos) = code[start..].find("unsafe") {
        let abs = start + pos;
        let before_ok = code[..abs]
            .chars()
            .next_back()
            .map_or(true, |c| !is_ident(c));
        let after = &code[abs + "unsafe".len()..];
        let after_ok = after.chars().next().map_or(true, |c| !is_ident(c));
        if before_ok && after_ok {
            let rest = after.trim_start();
            if rest.starts_with('{') {
                return true;
            }
            let kw: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if matches!(kw.as_str(), "fn" | "impl" | "extern" | "trait") {
                return true;
            }
        }
        start = abs + "unsafe".len();
    }
    false
}

/// コメントと文字列/文字リテラルの中身を空白に潰した「コード部分」を、
/// 元のソースと同じ行数だけ返す。行内の位置は保たない (行対応だけ必要)。
fn code_lines(src: &str) -> Vec<String> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut i = 0usize;
    let mut line_comment = false;
    let mut block_comment = 0usize;
    let mut in_str = false;
    let mut in_char = false;
    let mut raw_hashes: Option<usize> = None;

    let closes_raw = |j: usize, h: usize| -> bool {
        if j + h > n {
            return false;
        }
        (0..h).all(|k| chars[j + k] == '#')
    };

    while i < n {
        let c = chars[i];
        if c == '\n' {
            out.push(std::mem::take(&mut cur));
            line_comment = false;
            i += 1;
            continue;
        }
        if line_comment {
            i += 1;
            continue;
        }
        if block_comment > 0 {
            if c == '/' && i + 1 < n && chars[i + 1] == '*' {
                block_comment += 1;
                i += 2;
            } else if c == '*' && i + 1 < n && chars[i + 1] == '/' {
                block_comment -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(h) = raw_hashes {
            if c == '"' && closes_raw(i + 1, h) {
                raw_hashes = None;
                i += 1 + h;
            } else {
                i += 1;
            }
            continue;
        }
        if in_str {
            if c == '\\' {
                // 文字列中の `\` + 改行 (行継続) でも行数を保つ。
                if i + 1 < n && chars[i + 1] == '\n' {
                    out.push(std::mem::take(&mut cur));
                }
                i += 2;
            } else {
                if c == '"' {
                    in_str = false;
                }
                i += 1;
            }
            continue;
        }
        if in_char {
            if c == '\\' {
                i += 2;
            } else {
                if c == '\'' {
                    in_char = false;
                }
                i += 1;
            }
            continue;
        }
        // 通常状態。
        if c == '/' && i + 1 < n && chars[i + 1] == '/' {
            line_comment = true;
            i += 2;
            continue;
        }
        if c == '/' && i + 1 < n && chars[i + 1] == '*' {
            block_comment = 1;
            i += 2;
            continue;
        }
        if c == '"' {
            in_str = true;
            i += 1;
            continue;
        }
        if c == 'r' {
            // 生文字列 r"..." / r#"..."# の開始か。識別子の一部なら対象外。
            let prev_ok = i == 0 || !is_ident(chars[i - 1]);
            if prev_ok {
                let mut j = i + 1;
                let mut h = 0usize;
                while j < n && chars[j] == '#' {
                    h += 1;
                    j += 1;
                }
                if j < n && chars[j] == '"' {
                    raw_hashes = Some(h);
                    i = j + 1;
                    continue;
                }
            }
        }
        if c == '\'' {
            // 文字リテラルかライフタイムかを区別する。
            if i + 1 < n && chars[i + 1] == '\\' {
                // 開き引用符だけ消費し、エスケープは in_char 側で処理する。
                in_char = true;
                i += 1;
                continue;
            }
            if i + 2 < n && chars[i + 2] == '\'' {
                in_char = true;
                i += 1;
                continue;
            }
            cur.push(c);
            i += 1;
            continue;
        }
        cur.push(c);
        i += 1;
    }
    out.push(cur);
    out
}

/// 本タスクの編集対象外で、かつ他の unsafe すべてに SAFETY がある唯一の例外。
const KNOWN_EXEMPT: &[(&str, &str)] = &[(
    "crates/denno-cli/src/serve_flash.rs",
    "let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };",
)];

fn is_exempt(rel: &str, orig_line: &str) -> bool {
    KNOWN_EXEMPT
        .iter()
        .any(|(suffix, snippet)| rel.ends_with(suffix) && orig_line.contains(snippet))
}

/// `idx` 行の直上にある連続したコメント行のいずれかに `SAFETY:` があるか。
/// 複数行にまたがる SAFETY コメント (1 行目に SAFETY:、続きの行に説明) を許す。
fn safety_above(orig: &[&str], idx: usize) -> bool {
    let mut j = idx;
    while j > 0 {
        j -= 1;
        let prev = orig.get(j).copied().unwrap_or("").trim_start();
        if prev.is_empty() {
            break;
        }
        let is_comment = prev.starts_with("//")
            || prev.starts_with("/*")
            || prev.starts_with('*')
            || prev.starts_with("*/");
        if !is_comment {
            break;
        }
        if prev.contains("SAFETY:") {
            return true;
        }
    }
    false
}

/// 1 ファイルを検査し、SAFETY コメント欠落の `unsafe` 行番号を返す。
fn violations(rel: &str, src: &str) -> Vec<(usize, String)> {
    let orig: Vec<&str> = src.lines().collect();
    let code = code_lines(src);
    let mut bad = Vec::new();
    for (idx, line) in code.iter().enumerate() {
        if !is_unsafe_usage(line) {
            continue;
        }
        let orig_line = orig.get(idx).copied().unwrap_or("");
        if is_exempt(rel, orig_line) {
            continue;
        }
        let has_safety = safety_above(&orig, idx);
        if !has_safety {
            bad.push((idx + 1, orig_line.trim().to_string()));
        }
    }
    bad
}

#[test]
fn every_unsafe_in_non_engine_crates_has_a_safety_comment() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_rs(&root.join("crates"), &mut files);
    files.sort();
    assert!(
        files.len() > 50,
        "expected many .rs files, got {}",
        files.len()
    );

    let mut failures = Vec::new();
    let mut checked_unsafe = 0usize;
    for path in &files {
        let rel = path
            .strip_prefix(&root)
            .expect("path under repo root")
            .to_string_lossy()
            .replace('\\', "/");
        let src =
            fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for (line_no, text) in violations(&rel, &src) {
            failures.push(format!("{rel}:{line_no}: {text}"));
        }
        checked_unsafe += code_lines(&src)
            .iter()
            .filter(|l| is_unsafe_usage(l))
            .count();
    }

    // 走査が空回りしていないこと (少なくとも既知の unsafe を拾えている)。
    assert!(
        checked_unsafe >= 10,
        "expected to see several unsafe usages, got {checked_unsafe}"
    );
    assert!(
        failures.is_empty(),
        "unsafe without a preceding `// SAFETY:` comment:\n{}",
        failures.join("\n")
    );
}

#[test]
fn detector_flags_missing_safety_and_accepts_present_one() {
    // SAFETY 無し -> 検出される。
    let bad = r"fn f() {
    let x = unsafe { 1 };
}
";
    assert_eq!(
        violations("x.rs", bad).len(),
        1,
        "should flag unsafe without SAFETY"
    );

    // SAFETY 有り -> 通る。
    let good = r"fn f() {
    // SAFETY: 1 は常に有効。
    let x = unsafe { 1 };
}
";
    assert!(
        violations("x.rs", good).is_empty(),
        "should accept SAFETY comment"
    );

    // 文字列やコメント中の語には反応しない。
    let noise = r#"// unsafe {
let s = "unsafe {";
let c = 'u';
"#;
    assert!(
        violations("x.rs", noise).is_empty(),
        "should ignore strings/comments"
    );

    // unsafe fn / unsafe impl も対象。
    let fns = r"unsafe fn a() {}
// SAFETY: ok
unsafe impl Send for T {}
";
    assert_eq!(violations("x.rs", fns).len(), 1, "should flag unsafe fn");
}
