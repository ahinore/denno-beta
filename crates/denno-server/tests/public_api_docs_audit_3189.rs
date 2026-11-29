//! task 3189: 公開 API と doc コメントの横断監査。
//!
//! `cargo doc --no-deps` は `-D warnings` で壊れた intra-doc link を落とすが、
//! CI で doc をビルドしない限り退行に気付かない。ここでは 4 crate
//! (server / cli / view / telemetry) の doc コメントを静的に走査し、次を固定する:
//!
//! 1. library crate (`denno-server` / `denno-telemetry`) の `lib.rs` 直下の
//!    `pub` 定義には必ず doc コメント (`///`) が付いている
//!    (`#[doc(hidden)]` は対象外)。
//! 2. doc コメント中の intra-doc link (`[`Target`]` 形式) の target が
//!    文法的に正しいパスで、かつ crate のソース内に同名の項目が実在する。
//!    バッククォート内のコード片と Markdown リンク (`[text](url)`) は対象外。
//!
//! 2 は task 3189 で実際に見つかった ``[::1]`` (IPv6 ループバック表記が
//! そのまま intra-doc link と解釈され rustdoc error になる) の再発防止。
//! ネットワーク・GPU・バイナリを使わない決定論的なテキスト検査。

use std::fs;
use std::path::{Path, PathBuf};

const AUDITED_CRATES: &[&str] = &["denno-server", "denno-cli", "denno-view", "denno-telemetry"];
const LIB_CRATES: &[&str] = &["denno-server", "denno-telemetry"];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize workspace root")
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("読めない {}: {e}", path.display()))
}

/// `dir` 配下の `.rs` を (相対ラベル, 内容) で返す。順序はパス順で安定させる。
fn rs_sources(root: &Path, dir: &Path) -> Vec<(String, String)> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = fs::read_dir(&d).unwrap_or_else(|e| panic!("読めない {}: {e}", d.display()));
        for entry in entries {
            let p = entry.expect("dir entry").path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                files.push(p);
            }
        }
    }
    files.sort();
    files
        .into_iter()
        .map(|p| {
            let label = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            let text = read(&p);
            (label, text)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. library crate の直下 pub 定義に doc コメントがあるか
// ---------------------------------------------------------------------------

/// 行頭 (インデント無し) の `pub <kind> <name>` から name を取り出す。
/// `pub async fn` / `pub unsafe fn` のような修飾子付きも対象にする。
fn top_level_pub_name(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("pub ")?;
    let mut words = rest.split_whitespace();
    let mut kind = words.next()?;
    if matches!(kind, "async" | "unsafe") {
        kind = words.next()?;
    } else if kind == "const" && words.clone().next() == Some("fn") {
        kind = words.next()?;
    }
    if !matches!(
        kind,
        "fn" | "struct" | "enum" | "trait" | "mod" | "const" | "static" | "type" | "union"
    ) {
        return None;
    }
    let name = words.next()?;
    let end = name
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(name.len());
    if end == 0 {
        return None;
    }
    Some(&name[..end])
}

#[test]
fn top_level_public_items_are_documented() {
    let root = workspace_root();
    let mut checked = 0usize;
    let mut missing = Vec::new();

    for krate in LIB_CRATES {
        let path = root.join("crates").join(krate).join("src/lib.rs");
        let text = read(&path);
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let Some(name) = top_level_pub_name(line) else {
                continue;
            };
            // 直前の属性列を読み、doc コメントの有無と doc(hidden) を判定する。
            let mut documented = false;
            let mut hidden = false;
            let mut j = i;
            while j > 0 {
                j -= 1;
                let prev = lines[j].trim_start();
                if prev.starts_with("///") {
                    documented = true;
                    break;
                }
                if prev.starts_with("#[") {
                    if prev.contains("doc(hidden)") {
                        hidden = true;
                    }
                    continue;
                }
                break;
            }
            if hidden {
                continue;
            }
            checked += 1;
            if !documented {
                missing.push(format!("{krate}/src/lib.rs:{}: pub {name}", i + 1));
            }
        }
    }

    assert!(
        checked >= 120,
        "pub 定義の抽出数が少なすぎる ({checked})。書式が変わった可能性"
    );
    assert!(
        missing.is_empty(),
        "doc コメントの無い直下 pub 定義が {} 件ある:\n{}",
        missing.len(),
        missing.join("\n")
    );
}

// ---------------------------------------------------------------------------
// 2. intra-doc link の文法と解決先
// ---------------------------------------------------------------------------

/// doc コメントの本文を返す (`///` / `//!` のみ)。
fn doc_body(line: &str) -> Option<&str> {
    let t = line.trim_start();
    t.strip_prefix("///").or_else(|| t.strip_prefix("//!"))
}

/// バッククォートのコード片を無視して `[...]` の中身と直後の 1 文字を返す。
fn bracket_groups(text: &str) -> Vec<(String, char)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut in_code = false;
    while i < chars.len() {
        match chars[i] {
            '`' => {
                in_code = !in_code;
                i += 1;
            }
            '[' if !in_code && (i == 0 || chars[i - 1] != '\\') => {
                let mut j = i + 1;
                while j < chars.len() && chars[j] != ']' {
                    j += 1;
                }
                if j < chars.len() {
                    let inner: String = chars[i + 1..j].iter().collect();
                    let next = chars.get(j + 1).copied().unwrap_or('\0');
                    out.push((inner, next));
                    i = j + 1;
                } else {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    out
}

/// リンク target として妥当な文字列へ正規化する。対象外なら None。
fn link_target(inner: &str) -> Option<String> {
    let t: String = inner.chars().filter(|&c| c != '`').collect();
    let t = t.trim();
    if t.is_empty() || t.chars().any(char::is_whitespace) || t.starts_with('^') {
        return None;
    }
    Some(t.to_string())
}

/// `()` / `!` / ジェネリクス引数を落としてパス本体にする。
fn link_core(target: &str) -> String {
    let base = target.split('<').next().unwrap_or(target);
    base.replace("()", "").replace('!', "")
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c == '_' || c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
}

fn valid_link_path(target: &str) -> bool {
    link_core(target).split("::").all(is_ident)
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = haystack[from..].find(needle) {
        let pos = from + rel;
        let before_ok = pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let after = pos + needle.len();
        let after_ok = after >= haystack.len()
            || !haystack[after..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if before_ok && after_ok {
            return true;
        }
        from = pos + 1;
    }
    false
}

#[test]
fn intra_doc_links_are_well_formed_and_resolve() {
    let root = workspace_root();
    let mut total = 0usize;
    let mut problems = Vec::new();

    for krate in AUDITED_CRATES {
        let sources = rs_sources(&root, &root.join("crates").join(krate).join("src"));
        let mut all = String::new();
        for (_, text) in &sources {
            all.push_str(text);
            all.push('\n');
        }
        for (label, text) in &sources {
            for (idx, line) in text.lines().enumerate() {
                let Some(doc) = doc_body(line) else {
                    continue;
                };
                for (inner, next) in bracket_groups(doc) {
                    // Markdown リンク / 参照定義の開始は対象外。
                    if next == '(' || next == '[' {
                        continue;
                    }
                    let Some(target) = link_target(&inner) else {
                        continue;
                    };
                    total += 1;
                    if !valid_link_path(&target) {
                        problems.push(format!(
                            "{label}:{}: 不正な intra-doc link [{target}]",
                            idx + 1
                        ));
                        continue;
                    }
                    let last = link_core(&target)
                        .rsplit("::")
                        .next()
                        .unwrap_or("")
                        .to_string();
                    if !contains_word(&all, &last) {
                        problems.push(format!(
                            "{label}:{}: link target [{target}] が crate ソースに無い",
                            idx + 1
                        ));
                    }
                }
            }
        }
    }

    assert!(
        total >= 120,
        "intra-doc link の抽出数が少なすぎる ({total})。書式が変わった可能性"
    );
    assert!(
        problems.is_empty(),
        "intra-doc link の問題が {} 件ある:\n{}",
        problems.len(),
        problems.join("\n")
    );
}

#[test]
fn malformed_link_detector_catches_bracketed_ipv6() {
    // 実際に rustdoc error になった形 (task 3189)。バッククォート外の `[::1]`。
    let groups = bracket_groups("ループバック (localhost / 127.0.0.1 / [::1]) のみ");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].0, "::1");
    assert!(!valid_link_path("::1"));
    assert!(!valid_link_path("1"));

    // 正常なリンクは通す。
    assert!(valid_link_path("crate::scheduler::RawEvent"));
    assert!(valid_link_path("Frame::Token"));
    assert!(valid_link_path("Stream"));
    assert!(valid_link_path("OutputGuard::disarm"));
    assert!(valid_link_path("valid_trace_name"));

    // バッククォート内はリンクではないので拾わない。
    assert!(bracket_groups("`[::1]` は表記").is_empty());
    // Markdown リンクは target として扱わない (呼び出し側で next == '(' を除外)。
    let md = bracket_groups("[docs](docs/QUICK_REFERENCE.md)");
    assert_eq!(md.len(), 1);
    assert_eq!(md[0].1, '(');
}
