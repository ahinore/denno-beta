//! task 3104: docs の衛生監査 (リンク切れ / 秘密情報 / stale env・CLI フラグ)。
//!
//! `README.md` と `docs/*.md` (直下のみ) を対象に、次を固定する:
//!
//! 1. 相対ファイルリンクがすべて実在する (コードフェンス/インラインコード内は除外)。
//! 2. 私設 LAN IP / メールアドレス / `/home/` パスを含まない (127.0.0.1 は許可)。
//! 3. `docs/ENV_VARS.md` と各 doc が名指しする `DENNO_*` は crates のソースに実在する
//!    (削除済みの実験ゲートを historical として明示許可する小さい allowlist を除く)。
//! 4. `docs/QUICK_REFERENCE.md` が名指しする CLI フラグは `denno <sub> --help` に実在する。
//!
//! どれもモデル/GPU/ネットワークを使わない純粋なテキスト検査。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// リポジトリ直下 (このテストは `crates/denno-cli/tests/`)。
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

/// `README.md` + `docs/*.md` (再帰しない)。`docs/history/` や `docs/reports/` は対象外。
fn top_level_docs() -> Vec<PathBuf> {
    let root = repo_root();
    let mut out = vec![root.join("README.md")];
    let docs = root.join("docs");
    let mut names: Vec<PathBuf> = fs::read_dir(&docs)
        .expect("read docs dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("md"))
        .collect();
    names.sort();
    out.extend(names);
    assert!(
        out.len() > 10,
        "expected many top-level docs, got {}",
        out.len()
    );
    out
}

fn read(p: &Path) -> String {
    fs::read_to_string(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// フェンス付きコードブロックとインラインコードを空白に潰す (行番号は保たない)。
fn strip_code(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_fence = false;
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            out.push_str(&" ".repeat(line.trim_end_matches('\n').len()));
            if line.ends_with('\n') {
                out.push('\n');
            }
            continue;
        }
        if in_fence {
            out.push_str(&" ".repeat(line.trim_end_matches('\n').len()));
            if line.ends_with('\n') {
                out.push('\n');
            }
            continue;
        }
        // インラインコード `...` を空白へ。
        let mut in_code = false;
        for ch in line.chars() {
            if ch == '`' {
                in_code = !in_code;
                out.push(' ');
            } else if in_code {
                out.push(' ');
            } else {
                out.push(ch);
            }
        }
    }
    out
}

/// `[text](target)` の target を列挙する (画像 `![]()` も含む)。
fn markdown_link_targets(text: &str) -> Vec<(usize, String)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b']' && bytes[i + 1] == b'(' {
            // 直前の '[' を探す (同じ行内)。
            let mut start = i;
            while start > 0 && bytes[start - 1] != b'[' && bytes[start - 1] != b'\n' {
                start -= 1;
            }
            if start > 0 && bytes[start - 1] == b'[' {
                if let Some(close) = text[i + 2..].find(')') {
                    let target = &text[i + 2..i + 2 + close];
                    let line = text[..i].bytes().filter(|&b| b == b'\n').count() + 1;
                    out.push((line, target.trim().to_string()));
                }
            }
        }
        i += 1;
    }
    out
}

fn is_external(target: &str) -> bool {
    target.starts_with("http://")
        || target.starts_with("https://")
        || target.starts_with("mailto:")
        || target.starts_with('#')
        || target.starts_with("data:")
}

#[test]
fn no_broken_relative_links() {
    let mut broken = Vec::new();
    let mut checked = 0usize;
    for doc in top_level_docs() {
        let text = strip_code(&read(&doc));
        for (line, target) in markdown_link_targets(&text) {
            if is_external(&target) {
                continue;
            }
            // 空白入り target は数式の誤検出 (`W[ci](... )`) なので対象外。
            let path = target.split('#').next().unwrap().split('?').next().unwrap();
            if path.is_empty() || path.contains(char::is_whitespace) {
                continue;
            }
            checked += 1;
            let candidate = doc.parent().unwrap().join(path);
            if !candidate.exists() {
                broken.push(format!("{}:{} -> {target}", doc.display(), line));
            }
        }
    }
    assert!(checked > 50, "link scan looks broken: only {checked} links");
    assert!(
        broken.is_empty(),
        "broken relative links:\n{}",
        broken.join("\n")
    );
}

/// 4 オクテットの IPv4 を切り出して私設範囲か判定する。
fn private_ipv4_in(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        // 直前が数字/ドットなら語の途中なのでスキップ。
        if i > 0 && (chars[i - 1].is_ascii_digit() || chars[i - 1] == '.') {
            i += 1;
            continue;
        }
        let start = i;
        let mut octets = Vec::new();
        loop {
            let mut n = 0u32;
            let mut digits = 0;
            while i < chars.len() && chars[i].is_ascii_digit() && digits < 3 {
                n = n * 10 + (chars[i] as u32 - '0' as u32);
                digits += 1;
                i += 1;
            }
            if digits == 0 {
                break;
            }
            octets.push(n);
            if octets.len() == 4 {
                break;
            }
            if i < chars.len() && chars[i] == '.' {
                i += 1;
            } else {
                break;
            }
        }
        if octets.len() == 4 && octets.iter().all(|&o| o <= 255) {
            let a = octets[0];
            let b = octets[1];
            let private = a == 10 || (a == 192 && b == 168) || (a == 172 && (16..=31).contains(&b));
            if private {
                return Some(chars[start..i].iter().collect());
            }
        }
    }
    None
}

/// 空白区切りトークンから `local@domain.tld` 形を拾う。
fn email_in(text: &str) -> Option<String> {
    for tok in
        text.split(|c: char| c.is_whitespace() || c == '(' || c == ')' || c == ',' || c == '`')
    {
        if let Some(at) = tok.find('@') {
            let (local, domain) = (&tok[..at], &tok[at + 1..]);
            if !local.is_empty()
                && domain.contains('.')
                && !domain.starts_with('.')
                && !domain.ends_with('.')
                && domain
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
            {
                return Some(tok.to_string());
            }
        }
    }
    None
}

#[test]
fn no_private_lan_ip_email_or_home_path() {
    let mut bad = Vec::new();
    for doc in top_level_docs() {
        let text = read(&doc);
        for (n, line) in text.lines().enumerate() {
            if let Some(ip) = private_ipv4_in(line) {
                bad.push(format!("{}:{} private LAN IP {ip}", doc.display(), n + 1));
            }
            if let Some(mail) = email_in(line) {
                bad.push(format!("{}:{} email {mail}", doc.display(), n + 1));
            }
            if line.contains("/home/") {
                bad.push(format!("{}:{} /home path", doc.display(), n + 1));
            }
        }
    }
    assert!(bad.is_empty(), "forbidden content:\n{}", bad.join("\n"));
}

/// crates 配下のソースに現れる `DENNO_*` 名を集める。
fn env_vars_in_source() -> HashSet<String> {
    let mut found = HashSet::new();
    let root = repo_root().join("crates");
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.filter_map(|e| e.ok()) {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("rs") | Some("toml") | Some("sh") | Some("py")
            ) {
                if let Ok(text) = fs::read_to_string(&p) {
                    found.extend(denno_tokens(&text));
                }
            }
        }
    }
    found
}

/// `DENNO_[A-Z0-9_]+` を列挙する (境界は ASCII 英大文字/数字/アンダースコア以外)。
fn denno_tokens(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 6 <= bytes.len() {
        if &bytes[i..i + 6] == b"DENNO_" {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if prev_ok {
                let mut j = i + 6;
                while j < bytes.len()
                    && (bytes[j].is_ascii_uppercase()
                        || bytes[j].is_ascii_digit()
                        || bytes[j] == b'_')
                {
                    j += 1;
                }
                if j > i + 6 {
                    out.insert(text[i..j].to_string());
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// 削除済みの実験ゲートで、履歴 (docs/TASKS.md) にだけ残る名前。
/// ソースに無いことをテストで固定したいわけではないので明示的に許可する。
const HISTORICAL_ENV_REFS: &[&str] = &["DENNO_GPU_GDN_PROJ"];

#[test]
fn documented_env_vars_exist_in_source() {
    let src = env_vars_in_source();
    assert!(
        src.len() > 100,
        "source env scan looks broken: {}",
        src.len()
    );
    let mut missing = Vec::new();
    for doc in top_level_docs() {
        let text = read(&doc);
        for var in denno_tokens(&text) {
            // `DENNO_EXPERT_` のような接頭辞見本は対象外。
            if var.ends_with('_') {
                continue;
            }
            if src.contains(&var) || HISTORICAL_ENV_REFS.contains(&var.as_str()) {
                continue;
            }
            missing.push(format!("{} -> {var}", doc.display()));
        }
    }
    assert!(
        missing.is_empty(),
        "docs name env vars absent from source:\n{}",
        missing.join("\n")
    );
}

fn help_tree() -> String {
    const SUBCOMMANDS: &[&str] = &[
        "pull",
        "models",
        "info",
        "generate",
        "serve-flash",
        "chat",
        "abliterate",
        "bench",
        "serve",
        "inspect",
        "tokenize",
        "doctor",
        "version",
    ];
    let bin = env!("CARGO_BIN_EXE_denno");
    let mut text = String::new();
    let mut run = |args: &[&str]| {
        let out = Command::new(bin)
            .args(args)
            .output()
            .unwrap_or_else(|e| panic!("spawn {bin} {args:?}: {e}"));
        assert!(
            out.status.success(),
            "`{bin} {args:?}` failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        text.push_str(&String::from_utf8_lossy(&out.stdout));
    };
    run(&["--help"]);
    for sub in SUBCOMMANDS {
        run(&[sub, "--help"]);
    }
    text
}

/// ヘルプ文字列に現れる `--flag` を集める。
fn flags_in_text(text: &str) -> HashSet<String> {
    let bytes = text.as_bytes();
    let mut out = HashSet::new();
    let mut i = 0;
    while i + 3 <= bytes.len() {
        if bytes[i] == b'-' && bytes[i + 1] == b'-' && bytes[i + 2].is_ascii_lowercase() {
            let start = i;
            let mut j = i + 2;
            while j < bytes.len()
                && (bytes[j].is_ascii_lowercase() || bytes[j].is_ascii_digit() || bytes[j] == b'-')
            {
                j += 1;
            }
            out.insert(text[start..j].to_string());
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// `docs/QUICK_REFERENCE.md` のバッククォート囲み `--flag` を集める。
fn backticked_flags(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 3 <= bytes.len() {
        if bytes[i] == b'`' && bytes[i + 1] == b'-' && bytes[i + 2] == b'-' {
            let start = i + 1;
            let mut j = start + 2;
            while j < bytes.len()
                && (bytes[j].is_ascii_lowercase() || bytes[j].is_ascii_digit() || bytes[j] == b'-')
            {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'`' {
                out.push(text[start..j].to_string());
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

#[test]
fn documented_cli_flags_exist_in_help() {
    let help = help_tree();
    let known = flags_in_text(&help);
    assert!(
        known.len() > 50,
        "help flag scan looks broken: {}",
        known.len()
    );
    let doc = read(&repo_root().join("docs/QUICK_REFERENCE.md"));
    let flags = backticked_flags(&doc);
    assert!(
        !flags.is_empty(),
        "no backticked flags found in QUICK_REFERENCE.md"
    );
    let mut missing: Vec<String> = flags.into_iter().filter(|f| !known.contains(f)).collect();
    missing.sort();
    missing.dedup();
    assert!(
        missing.is_empty(),
        "QUICK_REFERENCE.md documents CLI flags absent from `denno --help`: {missing:?}"
    );
}
