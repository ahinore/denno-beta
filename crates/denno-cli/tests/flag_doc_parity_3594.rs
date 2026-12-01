//! task 3594: `denno-cli` のフラグ定義 / `--help` / CLI ドキュメントの三者一致。
//!
//! `denno-cli` はバイナリ crate なので、テストから clap のパーサを直接
//! イントロスペクトできない。代わりに次の 3 つを突き合わせる:
//!
//! 1. `src/main.rs` の `enum Commands` (clap derive) を読み、サブコマンドごとの
//!    `--flag` と、その `default_value` / `default_value_t` を取り出す
//!    (これが「コードが実際に使う既定値」)。
//! 2. 実際のバイナリ `CARGO_BIN_EXE_denno <sub> --help` を起動し、Options 節から
//!    フラグ・説明・`[default: ...]` を取り出す。
//! 3. `docs/QUICK_REFERENCE.md` (CLI チートシート) のフラグ表。
//!
//! 検査:
//! - パーサが定義するフラグと `--help` に出るフラグが一致する。
//! - 各フラグの説明が空でない。
//! - `--help` に出る既定値がコードの既定値と一致する (数値は数値として比較)。
//! - 各フラグがドキュメントに載っている。ドキュメントにパーサが持たない
//!   フラグが残っていない。
//! - ドキュメント表の既定値セルがコードの既定値と一致する。
//!
//! モデル / GPU / ネットワークは使わない。`--help` を起動するだけ。

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// ソース (clap derive) の解析
// ---------------------------------------------------------------------------

/// 1 つのフラグ定義。
#[derive(Debug, Clone)]
struct SrcFlag {
    /// フラグ名 (`--` を除く)。
    name: String,
    /// `long = "..."` の別名。
    aliases: Vec<String>,
    /// `default_value` / `default_value_t` の生の値。既定値が無ければ `None`。
    default: Option<String>,
    /// 既定値が単純リテラルか (式なら `false`)。式の評価はしない。
    default_is_literal: bool,
    /// `bool` 型 (clap は既定値を表示しない)。
    is_bool: bool,
}

fn kebab(variant: &str) -> String {
    let mut out = String::new();
    for (i, ch) in variant.char_indices() {
        if ch.is_ascii_uppercase() {
            if i != 0 {
                out.push('-');
            }
            out.push(ch.to_ascii_lowercase());
        } else if ch == '_' {
            // clap derive はフィールド名の `_` を `-` に直す。
            out.push('-');
        } else {
            out.push(ch);
        }
    }
    out
}

/// `quant: String,` のようなフィールド宣言から (名前, 型) を取り出す。
fn parse_field(text: &str) -> Option<(String, String)> {
    let text = text.trim().trim_end_matches(',');
    let colon = text.find(':')?;
    let name = text[..colon].trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let ty = text[colon + 1..].trim().trim_end_matches(',').trim();
    Some((name.to_string(), ty.to_string()))
}

/// `#[arg(...)]` 属性テキストから既定値リテラルを抜く。
fn extract_default(attr: &str) -> Option<(String, bool)> {
    if let Some(pos) = attr.find("default_value_t") {
        let rest = &attr[pos + "default_value_t".len()..];
        let rest = rest.trim_start().strip_prefix('=')?.trim_start();
        let mut depth = 0i32;
        let mut lit = String::new();
        for ch in rest.chars() {
            match ch {
                '[' | '{' | '(' => {
                    depth += 1;
                    lit.push(ch);
                }
                ']' | '}' | ')' => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    lit.push(ch);
                }
                ',' if depth == 0 => break,
                c => lit.push(c),
            }
        }
        let lit = lit.trim().to_string();
        if lit.is_empty() {
            return None;
        }
        let known = lit.parse::<f64>().is_ok() || lit == "true" || lit == "false";
        return Some((lit, known));
    }
    if let Some(pos) = attr.find("default_value") {
        let rest = &attr[pos + "default_value".len()..];
        let rest = rest.trim_start().strip_prefix('=')?.trim_start();
        let rest = rest.strip_prefix('"')?;
        let end = rest.find('"')?;
        return Some((rest[..end].to_string(), true));
    }
    None
}

/// `src/main.rs` からサブコマンド -> フラグ一覧を取り出す。
fn parse_source(src: &str) -> BTreeMap<String, Vec<SrcFlag>> {
    let mut map: BTreeMap<String, Vec<SrcFlag>> = BTreeMap::new();
    let mut current: Option<String> = None;
    // 直近に溜めた `#[arg(...)]` のテキスト (複数行対応)。
    let mut attr: Option<String> = None;
    let mut in_attr = false;

    for line in src.lines() {
        if line == "}" && current.is_some() {
            break; // enum Commands の終端
        }

        let trimmed = line.trim_start();

        // サブコマンド variant 行 (4 スペース + 大文字始まり)。
        if let Some(rest) = line.strip_prefix("    ") {
            if !rest.starts_with(char::is_whitespace)
                && !rest.starts_with("//")
                && !rest.starts_with('#')
            {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect();
                if name.starts_with(|c: char| c.is_ascii_uppercase()) {
                    let after = rest[name.len()..].trim_start();
                    if after.starts_with('{') || after.starts_with(',') || after.is_empty() {
                        let sub = kebab(&name);
                        map.entry(sub.clone()).or_default();
                        current = Some(sub);
                        attr = None;
                        in_attr = false;
                    }
                }
            }
        }

        // 属性の収集。
        let mut field_text: Option<String> = None;
        let mut attr_only_line = false;
        if in_attr {
            let buf = attr.as_mut().expect("attr buffer");
            buf.push(' ');
            buf.push_str(trimmed);
            if trimmed.ends_with(")]") {
                in_attr = false;
            }
            attr_only_line = true;
        } else if let Some(p) = line.find("#[arg(") {
            let seg = &line[p..];
            if let Some(close) = seg.find(")]") {
                // 属性とフィールドが同じ行 (例: `#[arg(long)] quant: String,`)。
                attr = Some(seg[..close + 2].to_string());
                let tail = seg[close + 2..].trim();
                if !tail.is_empty() {
                    field_text = Some(tail.to_string());
                } else {
                    attr_only_line = true;
                }
            } else {
                attr = Some(seg.to_string());
                in_attr = true;
                attr_only_line = true;
            }
        }

        // フィールド行 (8 スペース + `ident:`)。属性を持っているものだけがフラグ。
        // 属性だけの行は「フィールド行」ではないので飛ばす (URL 中の `:` を
        // フィールド名と誤認しないため)。
        if field_text.is_none() && !attr_only_line && attr.is_some() && !in_attr {
            if let Some(rest) = line.strip_prefix("        ") {
                if !rest.starts_with(char::is_whitespace) && rest.contains(':') {
                    field_text = Some(rest.to_string());
                }
            }
        }

        let Some(field_text) = field_text else {
            continue;
        };
        let Some((fname, ftype)) = parse_field(&field_text) else {
            attr = None;
            continue;
        };
        let Some(attr_text) = attr.take() else {
            continue;
        };
        let Some(sub) = current.clone() else {
            continue;
        };

        // `long` を持つものだけがオプション (位置引数は属性なし)。
        let has_long = attr_text
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|w| w == "long");
        if !has_long {
            continue;
        }

        let name = if let Some(p) = attr_text.find("long = \"") {
            let rest = &attr_text[p + "long = \"".len()..];
            rest[..rest.find('"').unwrap_or(0)].to_string()
        } else {
            kebab(&fname)
        };

        let mut aliases = Vec::new();
        for key in ["visible_alias = \"", "alias = \""] {
            if let Some(p) = attr_text.find(key) {
                let rest = &attr_text[p + key.len()..];
                if let Some(end) = rest.find('"') {
                    aliases.push(rest[..end].to_string());
                }
            }
        }

        let (default, default_is_literal) = match extract_default(&attr_text) {
            Some((d, known)) => (Some(d), known),
            None => (None, false),
        };
        let is_bool = ftype == "bool";

        map.entry(sub).or_default().push(SrcFlag {
            name,
            aliases,
            default,
            default_is_literal,
            is_bool,
        });
    }

    assert!(
        map.len() >= 10,
        "failed to parse subcommands from src/main.rs (got {})",
        map.len()
    );
    map
}

// ---------------------------------------------------------------------------
// --help 出力の解析
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct HelpOpt {
    name: String,
    desc: String,
    default: Option<String>,
    aliases: Vec<String>,
}

fn denno(args: &[&str]) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    for k in [
        "DENNO_FLASH_DIR",
        "DENNO_FLASH_HOST",
        "DENNO_FLASH_PORT",
        "DENNO_FLASH_MAX_CTX",
        "DENNO_FLASH_NAME",
        "DENNO_FLASH_MAX_TOKENS",
        "DENNO_KV_SLOTS",
        "DENNO_MTP_PATH",
        "DENNO_STEER_RECIPE",
        "DENNO_AUTO_CONFIG",
    ] {
        cmd.env_remove(k);
    }
    let out = cmd.output().expect("spawn denno");
    assert!(
        out.status.success(),
        "denno {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

/// Options 節を「フラグごとのブロック」に分ける。clap は説明が短いと 1 行、
/// 長いと 2 行以上で出すので、どちらも扱えるようにする。
fn parse_help(out: &str) -> Vec<HelpOpt> {
    let lines: Vec<&str> = out.lines().collect();
    let start = lines
        .iter()
        .position(|l| l.trim() == "Options:")
        .expect("Options: section not found in --help output");
    let body = &lines[start + 1..];

    let is_opt_start = |l: &str| {
        let t = l.trim_start();
        t.starts_with("--") || t.starts_with("-h,") || t.starts_with("-V,")
    };

    let mut blocks: Vec<Vec<&str>> = Vec::new();
    for l in body {
        if is_opt_start(l) {
            blocks.push(vec![l]);
        } else if let Some(last) = blocks.last_mut() {
            last.push(l);
        }
    }

    let mut opts = Vec::new();
    for block in blocks {
        let full = block
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let Some(pos) = full.find("--") else { continue };
        let after = &full[pos + 2..];
        let name: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        if name.is_empty() {
            continue;
        }
        // フラグ名の後ろ: `<VALUE>` プレースホルダを飛ばした残りが説明。
        let mut rest = &after[name.len()..];
        loop {
            rest = rest.trim_start();
            if rest.starts_with('<') {
                match rest.find('>') {
                    Some(e) => rest = &rest[e + 1..],
                    None => break,
                }
            } else {
                break;
            }
        }
        let desc_raw = rest.trim().to_string();

        let default = extract_bracket(&desc_raw, "[default: ");
        let mut aliases = Vec::new();
        if let Some(a) = extract_bracket(&desc_raw, "[alias: ") {
            for part in a.split(',') {
                let a = part.trim().trim_start_matches('-').trim();
                if !a.is_empty() {
                    aliases.push(a.to_string());
                }
            }
        }
        // 説明から `[default: ...]` / `[alias: ...]` を落とす。
        let desc = strip_brackets(&desc_raw);

        opts.push(HelpOpt {
            name,
            desc: desc.trim().to_string(),
            default,
            aliases,
        });
    }
    opts
}

fn extract_bracket(text: &str, open: &str) -> Option<String> {
    let p = text.find(open)?;
    let rest = &text[p + open.len()..];
    let end = rest.find(']')?;
    Some(rest[..end].trim().to_string())
}

fn strip_brackets(text: &str) -> String {
    let mut out = String::new();
    let mut depth = 0i32;
    for ch in text.chars() {
        match ch {
            '[' => depth += 1,
            ']' => {
                if depth > 0 {
                    depth -= 1;
                } else {
                    out.push(ch);
                }
            }
            c if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 値の比較
// ---------------------------------------------------------------------------

/// 数値なら数値として、そうでなければ文字列として比較する。
fn values_equal(a: &str, b: &str) -> bool {
    let a = a.trim();
    let b = b.trim();
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(x), Ok(y)) => (x - y).abs() < 1e-9,
        _ => a == b,
    }
}

// ---------------------------------------------------------------------------
// ドキュメント (QUICK_REFERENCE.md) の解析
// ---------------------------------------------------------------------------

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

fn read_docs() -> String {
    let p = repo_root().join("docs/QUICK_REFERENCE.md");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// テキスト中の `--flag` トークン (小文字始まり) を集める。
fn dash_flags(text: &str) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'-' && bytes[i + 1] == b'-' && bytes[i + 2].is_ascii_lowercase() {
            let mut j = i + 2;
            while j < bytes.len()
                && (bytes[j].is_ascii_lowercase() || bytes[j].is_ascii_digit() || bytes[j] == b'-')
            {
                j += 1;
            }
            out.insert(text[i + 2..j].to_string());
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// ドキュメント表の 1 行。
struct DocRow {
    sub: String,
    flag: String,
    default: String,
}

fn doc_rows(docs: &str) -> Vec<DocRow> {
    let mut rows = Vec::new();
    for line in docs.lines() {
        let line = line.trim();
        if !line.starts_with('|') {
            continue;
        }
        let cells: Vec<String> = line
            .trim_matches('|')
            .split('|')
            .map(|c| c.trim().replace('`', ""))
            .collect();
        if cells.len() < 4 {
            continue;
        }
        let sub = cells[0].trim();
        // 見出し行・区切り行を飛ばす。
        if sub.is_empty() || sub == "Command" || sub.starts_with('-') {
            continue;
        }
        // フラグ列に `--` が無ければフラグ表ではない。
        if !cells[1].contains("--") {
            continue;
        }
        // 1 セルに複数フラグ (`--a` / `--b`) がある行は、既定値セルも同じ数だけ
        // ` / ` で割れれば対応付ける。割れなければ既定値比較はしない。
        let flags: Vec<String> = cells[1]
            .split(" / ")
            .filter_map(|seg| {
                let p = seg.find("--")?;
                let name: String = seg[p + 2..]
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
                    .collect();
                if name.is_empty() {
                    None
                } else {
                    Some(name)
                }
            })
            .collect();
        let defaults: Vec<String> = cells[2]
            .split(" / ")
            .map(|s| s.trim().to_string())
            .collect();
        if flags.len() == defaults.len() {
            for (f, d) in flags.iter().zip(defaults.iter()) {
                rows.push(DocRow {
                    sub: sub.to_string(),
                    flag: f.clone(),
                    default: d.clone(),
                });
            }
        } else {
            for f in &flags {
                rows.push(DocRow {
                    sub: sub.to_string(),
                    flag: f.clone(),
                    default: String::new(), // 既定値比較はしない
                });
            }
        }
    }
    rows
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

fn source() -> BTreeMap<String, Vec<SrcFlag>> {
    parse_source(include_str!("../src/main.rs"))
}

#[test]
fn help_flags_match_parser_and_have_descriptions() {
    let src = source();
    let mut problems = Vec::new();
    for (sub, flags) in &src {
        let help = parse_help(&denno(&[sub, "--help"]));
        let mut help_map: BTreeMap<String, &HelpOpt> = BTreeMap::new();
        for o in &help {
            if o.name == "help" {
                continue; // clap 組み込み
            }
            help_map.insert(o.name.clone(), o);
        }
        let src_names: BTreeSet<String> = flags.iter().map(|f| f.name.clone()).collect();
        let help_names: BTreeSet<String> = help_map.keys().cloned().collect();
        for missing in src_names.difference(&help_names) {
            problems.push(format!(
                "{sub}: --{missing} is defined but absent from --help"
            ));
        }
        for extra in help_names.difference(&src_names) {
            problems.push(format!(
                "{sub}: --{extra} appears in --help but not in the parser"
            ));
        }
        for f in flags {
            if let Some(o) = help_map.get(&f.name) {
                if o.desc.trim().is_empty() {
                    problems.push(format!(
                        "{sub}: --{} has an empty --help description",
                        f.name
                    ));
                }
                for a in &f.aliases {
                    if !o.aliases.iter().any(|h| h == a) {
                        problems.push(format!(
                            "{sub}: --{} alias --{a} missing from --help",
                            f.name
                        ));
                    }
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "flag/help parity problems:\n{}",
        problems.join("\n")
    );
}

#[test]
fn help_defaults_match_code_defaults() {
    let src = source();
    let mut problems = Vec::new();
    let mut checked = 0usize;
    for (sub, flags) in &src {
        let help = parse_help(&denno(&[sub, "--help"]));
        let help_map: BTreeMap<String, &HelpOpt> =
            help.iter().map(|o| (o.name.clone(), o)).collect();
        for f in flags {
            let Some(o) = help_map.get(&f.name) else {
                continue;
            };
            if f.is_bool {
                continue; // clap は bool の既定値を表示しない
            }
            match (&f.default, &o.default) {
                (Some(code), Some(printed)) => {
                    if f.default_is_literal && !values_equal(code, printed) {
                        problems.push(format!(
                            "{sub}: --{} code default `{code}` != help default `{printed}`",
                            f.name
                        ));
                    }
                    checked += 1;
                }
                (Some(_code), None) => {
                    problems.push(format!(
                        "{sub}: --{} has a code default but --help prints none",
                        f.name
                    ));
                }
                (None, Some(printed)) => {
                    problems.push(format!(
                        "{sub}: --{} prints [default: {printed}] but the parser has no default",
                        f.name
                    ));
                }
                (None, None) => {}
            }
        }
    }
    assert!(
        checked >= 15,
        "default check looks broken: only {checked} flags checked"
    );
    assert!(
        problems.is_empty(),
        "default parity problems:\n{}",
        problems.join("\n")
    );
}

#[test]
fn docs_mention_every_flag_and_no_removed_flag() {
    let src = source();
    let docs = read_docs();
    let documented = dash_flags(&docs);

    let mut known: BTreeSet<String> = BTreeSet::new();
    for flags in src.values() {
        for f in flags {
            known.insert(f.name.clone());
            for a in &f.aliases {
                known.insert(a.clone());
            }
        }
    }

    let mut problems = Vec::new();
    for f in &known {
        if !documented.contains(f) {
            problems.push(format!("docs never mention --{f}"));
        }
    }
    for d in &documented {
        if !known.contains(d) {
            problems.push(format!(
                "docs mention --{d}, which the parser does not define"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "docs/parser flag drift:\n{}",
        problems.join("\n")
    );
}

#[test]
fn docs_table_defaults_match_code_defaults() {
    let src = source();
    let docs = read_docs();
    let mut problems = Vec::new();
    let mut checked = 0usize;
    for row in doc_rows(&docs) {
        if row.default.is_empty() {
            continue;
        }
        let Some(flags) = src.get(&row.sub) else {
            // フラグ表の Command 名がサブコマンドでない (HTTP 表など) 行は対象外。
            continue;
        };
        let Some(f) = flags.iter().find(|f| f.name == row.flag) else {
            continue;
        };
        if f.is_bool || !f.default_is_literal {
            continue;
        }
        let Some(code) = &f.default else { continue };
        // 既定値セルの先頭トークンだけを見る (`256 (accepted, unused)` 等)。
        let cell = row.default.split_whitespace().next().unwrap_or("");
        if cell.is_empty() || !values_equal(code, cell) {
            problems.push(format!(
                "docs {} --{}: default `{}` != code default `{code}`",
                row.sub, row.flag, row.default
            ));
        }
        checked += 1;
    }
    assert!(
        checked >= 20,
        "docs default check looks broken: only {checked} rows checked"
    );
    assert!(
        problems.is_empty(),
        "docs default drift:\n{}",
        problems.join("\n")
    );
}
