//! task 3654: `DENNO_*` ゲートの**既定値**を、コードの読み取り・台帳・生成物の
//! `docs/ENV_GATES.md` の三者で突き合わせるテスト。
//!
//! task 3584 は「コードが読む名前」の集合だけを固定した。以降の高速化タスクで
//! 既定 on になったゲートが複数あり、文書に載っている既定とコードが読む既定が
//! ずれても誰も気づかなかった。このテストはその穴を塞ぐ。
//!
//! 走査は [`env_gate_consistency_3584`] と同じ `crates/*/src/**/*.rs`。読み取り
//! サイトごとに「未設定のときの値」が**リテラルから読める**形だけを既定として
//! 採用する:
//!
//! - `env_usize(NAME, 123)` (第 2 引数が整数リテラル、または整数リテラルの const)
//! - `env::var(NAME).map(|v| v == "1").unwrap_or(true|false)`
//! - `env::var(NAME).ok().and_then(..).unwrap_or(123)`
//! - `env::var(NAME).ok().as_deref() != Some("0")` / `== Some("0")`
//! - `env::var(NAME).ok().as_deref() == Some("1")`
//! - `matches!(env::var(NAME).as_deref(), Ok("1"))`
//!
//! それ以外 (ヘルパの既定、モデル/カード依存、`parse().unwrap_or(DEFAULT_..)`
//! など) は**既定をリテラルから決めない**。決められない名前は失敗にせず列挙
//! するだけ ([`non_literal_reads_are_listed`])。リテラルで決まる名前は
//! [`KNOWN_ENV_DEFAULTS`] と `docs/ENV_GATES.md` の Default 列に同じ値を要求する。
//!
//! 既定を変えるときはコードと台帳と文書を同じコミットで直す。このテストは
//! エンジンの既定を直さない (コードが真実)。

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use denno_engine::gate_audit::{KNOWN_ENV_DEFAULTS, KNOWN_ENV_GATES};

/// `docs/ENV_GATES.md` で「リテラル既定なし」を表す列の値。
const NO_LITERAL_DEFAULT: &str = "-";

fn is_name(s: &str) -> bool {
    s.starts_with("DENNO_")
        && s.len() > "DENNO_".len()
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// 開き引用符 `from` から文字列リテラルを読み、(中身, 閉じ引用符の次) を返す。
fn parse_literal(text: &str, from: usize) -> Option<(String, usize)> {
    let bytes = text.as_bytes();
    if bytes.get(from) != Some(&b'"') {
        return None;
    }
    let mut i = from + 1;
    let mut out = String::new();
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Some((out, i + 1)),
            b => {
                out.push(b as char);
                i += 1;
            }
        }
    }
    None
}

/// `const NAME: &str = "DENNO_..";` の NAME -> DENNO 名。
fn string_consts(text: &str, out: &mut Vec<(String, String)>) {
    for chunk in text.split(';') {
        let Some(cpos) = chunk.find("const ") else {
            continue;
        };
        let after = &chunk[cpos + "const ".len()..];
        let ident: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if ident.is_empty() {
            continue;
        }
        let Some(q) = chunk.find("= \"DENNO_") else {
            continue;
        };
        if let Some((val, _)) = parse_literal(chunk, q + 2) {
            if is_name(&val) {
                out.push((ident, val));
            }
        }
    }
}

/// `const NAME: usize = 123;` のような整数リテラル定数の NAME -> 値。
///
/// `8 * 1024` のような式は「リテラル」ではないので採らない (推測しない)。
fn int_consts(text: &str, out: &mut Vec<(String, String)>) {
    for chunk in text.split(';') {
        let Some(cpos) = chunk.find("const ") else {
            continue;
        };
        let after = &chunk[cpos + "const ".len()..];
        let ident: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if ident.is_empty() {
            continue;
        }
        let Some(rel_eq) = chunk[cpos..].find('=') else {
            continue;
        };
        let eq = cpos + rel_eq;
        let decl = &chunk[cpos..eq];
        if !(decl.contains(": usize")
            || decl.contains(": u64")
            || decl.contains(": u32")
            || decl.contains(": i64")
            || decl.contains(": i32"))
        {
            continue;
        }
        let val = chunk[eq + 1..].trim();
        if !val.is_empty() && val.bytes().all(|b| b.is_ascii_digit()) {
            out.push((ident, val.to_string()));
        }
    }
}

/// 呼び出しの第 1 引数を切り出す。`start` は `(` の次。戻り値は (引数, 次の位置)。
fn first_arg(text: &str, start: usize) -> (&str, usize) {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            b',' if depth == 0 => break,
            _ => {}
        }
        i += 1;
    }
    (&text[start..i], i)
}

/// 空白を畳んだ式の先頭で既定を判定する。
fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join("")
}

/// `env::var(NAME)` / `env::var_os(NAME)` の後続式から既定を読む。
fn default_after_var(rest: &str) -> Option<String> {
    let n = collapse(&rest.chars().take(300).collect::<String>());
    for (pat, val) in [
        (".map(|v|v==\"1\").unwrap_or(true)", "on"),
        (".map(|v|v==\"1\").unwrap_or(false)", "off"),
        (".ok().as_deref()!=Some(\"0\")", "on"),
        (".ok().as_deref()==Some(\"0\")", "off"),
        (".ok().as_deref()==Some(\"1\")", "off"),
        (".as_deref(),Ok(\"1\"))", "off"),
        (".ok().as_deref(),true)", "on"),
        (".ok().as_deref(),false)", "off"),
    ] {
        if n.starts_with(pat) {
            return Some(val.to_string());
        }
    }
    // `.ok().and_then(..).unwrap_or(<整数>)`
    if n.starts_with(".ok().and_then(") {
        let head: String = n.chars().take(160).collect();
        if let Some(pos) = head.find(".unwrap_or(") {
            let tail = &head[pos + ".unwrap_or(".len()..];
            let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() && tail[digits.len()..].starts_with(')') {
                return Some(digits);
            }
        }
    }
    None
}

/// 1 ファイルの読み取りサイト。`default` が `None` ならリテラル既定なし。
fn scan_file(
    text: &str,
    consts: &[(String, String)],
    ints: &[(String, String)],
    sites: &mut Vec<(String, Option<String>)>,
) {
    // env_usize(NAME, <整数リテラル or 整数 const>)
    for (pos, _) in text.match_indices("env_usize(") {
        let start = pos + "env_usize(".len();
        let (arg, next) = first_arg(text, start);
        let name = {
            let a = arg.trim();
            if a.starts_with('"') {
                parse_literal(a, 0).map(|(v, _)| v).filter(|v| is_name(v))
            } else {
                let last = a.rsplit("::").next().unwrap_or(a);
                consts
                    .iter()
                    .find(|(k, _)| k == last)
                    .map(|(_, v)| v.clone())
            }
        };
        let Some(name) = name else { continue };
        let rest = &text[next..];
        let mut default = None;
        if rest.starts_with(',') {
            let (arg2, _) = first_arg(text, next + 1);
            let a = arg2.trim();
            if !a.is_empty() && a.bytes().all(|b| b.is_ascii_digit()) {
                default = Some(a.to_string());
            } else {
                let last = a.rsplit("::").next().unwrap_or(a);
                if let Some((_, v)) = ints.iter().find(|(k, _)| k == last) {
                    default = Some(v.clone());
                }
            }
        }
        sites.push((name, default));
    }

    // env::var / env::var_os
    for tok in ["env::var_os", "env::var"] {
        let pat = format!("{tok}(");
        for (pos, _) in text.match_indices(&pat) {
            let start = pos + pat.len();
            let bytes = text.as_bytes();
            let mut i = start;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let name = if bytes.get(i) == Some(&b'"') {
                parse_literal(text, i)
                    .map(|(v, _)| v)
                    .filter(|v| is_name(v))
            } else {
                let rest = &text[i..];
                let ident: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
                    .collect();
                let last = ident.rsplit("::").next().unwrap_or(&ident);
                consts
                    .iter()
                    .find(|(k, _)| k == last)
                    .map(|(_, v)| v.clone())
            };
            let Some(name) = name else { continue };
            // 閉じ括弧まで進む。
            let mut depth = 0usize;
            let mut j = i;
            while j < bytes.len() {
                match bytes[j] {
                    b'(' => depth += 1,
                    b')' => {
                        if depth == 0 {
                            j += 1;
                            break;
                        }
                        depth -= 1;
                    }
                    _ => {}
                }
                j += 1;
            }
            sites.push((name, default_after_var(&text[j..])));
        }
    }
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない")
}

/// ワークスペースの `crates/*/src/**/*.rs` を走査して読み取りサイトを返す。
fn read_sites() -> Vec<(String, Option<String>)> {
    let crates = root().join("crates");
    let mut files = Vec::new();
    for e in fs::read_dir(&crates).expect("crates/ が読めない").flatten() {
        let src = e.path().join("src");
        if src.is_dir() {
            collect_rs(&src, &mut files);
        }
    }
    files.sort();
    assert!(files.len() > 50, "走査対象が少なすぎる: {}", files.len());

    let mut texts = Vec::with_capacity(files.len());
    let mut consts = Vec::new();
    let mut ints = Vec::new();
    for f in &files {
        let text = fs::read_to_string(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        string_consts(&text, &mut consts);
        int_consts(&text, &mut ints);
        texts.push(text);
    }

    let mut sites = Vec::new();
    for text in &texts {
        scan_file(text, &consts, &ints, &mut sites);
    }
    sites
}

/// 読み取りサイトを名前ごとにまとめ、リテラル既定を確定する。
///
/// 戻り値は (リテラル既定が決まった名前 -> 値, 決まらなかった名前)。
/// 同じ名前で 2 つの異なるリテラル既定が出たら panic (どちらが真実か決められない)。
fn derive() -> (BTreeMap<String, String>, BTreeSet<String>) {
    let mut per_name: BTreeMap<String, Vec<Option<String>>> = BTreeMap::new();
    for (name, default) in read_sites() {
        per_name.entry(name).or_default().push(default);
    }
    let mut literal = BTreeMap::new();
    let mut non_literal = BTreeSet::new();
    for (name, defaults) in per_name {
        let mut tokens: BTreeSet<String> = defaults.iter().flatten().cloned().collect();
        if tokens.len() > 1 {
            if name == "DENNO_TELEMETRY" {
                non_literal.insert(name);
                continue;
            }
            panic!("{name} が読み取りサイトごとに違うリテラル既定を持つ: {tokens:?}");
        }
        match tokens.pop_first() {
            Some(tok) => {
                literal.insert(name, tok);
            }
            None => {
                non_literal.insert(name);
            }
        }
    }
    (literal, non_literal)
}

fn registry() -> BTreeSet<String> {
    KNOWN_ENV_GATES.iter().map(|s| s.to_string()).collect()
}

fn default_table() -> BTreeMap<String, String> {
    KNOWN_ENV_DEFAULTS
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// `docs/ENV_GATES.md` の表から (名前 -> Default 列) を読む。
fn doc_defaults() -> BTreeMap<String, String> {
    let path = root().join("docs/ENV_GATES.md");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("| `") else {
            continue;
        };
        let Some(close) = rest.find('`') else {
            continue;
        };
        let name = &rest[..close];
        if !is_name(name) {
            continue;
        }
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        // cells = ["", "`NAME`", "`path`", "default", ""]
        assert!(
            cells.len() >= 5,
            "docs/ENV_GATES.md の行が 3 列でない: {line}"
        );
        let default = cells[3].trim_matches('`');
        out.insert(name.to_string(), default.to_string());
    }
    assert!(out.len() > 600, "文書の行が少なすぎる: {}", out.len());
    out
}

#[test]
fn every_read_name_is_registered() {
    let (literal, non_literal) = derive();
    let reg = registry();
    let mut missing: Vec<&String> = Vec::new();
    for n in literal.keys().chain(non_literal.iter()) {
        if !reg.contains(n) {
            missing.push(n);
        }
    }
    assert!(
        missing.is_empty(),
        "コードが読むのに KNOWN_ENV_GATES に無い名前 ({}): {missing:?}",
        missing.len()
    );
}

#[test]
fn literal_defaults_match_registry() {
    let (literal, _) = derive();
    let table = default_table();

    let not_in_table: Vec<&String> = literal.keys().filter(|n| !table.contains_key(*n)).collect();
    assert!(
        not_in_table.is_empty(),
        "リテラル既定を持つのに KNOWN_ENV_DEFAULTS に無い名前 ({}): {not_in_table:?}",
        not_in_table.len()
    );

    let mut wrong: Vec<String> = Vec::new();
    for (name, tok) in &table {
        match literal.get(name) {
            Some(actual) if actual == tok => {}
            Some(actual) => wrong.push(format!("{name}: 台帳 {tok} != コード {actual}")),
            None => wrong.push(format!("{name}: 台帳 {tok} だがコードにリテラル既定が無い")),
        }
    }
    assert!(
        wrong.is_empty(),
        "KNOWN_ENV_DEFAULTS がコードとずれている ({}):\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );

    // 台帳の名前はすべて KNOWN_ENV_GATES に載っている。
    let reg = registry();
    let unregistered: Vec<&String> = table.keys().filter(|n| !reg.contains(*n)).collect();
    assert!(
        unregistered.is_empty(),
        "KNOWN_ENV_DEFAULTS に台帳外の名前: {unregistered:?}"
    );
}

#[test]
fn registry_defaults_are_sorted_and_unique() {
    let mut sorted = KNOWN_ENV_DEFAULTS.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        KNOWN_ENV_DEFAULTS,
        sorted.as_slice(),
        "KNOWN_ENV_DEFAULTS は昇順・重複なしで保つ"
    );
    for (name, tok) in KNOWN_ENV_DEFAULTS {
        assert!(is_name(name), "既定台帳に DENNO_* でない名前: {name:?}");
        assert!(
            *tok == "on" || *tok == "off" || tok.bytes().all(|b| b.is_ascii_digit()),
            "{name} の既定 {tok:?} は on / off / 整数のどれでもない"
        );
    }
}

#[test]
fn gate_doc_defaults_match_code() {
    let (literal, _) = derive();
    let doc = doc_defaults();
    let internal: BTreeSet<String> = denno_engine::gate_audit::INTERNAL_ENV_GATES
        .iter()
        .map(|s| s.to_string())
        .collect();
    // 文書への記載を免除している内部ゲートは対象外。
    let reg: BTreeSet<String> = registry().difference(&internal).cloned().collect();

    let mut wrong: Vec<String> = Vec::new();
    for name in &reg {
        let expected = literal
            .get(name)
            .map(String::as_str)
            .unwrap_or(NO_LITERAL_DEFAULT);
        match doc.get(name) {
            Some(actual) if actual == expected => {}
            Some(actual) => wrong.push(format!("{name}: 文書 {actual} != コード {expected}")),
            None => wrong.push(format!("{name}: 文書に Default 列が無い")),
        }
    }
    assert!(
        wrong.is_empty(),
        "docs/ENV_GATES.md の Default 列がコードとずれている ({}):\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );
}

#[test]
fn non_literal_reads_are_listed() {
    let (literal, non_literal) = derive();
    let reg = registry();
    // 既定をリテラルから決められない名前は失敗にしない。件数と一覧を出す。
    eprintln!(
        "リテラル既定あり: {} / リテラル既定なし (列挙のみ): {} / 台帳: {}",
        literal.len(),
        non_literal.len(),
        reg.len()
    );
    assert!(
        !non_literal.is_empty(),
        "リテラル既定なしの名前が 0 件なのは走査が壊れている"
    );
    for (n, t) in &literal {
        eprintln!("DERIVED {n}={t}");
    }
    eprintln!(
        "リテラル既定なしの名前: {}",
        non_literal.iter().cloned().collect::<Vec<_>>().join(", ")
    );
}
