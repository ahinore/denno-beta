//! task 3699: `docs/ENV_GATES.md` の生成器。
//!
//! `docs/ENV_GATES.md` は派生データなので、マージのたびに `Total:` 行と
//! `## PREFIX (N)` 見出しを手で直さない。このバイナリが木を走査して
//! ページ全体 (ヘッダ文、Total 行、節と件数、名前順の行) を書き出す。
//!
//!     cargo run -q -p denno-engine --bin gen-env-gates
//!
//! 走査規則は `crates/denno-engine/tests/env_gate_consistency_3584.rs` と同じ:
//! `crates/*/src/**/*.rs` から `env::var` / `env::var_os` / 各 crate の env
//! ヘルパ / `const NAME = "DENNO_.."` (とその参照) を拾う。テスト専用の
//! `INTERNAL_ENV_GATES` は載せない。
//!
//! `Read in` 列は、そのゲートを実際に読むファイルのうちパス順で最初のもの。
//! `gate_audit` の PTX 要求表はゲートを監査するだけで読まないので、直接の
//! 読み取りが無いときだけ使う。`(const only)` は、参照付きの
//! `const NAME = "DENNO_.."` 経由でしか名前が出てこない場合。
//!
//! `crates/denno-engine/tests/env_gate_doc_3699.rs` が、コミット済みの
//! `docs/ENV_GATES.md` とこの生成結果の一致を検査する。

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// ページ冒頭のコメント。ここに再生成コマンドを 1 行で置く。
const REGENERATE_COMMENT: &str =
    "<!-- regenerate: cargo run -q -p denno-engine --bin gen-env-gates -->\n";

/// ヘッダ本文。Total 行の前まで (末尾は空行 1 つ)。
const HEADER: &str = "\
# DENNO_* Gate Index

Complete index of every `DENNO_*` environment variable that the crates in
this workspace read at runtime. Generated from the source tree by
`cargo run -q -p denno-engine --bin gen-env-gates`; the page is derived data,
so never resolve a merge conflict here by hand: take either side, run that
command, and commit the result. `crates/denno-engine/tests/env_gate_doc_3699.rs`
fails when the committed page differs from the generator's output.

`crates/denno-engine/src/env_gates.rs` holds the same names as
`KNOWN_ENV_GATES` (re-exported as `denno_engine::gate_audit::KNOWN_ENV_GATES`),
so the code, this page, and `gate_audit` cannot drift apart. The curated
user-facing subset with defaults and semantics stays in `docs/ENV_VARS.md`.

The index covers statically visible reads: `env::var` / `env::var_os`, the
per-crate env helpers, and `const NAME = \"DENNO_..\"` values that are
referenced. Names passed to a helper only through a runtime variable are
out of scope.

The *Read in* column names the first file, in path order, that reads the gate.
The PTX requirement table in `gate_audit` names gates it audits but does not
read them, so it is used only for gates with no direct read site; `(const only)`
means the name is reached only through a referenced `const NAME = \"DENNO_..\"`.
When a gate is read from several files the column shows one of them.

The *Default* column is the value the gate takes when the variable is unset,
when that value is a literal at the read site (`on`, `off`, or a number), taken
from `denno_engine::gate_audit::KNOWN_ENV_DEFAULTS` (and verified against code
by `crates/denno-engine/tests/env_gate_defaults_3654.rs`). A `-` means the read
does not take a single literal default.

Counts are generated, not hand-trusted: `crates/denno-engine/tests/env_gate_counts_3689.rs`
also verifies that the `Total:` line equals the number of table rows, that each
`## PREFIX (N)` header equals the rows under it, that every row carries its
section's prefix, and that sections are ordered by descending row count (ties
alphabetically by prefix).

";

/// env 読み取りの入口。長い綴りを先に置く (`env` 単体は `env(...)` 用)。
const READERS: &[&str] = &[
    "env::var_os",
    "env::var",
    "env_flag",
    "env_usize",
    "env_bool",
    "env_value",
    "env_recording",
    "env_string",
    "env_path",
    "env_or",
    "env_on",
    "env.get",
    "flag",
    "env",
];

/// 直接の読み取りでないが、ゲート名を載せる表 (`config` の SPEC、`gate_audit` の
/// `env:` / `path_env:`)。直接の読み取りが無いときの `Read in` にだけ使う。
const TABLE_ANCHORS: &[&str] = &["env: \"DENNO_", "path_env: \"DENNO_"];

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
            _ => {
                // DENNO_ 名は ASCII なので、文字境界は安全に進める。
                out.push(bytes[i] as char);
                i += 1;
            }
        }
    }
    None
}

/// `const NAME: &str = "DENNO_..";` の NAME -> DENNO 名。
fn const_map(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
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
    out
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

/// 走査結果。`direct` / `table` は「ワークスペースからの相対パス -> 名前」。
struct Scan {
    names: BTreeSet<String>,
    direct: BTreeMap<String, BTreeSet<String>>,
    table: BTreeMap<String, BTreeSet<String>>,
}

fn scan(root: &Path) -> Scan {
    let crates = root.join("crates");
    let mut files = Vec::new();
    for e in fs::read_dir(&crates)
        .unwrap_or_else(|e| panic!("{}: {e}", crates.display()))
        .flatten()
    {
        let src = e.path().join("src");
        if src.is_dir() {
            collect_rs(&src, &mut files);
        }
    }
    files.sort();
    assert!(files.len() > 50, "走査対象が少なすぎる: {}", files.len());

    // 1 パス目: crate をまたぐ const 参照を解くため、全体の const 表を作る。
    let mut texts = Vec::with_capacity(files.len());
    let mut consts = Vec::new();
    for f in &files {
        let text = fs::read_to_string(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        consts.extend(const_map(&text));
        texts.push(text);
    }

    let rel = |f: &Path| -> String {
        f.strip_prefix(root)
            .unwrap_or(f)
            .to_string_lossy()
            .replace('\\', "/")
    };

    let mut direct: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut table: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (f, text) in files.iter().zip(texts.iter()) {
        let key = rel(f);
        for tok in READERS {
            let pat = format!("{tok}(");
            for (pos, _) in text.match_indices(&pat) {
                let mut i = pos + pat.len();
                let bytes = text.as_bytes();
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if bytes.get(i) == Some(&b'"') {
                    if let Some((val, _)) = parse_literal(text, i) {
                        if is_name(&val) {
                            direct.entry(key.clone()).or_default().insert(val);
                        }
                    }
                } else {
                    // 識別子 (`crate::x::ENV` も可) を読み、末尾セグメントで const を引く。
                    let rest = &text[i..];
                    let ident: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
                        .collect();
                    if !ident.is_empty() {
                        let last = ident.rsplit("::").next().unwrap_or(&ident);
                        for (k, v) in &consts {
                            if k == last {
                                direct.entry(key.clone()).or_default().insert(v.clone());
                            }
                        }
                    }
                }
            }
        }
        // config の SPEC (`Some("DENNO_..")`) は読み取り、`gate_audit` の表は名前の
        // 記載だけなので分けて持つ。
        for (pos, _) in text.match_indices("Some(\"DENNO_") {
            if let Some((val, _)) = parse_literal(text, pos + "Some(".len()) {
                if is_name(&val) {
                    direct.entry(key.clone()).or_default().insert(val);
                }
            }
        }
        for anchor in TABLE_ANCHORS {
            for (pos, _) in text.match_indices(anchor) {
                let q = pos + anchor.len() - "DENNO_".len() - 1;
                if let Some((val, _)) = parse_literal(text, q) {
                    if is_name(&val) {
                        table.entry(key.clone()).or_default().insert(val);
                    }
                }
            }
        }
    }

    let mut names: BTreeSet<String> = BTreeSet::new();
    for set in direct.values().chain(table.values()) {
        names.extend(set.iter().cloned());
    }
    // `const NAME = "DENNO_.."` の NAME が定義以外でも参照されているなら、その名前は
    // ヘルパ経由 (例: env ヘルパに `MAX_BODY_MB_ENV` を渡す形) で読まれている。
    // このファイル自身も走査対象なので、コメントに `名前(` の形を書かないこと
    // (`env_gate_consistency_3584` と同じ規則で拾われてしまう)。
    for (ident, name) in &consts {
        let mut hits = 0usize;
        for text in &texts {
            let mut from = 0;
            while let Some(at) = text[from..].find(ident.as_str()).map(|r| from + r) {
                let before = text[..at].chars().next_back();
                let after = text[at + ident.len()..].chars().next();
                let word = |c: Option<char>| !matches!(c, Some(c) if c.is_ascii_alphanumeric() || c == '_');
                if word(before) && word(after) {
                    hits += 1;
                }
                from = at + ident.len();
            }
        }
        if hits > 1 {
            names.insert(name.clone());
        }
    }

    // テスト専用の名前は利用者向けの索引に載せない (`env_gate_consistency_3584` と同じ)。
    for n in denno_engine::gate_audit::INTERNAL_ENV_GATES {
        names.remove(*n);
    }

    Scan {
        names,
        direct,
        table,
    }
}

/// 1 つの名前の `Read in` 列。
fn read_in(scan: &Scan, name: &str) -> String {
    let first = |m: &BTreeMap<String, BTreeSet<String>>| -> Option<String> {
        m.iter()
            .find(|(_, set)| set.contains(name))
            .map(|(path, _)| path.clone())
    };
    first(&scan.direct)
        .or_else(|| first(&scan.table))
        .unwrap_or_else(|| "(const only)".to_string())
}

/// 名前 -> 節の接頭辞 (`DENNO_PF_X` なら `PF`)。
fn section_of(name: &str) -> &str {
    let body = &name["DENNO_".len()..];
    body.split('_').next().unwrap_or(body)
}

fn render(scan: &Scan) -> String {
    let mut sections: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for n in &scan.names {
        sections.entry(section_of(n)).or_default().push(n);
    }
    // 行数の降順、同数は接頭辞の昇順。
    let mut ordered: Vec<(&str, Vec<&str>)> = sections.into_iter().collect();
    ordered.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(b.0)));

    let mut out = String::new();
    out.push_str(REGENERATE_COMMENT);
    out.push_str(HEADER);
    out.push_str(&format!("Total: {} names.\n", scan.names.len()));
    for (prefix, rows) in ordered {
        out.push_str(&format!(
            "\n## {prefix} ({})\n\n| Variable | Read in | Default |\n| --- | --- | --- |\n",
            rows.len()
        ));
        for name in rows {
            let def = denno_engine::gate_audit::KNOWN_ENV_DEFAULTS
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| *v)
                .unwrap_or("-");
            out.push_str(&format!("| `{name}` | `{}` | {def} |\n", read_in(scan, name)));
        }
    }
    out.push('\n');
    out
}

/// `CARGO_MANIFEST_DIR` からワークスペースルート (`crates/denno-engine/../..`)。
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない")
}

fn main() -> ExitCode {
    let mut stdout_only = false;
    let mut root = workspace_root();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--stdout" => stdout_only = true,
            "--help" | "-h" => {
                println!("usage: gen-env-gates [--stdout] [<workspace-root>]");
                println!("  writes docs/ENV_GATES.md (or prints it with --stdout)");
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown flag: {other}");
                return ExitCode::from(2);
            }
            other => root = PathBuf::from(other),
        }
    }
    let text = render(&scan(&root));
    if stdout_only {
        print!("{text}");
        return ExitCode::SUCCESS;
    }
    let path = root.join("docs/ENV_GATES.md");
    if let Err(e) = fs::write(&path, &text) {
        eprintln!("{}: {e}", path.display());
        return ExitCode::FAILURE;
    }
    println!("wrote {} ({} bytes)", path.display(), text.len());
    ExitCode::SUCCESS
}
