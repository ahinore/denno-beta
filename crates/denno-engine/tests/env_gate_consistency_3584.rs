//! task 3584: `DENNO_*` 環境変数の台帳・コード・文書の三者一致テスト。
//!
//! 走査するのはこのワークスペースの `crates/*/src/**/*.rs`。`std::env::var` /
//! `std::env::var_os` と各 crate の env ヘルパ (`env_flag` / `env_usize` /
//! `env.get` など)、および `const NAME: &str = "DENNO_.."` を経由した読み取りを
//! 拾い、次を固定する:
//!
//! (a) コードが読む名前はすべて `gate_audit::KNOWN_ENV_GATES` に載っている。
//! (b) その名前はすべて `docs/ENV_GATES.md` に記載されている
//!     (テスト専用の `INTERNAL_ENV_GATES` だけ免除)。
//! (c) 台帳や文書に載っているのにコードが読まない名前は無い (死んだ項目なし)。
//!
//! 台帳 (`crates/denno-engine/src/env_gates.rs`) は生成物。名前を足す/消すときは
//! 同じコミットで台帳と `docs/ENV_GATES.md` を直す。このテストが差分を列挙する。

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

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
            b'\\' => {
                i += 2;
            }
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

/// 1 ファイルから「環境から読まれる DENNO_* 名」を集める。
///
/// `consts` はワークスペース全体の `const NAME = "DENNO_.."` 表 (crate をまたぐ
/// `expert_vram::EXPERT_GPU_ENV` のような参照を解くため、ファイル単位ではなく全体)。
fn scan_text(text: &str, consts: &[(String, String)], out: &mut BTreeSet<String>) {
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
                        out.insert(val);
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
                    for (k, v) in consts {
                        if k == last {
                            out.insert(v.clone());
                        }
                    }
                }
            }
        }
    }

    // config の SPEC (`Some("DENNO_..")`) と gate_audit の `env:` / `path_env:`。
    for anchor in ["Some(\"DENNO_", "env: \"DENNO_", "path_env: \"DENNO_"] {
        for (pos, _) in text.match_indices(anchor) {
            let q = pos + anchor.len() - "DENNO_".len() - 1;
            if let Some((val, _)) = parse_literal(text, q) {
                if is_name(&val) {
                    out.insert(val);
                }
            }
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

fn source_reads(root: &Path) -> BTreeSet<String> {
    let crates = root.join("crates");
    let mut files = Vec::new();
    for e in fs::read_dir(&crates).expect("crates/ が読めない").flatten() {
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
    // 2 パス目: 各ファイルの読み取りを集める。
    let mut names = BTreeSet::new();
    for text in &texts {
        scan_text(text, &consts, &mut names);
    }
    // 3 パス目: `const NAME = "DENNO_.."` の NAME が定義以外でも参照されているなら、
    // その名前はヘルパ経由 (例: `env_usize(MAX_BODY_MB_ENV)`) で読まれている。
    // 動的な名前渡しは引数からは追えないので、const の参照自体を読み取りの証拠にする。
    for (ident, name) in &consts {
        let mut hits = 0usize;
        for text in &texts {
            let mut from = 0;
            while let Some(rel) = text[from..].find(ident.as_str()) {
                let at = from + rel;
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
    names
}

fn doc_names(root: &Path) -> BTreeSet<String> {
    let path = root.join("docs/ENV_GATES.md");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = BTreeSet::new();
    let mut rest = text.as_str();
    while let Some(open) = rest.find('`') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('`') else { break };
        let tok = &after[..close];
        if is_name(tok) {
            out.insert(tok.to_string());
        }
        rest = &after[close + 1..];
    }
    out
}

fn registry() -> BTreeSet<String> {
    denno_engine::gate_audit::KNOWN_ENV_GATES
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn diff(label: &str, expected: &BTreeSet<String>, actual: &BTreeSet<String>) {
    let missing: Vec<_> = expected.difference(actual).cloned().collect();
    let extra: Vec<_> = actual.difference(expected).cloned().collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{label} がずれている\n  台帳/期待にあって実際に無い ({}) : {missing:?}\n  実際にあって期待に無い ({}) : {extra:?}",
        missing.len(),
        extra.len()
    );
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない")
}

#[test]
fn registry_is_sorted_and_unique() {
    let reg = denno_engine::gate_audit::KNOWN_ENV_GATES;
    let mut sorted = reg.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        reg,
        sorted.as_slice(),
        "KNOWN_ENV_GATES は昇順・重複なしで保つ"
    );
    for n in reg {
        assert!(is_name(n), "台帳に DENNO_* でない名前: {n:?}");
    }
}

#[test]
fn every_read_name_is_in_gate_audit() {
    let root = root();
    diff(
        "コードが読む名前 vs gate_audit::KNOWN_ENV_GATES",
        &registry(),
        &source_reads(&root),
    );
}

#[test]
fn every_read_name_is_documented() {
    let root = root();
    let internal: BTreeSet<String> = denno_engine::gate_audit::INTERNAL_ENV_GATES
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut expected = registry();
    for n in &internal {
        assert!(
            expected.contains(n),
            "INTERNAL_ENV_GATES の {n} が台帳に無い"
        );
        expected.remove(n);
    }
    diff(
        "docs/ENV_GATES.md vs 台帳(内部免除を除く)",
        &expected,
        &doc_names(&root),
    );
}

#[test]
fn no_dead_names_in_registry_or_docs() {
    let root = root();
    let reads = source_reads(&root);
    // (c) 台帳の全項目がコードで読まれている。
    diff("台帳 vs コードが読む名前", &reads, &registry());
    // 文書の全項目もコードで読まれている (内部免除を除く)。
    let internal: BTreeSet<String> = denno_engine::gate_audit::INTERNAL_ENV_GATES
        .iter()
        .map(|s| s.to_string())
        .collect();
    let read_public: BTreeSet<String> = reads.difference(&internal).cloned().collect();
    let documented: BTreeSet<String> = doc_names(&root).difference(&internal).cloned().collect();
    diff("文書 vs コードが読む名前", &read_public, &documented);
}
