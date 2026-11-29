//! task 3109: workspace の Cargo.toml / Cargo.lock 衛生監査。
//!
//! 非エンジン crate (`denno-server` / `denno-cli` / `denno-telemetry` /
//! `denno-view`) とワークスペース直下の manifest をテキストとして読み、
//! 次を固定する (追加クレート無し、モデル/GPU/ネットワーク不使用):
//!
//! 1. 依存の `path = "..."` はすべて相対で、解決先に `Cargo.toml` が実在する。
//! 2. manifest に絶対パス (`/home`・`/work`・`/tmp`・`/root` 等) が無い。
//! 3. 宣言した依存は必ずソースから参照されている (未使用依存の再発防止)。
//!    `[dependencies]` は `src/`、`[dev-dependencies]` は `src/` + `tests/` を見る。
//! 4. `[workspace] members` と `crates/` 配下の実ディレクトリが一致する。
//! 5. `[workspace.dependencies]` の各項目を 1 つ以上の crate が使っている。
//! 6. path 依存の `features = [...]` が参照先 manifest の `[features]` に実在する。
//!
//! なお非エンジン crate は `[features]` を持たないため `--no-default-features`
//! は当該 crate では no-op で、実際に切り替わるのは `denno-engine` の
//! `default = ["par"]` のみ。この行列は REPORT_P3109.md に実測を記録している。

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const NON_ENGINE_CRATES: &[&str] = &["denno-server", "denno-cli", "denno-telemetry", "denno-view"];

/// リポジトリ直下 (このテストは `crates/denno-cli/tests/`)。
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// 依存テーブルの 1 行。`section` は `[dependencies]` 等の見出し。
#[derive(Debug)]
struct DepLine {
    section: String,
    /// 正規化した依存名 (workspace 継承の `name.workspace` は `name`)。
    name: String,
    /// `=` より右の生テキスト。
    value: String,
}

/// manifest を行単位で走査し、依存テーブルの行だけを返す。
fn dep_lines(manifest: &str) -> Vec<DepLine> {
    let mut out = Vec::new();
    let mut section = String::new();
    for raw in manifest.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            section = line.to_string();
            continue;
        }
        if section != "[dependencies]" && section != "[dev-dependencies]" {
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let mut name = key.trim().to_string();
        if let Some(base) = name.strip_suffix(".workspace") {
            name = base.to_string();
        }
        out.push(DepLine {
            section: section.clone(),
            name,
            value: value.trim().to_string(),
        });
    }
    out
}

/// `features = ["a", "b"]` の引用符内を集める。
fn quoted_list(value: &str, key: &str) -> Option<Vec<String>> {
    let needle = format!("{key} = [");
    let start = value.find(&needle)? + needle.len();
    let rest = &value[start..];
    let end = rest.find(']')?;
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    for ch in rest[..end].chars() {
        match ch {
            '"' => {
                if in_str {
                    out.push(cur.clone());
                    cur.clear();
                }
                in_str = !in_str;
            }
            _ if in_str => cur.push(ch),
            _ => {}
        }
    }
    Some(out)
}

/// `path = "..."` の値を取り出す。
fn path_value(value: &str) -> Option<String> {
    let start = value.find("path = \"")? + "path = \"".len();
    let rest = &value[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// `[features]` のキー集合。
fn feature_keys(manifest: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut in_features = false;
    for raw in manifest.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_features = line == "[features]";
            continue;
        }
        if !in_features || line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((key, _)) = line.split_once('=') {
            out.insert(key.trim().to_string());
        }
    }
    out
}

/// `[workspace] members = [ ... ]` の文字列を集める (複数行対応)。
fn workspace_members(manifest: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_list = false;
    for raw in manifest.lines() {
        let line = raw.trim();
        if !in_list {
            if let Some(rest) = line.strip_prefix("members = [") {
                in_list = true;
                collect_quoted(rest, &mut out);
                if rest.contains(']') {
                    in_list = false;
                }
            }
            continue;
        }
        collect_quoted(line, &mut out);
        if line.contains(']') {
            in_list = false;
        }
    }
    out
}

fn collect_quoted(text: &str, out: &mut Vec<String>) {
    let mut cur = String::new();
    let mut in_str = false;
    for ch in text.chars() {
        match ch {
            '"' => {
                if in_str {
                    out.push(cur.clone());
                    cur.clear();
                }
                in_str = !in_str;
            }
            ']' if !in_str => break,
            _ if in_str => cur.push(ch),
            _ => {}
        }
    }
}

/// ソースが依存名 (Rust のモジュール名) を参照しているか。
fn references_module(text: &str, module: &str) -> bool {
    let bytes = text.as_bytes();
    let needle = module.as_bytes();
    let mut from = 0;
    while let Some(pos) = find(&bytes[from..], needle) {
        let at = from + pos;
        from = at + needle.len();
        let before_ok = at == 0 || !is_ident(bytes[at - 1]);
        let after = at + needle.len();
        let after_ok = after == bytes.len() || !is_ident(bytes[after]);
        if !(before_ok && after_ok) {
            continue;
        }
        // 前後の空白を飛ばして `::` / `use name` / `extern crate name` を確認。
        let tail = &text[after..];
        let tail_trim = tail.trim_start();
        if tail_trim.starts_with("::") {
            return true;
        }
        let line_start = text[..at].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let prefix = text[line_start..at].trim_start();
        let prefix = prefix.strip_prefix("pub ").unwrap_or(prefix);
        if prefix == "use " || prefix == "extern crate " {
            return true;
        }
    }
    false
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn crate_sources(crate_dir: &Path) -> String {
    let mut out = String::new();
    for sub in ["src", "tests"] {
        let dir = crate_dir.join(sub);
        collect_rs(&dir, &mut out);
    }
    out
}

fn collect_rs(dir: &Path, out: &mut String) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push_str(&read(&path));
            out.push('\n');
        }
    }
}

#[test]
fn path_dependencies_are_relative_and_exist() {
    let root = repo_root();
    let mut manifests = vec![root.join("Cargo.toml")];
    for name in NON_ENGINE_CRATES {
        manifests.push(root.join("crates").join(name).join("Cargo.toml"));
    }
    for manifest in manifests {
        let text = read(&manifest);
        let base = manifest.parent().unwrap().to_path_buf();
        for dep in dep_lines(&text) {
            let Some(rel) = path_value(&dep.value) else {
                continue;
            };
            assert!(
                !rel.starts_with('/') && !rel.contains('\\') && !rel.contains(':'),
                "{}: dependency `{}` uses a non-portable path `{rel}`",
                manifest.display(),
                dep.name
            );
            let target = base.join(&rel).join("Cargo.toml");
            assert!(
                target.is_file(),
                "{}: dependency `{}` points at missing {}",
                manifest.display(),
                dep.name,
                target.display()
            );
        }
    }
}

#[test]
fn manifests_have_no_absolute_host_paths() {
    let root = repo_root();
    let mut manifests = vec![root.join("Cargo.toml")];
    for name in NON_ENGINE_CRATES {
        manifests.push(root.join("crates").join(name).join("Cargo.toml"));
    }
    for manifest in manifests {
        let text = read(&manifest);
        for bad in ["/home/", "/work/", "/tmp/", "/root/", "/Users/"] {
            assert!(
                !text.contains(bad),
                "{} contains host path fragment `{bad}`",
                manifest.display()
            );
        }
    }
}

#[test]
fn declared_dependencies_are_referenced_in_sources() {
    let root = repo_root();
    for name in NON_ENGINE_CRATES {
        let dir = root.join("crates").join(name);
        let text = read(&dir.join("Cargo.toml"));
        let src = crate_sources(&dir);
        let mut missing = Vec::new();
        for dep in dep_lines(&text) {
            let module = dep.name.replace('-', "_");
            if !references_module(&src, &module) {
                missing.push(format!("{} ({})", dep.name, dep.section));
            }
        }
        assert!(
            missing.is_empty(),
            "{name}: dependencies declared but never referenced: {missing:?}"
        );
    }
}

#[test]
fn workspace_members_match_crate_directories() {
    let root = repo_root();
    let members: BTreeSet<String> = workspace_members(&read(&root.join("Cargo.toml")))
        .into_iter()
        .collect();
    let mut dirs = BTreeSet::new();
    for entry in fs::read_dir(root.join("crates")).expect("read crates dir") {
        let path = entry.expect("crate dir entry").path();
        if path.join("Cargo.toml").is_file() {
            let rel = path.strip_prefix(&root).expect("strip root");
            dirs.insert(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    assert_eq!(
        members, dirs,
        "workspace members and crates/ directories disagree"
    );
}

#[test]
fn workspace_dependencies_are_used_by_some_crate() {
    let root = repo_root();
    let workspace_text = read(&root.join("Cargo.toml"));
    let mut declared = BTreeSet::new();
    let mut in_table = false;
    for raw in workspace_text.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_table = line == "[workspace.dependencies]";
            continue;
        }
        if !in_table || line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((key, _)) = line.split_once('=') {
            declared.insert(key.trim().to_string());
        }
    }
    let mut used: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for name in NON_ENGINE_CRATES {
        let text = read(&root.join("crates").join(name).join("Cargo.toml"));
        for raw in text.lines() {
            let line = raw.trim();
            if let Some((key, _)) = line.split_once('=') {
                let key = key.trim();
                if let Some(base) = key.strip_suffix(".workspace") {
                    used.entry(base.to_string()).or_default().push(name);
                }
            }
        }
    }
    let unused: Vec<&String> = declared.iter().filter(|d| !used.contains_key(*d)).collect();
    assert!(
        unused.is_empty(),
        "workspace.dependencies never used via `x.workspace = true`: {unused:?}"
    );
}

#[test]
fn path_dependency_feature_refs_exist() {
    let root = repo_root();
    let mut manifests = vec![root.join("Cargo.toml")];
    for name in NON_ENGINE_CRATES {
        manifests.push(root.join("crates").join(name).join("Cargo.toml"));
    }
    for manifest in manifests {
        let text = read(&manifest);
        let base = manifest.parent().unwrap().to_path_buf();
        for dep in dep_lines(&text) {
            let Some(rel) = path_value(&dep.value) else {
                continue;
            };
            let Some(features) = quoted_list(&dep.value, "features") else {
                continue;
            };
            let target = base.join(&rel).join("Cargo.toml");
            let available = feature_keys(&read(&target));
            for feature in features {
                assert!(
                    available.contains(&feature),
                    "{}: dependency `{}` requests unknown feature `{feature}` (available: {available:?})",
                    manifest.display(),
                    dep.name
                );
            }
        }
    }
}
