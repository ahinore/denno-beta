//! task 2729: workspace docs/README hygiene sweep.
//!
//! 既存の `docs_consistency_1249.rs` は `docs/` 配下だけを対象に、LAN 私有
//! IPv4 と `/home/<name>` の混入を見る。このファイルは対象を **README +
//! `docs/` + 非エンジン crate の doc コメント** に広げ、さらに「書いてある
//! ことが実装に存在するか」を突き合わせる:
//!
//! 1. README / docs / crate doc コメントに、私設 IPv4・メールアドレス・
//!    代表的な API キー接頭辞・ホスト内部パスが無いこと。
//! 2. `docs/ENV_VARS.md` / `QUICK_REFERENCE.md` / `FEATURES.md` が挙げる
//!    `DENNO_*` / `VIEW_*` が、実際に `crates/*/src` で読まれていること。
//! 3. `QUICK_REFERENCE.md` / `FEATURES.md` が挙げる CLI フラグが、clap の
//!    定義 (`long = "..."`, `visible_alias`, フィールド名由来) に存在すること。
//! 4. `QUICK_REFERENCE.md` の HTTP ルート表のパスが、server / flash / view の
//!    ルート登録に存在すること。
//!
//! すべてファイル走査だけで完結する決定論的テストで、ネットワークも
//! バイナリも使わない。CPU のみの環境で高速に回る。

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// ワークスペースのルート (`crates/denno-server` から 2 つ上)。
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("読めない {}: {e}", path.display()))
}

/// `dir` 配下の `.rs` を連結する (拡張子だけを見る。target は呼び出し側で除外)。
fn collect_rs(dir: &Path, out: &mut String) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("読めない {}: {e}", dir.display()));
    let mut paths: Vec<PathBuf> = entries.map(|e| e.expect("dir entry").path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) == Some("target") {
                continue;
            }
            collect_rs(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push_str(&read(&path));
            out.push('\n');
        }
    }
}

fn all_crate_src(root: &Path) -> String {
    let mut out = String::new();
    collect_rs(&root.join("crates"), &mut out);
    out
}

fn crate_src(root: &Path, name: &str) -> String {
    let mut out = String::new();
    collect_rs(&root.join("crates").join(name).join("src"), &mut out);
    out
}

// ---------------------------------------------------------------------------
// リテラル走査 (私設 IPv4 / メール / API キー / ホスト内部パス)
// ---------------------------------------------------------------------------

/// 4 オクテットの私設 IPv4 を 1 つ返す。`v10.0.1` のような 3 オクテットの
/// バージョン表記や `110.0.1.2` は対象外。
fn private_ipv4(line: &str) -> Option<String> {
    let b = line.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
            i += 1;
        }
        let token = line[start..i].trim_end_matches('.');
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 4 {
            continue;
        }
        let mut octets = [0u8; 4];
        let mut valid = true;
        for (k, part) in parts.iter().enumerate() {
            if part.is_empty() || part.len() > 3 {
                valid = false;
                break;
            }
            match part.parse::<u16>() {
                Ok(v) if v <= 255 => octets[k] = v as u8,
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if !valid {
            continue;
        }
        let private = octets[0] == 10
            || (octets[0] == 172 && (16..=31).contains(&octets[1]))
            || (octets[0] == 192 && octets[1] == 168);
        if private {
            return Some(token.to_string());
        }
    }
    None
}

fn is_email_local(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

fn is_email_domain(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

/// メールアドレスを 1 つ返す。`probs@V` や `c = a@b^T` のような数式・記号は
/// ドメイン側にドットが無いので拾わない。
fn email_address(line: &str) -> Option<String> {
    let b = line.as_bytes();
    for (i, &byte) in b.iter().enumerate() {
        if byte != b'@' {
            continue;
        }
        let mut start = i;
        while start > 0 && is_email_local(b[start - 1]) {
            start -= 1;
        }
        let mut end = i + 1;
        while end < b.len() && is_email_domain(b[end]) {
            end += 1;
        }
        let local = &line[start..i];
        let domain = &line[i + 1..end];
        if local.is_empty() || !domain.contains('.') {
            continue;
        }
        let last = domain.rsplit('.').next().unwrap_or("");
        if last.len() >= 2 && last.chars().all(|c| c.is_ascii_alphabetic()) {
            return Some(format!("{local}@{domain}"));
        }
    }
    None
}

/// 代表的な API キー接頭辞。`task-...` の "sk-" のような語中一致は
/// 直前が英数字でないことを要求して除外する。
fn secret_literal(line: &str) -> Option<String> {
    fn boundary(b: &[u8], pos: usize) -> bool {
        pos == 0 || !(b[pos - 1].is_ascii_alphanumeric() || matches!(b[pos - 1], b'_' | b'-'))
    }
    let b = line.as_bytes();
    for (prefix, min_len) in [
        ("sk-", 12usize),
        ("ghp_", 20),
        ("gho_", 20),
        ("ghu_", 20),
        ("ghs_", 20),
        ("ghr_", 20),
    ] {
        let mut from = 0;
        while let Some(rel) = line[from..].find(prefix) {
            let pos = from + rel;
            if boundary(b, pos) {
                let rest = &line[pos + prefix.len()..];
                let n = rest
                    .bytes()
                    .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
                    .count();
                if n >= min_len {
                    return Some(format!("{prefix}{}", &rest[..n]));
                }
            }
            from = pos + 1;
        }
    }
    // AWS access key id
    if let Some(pos) = line.find("AKIA") {
        if boundary(b, pos) {
            let rest = &line[pos + 4..];
            let n = rest
                .bytes()
                .take_while(|c| c.is_ascii_alphanumeric())
                .count();
            if n >= 16 {
                return Some(format!("AKIA{}", &rest[..n]));
            }
        }
    }
    // Slack token
    for kind in ["xoxb-", "xoxa-", "xoxp-", "xoxr-", "xoxs-"] {
        if let Some(pos) = line.find(kind) {
            if boundary(b, pos) {
                let rest = &line[pos + kind.len()..];
                let n = rest
                    .bytes()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == b'-')
                    .count();
                if n >= 10 {
                    return Some(format!("{kind}{}", &rest[..n]));
                }
            }
        }
    }
    None
}

/// `/home/<name>` 形式のホスト内部パス。
fn host_home_path(line: &str) -> Option<String> {
    let pos = line.find("/home/")?;
    let rest = &line[pos + "/home/".len()..];
    let n = rest
        .bytes()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
        .count();
    if n == 0 {
        return None;
    }
    Some(format!("/home/{}", &rest[..n]))
}

fn scan_line(label: &str, line_no: usize, line: &str, problems: &mut Vec<String>) {
    if let Some(v) = private_ipv4(line) {
        problems.push(format!("{label}:{line_no}: 私設 IPv4 {v}"));
    }
    if let Some(v) = email_address(line) {
        problems.push(format!("{label}:{line_no}: メールアドレス {v}"));
    }
    if let Some(v) = secret_literal(line) {
        problems.push(format!("{label}:{line_no}: API キーらしき値 {v}"));
    }
    if let Some(v) = host_home_path(line) {
        problems.push(format!("{label}:{line_no}: ホスト内部パス {v}"));
    }
}

/// README / docs の Markdown・YAML を走査する。
fn scan_docs_tree(root: &Path, problems: &mut Vec<String>) {
    let mut files = vec![root.join("README.md"), root.join("README.ja.md")];
    let mut stack = vec![root.join("docs")];
    while let Some(dir) = stack.pop() {
        let entries =
            fs::read_dir(&dir).unwrap_or_else(|e| panic!("読めない {}: {e}", dir.display()));
        for entry in entries {
            let path = entry.expect("docs entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("md") | Some("yaml") | Some("yml")
            ) {
                files.push(path);
            }
        }
    }
    files.sort();
    for path in files {
        let label = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        for (idx, line) in read(&path).lines().enumerate() {
            scan_line(&label, idx + 1, line, problems);
        }
    }
}

/// 非エンジン crate の doc コメント (`//!` / `///`) を走査する。
fn scan_crate_doc_comments(root: &Path, problems: &mut Vec<String>) {
    for krate in ["denno-cli", "denno-server", "denno-view", "denno-telemetry"] {
        let mut stack = vec![root.join("crates").join(krate).join("src")];
        while let Some(dir) = stack.pop() {
            let entries =
                fs::read_dir(&dir).unwrap_or_else(|e| panic!("読めない {}: {e}", dir.display()));
            for entry in entries {
                let path = entry.expect("crate entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                    let label = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    for (idx, line) in read(&path).lines().enumerate() {
                        let t = line.trim_start();
                        if t.starts_with("//!") || t.starts_with("///") {
                            scan_line(&label, idx + 1, line, problems);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn workspace_docs_have_no_private_literals() {
    let root = workspace_root();
    let mut problems = Vec::new();
    scan_docs_tree(&root, &mut problems);
    scan_crate_doc_comments(&root, &mut problems);
    assert!(
        problems.is_empty(),
        "docs/README/crate doc に公開不可のリテラルが {} 件ある:\n{}",
        problems.len(),
        problems.join("\n")
    );
}

#[test]
fn literal_scanner_rejects_private_samples() {
    // 検出する側 (予約された範囲表記のみ。実ホスト値は使わない)。
    assert!(private_ipv4("bind 192.168.10.5:8098").is_some());
    assert!(private_ipv4("host 10.1.2.3").is_some());
    assert!(private_ipv4("host 172.16.0.9").is_some());
    assert!(private_ipv4("host 172.31.255.254").is_some());
    assert!(email_address("contact ops@example.com for access").is_some());
    assert!(secret_literal("token sk-abcdefghijklmnop").is_some());
    assert!(secret_literal("aws AKIAABCDEFGHIJKLMNOP").is_some());
    assert!(host_home_path("weights in /home/alice/models").is_some());

    // 拾わない側。
    assert!(private_ipv4("version v10.0.1 released").is_none());
    assert!(private_ipv4("upgrade to 110.0.1.2").is_none());
    assert!(private_ipv4("crate 192.168.1 is unrelated").is_none());
    assert!(private_ipv4("loopback 127.0.0.1:8080").is_none());
    assert!(private_ipv4("depth @12,850 tok").is_none());
    assert!(email_address("scores = q@k^T and probs@V").is_none());
    assert!(email_address("npm install @anthropic-ai/sdk").is_none());
    assert!(secret_literal("task-1234567890abcdef is a task id").is_none());
    assert!(host_home_path("workspace /srv/denno-dev5/docs").is_none());
}

// ---------------------------------------------------------------------------
// ドキュメントに載る環境変数・CLI フラグ・HTTP ルートの存在確認
// ---------------------------------------------------------------------------

/// Markdown の 1 行からバッククォートで囲まれた断片を列挙する。
fn backtick_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(open) = rest.find('`') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('`') else { break };
        out.push(after[..close].to_string());
        rest = &after[close + 1..];
    }
    out
}

fn documented_env_names(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for line in text.lines() {
        for token in backtick_tokens(line) {
            let is_env = (token.starts_with("DENNO_") || token.starts_with("VIEW_"))
                && token
                    .bytes()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_');
            if is_env {
                out.insert(token);
            }
        }
    }
    out
}

#[test]
fn documented_env_vars_are_read_by_source() {
    let root = workspace_root();
    let mut documented = BTreeSet::new();
    for rel in [
        "docs/ENV_VARS.md",
        "docs/QUICK_REFERENCE.md",
        "docs/FEATURES.md",
    ] {
        documented.extend(documented_env_names(&read(&root.join(rel))));
    }
    assert!(
        documented.len() > 80,
        "環境変数の抽出数が少なすぎる ({})。書式が変わった可能性",
        documented.len()
    );

    let src = all_crate_src(&root);
    let missing: Vec<&String> = documented.iter().filter(|n| !src.contains(*n)).collect();
    assert!(
        missing.is_empty(),
        "ドキュメントにあるが crates のソースで読まれていない環境変数: {missing:?}"
    );
}

/// `#[arg]` の直後のフィールド名を取り出す (`api_keys: Option<String>` 等)。
fn field_name(s: &str) -> Option<String> {
    let s = s.trim_start();
    let end = s.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))?;
    if end == 0 {
        return None;
    }
    let name = &s[..end];
    if !s[end..].trim_start().starts_with(':') {
        return None;
    }
    Some(name.replace('_', "-"))
}

/// clap が受け付ける long 名の集合を、明示指定とフィールド名の両方から作る。
fn clap_long_names(src: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for key in ["long = \"", "visible_alias = \""] {
        let mut from = 0;
        while let Some(rel) = src[from..].find(key) {
            let start = from + rel + key.len();
            if let Some(end) = src[start..].find('"') {
                out.insert(src[start..start + end].to_string());
            }
            from = start;
        }
    }

    let mut pending = false;
    // 複数行の `#[arg(\n long,\n num_args = 2,\n ...\n )]` を 1 つの属性として読み飛ばす
    // (task 3379 の bench --compare がこの形で、行ごとに読むとフィールド名を見失った)。
    let mut in_attr = false;
    for line in src.lines() {
        let t = line.trim();
        if in_attr {
            if t.ends_with(")]") {
                in_attr = false;
                pending = true;
            }
            continue;
        }
        if t.starts_with("#[arg(") && !t.contains(")]") {
            in_attr = true;
            continue;
        }
        if t.starts_with("#[arg") {
            pending = true;
            // `#[arg(long)] field: Type,` のように同じ行にフィールドがある形。
            if let Some(close) = t.find(']') {
                if let Some(name) = field_name(&t[close + 1..]) {
                    out.insert(name);
                    pending = false;
                }
            }
            continue;
        }
        if pending {
            if t.is_empty() || t.starts_with("//") || t.starts_with("#[") {
                continue;
            }
            if let Some(name) = field_name(t) {
                out.insert(name);
            }
            pending = false;
        }
    }
    out
}

fn documented_cli_flags(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for line in text.lines() {
        for token in backtick_tokens(line) {
            if token.starts_with("--")
                && token.len() > 2
                && token
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            {
                out.insert(token[2..].to_string());
            }
        }
    }
    out
}

#[test]
fn documented_cli_flags_exist_in_clap() {
    let root = workspace_root();
    let mut documented = BTreeSet::new();
    for rel in ["docs/QUICK_REFERENCE.md", "docs/FEATURES.md"] {
        documented.extend(documented_cli_flags(&read(&root.join(rel))));
    }
    assert!(
        documented.len() > 40,
        "CLI フラグの抽出数が少なすぎる ({})。書式が変わった可能性",
        documented.len()
    );

    let available = clap_long_names(&crate_src(&root, "denno-cli"));
    let missing: Vec<&String> = documented
        .iter()
        .filter(|f| !available.contains(*f))
        .collect();
    assert!(
        missing.is_empty(),
        "ドキュメントにあるが clap 定義に無いフラグ: {missing:?}"
    );
}

/// ルート表記を、ソースに現れる登録文字列の候補へ正規化する。
fn route_variants(path: &str) -> Vec<String> {
    let normalized = path.replace("{id}", ":id").replace("{name}", ":name");
    let mut variants = Vec::new();
    if let Some(pos) = normalized.find('*') {
        variants.push(normalized[..pos].to_string());
    } else {
        variants.push(normalized.clone());
    }
    if let Some(pos) = normalized.find(':') {
        variants.push(normalized[..pos].to_string());
    }
    variants
}

/// `## HTTP routes` から次の `## ` 見出しまでのバッククォート付きパス。
fn documented_routes(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        if line.starts_with("## HTTP routes") {
            inside = true;
            continue;
        }
        if inside && line.starts_with("## ") {
            break;
        }
        if inside {
            for token in backtick_tokens(line) {
                if token.starts_with('/') && !token.contains(char::is_whitespace) {
                    out.push(token);
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

#[test]
fn documented_routes_are_registered() {
    let root = workspace_root();
    let text = read(&root.join("docs/QUICK_REFERENCE.md"));
    let routes = documented_routes(&text);
    assert!(
        routes.len() > 30,
        "HTTP ルートの抽出数が少なすぎる ({})。書式が変わった可能性",
        routes.len()
    );

    let mut src = String::new();
    for krate in ["denno-server", "denno-cli", "denno-view"] {
        collect_rs(&root.join("crates").join(krate).join("src"), &mut src);
    }

    let missing: Vec<&String> = routes
        .iter()
        .filter(|route| {
            !route_variants(route)
                .iter()
                .any(|candidate| src.contains(candidate))
        })
        .collect();
    assert!(
        missing.is_empty(),
        "QUICK_REFERENCE にあるがルート登録が無いパス: {missing:?}"
    );
}

#[test]
fn route_normalizer_keeps_wildcards_and_params() {
    assert_eq!(
        route_variants("/v1/models/{id}"),
        vec!["/v1/models/:id".to_string(), "/v1/models/".to_string()]
    );
    assert_eq!(
        route_variants("/vendor/*path"),
        vec!["/vendor/".to_string()]
    );
    assert_eq!(route_variants("/healthz"), vec!["/healthz".to_string()]);
}
