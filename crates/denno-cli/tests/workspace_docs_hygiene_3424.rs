//! task 3424: workspace の README / docs 全体の衛生監査 (リンク切れ / 秘密情報 / 陳腐化ポート)。
//!
//! `README.md` / `README.ja.md` と `docs/**/*.md` (再帰) をテキストとして読み、
//! 次を固定する。モデル / GPU / ネットワークは使わない純粋なテキスト検査。
//!
//! 1. 相対ファイルリンクはすべて実在する (コードフェンス / インラインコード内は除外)。
//! 2. 私設 LAN IP / メールアドレス / `/home/` パスを含まない (127.0.0.1 は許可)。
//! 3. `localhost` / `127.0.0.1` / `0.0.0.0` / `[::1]` の URL ポートは、ソースから
//!    取り出した現行既定ポート (serve / serve-flash / viewer) のいずれか。
//!    例外は GPU ホスト旧本番の実測記録だけで、明示 allowlist の 2 文書に限る。
//! 4. 廃止ポート (`8000` 等) が README / docs 直下に再混入しない。
//! 5. 各サービスの既定ポートが文書に現れる (ソース既定を変えたら文書も直す)。
//!
//! 既定ポートはハードコードせず、`crates/` のソースから読み取る。ソース側で既定を
//! 変えたときに文書が追随していなければテストが落ちる。

use std::fs;
use std::path::{Path, PathBuf};

/// リポジトリ直下 (このテストは `crates/denno-cli/tests/`)。
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

fn read(p: &Path) -> String {
    fs::read_to_string(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// `README.md` / `README.ja.md` + `docs/*.md` (直下のみ)。ポート検査の対象。
fn top_level_docs() -> Vec<PathBuf> {
    let root = repo_root();
    let mut out = vec![root.join("README.md"), root.join("README.ja.md")];
    let mut names: Vec<PathBuf> = fs::read_dir(root.join("docs"))
        .expect("read docs dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("md"))
        .collect();
    names.sort();
    out.extend(names);
    assert!(
        out.len() > 20,
        "expected many top-level docs, got {}",
        out.len()
    );
    out
}

/// `README.md` / `README.ja.md` + `docs/**/*.md` (再帰)。リンクと秘密情報の対象。
fn all_docs() -> Vec<PathBuf> {
    let root = repo_root();
    let mut out = vec![root.join("README.md"), root.join("README.ja.md")];
    let mut stack = vec![root.join("docs")];
    let mut found = Vec::new();
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|s| s.to_str()) == Some("md") {
                found.push(path);
            }
        }
    }
    found.sort();
    out.extend(found);
    assert!(
        out.len() > 100,
        "expected the full docs tree, got {}",
        out.len()
    );
    out
}

/// フェンス付きコードブロックとインラインコードを空白に潰す。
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
fn readme_and_all_docs_relative_links_resolve() {
    let mut broken = Vec::new();
    let mut checked = 0usize;
    for doc in all_docs() {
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
    assert!(
        checked > 200,
        "link scan looks broken: only {checked} links"
    );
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
fn docs_have_no_private_lan_ip_email_or_home_path() {
    let mut bad = Vec::new();
    for doc in all_docs() {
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

/// 行中のループバック URL からポート番号を列挙する。
fn loopback_url_ports(line: &str) -> Vec<u16> {
    const HOSTS: &[&str] = &["localhost:", "127.0.0.1:", "0.0.0.0:", "[::1]:"];
    let mut out = Vec::new();
    for host in HOSTS {
        let mut from = 0;
        while let Some(pos) = line[from..].find(host) {
            let at = from + pos + host.len();
            let digits: String = line[at..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(port) = digits.parse::<u16>() {
                out.push(port);
            }
            from = at;
        }
    }
    out
}

/// ソースから既定ポートを取り出すための小さなヘルパ。
fn number_after(line: &str, needle: &str) -> Option<u16> {
    let start = line.find(needle)? + needle.len();
    let digits: String = line[start..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// `denno serve` の既定ポート (`crates/denno-cli/src/main.rs` の clap 定義)。
fn serve_default_port() -> u16 {
    let text = read(&repo_root().join("crates/denno-cli/src/main.rs"));
    for line in text.lines() {
        if line.contains("port: u16") {
            if let Some(p) = number_after(line, "default_value_t = ") {
                return p;
            }
        }
    }
    panic!("serve default port not found in crates/denno-cli/src/main.rs");
}

/// `denno serve-flash` の既定ポート (`crates/denno-cli/src/config.rs` の SPEC 表)。
fn flash_default_port() -> u16 {
    let text = read(&repo_root().join("crates/denno-cli/src/config.rs"));
    let lines: Vec<&str> = text.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() != "\"port\"," {
            continue;
        }
        for follow in lines.iter().skip(i + 1).take(8) {
            if let Some(start) = follow.find("Some(\"") {
                let rest = &follow[start + 6..];
                if let Some(end) = rest.find('"') {
                    if let Ok(p) = rest[..end].parse::<u16>() {
                        return p;
                    }
                }
            }
        }
    }
    panic!("serve-flash default port not found in crates/denno-cli/src/config.rs");
}

/// `denno-view` の既定ポート (`crates/denno-view/src/main.rs` の `DEFAULT_PORT`)。
fn viewer_default_port() -> u16 {
    let text = read(&repo_root().join("crates/denno-view/src/main.rs"));
    for line in text.lines() {
        if line.contains("const DEFAULT_PORT: u16") {
            if let Some(p) = number_after(line, "=") {
                return p;
            }
        }
    }
    panic!("viewer default port not found in crates/denno-view/src/main.rs");
}

/// GPU ホスト旧本番の serve ポート。現行既定ではないが、実測記録には残っている。
const LEGACY_PORT: u16 = 8095;
/// `LEGACY_PORT` の URL 参照を許可する文書 (実測記録のみ)。
const LEGACY_PORT_DOCS: &[&str] = &["PREFILL_PATH.md", "TASKS.md"];

fn is_legacy_port_doc(doc: &Path) -> bool {
    doc.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|name| LEGACY_PORT_DOCS.contains(&name))
}

#[test]
fn loopback_url_ports_are_current_defaults() {
    let serve = serve_default_port();
    let flash = flash_default_port();
    let viewer = viewer_default_port();
    assert!(
        serve != flash && serve != viewer && flash != viewer,
        "service default ports collide: serve={serve} flash={flash} viewer={viewer}"
    );
    assert!(
        [serve, flash, viewer]
            .iter()
            .all(|&p| (1024..=65535).contains(&p)),
        "service default port outside the non-ephemeral range: {serve}/{flash}/{viewer}"
    );

    let allowed = [serve, flash, viewer];
    let mut checked = 0usize;
    let mut stale = Vec::new();
    for doc in top_level_docs() {
        for (n, line) in read(&doc).lines().enumerate() {
            for port in loopback_url_ports(line) {
                checked += 1;
                // `:0` は OS 任せの一時ポート (テストの bind 先)。
                if port == 0 || allowed.contains(&port) {
                    continue;
                }
                if port == LEGACY_PORT && is_legacy_port_doc(&doc) {
                    continue;
                }
                stale.push(format!("{}:{} -> :{port}", doc.display(), n + 1));
            }
        }
    }
    assert!(
        checked > 100,
        "loopback URL scan looks broken: only {checked} URLs"
    );
    assert!(
        stale.is_empty(),
        "docs point at non-default loopback ports:\n{}",
        stale.join("\n")
    );
}

/// 過去に使われていた、現行コードが既定にしないポート。
const RETIRED_PORTS: &[u16] = &[3000, 5173, 8000, 8081, 8096, 8097, 8099, 8888];

/// `port` が識別子の一部でなく独立した数値として現れるか。
fn has_standalone_number(line: &str, port: u16) -> bool {
    let needle = port.to_string();
    let bytes = line.as_bytes();
    let mut from = 0;
    while let Some(pos) = line[from..].find(&needle) {
        let at = from + pos;
        from = at + needle.len();
        let before_ok = at == 0 || !is_ident(bytes[at - 1]);
        let after = at + needle.len();
        let after_ok = after == bytes.len() || !is_ident(bytes[after]);
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[test]
fn retired_ports_are_absent_from_readme_and_docs() {
    let mut found = Vec::new();
    for doc in top_level_docs() {
        for (n, line) in read(&doc).lines().enumerate() {
            for &port in RETIRED_PORTS {
                if has_standalone_number(line, port) {
                    found.push(format!("{}:{} -> {port}", doc.display(), n + 1));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "retired ports referenced in docs:\n{}",
        found.join("\n")
    );
}

/// 各サービスの既定ポートが、そのサービス名と同じ行に現れるか。
fn documented_default_evidence(service: &str, port: u16) -> usize {
    let mut hits = 0;
    for doc in top_level_docs() {
        for line in read(&doc).lines() {
            let mut line = line.to_string();
            if service == "serve" {
                // `serve-flash` の行を `serve` の根拠に数えない。
                line = line.replace("serve-flash", "");
            }
            if line.contains(service) && has_standalone_number(&line, port) {
                hits += 1;
            }
        }
    }
    hits
}

#[test]
fn each_service_default_port_is_documented() {
    let cases = [
        ("serve", serve_default_port()),
        ("serve-flash", flash_default_port()),
        ("denno-view", viewer_default_port()),
    ];
    let mut missing = Vec::new();
    for (service, port) in cases {
        let hits = documented_default_evidence(service, port);
        if hits == 0 {
            missing.push(format!("{service} -> {port}"));
        }
    }
    assert!(
        missing.is_empty(),
        "docs never state the current default port for: {missing:?}"
    );
}
