//! task 1814: denno-view の静的アセット整合性、ES モジュール解決、HTML/JS と
//! `src/main.rs` のルート契約を CPU だけで検証する。
//!
//! `security_assets_1664.rs` が「埋め込み本文に外部 URL が無いこと」と
//! 「配信ヘッダ / traversal」を見るのに対し、ここでは:
//! - ディスク上の `.html` / `.mjs` / vendor `.js` が実在し、UTF-8・非空で、
//!   禁止参照 (外部 CDN / LAN IP / ホスト固有パス) を含まないこと。
//! - `import` 指定子が実ファイルへ解決し、名前付き import が対象モジュールの
//!   `export` に実在すること。
//! - 各ページが読み込むモジュール、`fetch` 先、共有定数が `main.rs` の
//!   ルート表・ワイヤ形式と一致すること。
//! - ページ内スクリプトが参照する DOM id が同じ HTML に定義されていること。
//!
//! サーバー起動・ネットワーク・GPU は使わない。すべて静的走査で完結する。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// ルート表と共有定数の正は `main.rs`。コンパイル時に読み、文字列として走査する。
const MAIN_RS: &str = include_str!("../src/main.rs");

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn rel(path: &Path) -> String {
    path.strip_prefix(src_dir())
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| path.display().to_string())
}

/// `dir` 以下の `ext` 拡張子ファイルを再帰的に集める (結果は安定順)。
fn collect_assets(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|entry| entry.expect("read_dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_assets(&path, ext, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}

/// 非空かつ valid UTF-8 のアセットだけを読む (違反は panic)。
fn read_asset(path: &Path) -> String {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(!bytes.is_empty(), "{} is empty", path.display());
    String::from_utf8(bytes)
        .unwrap_or_else(|e| panic!("{} is not valid UTF-8: {e}", path.display()))
}

/// 数字とドットだけで構成されたトークンから LAN / ループバック IPv4 を探す。
/// リテラル IP をテスト側に書かないよう、オクテット比較で判定する。
fn contains_lan_ip(text: &str) -> Option<String> {
    for token in text.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 4 {
            continue;
        }
        let mut octets = [0u8; 4];
        let mut ok = true;
        for (i, part) in parts.iter().enumerate() {
            match part.parse::<u8>() {
                Ok(v) => octets[i] = v,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let is_lan = octets[0] == 10
            || (octets[0] == 192 && octets[1] == 168)
            || (octets[0] == 172 && (16..=31).contains(&octets[1]))
            || (octets[0] == 127 && octets[1] == 0 && octets[2] == 0 && octets[3] == 1);
        if is_lan {
            return Some(token.to_string());
        }
    }
    None
}

fn skip_ws(src: &str, mut i: usize) -> usize {
    while i < src.len() {
        let b = src.as_bytes()[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else {
            break;
        }
    }
    i
}

/// `i` 位置の引用符付きリテラルを読む。返り値は (中身, 次の位置)。
fn parse_quoted(src: &str, i: usize) -> Option<(String, usize)> {
    let b = *src.as_bytes().get(i)?;
    if b != b'\'' && b != b'"' && b != b'`' {
        return None;
    }
    let quote = b as char;
    let rest = &src[i + 1..];
    let end = rest.find(quote)?;
    Some((rest[..end].to_string(), i + 1 + end + 1))
}

#[derive(Debug)]
struct Import {
    symbols: Vec<String>,
    spec: String,
}

/// 行頭の `import` 文だけを対象にする (コメント中の "import" を拾わない)。
/// 複数行の `import { ... } from '...'` は開始行からまとめて読む。
fn parse_imports(src: &str) -> Vec<Import> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for line in src.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let lead = line.len() - trimmed.len();
        if let Some(rest) = trimmed.strip_prefix("import") {
            let boundary_ok = rest.is_empty()
                || rest.chars().next().map_or(true, |c| {
                    c.is_whitespace() || c == '(' || c == '*' || c == '{'
                });
            if boundary_ok {
                parse_import_at(src, offset + lead, &mut out);
            }
        }
        offset += line.len();
    }
    parse_dynamic_imports(src, &mut out);
    out
}

/// `import('...')` をソース全体から拾う。行コメント内の言及は除外する。
fn parse_dynamic_imports(src: &str, out: &mut Vec<Import>) {
    let mut i = 0usize;
    while let Some(pos) = src[i..].find("import(") {
        let start = i + pos;
        i = start + "import(".len();
        let before = src[..start].chars().next_back();
        let boundary_ok = before.map_or(true, |c| !(c.is_alphanumeric() || c == '_' || c == '$'));
        if !boundary_ok {
            continue;
        }
        let line_start = src[..start].rfind('\n').map(|x| x + 1).unwrap_or(0);
        if src[line_start..start].trim_start().starts_with("//") {
            continue;
        }
        let arg = skip_ws(src, i);
        if let Some((spec, _)) = parse_quoted(src, arg) {
            if !out
                .iter()
                .any(|imp| imp.spec == spec && imp.symbols.is_empty())
            {
                out.push(Import {
                    symbols: Vec::new(),
                    spec,
                });
            }
        }
    }
}

fn parse_import_at(src: &str, start: usize, out: &mut Vec<Import>) {
    let mut j = skip_ws(src, start + "import".len());
    if src[j..].starts_with('(') {
        // 動的 import は行頭以外でも現れるため、後段の全体走査に任せる。
        return;
    }

    let mut symbols = Vec::new();
    if src[j..].starts_with('*') {
        // `import * as NAME from '...'` — 名前付きシンボルは無い。
        match src[j..].find("from") {
            Some(fp) => j += fp + "from".len(),
            None => return,
        }
    } else if src[j..].starts_with('{') {
        let Some(close_rel) = src[j..].find('}') else {
            return;
        };
        let close = j + close_rel;
        symbols = parse_symbols(&src[j + 1..close]);
        j = close + 1;
        match src[j..].find("from") {
            Some(fp) => j += fp + "from".len(),
            None => return,
        }
    } else {
        // 既定 import (`import NAME from` / `import NAME, { ... } from`)。
        let ident_end = src[j..]
            .find(|c: char| c.is_whitespace() || c == ',')
            .map(|x| j + x)
            .unwrap_or(src.len());
        j = skip_ws(src, ident_end);
        if src[j..].starts_with(',') {
            j = skip_ws(src, j + 1);
            if src[j..].starts_with('{') {
                let Some(close_rel) = src[j..].find('}') else {
                    return;
                };
                let close = j + close_rel;
                symbols = parse_symbols(&src[j + 1..close]);
                j = close + 1;
            }
        }
        match src[j..].find("from") {
            Some(fp) => j += fp + "from".len(),
            None => return,
        }
    }

    j = skip_ws(src, j);
    if let Some((spec, _)) = parse_quoted(src, j) {
        out.push(Import { symbols, spec });
    }
}

/// `{ a, b as c, // comment\n d }` から元の export 名を取る。
fn parse_symbols(inner: &str) -> Vec<String> {
    inner
        .split(',')
        .filter_map(|raw| {
            let item = match raw.find("//") {
                Some(i) => &raw[..i],
                None => raw,
            }
            .trim();
            if item.is_empty() {
                return None;
            }
            let name = item.split_whitespace().next().unwrap_or("");
            if name.is_empty() || name == "as" {
                None
            } else {
                Some(name.to_string())
            }
        })
        .collect()
}

/// `export const/let/var/function/class/async function NAME` と
/// 単一行の `export { A, B as C }` から公開名を集める。
fn export_symbols(src: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for line in src.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("export ") else {
            continue;
        };
        for kw in [
            "const ",
            "let ",
            "var ",
            "function ",
            "class ",
            "async function ",
        ] {
            if let Some(r) = rest.strip_prefix(kw) {
                let name: String = r
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '$')
                    .collect();
                if !name.is_empty() {
                    set.insert(name);
                }
                break;
            }
        }
        if rest.starts_with('{') {
            let inner = rest[1..].split('}').next().unwrap_or("");
            for item in inner.split(',') {
                let item = item.trim();
                if !item.is_empty() {
                    if let Some(name) = item.split_whitespace().last() {
                        set.insert(name.to_string());
                    }
                }
            }
        }
    }
    set
}

/// `./x` / `../x` は実ファイル基準、`/x` は `src/` 基準、`three` と
/// `three/addons/` は importmap の対応先に解決する。
fn resolve_spec(importer: &Path, spec: &str) -> Option<PathBuf> {
    if spec.starts_with("./") || spec.starts_with("../") {
        let base = importer.parent()?;
        Some(base.join(spec))
    } else if let Some(rest) = spec.strip_prefix('/') {
        Some(src_dir().join(rest))
    } else if spec == "three" {
        Some(src_dir().join("vendor/three.module.js"))
    } else if let Some(rest) = spec.strip_prefix("three/addons/") {
        Some(src_dir().join("vendor/addons").join(rest))
    } else {
        None
    }
}

fn has_import_spec(src: &str, spec: &str) -> bool {
    parse_imports(src).iter().any(|imp| imp.spec == spec)
}

/// `.route("...", ...)` のパスを列挙する。
fn route_paths(main_rs: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = main_rs;
    while let Some(pos) = rest.find(".route(\"") {
        let after = &rest[pos + ".route(\"".len()..];
        match after.find('"') {
            Some(end) => {
                out.push(after[..end].to_string());
                rest = &after[end + 1..];
            }
            None => break,
        }
    }
    out
}

/// `/*path` ワイルドカードを含めてリクエストパスがルートに一致するか。
fn route_matches(routes: &[String], path: &str) -> bool {
    routes.iter().any(|route| {
        if let Some(prefix) = route.strip_suffix("/*path") {
            path == prefix || path.starts_with(&format!("{prefix}/"))
        } else {
            route == path
        }
    })
}

/// `fetch('...')` の文字列リテラル第 1 引数だけを集める。
fn fetch_literals(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(pos) = src[i..].find("fetch(") {
        let start = i + pos;
        i = start + "fetch(".len();
        let arg = skip_ws(src, i);
        if let Some((spec, _)) = parse_quoted(src, arg) {
            out.push(spec);
        }
    }
    out
}

/// `$('id')` / `getElementById('id')` の直値参照を集める (連結は対象外)。
fn dom_refs(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(pos) = src[i..].find("$(") {
        let start = i + pos;
        i = start + 2;
        let arg = skip_ws(src, i);
        if let Some((value, end)) = parse_quoted(src, arg) {
            if src[skip_ws(src, end)..].starts_with(')') {
                out.push(value);
            }
        }
    }
    i = 0;
    while let Some(pos) = src[i..].find("getElementById(") {
        let start = i + pos;
        i = start + "getElementById(".len();
        let arg = skip_ws(src, i);
        if let Some((value, end)) = parse_quoted(src, arg) {
            if src[skip_ws(src, end)..].starts_with(')') {
                out.push(value);
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// `id="..."` / `id='...'` の定義を集める。
fn id_defs(src: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let mut i = 0usize;
    while let Some(pos) = src[i..].find("id=") {
        let start = i + pos;
        i = start + "id=".len();
        let value_at = skip_ws(src, i);
        if let Some((value, _)) = parse_quoted(src, value_at) {
            set.insert(value);
        }
    }
    set
}

/// `NAME` の最初の出現より後にある `=` の右側の整数を読む。
fn parse_number_after(src: &str, name: &str) -> u64 {
    let pos = src
        .find(name)
        .unwrap_or_else(|| panic!("{name} not found in source"));
    let eq = src[pos..]
        .find('=')
        .unwrap_or_else(|| panic!("{name} has no '=' after it"));
    let rest = &src[pos + eq + 1..];
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("{name} has no integer after '='"))
}

/// `export const NAME = '...'` の文字列値を読む。
fn js_string_const(src: &str, name: &str) -> String {
    let pos = src
        .find(name)
        .unwrap_or_else(|| panic!("{name} not found in source"));
    let eq = src[pos..]
        .find('=')
        .unwrap_or_else(|| panic!("{name} has no '=' after it"));
    let value_at = skip_ws(src, pos + eq + 1);
    parse_quoted(src, value_at)
        .unwrap_or_else(|| panic!("{name} has no string literal after '='"))
        .0
}

#[test]
fn static_assets_exist_are_utf8_nonempty_and_free_of_forbidden_refs() {
    let src = src_dir();
    let mut html = Vec::new();
    let mut mjs = Vec::new();
    let mut vendor_js = Vec::new();
    collect_assets(&src, "html", &mut html);
    collect_assets(&src, "mjs", &mut mjs);
    collect_assets(&src.join("vendor"), "js", &mut vendor_js);

    assert!(html.len() >= 4, "HTML assets too few: {}", html.len());
    assert!(mjs.len() >= 9, "MJS assets too few: {}", mjs.len());
    assert!(
        vendor_js.len() >= 12,
        "vendor JS assets too few: {}",
        vendor_js.len()
    );

    // ホスト固有パスはリテラルを書かずに組み立てる (テスト自身に混ぜない)。
    let forbidden = ["cdn.", "unpkg.com", "jsdelivr.net", concat!("/", "home")];
    let mut scanned = 0usize;
    for path in html.iter().chain(mjs.iter()).chain(vendor_js.iter()) {
        let text = read_asset(path);
        scanned += text.len();
        let lower = text.to_ascii_lowercase();
        for needle in forbidden {
            assert!(
                !lower.contains(needle),
                "{} contains forbidden reference {needle:?}",
                rel(path)
            );
        }
        if let Some(ip) = contains_lan_ip(&text) {
            panic!("{} contains LAN/loopback IP {ip}", rel(path));
        }
    }
    assert!(
        scanned > 500_000,
        "scanned too few bytes: {scanned} (asset walk may be broken)"
    );

    for required in [
        "chat.html",
        "index2d.html",
        "index3d.html",
        "chat.mjs",
        "view2d.mjs",
        "keys3d.mjs",
        "reconnect.mjs",
        "frames.mjs",
        "vendor/three.module.js",
        "vendor/addons/controls/OrbitControls.js",
    ] {
        let path = src.join(required);
        assert!(path.is_file(), "required asset missing: {required}");
        read_asset(&path);
    }
}

#[test]
fn module_imports_resolve_and_named_symbols_are_exported() {
    let src = src_dir();
    let mut modules = Vec::new();
    let mut html = Vec::new();
    let mut vendor = Vec::new();
    collect_assets(&src, "mjs", &mut modules);
    collect_assets(&src, "html", &mut html);
    collect_assets(&src.join("vendor"), "js", &mut vendor);
    modules.extend(html);
    modules.extend(vendor);
    modules.sort();

    // bare specifier の対応は index3d.html の importmap が正。
    let importmap = read_asset(&src.join("index3d.html"));
    assert!(
        importmap.contains("\"three\": \"/vendor/three.module.js\""),
        "index3d.html importmap lost the three.js mapping"
    );
    assert!(
        importmap.contains("\"three/addons/\": \"/vendor/addons/\""),
        "index3d.html importmap lost the addons mapping"
    );

    let mut imports = 0usize;
    let mut symbols = 0usize;
    for file in &modules {
        let text = read_asset(file);
        for imp in parse_imports(&text) {
            imports += 1;
            let target = resolve_spec(file, &imp.spec).unwrap_or_else(|| {
                panic!("{}: unsupported import specifier {:?}", rel(file), imp.spec)
            });
            assert!(
                target.is_file(),
                "{}: import {:?} resolves to missing file {}",
                rel(file),
                imp.spec,
                target.display()
            );
            let target_text = read_asset(&target);
            let exports = export_symbols(&target_text);
            for symbol in &imp.symbols {
                symbols += 1;
                assert!(
                    exports.contains(symbol),
                    "{}: imports {symbol:?} from {:?} but that module does not export it",
                    rel(file),
                    imp.spec
                );
            }
        }
    }

    assert!(imports >= 35, "too few imports scanned: {imports}");
    assert!(
        symbols >= 250,
        "too few named import symbols scanned: {symbols}"
    );
}

#[test]
fn router_exposes_every_served_module_and_page_contract() {
    let src = src_dir();
    let routes = route_paths(MAIN_RS);
    assert!(
        routes.len() >= 20,
        "router routes too few: {}",
        routes.len()
    );

    for route in [
        "/",
        "/2d",
        "/3d",
        "/chat",
        "/status",
        "/healthz",
        "/ws",
        "/vendor/*path",
        "/api/*path",
        "/replay",
        "/capture.bin",
        "/tokenizer.json",
        "/code/src",
        "/v1/limits",
    ] {
        assert!(
            routes.iter().any(|r| r == route),
            "router is missing contract route {route}"
        );
    }

    for (file, route) in [
        ("index.html", "/"),
        ("index2d.html", "/2d"),
        ("index3d.html", "/3d"),
        ("chat.html", "/chat"),
    ] {
        assert!(src.join(file).is_file(), "page asset missing: {file}");
        assert!(
            routes.iter().any(|r| r == route),
            "{file} has no route {route}"
        );
    }

    // src 直下の全 .mjs は同名ルートで配信される。
    let mut mjs = Vec::new();
    collect_assets(&src, "mjs", &mut mjs);
    for path in &mjs {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_else(|| panic!("bad module name: {}", path.display()));
        let route = format!("/{name}");
        assert!(
            routes.iter().any(|r| r == &route),
            "{} is not served at {route}",
            rel(path)
        );
    }

    // ページ → 共有モジュールの import 契約。
    let chat = read_asset(&src.join("chat.html"));
    assert!(
        has_import_spec(&chat, "./chat.mjs"),
        "chat.html must import ./chat.mjs"
    );
    let two = read_asset(&src.join("index2d.html"));
    for spec in ["/frames.mjs", "/view2d.mjs", "/reconnect.mjs"] {
        assert!(
            has_import_spec(&two, spec),
            "index2d.html must import {spec}"
        );
    }
    let three = read_asset(&src.join("index3d.html"));
    for spec in ["/frames.mjs", "/keys3d.mjs", "/reconnect.mjs"] {
        assert!(
            has_import_spec(&three, spec),
            "index3d.html must import {spec}"
        );
    }
    let dash = read_asset(&src.join("index.html"));
    for spec in ["/dash.mjs", "/reconnect.mjs"] {
        assert!(
            has_import_spec(&dash, spec),
            "index.html must import {spec}"
        );
    }
}

#[test]
fn js_endpoints_and_shared_constants_match_server_contract() {
    let src = src_dir();
    let routes = route_paths(MAIN_RS);

    let mut endpoints = 0usize;
    for page in ["chat.html", "index2d.html", "index3d.html", "index.html"] {
        let text = read_asset(&src.join(page));
        for endpoint in fetch_literals(&text) {
            endpoints += 1;
            let path = endpoint.split('?').next().unwrap_or(endpoint.as_str());
            if path == "/api" || path.starts_with("/api/") {
                // /api/* は上流プロキシ (main.rs の /api/*path) が受ける。
                assert!(
                    route_matches(&routes, "/api/probe"),
                    "router lost the /api/* proxy route used by {page}"
                );
                continue;
            }
            assert!(
                route_matches(&routes, path),
                "{page} fetches {endpoint:?} but no router route matches {path}"
            );
        }
        if text.contains("new WebSocket") {
            assert!(text.contains("/ws"), "{page} lost the /ws WebSocket path");
        }
    }
    assert!(
        endpoints >= 10,
        "too few fetch endpoints scanned: {endpoints}"
    );
    assert!(
        route_matches(&routes, "/ws"),
        "router lost the /ws WebSocket route"
    );

    // /status の stale 判定は Rust と reconnect.mjs で同じ閾値。
    let stale_main = parse_number_after(MAIN_RS, "STALE_AFTER_MS");
    let reconnect = read_asset(&src.join("reconnect.mjs"));
    let stale_js = parse_number_after(&reconnect, "STALE_AFTER_MS");
    assert_eq!(stale_main, 5000, "unexpected server stale threshold");
    assert_eq!(
        stale_main, stale_js,
        "server and reconnect.mjs disagree on STALE_AFTER_MS"
    );

    let schema = parse_number_after(MAIN_RS, "STATUS_SCHEMA");
    assert_eq!(schema, 1, "unexpected /status schema version");
    for key in ["last_frame_age_ms", "stale_after_ms", "upstream"] {
        assert!(MAIN_RS.contains(key), "/status body lost field {key:?}");
    }
    for key in ["last_frame_age_ms", "upstream", "stale"] {
        assert!(
            reconnect.contains(key),
            "reconnect.mjs no longer reads /status field {key:?}"
        );
    }

    // frames.mjs は denno-telemetry の v1 ワイヤ形式の写し。
    let frames = read_asset(&src.join("frames.mjs"));
    assert_eq!(
        js_string_const(&frames, "MAGIC"),
        String::from_utf8_lossy(&denno_telemetry::MAGIC),
        "frames.mjs MAGIC diverged from denno-telemetry"
    );
    assert_eq!(
        parse_number_after(&frames, "VERSION"),
        u64::from(denno_telemetry::VERSION),
        "frames.mjs VERSION diverged from denno-telemetry"
    );

    // chat.mjs の共有 URL 定数はルート表と一致する。
    let chat = read_asset(&src.join("chat.mjs"));
    let chat_url = js_string_const(&chat, "CHAT_URL");
    assert_eq!(chat_url, "/chat");
    assert!(
        route_matches(&routes, &chat_url),
        "chat.mjs CHAT_URL {chat_url:?} has no route"
    );
    let split_url = js_string_const(&chat, "SPLIT_2D_URL");
    let split_path = split_url.split('?').next().unwrap_or(split_url.as_str());
    assert!(
        route_matches(&routes, split_path),
        "chat.mjs SPLIT_2D_URL {split_url:?} has no route"
    );
}

#[test]
fn html_element_ids_referenced_by_page_scripts_are_defined() {
    let src = src_dir();
    for page in ["chat.html", "index2d.html", "index3d.html"] {
        let text = read_asset(&src.join(page));
        let refs = dom_refs(&text);
        let defs = id_defs(&text);
        assert!(
            refs.len() >= 10,
            "{page}: too few element refs ({}); id scan may be broken",
            refs.len()
        );
        for id in &refs {
            assert!(
                defs.contains(id),
                "{page} references #{id} but no element defines id=\"{id}\""
            );
        }
    }
}
