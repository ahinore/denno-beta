//! task 2251: denno-view の埋め込み HTML / ES モジュールの契約監査。
//!
//! 見ているもの (既存の node テストとは独立に、Rust 側から静的に検証する):
//!   1. HTML の `<script type="module">` / classic script の `import` 指定子が
//!      実在するアセット (`src/*.mjs`, `/vendor/...`) に解決すること
//!   2. importmap の全エントリが実在するアセットに解決すること
//!   3. 名前付き import (`import { a, b as c }`) の各シンボルが、解決先モジュールの
//!      `export` に実在すること (rename / 削除でブラウザ側だけが壊れる事故の検出)
//!   4. `.mjs` 同士の相対 import も同じ規則で解決・照合すること
//!   5. 裸の指定子 (importmap 未登録) や外部 URL の import が無いこと
//!   6. CSP 前提の衛生: 外部 `<script src>` 無し、インラインイベントハンドラ
//!      (`onclick=` 等) 無し、`javascript:` URL 無し。CSP 文字列が `unsafe-eval` を
//!      許さず `default-src 'self'` を持つこと
//!   7. 全ページがエラー境界 (`#err` + `error` / `unhandledrejection` ハンドラ、
//!      `textContent` での表示) を持つこと
//!
//! DOM には触らない。`cargo test -p denno-view` で走る。

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const SRC_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
const HTML_FILES: &[&str] = &["index.html", "index2d.html", "index3d.html", "chat.html"];

fn src_path(name: &str) -> PathBuf {
    Path::new(SRC_DIR).join(name)
}

fn read_src(name: &str) -> String {
    std::fs::read_to_string(src_path(name)).unwrap_or_else(|e| panic!("read {name} に失敗: {e}"))
}

// ---------------------------------------------------------------------------
// JS の字句スキャン補助
// ---------------------------------------------------------------------------

/// コメントと文字列リテラルの中を `false` にしたマスク。キーワード検出を
/// 文字列やコメントの中身に誤爆させないために使う。
fn code_mask(src: &str) -> Vec<bool> {
    #[derive(Clone, Copy, PartialEq)]
    enum St {
        Code,
        Line,
        Block,
        Single,
        Double,
        Template,
        Regex,
    }
    let chars: Vec<char> = src.chars().collect();
    let mut mask = vec![false; chars.len()];
    let mut st = St::Code;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        match st {
            St::Code => {
                if c == '/' && next == Some('/') {
                    st = St::Line;
                    i += 2;
                } else if c == '/' && next == Some('*') {
                    st = St::Block;
                    i += 2;
                } else if c == '/' && regex_may_start(&chars, &mask, i) {
                    st = St::Regex;
                    i += 1;
                } else if c == '\'' {
                    st = St::Single;
                    i += 1;
                } else if c == '"' {
                    st = St::Double;
                    i += 1;
                } else if c == '`' {
                    st = St::Template;
                    i += 1;
                } else {
                    mask[i] = true;
                    i += 1;
                }
            }
            St::Line => {
                if c == '\n' {
                    mask[i] = true;
                    st = St::Code;
                }
                i += 1;
            }
            St::Block => {
                if c == '*' && next == Some('/') {
                    st = St::Code;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            St::Single | St::Double | St::Template => {
                if c == '\\' {
                    i += 2;
                    continue;
                }
                let closes = match st {
                    St::Single => c == '\'',
                    St::Double => c == '"',
                    _ => c == '`',
                };
                if closes {
                    st = St::Code;
                }
                i += 1;
            }
            St::Regex => {
                if c == '\\' {
                    i += 2;
                    continue;
                }
                if c == '[' {
                    // 文字クラス内の '/' は終端ではない。
                    i += 1;
                    while i < chars.len() && chars[i] != ']' {
                        if chars[i] == '\\' {
                            i += 1;
                        }
                        i += 1;
                    }
                    i += 1;
                    continue;
                }
                if c == '/' {
                    st = St::Code;
                }
                i += 1;
            }
        }
    }
    mask
}

/// `/` が正規表現リテラルの開始か (除算ではないか) のヒューリスティック。
fn regex_may_start(chars: &[char], mask: &[bool], i: usize) -> bool {
    let mut k = i;
    while k > 0 {
        k -= 1;
        if mask[k] && !chars[k].is_whitespace() {
            break;
        }
        if k == 0 {
            return true;
        }
    }
    let prev = chars[k];
    if "([{,;=:!&|?+-*%^~<>".contains(prev) {
        return true;
    }
    // `return /re/` のようなキーワード直後。
    let mut start = k;
    while start > 0 && is_ident_char(chars[start - 1]) {
        start -= 1;
    }
    let word: String = chars[start..=k].iter().collect();
    matches!(
        word.as_str(),
        "return" | "typeof" | "case" | "in" | "of" | "delete" | "void" | "new" | "instanceof"
    )
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '$'
}

/// `chars[i..]` が単語 `word` で始まり、前後が識別子文字でないか。
fn word_at(chars: &[char], mask: &[bool], i: usize, word: &str) -> bool {
    let w: Vec<char> = word.chars().collect();
    if i + w.len() > chars.len() {
        return false;
    }
    if !mask[i] {
        return false;
    }
    if chars[i..i + w.len()] != w[..] {
        return false;
    }
    if i > 0 && is_ident_char(chars[i - 1]) {
        return false;
    }
    let after = chars.get(i + w.len()).copied();
    !after.map_or(false, is_ident_char)
}

fn skip_ws(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
    }
    i
}

/// 位置 `i` から識別子を読む。識別子でなければ None。
fn ident_at(chars: &[char], i: usize) -> Option<(String, usize)> {
    let c = *chars.get(i)?;
    if !(c.is_alphabetic() || c == '_' || c == '$') {
        return None;
    }
    let mut j = i;
    while j < chars.len() && is_ident_char(chars[j]) {
        j += 1;
    }
    Some((chars[i..j].iter().collect(), j))
}

/// 位置 `i` の引用符から文字列を読み、`(中身, 次の位置)` を返す。
fn quoted_at(chars: &[char], i: usize) -> Option<(String, usize)> {
    let q = *chars.get(i)?;
    if q != '"' && q != '\'' {
        return None;
    }
    let mut j = i + 1;
    let mut out = String::new();
    while j < chars.len() {
        let c = chars[j];
        if c == '\\' {
            if let Some(n) = chars.get(j + 1) {
                out.push(*n);
            }
            j += 2;
            continue;
        }
        if c == q {
            return Some((out, j + 1));
        }
        out.push(c);
        j += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// import / export の抽出
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Import {
    spec: String,
    /// `import { a, b as c }` の a / b (エクスポート名。ローカル別名ではない)。
    named: Vec<String>,
    has_default: bool,
    namespace: bool,
}

fn parse_imports(src: &str) -> Vec<Import> {
    let chars: Vec<char> = src.chars().collect();
    let mask = code_mask(src);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if !word_at(&chars, &mask, i, "import") {
            i += 1;
            continue;
        }
        let mut j = skip_ws(&chars, i + "import".len());
        // 動的 import(...) / 副作用 import 'x'
        if chars.get(j) == Some(&'(') {
            let k = skip_ws(&chars, j + 1);
            if let Some((spec, next)) = quoted_at(&chars, k) {
                out.push(Import {
                    spec,
                    named: Vec::new(),
                    has_default: false,
                    namespace: false,
                });
                i = next;
                continue;
            }
            i = j + 1;
            continue;
        }
        if let Some((spec, next)) = quoted_at(&chars, j) {
            out.push(Import {
                spec,
                named: Vec::new(),
                has_default: false,
                namespace: false,
            });
            i = next;
            continue;
        }

        // `... from 'spec'` の clause を読む。
        let clause_start = j;
        let mut depth = 0i32;
        let mut from_pos = None;
        while j < chars.len() {
            let c = chars[j];
            if c == '{' {
                depth += 1;
            } else if c == '}' {
                depth -= 1;
            } else if depth == 0 && word_at(&chars, &mask, j, "from") {
                from_pos = Some(j);
                break;
            }
            j += 1;
        }
        let Some(from_pos) = from_pos else {
            i += 1;
            continue;
        };
        let clause: String = chars[clause_start..from_pos].iter().collect();
        let spec_start = skip_ws(&chars, from_pos + "from".len());
        let Some((spec, next)) = quoted_at(&chars, spec_start) else {
            i = from_pos + 1;
            continue;
        };
        let (named, has_default, namespace) = parse_clause(&clause);
        out.push(Import {
            spec,
            named,
            has_default,
            namespace,
        });
        i = next;
    }
    out
}

/// コメントだけを取り除く (文字列は保つ)。import clause の整形用。
fn strip_comments(src: &str) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// import clause (`{ a, b as c }`, `* as ns`, `Default, { ... }`) を分解する。
fn parse_clause(clause: &str) -> (Vec<String>, bool, bool) {
    let clause = strip_comments(clause);
    let clause = clause.as_str();
    let mut named = Vec::new();
    let mut has_default = false;
    let mut namespace = false;
    let mut rest = clause.trim();
    if rest.starts_with('{') {
        let end = rest.rfind('}').unwrap_or(rest.len());
        collect_named(&rest[1..end], &mut named);
        return (named, has_default, namespace);
    }
    if rest.starts_with('*') {
        namespace = true;
        return (named, has_default, namespace);
    }
    if let Some(comma) = rest.find(',') {
        let head = rest[..comma].trim();
        if !head.is_empty() {
            has_default = true;
        }
        rest = rest[comma + 1..].trim();
        if rest.starts_with('{') {
            let end = rest.rfind('}').unwrap_or(rest.len());
            collect_named(&rest[1..end], &mut named);
        }
    } else if !rest.is_empty() {
        has_default = true;
    }
    (named, has_default, namespace)
}

fn collect_named(body: &str, out: &mut Vec<String>) {
    for item in body.split(',') {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        // `a as b` は a がエクスポート名。`type X` は型 import なので対象外。
        if item.starts_with("type ") {
            continue;
        }
        let name = match item.find(" as ") {
            Some(pos) => item[..pos].trim(),
            None => item,
        };
        if !name.is_empty() {
            out.push(name.to_string());
        }
    }
}

/// モジュールの export 名を集める (関数 / クラス / const / 名前付きリスト / default)。
fn parse_exports(src: &str) -> BTreeSet<String> {
    let chars: Vec<char> = src.chars().collect();
    let mask = code_mask(src);
    let mut out = BTreeSet::new();
    let mut i = 0usize;
    while i < chars.len() {
        if !word_at(&chars, &mask, i, "export") {
            i += 1;
            continue;
        }
        let mut j = skip_ws(&chars, i + "export".len());
        if word_at(&chars, &mask, j, "default") {
            out.insert("default".to_string());
            i = j + "default".len();
            continue;
        }
        if word_at(&chars, &mask, j, "async") {
            j = skip_ws(&chars, j + "async".len());
        }
        let mut declared = false;
        for kw in ["function", "class", "const", "let", "var"] {
            if word_at(&chars, &mask, j, kw) {
                let k = skip_ws(&chars, j + kw.len());
                if let Some((name, next)) = ident_at(&chars, k) {
                    out.insert(name);
                    j = next;
                }
                declared = true;
                break;
            }
        }
        if declared {
            i = j;
            continue;
        }
        if chars.get(j) == Some(&'{') {
            // export { a, b as c };
            let mut k = j + 1;
            while k < chars.len() && chars[k] != '}' {
                k += 1;
            }
            let body: String = chars[j + 1..k.min(chars.len())].iter().collect();
            for item in body.split(',') {
                let item = item.trim();
                if item.is_empty() {
                    continue;
                }
                let exported = match item.find(" as ") {
                    Some(pos) => item[pos + 4..].trim(),
                    None => item,
                };
                if !exported.is_empty() {
                    out.insert(exported.to_string());
                }
            }
            i = k + 1;
            continue;
        }
        i = j.max(i + 1);
    }
    out
}

// ---------------------------------------------------------------------------
// HTML の script / tag 抽出
// ---------------------------------------------------------------------------

struct ScriptTag {
    attrs: String,
    body: String,
}

fn script_tags(html: &str) -> Vec<ScriptTag> {
    let lower = html.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(pos) = lower[cursor..].find("<script") {
        let start = cursor + pos;
        let after = html[start + "<script".len()..].chars().next();
        if !after.map_or(true, |c| c.is_whitespace() || c == '>') {
            cursor = start + "<script".len();
            continue;
        }
        let Some(tag_end) = html[start..].find('>') else {
            break;
        };
        let tag_end = start + tag_end;
        let attrs = html[start + "<script".len()..tag_end].to_string();
        let body_start = tag_end + 1;
        match lower[body_start..].find("</script") {
            Some(end) => {
                out.push(ScriptTag {
                    attrs,
                    body: html[body_start..body_start + end].to_string(),
                });
                cursor = body_start + end + "</script".len();
            }
            None => {
                out.push(ScriptTag {
                    attrs,
                    body: html[body_start..].to_string(),
                });
                break;
            }
        }
    }
    out
}

/// `<script>` / `<style>` の中身を空白に置き換える (タグだけ残す)。
fn strip_element_bodies(html: &str, tag: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}");
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0usize;
    while let Some(pos) = lower[cursor..].find(&open) {
        let start = cursor + pos;
        out.push_str(&html[cursor..start]);
        let Some(tag_end) = html[start..].find('>') else {
            out.push_str(&html[start..]);
            return out;
        };
        let tag_end = start + tag_end;
        out.push_str(&html[start..=tag_end]);
        match lower[tag_end..].find(&close) {
            Some(rel) => {
                let body_end = tag_end + rel;
                out.push_str(&html[tag_end + 1..body_end].replace(|c: char| c != '\n', " "));
                cursor = body_end;
            }
            None => return out,
        }
    }
    out.push_str(&html[cursor..]);
    out
}

/// `<...>` タグの中身 (属性部分) を列挙する。
fn tag_attrs(html: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(pos) = html[cursor..].find('<') {
        let start = cursor + pos;
        let Some(end_rel) = html[start..].find('>') else {
            break;
        };
        let end = start + end_rel;
        out.push(&html[start + 1..end]);
        cursor = end + 1;
    }
    out
}

// ---------------------------------------------------------------------------
// 解決
// ---------------------------------------------------------------------------

fn importmap_from(html: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for tag in script_tags(html) {
        if !tag.attrs.to_ascii_lowercase().contains("importmap") {
            continue;
        }
        let parsed: serde_json::Value =
            serde_json::from_str(&tag.body).expect("importmap が JSON として不正");
        let imports = parsed
            .get("imports")
            .and_then(|v| v.as_object())
            .expect("importmap に imports が無い");
        for (k, v) in imports {
            let v = v.as_str().expect("importmap の値が文字列でない");
            map.insert(k.clone(), v.to_string());
        }
    }
    map
}

fn resolve_spec(spec: &str, importer: &Path, map: &BTreeMap<String, String>) -> Option<PathBuf> {
    let raw = if let Some(rest) = spec.strip_prefix('/') {
        src_path(rest)
    } else if spec.starts_with("./") || spec.starts_with("../") {
        importer.parent()?.join(spec)
    } else {
        // 裸の指定子は importmap 経由でのみ許可する。
        if let Some(v) = map.get(spec) {
            return resolve_spec(v, importer, &BTreeMap::new());
        }
        let mut best: Option<(&String, &String)> = None;
        for (k, v) in map {
            if k.ends_with('/') && spec.starts_with(k.as_str()) {
                if best.map_or(true, |(bk, _)| k.len() > bk.len()) {
                    best = Some((k, v));
                }
            }
        }
        let (k, v) = best?;
        let joined = format!("{}{}", v.trim_end_matches('/'), &spec[k.len() - 1..]);
        return resolve_spec(&joined, importer, &BTreeMap::new());
    };
    let canon = std::fs::canonicalize(&raw).ok()?;
    canon.is_file().then_some(canon)
}

fn mjs_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(SRC_DIR).expect("read src dir") {
        let p = entry.expect("dir entry").path();
        if p.extension().and_then(|e| e.to_str()) == Some("mjs") {
            out.push(p);
        }
    }
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

/// 1-3, 5: HTML の import が実在アセット・実在シンボルに解決する。
#[test]
fn html_module_imports_resolve_to_existing_assets_and_exports() {
    let map = importmap_from(&read_src("index3d.html"));
    assert!(!map.is_empty(), "index3d.html の importmap が空");

    let mut checked = 0usize;
    let mut named_checked = 0usize;
    for file in HTML_FILES {
        let html = read_src(file);
        let importer = src_path(file);
        for tag in script_tags(&html) {
            let attrs = tag.attrs.to_ascii_lowercase();
            // importmap は JSON なので import 解析の対象外。
            if attrs.contains("importmap") {
                continue;
            }
            for imp in parse_imports(&tag.body) {
                let target = resolve_spec(&imp.spec, &importer, &map).unwrap_or_else(|| {
                    panic!("{file}: import \"{}\" が実在アセットに解決しない", imp.spec)
                });
                assert!(
                    !imp.spec.starts_with("http://") && !imp.spec.starts_with("https://"),
                    "{file}: 外部 URL の import \"{}\"",
                    imp.spec
                );
                if imp.named.is_empty() && !imp.has_default && !imp.namespace {
                    checked += 1;
                    continue;
                }
                let src = std::fs::read_to_string(&target).expect("read import target");
                let exports = parse_exports(&src);
                assert!(
                    !imp.namespace || !exports.is_empty(),
                    "{file}: namespace import \"{}\" の解決先に export が無い",
                    imp.spec
                );
                if imp.has_default {
                    assert!(
                        exports.contains("default"),
                        "{file}: \"{}\" は default export を持たない",
                        imp.spec
                    );
                }
                for name in &imp.named {
                    assert!(
                        exports.contains(name),
                        "{file}: \"{}\" は {name} を export していない",
                        imp.spec
                    );
                    named_checked += 1;
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 12, "HTML の import 検査が少なすぎる: {checked}");
    assert!(
        named_checked >= 30,
        "名前付き import の照合が少なすぎる: {named_checked}"
    );
}

/// 2: importmap の全エントリが実在アセットに解決する。
#[test]
fn importmap_entries_resolve_to_existing_assets() {
    let html = read_src("index3d.html");
    let map = importmap_from(&html);
    assert!(
        map.contains_key("three"),
        "importmap に three の対応が無い: {map:?}"
    );
    let importer = src_path("index3d.html");
    for (k, v) in &map {
        // 接頭辞エントリ (`three/addons/`) は実体がディレクトリなので除外。
        if k.ends_with('/') {
            assert!(
                v.ends_with('/'),
                "importmap の接頭辞 {k} の値 {v} が / で終わらない"
            );
            continue;
        }
        assert!(v.starts_with('/'), "importmap の {k} が同一ホスト外: {v}");
        assert!(
            resolve_spec(v, &importer, &BTreeMap::new()).is_some(),
            "importmap の {k} -> {v} が実在しない"
        );
    }
}

/// 4: `.mjs` 同士の import も解決し、名前付き束縛が export に実在する。
#[test]
fn mjs_imports_resolve_and_named_bindings_exist() {
    let files = mjs_files();
    assert!(files.len() >= 9, ".mjs が少なすぎる: {}", files.len());
    let empty = BTreeMap::new();
    let mut checked = 0usize;
    for file in &files {
        let src = std::fs::read_to_string(file).expect("read mjs");
        for imp in parse_imports(&src) {
            let target = resolve_spec(&imp.spec, file, &empty).unwrap_or_else(|| {
                panic!(
                    "{}: import \"{}\" が解決しない (裸の指定子は不可)",
                    file.display(),
                    imp.spec
                )
            });
            if imp.named.is_empty() {
                continue;
            }
            let target_src = std::fs::read_to_string(&target).expect("read target");
            let exports = parse_exports(&target_src);
            for name in &imp.named {
                assert!(
                    exports.contains(name),
                    "{}: \"{}\" は {name} を export していない",
                    file.display(),
                    imp.spec
                );
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 3,
        "mjs の名前付き import 照合が少なすぎる: {checked}"
    );
}

/// 5: 全 .mjs の指定子が相対パスか同一ホスト絶対パスだけ。
#[test]
fn no_bare_module_specifiers_in_mjs() {
    for file in mjs_files() {
        let src = std::fs::read_to_string(&file).expect("read mjs");
        for imp in parse_imports(&src) {
            assert!(
                imp.spec.starts_with("./")
                    || imp.spec.starts_with("../")
                    || imp.spec.starts_with('/'),
                "{}: 裸の指定子 \"{}\"",
                file.display(),
                imp.spec
            );
        }
    }
}

/// 6: CSP 前提の衛生 (外部 script / インラインハンドラ / javascript: URL)。
#[test]
fn html_has_no_external_scripts_or_inline_event_handlers() {
    for file in HTML_FILES {
        let html = read_src(file);
        for tag in script_tags(&html) {
            let attrs = tag.attrs.to_ascii_lowercase();
            if let Some(pos) = attrs.find("src=") {
                let rest = &attrs[pos + 4..];
                let value = rest
                    .trim_start()
                    .trim_start_matches(['"', '\''])
                    .split(['"', '\'', ' ', '>'])
                    .next()
                    .unwrap_or("");
                assert!(
                    value.starts_with('/') || value.starts_with("./"),
                    "{file}: 外部 script src \"{value}\""
                );
            }
        }
        // script / style の中身を消してからタグ属性だけを見る。
        let bare = strip_element_bodies(&strip_element_bodies(&html, "script"), "style");
        for attrs in tag_attrs(&bare) {
            let lower = attrs.to_ascii_lowercase();
            assert!(
                !lower.contains("javascript:"),
                "{file}: javascript: URL がタグにある: {attrs}"
            );
            for token in lower.split_whitespace() {
                if let Some(eq) = token.find('=') {
                    let name = &token[..eq];
                    if name.starts_with("on") && name.len() > 2 {
                        let handler = &name[2..];
                        assert!(
                            !handler.chars().all(|c| c.is_ascii_alphabetic()),
                            "{file}: インラインイベントハンドラ {name}= がある"
                        );
                    }
                }
            }
        }
    }
}

/// 6: CSP 文字列が eval を許さず、同一ホスト既定であること。
#[test]
fn csp_policy_has_no_eval_and_defaults_to_self() {
    let main_rs = std::fs::read_to_string(src_path("main.rs")).expect("read main.rs");
    let start = main_rs
        .find("const CSP_POLICY")
        .expect("main.rs に CSP_POLICY が無い");
    let tail = &main_rs[start..];
    let end = tail.find("\";").expect("CSP_POLICY の文字列終端が無い");
    let policy = &tail[..end];
    assert!(policy.contains("default-src 'self'"), "CSP: {policy}");
    assert!(policy.contains("script-src 'self'"), "CSP: {policy}");
    assert!(
        !policy.contains("unsafe-eval"),
        "CSP が unsafe-eval を許す: {policy}"
    );
    assert!(
        !policy.contains("script-src *"),
        "CSP が script を全開: {policy}"
    );
    assert!(
        !policy.contains("http://") && !policy.contains("https://"),
        "CSP に外部ホスト: {policy}"
    );
}

/// 7: 全ページがエラー境界を持つ。
#[test]
fn every_page_has_an_error_boundary() {
    for file in HTML_FILES {
        let html = read_src(file);
        assert_eq!(
            html.matches("id=\"err\"").count(),
            1,
            "{file}: #err がちょうど 1 つでない"
        );
        assert!(html.contains("#err"), "{file}: #err の CSS が無い");
        assert!(
            html.contains("addEventListener('error'")
                || html.contains("addEventListener(\"error\""),
            "{file}: window error ハンドラが無い"
        );
        assert!(
            html.contains("'unhandledrejection'") || html.contains("\"unhandledrejection\""),
            "{file}: unhandledrejection ハンドラが無い"
        );
        assert!(
            html.contains("box.textContent"),
            "{file}: エラー面が textContent で書かれていない (HTML 注入の恐れ)"
        );
    }
}
