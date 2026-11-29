//! task 3161: denno-view が配信する埋め込み HTML / JS / CSS アセットの
//! CSP (nonce/hash)・インラインスクリプト・サブリソース整合性の監査。
//!
//! 監査の結論 (このファイルが固定する契約):
//!   1. 4 ページ (`/`, `/2d`, `/3d`, `/chat`) のインライン `<script>` は
//!      重複を除いて 8 種。`script-src` は `'self'` + この 8 個の
//!      `'sha256-...'` だけで、`'unsafe-inline'` / `'unsafe-eval'` /
//!      ワイルドカード / 外部ホストを含まない。ハッシュは「開始タグと終了タグの
//!      間の生バイト列 (UTF-8)」に対する SHA-256 の base64 で、ブラウザの計算と
//!      同じ。ページの JS を変えたら `main.rs` の一覧も更新が要る (下の
//!      `csp_policy_literal_matches_embedded_pages` が落ちる)。
//!   2. インラインイベントハンドラ (`onclick=` 等)・`javascript:` URL・
//!      `eval` / `new Function` / 文字列引数の `setTimeout` は 0 個。
//!   3. 外部 CDN / 外部ホストへの参照は 0 個。HTML 中の `http(s)://` は
//!      名前空間 URI (`xmlns` / `createElementNS`) だけで、取得は発生しない。
//!      自前 `.mjs` には `http(s)://` が 1 個も無い。
//!   4. サブリソースは全て同一オリジン (`/` 始まり or 相対) なので SRI 属性は
//!      不要。代わりに「配信バイト列 == コンパイル時埋め込みバイト列」を
//!      全アセットで固定する (ビルド世代と配信内容の一致が SRI の代替)。
//!   5. import グラフ (ページの module script と `.mjs` / vendor) は全て
//!      HTTP 200 で閉じる。importmap は `/vendor/` しか指さない。
//!   6. 全アセットは UTF-8 (BOM 無し、U+FFFD 無し、C0 制御文字は \t\n\r のみ)。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋って status / ヘッダ / 本文バイト列をそのまま見る。
//! 上流 (denno サーバー) は存在しない前提。`VIEW_UPSTREAM` は閉じたポートを指す。

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

// ───────────────────────── 埋め込みアセットの実体 ─────────────────────────

/// HTML ページ: (ルート, src/ 配下のファイル名, 埋め込み実体)。
const PAGES: &[(&str, &str, &str)] = &[
    ("/", "index.html", include_str!("../src/index.html")),
    ("/2d", "index2d.html", include_str!("../src/index2d.html")),
    ("/3d", "index3d.html", include_str!("../src/index3d.html")),
    ("/chat", "chat.html", include_str!("../src/chat.html")),
];

/// 自前 JS モジュール: (ルート, 埋め込み実体)。
const MODULES: &[(&str, &str)] = &[
    ("/frames.mjs", include_str!("../src/frames.mjs")),
    ("/view2d.mjs", include_str!("../src/view2d.mjs")),
    ("/arch2d.mjs", include_str!("../src/arch2d.mjs")),
    ("/nodes2d.mjs", include_str!("../src/nodes2d.mjs")),
    ("/hud2d.mjs", include_str!("../src/hud2d.mjs")),
    ("/dash.mjs", include_str!("../src/dash.mjs")),
    ("/keys3d.mjs", include_str!("../src/keys3d.mjs")),
    ("/chat.mjs", include_str!("../src/chat.mjs")),
    ("/reconnect.mjs", include_str!("../src/reconnect.mjs")),
];

/// 同梱 vendor: (ルート, 埋め込み実体)。`main.rs` の match 腕と 1:1。
const VENDOR: &[(&str, &[u8])] = &[
    (
        "/vendor/three.module.js",
        include_bytes!("../src/vendor/three.module.js"),
    ),
    (
        "/vendor/addons/controls/OrbitControls.js",
        include_bytes!("../src/vendor/addons/controls/OrbitControls.js"),
    ),
    (
        "/vendor/addons/postprocessing/EffectComposer.js",
        include_bytes!("../src/vendor/addons/postprocessing/EffectComposer.js"),
    ),
    (
        "/vendor/addons/postprocessing/Pass.js",
        include_bytes!("../src/vendor/addons/postprocessing/Pass.js"),
    ),
    (
        "/vendor/addons/postprocessing/RenderPass.js",
        include_bytes!("../src/vendor/addons/postprocessing/RenderPass.js"),
    ),
    (
        "/vendor/addons/postprocessing/ShaderPass.js",
        include_bytes!("../src/vendor/addons/postprocessing/ShaderPass.js"),
    ),
    (
        "/vendor/addons/postprocessing/MaskPass.js",
        include_bytes!("../src/vendor/addons/postprocessing/MaskPass.js"),
    ),
    (
        "/vendor/addons/postprocessing/UnrealBloomPass.js",
        include_bytes!("../src/vendor/addons/postprocessing/UnrealBloomPass.js"),
    ),
    (
        "/vendor/addons/postprocessing/OutputPass.js",
        include_bytes!("../src/vendor/addons/postprocessing/OutputPass.js"),
    ),
    (
        "/vendor/addons/shaders/CopyShader.js",
        include_bytes!("../src/vendor/addons/shaders/CopyShader.js"),
    ),
    (
        "/vendor/addons/shaders/LuminosityHighPassShader.js",
        include_bytes!("../src/vendor/addons/shaders/LuminosityHighPassShader.js"),
    ),
    (
        "/vendor/addons/shaders/OutputShader.js",
        include_bytes!("../src/vendor/addons/shaders/OutputShader.js"),
    ),
];

const MAIN_RS: &str = include_str!("../src/main.rs");

/// HTML / JS 中に現れてよい `http(s)://` は名前空間 URI だけ。
/// これらは `createElementNS` / `xmlns` の識別子で、ネットワーク取得ではない。
const NAMESPACE_URLS: &[&str] = &[
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xhtml",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/1998/Math/MathML",
    "http://www.w3.org/XML/1998/namespace",
];

/// サブリソースを指す属性。
const SUBRESOURCE_ATTRS: &[&str] = &[
    "src",
    "href",
    "action",
    "formaction",
    "poster",
    "data",
    "background",
    "cite",
    "xlink:href",
];

// ───────────────────────── SHA-256 / base64 (依存追加なし) ─────────────────────────

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// 標準 SHA-256。CSP ハッシュを test 内で再計算するためだけに使う。
fn sha256(msg: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    let mut data = msg.to_vec();
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// 標準 base64 (パディング付き)。
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// CSP の `'sha256-...'` トークンを作る (クォートは含めない)。
fn csp_hash(body: &[u8]) -> String {
    format!("sha256-{}", base64(&sha256(body)))
}

// ───────────────────────── 最小 HTML スキャナ ─────────────────────────

struct Tag {
    name: String,
    attrs: String,
    /// `<script>` / `<style>` の本文範囲 (開始タグ `>` の直後 .. 終了タグ `<`)。
    body: Option<(usize, usize)>,
}

/// タグと script/style 本文の範囲を拾う。コメントと script/style 本文は
/// タグとして解釈しない (JS 中の `<` をタグと誤認しない)。
fn scan_tags(html: &str) -> Vec<Tag> {
    let b = html.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if html[i..].starts_with("<!--") {
            match html[i..].find("-->") {
                Some(k) => i = i + k + 3,
                None => break,
            }
            continue;
        }
        if i + 1 >= n || !b[i + 1].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && (b[j].is_ascii_alphanumeric() || matches!(b[j], b'-' | b'_' | b':' | b'.')) {
            j += 1;
        }
        let name = html[i + 1..j].to_string();
        let mut k = j;
        let mut quote: Option<u8> = None;
        while k < n {
            let c = b[k];
            match quote {
                Some(q) => {
                    if c == q {
                        quote = None;
                    }
                }
                None => {
                    if c == b'"' || c == b'\'' {
                        quote = Some(c);
                    } else if c == b'>' {
                        break;
                    }
                }
            }
            k += 1;
        }
        let attrs = html[j..k.min(n)].to_string();
        let lower_name = name.to_ascii_lowercase();
        let mut body = None;
        if lower_name == "script" || lower_name == "style" {
            let close = format!("</{lower_name}");
            let tail_lower = html[k.min(n)..].to_ascii_lowercase();
            match tail_lower.find(&close) {
                Some(p) => {
                    let body_start = (k + 1).min(n);
                    let body_end = k.min(n) + p;
                    body = Some((body_start, body_end));
                    i = match html[body_end..].find('>') {
                        Some(gt) => body_end + gt + 1,
                        None => n,
                    };
                    out.push(Tag { name, attrs, body });
                    continue;
                }
                None => break,
            }
        }
        out.push(Tag { name, attrs, body });
        i = k + 1;
    }
    out
}

fn is_ident_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b':' || c == b'.'
}

/// タグ属性の値を取り出す (大文字小文字を無視、クォート有無どちらも)。
fn attr_value<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let b = attrs.as_bytes();
    let nb = name.as_bytes();
    let mut i = 0usize;
    while i + nb.len() <= b.len() {
        if b[i..i + nb.len()].eq_ignore_ascii_case(nb) {
            let prev_ok = i == 0 || !is_ident_byte(b[i - 1]);
            if prev_ok {
                let mut j = i + nb.len();
                while j < b.len() && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < b.len() && b[j] == b'=' {
                    j += 1;
                    while j < b.len() && b[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < b.len() {
                        if b[j] == b'"' || b[j] == b'\'' {
                            let q = b[j];
                            let start = j + 1;
                            let mut e = start;
                            while e < b.len() && b[e] != q {
                                e += 1;
                            }
                            return Some(&attrs[start..e]);
                        }
                        let start = j;
                        let mut e = start;
                        while e < b.len() && !b[e].is_ascii_whitespace() && b[e] != b'>' {
                            e += 1;
                        }
                        return Some(&attrs[start..e]);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// 属性名の一覧 (値は含まない)。`on*=` の検出に使う。
fn attr_names(attrs: &str) -> Vec<String> {
    let b = attrs.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'-' || b[i] == b':') {
                i += 1;
            }
            let mut j = i;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == b'=' {
                out.push(attrs[start..i].to_ascii_lowercase());
            }
            continue;
        }
        i += 1;
    }
    out
}

/// インライン `<script>` の本文 (src 属性を持つものは除く)。
fn inline_script_bodies<'a>(html: &'a str) -> Vec<&'a str> {
    scan_tags(html)
        .into_iter()
        .filter(|t| t.name.eq_ignore_ascii_case("script"))
        .filter(|t| attr_value(&t.attrs, "src").is_none())
        .filter_map(|t| t.body.map(|(s, e)| &html[s..e]))
        .collect()
}

// ───────────────────────── import 文の解析 ─────────────────────────

fn literal_after_keyword(hay: &str, kw: &str) -> Option<String> {
    let b = hay.as_bytes();
    let kb = kw.as_bytes();
    let mut i = 0usize;
    while i + kb.len() <= b.len() {
        if b[i..i + kb.len()].eq_ignore_ascii_case(kb) {
            let prev_ok = i == 0 || !is_ident_byte(b[i - 1]);
            if prev_ok {
                let mut j = i + kb.len();
                if j < b.len() && is_ident_byte(b[j]) {
                    i += 1;
                    continue;
                }
                while j < b.len() && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < b.len() && b[j] == b'(' {
                    j += 1;
                    while j < b.len() && b[j].is_ascii_whitespace() {
                        j += 1;
                    }
                }
                if j < b.len() && (b[j] == b'"' || b[j] == b'\'') {
                    let q = b[j];
                    let start = j + 1;
                    let mut e = start;
                    while e < b.len() && b[e] != q {
                        e += 1;
                    }
                    return Some(hay[start..e].to_string());
                }
            }
        }
        i += 1;
    }
    None
}

/// `import ... from 'x'` / `import 'x'` / `import('x')` の指定子。
/// 行頭 (または `}` / `export` 始まり) の文だけを見るので、コメントや
/// パス文字列 (`/v1/steer/import'`) を import と誤認しない。
fn import_specifiers(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in src.lines() {
        let t = line.trim_start();
        let head_import = t.starts_with("import")
            && t[6..].chars().next().map(|c| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(false);
        let head_from = t.starts_with("from")
            || t.starts_with("} from")
            || t.starts_with("export")
            || t.starts_with("}from");
        if head_import {
            if let Some(s) = literal_after_keyword(t, "import") {
                out.push(s);
            }
        }
        if head_import || head_from {
            if let Some(s) = literal_after_keyword(t, "from") {
                out.push(s);
            }
        }
    }
    // 動的 import('...') は行頭に限らない。`import` の直後が `(` で、
    // その直後が文字列のときだけ拾う (閉じ引用符を開き引用符と誤認しないため
    // `(` を必須にする)。
    let b = src.as_bytes();
    let mut i = 0usize;
    while let Some(p) = src[i..].find("import") {
        let at = i + p;
        let prev_ok = at == 0 || !is_ident_byte(b[at - 1]);
        let mut j = at + 6;
        if prev_ok && j < b.len() && b[j] == b'(' {
            j += 1;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < b.len() && (b[j] == b'"' || b[j] == b'\'') {
                let q = b[j];
                let start = j + 1;
                let mut e = start;
                while e < b.len() && b[e] != q {
                    e += 1;
                }
                out.push(src[start..e].to_string());
            }
        }
        i = at + 6;
        if i >= src.len() {
            break;
        }
    }
    out.sort();
    out.dedup();
    out
}

fn is_relative_specifier(s: &str) -> bool {
    s.starts_with("./") || s.starts_with("../")
}

/// importmap の本文 (`{ "imports": { "<spec>": "<target>" } }`) を取り出す。
fn importmap_entries(body: &str) -> BTreeMap<String, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).expect("importmap が JSON でない");
    let imports = value
        .get("imports")
        .and_then(|v| v.as_object())
        .expect("importmap に imports オブジェクトが無い");
    let mut out = BTreeMap::new();
    for (spec, target) in imports {
        let target = target
            .as_str()
            .unwrap_or_else(|| panic!("importmap {spec:?} の値が文字列でない"));
        out.insert(spec.clone(), target.to_string());
    }
    out
}

/// importmap (`{"three": "...", "three/addons/": "..."}`) で解決する。
fn resolve_specifier(module_route: &str, spec: &str, imports: &BTreeMap<String, String>) -> String {
    if let Some(target) = imports.get(spec) {
        return target.clone();
    }
    // 最長一致のプレフィックス写像 (importmap の仕様どおり)。
    let mut best: Option<(&String, &String)> = None;
    for (k, v) in imports {
        if k.ends_with('/') && spec.starts_with(k.as_str()) {
            if best.map(|(bk, _)| k.len() > bk.len()).unwrap_or(true) {
                best = Some((k, v));
            }
        }
    }
    if let Some((k, v)) = best {
        return format!("{}{}", v.trim_end_matches('/'), &spec[k.len() - 1..]);
    }
    if spec.starts_with('/') {
        return spec.to_string();
    }
    // 相対解決 (`.` / `..` を畳む)。
    let base = match module_route.rfind('/') {
        Some(p) => &module_route[..p + 1],
        None => "/",
    };
    let joined = format!("{base}{spec}");
    let mut segs: Vec<&str> = Vec::new();
    for part in joined.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            other => segs.push(other),
        }
    }
    format!("/{}", segs.join("/"))
}

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn content_type_lower(&self) -> String {
        self.header("content-type")
            .unwrap_or("")
            .to_ascii_lowercase()
    }
}

fn parse(raw: &[u8], what: &str) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("bad status line for {what}: {head:?}"));
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Resp {
        status,
        headers,
        body,
    })
}

fn request(addr: &str, method: &str, target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, &format!("{method} {target}"))
        .unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

fn try_probe(addr: &str) -> Option<Resp> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(&raw, "probe")
}

fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    // 並列に走る他テストと番号がぶつからないよう、プロセス内カウンタで
    // 候補をずらしつつ bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 21000 + (std::process::id() % 400) as u16 * 16;
    for _ in 0..512 {
        let port = base + NEXT.fetch_add(1, Ordering::Relaxed) % 512;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn get(&self, target: &str) -> Resp {
        request(&self.addr(), "GET", target)
    }

    fn method(&self, method: &str, target: &str) -> Resp {
        request(&self.addr(), method, target)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_view() -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            // 上流は意図的に閉じたポート。ページ配信は上流に依存しない。
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn denno-view binary");

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break; // bind 失敗で即終了した個体
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 && r.text().starts_with("<!DOCTYPE html>") {
                    return View { child, port };
                }
                break; // 別プロセスが応答している — このポートは捨てる
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve / on any candidate port");
}

// ───────────────────────── CSP の読み取り ─────────────────────────

/// CSP ヘッダから 1 ディレクティブ分のトークン列を取り出す。
fn directive<'a>(policy: &'a str, name: &str) -> Vec<&'a str> {
    for part in policy.split(';') {
        let mut it = part.split_whitespace();
        if it.next() == Some(name) {
            return it.collect();
        }
    }
    Vec::new()
}

/// `main.rs` の `CSP_POLICY` リテラルを Rust の行継続 (`\` + 改行 + 空白) を
/// 畳んで取り出す。const を直接参照できない (バイナリ crate) ための写し読み。
fn csp_policy_from_source() -> String {
    let marker = "const CSP_POLICY: &str = \"";
    let start = MAIN_RS
        .find(marker)
        .expect("main.rs に CSP_POLICY の定義が無い")
        + marker.len();
    let rest = &MAIN_RS[start..];
    let end = rest.find("\";").expect("CSP_POLICY の終端が無い");
    let raw = &rest[..end];
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
            i += 2;
            while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

// ───────────────────────── 1. SHA-256 実装の自己検査 ─────────────────────────

#[test]
fn sha256_and_base64_match_known_answers() {
    assert_eq!(
        base64(&sha256(b"")),
        "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=",
        "SHA-256(\"\") が標準値でない"
    );
    assert_eq!(
        base64(&sha256(b"abc")),
        "ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0=",
        "SHA-256(\"abc\") が標準値でない"
    );
    // 55/56/64 バイト境界 (パディングの分岐) を NIST の値で確認する。
    assert_eq!(
        base64(&sha256(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "JI1qYdIGOLjlwCaTDD5gOaM85Flk/yFn9uzt1BnbBsE=",
        "SHA-256 の 56 バイト入力が標準値でない"
    );
}

// ───────────────────────── 2. ページの静的監査 ─────────────────────────

#[test]
fn pages_have_no_inline_handlers_external_urls_or_dynamic_code() {
    for (_route, file, src) in PAGES.iter().copied() {
        let tags = scan_tags(src);
        assert!(tags.len() > 10, "{file}: タグが少なすぎる (スキャナ異常)");

        // インラインイベントハンドラ (onclick= / onerror= ...) は 0 個。
        for tag in &tags {
            for name in attr_names(&tag.attrs) {
                if name.len() > 2 && name.starts_with("on") && name[2..].bytes().all(|c| c.is_ascii_alphabetic()) {
                    panic!("{file}: <{}> にインラインイベントハンドラ {name}= がある", tag.name);
                }
            }
        }

        // サブリソース参照は同一オリジンだけ。
        for tag in &tags {
            for attr in SUBRESOURCE_ATTRS {
                let Some(v) = attr_value(&tag.attrs, attr) else {
                    continue;
                };
                let lower = v.to_ascii_lowercase();
                assert!(
                    !lower.starts_with("javascript:") && !lower.starts_with("vbscript:"),
                    "{file}: <{}> の {attr}=\"{v}\" がスクリプト URL",
                    tag.name
                );
                assert!(
                    !lower.starts_with("//") && !lower.contains("://"),
                    "{file}: <{}> の {attr}=\"{v}\" が外部ホストを指す (CDN 参照)",
                    tag.name
                );
            }
        }

        // `http(s)://` は名前空間 URI だけ (取得は発生しない)。
        for url in urls_in(src) {
            assert!(
                NAMESPACE_URLS.contains(&url.as_str()),
                "{file}: 未知の絶対 URL {url:?} がある"
            );
        }

        // スクリプト本文に動的コード生成を置かない。
        for body in inline_script_bodies(src) {
            assert!(
                !contains_call(body, "eval"),
                "{file}: インライン script に eval( がある"
            );
            assert!(
                !body.contains("new Function"),
                "{file}: インライン script に new Function がある"
            );
            assert!(
                !contains_call(body, "Function"),
                "{file}: インライン script に Function( がある"
            );
            assert!(
                !body.contains("javascript:"),
                "{file}: インライン script に javascript: URL がある"
            );
            for timer in ["setTimeout", "setInterval"] {
                if let Some(rest) = call_argument_start(body, timer) {
                    let first = rest.trim_start().bytes().next();
                    assert!(
                        !matches!(first, Some(b'"') | Some(b'\'') | Some(b'`')),
                        "{file}: {timer} に文字列 (動的コード) を渡している"
                    );
                }
            }
        }

        // 全 script はインライン (外部 src を 1 つも持たない)。
        for tag in &tags {
            if tag.name.eq_ignore_ascii_case("script") {
                assert!(
                    attr_value(&tag.attrs, "src").is_none(),
                    "{file}: <script src=...> がある (同梱はインラインのみの想定)"
                );
            }
        }

        // 外部 stylesheet を読まない。
        for tag in &tags {
            if tag.name.eq_ignore_ascii_case("link") {
                if let Some(rel) = attr_value(&tag.attrs, "rel") {
                    if rel.eq_ignore_ascii_case("stylesheet") {
                        let href = attr_value(&tag.attrs, "href").unwrap_or("");
                        assert!(
                            href.starts_with('/') && !href.starts_with("//"),
                            "{file}: 外部 stylesheet {href:?} を読んでいる"
                        );
                    }
                }
            }
        }

        // 配信アセットはクリーンな UTF-8 であること。
        assert_clean_utf8(src.as_bytes(), file);

        // importmap は /vendor/ しか指さない。
        for tag in &tags {
            if tag.name.eq_ignore_ascii_case("script") {
                if let Some(ty) = attr_value(&tag.attrs, "type") {
                    if ty.eq_ignore_ascii_case("importmap") {
                        let (s, e) = tag.body.expect("importmap に本文が無い");
                        let map = importmap_entries(&src[s..e]);
                        assert!(!map.is_empty(), "{file}: importmap が空");
                        for (spec, target) in map {
                            assert!(
                                target.starts_with("/vendor/") && !target.starts_with("//"),
                                "{file}: importmap {spec:?} -> {target:?} が /vendor/ 以外を指す"
                            );
                        }
                    }
                }
            }
        }
    }
}

// ───────────────────────── 3. モジュール / vendor の静的監査 ─────────────────────────

#[test]
fn modules_and_vendor_have_no_external_or_dynamic_code() {
    for (route, src) in MODULES.iter().copied() {
        assert_clean_utf8(src.as_bytes(), route);
        assert!(
            !src.contains("http://") && !src.contains("https://"),
            "{route}: 自前モジュールに絶対 URL がある"
        );
        assert!(!contains_call(src, "eval"), "{route}: eval( がある");
        assert!(!src.contains("new Function"), "{route}: new Function がある");
        assert!(!contains_call(src, "Function"), "{route}: Function( がある");
        for spec in import_specifiers(src) {
            assert!(
                is_relative_specifier(&spec),
                "{route}: 相対でない import {spec:?} (CDN 参照の疑い)"
            );
        }
    }

    for (route, bytes) in VENDOR.iter().copied() {
        let src = std::str::from_utf8(bytes).expect("vendor が UTF-8 でない");
        assert_clean_utf8(bytes, route);
        assert!(!contains_call(src, "eval"), "{route}: eval( がある");
        assert!(!src.contains("new Function"), "{route}: new Function がある");
        assert!(
            !contains_call(src, "Function"),
            "{route}: Function( がある"
        );
        assert!(!src.contains("importScripts"), "{route}: importScripts がある");
        assert!(!src.contains("new Worker"), "{route}: Worker を生成している");
        for spec in import_specifiers(src) {
            assert!(
                is_relative_specifier(&spec) || spec == "three",
                "{route}: 未知の import {spec:?} (CDN 参照の疑い)"
            );
        }
    }
}

// ───────────────────────── 4. CSP リテラルと実ページの一致 ─────────────────────────

#[test]
fn csp_policy_literal_matches_embedded_pages() {
    let policy = csp_policy_from_source();
    let script_src = directive(&policy, "script-src");
    assert!(!script_src.is_empty(), "script-src が無い: {policy}");

    // script-src のハッシュ集合。
    let declared: BTreeSet<String> = script_src
        .iter()
        .filter_map(|t| t.strip_prefix("'").and_then(|x| x.strip_suffix('\'')))
        .filter(|t| t.starts_with("sha256-"))
        .map(|t| t.to_string())
        .collect();
    assert_eq!(
        declared.len(),
        script_src.iter().filter(|t| t.starts_with("'sha256-")).count(),
        "script-src のハッシュが重複している"
    );

    // 実ページのインライン script から再計算した集合。
    let mut actual = BTreeSet::new();
    for (_, _file, src) in PAGES.iter().copied() {
        for body in inline_script_bodies(src) {
            // 同じエラーハンドラ script を複数ページが共有するので重複は正常。
            actual.insert(csp_hash(body.as_bytes()));
        }
    }
    assert_eq!(
        declared, actual,
        "CSP の script-src ハッシュが埋め込みページと一致しない。\
         ページの JS を変えたら main.rs の CSP_POLICY も更新すること"
    );

    // script-src は strict のまま (unsafe-inline / unsafe-eval / ワイルドカード無し)。
    for banned in ["'unsafe-inline'", "'unsafe-eval'", "*", "http:", "https:", "data:"] {
        assert!(
            !script_src.contains(&banned),
            "script-src に {banned} が入っている: {script_src:?}"
        );
    }
    assert!(script_src.contains(&"'self'"), "script-src に 'self' が無い");
    for t in &script_src {
        assert!(
            t.starts_with('\'') || *t == "'self'",
            "script-src にクォートされないトークン {t:?}"
        );
    }

    // style はインライン属性があるので 'unsafe-inline' のまま (理由を固定)。
    let style_src = directive(&policy, "style-src");
    assert!(style_src.contains(&"'self'"), "style-src に 'self' が無い");
    assert!(
        style_src.contains(&"'unsafe-inline'"),
        "style-src の 'unsafe-inline' が消えた (インライン style 属性が壊れる)"
    );
    for t in &style_src {
        assert!(
            !t.contains("://") && !t.contains('*'),
            "style-src に外部ホスト / ワイルドカード {t:?}"
        );
    }

    // 残りのディレクティブ。
    assert_eq!(directive(&policy, "default-src"), vec!["'self'"]);
    assert_eq!(directive(&policy, "base-uri"), vec!["'none'"]);
    assert_eq!(directive(&policy, "frame-ancestors"), vec!["'none'"]);
    assert_eq!(directive(&policy, "object-src"), vec!["'none'"]);
    assert_eq!(directive(&policy, "form-action"), vec!["'self'"]);
    assert_eq!(directive(&policy, "font-src"), vec!["'self'"]);
    let img_src = directive(&policy, "img-src");
    assert!(img_src.contains(&"'self'"), "img-src に 'self' が無い");
    assert!(img_src.contains(&"data:"), "img-src に data: が無い");
    assert!(img_src.contains(&"blob:"), "img-src に blob: が無い");

    // どのディレクティブにも外部ホスト / nonce の混入が無い。
    assert!(
        !policy.contains("'nonce-"),
        "静的埋め込みアセットに nonce は使わない (ハッシュで固定する)"
    );
    assert!(!policy.contains('*'), "CSP にワイルドカードがある: {policy}");
}

// ───────────────────────── 5. 配信ページのハッシュがヘッダと一致 ─────────────────────────

#[test]
fn served_pages_inline_script_hashes_match_csp_header() {
    let v = start_view();

    let root = v.get("/");
    assert_eq!(root.status, 200, "GET / が 200 でない");
    let csp = root
        .header("content-security-policy")
        .expect("CSP ヘッダが無い")
        .to_string();
    let script_src = directive(&csp, "script-src");
    assert!(!script_src.is_empty(), "script-src が無い: {csp}");
    let declared: BTreeSet<String> = script_src
        .iter()
        .filter_map(|t| t.strip_prefix("'").and_then(|x| x.strip_suffix('\'')))
        .filter(|t| t.starts_with("sha256-"))
        .map(|t| t.to_string())
        .collect();
    assert_eq!(declared.len(), 8, "script-src のハッシュ数が 8 でない: {declared:?}");

    let mut union = BTreeSet::new();
    for (route, file, src) in PAGES.iter().copied() {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} が 200 でない");
        let ct = r.content_type_lower();
        assert!(
            ct.starts_with("text/html") && ct.contains("charset=utf-8"),
            "GET {route} の Content-Type が text/html; charset=utf-8 でない: {ct:?}"
        );
        assert_eq!(
            r.body,
            src.as_bytes(),
            "GET {route} の本文が include_str! の実体と一致しない"
        );
        let served = std::str::from_utf8(&r.body).expect("配信 HTML が UTF-8 でない");
        let mut page_hashes = BTreeSet::new();
        for body in inline_script_bodies(served) {
            let h = csp_hash(body.as_bytes());
            assert!(
                declared.contains(&h),
                "{file}: 配信されたインライン script のハッシュ {h} が CSP に無い"
            );
            page_hashes.insert(h);
        }
        assert!(!page_hashes.is_empty(), "{file}: インライン script が 1 つも無い");
        // 埋め込み実体から計算した集合と、配信バイト列から計算した集合が同じ。
        let mut from_disk = BTreeSet::new();
        for body in inline_script_bodies(src) {
            from_disk.insert(csp_hash(body.as_bytes()));
        }
        assert_eq!(page_hashes, from_disk, "{file}: 配信と埋め込みでハッシュが違う");
        union.extend(page_hashes);
    }

    // ヘッダに「どのページにも無いハッシュ」を残さない。
    assert_eq!(
        declared, union,
        "CSP の script-src に未使用のハッシュが残っている (ページ削除/変更の取り残し)"
    );
}

// ───────────────────────── 6. 全応答が同じ strict ポリシー ─────────────────────────

#[test]
fn every_response_carries_the_same_strict_policy() {
    let v = start_view();
    let expected = csp_policy_from_source();

    let samples: Vec<(&str, Resp)> = vec![
        ("GET /", v.get("/")),
        ("GET /2d", v.get("/2d")),
        ("GET /3d", v.get("/3d")),
        ("GET /chat", v.get("/chat")),
        ("GET /frames.mjs", v.get("/frames.mjs")),
        ("GET /vendor/three.module.js", v.get("/vendor/three.module.js")),
        ("GET /status", v.get("/status")),
        ("GET /healthz", v.get("/healthz")),
        ("GET /no-such-route-3161", v.get("/no-such-route-3161")),
        ("POST /", v.method("POST", "/")),
    ];

    for (label, r) in &samples {
        let csp = r
            .header("content-security-policy")
            .unwrap_or_else(|| panic!("{label}: CSP ヘッダが無い"));
        assert_eq!(csp, expected, "{label}: CSP が main.rs の CSP_POLICY と違う");
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "{label}: nosniff が無い"
        );
        assert_eq!(
            r.header("referrer-policy"),
            Some("no-referrer"),
            "{label}: referrer-policy が無い"
        );
        assert!(
            !csp.contains("'unsafe-eval'"),
            "{label}: CSP に 'unsafe-eval' がある"
        );
    }

    // 404 / 405 も同じ CSP を持つ (上の samples で確認済み) が、念のため
    // ステータスも固定する。
    assert_eq!(samples[8].1.status, 404, "未知ルートが 404 でない");
    assert_eq!(samples[9].1.status, 405, "POST / が 405 でない");
}

// ───────────────────────── 7. 配信バイト列・import グラフ・SRI 前提 ─────────────────────────

#[test]
fn served_assets_are_utf8_byte_identical_and_import_graph_closes() {
    let v = start_view();

    // importmap は /3d のページから取る (唯一の利用者)。
    let page3d = v.get("/3d");
    assert_eq!(page3d.status, 200, "GET /3d が 200 でない");
    let html3d = std::str::from_utf8(&page3d.body).expect("/3d が UTF-8 でない");
    let mut imports: BTreeMap<String, String> = BTreeMap::new();
    for tag in scan_tags(html3d) {
        if tag.name.eq_ignore_ascii_case("script") {
            if let Some(ty) = attr_value(&tag.attrs, "type") {
                if ty.eq_ignore_ascii_case("importmap") {
                    let (s, e) = tag.body.expect("importmap に本文が無い");
                    imports = importmap_entries(&html3d[s..e]);
                }
            }
        }
    }
    assert_eq!(
        imports.get("three").map(String::as_str),
        Some("/vendor/three.module.js"),
        "importmap の three が /vendor/three.module.js でない"
    );
    assert_eq!(
        imports.get("three/addons/").map(String::as_str),
        Some("/vendor/addons/"),
        "importmap の three/addons/ が /vendor/addons/ でない"
    );

    // 自前モジュール: 200 + UTF-8 + 埋め込み実体とバイト一致。
    for (route, src) in MODULES.iter().copied() {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} が 200 でない");
        let ct = r.content_type_lower();
        assert!(
            ct.starts_with("text/javascript") && ct.contains("charset=utf-8"),
            "GET {route} の Content-Type が text/javascript; charset=utf-8 でない: {ct:?}"
        );
        assert_eq!(r.body, src.as_bytes(), "GET {route} の本文が埋め込み実体と違う");
        assert_clean_utf8(&r.body, route);
    }

    // vendor: 200 + UTF-8 + 埋め込み実体とバイト一致。
    for (route, bytes) in VENDOR.iter().copied() {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} が 200 でない");
        let ct = r.content_type_lower();
        assert!(
            ct.starts_with("text/javascript") && ct.contains("charset=utf-8"),
            "GET {route} の Content-Type が text/javascript; charset=utf-8 でない: {ct:?}"
        );
        assert_eq!(r.body, *bytes, "GET {route} の本文が埋め込み実体と違う");
        assert_clean_utf8(&r.body, route);
    }

    // 依存グラフを閉じる: ページの module script と全モジュールの import を
    // 解決し、すべて 200 で配信されることを確かめる。相対でない指定子が
    // 残ったら CDN 参照の疑いとして落とす。
    let mut queue: VecDeque<String> = VecDeque::new();
    for (route, _, src) in PAGES.iter().copied() {
        for tag in scan_tags(src) {
            if !tag.name.eq_ignore_ascii_case("script") {
                continue;
            }
            let is_module = attr_value(&tag.attrs, "type")
                .map(|t| t.eq_ignore_ascii_case("module"))
                .unwrap_or(false);
            if !is_module {
                continue;
            }
            let (s, e) = tag.body.expect("module script に本文が無い");
            for spec in import_specifiers(&src[s..e]) {
                queue.push_back(resolve_specifier(route, &spec, &imports));
            }
        }
    }
    for (route, _) in MODULES.iter().copied() {
        queue.push_back((*route).to_string());
    }

    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut served: Vec<String> = Vec::new();
    while let Some(route) = queue.pop_front() {
        if !visited.insert(route.clone()) {
            continue;
        }
        assert!(
            route.starts_with('/') && !route.starts_with("//"),
            "import が同一オリジンのパスでない: {route:?}"
        );
        let r = v.get(&route);
        assert_eq!(r.status, 200, "import 先 GET {route} が 200 でない");
        let ct = r.content_type_lower();
        assert!(
            ct.starts_with("text/javascript"),
            "import 先 {route} が JS として配信されない: {ct:?}"
        );
        let body = std::str::from_utf8(&r.body)
            .unwrap_or_else(|_| panic!("import 先 {route} が UTF-8 でない"));
        for spec in import_specifiers(body) {
            assert!(
                is_relative_specifier(&spec) || spec == "three" || spec.starts_with("three/"),
                "{route}: 未知の import {spec:?}"
            );
            queue.push_back(resolve_specifier(&route, &spec, &imports));
        }
        served.push(route);
    }

    // 期待する全アセットが到達可能 (孤立アセットを作らない)。
    for (route, _) in MODULES.iter().copied() {
        assert!(
            visited.contains(route),
            "{route} が import グラフから到達できない"
        );
    }
    for (route, _) in VENDOR.iter().copied() {
        assert!(
            visited.contains(route),
            "{route} が import グラフから到達できない"
        );
    }
    assert!(served.len() >= MODULES.len() + VENDOR.len());

    // SRI 監査: サブリソースは全て同一オリジンなので integrity 属性は不要。
    // 付けるなら「同一オリジン + 正しい形式」でなければならない。
    for (route, file, src) in PAGES.iter().copied() {
        for tag in scan_tags(src) {
            let integrity = attr_value(&tag.attrs, "integrity");
            let mut any_ref = false;
            for attr in SUBRESOURCE_ATTRS {
                if let Some(v) = attr_value(&tag.attrs, attr) {
                    any_ref = true;
                    assert!(
                        v.starts_with('/')
                            || v.starts_with('#')
                            || v.starts_with('?')
                            || is_relative_specifier(v)
                            || v.starts_with("data:"),
                        "{file}: <{}> の {attr}=\"{v}\" が同一オリジンでない",
                        tag.name
                    );
                }
            }
            if let Some(value) = integrity {
                assert!(any_ref, "{file}: integrity だけあって参照先が無い");
                assert_valid_sri(value, &format!("{route} {file}"));
            } else {
                assert!(
                    !tag.attrs.to_ascii_lowercase().contains("crossorigin"),
                    "{file}: 同一オリジンのサブリソースに crossorigin が付いている"
                );
            }
        }
    }
}

// ───────────────────────── 補助 ─────────────────────────

/// 文字列中の `name(` 呼び出し (識別子の直後) を探す。
fn contains_call(src: &str, name: &str) -> bool {
    call_argument_start(src, name).is_some()
}

/// `name(` の直後の文字列スライスを返す (最初の 1 個)。
fn call_argument_start<'a>(src: &'a str, name: &str) -> Option<&'a str> {
    let b = src.as_bytes();
    let nb = name.as_bytes();
    let mut i = 0usize;
    while i + nb.len() < b.len() {
        if b[i..i + nb.len()].eq_ignore_ascii_case(nb) {
            let prev_ok = i == 0 || !is_ident_byte(b[i - 1]);
            let after = i + nb.len();
            if prev_ok && b[after] == b'(' {
                return Some(&src[after + 1..]);
            }
        }
        i += 1;
    }
    None
}

/// HTML/JS 中の絶対 URL を列挙する (`"` `'` 空白 `<` `>` `)` で切る)。
fn urls_in(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let b = src.as_bytes();
    let mut i = 0usize;
    while i + 4 <= b.len() {
        let is_http = b[i..].starts_with(b"http") || b[i..].starts_with(b"HTTP");
        if is_http {
            let mut j = i;
            while j < b.len() && !matches!(b[j], b'"' | b'\'' | b' ' | b'\t' | b'\n' | b'\r' | b'<' | b'>' | b')' | b'`' | b'\\') {
                j += 1;
            }
            let url = &src[i..j];
            if url.starts_with("http://") || url.starts_with("https://") {
                out.push(url.to_string());
            }
            i = j.max(i + 1);
            continue;
        }
        i += 1;
    }
    out.sort();
    out.dedup();
    out
}

/// BOM 無し・U+FFFD 無し・C0 制御文字は \t \n \r のみ。
fn assert_clean_utf8(bytes: &[u8], what: &str) {
    let s = std::str::from_utf8(bytes).unwrap_or_else(|e| panic!("{what}: UTF-8 でない: {e}"));
    assert!(
        !bytes.starts_with(&[0xEF, 0xBB, 0xBF]),
        "{what}: UTF-8 BOM が付いている"
    );
    assert!(!s.contains('\u{FFFD}'), "{what}: U+FFFD (置換文字) を含む");
    for (i, ch) in s.char_indices() {
        let c = ch as u32;
        if c < 0x20 && c != 0x09 && c != 0x0A && c != 0x0D {
            panic!("{what}: 制御文字 U+{c:04X} が offset {i} にある");
        }
        assert!(c != 0x7F, "{what}: DEL (0x7F) が offset {i} にある");
    }
}

/// SRI 属性の形式 (sha256/384/512 + 正しい base64 長)。
fn assert_valid_sri(value: &str, what: &str) {
    for token in value.split_whitespace() {
        let (algo, b64) = token
            .split_once('-')
            .unwrap_or_else(|| panic!("{what}: integrity {token:?} の形式が不正"));
        let expected_len = match algo {
            "sha256" => 44,
            "sha384" => 64,
            "sha512" => 88,
            other => panic!("{what}: 未知の SRI アルゴリズム {other:?}"),
        };
        assert_eq!(
            b64.len(),
            expected_len,
            "{what}: SRI {algo} の base64 長が {expected_len} でない"
        );
        assert!(
            b64.bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'+' || c == b'/' || c == b'='),
            "{what}: SRI の base64 に不正な文字がある"
        );
    }
}

