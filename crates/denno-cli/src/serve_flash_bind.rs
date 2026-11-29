//! task 3029: `serve-flash` 起動サマリの表示部品 (純関数だけ)。
//!
//! 起動サマリの `listening on http://...` は「要求した値」ではなく
//! 「実際に bind できた値」を出す。`--port 0` (OS 任せ) や `--host localhost`
//! (名前解決) のときに、要求値のままだと接続できない URL を案内してしまう。
//!
//! ここはネットワークも env も触らないので、テストから `#[path]` で
//! 実物を取り込んで直接叩ける (`serve_flash_env.rs` などと同じ流儀)。

use std::net::SocketAddr;

/// 起動サマリに出す待ち受けアドレス。
///
/// `local` (bind 後の `TcpListener::local_addr()`) を優先し、取れなかった
/// ときだけ `requested` をそのまま返す。`SocketAddr` の `Display` は
/// IPv6 を `[::1]:8098` と角括弧で包むので、`http://` の後ろに置いても壊れない。
pub fn display_addr(requested: &str, local: Option<SocketAddr>) -> String {
    match local {
        Some(addr) => addr.to_string(),
        None => requested.to_string(),
    }
}

/// 1 行ログに埋め込む文字列から制御文字を落とす。
///
/// モデル名は CLI / env / 設定ファイルから来る。生の改行や NUL をそのまま
/// 埋めると `[flash] listening on ...` の 1 行が増殖し、ログ行の偽造に使える。
/// 改行・復帰・タブは見慣れた `\n` / `\r` / `\t` に、その他の制御文字は
/// `\u{..}` にする。制御文字以外 (非 ASCII を含む) はそのまま残す。
pub fn escape_controls(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
