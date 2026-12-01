//! task 2101: `serve_flash` の HTTP/1.x 要求の framing (要求行・ヘッダ・本文) を
//! `serve_flash.rs` から出したもの。std だけで完結するので、単体試験
//! (`tests/serve_flash_http_audit_2101.rs`) から同じ関数を直接固定できる。
//!
//! ここは fail-closed を優先する (曖昧な framing は 4xx で閉じる):
//!
//! - 行末は CRLF のみ。bare LF は 400 (front proxy との解釈差 = smuggling の元)。
//! - 行内の CR は 400 (ヘッダ分割の偽装)。
//! - Content-Length は ASCII 数字のみ。`+3` / `-1` / `3, 3` は 400。
//! - Transfer-Encoding と Content-Length の併用は 400。
//! - 改行の前に切れた行 (部分 EOF) は 400、上限まで読んでも改行が無い行は 431。
//!
//! 上限 (行長・ヘッダ本数・本文長) は task 1751 のまま
//! (`DENNO_FLASH_MAX_LINE` / `DENNO_FLASH_MAX_HEADERS` / `DENNO_FLASH_MAX_BODY`)。

use std::io::{BufRead, BufReader, Read};
use std::net::TcpStream;

/// パース済みの要求。ヘッダ名は小文字、値は trim 済み。
#[derive(Debug)]
pub struct HttpReq {
    pub method: String,
    pub path: String,
    /// P51 で WS の Upgrade 判定に使う。
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpReq {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// task 1751: 手書き HTTP パーサの上限。壊れた/巨大な要求で
/// `vec![0u8; content_length]` が OOM したり、改行の無い無限の行を
/// 読み続けたりしないように、行長・ヘッダ本数・本文長を区切る。
pub struct ReqLimits {
    /// 1 行 (要求行・ヘッダ行) の最大バイト数。
    pub max_line: usize,
    /// ヘッダ行の最大本数。
    pub max_headers: usize,
    /// 本文 (Content-Length) の最大バイト数。
    pub max_body: usize,
}

pub const DEFAULT_MAX_LINE: usize = 8 * 1024;
pub const DEFAULT_MAX_HEADERS: usize = 100;
pub const DEFAULT_MAX_BODY: usize = 64 * 1024 * 1024;
pub const ENV_MAX_LINE: &str = "DENNO_FLASH_MAX_LINE";
pub const ENV_MAX_HEADERS: &str = "DENNO_FLASH_MAX_HEADERS";
pub const ENV_MAX_BODY: &str = "DENNO_FLASH_MAX_BODY";

/// env の正の整数 (未設定・不正・0 は既定)。
fn env_usize(k: &'static str, dflt: usize) -> usize {
    let n = denno_telemetry::env_parse::parse_usize(k, std::env::var(k).ok().as_deref(), dflt);
    if n > 0 {
        n
    } else {
        dflt
    }
}

impl ReqLimits {
    pub fn from_env() -> Self {
        Self {
            max_line: env_usize(ENV_MAX_LINE, DEFAULT_MAX_LINE),
            max_headers: env_usize(ENV_MAX_HEADERS, DEFAULT_MAX_HEADERS),
            max_body: env_usize(ENV_MAX_BODY, DEFAULT_MAX_BODY),
        }
    }

    #[cfg(test)]
    pub fn fixed(max_line: usize, max_headers: usize, max_body: usize) -> Self {
        Self {
            max_line,
            max_headers,
            max_body,
        }
    }
}

/// task 1751: 要求の不備。status はそのまま HTTP の応答行に使う
/// (`400 Bad Request` など)。パースは成功しても要求として受け付けない
/// ものを、接続断ではなく 4xx で返すために型で持つ。
#[derive(Debug)]
pub struct ReqErr {
    pub status: &'static str,
    pub msg: String,
}

impl ReqErr {
    pub fn bad(msg: impl Into<String>) -> Self {
        Self {
            status: "400 Bad Request",
            msg: msg.into(),
        }
    }
    pub fn too_large(msg: impl Into<String>) -> Self {
        Self {
            status: "413 Payload Too Large",
            msg: msg.into(),
        }
    }
    pub fn head_too_large(msg: impl Into<String>) -> Self {
        Self {
            status: "431 Request Header Fields Too Large",
            msg: msg.into(),
        }
    }
    pub fn timeout(msg: impl Into<String>) -> Self {
        Self {
            status: "408 Request Timeout",
            msg: msg.into(),
        }
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: "500 Internal Server Error",
            msg: msg.into(),
        }
    }
}

impl std::fmt::Display for ReqErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.status, self.msg)
    }
}

impl std::error::Error for ReqErr {}

/// task 1751: 読み取りの失敗を HTTP の status へ寄せる。途中で切れた
/// 要求は接続断で黙って捨てずに 400、待ちの失敗は 408。
pub fn io_req_err(e: std::io::Error) -> ReqErr {
    match e.kind() {
        std::io::ErrorKind::UnexpectedEof => ReqErr::bad("要求が途中で切れた"),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => {
            ReqErr::timeout("読み取りがタイムアウトした")
        }
        _ => ReqErr::internal(format!("読み取りに失敗: {e}")),
    }
}

/// RFC 7230 の tchar (トークンに使える文字)。
pub fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// task 1751: 要求行を method / target / version に割る。
/// 空白が詰まった行・語数が 3 でない行・HTTP/1.x でない版は 400。
/// task 2101: 行内の CR も 400 (CRLF 偽装)。
pub fn parse_request_line(line: &str) -> Result<(String, String, String), ReqErr> {
    // task 2101: 行末は CRLF 1 個だけ。残った CR は偽装なので 400。
    let line = line.strip_suffix("\r\n").unwrap_or(line);
    if line.contains('\r') {
        return Err(ReqErr::bad("要求行に CR が混じっている"));
    }
    if line.is_empty() {
        return Err(ReqErr::bad("空の要求行"));
    }
    let parts: Vec<&str> = line.split(' ').collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty()) {
        return Err(ReqErr::bad(format!("要求行の形が壊れている: {line}")));
    }
    let (method, target, version) = (parts[0], parts[1], parts[2]);
    if !method.bytes().all(is_tchar) {
        return Err(ReqErr::bad(format!("メソッドに使えない文字: {method}")));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(ReqErr::bad(format!("未対応の HTTP 版: {version}")));
    }
    if target.is_empty() {
        return Err(ReqErr::bad("target が空"));
    }
    Ok((method.to_string(), target.to_string(), version.to_string()))
}

/// task 1751: ヘッダ行。名前は tchar のみ (空白を含む折り返し行は捨てずに 400 側へ)。
pub fn parse_header_line(line: &str) -> Option<(String, String)> {
    let (k, v) = line.split_once(':')?;
    let key = k.trim_end();
    if key.is_empty() || !key.bytes().all(is_tchar) {
        return None;
    }
    Some((key.to_ascii_lowercase(), v.trim().to_string()))
}

/// 1 行を上限付きで読む。EOF は `None`。
/// task 2101: 改行前に切れたら 400、上限に達しても改行が無ければ 431、
/// 行末が CRLF でなければ 400。
pub fn read_line_limited(
    r: &mut BufReader<TcpStream>,
    max: usize,
) -> Result<Option<Vec<u8>>, ReqErr> {
    let mut buf = Vec::new();
    let n = r
        .by_ref()
        .take(max as u64)
        .read_until(b'\n', &mut buf)
        .map_err(io_req_err)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.last() != Some(&b'\n') {
        if buf.len() >= max {
            return Err(ReqErr::head_too_large(format!(
                "行が長すぎる (上限 {max} バイト)"
            )));
        }
        return Err(ReqErr::bad("改行の前に切れた行"));
    }
    if buf.len() < 2 || &buf[buf.len() - 2..] != b"\r\n" {
        return Err(ReqErr::bad("行末が CRLF でない (bare LF)"));
    }
    Ok(Some(buf))
}

pub fn read_req(stream: &mut BufReader<TcpStream>) -> Result<Option<HttpReq>, ReqErr> {
    read_req_limited(stream, &ReqLimits::from_env())
}

pub fn read_req_limited(
    stream: &mut BufReader<TcpStream>,
    lim: &ReqLimits,
) -> Result<Option<HttpReq>, ReqErr> {
    let Some(raw) = read_line_limited(stream, lim.max_line)? else {
        return Ok(None);
    };
    let line = std::str::from_utf8(&raw).map_err(|_| ReqErr::bad("要求行が UTF-8 でない"))?;
    let (method, path, version) = parse_request_line(line)?;
    let mut content_length = 0usize;
    let mut content_length_set = false;
    let mut transfer_encoding_set = false;
    let mut headers: Vec<(String, String)> = Vec::new();
    loop {
        let Some(raw) = read_line_limited(stream, lim.max_line)? else {
            // ヘッダの途中で切れた (空行が来ないまま EOF)。
            return Err(ReqErr::bad("ヘッダの途中で切れた"));
        };
        let h = std::str::from_utf8(&raw).map_err(|_| ReqErr::bad("ヘッダ行が UTF-8 でない"))?;
        // task 2101: 行末の CRLF を 1 個だけ落とし、残った CR は 400。
        let h = h.strip_suffix("\r\n").unwrap_or(h);
        if h.contains('\r') {
            // 行内の CR は折り返し/分割の偽装になるので 400。
            return Err(ReqErr::bad("ヘッダ行に CR が混じっている"));
        }
        let h = h.trim_end_matches([' ', '\t']);
        if h.is_empty() {
            break;
        }
        if headers.len() >= lim.max_headers {
            return Err(ReqErr::head_too_large(format!(
                "ヘッダが多すぎる (上限 {} 本)",
                lim.max_headers
            )));
        }
        let Some((key, val)) = parse_header_line(h) else {
            return Err(ReqErr::bad(format!("ヘッダ行の形が壊れている: {h}")));
        };
        if key == "content-length" {
            // task 2101: `parse::<usize>` は先頭の `+` を通すので、数字だけを
            // 明示的に要求する (`+3` や `3, 3` は parser 間で解釈が割れる)。
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ReqErr::bad(format!("Content-Length が数でない: {val}")));
            }
            let n: usize = val
                .parse()
                .map_err(|_| ReqErr::bad(format!("Content-Length が範囲外: {val}")))?;
            if content_length_set && n != content_length {
                return Err(ReqErr::bad("Content-Length が食い違っている"));
            }
            content_length = n;
            content_length_set = true;
        }
        if key == "transfer-encoding" {
            transfer_encoding_set = true;
            if !val.eq_ignore_ascii_case("identity") {
                // chunked は実装していない。黙って空本文として扱うと壊れるので 400。
                return Err(ReqErr::bad(format!("未対応の Transfer-Encoding: {val}")));
            }
        }
        headers.push((key, val));
    }
    // task 2101: TE と CL の併用はどちらを信じるかが実装で割れる (smuggling)。
    if transfer_encoding_set && content_length_set {
        return Err(ReqErr::bad(
            "Transfer-Encoding と Content-Length が併用されている",
        ));
    }
    // RFC 7230 5.4: HTTP/1.1 は Host 必須 (空値も不可)。
    let has_host = headers.iter().any(|(k, v)| k == "host" && !v.is_empty());
    if version == "HTTP/1.1" && !has_host {
        return Err(ReqErr::bad("HTTP/1.1 なのに Host が無い"));
    }
    if content_length > lim.max_body {
        // 割り当てる前に弾く (ここで vec! すると OOM になる)。
        return Err(ReqErr::too_large(format!(
            "本文が大きすぎる: {content_length} バイト (上限 {} バイト)",
            lim.max_body
        )));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        stream.read_exact(&mut body).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                ReqErr::bad(format!(
                    "本文が途中で切れた ({content_length} バイトの宣言)"
                ))
            } else {
                io_req_err(e)
            }
        })?;
    }
    Ok(Some(HttpReq {
        method,
        path,
        headers,
        body,
    }))
}
