//! Task 2471: serve-flash の HTTP/1.1 keep-alive / pipelining / Connection: close 監査。
//!
//! 対象は `src/serve_flash_http.rs` (要求の読み取り) と、応答ヘッダを作る
//! `src/serve_flash_admin.rs` の `response_head` / `admin_head`。denno-cli は
//! bin クレートなので `serve_flash_http_audit_2101.rs` と同じく `#[path]` で
//! 実ファイルを取り込み、実装そのものを叩く (モデル不要)。
//!
//! 固定する契約 (現状の実装の事実):
//!
//! 1. `Connection` は **解釈しない**。`close` / `keep-alive` / 未知トークン /
//!    重複 / 大小混在のどれも 400 にせず、小文字名・trim 済み値でそのまま保持する。
//! 2. 応答は常に `HTTP/1.1 ...` + `Connection: close` を 1 本だけ持ち、
//!    クライアントが `keep-alive` を要求しても接続は 1 要求で閉じる。
//! 3. HTTP/1.0 は Host 不要 (既定 close)、HTTP/1.1 は Host 必須 (既定 keep-alive)。
//!    Host の有無以外に版で挙動は変えない。
//! 4. 1 接続 1 要求。パーサは 1 回の呼び出しで 1 要求だけ消費し、後続の
//!    パイプライン要求や余分なバイトは本文に混ぜない (サーバは読まずに閉じる)。
//! 5. 要求の途中で EOF したら 400、待ちがタイムアウトしたら 408、
//!    要求の間の正常な EOF は `Ok(None)` (アイドル keep-alive の切断は正常)。
//! 6. 1 バイトずつ遅れて届く要求も、まとめて届く要求と同じ結果になる。
//!
//! 数値経路 (decode / 推論) には触れない。

#[allow(dead_code)]
#[path = "../src/serve_flash_admin.rs"]
mod admin_route;
#[allow(dead_code)]
#[path = "../src/serve_flash_http.rs"]
mod http_req;

use std::io::Write;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::Duration;

use admin_route::{admin_head, response_head};
use http_req::{
    read_req, read_req_limited, HttpReq, ReqErr, ReqLimits, DEFAULT_MAX_HEADERS, DEFAULT_MAX_LINE,
};

/// ハング検出用の粗い上限 (ベンチマークではない)。
const HANG_GUARD: Duration = Duration::from_secs(5);

/// 読み手の待ち上限。遅い drip はこれより十分速く、停止はこれで 408 に落ちる。
const READ_TIMEOUT: Duration = Duration::from_millis(400);

fn loopback() -> (TcpStream, TcpStream) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let cli = TcpStream::connect(addr).unwrap();
    let (srv, _) = l.accept().unwrap();
    cli.set_read_timeout(Some(READ_TIMEOUT)).unwrap();
    srv.set_read_timeout(Some(READ_TIMEOUT)).unwrap();
    (srv, cli)
}

fn lim() -> ReqLimits {
    ReqLimits::fixed(DEFAULT_MAX_LINE, DEFAULT_MAX_HEADERS, 1024)
}

/// 1 本の接続で raw を書き切って half-close し、parser を 1 回回す。
fn read_limited(raw: &[u8], l: &ReqLimits) -> Result<Option<HttpReq>, ReqErr> {
    let (srv, mut cli) = loopback();
    cli.write_all(raw).unwrap();
    cli.flush().unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    read_req_limited(&mut r, l)
}

/// 正常に 1 要求読めることを確かめる。
fn expect_ok(raw: &[u8]) -> HttpReq {
    read_limited(raw, &lim())
        .unwrap_or_else(|e| panic!("通るはず: {raw:?} -> {e}"))
        .unwrap_or_else(|| panic!("要求が無い: {raw:?}"))
}

fn expect_err(raw: &[u8], want: &str) -> ReqErr {
    let e = read_limited(raw, &lim()).expect_err("拒否されるはず");
    assert_eq!(e.status, want, "{raw:?} -> {e}");
    e
}

/// 応答ヘッダ塊の `Connection` 行 (名前は大小無視)。
fn connection_lines(head: &str) -> Vec<String> {
    head.split("\r\n")
        .filter(|l| {
            l.split_once(':')
                .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("connection"))
        })
        .map(|l| l.to_string())
        .collect()
}

// ---------------------------------------------------------------------------
// Connection ヘッダの受理と保持
// ---------------------------------------------------------------------------

/// `Connection: close` は受け付け、小文字名・trim 済み値で保持する。
#[test]
fn connection_close_is_accepted_and_preserved() {
    let req = expect_ok(b"GET /health HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n");
    assert_eq!(req.header("connection"), Some("close"));
    assert_eq!(req.method, "GET");
    assert_eq!(req.path, "/health");
}

/// `Connection: keep-alive` も 400 にしない (パーサは解釈しない)。
/// 値の大小はそのまま、名前だけ小文字に落ちる。
#[test]
fn connection_keep_alive_is_accepted_verbatim() {
    let req = expect_ok(b"GET /health HTTP/1.1\r\nHost: h\r\nCoNnEcTiOn: Keep-Alive\r\n\r\n");
    assert_eq!(req.header("connection"), Some("Keep-Alive"));
    assert!(
        req.headers.iter().any(|(k, _)| k == "connection"),
        "名前は小文字で保持する"
    );
}

/// トークン列・未知トークン・空値も受理し、値はそのまま (結合しない)。
#[test]
fn connection_tokens_are_not_interpreted() {
    for v in [
        "keep-alive, Upgrade",
        "close, keep-alive",
        "Upgrade",
        "keep-alive,keep-alive",
        "x-unknown-token",
        "",
    ] {
        let raw = format!("GET / HTTP/1.1\r\nHost: h\r\nConnection: {v}\r\n\r\n");
        let req = expect_ok(raw.as_bytes());
        assert_eq!(req.header("connection"), Some(v), "{v:?}");
    }
}

/// 重複した Connection は畳まずに順序どおり残す (`header()` は先頭を返す)。
#[test]
fn duplicate_connection_headers_are_kept_in_order() {
    let req = expect_ok(
        b"GET / HTTP/1.1\r\nHost: h\r\nConnection: keep-alive\r\nConnection: close\r\n\r\n",
    );
    let vals: Vec<&str> = req
        .headers
        .iter()
        .filter(|(k, _)| k == "connection")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(vals, ["keep-alive", "close"]);
    assert_eq!(req.header("connection"), Some("keep-alive"));
}

// ---------------------------------------------------------------------------
// HTTP/1.0 と HTTP/1.1 の既定
// ---------------------------------------------------------------------------

/// HTTP/1.0 は Host 不要 (既定 close)。Connection 無しでも keep-alive でも通る。
#[test]
fn http10_defaults_to_close_and_needs_no_host() {
    let req = expect_ok(b"GET /health HTTP/1.0\r\n\r\n");
    assert_eq!(req.header("connection"), None);
    assert_eq!(req.header("host"), None);

    let req = expect_ok(b"GET /health HTTP/1.0\r\nConnection: keep-alive\r\n\r\n");
    assert_eq!(req.header("connection"), Some("keep-alive"));
}

/// HTTP/1.1 は Host 必須。Connection 無し (既定 keep-alive) でも通るが、
/// 応答側は常に close を宣言する。
#[test]
fn http11_requires_host_and_defaults_to_keep_alive() {
    expect_err(b"GET /health HTTP/1.1\r\n\r\n", "400 Bad Request");
    expect_err(b"GET /health HTTP/1.1\r\nHost:\r\n\r\n", "400 Bad Request");

    let req = expect_ok(b"GET /health HTTP/1.1\r\nHost: h\r\n\r\n");
    assert_eq!(req.header("connection"), None);
    assert_eq!(req.header("host"), Some("h"));
}

// ---------------------------------------------------------------------------
// 応答側: 常に Connection: close
// ---------------------------------------------------------------------------

/// 応答ヘッダは HTTP/1.1 行 + `Connection: close` をちょうど 1 本。
/// 要求が keep-alive でも応答は close なので、接続は 1 要求で閉じる。
#[test]
fn every_response_declares_exactly_one_connection_close() {
    for head in [
        response_head("200 OK", "application/json", "Content-Length: 2\r\n"),
        admin_head("404 Not Found", "application/json", "Content-Length: 2\r\n"),
        response_head("200 OK", "text/event-stream", ""),
        response_head("500 Internal Server Error", "text/plain; charset=utf-8", ""),
    ] {
        assert!(head.starts_with("HTTP/1.1 "), "{head:?}");
        assert!(head.ends_with("\r\n\r\n"), "{head:?}");
        let lines = connection_lines(&head);
        assert_eq!(lines.len(), 1, "Connection は 1 本だけ: {head:?}");
        assert_eq!(lines[0], "Connection: close", "{head:?}");
        assert!(
            !head.to_ascii_lowercase().contains("keep-alive"),
            "応答で keep-alive を約束しない: {head:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// pipelining: 1 接続 1 要求
// ---------------------------------------------------------------------------

/// 2 要求をまとめて送っても、1 回の `read_req` は 1 要求だけ消費する。
/// 残りはバッファに残り、2 回目の呼び出しで次の要求として読める
/// (サーバは 1 回で閉じるので 2 本目は応答しない = 取り違えない)。
#[test]
fn pipelined_requests_are_consumed_one_at_a_time() {
    let (srv, mut cli) = loopback();
    cli.write_all(
        b"GET /one HTTP/1.1\r\nHost: h\r\n\r\nGET /two HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let first = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(first.path, "/one");
    assert_eq!(first.header("connection"), None);
    let second = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(second.path, "/two");
    assert_eq!(second.header("connection"), Some("close"));
}

/// 本文の後ろに次要求が続いても、本文は Content-Length ちょうどで切る。
#[test]
fn pipelined_bytes_do_not_leak_into_body() {
    let (srv, mut cli) = loopback();
    cli.write_all(
        b"POST /one HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\nhelloGET /two HTTP/1.1\r\nHost: h\r\n\r\n",
    )
    .unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let first = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(first.body, b"hello");
    let second = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(second.method, "GET");
    assert_eq!(second.path, "/two");
    assert!(second.body.is_empty());
}

/// 1 本目の後ろの壊れたバイト列は 1 本目の結果に影響しない (2 回目で 400)。
#[test]
fn trailing_garbage_after_first_request_does_not_affect_it() {
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET /one HTTP/1.1\r\nHost: h\r\n\r\n\x00\x01garbage\r\n")
        .unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let first = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(first.path, "/one");
    let e = read_req_limited(&mut r, &lim()).expect_err("2 本目は壊れている");
    assert_eq!(e.status, "400 Bad Request", "{e}");
}

/// 要求の間の正常な EOF (アイドルの keep-alive 接続を閉じた) は `Ok(None)`。
/// 途中 EOF の 400 と区別する。
#[test]
fn clean_eof_between_requests_is_none() {
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET /one HTTP/1.1\r\nHost: h\r\n\r\n")
        .unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let first = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(first.path, "/one");
    cli.shutdown(Shutdown::Write).unwrap();
    assert!(
        read_req_limited(&mut r, &lim()).unwrap().is_none(),
        "要求の間の EOF は Ok(None)"
    );
}

// ---------------------------------------------------------------------------
// 部分読み・遅い読み
// ---------------------------------------------------------------------------

/// 1 バイトずつ遅れて届く要求も、まとめて届く要求と同じ結果になる。
#[test]
fn byte_at_a_time_request_parses_identically() {
    let raw = b"POST /slow?q=1 HTTP/1.1\r\nHost: h\r\nConnection: keep-alive\r\nContent-Length: 4\r\n\r\nbody";
    let (srv, mut cli) = loopback();
    for b in raw.iter() {
        cli.write_all(std::slice::from_ref(b)).unwrap();
        cli.flush().unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let req = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(req.method, "POST");
    assert_eq!(req.path, "/slow?q=1");
    assert_eq!(req.header("connection"), Some("keep-alive"));
    assert_eq!(req.body, b"body");
}

/// ヘッダと本文が別々の write に分かれても (境界が途中でも) 読める。
#[test]
fn body_split_across_writes_parses() {
    let (srv, mut cli) = loopback();
    cli.write_all(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 6\r\n")
        .unwrap();
    cli.flush().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    cli.write_all(b"\r\nab").unwrap();
    cli.flush().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    cli.write_all(b"cdef").unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let req = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(req.body, b"abcdef");
}

/// 要求が途中で止まったまま (タイムアウト) なら 408。400 でも 500 でもない。
#[test]
fn stalled_request_is_408_not_400() {
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET /health HTTP/1.1\r\nHost: h\r\nX-Partial: ")
        .unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let e = read_req_limited(&mut r, &lim()).expect_err("タイムアウトするはず");
    assert_eq!(e.status, "408 Request Timeout", "{e}");
    assert!(e.msg.contains("タイムアウト"), "{e}");
    drop(cli);
}

/// 本文の途中で EOF したら 400 (宣言バイト数に満たない)。
#[test]
fn truncated_body_is_400() {
    let e = expect_err(
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 10\r\n\r\nabcd",
        "400 Bad Request",
    );
    assert!(e.msg.contains("途中で切れた"), "{e}");
}

/// 要求を書き切って half-close する (Connection: close 相当) のは正常。
#[test]
fn half_close_after_complete_request_is_ok() {
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET /health HTTP/1.1\r\nHost: h\r\nConnection: close\r\n\r\n")
        .unwrap();
    cli.flush().unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let req = read_req(&mut r).unwrap().unwrap();
    assert_eq!(req.path, "/health");
    assert_eq!(req.header("connection"), Some("close"));
}

/// 読み取り全体がハングしない (上のテスト群の上限)。
#[test]
fn audit_stays_bounded() {
    let t = std::time::Instant::now();
    let _ = read_limited(b"GET / HTTP/1.1\r\nHost: h\r\n\r\n", &lim());
    assert!(t.elapsed() < HANG_GUARD, "読み取りが遅すぎる");
}
