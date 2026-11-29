//! Task 2101: serve-flash の HTTP/1.x 要求 parser の framing / smuggling 監査。
//!
//! 対象は `src/serve_flash_http.rs` (task 2101 で `serve_flash.rs` から出した
//! 要求行・ヘッダ・本文の読み取り)。denno-cli は bin クレートなので、
//! `tests/flash_batch_edge_1606.rs` などと同じく `#[path]` で実ファイルを
//! 取り込み、実装そのものを叩く。
//!
//! 固定する契約 (すべて fail-closed):
//!
//! 1. Content-Length の重複は同じ値だけ許し、食い違いは 400。
//! 2. Content-Length は ASCII 数字のみ。`+3` / `-1` / `3, 3` / `0x10` は 400。
//! 3. Transfer-Encoding と Content-Length の併用は 400 (どちらを信じるかが
//!    実装で割れる = smuggling)。未対応の transfer coding も 400。
//! 4. 行末は CRLF のみ (bare LF は 400)、行内の CR も 400。
//! 5. 上限超えの要求行 / ヘッダ行 / ヘッダ本数は 431、本文長は割り当て前に 413。
//! 6. 0 バイト接続は `Ok(None)`、部分 EOF (改行前・本文不足) は 400。
//! 7. どの壊れ方でも panic せず、応答メッセージに内部パスを漏らさない。
//!
//! 数値経路 (decode / 推論) には触れない。

#[allow(dead_code)]
#[path = "../src/serve_flash_http.rs"]
mod http_req;

use std::io::Write;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use http_req::{
    read_req, read_req_limited, HttpReq, ReqErr, ReqLimits, DEFAULT_MAX_HEADERS, DEFAULT_MAX_LINE,
};

/// ハング検出用の粗い上限 (ベンチマークではない)。
const HANG_GUARD: Duration = Duration::from_secs(5);

fn loopback() -> (TcpStream, TcpStream) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let cli = TcpStream::connect(addr).unwrap();
    let (srv, _) = l.accept().unwrap();
    cli.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    // 応答を待たないので、読み手側にも上限を置いてハングを 408 に落とす。
    srv.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    (srv, cli)
}

fn lim() -> ReqLimits {
    ReqLimits::fixed(DEFAULT_MAX_LINE, DEFAULT_MAX_HEADERS, 1024)
}

/// 1 本の接続で raw を書き、parser を 1 回回す。
fn read_limited(raw: &[u8], l: &ReqLimits) -> Result<Option<HttpReq>, ReqErr> {
    let (srv, mut cli) = loopback();
    cli.write_all(raw).unwrap();
    cli.flush().unwrap();
    // 書き切ったら EOF にする (本文不足・改行前切れを決定的にする)。
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    read_req_limited(&mut r, l)
}

fn expect_err(raw: &[u8], want: &str) {
    let e = read_limited(raw, &lim()).expect_err("拒否されるはず");
    assert_eq!(e.status, want, "{raw:?} -> {e}");
}

// ---------------------------------------------------------------------------
// Content-Length
// ---------------------------------------------------------------------------

/// 食い違う重複は 400 (どちらの順でも)。同じ値の重複は RFC 7230 の範囲で許す。
#[test]
fn duplicate_content_length_must_agree() {
    for raw in [
        &b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd"[..],
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 4\r\nContent-Length: 3\r\n\r\nabcd",
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 0\r\nContent-Length: 1\r\n\r\nx",
        // 3 本目だけ違う。
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nxx",
    ] {
        expect_err(raw, "400 Bad Request");
    }

    let ok = read_limited(
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 3\r\nContent-Length: 3\r\n\r\nabc",
        &lim(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(ok.body, b"abc");
}

/// 数字以外 (符号・空白区切り・16 進・小数・リスト形式) は 400。
#[test]
fn content_length_must_be_plain_ascii_digits() {
    for v in [
        "",
        "abc",
        "3x",
        "x3",
        "-1",
        "+3",
        "3 3",
        "3, 3",
        "0x10",
        "1e3",
        "3.0",
        "--3",
        "٣",
        "³",
        "999999999999999999999999999999999999999",
    ] {
        let raw = format!("POST / HTTP/1.1\r\nHost: h\r\nContent-Length: {v}\r\n\r\n");
        expect_err(raw.as_bytes(), "400 Bad Request");
    }
    // 0 は正しい (本文なし)。
    let ok = read_limited(
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 0\r\n\r\n",
        &lim(),
    )
    .unwrap()
    .unwrap();
    assert!(ok.body.is_empty());
}

/// 上限超えの宣言は本文を割り当てる前に 413 で返る (有界時間)。
#[test]
fn oversized_content_length_is_413_before_allocating() {
    let l = ReqLimits::fixed(DEFAULT_MAX_LINE, DEFAULT_MAX_HEADERS, 64);
    let t = Instant::now();
    for v in ["65", "4294967296", "18446744073709551615"] {
        let raw = format!("POST /v1/messages HTTP/1.1\r\nHost: h\r\nContent-Length: {v}\r\n\r\n");
        let e = read_limited(raw.as_bytes(), &l).expect_err("413 になるはず");
        assert_eq!(e.status, "413 Payload Too Large", "{v} -> {e}");
        assert!(e.msg.contains(v), "{v} -> {e}");
    }
    assert!(t.elapsed() < HANG_GUARD, "413 判定が遅すぎる");
    // 上限ちょうどは通る。
    let (srv, mut cli) = loopback();
    cli.write_all(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 64\r\n\r\n")
        .unwrap();
    cli.write_all(&[b'x'; 64]).unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let ok = read_req_limited(&mut r, &l).unwrap().unwrap();
    assert_eq!(ok.body.len(), 64);
}

// ---------------------------------------------------------------------------
// Transfer-Encoding
// ---------------------------------------------------------------------------

/// TE と CL の併用は 400 (順序を問わない)。未対応の coding も 400。
#[test]
fn transfer_encoding_conflicts_are_rejected() {
    for raw in [
        // chunked + CL (両順序)
        &b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\nhello"[..],
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\nhello",
        // identity でも CL との併用は曖昧なので 400。
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\nContent-Length: 0\r\n\r\n",
        // 未対応の coding (大文字小文字・複数指定)
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: CHUNKED\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity, chunked\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding:\r\n\r\n",
    ] {
        expect_err(raw, "400 Bad Request");
    }
    // identity 単独 (CL なし) は従来どおり通す。
    let ok = read_limited(
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\n\r\n",
        &lim(),
    )
    .unwrap()
    .unwrap();
    assert!(ok.body.is_empty());
}

// ---------------------------------------------------------------------------
// 改行・CR の偽装
// ---------------------------------------------------------------------------

/// bare LF (CRLF でない行末) は 400。要求行・ヘッダ行のどちらでも同じ。
#[test]
fn bare_lf_line_endings_are_rejected() {
    for raw in [
        &b"GET / HTTP/1.1\nHost: h\r\n\r\n"[..],
        b"GET / HTTP/1.1\r\nHost: h\n\r\n",
        b"GET / HTTP/1.1\r\nHost: h\r\n\n",
        b"GET / HTTP/1.1\r\nHost: h\r\nX: 1\n\r\n",
    ] {
        expect_err(raw, "400 Bad Request");
    }
    // CRLF だけなら通る。
    let ok = read_limited(b"GET / HTTP/1.1\r\nHost: h\r\nX: 1\r\n\r\n", &lim())
        .unwrap()
        .unwrap();
    assert_eq!(ok.header("x"), Some("1"));
}

/// 行内に混じった CR は 400 (ヘッダ分割・要求行の偽装)。
#[test]
fn embedded_carriage_return_is_rejected() {
    for raw in [
        // ヘッダ値の中で CR だけ改行に見せる (CRLF 終端は保つ)。
        &b"GET / HTTP/1.1\r\nHost: h\r\nX: a\rY: b\r\n\r\n"[..],
        b"GET / HTTP/1.1\r\nHost: h\r\nX: a\r\r\n\r\n",
        // 要求行の中の CR。
        b"GET /a\rb HTTP/1.1\r\nHost: h\r\n\r\n",
    ] {
        expect_err(raw, "400 Bad Request");
    }
}

// ---------------------------------------------------------------------------
// 上限
// ---------------------------------------------------------------------------

/// 要求行 / ヘッダ行 / ヘッダ本数の上限は 431、ちょうどは通る。
#[test]
fn oversized_head_is_431() {
    // 改行の無い 9000 バイトの要求行。
    let mut raw = b"GET /".to_vec();
    raw.extend(std::iter::repeat(b'a').take(DEFAULT_MAX_LINE));
    expect_err(&raw, "431 Request Header Fields Too Large");

    // 上限 32 バイトで、改行前に 40 バイトのヘッダ行。
    let long_line = ReqLimits::fixed(32, DEFAULT_MAX_HEADERS, 1024);
    let mut raw = b"GET / HTTP/1.1\r\nHost: h\r\nX: ".to_vec();
    raw.extend(std::iter::repeat(b'a').take(40));
    raw.extend_from_slice(b"\r\n\r\n");
    let e = read_limited(&raw, &long_line).expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large");

    // 上限 2 本に 3 本目を足す。
    let few = ReqLimits::fixed(DEFAULT_MAX_LINE, 2, 1024);
    let e = read_limited(b"GET / HTTP/1.1\r\nHost: h\r\nA: 1\r\nB: 2\r\n\r\n", &few)
        .expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large");

    // 行長ちょうど (16 バイト = 要求行 + CRLF) は通る。
    let exact = ReqLimits::fixed(16, DEFAULT_MAX_HEADERS, 1024);
    let ok = read_limited(b"GET / HTTP/1.0\r\n\r\n", &exact)
        .unwrap()
        .unwrap();
    assert_eq!(ok.path, "/");
}

// ---------------------------------------------------------------------------
// 部分 EOF
// ---------------------------------------------------------------------------

/// 0 バイトで閉じた接続はエラーではなく `None` (黙って閉じる)。
#[test]
fn zero_byte_connection_is_none() {
    let (srv, cli) = loopback();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    assert!(read_req_limited(&mut r, &lim()).unwrap().is_none());
}

/// 改行前 / ヘッダ途中 / 本文途中で切れたら 400 (431 ではない)。
#[test]
fn partial_eof_is_400_not_431() {
    // 要求行が改行前に切れる (上限には届いていない)。
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET / HTT").unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let e = read_req_limited(&mut r, &lim()).expect_err("400 になるはず");
    assert_eq!(e.status, "400 Bad Request", "{e}");
    assert!(!e.msg.contains("長すぎる"), "{e}");

    // ヘッダの途中で EOF。
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET / HTTP/1.1\r\nHost: h\r\n").unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let e = read_req_limited(&mut r, &lim()).expect_err("400 になるはず");
    assert_eq!(e.status, "400 Bad Request");

    // Content-Length より短い本文で EOF。
    let (srv, mut cli) = loopback();
    cli.write_all(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 10\r\n\r\nabcd")
        .unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let e = read_req_limited(&mut r, &lim()).expect_err("400 になるはず");
    assert_eq!(e.status, "400 Bad Request");
    assert!(e.msg.contains("本文"), "{e}");
}

// ---------------------------------------------------------------------------
// 正常系 (既存の挙動を壊していないこと)
// ---------------------------------------------------------------------------

/// 本文は宣言長だけ読み、2 本目 (pipeline) はその続きから読める。
#[test]
fn body_is_read_exactly_and_pipeline_survives() {
    let (srv, mut cli) = loopback();
    cli.write_all(
        b"POST /v1/messages HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\nhello\
          GET /health HTTP/1.1\r\nHost: h\r\n\r\n",
    )
    .unwrap();
    cli.flush().unwrap();
    let mut r = std::io::BufReader::new(srv);
    let first = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(first.body, b"hello");
    let second = read_req_limited(&mut r, &lim()).unwrap().unwrap();
    assert_eq!(second.method, "GET");
    assert_eq!(second.path, "/health");
}

// ---------------------------------------------------------------------------
// fail-closed の総当たり
// ---------------------------------------------------------------------------

/// 壊れた入力の総当たりで、panic せず、必ず 4xx/5xx か `None` に閉じ、
/// 応答メッセージに内部パスを漏らさない。
#[test]
fn malformed_inputs_fail_closed_without_leaking_paths() {
    let mut cases: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\r\n".to_vec(),
        b"\n".to_vec(),
        b"\r".to_vec(),
        b" \r\n\r\n".to_vec(),
        b"GET\r\n\r\n".to_vec(),
        b"GET /\r\n\r\n".to_vec(),
        b"GET / HTTP/1.1\r\n\r\n".to_vec(),
        b"GET / HTTP/1.1\r\nHost:\r\n\r\n".to_vec(),
        b"GET / HTTP/9.9\r\nHost: h\r\n\r\n".to_vec(),
        b"GET  / HTTP/1.1\r\nHost: h\r\n\r\n".to_vec(),
        b"GE\x01T / HTTP/1.1\r\nHost: h\r\n\r\n".to_vec(),
        b"GET /\xff HTTP/1.1\r\nHost: h\r\n\r\n".to_vec(),
        b"GET / HTTP/1.1\r\nHost: \xff\r\n\r\n".to_vec(),
        b"GET / HTTP/1.1\r\nHost: h\r\nno-colon\r\n\r\n".to_vec(),
        b"GET / HTTP/1.1\r\nHost: h\r\nBad Name: v\r\n\r\n".to_vec(),
        b"GET / HTTP/1.1\r\nHost: h\r\n: v\r\n\r\n".to_vec(),
        b"GET / HTTP/1.1\r\nHost: h\r\nX: \x00\r\n\r\n".to_vec(),
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab".to_vec(),
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".to_vec(),
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 18446744073709551615\r\n\r\n".to_vec(),
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: -1\r\n\r\n".to_vec(),
        // 100 本を超えるヘッダ。
        {
            let mut v = b"GET / HTTP/1.1\r\nHost: h\r\n".to_vec();
            for i in 0..(DEFAULT_MAX_HEADERS + 5) {
                v.extend_from_slice(format!("X-{i}: v\r\n").as_bytes());
            }
            v.extend_from_slice(b"\r\n");
            v
        },
        // 改行の無い長い行。
        std::iter::repeat(b'a').take(DEFAULT_MAX_LINE * 2).collect(),
        // NUL と制御文字の羅列。
        (0u8..=31).collect(),
    ];
    // 全バイト 0x00..=0x7f を 1 本ずつ要求行に置く。
    for b in 0u8..=0x7f {
        let mut v = b"G".to_vec();
        v.push(b);
        v.extend_from_slice(b"T / HTTP/1.1\r\nHost: h\r\n\r\n");
        cases.push(v);
    }

    let t = Instant::now();
    for raw in &cases {
        match read_limited(raw, &lim()) {
            Ok(_) => {}
            Err(e) => {
                assert!(
                    e.status.starts_with('4') || e.status.starts_with('5'),
                    "{raw:?} -> {e}"
                );
                let msg = format!("{e} {}", e.msg);
                for bad in ["/home/", "/work/", "src/", "denno-dev", "0x"] {
                    assert!(!msg.contains(bad), "{raw:?} -> {msg}");
                }
            }
        }
    }
    assert!(t.elapsed() < HANG_GUARD, "総当たりが遅すぎる");
}

/// 環境変数の上限は正の整数だけを受け、0 / 負 / typo / 未設定は既定へ落ちる。
/// (このテストだけが env を触る。他のテストは `ReqLimits::fixed` を使う。)
#[test]
fn env_limits_parse_positive_ints_only() {
    use http_req::{
        DEFAULT_MAX_BODY, DEFAULT_MAX_HEADERS, DEFAULT_MAX_LINE, ENV_MAX_BODY, ENV_MAX_HEADERS,
        ENV_MAX_LINE,
    };

    for (k, v) in [
        (ENV_MAX_LINE, "4096"),
        (ENV_MAX_HEADERS, "7"),
        (ENV_MAX_BODY, "1000"),
    ] {
        std::env::set_var(k, v);
    }
    let l = ReqLimits::from_env();
    assert_eq!((l.max_line, l.max_headers, l.max_body), (4096, 7, 1000));

    // 0 / 負 / 非数 / 空白は既定 (env_usize は trim してから読む)。
    for v in ["0", "-5", "abc", "", "  "] {
        for (k, dflt, pick) in [
            (ENV_MAX_LINE, DEFAULT_MAX_LINE, 0usize),
            (ENV_MAX_HEADERS, DEFAULT_MAX_HEADERS, 1),
            (ENV_MAX_BODY, DEFAULT_MAX_BODY, 2),
        ] {
            std::env::set_var(k, v);
            let l = ReqLimits::from_env();
            let got = [l.max_line, l.max_headers, l.max_body][pick];
            assert_eq!(got, dflt, "{k}={v:?}");
        }
    }

    for k in [ENV_MAX_LINE, ENV_MAX_HEADERS, ENV_MAX_BODY] {
        std::env::remove_var(k);
    }
    let l = ReqLimits::from_env();
    assert_eq!(
        (l.max_line, l.max_headers, l.max_body),
        (DEFAULT_MAX_LINE, DEFAULT_MAX_HEADERS, DEFAULT_MAX_BODY)
    );
}

/// 本番の入口 `read_req` (env の上限を読む方) も同じ経路を通る。
#[test]
fn read_req_entry_point_uses_env_limits() {
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET /health HTTP/1.1\r\nHost: h\r\n\r\n")
        .unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let req = read_req(&mut r).unwrap().unwrap();
    assert_eq!(req.method, "GET");
    assert_eq!(req.path, "/health");
    // 壊れた要求も同じ入口で 400。
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET /health HTTP/1.1\n\n").unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    assert_eq!(read_req(&mut r).unwrap_err().status, "400 Bad Request");
}

/// 正常な要求が上の総当たりに巻き込まれて壊れていないこと。
#[test]
fn well_formed_requests_still_parse() {
    let ok = read_limited(
        b"POST /v1/messages HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\nX-Test: 1\r\n\r\nhello",
        &lim(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(ok.method, "POST");
    assert_eq!(ok.path, "/v1/messages");
    assert_eq!(ok.header("host"), Some("h"));
    assert_eq!(ok.header("x-test"), Some("1"));
    assert_eq!(ok.body, b"hello");
}
