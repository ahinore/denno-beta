//! Task 2951: serve-flash の HTTP/1.x 要求 parser の malformed-line / ヘッダ本数
//! 監査と、決定論的 PRNG による 500 ケースの raw-bytes fuzz。
//!
//! 対象は `src/serve_flash_http.rs` (task 2101 で `serve_flash.rs` から出した
//! 要求行・ヘッダ・本文の読み取り)。denno-cli は bin クレートなので、
//! `tests/serve_flash_http_audit_2101.rs` と同じく `#[path]` で実ファイルを
//! 取り込み、実装そのものを叩く。
//!
//! このファイルが固定するもの:
//!
//! 1. 特定の壊れ方 (要求行の途中 EOF / HTTP 版の欠落 / bare LF と CRLF の差 /
//!    Content-Length の重複 / Transfer-Encoding と Content-Length の併用 /
//!    負の Content-Length / ヘッダ本数の上限超え) が fail-closed であること。
//! 2. 固定 seed の PRNG で作った 500 本の raw バイト列を parser に通し、
//!    panic が 0 件で、確保するメモリ (本文長・ヘッダ本数・行長) が上限で
//!    有界であること。
//!
//! 数値経路 (decode / 推論) には触れない。ポート 8098 は使わない
//! (loopback の ephemeral port だけ)。

#[allow(dead_code)]
#[path = "../src/serve_flash_http.rs"]
mod http_req;

use std::io::Write;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use http_req::{read_req_limited, HttpReq, ReqErr, ReqLimits};

/// ハング検出用の粗い上限 (ベンチマークではない)。
const HANG_GUARD: Duration = Duration::from_secs(10);

/// fuzz の上限。小さく取って、確保量が有界であることを構造的に確かめる。
const FUZZ_MAX_LINE: usize = 512;
const FUZZ_MAX_HEADERS: usize = 8;
const FUZZ_MAX_BODY: usize = 2048;

fn loopback() -> (TcpStream, TcpStream) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let cli = TcpStream::connect(addr).unwrap();
    let (srv, _) = l.accept().unwrap();
    cli.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    srv.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    (srv, cli)
}

fn lim() -> ReqLimits {
    ReqLimits::fixed(FUZZ_MAX_LINE, FUZZ_MAX_HEADERS, FUZZ_MAX_BODY)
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
// 1. 特定の壊れ方
// ---------------------------------------------------------------------------

/// 要求行が改行前に切れたら 400 (431 ではない)。
#[test]
fn truncated_request_line_is_400() {
    for raw in [
        &b"GET / HTT"[..],
        b"GET",
        b"GET /",
        b"POST /v1/messages HTTP/1.",
        b"G",
    ] {
        let e = read_limited(raw, &lim()).expect_err("400 になるはず");
        assert_eq!(e.status, "400 Bad Request", "{raw:?} -> {e}");
        assert!(!e.msg.contains("長すぎる"), "{raw:?} -> {e}");
    }
    // 空接続はエラーではなく None。
    assert!(read_limited(b"", &lim()).unwrap().is_none());
}

/// HTTP 版の欠落・空・別物は 400。HTTP/1.0 と HTTP/1.1 だけ通す。
#[test]
fn missing_or_wrong_http_version_is_400() {
    for raw in [
        // 語数が 2 (版が無い)
        &b"GET /\r\n\r\n"[..],
        // 版が空 (末尾空白)
        b"GET / \r\n\r\n",
        // 版が壊れている
        b"GET / HTTP/1\r\n\r\n",
        b"GET / HTTP/1.1x\r\n\r\n",
        b"GET / HTTP/2\r\n\r\n",
        b"GET / HTTP/1.10\r\n\r\n",
        b"GET / http/1.1\r\n\r\n",
        b"GET / HTTP/1.1 \r\n\r\n",
    ] {
        expect_err(raw, "400 Bad Request");
    }
    // 正しい版は通る (Host を付ける)。
    for raw in [
        &b"GET / HTTP/1.1\r\nHost: h\r\n\r\n"[..],
        b"GET / HTTP/1.0\r\n\r\n",
    ] {
        let ok = read_limited(raw, &lim()).unwrap().unwrap();
        assert_eq!(ok.path, "/");
    }
}

/// bare LF (CRLF でない行末) は 400、CRLF は通る。要求行・ヘッダ行の両方。
#[test]
fn bare_lf_vs_crlf() {
    for raw in [
        &b"GET / HTTP/1.1\nHost: h\r\n\r\n"[..],
        b"GET / HTTP/1.1\r\nHost: h\n\r\n",
        b"GET / HTTP/1.1\r\nHost: h\r\n\n",
        b"GET / HTTP/1.1\r\nHost: h\r\nX: 1\n\r\n",
        // 要求行の終端が CR のみ
        b"GET / HTTP/1.1\rHost: h\r\n\r\n",
    ] {
        expect_err(raw, "400 Bad Request");
    }
    let ok = read_limited(b"GET / HTTP/1.1\r\nHost: h\r\nX: 1\r\n\r\n", &lim())
        .unwrap()
        .unwrap();
    assert_eq!(ok.header("host"), Some("h"));
    assert_eq!(ok.header("x"), Some("1"));
}

/// Content-Length の重複は同じ値だけ許し、食い違いは 400。
#[test]
fn duplicate_content_length_must_agree() {
    for raw in [
        &b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd"[..],
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 4\r\nContent-Length: 3\r\n\r\nabcd",
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 0\r\nContent-Length: 1\r\n\r\nx",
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

/// Transfer-Encoding と Content-Length の併用は 400 (順序を問わない)。
#[test]
fn transfer_encoding_plus_content_length_is_400() {
    for raw in [
        &b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\nhello"[..],
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\nhello",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\nContent-Length: 0\r\n\r\n",
    ] {
        expect_err(raw, "400 Bad Request");
    }
    // identity 単独 (CL なし) は通す。
    let ok = read_limited(
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\n\r\n",
        &lim(),
    )
    .unwrap()
    .unwrap();
    assert!(ok.body.is_empty());
}

/// 負の Content-Length・符号付き・その他の非数字は 400。
#[test]
fn negative_and_nonnumeric_content_length_is_400() {
    for v in [
        "-1", "-0", "+3", "3, 3", "3 3", "0x10", "1e3", "3.0", "--3", "abc", "", " 5", "5 ",
    ] {
        let raw = format!("POST / HTTP/1.1\r\nHost: h\r\nContent-Length: {v}\r\n\r\n");
        expect_err(raw.as_bytes(), "400 Bad Request");
    }
    // 0 は本文なしで通る。
    let ok = read_limited(
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 0\r\n\r\n",
        &lim(),
    )
    .unwrap()
    .unwrap();
    assert!(ok.body.is_empty());
}

/// usize を溢れる桁数は panic せず 400。上限超えは割り当て前に 413。
#[test]
fn overflowing_content_length_is_400_and_oversized_is_413() {
    // 20 桁 = usize (64bit) を溢れる。
    expect_err(
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 99999999999999999999\r\n\r\n",
        "400 Bad Request",
    );
    // 上限 64 バイトに 65 を宣言 → 413 (vec! の前に弾く)。
    let small = ReqLimits::fixed(FUZZ_MAX_LINE, FUZZ_MAX_HEADERS, 64);
    let t = Instant::now();
    for v in ["65", "4294967296", "18446744073709551615"] {
        let raw = format!("POST / HTTP/1.1\r\nHost: h\r\nContent-Length: {v}\r\n\r\n");
        let e = read_limited(raw.as_bytes(), &small).expect_err("413 になるはず");
        assert_eq!(e.status, "413 Payload Too Large", "{v} -> {e}");
    }
    assert!(t.elapsed() < HANG_GUARD, "413 判定が遅すぎる");
}

/// ヘッダ本数の上限超えは 431。ちょうどは通る。
#[test]
fn too_many_headers_is_431() {
    let few = ReqLimits::fixed(FUZZ_MAX_LINE, 4, FUZZ_MAX_BODY);
    // Host + 4 本 = 5 本目で 431 (Host も 1 本として数える)。
    let mut raw = b"GET / HTTP/1.1\r\nHost: h\r\n".to_vec();
    for i in 0..4 {
        raw.extend_from_slice(format!("X-{i}: v\r\n").as_bytes());
    }
    raw.extend_from_slice(b"\r\n");
    let e = read_limited(&raw, &few).expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large", "{e}");

    // 上限ちょうど (Host + 3 本 = 4 本) は通る。
    let mut ok_raw = b"GET / HTTP/1.1\r\nHost: h\r\n".to_vec();
    for i in 0..3 {
        ok_raw.extend_from_slice(format!("X-{i}: v\r\n").as_bytes());
    }
    ok_raw.extend_from_slice(b"\r\n");
    let ok = read_limited(&ok_raw, &few).unwrap().unwrap();
    assert_eq!(ok.headers.len(), 4);
}

/// 既定の上限 (100 本) を超えるヘッダは既定の ReqLimits でも 431。
#[test]
fn default_header_limit_exceeded_is_431() {
    let l = ReqLimits::fixed(
        http_req::DEFAULT_MAX_LINE,
        http_req::DEFAULT_MAX_HEADERS,
        FUZZ_MAX_BODY,
    );
    let mut raw = b"GET / HTTP/1.1\r\nHost: h\r\n".to_vec();
    for i in 0..(http_req::DEFAULT_MAX_HEADERS + 5) {
        raw.extend_from_slice(format!("X-{i}: v\r\n").as_bytes());
    }
    raw.extend_from_slice(b"\r\n");
    let e = read_limited(&raw, &l).expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large");
}

// ---------------------------------------------------------------------------
// 2. 決定論的 PRNG fuzz (500 ケース)
// ---------------------------------------------------------------------------

/// xorshift64*。seed 固定で 500 ケースを再現可能にする。
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }
}

/// HTTP の構造に寄せた断片。無作為バイトだけだと parser の分岐に当たらない。
const FRAGMENTS: &[&[u8]] = &[
    b"GET ",
    b"POST ",
    b"PUT ",
    b"HEAD ",
    b"/",
    b"/v1/messages",
    b"/health",
    b" HTTP/1.1",
    b" HTTP/1.0",
    b" HTTP/2",
    b"HTTP/1.1",
    b"\r\n",
    b"\n",
    b"\r",
    b":",
    b" ",
    b"\t",
    b"Host: h",
    b"Host:",
    b"Content-Length: 5",
    b"Content-Length: 0",
    b"Content-Length: -1",
    b"Content-Length: 99999999999999999999",
    b"Transfer-Encoding: chunked",
    b"Transfer-Encoding: identity",
    b"X-Test: v",
    b"X: ",
    b"no-colon",
    b"Bad Name: v",
    b"a",
    b"0",
    b"9",
];

/// 正しい要求の雛形。fuzz の種にして、変異で受理経路も通す。
const SEEDS: &[&[u8]] = &[
    b"GET /health HTTP/1.1\r\nHost: h\r\n\r\n",
    b"GET / HTTP/1.0\r\n\r\n",
    b"POST /v1/messages HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\nhello",
    b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 0\r\n\r\n",
    b"GET / HTTP/1.1\r\nHost: h\r\nX-Test: v\r\n\r\n",
    b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\n\r\n",
];

/// 種に 0..=4 個の変異 (切る・差す・消す・置換・複製) を入れる。
fn mutate(rng: &mut Rng, base: &[u8]) -> Vec<u8> {
    let mut v = base.to_vec();
    let n = rng.below(5);
    for _ in 0..n {
        if v.is_empty() {
            v.push((rng.next_u64() & 0xff) as u8);
            continue;
        }
        match rng.below(5) {
            // 末尾を切る
            0 => {
                let keep = rng.below(v.len());
                v.truncate(keep);
            }
            // 1 バイト差す
            1 => {
                let pos = rng.below(v.len() + 1);
                v.insert(pos, (rng.next_u64() & 0xff) as u8);
            }
            // 1 バイト消す
            2 => {
                let pos = rng.below(v.len());
                v.remove(pos);
            }
            // 1 バイト置換
            3 => {
                let pos = rng.below(v.len());
                v[pos] = (rng.next_u64() & 0xff) as u8;
            }
            // 断片を複製して差し込む
            _ => {
                let start = rng.below(v.len());
                let len = 1 + rng.below(v.len() - start);
                let piece: Vec<u8> = v[start..start + len].to_vec();
                let pos = rng.below(v.len() + 1);
                for (off, b) in piece.into_iter().enumerate() {
                    v.insert(pos + off, b);
                }
            }
        }
    }
    v
}

fn gen_case(rng: &mut Rng) -> Vec<u8> {
    let mut v = Vec::new();
    match rng.below(5) {
        // 20%: 純粋な無作為バイト (0..=255)。
        0 => {
            let n = rng.below(64);
            for _ in 0..n {
                v.push((rng.next_u64() & 0xff) as u8);
            }
        }
        // 40%: 正しい要求 + 変異 (受理経路も通す)。
        1 | 2 => {
            let seed = SEEDS[rng.below(SEEDS.len())];
            v = mutate(rng, seed);
        }
        // 40%: 断片の連結 (0..12 個)。
        _ => {
            let n = rng.below(13);
            for _ in 0..n {
                let f = FRAGMENTS[rng.below(FRAGMENTS.len())];
                v.extend_from_slice(f);
            }
        }
    }
    // 入力そのものも有界 (このテストの確保量を読めるように)。
    v.truncate(4096);
    v
}

/// 成功した要求が上限内のメモリしか持たないことを確かめる。
fn assert_bounded(req: &HttpReq) {
    assert!(
        req.body.len() <= FUZZ_MAX_BODY,
        "本文が上限を超えた: {}",
        req.body.len()
    );
    assert!(
        req.headers.len() <= FUZZ_MAX_HEADERS,
        "ヘッダ本数が上限を超えた: {}",
        req.headers.len()
    );
    assert!(!req.method.is_empty(), "method が空");
    assert!(!req.path.is_empty(), "path が空");
    for (k, val) in &req.headers {
        assert!(!k.is_empty(), "空のヘッダ名");
        assert_eq!(k, &k.to_ascii_lowercase(), "ヘッダ名が小文字でない: {k}");
        assert!(
            k.len() + val.len() <= FUZZ_MAX_LINE,
            "ヘッダ行が上限を超えた: {} + {}",
            k.len(),
            val.len()
        );
    }
}

/// 500 ケースを回して、panic 0 件・確保量が有界・失敗は 4xx/5xx か None に閉じる
/// ことを確かめる。同じ seed からは常に同じ 500 ケースが生成される。
#[test]
fn deterministic_500_case_fuzz_is_panic_free_and_bounded() {
    let l = lim();

    // panic を握って「どのケースで落ちたか」を残す。テスト自身の panic 出力は
    // 抑制し、最後にまとめて報告する。
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    let mut rng = Rng::new(0x2951_0000_0000_0001);
    let mut panics: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut oks = 0usize;
    let mut errs = 0usize;
    let mut nones = 0usize;
    let t = Instant::now();

    for i in 0..500 {
        let raw = gen_case(&mut rng);
        // 先に有界性を確認 (入力自体が巨大化していない)。
        assert!(raw.len() <= 4096, "入力が大きすぎる: {}", raw.len());

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            read_limited(&raw, &l)
        }));
        match res {
            Err(_) => panics.push((i, raw)),
            Ok(Ok(Some(req))) => {
                oks += 1;
                assert_bounded(&req);
            }
            Ok(Ok(None)) => nones += 1,
            Ok(Err(e)) => {
                errs += 1;
                assert!(
                    e.status.starts_with('4') || e.status.starts_with('5'),
                    "case {i}: 想定外の status {} ({raw:?})",
                    e.status
                );
                let msg = format!("{e} {}", e.msg);
                for bad in ["/home/", "/work/", "src/", "denno-dev", "0x"] {
                    assert!(!msg.contains(bad), "case {i}: 内部パス漏れ {msg}");
                }
            }
        }
    }

    std::panic::set_hook(prev_hook);

    assert!(
        panics.is_empty(),
        "parser が {} ケースで panic した。先頭: case {} {:?}",
        panics.len(),
        panics[0].0,
        String::from_utf8_lossy(&panics[0].1)
    );
    // 500 ケースが意味のある分布になっていること (全滅・全成功のどちらでもない)。
    assert_eq!(oks + errs + nones, 500);
    assert!(errs > 0, "拒否ケースが 0 件 (generator が壊れている?)");
    assert!(oks > 0, "受理ケースが 0 件 (generator が壊れている?)");
    assert!(t.elapsed() < HANG_GUARD, "fuzz が遅すぎる");
}

/// 同じ seed は同じ 500 ケースを再現する (決定論の確認)。
#[test]
fn fuzz_generator_is_deterministic() {
    let mut a = Rng::new(0x2951_0000_0000_0001);
    let mut b = Rng::new(0x2951_0000_0000_0001);
    for i in 0..500 {
        assert_eq!(gen_case(&mut a), gen_case(&mut b), "case {i} が再現しない");
    }
}
