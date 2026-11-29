//! Task 2641: serve-flash の要求上限 env の監査。
//!
//! 対象は `src/serve_flash_http.rs` の `DENNO_FLASH_MAX_LINE` /
//! `DENNO_FLASH_MAX_HEADERS` / `DENNO_FLASH_MAX_BODY` の 3 つ。denno-cli は
//! bin クレートなので、`tests/serve_flash_http_audit_2101.rs` と同じく
//! `#[path]` で実ファイルを取り込み、実装そのものを叩く。
//!
//! 固定する契約:
//!
//! 1. 未設定なら既定 (8192 / 100 / 64 MiB)。
//! 2. 3 つの env は互いに独立で、それぞれ自分の欄にだけ効く。
//! 3. 不正値 (0 / 負 / 非数 / 空 / 空白のみ / 16 進 / 小数 / 桁あふれ) は
//!    既定へ落ちる。前後の空白は無視し、`+` 符号と先頭ゼロは数として読む。
//! 4. env の上限は実際の読み取りで効く: 行長・ヘッダ本数は 431、本文長は
//!    割り当て前に 413。上限ちょうどは通る。
//! 5. 上限は要求ごとに env から読み直す (キャッシュしない)。
//!
//! 数値経路 (decode / 推論) には触れない。env を触るテストは
//! `env_lock()` で直列化する (同一バイナリ内の並列実行で競合させない)。

#[allow(dead_code)]
#[path = "../src/serve_flash_http.rs"]
mod http_req;

use std::io::Write;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use http_req::{
    read_req, read_req_limited, HttpReq, ReqErr, ReqLimits, DEFAULT_MAX_BODY, DEFAULT_MAX_HEADERS,
    DEFAULT_MAX_LINE, ENV_MAX_BODY, ENV_MAX_HEADERS, ENV_MAX_LINE,
};

/// ハング検出用の粗い上限 (ベンチマークではない)。
const HANG_GUARD: Duration = Duration::from_secs(5);

const ENV_KEYS: [&str; 3] = [ENV_MAX_LINE, ENV_MAX_HEADERS, ENV_MAX_BODY];

/// 3 つの上限を env の既定値の並びへ戻す。
fn defaults() -> (usize, usize, usize) {
    (DEFAULT_MAX_LINE, DEFAULT_MAX_HEADERS, DEFAULT_MAX_BODY)
}

fn triples(l: &ReqLimits) -> (usize, usize, usize) {
    (l.max_line, l.max_headers, l.max_body)
}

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

/// 1 本の接続で raw を書き、env を読む本番入口 `read_req` を 1 回回す。
fn read_env(raw: &[u8]) -> Result<Option<HttpReq>, ReqErr> {
    let (srv, mut cli) = loopback();
    cli.write_all(raw).unwrap();
    cli.flush().unwrap();
    // 書き切ったら EOF にする (本文不足・改行前切れを決定的にする)。
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    read_req(&mut r)
}

/// env を触るテストの直列化。別バイナリとはプロセスが分かれるので、
/// 同一バイナリ内だけ排他すれば足りる。
fn env_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn clear_env() {
    for k in ENV_KEYS {
        std::env::remove_var(k);
    }
}

// ---------------------------------------------------------------------------
// 既定値
// ---------------------------------------------------------------------------

/// 既定値の数値を固定する (変更は互換性の判断なので、ここで意識させる)。
#[test]
fn default_constants_are_stable() {
    assert_eq!(DEFAULT_MAX_LINE, 8 * 1024);
    assert_eq!(DEFAULT_MAX_HEADERS, 100);
    assert_eq!(DEFAULT_MAX_BODY, 64 * 1024 * 1024);
}

/// 未設定なら既定。env を消した後も from_env は同じ既定を返す。
#[test]
fn unset_env_yields_defaults() {
    let _g = env_lock();
    clear_env();
    assert_eq!(triples(&ReqLimits::from_env()), defaults());
    clear_env();
}

// ---------------------------------------------------------------------------
// 独立性
// ---------------------------------------------------------------------------

/// 3 つの env は互いに独立で、それぞれ自分の欄にだけ効く。
#[test]
fn each_env_var_maps_to_its_own_field() {
    let _g = env_lock();
    let (d_line, d_headers, d_body) = defaults();

    // 1 本ずつ設定し、他の 2 欄は既定のままであること。
    for (key, value, pick) in [
        (ENV_MAX_LINE, "4096", 0usize),
        (ENV_MAX_HEADERS, "7", 1),
        (ENV_MAX_BODY, "1000", 2),
    ] {
        clear_env();
        std::env::set_var(key, value);
        let got = triples(&ReqLimits::from_env());
        let want = [
            (4096, d_headers, d_body),
            (d_line, 7, d_body),
            (d_line, d_headers, 1000),
        ][pick];
        assert_eq!(got, want, "{key}={value}");
    }

    // 3 本同時なら 3 欄とも置き換わる。
    clear_env();
    std::env::set_var(ENV_MAX_LINE, "4096");
    std::env::set_var(ENV_MAX_HEADERS, "7");
    std::env::set_var(ENV_MAX_BODY, "1000");
    assert_eq!(triples(&ReqLimits::from_env()), (4096, 7, 1000));

    clear_env();
}

// ---------------------------------------------------------------------------
// 不正値のフォールバック
// ---------------------------------------------------------------------------

/// 不正値は既定へ落ちる。前後の空白は無視し、`+` と先頭ゼロは数として読む。
#[test]
fn invalid_env_falls_back_to_default() {
    let _g = env_lock();
    let (d_line, d_headers, d_body) = defaults();

    // どの欄でも同じ規則なので、欄ごとに既定だけ差し替えて総当たりする。
    let invalid = [
        "0",  // 0 は「未設定」と同じ扱い
        "-1", // 負
        "-5",
        "abc",                      // 非数
        "",                         // 空
        "   ",                      // 空白のみ
        "1e3",                      // 指数表記
        "3.0",                      // 小数
        "0x10",                     // 16 進
        "1,000",                    // 桁区切り
        "4 0",                      // 途中の空白
        "18446744073709551616",     // usize::MAX + 1 (桁あふれ)
        "999999999999999999999999", // 桁あふれ
        "٤",                        // 非 ASCII 数字
    ];

    for (key, dflt, pick) in [
        (ENV_MAX_LINE, d_line, 0usize),
        (ENV_MAX_HEADERS, d_headers, 1),
        (ENV_MAX_BODY, d_body, 2),
    ] {
        for v in invalid {
            clear_env();
            std::env::set_var(key, v);
            let got = triples(&ReqLimits::from_env());
            let field = [got.0, got.1, got.2][pick];
            assert_eq!(field, dflt, "{key}={v:?} は既定へ落ちるはず");
        }
    }

    // 前後の空白は trim してから読む。
    for (key, value, want, pick) in [
        (ENV_MAX_LINE, " 4096 ", 4096usize, 0usize),
        (ENV_MAX_HEADERS, "\t7\t", 7, 1),
        (ENV_MAX_BODY, " 1000 ", 1000, 2),
    ] {
        clear_env();
        std::env::set_var(key, value);
        let got = triples(&ReqLimits::from_env());
        assert_eq!([got.0, got.1, got.2][pick], want, "{key}={value:?}");
    }

    // `+` 符号と先頭ゼロは usize として正の値に読める (既定へ落ちない)。
    clear_env();
    std::env::set_var(ENV_MAX_HEADERS, "+7");
    assert_eq!(ReqLimits::from_env().max_headers, 7);
    std::env::set_var(ENV_MAX_HEADERS, "00012");
    assert_eq!(ReqLimits::from_env().max_headers, 12);

    // usize::MAX は正の整数なので受理する (実質「無制限」)。
    clear_env();
    std::env::set_var(ENV_MAX_BODY, "18446744073709551615");
    assert_eq!(ReqLimits::from_env().max_body, usize::MAX);

    clear_env();
}

// ---------------------------------------------------------------------------
// 実際の読み取りでの強制
// ---------------------------------------------------------------------------

/// `DENNO_FLASH_MAX_LINE` が要求行とヘッダ行の両方に効く。ちょうどは通る。
#[test]
fn env_line_limit_enforced_end_to_end() {
    let _g = env_lock();
    clear_env();
    // 要求行 "GET / HTTP/1.0\r\n" は 16 バイト。
    std::env::set_var(ENV_MAX_LINE, "16");

    let ok = read_env(b"GET / HTTP/1.0\r\n\r\n").unwrap().unwrap();
    assert_eq!(ok.method, "GET");
    assert_eq!(ok.path, "/");

    // 15 バイト上限だと 16 バイトの要求行が改行前に切れて 431。
    std::env::set_var(ENV_MAX_LINE, "15");
    let e = read_env(b"GET / HTTP/1.0\r\n\r\n").expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large", "{e}");

    // ヘッダ行にも同じ上限が効く (要求行 16 バイトは通る大きさに戻す)。
    std::env::set_var(ENV_MAX_LINE, "16");
    let mut raw = b"GET / HTTP/1.0\r\nX-Long: ".to_vec();
    raw.extend(std::iter::repeat(b'a').take(20));
    raw.extend_from_slice(b"\r\n\r\n");
    let e = read_env(&raw).expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large", "{e}");

    clear_env();
}

/// `DENNO_FLASH_MAX_HEADERS` が本数で効く。Host も 1 本として数える。
#[test]
fn env_header_count_enforced_end_to_end() {
    let _g = env_lock();
    clear_env();
    std::env::set_var(ENV_MAX_HEADERS, "2");

    // Host + A = 2 本ちょうどは通る。
    let ok = read_env(b"GET / HTTP/1.1\r\nHost: h\r\nA: 1\r\n\r\n")
        .unwrap()
        .unwrap();
    assert_eq!(ok.header("a"), Some("1"));

    // 3 本目で 431。
    let e =
        read_env(b"GET / HTTP/1.1\r\nHost: h\r\nA: 1\r\nB: 2\r\n\r\n").expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large", "{e}");
    assert!(e.msg.contains("2"), "上限本数を伝える: {e}");

    clear_env();
}

/// `DENNO_FLASH_MAX_BODY` が割り当て前に効く。ちょうどは通る。
#[test]
fn env_body_limit_enforced_end_to_end() {
    let _g = env_lock();
    clear_env();
    std::env::set_var(ENV_MAX_BODY, "8");

    // 8 バイトちょうどは通る。
    let ok = read_env(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 8\r\n\r\n12345678")
        .unwrap()
        .unwrap();
    assert_eq!(ok.body, b"12345678");

    // 9 バイトは本文を割り当てる前に 413。
    let t = Instant::now();
    let e = read_env(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 9\r\n\r\n123456789")
        .expect_err("413 になるはず");
    assert_eq!(e.status, "413 Payload Too Large", "{e}");
    assert!(e.msg.contains('9') && e.msg.contains('8'), "{e}");

    // 巨大な宣言でも即座に 413 (vec! を確保しない)。
    let e = read_env(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 4294967296\r\n\r\n")
        .expect_err("413 になるはず");
    assert_eq!(e.status, "413 Payload Too Large", "{e}");
    assert!(t.elapsed() < HANG_GUARD, "413 判定が遅すぎる");

    clear_env();
}

/// 不正な env は既定へ落ちるので、既定より小さい上限として効いてしまわない。
#[test]
fn invalid_env_does_not_lower_limits() {
    let _g = env_lock();

    // 0 は既定 (64 MiB) なので 32 バイトの本文は通る。
    clear_env();
    std::env::set_var(ENV_MAX_BODY, "0");
    let ok = read_env(
        b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 32\r\n\r\n01234567890123456789012345678901",
    )
    .unwrap()
    .unwrap();
    assert_eq!(ok.body.len(), 32);

    // 非数は既定 (100 本) なので 3 本のヘッダは通る。
    clear_env();
    std::env::set_var(ENV_MAX_HEADERS, "abc");
    let ok = read_env(b"GET / HTTP/1.1\r\nHost: h\r\nA: 1\r\nB: 2\r\n\r\n")
        .unwrap()
        .unwrap();
    assert_eq!(ok.header("b"), Some("2"));

    // 0 は既定 (8192 バイト) なので普通の要求行は通る。
    clear_env();
    std::env::set_var(ENV_MAX_LINE, "0");
    let ok = read_env(b"GET /health HTTP/1.1\r\nHost: h\r\n\r\n")
        .unwrap()
        .unwrap();
    assert_eq!(ok.path, "/health");

    clear_env();
}

// ---------------------------------------------------------------------------
// 読み直し
// ---------------------------------------------------------------------------

/// 上限はキャッシュせず、呼び出しごとに env から読み直す。
#[test]
fn limits_are_reread_per_call() {
    let _g = env_lock();
    clear_env();

    std::env::set_var(ENV_MAX_LINE, "16");
    assert_eq!(ReqLimits::from_env().max_line, 16);

    std::env::set_var(ENV_MAX_LINE, "64");
    assert_eq!(ReqLimits::from_env().max_line, 64);

    // 実行中の変更が読み取りにも反映される (16 では 431、64 では通る)。
    std::env::set_var(ENV_MAX_LINE, "15");
    assert!(read_env(b"GET / HTTP/1.0\r\n\r\n").is_err());
    std::env::set_var(ENV_MAX_LINE, "64");
    assert!(read_env(b"GET / HTTP/1.0\r\n\r\n").unwrap().is_some());

    clear_env();
}

// ---------------------------------------------------------------------------
// env を介さない境界 (並列実行してよい)
// ---------------------------------------------------------------------------

/// `ReqLimits::fixed` の境界: 行長・ヘッダ本数は 431、本文長は 413。ちょうどは通る。
#[test]
fn fixed_limits_boundaries() {
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let exact = ReqLimits::fixed(16, 100, 1024);
    assert!(read_req_limited(&mut r, &exact).unwrap().is_some());

    // ヘッダ本数: 2 本ちょうどは通り、3 本目は 431。
    let two = ReqLimits::fixed(DEFAULT_MAX_LINE, 2, 1024);
    let (srv, mut cli) = loopback();
    cli.write_all(b"GET / HTTP/1.1\r\nHost: h\r\nA: 1\r\n\r\n")
        .unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    assert!(read_req_limited(&mut r, &two).unwrap().is_some());

    let (srv, mut cli) = loopback();
    cli.write_all(b"GET / HTTP/1.1\r\nHost: h\r\nA: 1\r\nB: 2\r\n\r\n")
        .unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let e = read_req_limited(&mut r, &two).expect_err("431 になるはず");
    assert_eq!(e.status, "431 Request Header Fields Too Large");

    // 本文長: 8 ちょうどは通り、9 は 413。
    let eight = ReqLimits::fixed(DEFAULT_MAX_LINE, DEFAULT_MAX_HEADERS, 8);
    let (srv, mut cli) = loopback();
    cli.write_all(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 8\r\n\r\n12345678")
        .unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let ok = read_req_limited(&mut r, &eight).unwrap().unwrap();
    assert_eq!(ok.body, b"12345678");

    let (srv, mut cli) = loopback();
    cli.write_all(b"POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 9\r\n\r\n123456789")
        .unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let mut r = std::io::BufReader::new(srv);
    let e = read_req_limited(&mut r, &eight).expect_err("413 になるはず");
    assert_eq!(e.status, "413 Payload Too Large");
}
