//! task 4754: `denno-cli` の CPU 専用ヘルパ (flash_batch / flash_telemetry /
//! serve_flash_admin / serve_flash_http / serve_metrics / serve_flash_bind) の
//! 境界監査。
//!
//! 見ていること:
//!
//! 1. バッチ: 0 / 空 / `usize::MAX` / `u64::MAX` の受付数・id でも状態機械が
//!    壊れない (slot 数は 1..=8 に丸まり、decode 列は max_batch 本以下)。
//! 2. メトリクス: NaN / ±Inf / 負 / 0 / 1e300 の継続時間を積んでも panic せず、
//!    ヒストグラムの `_sum` が wrap せず、Prometheus text が全行読める。
//! 3. admin: クエリ付き経路でも資格情報を応答に写さない。405 / 404 / 500 の
//!    切り分けとヘッダ (nosniff / no-store) の形。
//! 4. HTTP: 壊れた要求行・非 UTF-8・途中 EOF・巨大 Content-Length・TE と CL の
//!    併用を fail-closed で 4xx にする (割り当て前に弾く)。
//! 5. bind: IPv4 / IPv6 / port 0 / 範囲外文字列 / 制御文字のログ 1 行化。
//!
//! denno-cli は bin クレートなので crate 内部へは触れない。既存の
//! `tests/flash_batch_edge_1606.rs` / `tests/serve_flash_http_audit_2101.rs` と
//! 同じく `#[path]` で実ファイルを取り込み、実装そのものを叩く。
//!
//! CPU のみ。GPU / GPU ラボ / 8097 / 8098 / docker は使わない。ポートは
//! 127.0.0.1 の ephemeral (0 番) だけ。数値経路 (decode / prefill) には触れない。

#[path = "../src/flash_batch.rs"]
#[allow(dead_code)]
mod flash_batch;
#[path = "../src/flash_telemetry.rs"]
#[allow(dead_code)]
mod flash_telemetry;
#[path = "../src/serve_flash_admin.rs"]
#[allow(dead_code)]
mod serve_flash_admin;
#[path = "../src/serve_flash_bind.rs"]
#[allow(dead_code)]
mod serve_flash_bind;
#[path = "../src/serve_flash_http.rs"]
#[allow(dead_code)]
mod serve_flash_http;
#[path = "../src/serve_metrics.rs"]
#[allow(dead_code)]
mod serve_metrics;

use std::io::{BufReader, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};

use denno_telemetry::Frame;

use flash_batch::{max_batch_from, AdmitError, BatchScheduler, SlotAssign, Stats};
use flash_batch::{DEFAULT_MAX_BATCH, MAX_BATCH};
use flash_telemetry::{accept_key, Telemetry};
use serve_flash_admin::{
    admin_head, allowed_methods, is_allowed, is_inference, reject, response_head, strip_query,
    NOSNIFF, NO_STORE, STATUS_404, STATUS_405, STATUS_INTERNAL,
};
use serve_flash_bind::{bind_addr, display_addr, escape_controls};
use serve_flash_http::{
    parse_header_line, parse_request_line, read_req_limited, HttpReq, ReqErr, ReqLimits,
};
use serve_metrics::{esc, fmt_f, note_first_token, record_request, render, set_enabled, ReqSample};

// ---------------------------------------------------------------------------
// 1. バッチ: 0 / 空 / 極端な数
// ---------------------------------------------------------------------------

/// env と `new` のクランプ。桁あふれは既定 (1)、`usize::MAX` は上限 (8)。
#[test]
fn batch_clamps_zero_and_oversized_widths() {
    assert_eq!(max_batch_from(Some("18446744073709551615")), MAX_BATCH);
    assert_eq!(
        max_batch_from(Some("18446744073709551616")),
        DEFAULT_MAX_BATCH,
        "usize の桁あふれは既定に落ちる"
    );
    assert_eq!(max_batch_from(Some("999999999999999999999")), DEFAULT_MAX_BATCH);
    assert_eq!(max_batch_from(Some("-18446744073709551615")), DEFAULT_MAX_BATCH);
    assert_eq!(max_batch_from(Some("+8")), MAX_BATCH);

    for n in [0usize, 1, 8, 9, usize::MAX] {
        let s = BatchScheduler::new(n);
        assert_eq!(s.max_batch(), n.clamp(DEFAULT_MAX_BATCH, MAX_BATCH), "n={n}");
        assert!(s.is_idle());
        assert_eq!(s.queued(), 0);
        assert_eq!(s.active(), 0);
        assert!(s.check_invariants().is_ok(), "n={n}");
    }
}

/// 空のスケジューラ: plan_step は空、complete / cancel は no-op、累計は 0 のまま。
#[test]
fn empty_scheduler_plan_and_noops() {
    let mut s = BatchScheduler::new(0);
    for _ in 0..3 {
        let p = s.plan_step();
        assert!(p.prefill.is_none());
        assert!(p.decode.is_empty());
    }
    assert!(!s.complete(0));
    assert!(s.cancel(0).is_noop());
    assert!(!s.complete(u64::MAX));
    assert!(s.cancel(u64::MAX).is_noop());
    assert_eq!(s.stats(), Stats::default());
    assert!(s.is_idle());
    assert!(s.check_invariants().is_ok());
}

/// id の両端 (`0` と `u64::MAX`) を受け付けても slot 割り当てと累計が壊れない。
#[test]
fn extreme_ids_are_admitted_without_overflow() {
    let mut s = BatchScheduler::new(2);
    assert_eq!(s.admit(u64::MAX), Ok(0));
    assert_eq!(s.admit(0), Ok(1));
    assert_eq!(s.admit(u64::MAX), Err(AdmitError::Duplicate(u64::MAX)));

    let p = s.plan_step();
    assert_eq!(p.prefill, Some(SlotAssign { id: u64::MAX, slot: 0 }));
    assert!(p.decode.is_empty());
    assert_eq!(s.slot_of(u64::MAX), Some(0));
    assert!(s.complete(u64::MAX));
    assert!(!s.complete(u64::MAX));
    assert_eq!(s.stats().accepted, 2);
    assert_eq!(s.stats().completed, 1);
    assert_eq!(s.stats().rejected_duplicate, 1);
    assert!(s.check_invariants().is_ok());
}

/// 大量受付でも decode 列は `max_batch` 本以下、スロット番号は昇順。
#[test]
fn decode_width_stays_bounded_under_heavy_admission() {
    let mut s = BatchScheduler::new(usize::MAX);
    assert_eq!(s.max_batch(), MAX_BATCH);
    for id in 0..2000u64 {
        s.admit(id).unwrap();
    }
    for _ in 0..2100 {
        let p = s.plan_step();
        assert!(p.decode.len() <= MAX_BATCH);
        assert!(p.decode.windows(2).all(|w| w[0].slot < w[1].slot));
    }
    assert_eq!(s.active(), MAX_BATCH);
    assert_eq!(s.queued(), 2000 - MAX_BATCH);
    assert!(s.check_invariants().is_ok());
}

// ---------------------------------------------------------------------------
// 2. メトリクス: 非有限の継続時間とラベルのエスケープ
// ---------------------------------------------------------------------------

/// 非有限は `0`、指数表記は出さない、負の 0 も `0`。
#[test]
fn fmt_f_maps_non_finite_and_tiny_values_to_safe_text() {
    assert_eq!(fmt_f(f64::NAN), "0");
    assert_eq!(fmt_f(f64::INFINITY), "0");
    assert_eq!(fmt_f(f64::NEG_INFINITY), "0");
    assert_eq!(fmt_f(-0.0), "0");
    assert_eq!(fmt_f(0.0), "0");
    assert_eq!(fmt_f(16.5), "16.5");
    assert_eq!(fmt_f(-2.25), "-2.25");
    assert_eq!(fmt_f(1.0), "1");
    assert_eq!(fmt_f(1e-9), "0", "6 桁で丸めると 0");

    for v in [1e15, 1e16, 1e300, -1e300, f64::MIN_POSITIVE, 0.0000001] {
        let s = fmt_f(v);
        assert!(!s.is_empty(), "v={v}");
        assert!(s.parse::<f64>().is_ok(), "v={v} -> {s:?}");
        assert!(
            !s.contains('e') && !s.contains('E'),
            "指数表記を出した: v={v} -> {s:?}"
        );
    }
}

/// ラベル値のエスケープは CR も 1 行に閉じ込める (行末の偽装を防ぐ)。
#[test]
fn esc_keeps_labels_on_one_line() {
    assert_eq!(esc("plain"), "plain");
    assert_eq!(esc("a\"b"), r#"a\"b"#);
    assert_eq!(esc(r"a\b"), r"a\\b");
    assert_eq!(esc("a\nb"), r"a\nb");
    assert_eq!(esc("a\rb"), r"a\rb");
    assert_eq!(esc("a\r\nb"), r"a\r\nb");
    assert_eq!(esc("モデル"), "モデル", "非 ASCII はそのまま");
}

/// 系列 1 本の値を読む (ラベル付き / 無しの両方)。
fn metric_value(text: &str, prefix: &str) -> f64 {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            if rest.starts_with(' ') || rest.starts_with('{') {
                let v = line.rsplit(' ').next().unwrap();
                return v
                    .parse()
                    .unwrap_or_else(|_| panic!("値が数値でない: {line}"));
            }
        }
    }
    panic!("系列が無い: {prefix}");
}

/// ヒストグラムの `le="+Inf"` バケットの値。
fn bucket_inf(text: &str, base: &str) -> f64 {
    let head = format!("{base}_bucket");
    for line in text.lines() {
        if line.starts_with(&head) && line.contains("le=\"+Inf\"") {
            return line.rsplit(' ').next().unwrap().parse().unwrap();
        }
    }
    panic!("+Inf バケットが無い: {base}");
}

/// Prometheus text format の 1 サンプル行を検証する (名前・ラベル・有限値)。
fn validate_sample_line(line: &str) {
    let (head, val) = line
        .rsplit_once(' ')
        .unwrap_or_else(|| panic!("空白が無い: {line}"));
    let v: f64 = val
        .parse()
        .unwrap_or_else(|_| panic!("値が数値でない: {line}"));
    assert!(v.is_finite(), "非有限の値を出した: {line}");
    let (name, rest) = match head.split_once('{') {
        Some((n, r)) => {
            let r = r
                .strip_suffix('}')
                .unwrap_or_else(|| panic!("ラベルが閉じていない: {line}"));
            (n, Some(r))
        }
        None => (head, None),
    };
    assert!(!name.is_empty(), "名前が空: {line}");
    for ch in name.chars() {
        assert!(
            ch.is_ascii_alphanumeric() || ch == '_' || ch == ':',
            "名前に使えない文字 {ch:?}: {line}"
        );
    }
    if let Some(r) = rest {
        for kv in r.split(',') {
            let (k, v) = kv
                .split_once('=')
                .unwrap_or_else(|| panic!("ラベルが k=v でない: {line}"));
            assert!(!k.is_empty(), "ラベル名が空: {line}");
            assert!(
                v.starts_with('"') && v.ends_with('"') && v.len() >= 2,
                "ラベル値が引用されていない: {line}"
            );
        }
    }
}

/// NaN / ±Inf / 負の継続時間は +Inf バケットに数え、`_sum` には積まない
/// (積むと u64::MAX に飽和して wrap し、和が単調でなくなる)。
#[test]
fn non_finite_durations_do_not_corrupt_the_histogram() {
    set_enabled(true);
    let before = render();
    let sum_before = metric_value(&before, "vllm:time_to_first_token_seconds_sum");
    let count_before = metric_value(&before, "vllm:time_to_first_token_seconds_count");

    let samples = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        1e300,
    ];
    for s in samples {
        note_first_token(s);
    }

    let after = render();
    let sum_after = metric_value(&after, "vllm:time_to_first_token_seconds_sum");
    let count_after = metric_value(&after, "vllm:time_to_first_token_seconds_count");
    assert_eq!(count_after, count_before + samples.len() as f64);
    assert_eq!(sum_after, sum_before, "非有限/負の継続時間が和に積まれた");
    assert!(sum_after.is_finite() && sum_after >= 0.0);
    assert_eq!(
        bucket_inf(&after, "vllm:time_to_first_token_seconds"),
        count_after
    );
}

/// 極端なリクエスト値でも text は全行読め、ヒストグラムは累積で +Inf == count。
#[test]
fn metrics_text_stays_valid_under_extreme_samples() {
    set_enabled(true);
    record_request(&ReqSample {
        prompt_tokens: u64::MAX,
        reused_tokens: u64::MAX,
        output_tokens: u64::MAX,
        prefill_secs: f64::NAN,
        e2e_secs: f64::INFINITY,
        inter_token_secs: Some(f64::NEG_INFINITY),
        decode_ms_per_token: Some(f64::NAN),
        failed: true,
        ctx_tokens: u64::MAX,
    });
    record_request(&ReqSample {
        prompt_tokens: 0,
        reused_tokens: 0,
        output_tokens: 0,
        prefill_secs: 0.0,
        e2e_secs: 0.0,
        inter_token_secs: Some(0.0),
        decode_ms_per_token: Some(f64::INFINITY),
        failed: false,
        ctx_tokens: 0,
    });

    let text = render();
    assert!(!text.contains('\r'), "CR が混じった");
    let mut samples = 0usize;
    for line in text.lines() {
        if line.starts_with('#') {
            assert!(
                line.starts_with("# HELP ") || line.starts_with("# TYPE "),
                "コメントの形が変: {line}"
            );
            continue;
        }
        validate_sample_line(line);
        samples += 1;
    }
    assert!(samples > 20, "サンプルが少なすぎる: {samples}");

    for base in [
        "vllm:time_to_first_token_seconds",
        "vllm:e2e_request_latency_seconds",
        "vllm:inter_token_latency_seconds",
        "vllm:request_prefill_time_seconds",
    ] {
        let mut prev = 0.0f64;
        for line in text.lines() {
            if line.starts_with(&format!("{base}_bucket")) {
                let v: f64 = line.rsplit(' ').next().unwrap().parse().unwrap();
                assert!(v >= prev, "{base} のバケットが累積でない: {line}");
                prev = v;
            }
        }
        let count = metric_value(&text, &format!("{base}_count"));
        assert_eq!(prev, count, "{base}: +Inf {prev} != count {count}");
        let sum = metric_value(&text, &format!("{base}_sum"));
        assert!(sum.is_finite() && sum >= 0.0, "{base}: sum={sum}");
    }
}

// ---------------------------------------------------------------------------
// 3. admin: 経路の切り分けと応答ヘッダ
// ---------------------------------------------------------------------------

#[test]
fn strip_query_drops_the_query_and_defaults_empty_to_root() {
    assert_eq!(strip_query("/v1/messages?a=1"), "/v1/messages");
    assert_eq!(strip_query("/v1/messages?"), "/v1/messages");
    assert_eq!(strip_query("?a=1"), "/");
    assert_eq!(strip_query("?"), "/");
    assert_eq!(strip_query(""), "/");
    assert_eq!(strip_query("/"), "/");
    assert_eq!(strip_query("/a?b?c"), "/a");
}

#[test]
fn reject_never_echoes_the_query_string() {
    let (status, body) = reject("GET", "/v1/unknown?token=SENTINEL-4754");
    assert_eq!(status, STATUS_404);
    let text = body.to_string();
    assert!(!text.contains("SENTINEL-4754"), "クエリを写した: {text}");
    assert!(text.contains("/v1/unknown"), "{text}");

    let (status, body) = reject("POST", "/health?token=SENTINEL-4754");
    assert_eq!(status, STATUS_405);
    let text = body.to_string();
    assert!(!text.contains("SENTINEL-4754"), "クエリを写した: {text}");
    assert!(text.contains("POST") && text.contains("/health"), "{text}");

    // 経路もメソッドも揃っている = チェーンの抜け (404 に化けさせない)。
    let (status, body) = reject("GET", "/v1/cache?x=1");
    assert_eq!(status, STATUS_INTERNAL);
    assert!(body.to_string().contains("route not dispatched"));
}

#[test]
fn methods_are_case_sensitive_and_unknown_paths_are_404() {
    assert!(is_allowed("GET", "/health?probe=1"));
    assert!(!is_allowed("get", "/health"), "メソッドは大小を区別する");
    assert!(!is_allowed("HEAD", "/health"));
    assert!(is_allowed("GET", "/v1/cache"), "/v1/cache は GET も受ける");
    assert!(is_allowed("DELETE", "/v1/cache"));
    assert!(!is_allowed("POST", "/v1/cache"));

    assert!(is_allowed("DELETE", "/v1/steer/snapshots/abc"));
    assert!(is_allowed("DELETE", "/v1/steer/snapshots/"));
    assert!(!is_allowed("GET", "/v1/steer/snapshots/x"));
    assert_eq!(allowed_methods("/v1/steer/snapshots"), None);
    assert_eq!(allowed_methods("/v1/steer/snapshotsx/y"), None);

    assert!(is_inference("POST", "/v1/messages?stream=1"));
    assert!(!is_inference("GET", "/v1/messages"));
    assert!(!is_inference("POST", "/v1/messages/extra"));
}

#[test]
fn response_headers_are_well_formed() {
    let h = admin_head(STATUS_404, "application/json", "");
    assert!(h.starts_with("HTTP/1.1 404 Not Found\r\n"), "{h}");
    assert!(h.contains(NOSNIFF), "{h}");
    assert!(h.contains(NO_STORE), "{h}");
    assert!(h.contains("Access-Control-Allow-Origin: *\r\n"), "{h}");
    assert!(h.ends_with("\r\n\r\n"), "ヘッダが空行で終わらない: {h:?}");
    assert_eq!(h.matches("\r\n\r\n").count(), 1);

    let h = response_head("200 OK", "text/plain; charset=utf-8", "X-Test: 1\r\n");
    assert!(h.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(h.contains("X-Test: 1\r\n"));
    assert!(h.contains(NOSNIFF));
    assert!(!h.contains(NO_STORE), "管理応答以外に no-store を付けない");
}

// ---------------------------------------------------------------------------
// 4. HTTP: 壊れた要求を fail-closed で 4xx にする
// ---------------------------------------------------------------------------

/// 1 本の接続に raw を書いて EOF にし、parser を 1 回回す。
fn read_limited(raw: &[u8], lim: &ReqLimits) -> Result<Option<HttpReq>, ReqErr> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mut cli = TcpStream::connect(addr).unwrap();
    cli.write_all(raw).unwrap();
    cli.flush().unwrap();
    cli.shutdown(Shutdown::Write).unwrap();
    let (srv, _) = listener.accept().unwrap();
    let mut r = BufReader::new(srv);
    read_req_limited(&mut r, lim)
}

fn lim() -> ReqLimits {
    ReqLimits::fixed(8 * 1024, 100, 1024)
}

#[test]
fn request_line_rejects_malformed_and_unknown_versions() {
    let bad = [
        "",
        "\r\n",
        "GET\r\n",
        "GET /\r\n",
        "GET / HTTP/2.0\r\n",
        "GET  / HTTP/1.1\r\n",
        "GET / extra HTTP/1.1\r\n",
        "GE\tT / HTTP/1.1\r\n",
        "GET / HTTP/1.1 \r\n",
        "G\u{3042}T / HTTP/1.1\r\n",
        "GET / HTTP/1.1\r\r\n",
    ];
    for line in bad {
        let e = parse_request_line(line).unwrap_err();
        assert_eq!(e.status, "400 Bad Request", "{line:?}");
    }
    assert_eq!(parse_request_line("GET / HTTP/1.1\r\n").unwrap().0, "GET");
    assert_eq!(parse_request_line("POST /x HTTP/1.0").unwrap().2, "HTTP/1.0");
}

#[test]
fn header_lines_require_tchar_names_and_trim_values() {
    assert_eq!(
        parse_header_line("Host: example"),
        Some(("host".into(), "example".into()))
    );
    assert_eq!(
        parse_header_line("X-A:  a b \t"),
        Some(("x-a".into(), "a b".into()))
    );
    assert_eq!(parse_header_line("Empty:"), Some(("empty".into(), "".into())));
    assert_eq!(parse_header_line("NoColon"), None);
    assert_eq!(parse_header_line(": value"), None);
    assert_eq!(parse_header_line(" Bad: x"), None, "先頭空白 (obs-fold) は拒否");
    assert_eq!(parse_header_line("Bad Name: x"), None);
    assert_eq!(parse_header_line("Na\u{3042}me: x"), None);
}

#[test]
fn truncated_and_invalid_utf8_requests_fail_closed() {
    let l = lim();
    assert!(read_limited(b"", &l).unwrap().is_none(), "0 バイト接続は None");

    let e = read_limited(b"GET / HTT", &l).unwrap_err();
    assert_eq!(e.status, "400 Bad Request");

    let e = read_limited(b"GET / HTTP/1.1\r\nHost: x\r\n", &l).unwrap_err();
    assert_eq!(e.status, "400 Bad Request");
    assert!(e.msg.contains("ヘッダ"), "{}", e.msg);

    let e = read_limited(b"GET /\xff\xfe HTTP/1.1\r\nHost: x\r\n\r\n", &l).unwrap_err();
    assert_eq!(e.status, "400 Bad Request");
    assert!(e.msg.contains("UTF-8"), "{}", e.msg);

    let e = read_limited(b"GET / HTTP/1.1\r\nHost: x\r\nX: \xff\r\n\r\n", &l).unwrap_err();
    assert_eq!(e.status, "400 Bad Request");
    assert!(e.msg.contains("UTF-8"), "{}", e.msg);
}

#[test]
fn oversized_lines_headers_and_bodies_are_rejected_before_allocation() {
    // 行長: 上限を超えたら 431 (読み切らずに閉じる)。
    let tiny = ReqLimits::fixed(8, 100, 1024);
    let e = read_limited(b"GET /verylong HTTP/1.1\r\n\r\n", &tiny).unwrap_err();
    assert_eq!(e.status, "431 Request Header Fields Too Large");

    // ヘッダ本数。
    let few = ReqLimits::fixed(8 * 1024, 2, 1024);
    let e = read_limited(
        b"GET / HTTP/1.1\r\nHost: x\r\nA: 1\r\nB: 2\r\n\r\n",
        &few,
    )
    .unwrap_err();
    assert_eq!(e.status, "431 Request Header Fields Too Large");

    // 本文: usize::MAX の宣言は vec! の前に 413。
    let e = read_limited(
        b"GET / HTTP/1.1\r\nHost: x\r\nContent-Length: 18446744073709551615\r\n\r\n",
        &lim(),
    )
    .unwrap_err();
    assert_eq!(e.status, "413 Payload Too Large");

    // 上限 + 1 も 413。
    let e = read_limited(
        b"GET / HTTP/1.1\r\nHost: x\r\nContent-Length: 1025\r\n\r\n",
        &lim(),
    )
    .unwrap_err();
    assert_eq!(e.status, "413 Payload Too Large");

    // usize に収まらない桁は 400 (範囲外)。
    let e = read_limited(
        b"GET / HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999999999999999999\r\n\r\n",
        &lim(),
    )
    .unwrap_err();
    assert_eq!(e.status, "400 Bad Request");
}

#[test]
fn content_length_forms_are_strict() {
    let l = lim();
    for bad in ["+3", "-1", "3, 3", "0x10", "", "3 3"] {
        let raw = format!("GET / HTTP/1.1\r\nHost: x\r\nContent-Length: {bad}\r\n\r\n");
        let e = read_limited(raw.as_bytes(), &l)
            .err()
            .unwrap_or_else(|| panic!("{bad:?} が通った"));
        assert_eq!(e.status, "400 Bad Request", "{bad:?}");
    }

    // 同じ値の重複は許す。
    let ok = read_limited(
        b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nhi",
        &l,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ok.method, "POST");
    assert_eq!(ok.body, b"hi");

    // 食い違いは 400。
    let e = read_limited(
        b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nhi",
        &l,
    )
    .unwrap_err();
    assert_eq!(e.status, "400 Bad Request");
}

#[test]
fn transfer_encoding_conflicts_are_rejected() {
    let l = lim();
    let e = read_limited(
        b"POST /x HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n",
        &l,
    )
    .unwrap_err();
    assert_eq!(e.status, "400 Bad Request");

    let e = read_limited(
        b"POST /x HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: identity\r\nContent-Length: 0\r\n\r\n",
        &l,
    )
    .unwrap_err();
    assert_eq!(e.status, "400 Bad Request");
    assert!(e.msg.contains("併用"), "{}", e.msg);

    // identity 単独は通る。
    let ok = read_limited(
        b"POST /x HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: identity\r\n\r\n",
        &l,
    )
    .unwrap()
    .unwrap();
    assert!(ok.body.is_empty());
}

#[test]
fn host_and_body_boundaries_are_enforced() {
    let l = lim();

    let e = read_limited(b"GET / HTTP/1.1\r\n\r\n", &l).unwrap_err();
    assert!(e.msg.contains("Host"), "{}", e.msg);
    let e = read_limited(b"GET / HTTP/1.1\r\nHost: \r\n\r\n", &l).unwrap_err();
    assert!(e.msg.contains("Host"), "{}", e.msg);

    // HTTP/1.0 は Host 不要。
    let ok = read_limited(b"GET / HTTP/1.0\r\n\r\n", &l).unwrap().unwrap();
    assert_eq!(ok.path, "/");

    // 本文不足は 400。
    let e = read_limited(
        b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nabc",
        &l,
    )
    .unwrap_err();
    assert_eq!(e.status, "400 Bad Request");

    // 本文ちょうど上限は通る。
    let mut raw = b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 1024\r\n\r\n".to_vec();
    raw.extend_from_slice(&vec![b'a'; 1024]);
    let ok = read_limited(&raw, &l).unwrap().unwrap();
    assert_eq!(ok.body.len(), 1024);
    assert!(ok.header("host") == Some("x"));
}

// ---------------------------------------------------------------------------
// 5. bind: ループバック / port 0 / 不正文字列 / 制御文字
// ---------------------------------------------------------------------------

#[test]
fn bind_addr_covers_loopback_ports_and_invalid_hosts() {
    let cases: &[(&str, u16, &str)] = &[
        ("127.0.0.1", 0, "127.0.0.1:0"),
        ("127.0.0.1", u16::MAX, "127.0.0.1:65535"),
        ("::1", 0, "[::1]:0"),
        ("[::1]", u16::MAX, "[::1]:65535"),
        ("::", 0, "[::]:0"),
        ("0.0.0.0", 0, "0.0.0.0:0"),
        ("localhost", 8098, "localhost:8098"),
        ("  127.0.0.1  ", 0, "127.0.0.1:0"),
        ("", 0, ":0"),
        ("   ", 0, ":0"),
        ("999.0.0.1", 0, "999.0.0.1:0"),
        ("::1%lo", 0, "::1%lo:0"),
        ("[::1", 0, "[::1:0"),
        ("::1]", 0, "::1]:0"),
        ("fe80::1", u16::MAX, "[fe80::1]:65535"),
        ("127.0.0.1:9000", 8098, "127.0.0.1:9000:8098"),
    ];
    for &(host, port, want) in cases {
        assert_eq!(bind_addr(host, port), want, "host={host:?} port={port}");
    }
}

#[test]
fn display_addr_prefers_the_bound_socket() {
    let v4: SocketAddr = "127.0.0.1:4321".parse().unwrap();
    let v6: SocketAddr = "[::1]:4321".parse().unwrap();
    assert_eq!(display_addr("ignored:0", Some(v4)), "127.0.0.1:4321");
    assert_eq!(display_addr("ignored:0", Some(v6)), "[::1]:4321");
    assert_eq!(display_addr("127.0.0.1:0", None), "127.0.0.1:0");
}

#[test]
fn escape_controls_keeps_one_log_line() {
    assert_eq!(escape_controls("plain"), "plain");
    assert_eq!(escape_controls("a\nb\rc\td"), r"a\nb\rc\td");
    assert_eq!(escape_controls("\0\x1b"), r"\u{0}\u{1b}");
    assert_eq!(escape_controls("モデル"), "モデル", "非 ASCII はそのまま");
}

// ---------------------------------------------------------------------------
// 6. telemetry: WS 鍵と無効時の送信
// ---------------------------------------------------------------------------

fn info_frame() -> Frame {
    Frame::ServerInfo {
        model: "audit-model".into(),
        model_id: "audit-id".into(),
        quant: "gguf".into(),
        slots: 1,
        context: 4096,
        layers: 48,
    }
}

#[test]
fn accept_key_handles_empty_and_huge_keys() {
    let empty = accept_key("");
    assert_eq!(empty.len(), 28, "base64(sha1(20 バイト)) は常に 28 文字");
    assert!(empty.ends_with('='));

    let huge = "k".repeat(1 << 20);
    let big = accept_key(&huge);
    assert_eq!(big.len(), 28);
    assert_ne!(big, empty, "鍵が違えば Accept も違う");

    // RFC 6455 §1.3 の例 (実装の写しではなく仕様)。
    assert_eq!(
        accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
        "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    );
}

#[test]
fn disabled_telemetry_sends_nothing_and_full_channel_does_not_panic() {
    let (off, rx) = Telemetry::new(false, info_frame());
    assert!(!off.on());
    assert!(rx.is_none(), "無効時はチャネルを作らない");
    for i in 0..100u32 {
        off.emit(Frame::Gap { lost: i });
    }

    let (on, _rx) = Telemetry::new(true, info_frame());
    assert!(on.on());
    // 容量 4096 を超えて積んでも try_send が捨てるだけで panic しない。
    for _ in 0..10_000u32 {
        on.emit(Frame::Gap { lost: 1 });
    }
}
