//! Task 2416: serve-flash の応答 framing / error envelope / ヘッダ衛生の監査。
//!
//! 対象は `src/serve_flash.rs` の送信口 (`send_json` / `send_metrics`
//! / `send_bytes` / SSE の `head`) と、その土台の `src/serve_flash_admin.rs` の
//! 純関数 (`response_head` / `admin_head` / `reject`)。denno-cli は bin クレート
//! なので `serve_flash_admin_audit_2241.rs` と同じく `#[path]` で実ファイルを
//! 取り込み、実装そのものを叩く (ソケット・モデル不要)。
//!
//! 固定する契約:
//!
//! 1. 応答行は `HTTP/1.1 <3桁> <理由>` で始まる。
//! 2. JSON / text / metrics の `Content-Length` は本文のバイト数と厳密に一致する。
//! 3. ヘッダは CRLF のみで区切る (bare LF を混ぜない)。ヘッダ塊は `\r\n\r\n` で終わる。
//! 4. 全応答に `X-Content-Type-Options: nosniff` を 1 本だけ付ける。
//! 5. `/v1/cache` 系 (GET/DELETE) は `Cache-Control: no-store` を 1 本だけ持ち、
//!    `no-cache` は付けない。
//! 6. 4xx/5xx の error envelope は内部パス・URL・クエリを反射しない。
//! 7. SSE は `text/event-stream` で `Content-Length` を持たず、`no-cache` のまま。
//!
//! 数値経路 (decode / prefill) には触れない。

#[allow(dead_code)]
#[path = "../src/serve_flash_admin.rs"]
mod admin_route;

use admin_route::{
    admin_head, is_allowed, is_inference, reject, response_head, NOSNIFF, NO_STORE, STATUS_404,
    STATUS_405, STATUS_INTERNAL,
};
use serde_json::{json, Value};
use std::path::Path;

// ---------------------------------------------------------------------------
// 補助
// ---------------------------------------------------------------------------

fn src(name: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn squashed(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// ヘッダ塊と本文に割る (最初の `\r\n\r\n`)。分割できなければ panic。
fn split_head_body(raw: &str) -> (&str, &str) {
    let (h, b) = raw
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("ヘッダと本文の境目が無い: {raw:?}"));
    (h, b)
}

/// ヘッダ塊の全行 (先頭の応答行を含む)。
fn header_lines(head: &str) -> Vec<&str> {
    head.split("\r\n").collect()
}

/// 名前 (大小無視) でヘッダ値を集める。
fn header_values<'a>(head: &'a str, name: &str) -> Vec<&'a str> {
    header_lines(head)
        .into_iter()
        .skip(1) // 応答行
        .filter_map(|l| l.split_once(':'))
        .filter(|(k, _)| k.trim().eq_ignore_ascii_case(name))
        .map(|(_, v)| v.trim())
        .collect()
}

/// ヘッダ塊の framing を検査する: CRLF のみ / 二重 CRLF 終端 / bare LF なし。
///
/// 本文は対象外 (text / metrics の本文は LF を含んでよい。Prometheus の
/// exposition は行区切りに LF を使う)。
fn assert_strict_crlf(raw: &str) {
    assert!(raw.contains("\r\n\r\n"), "ヘッダ終端が無い: {raw:?}");
    let (head, _) = split_head_body(raw);
    let hb = head.as_bytes();
    // ヘッダ塊の `\n` の直前は必ず `\r` (bare LF を混ぜない)。
    for (i, b) in hb.iter().enumerate() {
        if *b == b'\n' {
            assert!(
                i > 0 && hb[i - 1] == b'\r',
                "ヘッダに bare LF が {i} バイト目にある: {head:?}"
            );
        }
        // 単独の CR が無い (CR は必ず LF と対)。
        if *b == b'\r' {
            assert!(
                i + 1 < hb.len() && hb[i + 1] == b'\n',
                "ヘッダ中に単独の CR が {i} バイト目にある: {head:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 応答行
// ---------------------------------------------------------------------------

#[test]
fn status_lines_are_http_11_with_three_digit_code() {
    let statuses = [
        "200 OK",
        "202 Accepted",
        "400 Bad Request",
        "404 Not Found",
        "405 Method Not Allowed",
        "408 Request Timeout",
        "413 Payload Too Large",
        "431 Request Header Fields Too Large",
        "500 Internal Server Error",
        "503 Service Unavailable",
    ];
    for st in statuses {
        let h = admin_head(st, "application/json", "Content-Length: 2\r\n");
        let first = header_lines(&h)[0];
        assert_eq!(first, format!("HTTP/1.1 {st}"), "{h}");
        // 3 桁の数字 + 空白 + 理由句。
        let code = first
            .strip_prefix("HTTP/1.1 ")
            .and_then(|r| r.split_once(' '))
            .map(|(c, _)| c)
            .unwrap_or("");
        assert_eq!(code.len(), 3, "{first}");
        assert!(code.bytes().all(|b| b.is_ascii_digit()), "{first}");
        assert!(!first.contains("HTTP/1.0"), "{first}");
    }
}

// ---------------------------------------------------------------------------
// 2. Content-Length の厳密一致
// ---------------------------------------------------------------------------

#[test]
fn json_content_length_is_exact_byte_count() {
    let bodies = [
        json!({"ok": true, "model": "m"}),
        json!({"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}),
        // 非 ASCII を含めてバイト数と文字数の差を作る。
        json!({"text": "日本語のトークン", "n": 3}),
        json!([]),
        json!({}),
    ];
    for v in bodies {
        let body = serde_json::to_vec(&v).unwrap();
        let h = admin_head(
            "200 OK",
            "application/json",
            &format!("Content-Length: {}\r\n", body.len()),
        );
        let raw = format!("{h}{}", std::str::from_utf8(&body).unwrap());
        let (head, got_body) = split_head_body(&raw);
        let cls = header_values(head, "Content-Length");
        assert_eq!(cls.len(), 1, "Content-Length は 1 本: {head}");
        let declared: usize = cls[0].parse().expect("Content-Length が数でない");
        assert_eq!(
            declared,
            got_body.as_bytes().len(),
            "宣言 {declared} と本文 {} が食い違う",
            got_body.as_bytes().len()
        );
        // 本文は往復しても同じ JSON。
        let back: Value = serde_json::from_str(got_body).expect("本文が JSON でない");
        assert_eq!(back, v);
        assert_strict_crlf(&raw);
    }
}

#[test]
fn text_and_metrics_content_length_is_exact() {
    let texts = [
        ("text/plain; charset=utf-8", "plain ok"),
        ("text/plain; charset=utf-8", "日本語のテキスト"),
        ("text/plain; version=0.0.4; charset=utf-8", "denno_x 1\n"),
    ];
    for (ctype, body) in texts {
        let h = admin_head(
            "200 OK",
            ctype,
            &format!("Content-Length: {}\r\n", body.len()),
        );
        let raw = format!("{h}{body}");
        let (head, got) = split_head_body(&raw);
        let declared: usize = header_values(head, "Content-Length")[0].parse().unwrap();
        assert_eq!(declared, got.as_bytes().len(), "{ctype} {body:?}");
        assert_strict_crlf(&raw);
    }
}

// ---------------------------------------------------------------------------
// 3. CRLF framing
// ---------------------------------------------------------------------------

#[test]
fn header_block_uses_crlf_and_double_crlf_terminator() {
    for (status, ctype, extra) in [
        ("200 OK", "application/json", "Content-Length: 2\r\n"),
        (
            "400 Bad Request",
            "application/json",
            "Content-Length: 2\r\n",
        ),
        (
            "200 OK",
            "text/event-stream",
            "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n",
        ),
    ] {
        let h = response_head(status, ctype, extra);
        assert!(h.ends_with("\r\n\r\n"), "{h:?}");
        assert!(!h.contains("\n\n"), "bare LF の空行がある: {h:?}");
        assert_strict_crlf(&h);
    }
}

// ---------------------------------------------------------------------------
// 4. nosniff
// ---------------------------------------------------------------------------

#[test]
fn nosniff_is_on_every_response() {
    assert_eq!(NOSNIFF, "X-Content-Type-Options: nosniff\r\n");
    for (status, ctype, extra) in [
        ("200 OK", "application/json", "Content-Length: 2\r\n"),
        (
            "200 OK",
            "text/plain; charset=utf-8",
            "Content-Length: 2\r\n",
        ),
        (
            "200 OK",
            "text/plain; version=0.0.4; charset=utf-8",
            "Content-Length: 2\r\n",
        ),
        ("404 Not Found", "application/json", "Content-Length: 2\r\n"),
        ("200 OK", "text/event-stream", "Cache-Control: no-cache\r\n"),
        (
            "200 OK",
            "application/octet-stream",
            "Content-Disposition: attachment; filename=\"a.bin\"\r\n",
        ),
    ] {
        // 管理応答 (admin_head) も非管理応答 (response_head) も同じ土台。
        for h in [
            admin_head(status, ctype, extra),
            response_head(status, ctype, extra),
        ] {
            let framed = format!("{h}\r\n");
            let (head, _) = split_head_body(&framed);
            let vals = header_values(head, "X-Content-Type-Options");
            assert_eq!(vals.len(), 1, "nosniff は 1 本: {head}");
            assert_eq!(vals[0], "nosniff", "{head}");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. /v1/cache 系は no-store
// ---------------------------------------------------------------------------

#[test]
fn cache_routes_are_no_store() {
    // dispatcher の /v1/cache 系 (GET /v1/cache, GET /v1/cache/stats,
    // DELETE /v1/cache) はすべて send_json -> admin_head を通る。
    for (method, path) in [
        ("GET", "/v1/cache"),
        ("GET", "/v1/cache/stats"),
        ("DELETE", "/v1/cache"),
    ] {
        assert!(is_allowed(method, path), "{method} {path} が表に無い");
        // キャッシュ経路は推論経路ではない (dispatcher の最後の受け皿に落ちない)。
        assert!(!is_inference(method, path), "{method} {path} が推論扱い");
        let body = serde_json::to_vec(&json!({"hits": 0})).unwrap();
        let h = admin_head(
            "200 OK",
            "application/json",
            &format!("Content-Length: {}\r\n", body.len()),
        );
        let framed = format!("{h}{}", std::str::from_utf8(&body).unwrap());
        let (head, _) = split_head_body(&framed);
        let cc = header_values(head, "Cache-Control");
        assert_eq!(
            cc.len(),
            1,
            "{method} {path}: Cache-Control は 1 本: {head}"
        );
        assert_eq!(cc[0], "no-store", "{method} {path}: {head}");
        // no-cache を混ぜない (SSE 用の指示を管理応答に付けない)。
        assert!(
            !head.to_ascii_lowercase().contains("no-cache"),
            "{method} {path}: no-cache が混じる: {head}"
        );
        assert_eq!(NO_STORE, "Cache-Control: no-store\r\n");
    }
}

// ---------------------------------------------------------------------------
// 6. 4xx/5xx の error envelope と反射
// ---------------------------------------------------------------------------

#[test]
fn error_envelope_shape_is_stable() {
    for (m, p) in [
        ("GET", "/v1/nope"),
        ("PATCH", "/v1/cache"),
        ("POST", "/v1/cache"),
        ("GET", "/v1/models/x"),
    ] {
        let (status, body) = reject(m, p);
        assert!(
            status == STATUS_404 || status == STATUS_405 || status == STATUS_INTERNAL,
            "{m} {p} -> {status}"
        );
        assert_eq!(body["type"], "error", "{m} {p} -> {body}");
        let e = &body["error"];
        assert!(e["type"].is_string(), "{m} {p} -> {body}");
        assert!(e["message"].is_string(), "{m} {p} -> {body}");
        // 封筒は JSON として直列化でき、Content-Length も一致する。
        let raw_body = serde_json::to_vec(&body).unwrap();
        let h = admin_head(
            status,
            "application/json",
            &format!("Content-Length: {}\r\n", raw_body.len()),
        );
        let framed = format!("{h}{}", std::str::from_utf8(&raw_body).unwrap());
        let (head, got) = split_head_body(&framed);
        let declared: usize = header_values(head, "Content-Length")[0].parse().unwrap();
        assert_eq!(declared, got.as_bytes().len());
        assert_strict_crlf(&format!("{h}{}", std::str::from_utf8(&raw_body).unwrap()));
    }
}

#[test]
fn errors_never_reflect_internal_paths_or_urls() {
    // 内部の痕跡 (ファイルシステムのパス・ソース名・URL scheme)。
    let leaks = [
        "/home/",
        "/work/",
        "/tmp/",
        "src/",
        ".rs",
        "Cargo.toml",
        "file://",
        "http://",
        "https://",
        "127.0.0.1",
        "localhost",
    ];
    let paths = [
        "/",
        "/v1/nope",
        "/v1/cache/stats/",
        "/v1/models/x",
        "/v2/models",
        "/health",
    ];
    for p in paths {
        for m in ["GET", "POST", "DELETE", "PUT", "PATCH", "HEAD"] {
            let (status, body) = reject(m, p);
            if !(status.starts_with('4') || status.starts_with('5')) {
                continue;
            }
            let text = body.to_string();
            for bad in leaks {
                assert!(
                    !text.contains(bad),
                    "{m} {p} ({status}) が内部痕跡 {bad:?} を反射: {text}"
                );
            }
        }
    }
}

#[test]
fn errors_drop_query_string() {
    // クエリ (資格情報の置き場) は応答に回さない。
    for q in ["api_key=SECRET", "token=abc", "authorization=Bearer%20x"] {
        let raw = format!("/v1/nope?{q}");
        let (_, body) = reject("GET", &raw);
        let text = body.to_string();
        let value = q.split_once('=').map(|(_, v)| v).unwrap_or(q);
        assert!(!text.contains(value), "{raw} -> {text}");
        assert!(!text.contains(q), "{raw} -> {text}");
    }
}

// ---------------------------------------------------------------------------
// 7. SSE の framing (source 監査)
// ---------------------------------------------------------------------------

#[test]
fn sse_head_is_event_stream_without_content_length() {
    // SSE の送信口は text/event-stream で head() を呼び、Content-Length を付けない。
    let s = squashed(&src("serve_flash.rs"));
    // `head(... "text/event-stream" ...)` の直近の extra に no-cache があり、
    // Content-Length が無いこと。
    let marker = "\"text/event-stream\"";
    let i = s
        .find(marker)
        .unwrap_or_else(|| panic!("text/event-stream の送信口が無い"));
    // その呼び出しの閉じ括弧までをざっくり取る。
    let tail = &s[i..];
    let end = tail.find(")?;").map(|e| e + 3).unwrap_or(tail.len());
    let call = &tail[..end];
    assert!(
        call.contains("Cache-Control:no-cache"),
        "SSE が no-cache でない: {call}"
    );
    assert!(
        !call.to_ascii_lowercase().contains("content-length"),
        "SSE に Content-Length が付いている: {call}"
    );
    // イベントの区切りは `\n\n` (SSE 仕様)。JSON は 1 行に畳まれる。
    assert!(
        s.contains("\"event:{name}\\ndata:{}\\n\\n\""),
        "SSE イベントの framing が変わった"
    );
}

/// serde_json の compact 出力は生の改行を出さない (SSE の data 行が割れない)。
#[test]
fn sse_json_data_is_single_line() {
    let v = json!({"delta": {"text": "line1\nline2\rend"}});
    let s = serde_json::to_string(&v).unwrap();
    assert!(!s.contains('\n'), "JSON に生の LF が残る: {s:?}");
    assert!(!s.contains('\r'), "JSON に生の CR が残る: {s:?}");
    // SSE の 1 イベントはこの 1 行を data: に載せて `\n\n` で閉じる。
    let event = format!("event: content_block_delta\ndata: {s}\n\n");
    assert!(event.ends_with("\n\n"));
    assert_eq!(event.matches('\n').count(), 3);
}

// ---------------------------------------------------------------------------
// 8. dispatcher との結線 (drift 監査)
// ---------------------------------------------------------------------------

#[test]
fn json_senders_use_admin_head_and_body_len() {
    let s = squashed(&src("serve_flash.rs"));
    // task 3186: 未使用だった `send_text` は削除した (残る送信口だけを検査する)。
    for f in ["fnsend_json(", "fnsend_metrics("] {
        let i = s.find(f).unwrap_or_else(|| panic!("{f} が無い"));
        let rest = &s[i + f.len()..];
        let end = rest.find("fn").unwrap_or(rest.len());
        let body = &rest[..end];
        assert!(
            body.contains("admin_route::admin_head("),
            "{f} が admin_head を使っていない"
        );
        // Content-Length は本文のバイト数 (len()) で作る。
        assert!(
            body.contains("Content-Length:{}") && body.contains(".len()"),
            "{f} の Content-Length が本文長でない"
        );
    }
    // 生バイト送信も head() 経由 (= response_head = nosniff 付き)。
    let i = s
        .find("fnsend_bytes(")
        .unwrap_or_else(|| panic!("send_bytes が無い"));
    let rest = &s[i + "fnsend_bytes(".len()..];
    let end = rest.find("fn").unwrap_or(rest.len());
    assert!(
        rest[..end].contains("head("),
        "send_bytes が head() を通っていない"
    );
}

#[test]
fn cache_routes_go_through_send_json() {
    let s = squashed(&src("serve_flash.rs"));
    for route in ["path==\"/v1/cache/stats\"", "path==\"/v1/cache\""] {
        let i = s
            .find(route)
            .unwrap_or_else(|| panic!("{route} の分岐が無い"));
        let rest = &s[i..];
        // その分岐の近傍で send_json を呼んでいる (no-store 付きの送信口)。
        let window = &rest[..rest.len().min(240)];
        assert!(
            window.contains("send_json("),
            "{route} が send_json を通っていない: {window}"
        );
    }
}

#[test]
fn no_debug_output_in_response_path() {
    // 応答経路に診断出力を残さない (ヘッダ/本文に混ぜない)。
    let s = src("serve_flash_admin.rs");
    for bad in ["println!", "eprintln!", "dbg!", "print!"] {
        assert!(!s.contains(bad), "serve_flash_admin.rs に {bad} がある");
    }
}
