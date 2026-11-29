//! Task 2241: serve-flash の非推論 (管理) 経路の契約監査。
//!
//! 対象は `src/serve_flash.rs` の `handle_req` が並べている `/health`、
//! `/v1/models`、`/v1/cache*`、`/v1/steer*` などの経路。task 2241 で
//! 「経路の有無 / メソッドの可否 / 応答ヘッダ」を `src/serve_flash_admin.rs` の
//! 純関数へ出したので、ソケットもモデルも無しに実装そのものを叩ける
//! (`serve_flash_http_audit_2101.rs` と同じ `#[path]` の取り込み)。
//!
//! 固定する契約:
//!
//! 1. 経路は `?` 以降を捨ててから照合する。クエリは応答にも回さない。
//! 2. 既知の経路に未対応のメソッドは 405、未知の経路は 404
//!    (denno-server の `method_not_allowed_fallback` と同じ切り分け)。
//! 3. メソッドは大文字小文字を区別する (`get` は 405)。
//! 4. 管理応答 (JSON / text / metrics) は `Cache-Control: no-store`。
//! 5. 管理経路に資格情報の検査は無い (待ち受けは既定で 127.0.0.1)。
//!    中途半端な認証状態を持たない = 迂回できる経路を作らない。
//! 6. どの壊れ方でも panic せず、404 / 405 に閉じ、応答に内部パスやクエリを
//!    漏らさない。
//!
//! 数値経路 (decode / prefill) には触れない。

#[allow(dead_code)]
#[path = "../src/serve_flash_admin.rs"]
mod admin_route;

use admin_route::{
    admin_head, allowed_methods, is_allowed, is_inference, reject, response_head, strip_query,
    NO_STORE, STATUS_404, STATUS_405, STATUS_INTERNAL,
};
use serde_json::Value;
use std::path::Path;

const METHODS: [&str; 8] = [
    "GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS", "TRACE",
];

/// dispatcher が並べている非推論経路 (テスト側で独立に列挙する)。
/// 表と実装がずれたらここが落ちる。
const ROUTES: [(&str, &[&str]); 24] = [
    ("/health", &["GET"]),
    ("/healthz", &["GET"]),
    ("/v1/models", &["GET"]),
    ("/ready", &["GET"]),
    ("/v1/limits", &["GET"]),
    ("/v1/model/shape", &["GET"]),
    ("/v1/model/choices", &["GET"]),
    ("/v1/model/select", &["POST"]),
    ("/v1/cache", &["GET", "DELETE"]),
    ("/v1/cache/stats", &["GET"]),
    ("/v1/experts/stats", &["GET"]),
    ("/v1/intervene", &["GET", "POST", "DELETE"]),
    ("/v1/steer", &["GET"]),
    ("/v1/steer/record", &["POST"]),
    ("/v1/steer/record/stop", &["POST"]),
    ("/v1/steer/apply", &["POST", "DELETE"]),
    ("/v1/steer/analyze", &["POST"]),
    ("/v1/steer/export", &["GET"]),
    ("/v1/steer/import", &["POST"]),
    ("/v1/steer/recipe/export", &["POST"]),
    ("/v1/steer/recipe/import", &["POST"]),
    ("/v1/steer/snapshots/", &["DELETE"]),
    ("/v1/telemetry/ws", &["GET"]),
    ("/v1/messages", &["POST"]),
];

fn src(name: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn squashed(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn body_text(v: &Value) -> String {
    v.to_string()
}

// ---------------------------------------------------------------------------
// 経路表とメソッド
// ---------------------------------------------------------------------------

/// 表に載っている経路とメソッドは通り、他のメソッドは 405。
#[test]
fn route_table_allows_only_listed_methods() {
    for (path, allowed) in ROUTES {
        let got = allowed_methods(path).unwrap_or_else(|| panic!("{path} が表に無い"));
        assert_eq!(got, allowed, "{path}");
        for m in METHODS {
            let want = allowed.contains(&m);
            assert_eq!(is_allowed(m, path), want, "{m} {path}");
        }
    }
}

/// 未知の経路は 404、既知の経路のメソッド違いは 405。500 は出さない。
#[test]
fn unknown_path_is_404_and_wrong_method_is_405() {
    for (path, allowed) in ROUTES {
        for m in METHODS {
            let (status, body) = reject(m, path);
            if allowed.contains(&m) {
                // dispatcher が処理する組み合わせが reject に来たら実装の抜け。
                assert_eq!(status, STATUS_INTERNAL, "{m} {path}");
                continue;
            }
            assert_eq!(status, STATUS_405, "{m} {path} -> {body}");
            assert_eq!(body["error"]["type"], "invalid_request_error", "{m} {path}");
        }
    }
    for path in [
        "/",
        "/nope",
        "/v1",
        "/v1/cache/stats/",
        "/v1/models/x",
        "/v2/models",
    ] {
        let (status, body) = reject("GET", path);
        assert_eq!(status, STATUS_404, "{path} -> {body}");
        assert_eq!(body["error"]["type"], "not_found_error", "{path}");
    }
}

/// メソッドは大文字小文字を区別する (小文字は経路の表に一致しない)。
#[test]
fn method_matching_is_case_sensitive() {
    for m in ["get", "Get", "post", "delete"] {
        let (status, _) = reject(m, "/health");
        assert_eq!(status, STATUS_405, "{m}");
    }
    assert!(!is_allowed("get", "/health"));
    assert!(is_allowed("GET", "/health"));
}

/// スナップショットは前方一致で、名前が空でも経路としては存在する
/// (空の名前は DELETE 側が 400 で理由を返す)。
#[test]
fn snapshot_prefix_is_a_known_route() {
    assert_eq!(
        allowed_methods("/v1/steer/snapshots/"),
        Some(&["DELETE"][..])
    );
    assert_eq!(
        allowed_methods("/v1/steer/snapshots/ablit_A"),
        Some(&["DELETE"][..])
    );
    assert!(is_allowed("DELETE", "/v1/steer/snapshots/ablit_A"));
    assert_eq!(reject("GET", "/v1/steer/snapshots/ablit_A").0, STATUS_405);
    // 末尾スラッシュが無いものは別経路 (存在しない)。
    assert_eq!(allowed_methods("/v1/steer/snapshots"), None);
    assert_eq!(reject("DELETE", "/v1/steer/snapshots").0, STATUS_404);
}

/// 推論経路だけが dispatcher の最後の受け皿を通る。
#[test]
fn only_post_messages_is_inference() {
    assert!(is_inference("POST", "/v1/messages"));
    assert!(is_inference("POST", "/v1/messages?stream=1"));
    for (m, p) in [
        ("GET", "/v1/messages"),
        ("POST", "/v1/messages/x"),
        ("POST", "/health"),
        ("PUT", "/v1/messages"),
    ] {
        assert!(!is_inference(m, p), "{m} {p}");
    }
}

/// ゲートで消える経路 (`/metrics`) と読み取りスレッドが受ける `/v1/abort` は
/// 表に載せない (載せると 405 になって、無効時の 404 が壊れる)。
#[test]
fn gated_and_early_routes_are_not_in_the_table() {
    assert_eq!(allowed_methods("/metrics"), None);
    assert_eq!(reject("GET", "/metrics").0, STATUS_404);
    assert_eq!(allowed_methods("/v1/abort"), None);
    assert_eq!(reject("POST", "/v1/abort").0, STATUS_404);
}

// ---------------------------------------------------------------------------
// クエリの切り落としと反射
// ---------------------------------------------------------------------------

#[test]
fn strip_query_drops_everything_after_the_question_mark() {
    assert_eq!(strip_query("/health"), "/health");
    assert_eq!(strip_query("/health?x=1"), "/health");
    assert_eq!(
        strip_query("/v1/steer/export?name=A&format=json"),
        "/v1/steer/export"
    );
    assert_eq!(strip_query("/a?b?c"), "/a");
    assert_eq!(strip_query("/health?"), "/health");
    // 空 target は根に寄せる (dispatcher の既定と同じ)。
    assert_eq!(strip_query(""), "/");
    assert_eq!(strip_query("?"), "/");
}

/// クエリに資格情報が来ても、応答本文には一切出さない。
#[test]
fn credentials_in_query_are_never_reflected() {
    let secrets = [
        "api_key=SECRET123",
        "token=ghp_deadbeef",
        "authorization=Bearer%20zzz",
    ];
    for q in secrets {
        for path in ["/v1/nope", "/health", "/v1/cache/stats", "/v1/steer/export"] {
            let raw = format!("{path}?{q}");
            let (status, body) = reject("GET", &raw);
            let text = body_text(&body);
            let leaked = q.split('=').nth(1).unwrap_or(q);
            assert!(!text.contains(leaked), "{raw} -> {text}");
            assert!(!text.contains(q), "{raw} -> {text}");
            // 経路の照合もクエリの影響を受けない。
            let plain = reject("GET", path);
            assert_eq!(status, plain.0, "{raw}");
        }
    }
}

/// 応答本文に出るのは `?` を落とした経路だけで、内部パスは出さない。
#[test]
fn error_bodies_carry_only_the_request_path() {
    let (_, body) = reject("GET", "/v1/nope");
    assert_eq!(body["error"]["message"], "/v1/nope");
    let (_, body) = reject("GET", "/v1/nope?x=1");
    assert_eq!(body["error"]["message"], "/v1/nope");

    for path in ["/health", "/v1/cache", "/v1/steer/apply"] {
        let (_, body) = reject("PATCH", path);
        let text = body_text(&body);
        for bad in ["/home/", "/work/", "src/", "denno-dev", ".rs"] {
            assert!(!text.contains(bad), "{path} -> {text}");
        }
    }
}

// ---------------------------------------------------------------------------
// 応答ヘッダ
// ---------------------------------------------------------------------------

/// 管理応答のヘッダは `Cache-Control: no-store` を 1 本だけ持つ。
#[test]
fn admin_headers_are_no_store() {
    assert_eq!(NO_STORE, "Cache-Control: no-store\r\n");
    for (status, ctype) in [
        ("200 OK", "application/json"),
        ("400 Bad Request", "application/json"),
        ("404 Not Found", "application/json"),
        ("405 Method Not Allowed", "application/json"),
        ("200 OK", "text/plain; charset=utf-8"),
        ("200 OK", "text/plain; version=0.0.4; charset=utf-8"),
    ] {
        let h = admin_head(status, ctype, "Content-Length: 3\r\n");
        assert!(h.starts_with(&format!("HTTP/1.1 {status}\r\n")), "{h}");
        assert!(h.contains(&format!("Content-Type: {ctype}\r\n")), "{h}");
        assert_eq!(h.matches("Cache-Control:").count(), 1, "{h}");
        assert!(h.contains("Cache-Control: no-store\r\n"), "{h}");
        assert!(h.ends_with("\r\n\r\n"), "{h}");
    }
    // SSE と添付は従来のヘッダのまま (no-store を足さない)。
    let h = response_head("200 OK", "text/event-stream", "Cache-Control: no-cache\r\n");
    assert!(!h.contains("no-store"), "{h}");
    assert_eq!(h.matches("Cache-Control:").count(), 1, "{h}");
}

// ---------------------------------------------------------------------------
// 実装との結線 (drift 監査)
// ---------------------------------------------------------------------------

/// 表に載せた経路は dispatcher のソースに実在する (表だけ先行して腐らない)。
#[test]
fn every_tabled_route_exists_in_the_dispatcher() {
    let s = src("serve_flash.rs");
    for (path, _) in ROUTES {
        assert!(
            s.contains(&format!("\"{path}\"")),
            "{path} が dispatcher に無い"
        );
    }
}

/// dispatcher の最後の受け皿は表の判定を通る (404 直書きに戻っていない)。
#[test]
fn dispatcher_uses_the_contract() {
    let s = squashed(&src("serve_flash.rs"));
    assert!(
        s.contains("if!admin_route::is_inference(&req.method,&path){"),
        "推論経路の判定が契約関数を通っていない"
    );
    assert!(
        s.contains("let(status,body)=admin_route::reject(&req.method,&path);"),
        "404 / 405 の切り分けが契約関数を通っていない"
    );
    assert!(
        s.contains("letpath=admin_route::strip_query(&req.path).to_string();"),
        "経路のクエリ落としが契約関数を通っていない"
    );
    // 管理応答の送信口は no-store 付きのヘッダ組み立てを使う。
    // task 3186: 未使用だった `send_text` は削除した (残る送信口だけを検査する)。
    for f in ["fnsend_json(", "fnsend_metrics("] {
        let i = s.find(f).unwrap_or_else(|| panic!("{f} が無い"));
        let rest = &s[i + f.len()..];
        let end = rest.find("fn").unwrap_or(rest.len());
        assert!(
            rest[..end].contains("admin_route::admin_head("),
            "{f} が admin_head を使っていない"
        );
    }
    // SSE は従来どおり no-cache (no-store を二重に付けない)。
    let i = s.find("letwant_stream=").unwrap_or(0);
    assert!(
        s[i..].contains("Cache-Control:no-cache"),
        "SSE の no-cache が消えた"
    );
}

/// 管理経路には認証の状態を持たない (資格情報を読む口が無い)。
///
/// serve-flash の待ち受けは既定で 127.0.0.1。中途半端な認証を足すと
/// 「ヘッダを付けないクライアントが通る」迂回になるので、ここでは
/// 認証そのものを持たないことを契約として固定する。
#[test]
fn admin_module_holds_no_credentials_state() {
    let s = src("serve_flash_admin.rs").to_lowercase();
    for bad in [
        "authorization",
        "bearer",
        "api_key",
        "apikey",
        "cookie",
        "password",
        "secret",
    ] {
        assert!(
            !s.contains(bad),
            "管理経路の契約に資格情報の語が入っている: {bad}"
        );
    }
    // 判定の入力はメソッドと経路だけ (ヘッダを受け取らない)。
    let squashed = squashed(&src("serve_flash_admin.rs"));
    assert!(squashed.contains("pubfnis_allowed(method:&str,raw_path:&str)->bool{"));
    assert!(squashed.contains("pubfnreject(method:&str,raw_path:&str)->(&'staticstr,Value){"));
}

// ---------------------------------------------------------------------------
// 壊れた入力
// ---------------------------------------------------------------------------

/// 壊れた / 攻撃的な経路でも panic せず、404 か 405 に閉じる。
#[test]
fn malformed_paths_fail_closed() {
    let mut paths: Vec<String> = vec![
        String::new(),
        "/".into(),
        "//".into(),
        "///".into(),
        "/.".into(),
        "/..".into(),
        "/v1/../health".into(),
        "/v1/%2e%2e/health".into(),
        "/health/".into(),
        "/HEALTH".into(),
        "/v1/Cache/stats".into(),
        "/health?x".into(),
        "/?".into(),
        "/#frag".into(),
        "/v1/cache/stats#x?y".into(),
        "/v1/steer/snapshots/".into(),
        "/v1/steer/snapshots/../../etc/passwd".into(),
        "/v1/steer/snapshots/%00".into(),
        "/health%00".into(),
        "/a\r\nX: 1".into(),
        "/\u{0}\u{1}\u{7f}".into(),
        "/ヘルス".into(),
        "/v1/messages/../cache".into(),
        format!("/{}", "a".repeat(8192)),
        format!("/v1/{}", "b/".repeat(2000)),
    ];
    for b in 0u8..=0x7f {
        paths.push(format!("/v1/cache{}", b as char));
    }

    for p in &paths {
        for m in ["GET", "POST", "DELETE", "HEAD", ""] {
            let (status, body) = reject(m, p);
            if is_allowed(m, p) {
                // dispatcher が処理する組み合わせが reject に来たら実装の抜け。
                assert_eq!(status, STATUS_INTERNAL, "{m} {p:?} -> {body}");
            } else {
                assert!(
                    status == STATUS_404 || status == STATUS_405,
                    "{m} {p:?} -> {status} {body}"
                );
            }
            // 応答は常に JSON の封筒で、クエリを反射しない。
            assert!(body.get("type").is_some(), "{m} {p:?} -> {body}");
            if let Some(q) = p.split_once('?').map(|(_, q)| q) {
                if !q.is_empty() {
                    // 反射が起きるのは message (経路を載せる場所) だけ。
                    let msg = body["error"]["message"].as_str().unwrap_or("");
                    assert!(!msg.contains(q), "{m} {p:?} -> {body}");
                    if q.len() >= 6 {
                        assert!(!body_text(&body).contains(q), "{m} {p:?} -> {body}");
                    }
                }
            }
        }
        // 経路としても壊れない。
        let _ = is_allowed("GET", p);
        let _ = is_inference("POST", p);
        assert!(!strip_query(p).contains('?'));
    }
}
