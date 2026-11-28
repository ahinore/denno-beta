//! task 2241: serve-flash の非推論 (管理) 経路の契約。
//!
//! `handle_req` は経路ごとに `if` を並べた手書きの dispatcher で、未知の経路と
//! 未対応メソッドをどちらも 404 で返していた。denno-server (axum) は
//! 「経路が無い = 404 / 経路はあるがメソッド違い = 405」で分けているので、
//! serve-flash 側の切り分けと応答ヘッダをここへ純関数として出し、ソケットも
//! モデルも無しに `tests/serve_flash_admin_audit_2241.rs` から固定できるようにする。
//!
//! 契約:
//!
//! 1. 経路は `?` 以降を捨ててから照合する (クエリは経路の一部ではない)。
//! 2. 既知の経路に未対応のメソッドは 405、未知の経路は 404。
//! 3. 応答本文に載せるのは `?` を落とした経路だけ。クエリ (資格情報が来る場所) は
//!    応答にもログにも回さない。
//! 4. 資格情報の検査は無い。serve-flash の待ち受けは既定で 127.0.0.1 で、
//!    管理経路の保護はバインド先だけ。ここに認証の状態は持たない
//!    (半端な認証を足して迂回可能な経路を作らない)。
//! 5. 管理応答 (JSON / text / metrics) は `Cache-Control: no-store`。状態や
//!    内部のパスを共有キャッシュに残さない。SSE は従来どおり `no-cache`。
//! 6. 全応答に `X-Content-Type-Options: nosniff` を付ける (MIME スニッフィング
//!    禁止。denno-server の応答ヘッダ衛生と同じ)。
//!
//! 数値経路 (decode / prefill) には触れない。

use serde_json::{json, Value};

/// 管理応答に必ず付けるキャッシュ指示。
pub const NO_STORE: &str = "Cache-Control: no-store\r\n";
/// 全応答に付ける MIME スニッフィング禁止 (denno-server と同じ)。
pub const NOSNIFF: &str = "X-Content-Type-Options: nosniff\r\n";

pub const STATUS_404: &str = "404 Not Found";
pub const STATUS_405: &str = "405 Method Not Allowed";
/// 経路とメソッドは揃っているのにチェーンが処理しなかった場合 (呼び出し側の誤り)。
pub const STATUS_INTERNAL: &str = "500 Internal Server Error";

/// 経路からクエリを落とす。空になったら `/` (要求行の空 target を根に寄せる)。
pub fn strip_query(raw: &str) -> &str {
    let path = raw.split('?').next().unwrap_or("");
    if path.is_empty() {
        "/"
    } else {
        path
    }
}

/// 既知の非推論経路のメソッド表。`None` は「経路そのものが無い」。
///
/// `GET /metrics` は `DENNO_METRICS` のゲートで経路ごと消えるため、ここには
/// 載せない (ゲート off のときは 404 のまま)。`POST /v1/abort` は生成中でも
/// 受ける別経路なので載せない。
pub fn allowed_methods(path: &str) -> Option<&'static [&'static str]> {
    if path.starts_with("/v1/steer/snapshots/") {
        // 名前が空でも経路としては存在する (DELETE が 400 で理由を返す)。
        return Some(&["DELETE"]);
    }
    Some(match path {
        "/health" | "/healthz" | "/v1/models" | "/ready" | "/v1/limits" | "/v1/model/shape"
        | "/v1/model/choices" | "/v1/cache/stats" | "/v1/experts/stats" | "/v1/steer"
        | "/v1/steer/export" | "/v1/telemetry/ws" => &["GET"],
        "/v1/cache" => &["GET", "DELETE"],
        "/v1/intervene" => &["GET", "POST", "DELETE"],
        "/v1/steer/apply" => &["POST", "DELETE"],
        "/v1/model/select"
        | "/v1/steer/record"
        | "/v1/steer/record/stop"
        | "/v1/steer/analyze"
        | "/v1/steer/import"
        | "/v1/steer/recipe/export"
        | "/v1/steer/recipe/import"
        | "/v1/messages" => &["POST"],
        _ => return None,
    })
}

/// その経路がそのメソッドを受けるか (メソッドは大文字小文字を区別する)。
pub fn is_allowed(method: &str, raw_path: &str) -> bool {
    match allowed_methods(strip_query(raw_path)) {
        Some(ms) => ms.contains(&method),
        None => false,
    }
}

/// 推論経路 (`POST /v1/messages`) か。dispatcher の最後の受け皿の手前で使う。
pub fn is_inference(method: &str, raw_path: &str) -> bool {
    method == "POST" && strip_query(raw_path) == "/v1/messages"
}

/// dispatcher が処理しなかった要求の応答 (状態 + 本文)。
///
/// 405 と 404 の本文に載せるのは `?` を落とした経路だけ。クエリは返さない。
pub fn reject(method: &str, raw_path: &str) -> (&'static str, Value) {
    let path = strip_query(raw_path);
    match allowed_methods(path) {
        Some(_) if !is_allowed(method, path) => (
            STATUS_405,
            json!({"type": "error", "error": {
                "type": "invalid_request_error",
                "message": format!("{method} は {path} では使えない"),
            }}),
        ),
        // 経路もメソッドも揃っている = チェーンの側の抜け。404 に化けさせない。
        Some(_) => (
            STATUS_INTERNAL,
            json!({"type": "error", "error": {
                "type": "api_error",
                "message": "route not dispatched",
            }}),
        ),
        None => (
            STATUS_404,
            json!({"type": "error", "error": {
                "type": "not_found_error",
                "message": path,
            }}),
        ),
    }
}

/// 応答のヘッダ (管理応答以外もこの形)。`nosniff` を必ず付ける。
pub fn response_head(status: &str, ctype: &str, extra: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n{NOSNIFF}{extra}\r\n"
    )
}

/// 管理応答 (JSON / text / metrics) のヘッダ。`no-store` を必ず付ける。
pub fn admin_head(status: &str, ctype: &str, extra: &str) -> String {
    response_head(status, ctype, &format!("{NO_STORE}{extra}"))
}
