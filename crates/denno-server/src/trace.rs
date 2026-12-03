//! task 4014: 推論イベントの JSONL トレースライタ。
//!
//! serve 中に発生したイベント (セッション開始/終了、ステップ、トークン確定など) を
//! 1 行 1 JSON のファイルへ追記する。設計上の契約:
//!
//! - **1 イベント = 1 行**: 文字列中の改行・NUL・引用符・バックスラッシュ・
//!   制御文字は `serde_json` がエスケープする。書く行に生の改行は入らない。
//! - **行のインターリーブ無し**: 書き込みは `Mutex<File>` を 1 回取り、
//!   1 行ぶんを `write_all` でまとめて書く。複数スレッド / 複数タスクが
//!   同じライタへ同時に書いても、行の途中に別の行が混ざらない。
//! - **資格情報を書かない**: `authorization` / `api_key` / `token` / `secret` 等の
//!   キーの文字列値、`Bearer <token>`、`sk-...` など既知の資格情報形式、
//!   および起動時に設定された API キー (カンマ区切りの各値) を `REDACTED` に置換する。
//! - **panic しない**: 親ディレクトリが無い / 親がファイル / 公開先がディレクトリ /
//!   書き込み権限が無い、のいずれでも `open` は `Err` を返す。書き込みエラーは
//!   `Err` を返し、呼び出し元 (serve 経路) を落とさない。Mutex が poison されても
//!   中身を取り出して続行する ([`crate::lock_recover`] と同じ方針)。
//!
//! 数値経路・サンプリング・既定値には一切触れない (トレース出力だけの追加)。

use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::Value;

/// 秘匿した値の置換文字列。
const REDACTED: &str = "REDACTED";

/// キー名が資格情報を表すか (ASCII 英数字以外を落として小文字化して比較)。
///
/// `token` は `prompt_tokens` / `output_tokens` のような複数形と区別する
/// (`tokens` で終わるキーは対象外)。値が数値のときは置換しないので、
/// テレメトリの `token` (トークン ID) はそのまま残る。
fn is_sensitive_key(key: &str) -> bool {
    let norm: String = key
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    matches!(
        norm.as_str(),
        "authorization"
            | "apikey"
            | "xapikey"
            | "token"
            | "accesstoken"
            | "refreshtoken"
            | "secret"
            | "clientsecret"
            | "password"
            | "cookie"
            | "setcookie"
            | "bearer"
    ) || norm.ends_with("apikey")
        || norm.ends_with("secret")
        || norm.ends_with("password")
        || (norm.ends_with("token") && !norm.ends_with("tokens"))
}

/// `Bearer <token>` のトークン部分を `REDACTED` にする。
/// 大文字小文字は問わない。`bearer` の直前が英数字なら語の途中とみなして触らない。
fn redact_bearer_tokens(s: &str) -> String {
    let bytes = s.as_bytes();
    let lower = s.to_ascii_lowercase();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        let Some(rel) = lower[i..].find("bearer") else {
            out.push_str(&s[i..]);
            break;
        };
        let start = i + rel;
        out.push_str(&s[i..start]);
        let boundary = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        if !boundary {
            out.push_str(&s[start..start + 6]);
            i = start + 6;
            continue;
        }
        out.push_str(&s[start..start + 6]);
        let mut j = start + 6;
        let mut saw_space = false;
        while j < s.len() && bytes[j].is_ascii_whitespace() {
            saw_space = true;
            j += 1;
        }
        if !saw_space {
            i = j;
            continue;
        }
        let token_start = j;
        while j < s.len()
            && !bytes[j].is_ascii_whitespace()
            && !matches!(bytes[j], b'"' | b'\'' | b',' | b';' | b'}' | b']')
        {
            j += 1;
        }
        if j > token_start {
            out.push(' ');
            out.push_str(REDACTED);
        }
        i = j;
    }
    out
}

/// 文字列 1 個から資格情報を消す (明示シークレット → Bearer → 既知の形式)。
fn scrub_str(s: &str, secrets: &[String]) -> String {
    let mut out = s.to_string();
    for secret in secrets {
        if !secret.is_empty() && out.contains(secret) {
            out = out.replace(secret.as_str(), REDACTED);
        }
    }
    let out = redact_bearer_tokens(&out);
    crate::redact_credential_tokens(&out)
}

/// JSON 値を再帰的に秘匿する。キー名が資格情報なら文字列値を丸ごと置換し、
/// それ以外の文字列は中に含まれるシークレットを置換する。
fn redact_value(v: &Value, secrets: &[String]) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, val) in map {
                let key = scrub_str(k, secrets);
                let redacted = if is_sensitive_key(&key) {
                    match val {
                        Value::String(_) => Value::String(REDACTED.to_string()),
                        _ => redact_value(val, secrets),
                    }
                } else {
                    redact_value(val, secrets)
                };
                out.insert(key, redacted);
            }
            Value::Object(out)
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|x| redact_value(x, secrets)).collect())
        }
        Value::String(s) => Value::String(scrub_str(s, secrets)),
        other => other.clone(),
    }
}

/// 追記専用の JSONL トレースライタ。
///
/// 1 個を `Arc` で共有し、複数スレッド / タスクから `write_event` を呼んでよい。
pub struct TraceWriter {
    path: PathBuf,
    file: Mutex<std::fs::File>,
    secrets: Vec<String>,
}

impl TraceWriter {
    /// 親ディレクトリを作らずに `path` を開く (無ければ作る・あれば追記)。
    ///
    /// 親が無い / 親がファイル / `path` がディレクトリ / 権限が無い、は `Err`。
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::open_with_secrets(path, Vec::new())
    }

    /// 明示的なシークレット列 (API キー等) を伏せるライタを開く。
    ///
    /// 空文字のシークレットは無視する (全文字列を置換してしまうため)。
    pub fn open_with_secrets(path: impl AsRef<Path>, secrets: Vec<String>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if path.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "trace writer: empty path",
            ));
        }
        if path.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("trace writer: target is a directory: {}", path.display()),
            ));
        }
        // 親ディレクトリは作らない。無ければ `open` が NotFound を返す。
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let secrets = secrets.into_iter().filter(|s| !s.is_empty()).collect();
        Ok(Self {
            path,
            file: Mutex::new(file),
            secrets,
        })
    }

    /// 起動時の `--api-key` / `--api-keys` / `DENNO_API_KEYS` の正規化済み文字列
    /// (カンマ区切り) をそのまま渡す。各キーを伏せる。
    pub fn open_with_api_keys(path: impl AsRef<Path>, api_keys: Option<&str>) -> io::Result<Self> {
        let secrets = api_keys
            .map(|keys| {
                keys.split(',')
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        Self::open_with_secrets(path, secrets)
    }

    /// 追記先のパス。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// イベント 1 個を 1 行の JSON として追記する。
    ///
    /// 資格情報は書く前に伏せる。エラーは `Err` で返し、panic しない。
    pub fn write_event(&self, event: &Value) -> io::Result<()> {
        let redacted = redact_value(event, &self.secrets);
        let mut line = serde_json::to_string(&redacted)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        // serde_json は生の改行を出さないが、防御的に 1 行であることを保証する。
        debug_assert!(!line.contains('\n') && !line.contains('\r'));
        line.push('\n');
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.write_all(line.as_bytes())?;
        file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_keys_are_recognized_without_hitting_token_counts() {
        for k in [
            "authorization",
            "Authorization",
            "api_key",
            "x-api-key",
            "apiKey",
            "access_token",
            "client_secret",
            "password",
            "Cookie",
        ] {
            assert!(is_sensitive_key(k), "{k} は秘匿対象");
        }
        for k in ["prompt_tokens", "output_tokens", "model", "token", "kind"] {
            let expected = k == "token";
            assert_eq!(is_sensitive_key(k), expected, "{k}");
        }
    }

    #[test]
    fn bearer_scrub_handles_case_and_boundaries() {
        assert_eq!(
            redact_bearer_tokens("Authorization: Bearer abc.def-123"),
            "Authorization: Bearer REDACTED"
        );
        assert_eq!(redact_bearer_tokens("bearer    tok"), "bearer REDACTED");
        // 語の途中は触らない
        assert_eq!(redact_bearer_tokens("unbearerable"), "unbearerable");
    }
}
