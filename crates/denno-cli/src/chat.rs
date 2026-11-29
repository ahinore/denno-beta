//! task 861: `denno chat` — 起動中の denno サーバーと話す対話 REPL。
//!
//! `--api anthropic` は `/v1/messages`、`--api openai` は
//! `/v1/chat/completions` を SSE (`stream: true`) で叩き、届いた text delta を
//! その場で stdout へ書く (バッファに貯めて最後に出すことはしない)。
//! REPL のプロンプト・ヘルプ・統計は stderr に出すので、stdout は
//! アシスタントのトークンだけになる (パイプで使いやすい)。
//!
//! スラッシュコマンド: `/help` `/reset` `/stats` `/save <file.json>`
//! `/load <file.json>` `/steer` `/exit`。`/steer` はサーバーの `GET /v1/steer`
//! (現在記録中/適用中のステアリングの状態) をそのまま表示する。
//!
//! モデル名は `--model` で上書きできる。未指定なら `GET /v1/models` の先頭 id を
//! 使う (Anthropic 経路は model 名の一致を要求するため)。解決に失敗しても
//! 空文字で送る (OpenAI 経路は空を許す)。
//!
//! task 2811: パイプ入力の監査で次を直した。
//! - `GET /v1/models` は最初のターンまで遅延する (空 stdin で即 EOF のとき
//!   HTTP を 1 本も出さずに終わる)。
//! - 1 行の上限 (`DENNO_CHAT_MAX_LINE_BYTES`、既定 1 MiB) を超えた行は
//!   読み捨てて続行する (改行までをバッファに溜めない)。
//! - `EINTR` は読み直す。stdout の `EPIPE` (`| head` 等) はエラー表示せず
//!   セッション終了として扱う。
//! - `/save` `/load` は `..` を含むパス (env で解除可) と、通常ファイルでない
//!   パス (FIFO / ディレクトリ / デバイス) を拒否する。FIFO を読むと
//!   書き手が来るまで REPL が固まるため。

use crate::bench::{Api, SseEvent, SseParser};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::path::{Component, Path};
use std::time::{Duration, Instant};

/// `denno chat` の設定。
#[derive(Debug, Clone)]
pub struct ChatOptions {
    pub url: String,
    pub api: Api,
    pub system: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub timeout_secs: u64,
    /// 空なら `GET /v1/models` から解決する。
    pub model: Option<String>,
    pub api_key: Option<String>,
}

/// 1 ターン分の実測値。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnStats {
    /// リクエスト送信から最初の text delta まで。
    pub ttft_ms: f64,
    /// 最初の delta から最後の delta まで / (出力トークン - 1)。
    pub tpot_ms: f64,
    /// リクエスト送信からストリーム終端まで。
    pub elapsed_ms: f64,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub chars: usize,
    pub stop_reason: Option<String>,
}

/// 会話 1 発話。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    fn user(content: &str) -> Message {
        Message {
            role: "user".into(),
            content: content.to_string(),
        }
    }

    fn assistant(content: &str) -> Message {
        Message {
            role: "assistant".into(),
            content: content.to_string(),
        }
    }
}

/// `/save` が書くファイル。`/load` はこの形 (version は任意) を読む。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationFile {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub api: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub system: Option<String>,
    /// `/save` は必ず書くので既定値は持たない。`messages` の無い JSON を
    /// `/load` すると履歴が空で上書きされてしまうため、欠落はエラーにする。
    pub messages: Vec<Message>,
}

fn default_version() -> u32 {
    1
}

/// 1 行の既定上限 (バイト)。`DENNO_CHAT_MAX_LINE_BYTES` で上書きできる。
pub const DEFAULT_MAX_LINE_BYTES: usize = 1 << 20;

/// 1 行の上限。0 や壊れた値は既定に落とす。
pub fn max_line_bytes() -> usize {
    std::env::var("DENNO_CHAT_MAX_LINE_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_LINE_BYTES)
}

/// `read_line_capped` の結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LineRead {
    /// これ以上読むものは無い (EOF)。
    Eof,
    /// 1 行 (改行は含まない)。
    Line(Vec<u8>),
    /// 上限を超えた行。改行までは読み捨てたので次の行から続く。
    TooLong,
}

/// 改行までを上限付きで読む。
///
/// `BufRead::read_until` は改行までを無条件にバッファへ積むので、改行の無い
/// 巨大入力 (壊れたパイプ) でメモリを食い潰す。ここでは `fill_buf` を回して
/// 上限を超えたら溜めるのをやめ、改行までを捨てる。`EINTR` は読み直す。
pub fn read_line_capped<R: BufRead>(reader: &mut R, max: usize) -> std::io::Result<LineRead> {
    let mut buf: Vec<u8> = Vec::new();
    let mut overlong = false;
    let mut saw_any = false;
    loop {
        let chunk = match reader.fill_buf() {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if chunk.is_empty() {
            if !saw_any {
                return Ok(LineRead::Eof);
            }
            return Ok(if overlong {
                LineRead::TooLong
            } else {
                LineRead::Line(buf)
            });
        }
        saw_any = true;
        let (take, done) = match chunk.iter().position(|&b| b == b'\n') {
            Some(p) => (p + 1, true),
            None => (chunk.len(), false),
        };
        let payload = take - usize::from(done);
        if !overlong {
            if buf.len() + payload > max {
                overlong = true;
                buf = Vec::new();
            } else {
                buf.extend_from_slice(&chunk[..payload]);
            }
        }
        reader.consume(take);
        if done {
            return Ok(if overlong {
                LineRead::TooLong
            } else {
                LineRead::Line(buf)
            });
        }
    }
}

/// スラッシュコマンドのパス引数を検査する。
///
/// `..` を含むパスは既定で拒否する (`DENNO_CHAT_ALLOW_PARENT_PATHS=1` で解除)。
/// NUL バイトはパスとして不正なので、OS のエラーに落とす前に弾く。
fn user_path(arg: &str) -> Result<&Path> {
    if arg.contains('\0') {
        bail!("invalid path (NUL byte)");
    }
    let allow_parent = std::env::var("DENNO_CHAT_ALLOW_PARENT_PATHS")
        .ok()
        .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    if !allow_parent
        && Path::new(arg)
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        bail!("refusing path with '..' (set DENNO_CHAT_ALLOW_PARENT_PATHS=1 to allow): {arg}");
    }
    Ok(Path::new(arg))
}

/// スラッシュコマンドの引数を解析する。
///
/// 引数全体を同じ引用符 (`"` または `'`) で囲んだ場合は外す。パスに空白を
/// 含めるときに `/save "my file.json"` と書けるようにするため。閉じ引用符が
/// 無い入力は、意図しないファイル名として扱わずエラーにする。
fn unquote_arg(arg: &str) -> Result<&str> {
    let bytes = arg.as_bytes();
    if let Some(&first) = bytes.first() {
        if first == b'"' || first == b'\'' {
            if bytes.len() >= 2 && bytes[bytes.len() - 1] == first {
                return Ok(&arg[1..arg.len() - 1]);
            }
            bail!("unbalanced quote in argument: {arg}");
        }
    }
    Ok(arg)
}

/// 通常ファイルでないパス (FIFO / ディレクトリ / デバイス) を弾く。
///
/// FIFO を `/load` すると書き手が来るまで `read_to_string` が返らず REPL が
/// 固まる。`/save` も同じ理由で書き込みがブロックする。
fn require_regular_file(path: &Path, what: &str) -> Result<()> {
    match std::fs::metadata(path) {
        Ok(m) if m.is_file() => Ok(()),
        Ok(_) => bail!("{what} {} is not a regular file", path.display()),
        // 存在しないパスは呼び出し側の open/write に任せる (エラー文言が具体的)。
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(anyhow::Error::new(e)).with_context(|| format!("stat {}", path.display())),
    }
}

/// anyhow の鎖に `BrokenPipe` が含まれるか。
fn is_broken_pipe(err: &anyhow::Error) -> bool {
    err.chain().any(|c| {
        c.downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::BrokenPipe)
    })
}

/// 対話 1 セッション。HTTP クライアントと履歴を持つ。
pub struct Session {
    opts: ChatOptions,
    agent: ureq::Agent,
    base: String,
    api: Api,
    model: String,
    history: Vec<Message>,
    last_stats: Option<TurnStats>,
}

impl Session {
    pub fn new(opts: ChatOptions) -> Session {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(opts.timeout_secs.max(1)))
            .build();
        let base = opts.url.trim_end_matches('/').to_string();
        let api = opts.api;
        let model = opts.model.clone().unwrap_or_default();
        Session {
            opts,
            agent,
            base,
            api,
            model,
            history: Vec::new(),
            last_stats: None,
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    fn endpoint(&self) -> String {
        match self.api {
            Api::Anthropic => format!("{}/v1/messages", self.base),
            Api::Openai => format!("{}/v1/chat/completions", self.base),
        }
    }

    /// 認証ヘッダを付ける。`--api-key` 未指定なら何もしない。
    fn authed(&self, req: ureq::Request) -> ureq::Request {
        match &self.opts.api_key {
            Some(k) => req
                .set("x-api-key", k)
                .set("authorization", &format!("Bearer {k}")),
            None => req,
        }
    }

    /// `GET /v1/models` から先頭の id を取る。失敗は None。
    pub fn resolve_model(&mut self) -> Option<String> {
        if self.model.is_empty() {
            if let Some(id) = self.fetch_first_model() {
                self.model = id;
            }
        }
        if self.model.is_empty() {
            None
        } else {
            Some(self.model.clone())
        }
    }

    fn fetch_first_model(&self) -> Option<String> {
        let url = format!("{}/v1/models", self.base);
        let resp = self.authed(self.agent.get(&url)).call().ok()?;
        let v: Value = serde_json::from_str(&resp.into_string().ok()?).ok()?;
        Some(v["data"].get(0)?["id"].as_str()?.to_string())
    }

    fn request_messages(&self) -> Vec<Message> {
        let mut msgs = Vec::with_capacity(self.history.len() + 1);
        if let Some(sys) = &self.opts.system {
            msgs.push(Message {
                role: "system".into(),
                content: sys.clone(),
            });
        }
        msgs.extend(self.history.iter().cloned());
        msgs
    }

    fn build_body(&self, user_text: &str) -> String {
        let mut msgs = self.request_messages();
        msgs.push(Message::user(user_text));
        let msgs_json: Vec<Value> = msgs
            .iter()
            .map(|m| json!({"role": m.role, "content": m.content}))
            .collect();
        let mut body = json!({
            "model": self.model,
            "messages": msgs_json,
            "max_tokens": self.opts.max_tokens,
            "temperature": self.opts.temperature,
            "stream": true,
        });
        match self.api {
            Api::Anthropic => {
                // Anthropic は system を messages ではなくトップレベルに置く。
                // 互換サーバーはどちらでも受けるが、実サーバーに合わせる。
                if let Some(sys) = &self.opts.system {
                    body["system"] = json!(sys);
                }
                if let Some(arr) = body["messages"].as_array_mut() {
                    arr.retain(|m| m["role"] != "system");
                }
            }
            Api::Openai => {
                body["stream_options"] = json!({"include_usage": true});
            }
        }
        body.to_string()
    }

    /// 1 ターン送る。`out` へ text delta を到着順に書き、flush する。
    pub fn stream_turn(&mut self, user_text: &str, out: &mut dyn Write) -> Result<TurnStats> {
        let url = self.endpoint();
        let body = self.build_body(user_text);
        let start = Instant::now();
        let req = self
            .agent
            .post(&url)
            .set("content-type", "application/json")
            .set("accept", "text/event-stream");
        let resp = match self.authed(req).send_string(&body) {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                // Retry-After は 429/503 でだけ意味があるが、ヘッダがあれば
                // そのまま添える (利用者が待ち時間を判断できる)。
                let retry_after = r
                    .header("retry-after")
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty());
                let text = r.into_string().unwrap_or_default();
                let mut msg = format!("HTTP {code} from {url}: {}", summarize_body(&text));
                if let Some(ra) = retry_after {
                    msg.push_str(&format!(" (retry after {ra})"));
                }
                bail!("{msg}")
            }
            Err(e) => return Err(anyhow::Error::new(e)).with_context(|| format!("POST {url}")),
        };

        let mut reader = resp.into_reader();
        let mut parser = SseParser::new();
        let mut text = String::new();
        let mut stats = TurnStats::default();
        let mut first_delta: Option<Duration> = None;
        let mut last_delta: Option<Duration> = None;
        let mut pending: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut done = false;

        loop {
            let n = reader.read(&mut chunk).context("read SSE stream")?;
            if n == 0 {
                break;
            }
            pending.extend_from_slice(&chunk[..n]);
            while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                let raw: Vec<u8> = pending.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&raw).to_string();
                if let Some(ev) = parser.push_line(&line) {
                    let now = start.elapsed();
                    if handle_event(
                        self.api,
                        &ev,
                        now,
                        &mut stats,
                        &mut text,
                        &mut first_delta,
                        &mut last_delta,
                        out,
                    )? {
                        done = true;
                        break;
                    }
                }
            }
            if done {
                break;
            }
        }
        if !done {
            if !pending.is_empty() {
                let line = String::from_utf8_lossy(&pending).to_string();
                if let Some(ev) = parser.push_line(&line) {
                    let now = start.elapsed();
                    done = handle_event(
                        self.api,
                        &ev,
                        now,
                        &mut stats,
                        &mut text,
                        &mut first_delta,
                        &mut last_delta,
                        out,
                    )?;
                }
            }
            if !done {
                if let Some(ev) = parser.finish() {
                    let now = start.elapsed();
                    done = handle_event(
                        self.api,
                        &ev,
                        now,
                        &mut stats,
                        &mut text,
                        &mut first_delta,
                        &mut last_delta,
                        out,
                    )?;
                }
            }
        }
        // 終端イベント (anthropic: message_stop / openai: [DONE]) の前に切れた
        // ストリームは成功として扱わない。途中までの text は既に stdout へ
        // 出ているが、履歴には積まない (次のターンで同じ発話をやり直せる)。
        if !done {
            bail!(
                "stream truncated: no terminal event ({}) after {} chars",
                match self.api {
                    Api::Anthropic => "message_stop",
                    Api::Openai => "[DONE]",
                },
                text.chars().count()
            );
        }

        stats.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        stats.chars = text.chars().count();
        match (first_delta, last_delta) {
            (Some(f), Some(l)) => {
                stats.ttft_ms = f.as_secs_f64() * 1000.0;
                let n = stats.output_tokens.max(2) - 1;
                stats.tpot_ms = (l.saturating_sub(f)).as_secs_f64() * 1000.0 / n as f64;
            }
            _ => {
                if let Some(f) = first_delta {
                    stats.ttft_ms = f.as_secs_f64() * 1000.0;
                }
            }
        }

        // 履歴は成功したターンだけ積む (失敗したら会話を汚さない)。
        self.history.push(Message::user(user_text));
        self.history.push(Message::assistant(&text));
        self.last_stats = Some(stats.clone());
        Ok(stats)
    }

    /// `GET /v1/steer` を取って pretty JSON を返す。
    pub fn fetch_steer(&self) -> Result<String> {
        let url = format!("{}/v1/steer", self.base);
        let resp = match self.authed(self.agent.get(&url)).call() {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                bail!(
                    "GET /v1/steer: HTTP {code}{}",
                    if text.trim().is_empty() {
                        String::new()
                    } else {
                        format!(": {}", text.trim())
                    }
                )
            }
            Err(e) => return Err(anyhow::Error::new(e)).context("GET /v1/steer"),
        };
        let text = resp.into_string().context("read /v1/steer body")?;
        let v: Value = serde_json::from_str(&text)
            .with_context(|| format!("parse /v1/steer JSON: {}", text.trim()))?;
        Ok(serde_json::to_string_pretty(&v)?)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let file = ConversationFile {
            version: 1,
            api: match self.api {
                Api::Anthropic => "anthropic".into(),
                Api::Openai => "openai".into(),
            },
            model: self.model.clone(),
            system: self.opts.system.clone(),
            messages: self.history.clone(),
        };
        let text = serde_json::to_string_pretty(&file)?;
        // 途中で落ちても半端な JSON を残さない: 同じディレクトリの一時ファイルへ
        // 書いてから rename する (rename は同一ファイルシステム内で原子的)。
        let name = match path.file_name() {
            Some(name) => name,
            None => bail!("invalid save path {}", path.display()),
        };
        require_regular_file(path, "save target")?;
        let mut tmp_name = std::ffi::OsString::from(".");
        tmp_name.push(name);
        tmp_name.push(format!(".tmp-{}", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        std::fs::write(&tmp, text).with_context(|| format!("write {}", tmp.display()))?;
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(anyhow::Error::new(e))
                .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()));
        }
        Ok(())
    }

    pub fn load(&mut self, path: &Path) -> Result<usize> {
        require_regular_file(path, "load target")?;
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let file: ConversationFile = serde_json::from_str(&text)
            .with_context(|| format!("parse {} (expected /save format)", path.display()))?;
        for m in &file.messages {
            match m.role.as_str() {
                "user" | "assistant" | "system" => {}
                other => bail!("{}: unknown role {other:?}", path.display()),
            }
        }
        self.history = file.messages;
        self.last_stats = None;
        if self.model.is_empty() && !file.model.is_empty() {
            self.model = file.model;
        }
        Ok(self.history.len())
    }

    /// スラッシュコマンドを処理する。`Ok(false)` は `/exit`。
    pub fn handle_slash(&mut self, line: &str, ui: &mut dyn Write) -> Result<bool> {
        let line = line.trim();
        let (cmd, arg) = match line.split_once(char::is_whitespace) {
            Some((c, a)) => (c, a.trim()),
            None => (line, ""),
        };
        let arg = if arg.is_empty() {
            arg
        } else {
            unquote_arg(arg)?
        };
        match cmd {
            "/help" => {
                writeln!(ui, "slash commands:")?;
                writeln!(ui, "  /help             このヘルプ")?;
                writeln!(ui, "  /reset            履歴と統計を消す")?;
                writeln!(ui, "  /stats            直前ターンの TTFT/TPOT/トークン数")?;
                writeln!(ui, "  /save <file.json> 履歴を JSON へ保存")?;
                writeln!(ui, "  /load <file.json> 履歴を JSON から読む")?;
                writeln!(
                    ui,
                    "  /steer            GET /v1/steer (適用中のステアリング)"
                )?;
                writeln!(ui, "  /exit             終了 (Ctrl-D でも終了)")?;
            }
            "/reset" => {
                self.history.clear();
                self.last_stats = None;
                writeln!(ui, "history cleared")?;
            }
            "/stats" => match &self.last_stats {
                Some(s) => {
                    writeln!(
                        ui,
                        "ttft {:.1} ms / tpot {:.2} ms / in {} / out {} / {:.0} ms / {} chars{}",
                        s.ttft_ms,
                        s.tpot_ms,
                        s.input_tokens,
                        s.output_tokens,
                        s.elapsed_ms,
                        s.chars,
                        s.stop_reason
                            .as_deref()
                            .map(|r| format!(" / stop {r}"))
                            .unwrap_or_default()
                    )?;
                }
                None => writeln!(ui, "no stats yet")?,
            },
            "/save" => {
                if arg.is_empty() {
                    writeln!(ui, "usage: /save <file.json>")?;
                } else {
                    let path = user_path(arg)?;
                    self.save(path)?;
                    writeln!(ui, "saved {} messages to {}", self.history.len(), arg)?;
                }
            }
            "/load" => {
                if arg.is_empty() {
                    writeln!(ui, "usage: /load <file.json>")?;
                } else {
                    let path = user_path(arg)?;
                    let n = self.load(path)?;
                    writeln!(ui, "loaded {n} messages from {arg}")?;
                }
            }
            "/steer" => match self.fetch_steer() {
                Ok(s) => writeln!(ui, "{s}")?,
                Err(e) => writeln!(ui, "steer unavailable: {e:#}")?,
            },
            "/exit" | "/quit" => return Ok(false),
            other => writeln!(ui, "unknown command {other:?} (try /help)")?,
        }
        Ok(true)
    }
}

/// エラー応答の本文を stderr 向けに短くする。プロキシが返す HTML を
/// そのまま流さないため、1 行 200 文字までに切る。
fn summarize_body(text: &str) -> String {
    const LIMIT: usize = 200;
    let text = text.trim();
    let mut out: String = text.chars().take(LIMIT).collect();
    if text.chars().count() > LIMIT {
        out.push_str("...");
    }
    out
}

/// SSE 1 イベントを処理する。ストリーム終端なら true。
#[allow(clippy::too_many_arguments)]
fn handle_event(
    api: Api,
    ev: &SseEvent,
    now: Duration,
    stats: &mut TurnStats,
    text: &mut String,
    first_delta: &mut Option<Duration>,
    last_delta: &mut Option<Duration>,
    out: &mut dyn Write,
) -> Result<bool> {
    match api {
        Api::Anthropic => {
            if ev.event.as_deref() == Some("ping") {
                return Ok(false);
            }
            let v: Value = match serde_json::from_str(&ev.data) {
                Ok(v) => v,
                Err(_) => return Ok(false),
            };
            match v["type"].as_str().unwrap_or_default() {
                "message_start" => {
                    stats.input_tokens =
                        v["message"]["usage"]["input_tokens"].as_u64().unwrap_or(0) as usize;
                }
                "content_block_delta" => {
                    if v["delta"]["type"] == "text_delta" {
                        let t = v["delta"]["text"].as_str().unwrap_or_default();
                        if !t.is_empty() {
                            out.write_all(t.as_bytes())?;
                            out.flush()?;
                            text.push_str(t);
                            if first_delta.is_none() {
                                *first_delta = Some(now);
                            }
                            *last_delta = Some(now);
                        }
                    }
                }
                "message_delta" => {
                    if let Some(n) = v["usage"]["output_tokens"].as_u64() {
                        stats.output_tokens = n as usize;
                    }
                    if let Some(r) = v["delta"]["stop_reason"].as_str() {
                        stats.stop_reason = Some(r.to_string());
                    }
                }
                "message_stop" => return Ok(true),
                "error" => bail!("server SSE error: {}", v["error"]),
                _ => {}
            }
            Ok(false)
        }
        Api::Openai => {
            if ev.data.trim() == "[DONE]" {
                return Ok(true);
            }
            let v: Value = match serde_json::from_str(&ev.data) {
                Ok(v) => v,
                Err(_) => return Ok(false),
            };
            if let Some(err) = v.get("error") {
                bail!("server SSE error: {err}");
            }
            if let Some(u) = v.get("usage") {
                if !u.is_null() {
                    stats.input_tokens = u["prompt_tokens"].as_u64().unwrap_or(0) as usize;
                    stats.output_tokens = u["completion_tokens"].as_u64().unwrap_or(0) as usize;
                }
            }
            let Some(choice) = v["choices"].get(0) else {
                return Ok(false);
            };
            if let Some(r) = choice["finish_reason"].as_str() {
                stats.stop_reason = Some(r.to_string());
            }
            let t = choice["delta"]["content"].as_str().unwrap_or_default();
            if !t.is_empty() {
                out.write_all(t.as_bytes())?;
                out.flush()?;
                text.push_str(t);
                if first_delta.is_none() {
                    *first_delta = Some(now);
                }
                *last_delta = Some(now);
            }
            Ok(false)
        }
    }
}

/// `denno chat` の本体。stdin から 1 行ずつ読み、対話する。
pub fn run(opts: ChatOptions) -> Result<()> {
    let mut session = Session::new(opts);
    // task 2811: model の解決は最初のターンまで遅らせる。空 stdin (即 EOF) や
    // スラッシュコマンドだけの入力で `GET /v1/models` を出さない。
    let mut model_resolved = !session.model().is_empty();
    let max_line = max_line_bytes();
    let stdin = std::io::stdin();
    let mut stdin = stdin.lock();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    // 非 TTY (パイプ) の stdin は UTF-8 とは限らない。1 行に 1 バイトでも
    // 不正なバイトが混じると `read_line` は Err を返し、REPL 全体が終了して
    // しまう。行単位でバイトを読み、デコードできない行だけ捨てて続行する。
    loop {
        {
            let mut err = std::io::stderr();
            write!(err, "you> ")?;
            err.flush()?;
        }
        let buf = match read_line_capped(&mut stdin, max_line).context("read stdin")? {
            LineRead::Eof => break,
            LineRead::TooLong => {
                // 上限超えの行は改行まで捨てた。次の行から続ける。
                let mut err = std::io::stderr();
                writeln!(
                    err,
                    "error: skipped input line: longer than {max_line} bytes (DENNO_CHAT_MAX_LINE_BYTES)"
                )?;
                continue;
            }
            LineRead::Line(b) => b,
        };
        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s,
            Err(_) => {
                let mut err = std::io::stderr();
                writeln!(err, "error: skipped input line: invalid UTF-8")?;
                continue;
            }
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('/') {
            let mut err = std::io::stderr();
            match session.handle_slash(line, &mut err) {
                Ok(true) => continue,
                Ok(false) => break,
                Err(e) => {
                    writeln!(err, "error: {e:#}")?;
                    continue;
                }
            }
        }
        if !model_resolved {
            let _ = session.resolve_model();
            model_resolved = true;
        }
        match session.stream_turn(line, &mut out) {
            Ok(_) => {
                if let Err(e) = writeln!(out).and_then(|()| out.flush()) {
                    // `denno chat ... | head` のように読み手が先に閉じた場合は
                    // セッション終了として静かに抜ける (診断は出さない)。
                    if e.kind() == std::io::ErrorKind::BrokenPipe {
                        break;
                    }
                    return Err(anyhow::Error::new(e)).context("write stdout");
                }
            }
            Err(e) => {
                if is_broken_pipe(&e) {
                    break;
                }
                let mut err = std::io::stderr();
                writeln!(err, "error: {e:#}")?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> ChatOptions {
        ChatOptions {
            url: "http://127.0.0.1:1".into(),
            api: Api::Anthropic,
            system: Some("be brief".into()),
            max_tokens: 64,
            temperature: 0.2,
            timeout_secs: 2,
            model: Some("m".into()),
            api_key: None,
        }
    }

    #[test]
    fn anthropic_body_hoists_system_and_keeps_history() {
        let mut s = Session::new(opts());
        s.history.push(Message::user("hi"));
        s.history.push(Message::assistant("hello"));
        let body: Value = serde_json::from_str(&s.build_body("again")).unwrap();
        assert_eq!(body["system"], "be brief");
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3, "{msgs:?}");
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[2]["content"], "again");
        assert_eq!(body["stream"], true);
        assert_eq!(body["max_tokens"], 64);
    }

    #[test]
    fn openai_body_keeps_system_in_messages_and_asks_usage() {
        let mut o = opts();
        o.api = Api::Openai;
        let s = Session::new(o);
        let body: Value = serde_json::from_str(&s.build_body("hi")).unwrap();
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["content"], "hi");
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn save_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("denno-chat-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.json");
        let mut s = Session::new(opts());
        s.history.push(Message::user("q"));
        s.history.push(Message::assistant("a"));
        s.save(&path).unwrap();
        let mut t = Session::new(opts());
        assert_eq!(t.load(&path).unwrap(), 2);
        assert_eq!(t.history, s.history);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"version\": 1"));
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn slash_reset_and_unknown_and_exit() {
        let mut s = Session::new(opts());
        s.history.push(Message::user("q"));
        let mut ui = Vec::new();
        assert!(s.handle_slash("/reset", &mut ui).unwrap());
        assert!(s.history.is_empty());
        ui.clear();
        assert!(s.handle_slash("/bogus", &mut ui).unwrap());
        assert!(String::from_utf8(ui.clone())
            .unwrap()
            .contains("unknown command"));
        ui.clear();
        assert!(!s.handle_slash("/exit", &mut ui).unwrap());
    }

    #[test]
    fn load_rejects_unknown_role() {
        let dir = std::env::temp_dir().join(format!("denno-chat-role-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.json");
        std::fs::write(&path, r#"{"messages":[{"role":"tool","content":"x"}]}"#).unwrap();
        let mut s = Session::new(opts());
        assert!(s.load(&path).is_err());
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    /// `fill_buf` が 1 回だけ `Interrupted` を返すリーダ。
    struct InterruptOnce {
        data: std::io::Cursor<Vec<u8>>,
        interrupted: bool,
    }

    impl Read for InterruptOnce {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.data.read(buf)
        }
    }

    impl BufRead for InterruptOnce {
        fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
            if !self.interrupted {
                self.interrupted = true;
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "signal",
                ));
            }
            self.data.fill_buf()
        }

        fn consume(&mut self, amt: usize) {
            self.data.consume(amt);
        }
    }

    fn reader(bytes: &[u8]) -> std::io::BufReader<std::io::Cursor<Vec<u8>>> {
        std::io::BufReader::new(std::io::Cursor::new(bytes.to_vec()))
    }

    #[test]
    fn read_line_capped_splits_lines_and_reports_eof() {
        let mut r = reader(b"a\nbc\n\nlast");
        assert_eq!(
            read_line_capped(&mut r, 64).unwrap(),
            LineRead::Line(b"a".to_vec())
        );
        assert_eq!(
            read_line_capped(&mut r, 64).unwrap(),
            LineRead::Line(b"bc".to_vec())
        );
        assert_eq!(
            read_line_capped(&mut r, 64).unwrap(),
            LineRead::Line(Vec::new())
        );
        // 末尾に改行が無くても 1 行として返す。
        assert_eq!(
            read_line_capped(&mut r, 64).unwrap(),
            LineRead::Line(b"last".to_vec())
        );
        assert_eq!(read_line_capped(&mut r, 64).unwrap(), LineRead::Eof);
        assert_eq!(read_line_capped(&mut r, 64).unwrap(), LineRead::Eof);
    }

    #[test]
    fn read_line_capped_skips_overlong_line_and_keeps_going() {
        let mut r = reader(b"abcdefgh\nok\n");
        assert_eq!(read_line_capped(&mut r, 4).unwrap(), LineRead::TooLong);
        assert_eq!(
            read_line_capped(&mut r, 4).unwrap(),
            LineRead::Line(b"ok".to_vec())
        );
        assert_eq!(read_line_capped(&mut r, 4).unwrap(), LineRead::Eof);
        // 上限ちょうどは通す。
        let mut r = reader(b"abcd\n");
        assert_eq!(
            read_line_capped(&mut r, 4).unwrap(),
            LineRead::Line(b"abcd".to_vec())
        );
    }

    #[test]
    fn read_line_capped_retries_on_interrupted() {
        let mut r = InterruptOnce {
            data: std::io::Cursor::new(b"hi\n".to_vec()),
            interrupted: false,
        };
        assert_eq!(
            read_line_capped(&mut r, 16).unwrap(),
            LineRead::Line(b"hi".to_vec())
        );
        assert_eq!(read_line_capped(&mut r, 16).unwrap(), LineRead::Eof);
    }

    #[test]
    fn user_path_rejects_parent_dir_and_nul() {
        let e = user_path("../escape.json").unwrap_err().to_string();
        assert!(e.contains("'..'"), "{e}");
        let e = user_path("a/../../b").unwrap_err().to_string();
        assert!(e.contains("'..'"), "{e}");
        let e = user_path("ok\0bad").unwrap_err().to_string();
        assert!(e.contains("NUL"), "{e}");
        // 通常の絶対パスと、名前に ".." を含むだけのパスは通す。
        assert!(user_path("/tmp/conv.json").is_ok());
        assert!(user_path("/tmp/a..b.json").is_ok());
    }

    #[test]
    fn unquote_arg_strips_matching_quotes_and_rejects_unbalanced() {
        assert_eq!(unquote_arg("\"/tmp/a b.json\"").unwrap(), "/tmp/a b.json");
        assert_eq!(unquote_arg("'/tmp/a b.json'").unwrap(), "/tmp/a b.json");
        assert_eq!(unquote_arg("plain.json").unwrap(), "plain.json");
        assert_eq!(unquote_arg("a\"b.json").unwrap(), "a\"b.json");
        let e = unquote_arg("\"unterminated").unwrap_err().to_string();
        assert!(e.contains("unbalanced quote"), "{e}");
    }

    #[test]
    fn save_refuses_directory_target() {
        let dir = std::env::temp_dir().join(format!("denno-chat-dirtarget-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s = Session::new(opts());
        let e = s.save(&dir).unwrap_err().to_string();
        assert!(e.contains("not a regular file"), "{e}");
        std::fs::remove_dir(&dir).ok();
    }
}
