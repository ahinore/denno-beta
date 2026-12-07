//! Task 4834: denno-server の SSE streaming / tool-call / reasoning delta
//! framing の敵対的監査 (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`,
//! Ollama `/api/chat`)。
//!
//! 監査項目:
//! 1. マルチバイト UTF-8 (日本語 / 4 バイト絵文字) を 1 バイトずつ・文字境界の
//!    任意分割で流しても `<tool_call>` / `think` ブロック内で欠落・U+FFFD 化しない。
//! 2. 敵対的 tool-call ペイロード: 深いネスト JSON、EOF 未閉タグ、JSON 文字列内の
//!    エスケープ済み引用符 / 改行 / CR / LF、連続 tool call、空ツール名、巨大引数。
//! 3. SSE フレーム整合性: 本文 / エラーメッセージ中の生 `\r` `\n` `\r\n` NUL が
//!    `data:` / `event:` 行を壊したり偽イベントを注入できないこと。
//! 4. クライアント切断 (ストリーム途中) とゼロトークン / 即 stop ストリームを
//!    3 API すべてで panic / hang しないこと。
//!
//! 方式は tests/think_tool_parser_4029.rs と同じ ScriptModel + ByteLevel
//! トークナイザ。ネットワークは `127.0.0.1:0` の ephemeral のみ。GPU 不使用・
//! 乱数・sleep なしで決定的。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

const EOS_ID: u32 = 12;
const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
/// 生成中の全リクエストで使う広めのコンテキスト (巨大引数テスト用)。
const CONTEXT: usize = 40_000;

// ---------------------------------------------------------------------------
// バイトレベル語彙 (任意のバイト境界で分割できるトークナイザ)
// ---------------------------------------------------------------------------

/// GPT-2 byte-level 写像: 1 バイト -> トークン文字列を構成する 1 文字。
fn bl_char(b: u8) -> char {
    match b {
        0..=32 => char::from_u32(256 + b as u32).unwrap(),
        127..=160 => char::from_u32(289 + (b as u32 - 127)).unwrap(),
        173 => char::from_u32(323).unwrap(),
        _ => char::from_u32(b as u32).unwrap(),
    }
}

fn piece(bs: &[u8]) -> String {
    bs.iter().map(|&b| bl_char(b)).collect()
}

/// 語彙 (トークン文字列, id) と script (id 列) を組み立てる。
fn build_vocab(pieces: &[Vec<u8>]) -> (Vec<(String, u32)>, Vec<u32>) {
    let mut vocab: Vec<(String, u32)> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut next = 0u32;
    for p in pieces {
        let key = piece(p);
        let id = match vocab.iter().find(|(t, _)| *t == key) {
            Some((_, id)) => *id,
            None => {
                if next == EOS_ID {
                    next += 1;
                }
                vocab.push((key, next));
                next += 1;
                next - 1
            }
        };
        ids.push(id);
    }
    vocab.push(("eos".to_string(), EOS_ID));
    (vocab, ids)
}

fn tokenizer(vocab: &[(String, u32)]) -> DennoTokenizer {
    let mut map = serde_json::Map::new();
    let mut max_id = 0;
    for (t, id) in vocab {
        map.insert(t.clone(), json!(id));
        max_id = max_id.max(*id);
    }
    if !map.contains_key("[UNK]") {
        map.insert("[UNK]".to_string(), json!(max_id + 1));
    }
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {"type": "WordLevel", "vocab": map, "unk_token": "[UNK]"}
    })
    .to_string();
    DennoTokenizer::from_json_str(&tok_json, None).unwrap()
}

/// script の id 列を 1 forward ごとに 1 個ずつ出力するモデル。
///
/// `calls` は生成を通して単調増加するため、1 個の Engine は 1 リクエスト専用。
/// 本監査は API 呼び出しごとに [`post_fresh`] で新しい Engine を作る
/// (切断試験だけは状態を持たない [`ConstModel`] を使う)。
struct ResetScript {
    script: Vec<u32>,
    vocab: usize,
    calls: usize,
}

impl Model for ResetScript {
    fn context(&self) -> usize {
        CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(&t) = self.script.get(idx) {
            logits[t as usize] = 5.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

fn router_from_model(model: Box<dyn Model>, tok: DennoTokenizer) -> Router {
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

fn vocab_len_of(vocab: &[(String, u32)]) -> usize {
    vocab
        .iter()
        .map(|(_, id)| *id as usize + 2)
        .max()
        .unwrap_or(16)
        .max(EOS_ID as usize + 1)
}

fn router_with_script(script: Vec<u32>, vocab: &[(String, u32)]) -> Router {
    let model = ResetScript {
        script,
        vocab: vocab_len_of(vocab),
        calls: 0,
    };
    router_from_model(Box::new(model), tokenizer(vocab))
}

/// 常に同じ 1 トークンを出力し続ける (EOS を出さない) モデル。
/// リクエスト間で状態を持たないため、切断試験の「同じサーバーへの複数接続」で
/// 各接続が同じ出力をする。
struct ConstModel {
    token: u32,
    vocab: usize,
}

impl Model for ConstModel {
    fn context(&self) -> usize {
        CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let mut logits = vec![0.0f32; self.vocab];
        logits[self.token as usize] = 5.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

/// 指定バイトを出力し続ける (max_tokens まで) Router。切断試験用。
fn constant_app(byte: u8) -> Router {
    let (vocab, script) = build_vocab(&[vec![byte]]);
    let model = ConstModel {
        token: script[0],
        vocab: vocab_len_of(&vocab),
    };
    router_from_model(Box::new(model), tokenizer(&vocab))
}

/// pieces (生バイト列の列) から script を組み、EOS を末尾に足した Router を作る。
fn app_of(pieces: &[Vec<u8>]) -> Router {
    let (vocab, mut script) = build_vocab(pieces);
    script.push(EOS_ID);
    router_with_script(script, &vocab)
}

/// EOS だけを出力する (ゼロトークン / 即 stop) Router。
fn zero_token_app() -> Router {
    let (vocab, _) = build_vocab(&[]);
    router_with_script(vec![EOS_ID], &vocab)
}

fn chars_of(s: &str) -> Vec<Vec<u8>> {
    s.chars().map(|c| c.to_string().into_bytes()).collect()
}

fn bytes_of(s: &str) -> Vec<Vec<u8>> {
    s.as_bytes().iter().map(|b| vec![*b]).collect()
}

// ---------------------------------------------------------------------------
// 実 TCP (127.0.0.1:0) ヘルパ
// ---------------------------------------------------------------------------

struct RawResp {
    status: u16,
    body: Vec<u8>,
}

impl RawResp {
    fn text(&self) -> String {
        String::from_utf8(self.body.clone()).expect("応答本文が妥当な UTF-8 でない")
    }
}

async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

/// 生 HTTP/1.1 POST。Connection: close で読み切る。
async fn raw_post(addr: std::net::SocketAddr, path: &str, body: &str) -> RawResp {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut raw = Vec::new();
    timeout(Duration::from_secs(60), s.read_to_end(&mut raw))
        .await
        .expect("応答が 60s 以内に終わらない (hang)")
        .unwrap();
    parse_http(&raw)
}

fn parse_http(raw: &[u8]) -> RawResp {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP ヘッダとボディの区切りが無い");
    let head = String::from_utf8_lossy(&raw[..split]);
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .expect("ステータス行が壊れている");
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body = if chunked {
        dechunk(&raw[split + 4..])
    } else {
        raw[split + 4..].to_vec()
    };
    RawResp { status, body }
}


/// 各 API 呼び出しごとに新しい Engine を作って 1 回だけ POST する。
///
/// 監査用モデルはリクエスト間で出力位置を共有するため、同一 Engine へ 3 API を
/// 連続で投げると 2 回目以降が script 末尾 (EOS) に張り付いて即 stop する。
/// API ごとに独立した Engine を使い、各リクエストを先頭から評価する。
async fn post_fresh(pieces: &[Vec<u8>], path: &str, body: &str) -> RawResp {
    let addr = serve(app_of(pieces)).await;
    raw_post(addr, path, body).await
}

/// HTTP/1.1 chunked のボディを実体バイト列へ戻す。
fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = b
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("chunk サイズ行が壊れている");
        let size_str = std::str::from_utf8(&b[..line_end]).expect("chunk サイズ行が UTF-8 でない");
        let size = usize::from_str_radix(size_str.split(';').next().unwrap().trim(), 16)
            .expect("chunk サイズが 16 進でない");
        b = &b[line_end + 2..];
        if size == 0 {
            break;
        }
        assert!(b.len() >= size + 2, "chunk 本体が途中で切れている");
        out.extend_from_slice(&b[..size]);
        assert_eq!(&b[size..size + 2], b"\r\n", "chunk 終端が CRLF でない");
        b = &b[size + 2..];
    }
    out
}

// ---------------------------------------------------------------------------
// リクエスト本文
// ---------------------------------------------------------------------------

const TOOLS_ANTHROPIC: &str = r#"[{"name":"get_weather","description":"w","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}},{"name":"f_tool","description":"f","input_schema":{"type":"object","properties":{}}}]"#;
const TOOLS_OPENAI: &str = r#"[{"type":"function","function":{"name":"get_weather","description":"w","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},{"type":"function","function":{"name":"f_tool","description":"f","parameters":{"type":"object","properties":{}}}}]"#;

fn anth_body(stream: bool, max_tokens: usize, tools: bool) -> String {
    let mut v = json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
    });
    if tools {
        v["tools"] = serde_json::from_str(TOOLS_ANTHROPIC).unwrap();
    }
    v.to_string()
}

fn oa_body(stream: bool, max_tokens: usize, tools: bool) -> String {
    let mut v = json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
    });
    if tools {
        v["tools"] = serde_json::from_str(TOOLS_OPENAI).unwrap();
    }
    v.to_string()
}

fn ol_body(stream: bool, max_tokens: usize, tools: bool) -> String {
    let mut v = json!({
        "model": "denno-test",
        "stream": stream,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
        "messages": [{"role": "user", "content": "hello"}],
    });
    if tools {
        v["tools"] = serde_json::from_str(TOOLS_OPENAI).unwrap();
    }
    v.to_string()
}

// ---------------------------------------------------------------------------
// SSE / NDJSON パーサ
// ---------------------------------------------------------------------------

/// Anthropic SSE を (event 名, data JSON) の列に分解する。
///
/// framing 不変量も同時に検査する: 生 CR / NUL を含まない、各行は
/// `event: <既知名>` / `data: <JSON>` / 空行のみ。
fn parse_anthropic(resp: &RawResp) -> Vec<(String, Value)> {
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert!(
        !resp.body.contains(&b'\r'),
        "dechunk 後本文に生 CR がある (SSE framing 破壊): {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    assert!(
        !resp.body.contains(&0u8),
        "dechunk 後本文に生 NUL がある: {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    let text = resp.text();
    let mut out = Vec::new();
    let mut cur_event: Option<String> = None;
    let mut cur_data: Option<Value> = None;
    for line in text.split('\n') {
        if line.is_empty() {
            if let Some(d) = cur_data.take() {
                out.push((cur_event.take().unwrap_or_default(), d));
            }
            cur_event = None;
            continue;
        }
        if line.starts_with(':') {
            // keep-alive コメント行 (`: ping`) は framing に影響しない。
            assert_eq!(line, ": ping", "想定外のコメント行: {line:?}");
            continue;
        }
        if let Some(rest) = line.strip_prefix("event: ") {
            assert!(
                matches!(
                    rest,
                    "message_start"
                        | "content_block_start"
                        | "content_block_delta"
                        | "content_block_stop"
                        | "message_delta"
                        | "message_stop"
                        | "ping"
                        | "error"
                ),
                "未知の event: 行 (注入の疑い): {line:?}"
            );
            assert!(cur_event.is_none(), "1 フレームに event 行が複数: {line:?}");
            cur_event = Some(rest.to_string());
        } else if let Some(rest) = line.strip_prefix("data: ") {
            assert!(cur_data.is_none(), "1 フレームに data 行が複数: {line:?}");
            cur_data = Some(
                serde_json::from_str(rest)
                    .unwrap_or_else(|e| panic!("data 行が JSON でない ({e}): {line:?}")),
            );
        } else {
            panic!("SSE に想定外の行 (注入の疑い): {line:?}");
        }
    }
    out
}

/// OpenAI SSE を chunk JSON の列に分解する ([DONE] は除く)。
fn parse_openai(resp: &RawResp) -> Vec<Value> {
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert!(
        !resp.body.contains(&b'\r'),
        "dechunk 後本文に生 CR がある: {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    assert!(
        !resp.body.contains(&0u8),
        "dechunk 後本文に生 NUL がある: {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    let text = resp.text();
    let mut chunks = Vec::new();
    let mut done = 0usize;
    for line in text.split('\n') {
        if line.is_empty() {
            continue;
        }
        if line.starts_with(':') {
            assert_eq!(line, ": ping", "想定外のコメント行: {line:?}");
            continue;
        }
        let d = line
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("OpenAI SSE に data: 以外の行: {line:?}"));
        if d == "[DONE]" {
            done += 1;
            continue;
        }
        assert!(!d.is_empty(), "空の data 行");
        chunks.push(
            serde_json::from_str(d).unwrap_or_else(|e| panic!("data 行が JSON でない ({e}): {d:?}")),
        );
    }
    assert_eq!(done, 1, "[DONE] が 1 回でない: {done}");
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "終端が data: [DONE] でない: {text:?}"
    );
    chunks
}

/// Ollama NDJSON を行 JSON の列に分解する。
fn parse_ollama(resp: &RawResp) -> Vec<Value> {
    assert_eq!(resp.status, 200, "{}", resp.text());
    assert!(
        !resp.body.contains(&b'\r'),
        "本文に生 CR がある: {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    assert!(
        !resp.body.contains(&0u8),
        "本文に生 NUL がある: {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    let text = resp.text();
    let mut out = Vec::new();
    for line in text.split('\n') {
        if line.is_empty() {
            continue;
        }
        out.push(
            serde_json::from_str(line).unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {line:?}")),
        );
    }
    out
}

// ---------------------------------------------------------------------------
// 内容抽出
// ---------------------------------------------------------------------------

fn anth_text(events: &[(String, Value)]) -> String {
    let mut out = String::new();
    for (_, ev) in events {
        if ev["type"] == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(ev["delta"]["text"].as_str().unwrap());
        }
    }
    out
}

fn anth_tools(events: &[(String, Value)]) -> Vec<(String, Value)> {
    let mut current: Option<String> = None;
    let mut out = Vec::new();
    for (_, ev) in events {
        match ev["type"].as_str().unwrap_or_default() {
            "content_block_start" => {
                current = if ev["content_block"]["type"] == "tool_use" {
                    Some(ev["content_block"]["name"].as_str().unwrap().to_string())
                } else {
                    None
                };
            }
            "content_block_delta" if ev["delta"]["type"] == "input_json_delta" => {
                let parsed: Value =
                    serde_json::from_str(ev["delta"]["partial_json"].as_str().unwrap())
                        .expect("partial_json が JSON でない");
                out.push((current.clone().expect("tool_use 外の delta"), parsed));
            }
            "content_block_stop" => current = None,
            _ => {}
        }
    }
    out
}

fn oa_text(chunks: &[Value]) -> String {
    let mut out = String::new();
    for c in chunks {
        if let Some(s) = c["choices"][0]["delta"]["content"].as_str() {
            out.push_str(s);
        }
    }
    out
}

/// OpenAI の tool_calls を index ごとに組み立てる。
fn oa_tools(chunks: &[Value]) -> Vec<(String, Value)> {
    use std::collections::BTreeMap;
    let mut names: BTreeMap<u64, String> = BTreeMap::new();
    let mut args: BTreeMap<u64, String> = BTreeMap::new();
    for c in chunks {
        let Some(tcs) = c["choices"][0]["delta"]["tool_calls"].as_array() else {
            continue;
        };
        for tc in tcs {
            let idx = tc["index"].as_u64().unwrap_or(0);
            if let Some(n) = tc["function"]["name"].as_str() {
                names.insert(idx, n.to_string());
            }
            if let Some(a) = tc["function"]["arguments"].as_str() {
                args.entry(idx).or_default().push_str(a);
            }
        }
    }
    args.into_iter()
        .map(|(i, a)| {
            let parsed: Value = serde_json::from_str(&a).expect("OpenAI arguments が JSON でない");
            (names.get(&i).cloned().unwrap_or_default(), parsed)
        })
        .collect()
}

fn ol_text(rows: &[Value]) -> String {
    let mut out = String::new();
    for r in rows {
        if r["done"] == false {
            if let Some(s) = r["message"]["content"].as_str() {
                out.push_str(s);
            }
        }
    }
    out
}

fn ol_tools(rows: &[Value]) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    for r in rows {
        if let Some(tcs) = r["message"]["tool_calls"].as_array() {
            for tc in tcs {
                out.push((
                    tc["function"]["name"].as_str().unwrap().to_string(),
                    tc["function"]["arguments"].clone(),
                ));
            }
        }
    }
    out
}

/// Anthropic ストリームの構造不変量 (先頭/末尾・単一 delta/stop・block 会計)。
fn assert_anth_invariants(events: &[(String, Value)]) {
    assert_eq!(events.first().unwrap().1["type"], "message_start");
    assert_eq!(events.last().unwrap().1["type"], "message_stop");
    let count = |ty: &str| events.iter().filter(|(_, e)| e["type"] == ty).count();
    assert_eq!(count("message_start"), 1);
    assert_eq!(count("message_stop"), 1);
    assert_eq!(count("message_delta"), 1);
    let mut open: Vec<u64> = Vec::new();
    for (_, ev) in events {
        match ev["type"].as_str().unwrap_or_default() {
            "content_block_start" => open.push(ev["index"].as_u64().unwrap()),
            "content_block_delta" => {
                let idx = ev["index"].as_u64().unwrap();
                assert!(open.contains(&idx), "closed block {idx} への delta");
            }
            "content_block_stop" => {
                let idx = ev["index"].as_u64().unwrap();
                let pos = open
                    .iter()
                    .position(|&i| i == idx)
                    .unwrap_or_else(|| panic!("未 open の block {idx} を stop"));
                open.remove(pos);
            }
            _ => {}
        }
    }
    assert!(open.is_empty(), "stop されていない block: {open:?}");
}

// ---------------------------------------------------------------------------
// 1. マルチバイト UTF-8 (1 バイト分割 / 文字分割) の非破壊
// ---------------------------------------------------------------------------

/// think ブロック内の日本語 + 4 バイト絵文字を 1 バイトずつ流しても
/// 3 API すべてで本文が欠落 / U+FFFD 化しない。
#[tokio::test]
async fn multibyte_inside_think_survives_one_byte_splits_all_apis() {
    let full = "前置き🙂think\n思考: 日本語テキスト🎌\n🙂回答です。";
    let expected = full.to_string();
    let pieces = bytes_of(full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;

    // Anthropic
    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, false)).await;
    let ev = parse_anthropic(&r);
    assert_anth_invariants(&ev);
    assert_eq!(anth_text(&ev), expected, "Anthropic: think 本文が壊れた");
    assert!(anth_tools(&ev).is_empty());

    // OpenAI
    let r = post_fresh(&pieces, "/v1/chat/completions", &oa_body(true, n + 8, false)).await;
    let ch = parse_openai(&r);
    assert_eq!(oa_text(&ch), expected, "OpenAI: 本文が壊れた");

    // Ollama
    let r = post_fresh(&pieces, "/api/chat", &ol_body(true, n + 8, false)).await;
    let rows = parse_ollama(&r);
    assert_eq!(ol_text(&rows), expected, "Ollama: 本文が壊れた");
    assert_eq!(rows.last().unwrap()["done"], true);
}

/// `<tool_call>` の JSON 文字列引数内の日本語 + 絵文字を文字単位で分割しても
/// 3 API すべてで引数が欠落しない。
#[tokio::test]
async fn multibyte_inside_tool_call_args_survives_char_splits_all_apis() {
    let inner = format!(
        "{OPEN}{{\"name\":\"f_tool\",\"arguments\":{{\"city\":\"東京🙂大阪🎌\"}}}}{CLOSE}"
    );
    let full = format!("呼び出し前\n{inner}\n呼び出し後");
    let pieces = chars_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;
    let want_args = json!({"city": "東京🙂大阪🎌"});

    // Anthropic
    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, true)).await;
    let ev = parse_anthropic(&r);
    assert_anth_invariants(&ev);
    assert_eq!(anth_text(&ev), "呼び出し前\n\n呼び出し後");
    let calls = anth_tools(&ev);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "f_tool");
    assert_eq!(calls[0].1, want_args);

    // OpenAI
    let r = post_fresh(&pieces, "/v1/chat/completions", &oa_body(true, n + 8, true)).await;
    let ch = parse_openai(&r);
    let calls = oa_tools(&ch);
    assert_eq!(calls.len(), 1, "OpenAI tool call が 1 個でない");
    assert_eq!(calls[0].0, "f_tool");
    assert_eq!(calls[0].1, want_args);

    // Ollama
    let r = post_fresh(&pieces, "/api/chat", &ol_body(true, n + 8, true)).await;
    let rows = parse_ollama(&r);
    let calls = ol_tools(&rows);
    assert_eq!(calls.len(), 1, "Ollama tool call が 1 個でない");
    assert_eq!(calls[0].0, "f_tool");
    assert_eq!(calls[0].1, want_args);
}

// ---------------------------------------------------------------------------
// 2. 敵対的 tool-call ペイロード
// ---------------------------------------------------------------------------

/// JSON 文字列内のエスケープ済み引用符 / 改行 / CR / LF を正しく復元し、
/// SSE フレームを壊さない (Anthropic / OpenAI / Ollama)。
#[tokio::test]
async fn escaped_control_chars_in_json_args_all_apis() {
    // モデル出力 (= JSON ソース) 上でエスケープされた文字列。
    let json_src = r#"{"name":"f_tool","arguments":{"s":"a\"b\nc\r\nd\re\tf"}}"#;
    let full = format!("{OPEN}{json_src}{CLOSE}");
    let pieces = chars_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;
    let want = json!({"s": "a\"b\nc\r\nd\re\tf"});

    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, true)).await;
    let ev = parse_anthropic(&r);
    let calls = anth_tools(&ev);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1, want, "制御文字が復元されていない");

    let r = post_fresh(&pieces, "/v1/chat/completions", &oa_body(true, n + 8, true)).await;
    let ch = parse_openai(&r);
    let calls = oa_tools(&ch);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1, want);

    let r = post_fresh(&pieces, "/api/chat", &ol_body(true, n + 8, true)).await;
    let rows = parse_ollama(&r);
    let calls = ol_tools(&rows);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1, want);
}

/// 深すぎるネスト JSON は panic / stack overflow せず、block 全体がテキストに
/// フォールバックする (serde_json の再帰上限)。中程度のネストは tool_use 化。
#[tokio::test]
async fn deeply_nested_json_is_graceful() {
    // 150 段の配列 (serde_json の既定再帰上限 128 を超える)
    let deep = format!("{}1{}", "[".repeat(150), "]".repeat(150));
    let json_src = format!("{{\"name\":\"f_tool\",\"arguments\":{{\"x\":{deep}}}}}");
    let full = format!("A{OPEN}{json_src}{CLOSE}B");
    let pieces = chars_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;

    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, true)).await;
    let ev = parse_anthropic(&r);
    assert_anth_invariants(&ev);
    assert!(
        anth_tools(&ev).is_empty(),
        "再帰上限超過なのに tool_use 化された"
    );
    // パース失敗 block はテキストとして残る (extract と同一意味論)
    assert_eq!(anth_text(&ev), full);

    // 50 段は parse 成功し tool_use 化する
    let mid = format!("{}1{}", "[".repeat(50), "]".repeat(50));
    let json_src = format!("{{\"name\":\"f_tool\",\"arguments\":{{\"x\":{mid}}}}}");
    let full = format!("{OPEN}{json_src}{CLOSE}");
    let pieces = chars_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;
    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, true)).await;
    let ev = parse_anthropic(&r);
    let calls = anth_tools(&ev);
    assert_eq!(calls.len(), 1);
    // x は 50 段ネストした配列。最深部の値が 1 であることを確認する。
    let mut v = calls[0].1["x"].clone();
    let mut depth = 0usize;
    while let Some(a) = v.as_array() {
        assert_eq!(a.len(), 1, "各段は 1 要素配列のはず");
        v = a[0].clone();
        depth += 1;
    }
    assert_eq!(depth, 50);
    assert_eq!(v, json!(1));
}

/// EOF で閉じられていない tool_call タグは panic せずテキストとして flush。
#[tokio::test]
async fn unclosed_tool_call_at_eof_all_apis() {
    let full = format!("A{OPEN}{{\"name\":\"f_tool\",\"arguments\":{{\"x\":1}}");
    let pieces = bytes_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;

    let r = raw_post(addr, "/v1/messages", &anth_body(true, n, true)).await;
    let ev = parse_anthropic(&r);
    assert_anth_invariants(&ev);
    assert!(anth_tools(&ev).is_empty());
    assert_eq!(anth_text(&ev), full);

    let r = post_fresh(&pieces, "/v1/chat/completions", &oa_body(true, n, true)).await;
    let ch = parse_openai(&r);
    assert!(oa_tools(&ch).is_empty());
    assert_eq!(oa_text(&ch), full);

    let r = post_fresh(&pieces, "/api/chat", &ol_body(true, n, true)).await;
    let rows = parse_ollama(&r);
    assert!(ol_tools(&rows).is_empty());
    assert_eq!(ol_text(&rows), full);
}

/// 連続する複数 tool call が順序どおりに 3 API すべてで出る。
#[tokio::test]
async fn multiple_back_to_back_tool_calls_all_apis() {
    let full = format!(
        "A\n{OPEN}{{\"name\":\"f_tool\",\"arguments\":{{\"k\":1}}}}{CLOSE}\nB\n{OPEN}{{\"name\":\"get_weather\",\"arguments\":{{\"city\":\"京都\"}}}}{CLOSE}\nC"
    );
    let pieces = chars_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;

    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, true)).await;
    let ev = parse_anthropic(&r);
    let calls = anth_tools(&ev);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "f_tool");
    assert_eq!(calls[0].1, json!({"k": 1}));
    assert_eq!(calls[1].0, "get_weather");
    assert_eq!(calls[1].1, json!({"city": "京都"}));

    let r = post_fresh(&pieces, "/v1/chat/completions", &oa_body(true, n + 8, true)).await;
    let ch = parse_openai(&r);
    let calls = oa_tools(&ch);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "f_tool");
    assert_eq!(calls[1].0, "get_weather");

    let r = post_fresh(&pieces, "/api/chat", &ol_body(true, n + 8, true)).await;
    let rows = parse_ollama(&r);
    let calls = ol_tools(&rows);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "f_tool");
    assert_eq!(calls[1].0, "get_weather");
}

/// 空のツール名はパース失敗としてテキストに残る (panic しない)。
#[tokio::test]
async fn empty_tool_name_becomes_text() {
    let full = format!("A{OPEN}{{\"name\":\"\",\"arguments\":{{}}}}{CLOSE}B");
    let pieces = chars_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;
    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, true)).await;
    let ev = parse_anthropic(&r);
    assert!(anth_tools(&ev).is_empty());
    assert_eq!(anth_text(&ev), full);
}

/// 巨大な引数 (8 KiB 文字列) でも hang / panic せず、引数が完全一致する。
#[tokio::test]
async fn huge_arguments_are_intact() {
    let big: String = "あ🙂".repeat(400); // 2.8 KiB 超 (max_tokens clamp 4096 未満)
    let json_src = json!({"name": "f_tool", "arguments": {"blob": big}}).to_string();
    let full = format!("{OPEN}{json_src}{CLOSE}");
    let pieces = chars_of(&full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;

    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, true)).await;
    let ev = parse_anthropic(&r);
    let calls = anth_tools(&ev);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1["blob"].as_str().unwrap(), big);
}

// ---------------------------------------------------------------------------
// 3. SSE フレーム整合性 (生 \r \n \r\n NUL / 偽イベント注入)
// ---------------------------------------------------------------------------

/// 本文中に生の `\r` `\n` `\r\n` NUL と偽 SSE イベント文字列を混ぜても、
/// 3 API すべてでフレームが壊れず、本文は完全一致で復元される。
#[tokio::test]
async fn raw_control_chars_cannot_break_or_inject_frames() {
    // 偽イベント / 偽 done 行を本文に埋め込む。
    let full = "a\rb\r\nc\nd\u{0}e\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\r\n\r\ndata: [DONE]\n\n{\"done\":true}\n";
    let pieces = bytes_of(full);
    let n = pieces.len();
    let app = app_of(&pieces);
    let addr = serve(app).await;

    // Anthropic: 生 CR/NUL が dechunk 後本文に現れず、data 行は全て妥当な JSON。
    let r = raw_post(addr, "/v1/messages", &anth_body(true, n + 8, false)).await;
    let ev = parse_anthropic(&r); // parse 内で生 CR/NUL/偽 event 行を検査
    assert_anth_invariants(&ev);
    assert_eq!(anth_text(&ev), full, "Anthropic 本文が復元されない");

    // OpenAI: 偽 `[DONE]` や偽 data 行が実フレームとして現れない。
    let r = post_fresh(&pieces, "/v1/chat/completions", &oa_body(true, n + 8, false)).await;
    let ch = parse_openai(&r); // [DONE] はちょうど 1 回・終端のみ
    assert_eq!(oa_text(&ch), full, "OpenAI 本文が復元されない");

    // Ollama: 偽の done:true 行が独立行として現れない (終端の 1 行だけ)。
    let r = post_fresh(&pieces, "/api/chat", &ol_body(true, n + 8, false)).await;
    let rows = parse_ollama(&r);
    assert_eq!(ol_text(&rows), full, "Ollama 本文が復元されない");
    let done_lines = rows.iter().filter(|r| r["done"] == true).count();
    assert_eq!(done_lines, 1, "偽の done 行が混入: {rows:?}");
    assert_eq!(rows.last().unwrap()["done"], true);
}

// ---------------------------------------------------------------------------
// 4. クライアント切断 / ゼロトークン
// ---------------------------------------------------------------------------

/// ストリーム途中で TCP を切ってもサーバーは hang / panic せず、後続の
/// リクエストが正常に完了する (3 API)。
///
/// 状態を持たない定数モデル (常に 'a' を max_tokens まで出す) を 1 つの
/// サーバーで使い、切断後も同じサーバーへの新規リクエストが完走することを見る。
#[tokio::test]
async fn client_disconnect_mid_stream_is_recovered_all_apis() {
    const MAX: usize = 100;
    let addr = serve(constant_app(b'a')).await;
    let expected = "a".repeat(MAX);

    let paths = [
        ("/v1/messages", anth_body(true, MAX, false)),
        ("/v1/chat/completions", oa_body(true, MAX, false)),
        ("/api/chat", ol_body(true, MAX, false)),
    ];

    for (path, body) in &paths {
        // 数回、応答を読み始めた直後に切る。
        for _ in 0..4 {
            let mut s = TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            s.write_all(req.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
            let mut buf = [0u8; 64];
            let _ = timeout(Duration::from_secs(5), s.read(&mut buf)).await;
            drop(s); // 途中で切断
        }
        // その後のリクエストは正常に終わる (hang しない)。
        let r = raw_post(addr, path, body).await;
        assert_eq!(r.status, 200, "{path}: 切断後に 200 でない");
        match *path {
            "/v1/messages" => {
                let ev = parse_anthropic(&r);
                assert_anth_invariants(&ev);
                assert_eq!(anth_text(&ev), expected, "{path}: 復帰本文が不正");
            }
            "/v1/chat/completions" => {
                let ch = parse_openai(&r);
                assert_eq!(oa_text(&ch), expected, "{path}: 復帰本文が不正");
            }
            _ => {
                let rows = parse_ollama(&r);
                assert_eq!(ol_text(&rows), expected, "{path}: 復帰本文が不正");
            }
        }
    }
}

/// ゼロトークン (即 EOS) ストリームが 3 API すべてで panic / hang せず、
/// 構造的に完結した終端を返す。
#[tokio::test]
async fn zero_token_stream_is_well_formed_all_apis() {
    let addr = serve(zero_token_app()).await;

    // Anthropic
    let r = raw_post(addr, "/v1/messages", &anth_body(true, 64, false)).await;
    let ev = parse_anthropic(&r);
    assert_anth_invariants(&ev);
    assert_eq!(anth_text(&ev), "");
    assert_eq!(ev.last().unwrap().1["type"], "message_stop");

    // OpenAI
    let r = raw_post(addr, "/v1/chat/completions", &oa_body(true, 64, false)).await;
    let ch = parse_openai(&r);
    assert_eq!(oa_text(&ch), "");
    assert_eq!(ch.last().unwrap()["choices"][0]["finish_reason"], "stop");

    // Ollama
    let r = raw_post(addr, "/api/chat", &ol_body(true, 64, false)).await;
    let rows = parse_ollama(&r);
    assert_eq!(ol_text(&rows), "");
    assert_eq!(rows.last().unwrap()["done"], true);
}
