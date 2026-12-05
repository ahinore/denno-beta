//! Task 4414: grammar FSM / structured-output / tool-call streaming の
//! UTF-8 分割・深い入れ子・切詰め境界監査 (CPU のみ・決定的)。
//!
//! 前提 (このリポジトリの実装):
//! - engine の grammar FSM は `toolmask.rs` の 1 つだけ。`<tool_call>` の
//!   スキャフォールドとツール名を拘束し、arguments 本文 (`MaskState::Body`) は
//!   **自由領域** として任意バイトを通す。JSON Schema から許容トークン集合を
//!   組む機構は engine に無い (`toolmask.rs` / `denno-server/src/json_schema.rs`
//!   冒頭の記述どおり)。
//! - したがって「JSON Schema 文字列値のマルチバイト UTF-8 がトークン境界で
//!   分割される」ケースは、FSM では Body 状態の 1 バイト遷移として現れる。
//!   ここでは語彙を **全 256 バイトが 1 トークン** の byte-level 語彙にして、
//!   3 バイト CJK / 4 バイト絵文字を必ず 1 バイトずつ分割して供給する。
//! - 状態遷移は再帰を使わない 1 バイト反復なので、深い入れ子 (32/64/128) でも
//!   スタックを消費しない。close 検出 (`</tool_call>`) が深い入れ子の後でも
//!   成立することを固定する。
//! - decode は差分 holdback 付き (`emit_delta_and_check_stop`)。max_tokens が
//!   4 バイト文字の途中・エスケープの途中で切れても、出力テキストは妥当な
//!   UTF-8 で、未完成バイトは黙って落ちる (panic / U+FFFD 混入なし)。
//!
//! src/ は変更しない。GPU・ネットワーク・乱数・時刻に依存しない。

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams, StopReason, ToolConstraint};

// ---------------------------------------------------------------------------
// byte-level 語彙 (全 256 バイト = 1 トークン)
// ---------------------------------------------------------------------------

/// GPT-2 byte-level 写像: 1 バイト -> 語彙キーを構成する 1 文字。
fn bl_char(b: u8) -> char {
    match b {
        0..=32 => char::from_u32(256 + b as u32).unwrap(),
        127..=160 => char::from_u32(289 + (b as u32 - 127)).unwrap(),
        173 => char::from_u32(323).unwrap(),
        _ => char::from_u32(b as u32).unwrap(),
    }
}

const EOS: u32 = 256;
const UNK: u32 = 257;
const VOCAB: usize = 258;
const CTX: usize = 1 << 16;

/// 全 256 バイト + eos + [UNK] の ByteLevel 語彙トークナイザ。
fn byte_tokenizer() -> DennoTokenizer {
    let mut map = serde_json::Map::new();
    for b in 0u16..=255 {
        map.insert(bl_char(b as u8).to_string(), serde_json::json!(b));
    }
    map.insert("eos".to_string(), serde_json::json!(EOS));
    map.insert("[UNK]".to_string(), serde_json::json!(UNK));
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "model": {
            "type": "WordLevel",
            "vocab": serde_json::Value::Object(map),
            "unk_token": "[UNK]"
        }
    })
    .to_string();
    DennoTokenizer::from_json_str(&json, None).unwrap()
}

/// 生バイト列 -> トークン id 列 (1 バイト = 1 トークン)。
fn ids_of(bytes: &[u8]) -> Vec<u32> {
    bytes.iter().map(|&b| b as u32).collect()
}

fn ids_of_str(s: &str) -> Vec<u32> {
    ids_of(s.as_bytes())
}

// ---------------------------------------------------------------------------
// スクリプト駆動モデル (prefill も 1 call)
// ---------------------------------------------------------------------------

struct ScriptModel {
    script: Vec<u32>,
    fallback: u32,
    calls: usize,
}

impl Model for ScriptModel {
    fn context(&self) -> usize {
        CTX
    }

    fn eos_ids(&self) -> &[u32] {
        std::slice::from_ref(&EOS)
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; VOCAB];
        if let Some(&peak) = self.script.get(idx) {
            logits[peak as usize] = 5.0;
        }
        if (self.fallback as usize) < VOCAB && Some(self.fallback) != self.script.get(idx).copied()
        {
            logits[self.fallback as usize] = 1.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CTX)
    }
}

fn msgs() -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: "hi".into(),
    }]
}

fn constraint(name: &str) -> ToolConstraint {
    ToolConstraint {
        names: vec![name.to_string()],
    }
}

/// 1 リクエストを最後まで回し、生成中の delta 列も返す。
fn run(script: Vec<u32>, max_tokens: usize, top_n: usize) -> (ChatOutput, Vec<String>) {
    let tok = byte_tokenizer();
    let model = ScriptModel {
        script,
        fallback: EOS, // mask でピークが消えたら EOS に落ちる (無限ループ検出用)
        calls: 0,
    };
    let mut e = Engine::from_parts(Box::new(model), tok, "fsm4414", None);
    let params = GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    };
    let mut sess = e
        .begin_chat_with_tools(
            None,
            &msgs(),
            &params,
            None,
            Some(&constraint("get_weather")),
            None,
        )
        .unwrap();
    sess.enable_logprobs(top_n);
    e.install_session(&mut sess).unwrap();
    let mut deltas: Vec<String> = Vec::new();
    while !e
        .step_chat(&mut sess, &mut |d| deltas.push(d.to_string()))
        .unwrap()
    {}
    e.release_session(&mut sess);
    (sess.into_output(), deltas)
}

/// `<tool_call>\n<function=get_weather>` のバイト列 (全トークン単バイト)。
fn scaffold() -> Vec<u32> {
    ids_of_str("<tool_call>\n<function=get_weather>")
}

/// scaffold + 本文 + close + EOS。
fn script_with_body(body: &str) -> Vec<u32> {
    let mut s = scaffold();
    s.extend_from_slice(&ids_of_str(body));
    s.extend_from_slice(&ids_of_str("</tool_call>"));
    s.push(EOS);
    s
}

fn finite_ids(lp: &denno_engine::TokenLogprob) -> Vec<u32> {
    lp.top
        .iter()
        .filter(|t| t.logprob.is_finite())
        .map(|t| t.token)
        .collect()
}

/// 本文の全ステップで「EOS 以外は全て有限」(Body は自由) を確認する。
fn assert_body_unconstrained(out: &ChatOutput, scaffold_len: usize, body_len: usize) {
    for step in scaffold_len..scaffold_len + body_len {
        let lp = &out.logprobs[step];
        let finite = finite_ids(lp);
        assert_eq!(
            finite.len(),
            VOCAB - 1,
            "step {step}: Body の許容集合が絞られた ({} 個)",
            finite.len()
        );
        assert!(
            !finite.contains(&EOS),
            "step {step}: Body で EOS が許容された"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. CJK / 4 バイト絵文字がトークン境界で分割されても壊れない
// ---------------------------------------------------------------------------

#[test]
fn cjk_and_emoji_split_into_single_bytes_inside_json_string() {
    // JSON 文字列値の中に 3 バイト CJK と 4 バイト絵文字、エスケープを置く。
    let body = "{\"city\":\"東京🙂\",\"note\":\"a\\\"b\\\\c\"}";
    // JSON として妥当であることを前提として固定する。
    let _: serde_json::Value = serde_json::from_str(body).expect("本文 JSON が不正");

    let scaffold_len = scaffold().len();
    let script = script_with_body(body);
    let (out, deltas) = run(script.clone(), script.len(), VOCAB);

    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.output_tokens, script.len());
    let want = format!("<tool_call>\n<function=get_weather>{body}</tool_call>");
    assert_eq!(out.text, want, "マルチバイト分割で本文が化けた");
    assert!(!out.text.contains('\u{FFFD}'));

    // 生成された各本文トークンの bytes は元の 1 バイトのまま (CJK/絵文字の
    // 途中バイトでも欠落・置換しない)。
    for (i, b) in body.as_bytes().iter().enumerate() {
        let lp = &out.logprobs[scaffold_len + i];
        assert_eq!(
            lp.bytes,
            vec![*b],
            "step {}: バイトが化けた",
            scaffold_len + i
        );
    }
    assert_body_unconstrained(&out, scaffold_len, body.len());

    // delta 連結 = 最終テキスト (各 delta は妥当な UTF-8)。
    let joined: String = deltas.concat();
    assert_eq!(joined, out.text);
    assert!(deltas.iter().all(|d| !d.is_empty()));
    assert!(deltas.iter().all(|d| !d.contains('\u{FFFD}')));
}

// ---------------------------------------------------------------------------
// 2. 深い入れ子 (32 / 64 / 128) + エスケープ + 空配列/空 object + 数値端
// ---------------------------------------------------------------------------

fn deep_body(depth: usize) -> String {
    let mut s = String::from("{\"d\":");
    s.push_str(&"[".repeat(depth));
    s.push('0');
    s.push_str(&"]".repeat(depth));
    // 空配列 / 空 object / enum 風文字列 / 数値端 (-0, 1e-9, 2^53+1) /
    // エスケープされた引用符・バックスラッシュ・\u エスケープ。
    s.push_str(",\"e\":[],\"o\":{},\"s\":\"日本語🙂\",\"n\":[-0,1e-9,9007199254740993],");
    s.push_str("\"esc\":\"q\\\"b\\\\s\\u0041\"}");
    s
}

#[test]
fn deeply_nested_payloads_up_to_128_keep_close_detection() {
    let scaffold_len = scaffold().len();
    for depth in [32usize, 64, 128] {
        let body = deep_body(depth);
        // serde_json 自身の再帰上限 (128) があるため、深さ 128 の妥当性は
        // 文字列一致 (下の assert_eq) で確認する。FSM 側には深さ上限が無い。
        if depth <= 64 {
            let _: serde_json::Value = serde_json::from_str(&body).expect("深い本文 JSON が不正");
        }
        let script = script_with_body(&body);
        let (out, _) = run(script.clone(), script.len(), VOCAB);

        assert_eq!(out.stop_reason, StopReason::EndTurn, "depth {depth}");
        assert_eq!(out.output_tokens, script.len(), "depth {depth}");
        let want = format!("<tool_call>\n<function=get_weather>{body}</tool_call>");
        assert_eq!(out.text, want, "depth {depth}: 本文が化けた");
        assert!(out.text.ends_with("</tool_call>"), "depth {depth}");
        // 入れ子の開閉数が保存される ("d" の depth 段 + "e":[] + "n":[...])。
        assert_eq!(out.text.matches('[').count(), depth + 2, "depth {depth}");
        assert_eq!(out.text.matches(']').count(), depth + 2, "depth {depth}");
        // root object + "o":{} の 2 個。
        assert_eq!(out.text.matches('{').count(), 2, "depth {depth}");
        assert_eq!(out.text.matches('}').count(), 2, "depth {depth}");
        assert_body_unconstrained(&out, scaffold_len, body.len());
    }
}

// ---------------------------------------------------------------------------
// 3. close 接頭辞に似た本文片 (KMP fallback) が close 検出を壊さない
// ---------------------------------------------------------------------------

#[test]
fn body_fragments_that_look_like_close_prefix_do_not_break_detection() {
    // 本文中に `</tool_calx` / `<tool_cal` を置く (完全な close ではない)。
    let body = "{\"s\":\"</tool_calx <tool_cal\"}";
    let scaffold_len = scaffold().len();
    let script = script_with_body(body);
    let (out, _) = run(script.clone(), script.len(), VOCAB);

    assert_eq!(out.stop_reason, StopReason::EndTurn);
    let want = format!("<tool_call>\n<function=get_weather>{body}</tool_call>");
    assert_eq!(out.text, want);
    assert!(out.text.contains("</tool_calx"));
    assert!(out.text.contains("<tool_cal\""));
    assert_body_unconstrained(&out, scaffold_len, body.len());
}

// ---------------------------------------------------------------------------
// 4. max_tokens がコードポイント / エスケープ / ツール名の途中で切れる
// ---------------------------------------------------------------------------

#[test]
fn max_tokens_mid_codepoint_is_clean_truncation() {
    let body = "{\"s\":\"a🙂\"}";
    let emoji_at = body.find('🙂').unwrap();
    // 4 バイト文字の 2 バイト目までで切る。
    let cut = emoji_at + 2;
    let mut script = scaffold();
    script.extend_from_slice(&ids_of(&body.as_bytes()[..cut]));
    let max_tokens = script.len();
    let (out, _) = run(script, max_tokens, 0);

    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, max_tokens);
    // 未完成の絵文字バイトは落ち、直前の確定テキストまでが妥当な UTF-8 で残る。
    let want = format!("<tool_call>\n<function=get_weather>{}", &body[..emoji_at]);
    assert_eq!(out.text, want);
    assert!(!out.text.contains('\u{FFFD}'));
    assert!(out.text.ends_with("a"));
}

#[test]
fn max_tokens_mid_escape_is_clean_truncation() {
    // 末尾が `\` (エスケープ開始直後) と `\u00` (Unicode エスケープ途中)。
    for body in ["{\"s\":\"x\\", "{\"s\":\"x\\u00"] {
        let mut script = scaffold();
        script.extend_from_slice(&ids_of_str(body));
        let max_tokens = script.len();
        let (out, _) = run(script, max_tokens, 0);
        assert_eq!(out.stop_reason, StopReason::MaxTokens, "body={body:?}");
        let want = format!("<tool_call>\n<function=get_weather>{body}");
        assert_eq!(out.text, want, "body={body:?}");
        assert!(!out.text.contains('\u{FFFD}'));
    }
}

#[test]
fn max_tokens_mid_tool_name_does_not_panic() {
    // ツール名の途中 (`get_wea`) で max_tokens。Name 状態のまま打ち切られる。
    let prefix = "<tool_call>\n<function=get_wea";
    let script = ids_of_str(prefix);
    let max_tokens = script.len();
    let (out, _) = run(script, max_tokens, 0);
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, max_tokens);
    assert_eq!(out.text, prefix);
}

// ---------------------------------------------------------------------------
// 5. 1 トークン (= 1 バイト) ずつの差分が最終テキストと一致する
// ---------------------------------------------------------------------------

#[test]
fn one_byte_deltas_concatenate_to_final_text() {
    let body = "{\"k\":\"天気🙂\",\"n\":[[],[{}]]}";
    let script = script_with_body(body);
    let (out, deltas) = run(script.clone(), script.len(), 0);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(deltas.concat(), out.text);
    assert!(deltas.iter().all(|d| !d.contains('\u{FFFD}')));
    // 単バイト分割でも delta 数が生成トークン数を超えない (重複送出なし)。
    assert!(deltas.len() <= out.output_tokens);
}

// ---------------------------------------------------------------------------
// 6. 同一入力 2 回で出力がビット一致 (FSM の決定論)
// ---------------------------------------------------------------------------

#[test]
fn same_script_is_bit_deterministic() {
    let body = deep_body(32);
    let script = script_with_body(&body);
    let n = script.len();
    let (a, _) = run(script.clone(), n, VOCAB);
    let (b, _) = run(script, n, VOCAB);
    assert_eq!(a.text, b.text);
    assert_eq!(a.output_tokens, b.output_tokens);
    assert_eq!(a.logprobs.len(), b.logprobs.len());
    for (i, (x, y)) in a.logprobs.iter().zip(b.logprobs.iter()).enumerate() {
        assert_eq!(x.token, y.token, "step {i}");
        assert_eq!(x.logprob.to_bits(), y.logprob.to_bits(), "step {i}");
        assert_eq!(finite_ids(x), finite_ids(y), "step {i}");
    }
}
