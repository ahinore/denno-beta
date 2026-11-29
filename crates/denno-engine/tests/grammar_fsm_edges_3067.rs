//! Task 3067: 拘束デコード FSM の境界監査 (deep nesting / escape / empty set / 決定論)。
//!
//! 前提の確認 (このリポジトリの実装):
//! - engine の logits マスクは `toolmask.rs` の 1 つだけ。対象は `<tool_call>` XML
//!   スキャフォールドと **ツール名** で、JSON Schema / grammar から許容トークン
//!   集合を組む機構は engine に無い (`toolmask.rs` 冒頭と
//!   `denno-server/src/json_schema.rs` 冒頭に明記)。したがって「JSON Schema の
//!   深い入れ子」は FSM の状態ではなく arguments 本文 (= `Body` 状態) の自由領域
//!   として現れる。ここではその自由領域が深さで壊れないこと、閉じタグ検出が
//!   深い入れ子の後でも成立することを固定する。
//! - 状態遷移は 1 バイトずつの反復 (`feed_byte`) で、再帰を使わない。深さ上限は
//!   無い (スタックを消費しない)。したがって深い入れ子でスタックオーバーフロー
//!   しないことを直接確かめる。
//! - 許容集合が空になる状態 (語彙に必要な piece が無い / 候補名の先頭バイトが
//!   語彙に無い) では `apply` がマスクを諦めて続行する (全 -inf / NaN を作らない)。
//!   この分岐は「EOS まで有限のまま」で観測できる。
//! - マスク生成は状態 + 語彙だけの関数で、RNG / 時刻 / キャッシュに依存しない。
//!   同一入力 2 回の logprob がビット一致することを固定する。
//!
//! CPU のみ・外部モデル無し・決定的。`src/` は変更しない。

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams, StopReason, ToolConstraint};

/// テスト用語彙 (ByteLevel decoder + WordLevel)。id は密連番。
/// スキャフォールド片に加え、JSON 本文を組むための 1 バイト片と、
/// エスケープ / マルチバイト片を入れてある。
const VOCAB: &[(&str, u32)] = &[
    ("t0", 0),
    ("eos", 1),
    ("<tool_call>", 2),
    ("Ċ", 3), // ByteLevel の "\n"
    ("<function=", 4),
    (">", 5),
    ("</tool_call>", 6),
    ("get_weather", 7),
    ("{", 8),
    ("}", 9),
    ("[", 10),
    ("]", 11),
    ("\"", 12),
    ("\\", 13),
    ("u", 14),
    ("0", 15),
    ("4", 16),
    ("1", 17),
    (":", 18),
    (",", 19),
    ("天", 20),
    ("気", 21),
    ("\\\"", 22),    // エスケープされた引用符 (2 バイト片)
    ("\\u0041", 23), // Unicode エスケープ (6 バイト片)
    ("a", 24),
    ("[UNK]", 25),
];

const EOS: u32 = 1;
const NL: u32 = 3;

fn id(piece: &str) -> u32 {
    VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, i)| *i)
        .unwrap_or_else(|| panic!("VOCAB に {piece:?} が無い"))
}

/// 語彙リストから ByteLevel decoder 付きの最小トークナイザを組む。
fn vocab_tokenizer(vocab: &[(&str, u32)]) -> DennoTokenizer {
    let mut map = serde_json::Map::new();
    for (piece, vid) in vocab {
        map.insert((*piece).to_string(), serde_json::json!(vid));
    }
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

/// スクリプト (生成トークン列) を one-hot logits で出す決定論モデル。
/// `fallback` は 1.0 の準ピーク。prefill も 1 call として数える。
struct ScriptModel {
    script: Vec<u32>,
    fallback: u32,
    vocab: usize,
    ctx: usize,
    calls: usize,
}

impl Model for ScriptModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        std::slice::from_ref(&EOS)
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut KvCache,
    ) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(&peak) = self.script.get(idx) {
            logits[peak as usize] = 5.0;
        }
        if (self.fallback as usize) < self.vocab && Some(self.fallback) != self.script.get(idx).copied()
        {
            logits[self.fallback as usize] = 1.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn msgs() -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: "t0".into(),
    }]
}

/// 1 リクエストを最後まで回す。`logprob_top = Some(n)` で全語彙を top に載せる。
fn run(
    tok: DennoTokenizer,
    script: Vec<u32>,
    fallback: u32,
    constraint: Option<&ToolConstraint>,
    max_tokens: usize,
    logprob_top: Option<usize>,
) -> ChatOutput {
    let ctx = 32_768;
    let vocab = tok.vocab_size();
    let model = ScriptModel {
        script,
        fallback,
        vocab,
        ctx,
        calls: 0,
    };
    let mut e = Engine::from_parts(Box::new(model), tok, "fsm3067", None);
    let mut sess = e
        .begin_chat_with_tools(None, &msgs(), &params(max_tokens), None, constraint, None)
        .unwrap();
    if let Some(n) = logprob_top {
        sess.enable_logprobs(n);
    }
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    sess.into_output()
}

fn constraint(names: &[&str]) -> ToolConstraint {
    ToolConstraint {
        names: names.iter().map(|s| s.to_string()).collect(),
    }
}

/// スキャフォールド + 本文 + close + eos。
fn script_with_body(body: &[u32]) -> Vec<u32> {
    let mut s = vec![
        id("t0"),
        id("<tool_call>"),
        NL,
        id("<function="),
        id("get_weather"),
        id(">"),
    ];
    s.extend_from_slice(body);
    s.push(id("</tool_call>"));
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

fn logprob_of(lp: &denno_engine::TokenLogprob, token: u32) -> f32 {
    lp.top
        .iter()
        .find(|t| t.token == token)
        .map(|t| t.logprob)
        .unwrap_or_else(|| panic!("top に id {token} が無い"))
}

// ---------------------------------------------------------------------------
// 深い入れ子 (深さ上限が無いこと・close 検出が壊れないこと)
// ---------------------------------------------------------------------------

#[test]
fn deeply_nested_arrays_and_objects_do_not_overflow_or_break_close() {
    let depth = 4096usize;
    let mut body = Vec::with_capacity(depth * 2);
    // 1 トークン = 1 バイトの "[", "]" を交互の入れ子として積む
    // ("[", "{", "}" ,"]" を混ぜる)。
    for i in 0..depth {
        body.push(match i % 2 {
            0 => id("["),
            _ => id("{"),
        });
    }
    for i in (0..depth).rev() {
        body.push(match i % 2 {
            0 => id("]"),
            _ => id("}"),
        });
    }
    let script = script_with_body(&body);
    let vocab = vocab_tokenizer(VOCAB).vocab_size();
    let out = run(
        vocab_tokenizer(VOCAB),
        script.clone(),
        id("t0"),
        Some(&constraint(&["get_weather"])),
        script.len(),
        Some(vocab),
    );

    // close が深い入れ子の後でも 1 回で認識され、EOS で正常終了する。
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.output_tokens, script.len());
    assert!(
        out.text.ends_with("</tool_call>"),
        "close が本文に飲まれた: tail={:?}",
        &out.text[out.text.len().saturating_sub(32)..]
    );
    assert_eq!(out.text.matches('[').count(), depth / 2);
    assert_eq!(out.text.matches(']').count(), depth / 2);
    assert_eq!(out.text.matches('{').count(), depth / 2);
    assert_eq!(out.text.matches('}').count(), depth / 2);

    // 本文の途中 (深さ ~depth/2) でもマスクは Body の規則 = EOS 以外すべて許容。
    let deep_step = 6 + depth; // scaffold 6 トークンの直後から数えて中央付近
    let lp = &out.logprobs[deep_step];
    let finite = finite_ids(lp);
    assert_eq!(
        finite.len(),
        vocab - 1,
        "Body で許容集合が絞られた: {finite:?}"
    );
    assert!(!finite.contains(&EOS));
    assert_eq!(logprob_of(lp, EOS), f32::NEG_INFINITY);
    // 入れ子の深さに依存した -inf は無い (再帰・深さ上限が無い証拠)。
    for token in 0..vocab as u32 {
        if token != EOS {
            assert!(
                logprob_of(lp, token).is_finite(),
                "深い入れ子で id {token} が -inf になった"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// エスケープされた引用符 / Unicode
// ---------------------------------------------------------------------------

#[test]
fn escaped_quotes_and_unicode_arguments_are_unconstrained() {
    // {"s":"\"天気\u0041"} 相当。引用符・バックスラッシュ・マルチバイト・
    // 6 バイトの \u エスケープを本文に置く。
    let body = vec![
        id("{"),
        id("\""),
        id("a"),
        id("\\\""),
        id("天"),
        id("気"),
        id("\\u0041"),
        id("\\"),
        id("u"),
        id("0"),
        id("0"),
        id("4"),
        id("1"),
        id("\""),
        id("}"),
    ];
    let script = script_with_body(&body);
    let vocab = vocab_tokenizer(VOCAB).vocab_size();
    let out = run(
        vocab_tokenizer(VOCAB),
        script.clone(),
        id("t0"),
        Some(&constraint(&["get_weather"])),
        script.len(),
        Some(vocab),
    );

    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert!(
        out.text.contains("\\\"天気\\u0041\\u0041"),
        "エスケープ/Unicode が本文で化けた: {:?}",
        out.text
    );
    assert!(out.text.ends_with("</tool_call>"));

    // 各本文ステップで許容集合は EOS 以外の全語彙 (本文は自由)。
    for step in 6..6 + body.len() {
        let finite = finite_ids(&out.logprobs[step]);
        assert_eq!(finite.len(), vocab - 1, "step {step}: {finite:?}");
        assert!(!finite.contains(&EOS), "step {step} で EOS が許容された");
    }
    // マルチバイト片の bytes は UTF-8 のまま (化けない)。
    let mb_step = 6 + 4; // "天"
    assert_eq!(
        out.logprobs[mb_step].bytes,
        "天".as_bytes().to_vec(),
        "マルチバイト片の bytes が UTF-8 でない"
    );
}

// ---------------------------------------------------------------------------
// 許容集合が空 (panic / NaN を作らない)
// ---------------------------------------------------------------------------

#[test]
fn empty_allowed_set_at_name_state_relaxes_without_panic() {
    // 拘束名 "missing_tool" は語彙のどの piece とも接頭辞を共有しないため、
    // Name 状態の許容集合は空になる。apply はマスクを諦め、全 logits を残す。
    let script = vec![
        id("t0"),
        id("<tool_call>"),
        NL,
        id("<function="),
        id("t0"),
        id("t0"),
        EOS,
    ];
    let vocab = vocab_tokenizer(VOCAB).vocab_size();
    let out = run(
        vocab_tokenizer(VOCAB),
        script.clone(),
        id("t0"),
        Some(&constraint(&["missing_tool"])),
        script.len(),
        Some(vocab),
    );

    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.output_tokens, script.len());
    assert!(
        out.text.contains("<function=t0t0"),
        "空許容集合で状態が壊れた: {:?}",
        out.text
    );
    // Name 状態のステップ (logprobs[4]) は「緩和」なので EOS も有限のまま。
    // 通常の Name 状態なら EOS は -inf になるため、これが分岐の発火証拠。
    let lp = &out.logprobs[4];
    assert_eq!(finite_ids(lp).len(), vocab, "緩和されていない: {:?}", finite_ids(lp));
    assert!(
        logprob_of(lp, EOS).is_finite(),
        "空許容集合なのに EOS が -inf (全マスク) のまま"
    );
    for token in 0..vocab as u32 {
        assert!(
            logprob_of(lp, token).is_finite(),
            "空許容集合で id {token} が -inf"
        );
    }
}

#[test]
fn empty_allowed_set_at_head_state_relaxes_without_panic() {
    // 語彙から改行片 "Ċ" を除くと、OPEN 直後の Head 状態で許容集合が空になる。
    // (Head は "\n<function=" の強制なので、改行を作れる piece が無いと空)
    let no_nl: Vec<(&str, u32)> = VOCAB.iter().copied().filter(|(p, _)| *p != "Ċ").collect();
    let vocab = vocab_tokenizer(&no_nl).vocab_size();
    // NL トークン (id 3) は語彙に無いので piece を持たない。
    let script = vec![id("t0"), id("<tool_call>"), id("t0"), EOS];
    let out = run(
        vocab_tokenizer(&no_nl),
        script.clone(),
        id("t0"),
        Some(&constraint(&["get_weather"])),
        script.len(),
        Some(vocab),
    );

    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.output_tokens, script.len());
    assert_eq!(out.text, "t0<tool_call>t0", "text={:?}", out.text);
    // Head 状態 (logprobs[2] = OPEN を feed した次のステップ) で緩和 =
    // EOS も、piece の無い id 3 も有限。
    let lp = &out.logprobs[2];
    assert_eq!(finite_ids(lp).len(), vocab, "緩和されていない");
    assert!(logprob_of(lp, EOS).is_finite());
    assert!(logprob_of(lp, NL).is_finite(), "piece 無し id が -inf でない");
    for token in 0..vocab as u32 {
        assert!(
            logprob_of(lp, token).is_finite(),
            "Head 空許容集合で id {token} が -inf"
        );
    }
}

// ---------------------------------------------------------------------------
// マスク生成の決定論
// ---------------------------------------------------------------------------

#[test]
fn mask_generation_is_bit_deterministic_across_runs() {
    let body = vec![
        id("{"),
        id("["),
        id("\\\""),
        id("天"),
        id("\\u0041"),
        id("]"),
        id("}"),
    ];
    let script = script_with_body(&body);
    let vocab = vocab_tokenizer(VOCAB).vocab_size();
    let max_tokens = script.len();
    let c = constraint(&["get_weather"]);
    let a = run(
        vocab_tokenizer(VOCAB),
        script.clone(),
        id("t0"),
        Some(&c),
        max_tokens,
        Some(vocab),
    );
    let b = run(
        vocab_tokenizer(VOCAB),
        script,
        id("t0"),
        Some(&c),
        max_tokens,
        Some(vocab),
    );

    assert_eq!(a.text, b.text);
    assert_eq!(a.output_tokens, b.output_tokens);
    assert_eq!(a.logprobs.len(), b.logprobs.len());
    for (i, (x, y)) in a.logprobs.iter().zip(b.logprobs.iter()).enumerate() {
        assert_eq!(x.token, y.token, "step {i}");
        assert_eq!(
            x.logprob.to_bits(),
            y.logprob.to_bits(),
            "step {i}: logprob がビット一致しない"
        );
        assert_eq!(finite_ids(x), finite_ids(y), "step {i}: 許容集合が違う");
        assert_eq!(x.bytes, y.bytes, "step {i}: bytes が違う");
    }
}

#[test]
fn watch_state_mask_is_stable_across_consecutive_steps() {
    // Watch のまま進む自由テキストでは、状態が変わらない限り許容集合は同じ。
    // (状態キャッシュが古い集合を返さないこと / 同じ状態で集合が揺れないこと)
    let script = vec![id("t0"), id("t0"), id("t0"), EOS];
    let vocab = vocab_tokenizer(VOCAB).vocab_size();
    // 拘束未充足の間は EOS が禁止なので、EOS まで行かず max_tokens で止める。
    let max_tokens = 3;
    let out = run(
        vocab_tokenizer(VOCAB),
        script,
        id("t0"),
        Some(&constraint(&["get_weather"])),
        max_tokens,
        Some(vocab),
    );
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.text, "t0t0t0");
    let first = finite_ids(&out.logprobs[0]);
    assert_eq!(first.len(), vocab - 1);
    assert!(!first.contains(&EOS));
    for (i, lp) in out.logprobs.iter().enumerate() {
        assert_eq!(finite_ids(lp), first, "step {i} で許容集合が揺れた");
        assert_eq!(logprob_of(lp, EOS), f32::NEG_INFINITY, "step {i}");
    }
}
