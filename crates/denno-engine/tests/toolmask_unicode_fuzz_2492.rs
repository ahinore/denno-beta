//! Task 2492: `toolmask` 拘束デコードの敵対的入力監査。
//!
//! 対象 (公開 API のみ): `crates/denno-engine/src/toolmask.rs` の状態機械
//! Watch → Head → Name → Body → Done。拘束の対象は tool 名のみで、arguments
//! (Body) は自由。
//!
//! 本ファイルが固定する不変条件:
//! - JSON のエスケープ列 (`\u0000` / `\uD83D\uDE00` / 入れ子の引用符・
//!   バックスラッシュ) が Body で**解釈されず**、そのままのバイト列で通る。
//! - 実 NUL / 制御バイトのトークンでも状態が前進し EOS は禁止のまま。
//! - 200 段の入れ子でも再帰せず (スタック一定)、状態が壊れない。
//! - logits 長と語彙長が不一致でも全 -inf / NaN を作らない
//!   (短い場合は緩和、長い場合は語彙外スロットを -inf)。
//! - 許容集合が空になる状態では緩和し、無限ループにも全 -inf にもならない。
//!
//! CPU のみ・決定的・ネットワーク / 実モデルファイル無し。デバッグ出力なし。

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{tool_tokenizer, TOOL_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{
    ChatMessage, ChatOutput, Engine, GenParams, StopReason, TokenLogprob, ToolConstraint,
};

/// `tool_tokenizer()` の語彙サイズ (TOOL_VOCAB の最大 id + 1)。
const VOCAB: u32 = 33;
/// `testutil::DUMMY_EOS` と一致する eos id (TOOL_VOCAB の "eos")。
const EOS: u32 = 12;
const OPEN: u32 = 22; // "<tool_call>"
const NEWLINE: u32 = 17; // "Ċ"
const HEAD: u32 = 18; // "<function="
const GT: u32 = 19; // ">"
const CLOSE: u32 = 23; // "</tool_call>"
const GET_WEATHER: u32 = 24;
const TOKYO: u32 = 27;
const CHECKING: u32 = 28;

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

/// TOOL_VOCAB (から `skip` を除く) に追加 piece を **密な id** (33 から) で
/// 足したトークナイザと、追加 id の列を返す。
///
/// `tool_tokenizer_with` は追加 id を 40 から振るため、語彙数が 40 未満になり
/// `compute_allowed` の `0..vocab_size()` から外れる。ここでは密に並べる。
fn build_tokenizer(skip: &[&str], extras: &[&str]) -> (DennoTokenizer, Vec<u32>) {
    let mut map = serde_json::Map::new();
    for (piece, id) in TOOL_VOCAB {
        if skip.contains(piece) {
            continue;
        }
        map.insert((*piece).to_string(), serde_json::json!(id));
    }
    let mut next = VOCAB;
    let mut ids = Vec::with_capacity(extras.len());
    for piece in extras {
        assert!(
            !TOOL_VOCAB.iter().any(|(t, _)| t == piece),
            "extras に TOOL_VOCAB と重複する piece: {piece:?}"
        );
        map.insert((*piece).to_string(), serde_json::json!(next));
        ids.push(next);
        next += 1;
    }
    let tok_json = serde_json::json!({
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
            "unk_token": "[UNK]",
        },
    })
    .to_string();
    let tok = DennoTokenizer::from_json_str(&tok_json, None).unwrap();
    (tok, ids)
}

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn constraint(names: &[&str]) -> ToolConstraint {
    ToolConstraint {
        names: names.iter().map(|s| s.to_string()).collect(),
    }
}

/// 与えたモデル + トークナイザで拘束デコードを最後まで回す。
fn run_model(
    model: Box<dyn Model>,
    tok: DennoTokenizer,
    names: &[&str],
    max_tokens: usize,
    logprobs: usize,
) -> ChatOutput {
    let mut e = Engine::from_parts(model, tok, "audit", None);
    let mut sess = e
        .begin_chat_with_tools(
            None,
            &msgs("t0"),
            &params(max_tokens),
            None,
            Some(&constraint(names)),
            None,
        )
        .unwrap();
    if logprobs > 0 {
        sess.enable_logprobs(logprobs);
    }
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    sess.into_output()
}

/// logprobs 1 ステップ分の有限 (マスクされていない) トークン id を昇順で返す。
fn finite_ids(lp: &TokenLogprob) -> Vec<u32> {
    let mut v: Vec<u32> = lp
        .top
        .iter()
        .filter(|t| t.logprob.is_finite())
        .map(|t| t.token)
        .collect();
    v.sort_unstable();
    v
}

fn logprob_of(lp: &TokenLogprob, id: u32) -> f32 {
    lp.top
        .iter()
        .find(|t| t.token == id)
        .map(|t| t.logprob)
        .unwrap_or_else(|| panic!("top に id {id} が無い"))
}

/// logprobs に NaN が混じっていないこと (全 -inf の緩和失敗を検出する)。
fn assert_no_nan(lp: &TokenLogprob, ctx: &str) {
    for t in &lp.top {
        assert!(!t.logprob.is_nan(), "{ctx}: id {} が NaN", t.token);
    }
    assert!(!lp.logprob.is_nan(), "{ctx}: 生成トークンが NaN");
}

/// Body / Watch など「自由」な状態で許容されるべき id 集合
/// (0..vocab から EOS を除き、追加 id を足したもの)。
fn expected_free(vocab: u32, extra_ids: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = (0..vocab).filter(|&id| id != EOS).collect();
    v.extend_from_slice(extra_ids);
    v.sort_unstable();
    v
}

/// 固定ピーク列を出すモデル。`vocab` は logits 長 (語彙長と独立にできる)。
/// ピークが範囲外のときは logits を触らない (ScriptModel の範囲外 panic を避ける)。
struct PeakModel {
    peaks: Vec<u32>,
    vocab: usize,
    eos: Vec<u32>,
    calls: usize,
}

impl PeakModel {
    fn new(peaks: Vec<u32>, vocab: usize) -> Self {
        Self {
            peaks,
            vocab,
            eos: vec![EOS],
            calls: 0,
        }
    }
}

impl Model for PeakModel {
    fn context(&self) -> usize {
        64
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.peaks.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(&peak) = self.peaks.get(idx) {
            if (peak as usize) < self.vocab {
                logits[peak as usize] = 5.0;
            }
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 64)
    }
}

// ---------------------------------------------------------------------------
// 1. 敵対的 JSON エスケープは Body で解釈されず、そのまま通る
// ---------------------------------------------------------------------------

#[test]
fn adversarial_json_escapes_pass_through_body_unmasked() {
    // \u0000 (NUL のエスケープ表記) / \uD83D\uDE00 (サロゲートペア表記) /
    // 入れ子の引用符・バックスラッシュ / 深い JSON。いずれも arguments は
    // 自由 (Body) なので、エスケープを **デコードせず** 6/12/… バイトの
    // ASCII 列としてそのまま通さなければならない。
    let e_nul = r#"{"nul":"\u0000"}"#;
    let e_emoji = r#"{"emoji":"\uD83D\uDE00"}"#;
    let e_quotes = r#"{"q":"a\"b\\c"}"#;
    let e_nested = r#"{"deep":{"a":[[{"b":1}]]}}"#;
    let bodies = [e_nul, e_emoji, e_quotes, e_nested];
    let (tok, extra_ids) = build_tokenizer(&[], &bodies);

    let script = vec![
        CHECKING,
        OPEN,
        NEWLINE,
        HEAD,
        GET_WEATHER,
        GT,
        extra_ids[0],
        extra_ids[1],
        extra_ids[2],
        extra_ids[3],
        CLOSE,
        EOS,
    ];
    let out = run_model(
        Box::new(PeakModel::new(script, 48)),
        tok,
        &["get_weather"],
        12,
        48,
    );
    assert_eq!(out.stop_reason, StopReason::EndTurn);

    let free = expected_free(VOCAB, &extra_ids);
    for (k, body) in bodies.iter().enumerate() {
        let i = 6 + k;
        // Body ステップ: EOS だけが禁止され、語彙内 + 追加はすべて有限。
        assert_eq!(finite_ids(&out.logprobs[i]), free, "Body ステップ {i}");
        assert_eq!(
            logprob_of(&out.logprobs[i], EOS),
            f32::NEG_INFINITY,
            "Body で EOS が許容された (ステップ {i})"
        );
        assert_no_nan(&out.logprobs[i], "escapes");
        // エスケープは解釈されず、生の ASCII バイト列のまま記録される。
        assert_eq!(
            out.logprobs[i].bytes,
            body.as_bytes().to_vec(),
            "エスケープがデコードされた (ステップ {i})"
        );
    }
    for body in bodies {
        assert!(
            out.text.contains(body),
            "本文が欠落/変換された: {body:?} in {:?}",
            out.text
        );
    }
    assert!(out.text.contains("</tool_call>"), "text={:?}", out.text);
}

// ---------------------------------------------------------------------------
// 2. 実 NUL / 制御バイトのトークンでも状態が前進し EOS は禁止のまま
// ---------------------------------------------------------------------------

#[test]
fn real_nul_and_control_byte_tokens_keep_state_advancing() {
    // ByteLevel 語彙で byte 0x00 は U+0100、0x01 は U+0101 に対応する。
    // piece_bytes は実バイト [0x00] / [0x01] を返す。Body は自由なので
    // これらも許容され、状態は Body のまま EOS は禁止される。
    let (tok, extra_ids) = build_tokenizer(&[], &["\u{0100}", "\u{0101}"]);
    let script = vec![
        CHECKING,
        OPEN,
        NEWLINE,
        HEAD,
        GET_WEATHER,
        GT,
        extra_ids[0], // NUL
        extra_ids[1], // SOH
        CLOSE,
        EOS,
    ];
    let out = run_model(
        Box::new(PeakModel::new(script, 48)),
        tok,
        &["get_weather"],
        10,
        48,
    );
    assert_eq!(out.stop_reason, StopReason::EndTurn);

    let free = expected_free(VOCAB, &extra_ids);
    for (i, want) in [(6usize, vec![0x00u8]), (7, vec![0x01u8])] {
        assert_eq!(finite_ids(&out.logprobs[i]), free, "制御バイト {i}");
        assert_eq!(
            logprob_of(&out.logprobs[i], EOS),
            f32::NEG_INFINITY,
            "制御バイト {i} で EOS が許容された"
        );
        assert_no_nan(&out.logprobs[i], "control");
        assert_eq!(out.logprobs[i].bytes, want, "制御バイトの piece が違う {i}");
    }
    // 状態機械は制御バイトで死なず、本物の close まで到達して Done になる。
    assert!(out.text.contains("</tool_call>"), "text={:?}", out.text);
}

// ---------------------------------------------------------------------------
// 3. 200 段の入れ子でも再帰しない (スタック一定)・状態が壊れない
// ---------------------------------------------------------------------------

#[test]
fn deeply_nested_200_levels_advance_without_recursion() {
    const DEPTH: usize = 200;
    let mut deep = String::with_capacity(DEPTH * 2 + 2);
    deep.push('{');
    for _ in 0..DEPTH {
        deep.push('[');
    }
    for _ in 0..DEPTH {
        deep.push(']');
    }
    deep.push('}');
    let (tok, extra_ids) = build_tokenizer(&[], &[deep.as_str()]);
    let deep_id = extra_ids[0];
    let script = vec![
        CHECKING,
        OPEN,
        NEWLINE,
        HEAD,
        GET_WEATHER,
        GT,
        deep_id,
        CLOSE,
        EOS,
    ];
    let out = run_model(
        Box::new(PeakModel::new(script, 48)),
        tok,
        &["get_weather"],
        9,
        48,
    );
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(
        finite_ids(&out.logprobs[6]),
        expected_free(VOCAB, &[deep_id])
    );
    assert_eq!(logprob_of(&out.logprobs[6], EOS), f32::NEG_INFINITY);
    assert_no_nan(&out.logprobs[6], "deep");
    assert_eq!(out.logprobs[6].bytes, deep.as_bytes().to_vec());
    assert!(out.text.contains(&deep), "深い本文が欠落した");
    assert!(out.text.contains("</tool_call>"), "text 末尾が壊れた");
}

// ---------------------------------------------------------------------------
// 4. logits が語彙より短い (Body) — 範囲内は正しくマスクし NaN を出さない
// ---------------------------------------------------------------------------

#[test]
fn logits_shorter_than_vocab_in_body_masks_without_nan() {
    // logits 長 27 < 語彙長 33。Body では allowed が語彙全体 (EOS 除く) だが
    // allowed[0]=0 が範囲内なので緩和せず、0..27 の EOS だけを -inf にする。
    // 語彙 27..32 は logits に無いので触らない (panic しない)。
    let script = vec![
        OPEN,
        NEWLINE,
        HEAD,
        GET_WEATHER,
        GT,
        0, // Body (peak t0)
        CLOSE,
        EOS,
    ];
    let out = run_model(
        Box::new(PeakModel::new(script, 27)),
        tool_tokenizer().unwrap(),
        &["get_weather"],
        8,
        27,
    );
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    let lp = &out.logprobs[5];
    assert_no_nan(lp, "short-body");
    assert_eq!(
        logprob_of(lp, EOS),
        f32::NEG_INFINITY,
        "Body で EOS が許容された"
    );
    let want: Vec<u32> = (0..27).filter(|&id| id != EOS).collect();
    assert_eq!(finite_ids(lp), want, "短い logits の Body 許容集合");
}

// ---------------------------------------------------------------------------
// 5. logits が語彙より短く許容 id が全て範囲外 (Name) — 緩和する
// ---------------------------------------------------------------------------

#[test]
fn logits_shorter_than_vocab_in_name_relaxes_without_all_neg_inf() {
    // logits 長 23 で Name に入ると許容は get_weather(24)/run_tool(25) のみ
    // = 全て範囲外。素朴にマスクすると全 -inf になり NaN を生む。緩和して
    // 有限 logits を残すことを固定する。
    let script = vec![OPEN, NEWLINE, HEAD, 0, 0];
    let out = run_model(
        Box::new(PeakModel::new(script, 23)),
        tool_tokenizer().unwrap(),
        &["get_weather", "run_tool"],
        5,
        23,
    );
    let lp = &out.logprobs[3];
    assert_no_nan(lp, "short-name");
    assert!(
        lp.top.iter().any(|t| t.logprob.is_finite()),
        "全 -inf のまま (緩和されていない)"
    );
    // 緩和時は EOS も含めて無マスクになる (無限ループに落ちない)。
    assert!(
        logprob_of(lp, EOS).is_finite(),
        "緩和時に EOS が -inf のまま"
    );
}

// ---------------------------------------------------------------------------
// 6. logits が語彙より長い — 語彙外スロットは常に -inf
// ---------------------------------------------------------------------------

#[test]
fn logits_longer_than_vocab_masks_extra_slots() {
    // logits 長 64 > 語彙長 33。語彙外 id 33..63 は実在しないので -inf。
    // Watch (自由) でも語彙内 0..32 の EOS 以外だけが有限。
    let out = run_model(
        Box::new(PeakModel::new(vec![0], 64)),
        tool_tokenizer().unwrap(),
        &["get_weather"],
        1,
        64,
    );
    let lp = &out.logprobs[0];
    assert_no_nan(lp, "long");
    assert_eq!(
        finite_ids(lp),
        expected_free(VOCAB, &[]),
        "Watch の許容集合"
    );
    for id in VOCAB..64 {
        assert_eq!(
            logprob_of(lp, id),
            f32::NEG_INFINITY,
            "語彙外スロット {id} が許容された"
        );
    }
    assert_eq!(logprob_of(lp, EOS), f32::NEG_INFINITY);
}

// ---------------------------------------------------------------------------
// 7. 許容集合が空になる (">" トークン欠落) — 緩和して全 -inf / NaN を避ける
// ---------------------------------------------------------------------------

#[test]
fn empty_allow_set_relaxes_without_all_neg_inf() {
    // 語彙から ">" を抜くと、Name で名前を完成させた後は > が無く、かつ
    // 名前を延長するトークンも無い = 許容集合が空。この状態で apply は
    // マスクを緩める (全 -inf にしない)。モデルのピークがそのまま出る。
    let (tok, _) = build_tokenizer(&[">"], &[]);
    let script = vec![OPEN, NEWLINE, HEAD, GET_WEATHER, TOKYO];
    let out = run_model(
        Box::new(PeakModel::new(script, 48)),
        tok,
        &["get_weather"],
        5,
        48,
    );
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    let lp = &out.logprobs[4];
    assert_no_nan(lp, "empty-allow");
    assert!(
        lp.top.iter().any(|t| t.logprob.is_finite()),
        "空の許容集合で全 -inf のまま (緩和されていない)"
    );
    // 緩和後は無マスク: EOS も有限になり無限ループに落ちない。
    assert!(
        logprob_of(lp, EOS).is_finite(),
        "緩和時に EOS が -inf のまま"
    );
    // モデルのピーク (Tokyo) が拘束されずに出る。
    assert_eq!(out.logprobs[4].token, TOKYO);
    assert!(out.text.ends_with("Tokyo"), "text={:?}", out.text);
}
