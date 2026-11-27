//! Task 2042: `toolmask` 拘束デコードの文法・UTF-8・深い入力・マスク整合の監査。
//!
//! 対象 (公開 API のみ):
//! - `crates/denno-engine/src/toolmask.rs` の状態機械 Watch → Head → Name →
//!   Body → Done。拘束の対象は tool 名のみで、arguments (Body) は自由。
//! - 本ファイルは「正しい JSON 引数列が誤ってマスクされない」「不正な
//!   スキャフォールドは弾かれる」「Unicode エスケープ / マルチバイト UTF-8 が
//!   状態を壊さない」「深い入れ子でも再帰せずスタックを溢れさせない」
//!   「マスクは語彙内の許容集合の完全な補集合になる」を固定する。
//!
//! CPU のみ・決定的・ネットワーク / 実モデルファイル無し。デバッグ出力なし。

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{tool_tokenizer, ScriptModel, TOOL_VOCAB};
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
const RUN_TOOL: u32 = 25;
const TOKYO: u32 = 27;
const CHECKING: u32 = 28;

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

/// TOOL_VOCAB から piece の id を引く。
fn base(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("TOOL_VOCAB に {piece:?} が無い"))
}

/// TOOL_VOCAB に追加 piece を **密な id** (33 から) で足したトークナイザ。
///
/// `tool_tokenizer_with` は追加 id を 40 から振るため、語彙数 (= 件数) が
/// 40 未満になり `ToolMask::compute_allowed` の `0..vocab_size()` から外れる。
/// ここでは密に並べて全 id を到達可能にする。
fn dense_tokenizer(extras: &[&str]) -> (DennoTokenizer, Vec<u32>) {
    let mut map = serde_json::Map::new();
    for (piece, id) in TOOL_VOCAB {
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

/// 与えたトークナイザ + ScriptModel で拘束デコードを最後まで回す。
fn run_tok(
    tok: DennoTokenizer,
    script: Vec<u32>,
    fallback: u32,
    names: &[&str],
    logprobs: usize,
) -> ChatOutput {
    let mut e = Engine::from_parts(
        Box::new(ScriptModel::new(script, fallback)),
        tok,
        "audit",
        None,
    );
    let mut sess = e
        .begin_chat_with_tools(
            None,
            &msgs("t0"),
            &params(64),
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

/// 基本語彙だけで回す (extras 無し)。
fn run(script: Vec<u32>, fallback: u32, names: &[&str], logprobs: usize) -> ChatOutput {
    run_tok(tool_tokenizer().unwrap(), script, fallback, names, logprobs)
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

/// Body / Watch など「自由」な状態で許容されるべき id 集合
/// (語彙内 0..33 から EOS を除き、追加 id を足したもの)。
fn expected_free(extra_ids: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = (0..VOCAB).filter(|&id| id != EOS).collect();
    v.extend_from_slice(extra_ids);
    v.sort_unstable();
    v
}

// ---------------------------------------------------------------------------
// 1. 正しい JSON 引数 (エスケープ / マルチバイト / 入れ子) はマスクされない
// ---------------------------------------------------------------------------

#[test]
fn valid_json_arguments_are_never_masked() {
    // arguments は自由 (Body)。JSON のエスケープ列・マルチバイト UTF-8・
    // 入れ子構造・本文中の "<tool_call>" リテラルがそのまま通ることを固定する。
    let body_escape = r#"{"city":"\u6771\u4eac"}"#;
    let body_utf8 = "東京";
    let body_nested = r#"{"nested":{"a":[1,[2,{"b":3}]]}}"#;
    let body_literal_open = r#"{"note":"<tool_call> ok"}"#;
    let extras = [body_escape, body_utf8, body_nested, body_literal_open];
    let (tok, extra_ids) = dense_tokenizer(&extras);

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
    let out = run_tok(tok, script, TOKYO, &["get_weather"], 48);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert!(
        out.text.contains("<function=get_weather>"),
        "text={}",
        out.text
    );
    for body in extras {
        assert!(
            out.text.contains(body),
            "本文が欠落: {body:?} in {}",
            out.text
        );
    }
    assert!(out.text.contains("</tool_call>"), "text={}", out.text);

    // 各 Body ステップで EOS だけが禁止され、語彙内の他はすべて有限。
    // (logprobs の添字: 0 Checking. / 1 OPEN / 2 Ċ / 3 HEAD / 4 名前 /
    //  5 ">" / 6..9 Body / 10 close)
    let free = expected_free(&extra_ids);
    for i in 6..=9 {
        assert_eq!(finite_ids(&out.logprobs[i]), free, "Body ステップ {i}");
        assert!(
            logprob_of(&out.logprobs[i], EOS) == f32::NEG_INFINITY,
            "Body で EOS が許容された (ステップ {i})"
        );
    }
    // マルチバイト片の bytes が UTF-8 のまま保持される。
    assert_eq!(out.logprobs[7].bytes, body_utf8.as_bytes().to_vec());
    assert_eq!(out.logprobs[0].bytes, b"Checking.".to_vec());
}

// ---------------------------------------------------------------------------
// 2. 部分的な close では block を終えない (KMP fallback)
// ---------------------------------------------------------------------------

#[test]
fn partial_close_in_body_does_not_terminate_block() {
    // Body の途中に "</tool_cal" が現れても Done へ落ちず、EOS は引き続き
    // 禁止される。続く 1 バイトで復帰し、最後に本物の close で Done になる。
    let partial = "</tool_cal";
    let stray = "x";
    let extras = [partial, stray];
    let (tok, extra_ids) = dense_tokenizer(&extras);

    let script = vec![
        CHECKING,
        OPEN,
        NEWLINE,
        HEAD,
        GET_WEATHER,
        GT,
        extra_ids[0],
        extra_ids[1],
        CLOSE,
        EOS,
    ];
    let out = run_tok(tok, script, TOKYO, &["get_weather"], 48);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert!(
        out.text.contains("</tool_calx</tool_call>"),
        "text={}",
        out.text
    );

    let free = expected_free(&extra_ids);
    // 部分 close のステップと、その次の 1 バイトのステップ: どちらも Body の
    // ままなので EOS は禁止・語彙内は自由。
    for i in [6usize, 7] {
        assert_eq!(finite_ids(&out.logprobs[i]), free, "ステップ {i}");
        assert!(
            logprob_of(&out.logprobs[i], EOS) == f32::NEG_INFINITY,
            "部分 close で Done に落ちた (ステップ {i})"
        );
    }
    // 本物の close のステップも Body (EOS 禁止) → 供給後に Done。
    assert_eq!(out.logprobs[8].token, CLOSE);
    assert!(logprob_of(&out.logprobs[8], EOS) == f32::NEG_INFINITY);
}

// ---------------------------------------------------------------------------
// 3. 不正なスキャフォールドは弾かれる (Head / Name)
// ---------------------------------------------------------------------------

#[test]
fn invalid_scaffold_tokens_are_blocked() {
    // Head では "\n<function=" の次の 1 バイトしか許されない。モデルが
    // 無関係なトークン (t0) をピークにしても、マスクで改行へ強制される。
    let script = vec![
        CHECKING,
        OPEN,
        base("t0"), // 不正: Head で弾かれ fallback (改行) が選ばれる
        HEAD,
        GET_WEATHER,
        GT,
        CLOSE,
        EOS,
    ];
    let out = run(script, NEWLINE, &["get_weather"], 48);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.logprobs[2].token, NEWLINE, "Head で改行に強制されない");
    assert_eq!(finite_ids(&out.logprobs[2]), vec![NEWLINE]);
    assert!(logprob_of(&out.logprobs[2], base("t0")) == f32::NEG_INFINITY);

    // Name では候補名の接頭辞しか許されない。指定外ツール名は -inf。
    let script = vec![
        CHECKING, OPEN, NEWLINE, HEAD,
        RUN_TOOL, // 不正: Named 拘束で弾かれ fallback が選ばれる
        GT, CLOSE, EOS,
    ];
    let out = run(script, GET_WEATHER, &["get_weather"], 48);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.logprobs[4].token, GET_WEATHER);
    assert_eq!(finite_ids(&out.logprobs[4]), vec![GET_WEATHER]);
    assert!(
        logprob_of(&out.logprobs[4], RUN_TOOL) == f32::NEG_INFINITY,
        "指定外ツール名が許容された"
    );
}

// ---------------------------------------------------------------------------
// 4. 4 バイト UTF-8 (絵文字) を含む名前の分割トークン
// ---------------------------------------------------------------------------

#[test]
fn unicode_name_with_four_byte_char_advances_cleanly() {
    // 名前 "天気😀" を 1 文字ずつのトークン (天 / 気 / 😀) で構築する。
    // 😀 は UTF-8 4 バイトで、トークン境界は文字境界と一致する。
    let emoji = "😀";
    let extras = [emoji];
    let (tok, extra_ids) = dense_tokenizer(&extras);
    let emoji_id = extra_ids[0];
    let script = vec![
        CHECKING,
        OPEN,
        NEWLINE,
        HEAD,
        base("天"),
        base("気"),
        emoji_id,
        GT,
        TOKYO,
        CLOSE,
        EOS,
    ];
    let out = run_tok(tok, script, TOKYO, &["天気😀"], 48);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert!(out.text.contains("<function=天気😀>"), "text={}", out.text);
    // 名前構築中の許容集合が候補接頭辞だけであること。
    assert_eq!(
        finite_ids(&out.logprobs[4]),
        vec![base("天"), base("天気")],
        "1 文字目の許容集合"
    );
    assert_eq!(finite_ids(&out.logprobs[5]), vec![base("気")]);
    assert_eq!(finite_ids(&out.logprobs[6]), vec![emoji_id]);
    assert_eq!(finite_ids(&out.logprobs[7]), vec![GT]);
    // 4 バイト片が UTF-8 のまま保持される。
    assert_eq!(out.logprobs[6].bytes, emoji.as_bytes().to_vec());
    assert_eq!(out.logprobs[6].bytes.len(), 4);
}

// ---------------------------------------------------------------------------
// 5. 深い入れ子 (再帰しない) — スタックを溢れさせない
// ---------------------------------------------------------------------------

#[test]
fn deeply_nested_arguments_do_not_recurse_or_overflow() {
    // 40,000 バイトの 1 トークン = 20,000 段の入れ子。状態機械はバイト列を
    // 逐次消費するだけで再帰しないため、深さに依らずスタックは一定。
    const DEPTH: usize = 20_000;
    let mut deep = String::with_capacity(DEPTH * 2);
    for _ in 0..DEPTH {
        deep.push('[');
    }
    for _ in 0..DEPTH {
        deep.push(']');
    }
    assert_eq!(deep.len(), DEPTH * 2);
    let extras = [deep.as_str()];
    let (tok, extra_ids) = dense_tokenizer(&extras);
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
    let out = run_tok(tok, script, TOKYO, &["get_weather"], 48);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert!(out.text.contains(&deep), "深い本文が欠落した");
    assert!(out.text.contains("</tool_call>"), "text 末尾が壊れた");
    // 深い本文のステップでも EOS は禁止 (まだ Body = 拘束未充足)。
    assert_eq!(finite_ids(&out.logprobs[6]), expected_free(&[deep_id]));
    assert!(logprob_of(&out.logprobs[6], EOS) == f32::NEG_INFINITY);
}

// ---------------------------------------------------------------------------
// 6. マスクのビット整合: 語彙外 id は常に -inf、Done 後は無マスク
// ---------------------------------------------------------------------------

#[test]
fn mask_covers_exactly_the_vocab_and_done_is_unmasked() {
    // close のステップ (Body) では EOS と語彙外 id (33..47) が -inf。
    // Done 後のステップでは apply が no-op になり、EOS を含む logits 全長が
    // 有限になる (= 無マスク経路)。
    let script = vec![
        CHECKING,
        OPEN,
        NEWLINE,
        HEAD,
        GET_WEATHER,
        GT,
        TOKYO,
        CLOSE,
        base("t0"), // Done 後の自由生成
        EOS,
    ];
    let out = run(script, TOKYO, &["get_weather"], 48);
    assert_eq!(out.stop_reason, StopReason::EndTurn);

    // close 前 (Body): 語彙内の EOS 以外だけが有限。33..47 は -inf。
    let body = finite_ids(&out.logprobs[7]);
    assert_eq!(body, expected_free(&[]), "close ステップの許容集合");
    for id in VOCAB..48 {
        assert!(
            logprob_of(&out.logprobs[7], id) == f32::NEG_INFINITY,
            "語彙外 id {id} が許容された"
        );
    }
    // Done 後: apply は早期 return するので logits 全長 (48) が有限。
    let done = finite_ids(&out.logprobs[8]);
    assert_eq!(done.len(), 48, "Done 後が無マスクでない: {done:?}");
    assert!(done.contains(&EOS), "Done 後に EOS が禁止された");
    for id in VOCAB..48 {
        assert!(
            logprob_of(&out.logprobs[8], id).is_finite(),
            "Done 後に id {id} がマスクされた"
        );
    }
}

// ---------------------------------------------------------------------------
// 7. 語彙長と許容集合の不整合 (logits 長 < 許容 id) で全 -inf を作らない
// ---------------------------------------------------------------------------

/// 短い logits 長で固定ピーク列を出すモデル。ピークは全て `vocab` 未満に
/// してある (`ScriptModel` は語彙長 48 固定のため使えない)。
struct ShortScript {
    peaks: Vec<u32>,
    vocab: usize,
    eos: Vec<u32>,
    calls: usize,
}

impl Model for ShortScript {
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
        let peak = self.peaks.get(idx).copied().unwrap_or(0);
        if (peak as usize) < self.vocab {
            logits[peak as usize] = 5.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 64)
    }
}

#[test]
fn out_of_range_allowed_set_relaxes_instead_of_all_neg_inf() {
    // logits 長 23 で Name 状態に入ると、許容 id は get_weather(24) /
    // run_tool(25) のみ = 全て範囲外。素朴にマスクすると全 -inf になる。
    // 修正後は緩めて logits を残すので、そのステップの logprobs が有限。
    //
    // ピーク列: OPEN(22) → 0 (Head で改行 17 に強制) → HEAD(18) → 0
    // (Name = 範囲外のみ → 緩和) → 0 ...
    let model = ShortScript {
        peaks: vec![OPEN, 0, HEAD, 0, 0, 0],
        vocab: 23,
        eos: vec![EOS],
        calls: 0,
    };
    let mut e = Engine::from_parts(Box::new(model), tool_tokenizer().unwrap(), "short", None);
    let mut sess = e
        .begin_chat_with_tools(
            None,
            &msgs("t0"),
            &params(6),
            None,
            Some(&constraint(&["get_weather", "run_tool"])),
            None,
        )
        .unwrap();
    sess.enable_logprobs(23);
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, 6);
    // 生成列: OPEN / 改行 / HEAD / (Name で緩和) t0 / t0 / t0
    assert_eq!(out.logprobs[0].token, OPEN);
    assert_eq!(out.logprobs[1].token, NEWLINE);
    assert_eq!(out.logprobs[2].token, HEAD);
    // Name ステップ (index 3): 全 -inf なら logprob は NaN / -inf。
    let lp = &out.logprobs[3];
    assert_eq!(lp.token, 0, "緩和後に先頭 id が選ばれない");
    assert!(
        lp.top.iter().any(|t| t.logprob.is_finite()),
        "全 -inf のまま (緩和されていない)"
    );
    assert_eq!(out.text, "<tool_call>\n<function=t0t0t0");
}
