//! Task 1769: `toolmask` / `ToolConstraint` の拘束デコード境界テスト。
//!
//! 対象 (公開 API のみ。`src/` は変更しない):
//! - ツール定義 JSON (JSON Schema) から取り出した名前で拘束を作っても、マスクの
//!   挙動は**名前だけ**に依存すること。engine の `toolmask.rs` は
//!   「拘束の対象は tool 名のみ (arguments は自由。schema 拘束は将来課題)」と
//!   明記しており、JSON Schema の解釈は engine では行わない。ここでは
//!   サーバー (`denno-server/src/openai.rs` の `map_tools`) と同じ規則で
//!   tools JSON から名前を抽出し、schema の中身 (空 object / プリミティブ /
//!   required / enum / 入れ子) がマスク結果を変えないことを固定する。
//! - 不正 JSON / 非配列 tools / 非 object な parameters / 空名 / `>` 入り名は
//!   clean に Err か「無マスク」へ落ち、panic しないこと。
//! - マスク不変条件: 許容外トークンは -inf、許容トークンは有限のまま
//!   (順序と相対値は定数シフトのみで保存)、拘束未充足の間は EOS 禁止。
//! - 状態遷移 (Watch → Head → Name → Body → Done)、セッション間のリセット、
//!   同一トークン列の決定論、マルチバイト名前 (天気) の分割トークン。
//! - 語彙境界 (logits 長 0 / 1 / 19)・語彙外 EOS id・全マスク時に panic / NaN が
//!   出ないこと。
//!
//! CPU のみ・ネットワーク / 外部モデルファイル無し・決定的。デバッグ出力なし。

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{tool_script_engine, tool_tokenizer, TOOL_VOCAB};
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams, StopReason, ToolConstraint};

/// `tool_tokenizer()` の語彙サイズ (TOOL_VOCAB の最大 id + 1)。
const VOCAB: u32 = 33;
/// `testutil::DUMMY_EOS` と一致する eos id (TOOL_VOCAB の "eos")。
const EOS: u32 = 12;
/// 拘束の強制スキャフォールド断片 (TOOL_VOCAB の id)。
const OPEN: u32 = 22; // "<tool_call>"
const NEWLINE: u32 = 17; // "Ċ" (ByteLevel で "\n")
const HEAD: u32 = 18; // "<function="
const GT: u32 = 19; // ">"
const GET_WEATHER: u32 = 24;
const RUN_TOOL: u32 = 25;

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("TOOL_VOCAB に {piece:?} が無い"))
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

/// ScriptModel + tool_tokenizer で拘束デコードを最後まで回す
/// (scheduler と同じ `begin_chat_with_tools` → `step_chat` 経路)。
fn run_full(
    script: &[u32],
    fallback: u32,
    constraint: Option<&ToolConstraint>,
    logprobs: bool,
    max_tokens: usize,
) -> ChatOutput {
    let mut e = tool_script_engine("m", None, script.to_vec(), fallback).unwrap();
    let mut sess = e
        .begin_chat_with_tools(
            None,
            &msgs("t0"),
            &params(max_tokens),
            None,
            constraint,
            None,
        )
        .unwrap();
    if logprobs {
        // 全語彙を top に載せる (マスク後の分布をそのまま観測する)。
        sess.enable_logprobs(VOCAB as usize);
    }
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    sess.into_output()
}

fn run(script: &[u32], fallback: u32, constraint: Option<&ToolConstraint>) -> ChatOutput {
    run_full(script, fallback, constraint, false, 64)
}

/// 完全な tool_call block を吐くスクリプト。`name` はモデルが選ぼうとする名前。
fn block_script(name: &str) -> Vec<u32> {
    [
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        name,
        ">",
        "city",
        "Tokyo",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect()
}

/// `step_chat` が記録した logprobs のうち 1 ステップ分の「有限なトークン id」。
fn finite_ids(lp: &denno_engine::TokenLogprob) -> Vec<u32> {
    lp.top
        .iter()
        .filter(|t| t.logprob.is_finite())
        .map(|t| t.token)
        .collect()
}

fn logprob_of(lp: &denno_engine::TokenLogprob, id: u32) -> f32 {
    lp.top
        .iter()
        .find(|t| t.token == id)
        .map(|t| t.logprob)
        .unwrap_or_else(|| panic!("top に id {id} が無い"))
}

/// ツール定義 JSON から拘束対象の名前を取り出す。`denno-server/src/openai.rs` の
/// `map_tools` と同じ検証 (type=function / 非空 name / parameters は object) だけを
/// 行い、schema の中身は見ない (= engine の拘束は名前だけに依存する)。
fn names_from_tools(raw: &str) -> Result<Vec<String>, String> {
    let v: serde_json::Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    let arr = v
        .as_array()
        .ok_or_else(|| "tools must be an array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, t) in arr.iter().enumerate() {
        let obj = t
            .as_object()
            .ok_or_else(|| format!("tools[{i}] is not a valid tool definition"))?;
        if let Some(kind) = obj.get("type") {
            if kind != "function" {
                return Err(format!(
                    "tools[{i}].type: unsupported value {kind:?} (function)"
                ));
            }
        }
        let f = obj
            .get("function")
            .and_then(|f| f.as_object())
            .ok_or_else(|| format!("tools[{i}].function is required"))?;
        let name = f
            .get("name")
            .and_then(|n| n.as_str())
            .ok_or_else(|| format!("tools[{i}].function.name must be a string"))?;
        if name.trim().is_empty() {
            return Err(format!(
                "tools[{i}].function.name must be a non-empty string"
            ));
        }
        match f.get("parameters") {
            None | Some(serde_json::Value::Null) => {}
            Some(p) if p.is_object() => {}
            Some(_) => {
                return Err(format!(
                    "tools[{i}].function.parameters must be a JSON object"
                ))
            }
        }
        out.push(name.to_string());
    }
    Ok(out)
}

/// logits を固定パターンで返す最小モデル (語彙長だけを自由に変える)。
///
/// `peak` が範囲内ならそこを 5.0、他を 0.0 にする (greedy は peak を選ぶ)。
struct FixedLogits {
    vocab: usize,
    eos: Vec<u32>,
    peak: u32,
}

impl Model for FixedLogits {
    fn context(&self) -> usize {
        64
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let mut logits = vec![0.0f32; self.vocab];
        if (self.peak as usize) < self.vocab {
            logits[self.peak as usize] = 5.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 64)
    }
}

fn run_fixed(
    model: FixedLogits,
    constraint: Option<&ToolConstraint>,
    max_tokens: usize,
) -> ChatOutput {
    let mut e = Engine::from_parts(Box::new(model), tool_tokenizer().unwrap(), "fixed", None);
    let mut sess = e
        .begin_chat_with_tools(
            None,
            &msgs("t0"),
            &params(max_tokens),
            None,
            constraint,
            None,
        )
        .unwrap();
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

// ---------------------------------------------------------------------------
// JSON Schema / ToolConstraint の構築
// ---------------------------------------------------------------------------

#[test]
fn schema_content_does_not_change_masking() {
    // 空 object / プリミティブ / required 付き object / enum / 入れ子 object+array。
    // schema の中身が違っても抽出される名前は同じで、マスク結果も同一になる。
    let schemas = [
        r#"{}"#,
        r#"{"type":"string"}"#,
        r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#,
        r#"{"type":"object","properties":{"unit":{"type":"string","enum":["c","f"]}}}"#,
        r#"{"type":"object","properties":{"p":{"type":"object","properties":{"q":{"type":"array","items":{"type":"integer"}}}}}}"#,
    ];
    let mut outputs = Vec::new();
    for schema in schemas {
        let tools = format!(
            r#"[{{"type":"function","function":{{"name":"get_weather","parameters":{schema}}}}}]"#
        );
        let names = names_from_tools(&tools).unwrap();
        assert_eq!(names, vec!["get_weather".to_string()], "schema = {schema}");
        // モデルは run_tool を出したがるが、拘束名は get_weather のみ。
        let out = run(
            &block_script("run_tool"),
            tid("get_weather"),
            Some(&constraint(&["get_weather"])),
        );
        assert!(
            out.text.contains("<function=get_weather>"),
            "schema={schema} text={}",
            out.text
        );
        assert!(
            !out.text.contains("run_tool"),
            "schema={schema} text={}",
            out.text
        );
        outputs.push(out.text);
    }
    assert!(
        outputs.windows(2).all(|w| w[0] == w[1]),
        "schema で出力が変わった"
    );
}

#[test]
fn malformed_tools_json_is_rejected_cleanly() {
    // JSON として壊れている / tools が配列でない / parameters が object でない /
    // name 欠落・空 — すべて Err (panic しない)。呼び出し側は Err を
    // 「拘束なし」に落とすので、その場合の生成は無マスクと同一になる。
    let bad = [
        r#"{"tools": [}"#,
        r#"[{"type":"function","function":{"name":"x","parameters":{"type":"object"}}}"#, // 途中で切れ
        r#"{"type":"function","function":{"name":"x"}}"#, // 配列でない
        r#"[{"type":"function","function":{"name":"x","parameters":5}}]"#,
        r#"[{"type":"function","function":{"parameters":{"type":"object"}}}]"#,
        r#"[{"type":"function","function":{"name":"  "}}]"#,
        r#"[{"type":"computer","function":{"name":"x"}}]"#,
        r#"[5]"#,
    ];
    for raw in bad {
        assert!(names_from_tools(raw).is_err(), "受理されてしまった: {raw}");
    }
    // 妥当な最小形は通る (parameters 省略可)。
    assert_eq!(
        names_from_tools(r#"[{"type":"function","function":{"name":"x"}}]"#).unwrap(),
        vec!["x".to_string()]
    );

    // 拘束なし相当 (空 names) は無マスクと同じ出力になる。
    let plain = run(&block_script("run_tool"), tid("city"), None);
    for c in [constraint(&[]), constraint(&[""]), constraint(&["a>b"])] {
        let out = run(&block_script("run_tool"), tid("city"), Some(&c));
        assert_eq!(out, plain, "拘束が無効化されていない: {:?}", c.names);
        assert!(
            out.text.contains("<function=run_tool>"),
            "text={}",
            out.text
        );
    }
}

#[test]
fn schema_does_not_constrain_arguments_body() {
    // schema が integer を要求していても、engine の拘束は名前だけで arguments は自由。
    // (JSON 適合はサーバーのプロンプト指示側の責務 — toolmask.rs 冒頭の注記)
    let tools = r#"[{"type":"function","function":{"name":"get_weather","parameters":
        {"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]"#;
    let names = names_from_tools(tools).unwrap();
    let out = run(
        &block_script("run_tool"),
        tid("city"),
        Some(&ToolConstraint { names }),
    );
    assert!(
        out.text.contains("<function=get_weather>"),
        "text={}",
        out.text
    );
    assert!(
        out.text.contains("city"),
        "arguments が拘束された: {}",
        out.text
    );
    assert!(
        out.text.contains("Tokyo"),
        "arguments が拘束された: {}",
        out.text
    );
}

// ---------------------------------------------------------------------------
// マスク不変条件 (logprobs = マスク適用後の logits から観測)
// ---------------------------------------------------------------------------

#[test]
fn watch_state_masks_only_eos() {
    let script = block_script("get_weather");
    let out = run_full(
        &script,
        tid("city"),
        Some(&constraint(&["get_weather"])),
        true,
        64,
    );
    let lp = &out.logprobs[0];
    let finite = finite_ids(lp);
    // Watch では EOS だけが -inf、他は全て有限。
    assert!(!finite.contains(&EOS), "EOS が許容された");
    assert_eq!(finite.len(), (VOCAB - 1) as usize, "finite={finite:?}");
    for id in 0..VOCAB {
        if id != EOS {
            assert!(finite.contains(&id), "id {id} が -inf になった");
        }
    }
    assert!(logprob_of(lp, EOS) == f32::NEG_INFINITY);
    assert!(logprob_of(lp, tid("t0")).is_finite());
}

#[test]
fn head_state_masks_all_but_newline() {
    let script = block_script("get_weather");
    let out = run_full(
        &script,
        tid("city"),
        Some(&constraint(&["get_weather"])),
        true,
        64,
    );
    // logprobs[0] = "Checking." (Watch), [1] = "<tool_call>" (Watch),
    // [2] = 次の 1 トークン (Head に入った直後 = "\n" だけ許容)
    assert_eq!(out.logprobs[1].token, OPEN);
    assert_eq!(out.logprobs[2].token, NEWLINE);
    assert_eq!(
        finite_ids(&out.logprobs[2]),
        vec![NEWLINE],
        "Head の許容集合が違う"
    );
    assert!(logprob_of(&out.logprobs[2], tid("t0")) == f32::NEG_INFINITY);
}

#[test]
fn name_state_masks_non_candidates_then_gt_only() {
    let script = block_script("get_weather");
    let out = run_full(
        &script,
        tid("city"),
        Some(&constraint(&["get_weather", "run_tool"])),
        true,
        64,
    );
    // 生成列 = [0]"Checking." [1]"<tool_call>" [2]"\n" [3]"<function=" で
    // Name 状態に入り、[4] が名前の先頭トークン。
    assert_eq!(out.logprobs[3].token, HEAD);
    assert_eq!(out.logprobs[4].token, GET_WEATHER);
    assert_eq!(finite_ids(&out.logprobs[4]), vec![GET_WEATHER, RUN_TOOL]);
    assert!(
        logprob_of(&out.logprobs[4], GT) == f32::NEG_INFINITY,
        "空名前の > が許容された"
    );
    // [5] = 名前確定後 = ">" のみ
    assert_eq!(out.logprobs[5].token, GT);
    assert_eq!(finite_ids(&out.logprobs[5]), vec![GT]);
}

#[test]
fn masking_is_a_constant_shift_for_allowed_tokens() {
    // マスクは許容外を -inf にするだけ。許容トークンの log-softmax 値は
    // 「定数 (log Z の差) だけシフト」で、順序と相対値は保存される。
    let script = block_script("get_weather");
    let plain = run_full(&script, tid("city"), None, true, 64);
    let masked = run_full(
        &script,
        tid("city"),
        Some(&constraint(&["get_weather"])),
        true,
        64,
    );
    assert_eq!(
        plain.logprobs[0].token, masked.logprobs[0].token,
        "選択トークンが変わった"
    );

    let mut shifts = Vec::new();
    for id in 0..VOCAB {
        if id == EOS {
            continue;
        }
        let a = logprob_of(&plain.logprobs[0], id);
        let b = logprob_of(&masked.logprobs[0], id);
        assert!(
            a.is_finite() && b.is_finite(),
            "id {id} が非有限 (a={a}, b={b})"
        );
        shifts.push(a - b);
    }
    let first = shifts[0];
    for s in &shifts {
        assert!(
            (s - first).abs() < 1e-4,
            "シフトが一定でない: {first} vs {s}"
        );
    }
    // 順序も保存 (マスク後の top から EOS を除いた列 = 無マスクの top の有限列)。
    let masked_order: Vec<u32> = masked.logprobs[0]
        .top
        .iter()
        .map(|t| t.token)
        .filter(|&id| id != EOS)
        .collect();
    let plain_order: Vec<u32> = plain.logprobs[0]
        .top
        .iter()
        .map(|t| t.token)
        .filter(|&id| id != EOS)
        .collect();
    assert_eq!(masked_order, plain_order, "許容トークンの順序が変わった");
}

#[test]
fn constrained_tokens_are_always_in_vocab() {
    // 拘束中に生成されるトークンは必ず語彙内 (piece を持つ)。
    // ScriptModel の logits 長は 48 で語彙 (33) より大きいが、許容集合は
    // 0..vocab_size からしか作られないため、範囲外 id は -inf で選ばれない。
    let out = run_full(
        &block_script("run_tool"),
        tid("get_weather"),
        Some(&constraint(&["get_weather"])),
        true,
        64,
    );
    assert!(!out.logprobs.is_empty());
    for lp in &out.logprobs {
        assert!(lp.token < VOCAB, "語彙外トークン {} が生成された", lp.token);
        assert!(!lp.bytes.is_empty(), "token {} の bytes が空", lp.token);
    }
    // 無拘束だと ScriptModel は script の範囲しか出さないが、拘束で 48 側の
    // 余り id が選ばれていないことを上の assert で確認済み。
    assert_eq!(out.stop_reason, StopReason::EndTurn);
}

// ---------------------------------------------------------------------------
// 状態遷移・決定論・リセット
// ---------------------------------------------------------------------------

#[test]
fn state_progresses_watch_head_name_body_done() {
    let out = run(
        &block_script("get_weather"),
        tid("city"),
        Some(&constraint(&["get_weather"])),
    );
    assert!(out.text.contains("<tool_call>"), "text={}", out.text);
    assert!(
        out.text.contains("<function=get_weather>"),
        "text={}",
        out.text
    );
    assert!(out.text.contains("</tool_call>"), "text={}", out.text);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
}

#[test]
fn identical_sequences_are_deterministic() {
    let script = block_script("run_tool");
    let c = constraint(&["get_weather"]);
    let a = run_full(&script, tid("get_weather"), Some(&c), true, 64);
    let b = run_full(&script, tid("get_weather"), Some(&c), true, 64);
    assert_eq!(a.text, b.text);
    assert_eq!(a.stop_reason, b.stop_reason);
    assert_eq!(a.output_tokens, b.output_tokens);
    assert_eq!(a.logprobs.len(), b.logprobs.len());
    for (x, y) in a.logprobs.iter().zip(b.logprobs.iter()) {
        assert_eq!(x.token, y.token);
        assert_eq!(
            x.logprob.to_bits(),
            y.logprob.to_bits(),
            "logprob がビット一致しない"
        );
    }

    // seed 固定 + temperature > 0 でも同一 (拘束の状態機械が RNG に依存しない)。
    let mut e = tool_script_engine("m", Some(1234), script.clone(), tid("get_weather")).unwrap();
    let p = GenParams {
        max_tokens: 6,
        temperature: Some(0.8),
        seed: Some(1234),
        ..Default::default()
    };
    let mut sess = e
        .begin_chat_with_tools(None, &msgs("t0"), &p, None, Some(&c), None)
        .unwrap();
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    let s1 = sess.into_output();
    let mut e = tool_script_engine("m", Some(1234), script, tid("get_weather")).unwrap();
    let mut sess = e
        .begin_chat_with_tools(None, &msgs("t0"), &p, None, Some(&c), None)
        .unwrap();
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    let s2 = sess.into_output();
    assert_eq!(s1, s2);
}

#[test]
fn mask_state_resets_between_sessions() {
    // 1 セッション目で Done まで進んでも、2 セッション目は Watch から始まる。
    //
    // ScriptModel はスクリプト末尾 (ここでは "eos") を出し続けるので、2 セッション目は
    // 「毎ステップ EOS がピーク」になる。状態が Done のまま漏れていれば EOS が
    // そのまま選ばれて即終了するが、Watch から始まれば EOS は -inf で
    // fallback ("city") が選ばれる — この差でリセットを観測する。
    let c = constraint(&["get_weather"]);
    let script = block_script("get_weather");
    let mut e = tool_script_engine("m", None, script, tid("city")).unwrap();

    let mut sess = e
        .begin_chat_with_tools(None, &msgs("t0"), &params(64), None, Some(&c), None)
        .unwrap();
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    let first = sess.into_output();
    assert!(
        first.text.contains("<function=get_weather>"),
        "text={}",
        first.text
    );
    assert_eq!(first.stop_reason, StopReason::EndTurn);

    let mut sess = e
        .begin_chat_with_tools(None, &msgs("t0"), &params(4), None, Some(&c), None)
        .unwrap();
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_| {}).unwrap() {}
    e.release_session(&mut sess);
    let second = sess.into_output();
    assert_eq!(
        second.stop_reason,
        StopReason::MaxTokens,
        "EOS が拘束で止まらなかった"
    );
    assert_eq!(second.output_tokens, 4);
    assert_eq!(
        second.text, "citycitycitycity",
        "2 セッション目が無マスクになっている"
    );
}

#[test]
fn multibyte_name_split_across_tokens() {
    // 名前 "天気" を 1 文字 = 複数バイトずつのトークン (天 / 気) で構築する。
    let script: Vec<u32> = [
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        "天",
        "気",
        ">",
        "Tokyo",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect();
    let c = constraint(&["天気"]);
    let out = run_full(&script, tid("city"), Some(&c), true, 64);
    assert!(out.text.contains("<function=天気>"), "text={}", out.text);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    // 生成列 = [0]"Checking." [1]"<tool_call>" [2]"\n" [3]"<function=" [4]"天"
    // [5]"気" [6]">" — Name 状態の [4] では "天" のバイト列だけが許容され、
    // bytes は UTF-8 のまま。
    assert_eq!(out.logprobs[3].token, HEAD);
    let lp = &out.logprobs[4];
    assert_eq!(lp.token, tid("天"));
    // "天" 単体と "天気" 全体はどちらも名前 "天気" の接頭辞なので許容される。
    assert_eq!(finite_ids(lp), vec![tid("天"), tid("天気")]);
    assert_eq!(lp.bytes, "天".as_bytes().to_vec());
    // "天" 確定後は "気" のみ、2 文字目の後は ">" のみ。
    assert_eq!(finite_ids(&out.logprobs[5]), vec![tid("気")]);
    assert_eq!(finite_ids(&out.logprobs[6]), vec![GT]);
}

// ---------------------------------------------------------------------------
// 語彙境界 / 全マスク
// ---------------------------------------------------------------------------

#[test]
fn vocab_zero_and_one_do_not_panic() {
    // logits 長 0: argmax は 0 を返し、マスクは空スライスへの no-op。
    let out = run_fixed(
        FixedLogits {
            vocab: 0,
            eos: vec![EOS],
            peak: 0,
        },
        Some(&constraint(&["get_weather"])),
        4,
    );
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, 4);
    assert_eq!(out.text, "t0t0t0t0");

    // logits 長 1: id 0 は Watch で許容されるのでマスクされない。
    let out = run_fixed(
        FixedLogits {
            vocab: 1,
            eos: vec![EOS],
            peak: 0,
        },
        Some(&constraint(&["get_weather"])),
        3,
    );
    assert_eq!(out.output_tokens, 3);
    assert_eq!(out.text, "t0t0t0");
    assert!(!out.text.contains("NaN") && !out.text.contains("inf"));
}

#[test]
fn all_masked_state_relaxes_without_panic_or_nan() {
    // logits 長 19 だと Name 状態 (許容 = get_weather / run_tool = id 24/25) で
    // 全トークンが -inf になる。engine は「許容集合は非空だが logits 長が足りない」
    // 場合に全 -inf を作るが、greedy は先頭添字を返し、feed の死路検出で
    // 状態が Done に落ちて拘束が解除される (panic / NaN なし)。
    let out = run_fixed(
        FixedLogits {
            vocab: 19,
            eos: vec![EOS],
            peak: 0,
        },
        Some(&constraint(&["get_weather"])),
        5,
    );
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, 5);
    // "<tool_call>" (22) は語彙外なので出ず、0 が選ばれ続ける。
    assert_eq!(out.text, "t0t0t0t0t0");
}

#[test]
fn out_of_range_eos_ids_do_not_panic() {
    // eos_ids が logits 長を超えていても compute_allowed は範囲外を単に無視する。
    let out = run_fixed(
        FixedLogits {
            vocab: 4,
            eos: vec![999],
            peak: 0,
        },
        Some(&constraint(&["get_weather"])),
        3,
    );
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, 3);
    assert_eq!(out.text, "t0t0t0");
}
