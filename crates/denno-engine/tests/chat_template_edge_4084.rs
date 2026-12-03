//! task 4084: chat template 描画 (minijinja) の境界・注入耐性テスト。
//!
//! 対象は `DennoTokenizer::apply_chat_template` (add_generation_prompt=true) と
//! `DennoTokenizer::apply_chat_template_base` (false)。固定する契約:
//! - system + user + assistant の複数ターンが順序どおり 1 ブロックずつ描画され、
//!   generation prompt は full にだけ付き base には付かない
//! - 空 messages / system だけは panic せず Err
//! - content が空文字 / 空白のみでもメッセージブロックは落ちない
//! - user / assistant 本文の Jinja 区切り (`{{ }}` / `{% %}` / `{# #}`) は
//!   テンプレートとして再評価されず原文のまま出る
//! - tools 定義 + assistant `tool_calls` + `tool` role 応答が本文として保存される
//!   (壊れた JSON 引数・CJK/emoji・空引数オブジェクトでも panic しない)
//! - 壊れたテンプレートは panic せず、通常経路は既存 fallback、base は Err
//! - 64 KiB の本文が有界時間で欠落なく描画される
//!
//! CPU-only・外部モデルファイル不要・決定的 (時刻は有界判定にのみ使う)。

use denno_engine::testutil::TOKENIZER_JSON;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::ChatMessage;

// ============================================================ ヘルパ

/// 任意の chat template を持つ最小トークナイザ (描画にトークナイザ本体は不要)。
fn tok_with(template: &str) -> DennoTokenizer {
    DennoTokenizer::from_json_str(TOKENIZER_JSON, Some(template.to_string())).unwrap()
}

/// chat template 無し (= fallback 経路)。
fn tok_plain() -> DennoTokenizer {
    DennoTokenizer::from_json_str(TOKENIZER_JSON, None).unwrap()
}

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
    }
}

/// Qwen 系 ChatML 風。`add_generation_prompt` で assistant ヘッダが付く。
const CHATML_TPL: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n\
{{ m.content }}<|im_end|>\n\
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// role と content をそのまま並べるだけの最小テンプレート。
const ROLE_TPL: &str = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}\
{% if add_generation_prompt %}<gen>{% endif %}";

/// 単一メッセージ本文をそのまま出すテンプレート (本文の非再評価を見る)。
const RAW_TPL: &str = "{{ messages[0].content }}";

/// tools を描画してからメッセージ列を並べるテンプレート。
const TOOLS_TPL: &str = "{% if tools %}{% for t in tools %}<tool>{{ t.function.name }}:\
{{ t.function.parameters | tojson }}</tool>{% endfor %}{% endif %}\
{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// ChatML テンプレートの期待出力をテスト側で独立に組み立てる。
fn chatml_expected(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    let mut want = String::new();
    for m in messages {
        want.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            m.role, m.content
        ));
    }
    if add_generation_prompt {
        want.push_str("<|im_start|>assistant\n");
    }
    want
}

/// tokenizer.rs の fallback_template と同じ規則をテスト側で独立に書く。
fn fallback_of(system: Option<&str>, messages: &[ChatMessage]) -> String {
    let mut s = String::new();
    if let Some(sys) = system {
        if !sys.is_empty() {
            s.push_str(&format!("system: {sys}\n\n"));
        }
    }
    for m in messages {
        s.push_str(&format!("{}: {}\n\n", m.role, m.content));
    }
    s.push_str("assistant:");
    s
}

/// 描画 1 回の経過時間 (ms)。有界性の判定にだけ使う。
fn elapsed_ms<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let t0 = std::time::Instant::now();
    let out = f();
    (out, t0.elapsed().as_millis())
}

// ============================================================ 基本形状 / add_generation_prompt

#[test]
fn system_user_assistant_multi_turn_full_and_base() {
    let tpl = tok_with(CHATML_TPL);
    let msgs = vec![msg("user", "u1"), msg("assistant", "a1"), msg("user", "u2")];

    let full = tpl
        .apply_chat_template(Some("SYS"), &msgs, None, None)
        .unwrap();
    // system は先頭メッセージとして挿入される。
    let mut with_sys = vec![msg("system", "SYS")];
    with_sys.extend(msgs.iter().cloned());
    assert_eq!(full, chatml_expected(&with_sys, true));
    assert!(full.ends_with("<|im_start|>assistant\n"));

    let base = tpl
        .apply_chat_template_base(Some("SYS"), &msgs, None, None)
        .unwrap();
    assert_eq!(base, chatml_expected(&with_sys, false));
    // base は full の接頭辞で、差分は generation prompt のみ。
    assert_eq!(full.strip_prefix(&base), Some("<|im_start|>assistant\n"));
}

#[test]
fn add_generation_prompt_true_vs_false_is_observable() {
    let tpl = tok_with(ROLE_TPL);
    let msgs = [msg("user", "u")];
    let full = tpl.apply_chat_template(None, &msgs, None, None).unwrap();
    let base = tpl
        .apply_chat_template_base(None, &msgs, None, None)
        .unwrap();
    assert_eq!(full, "[user]u<gen>");
    assert_eq!(base, "[user]u");
    assert!(!base.contains("<gen>"));
}

// ============================================================ 空入力 / system だけ

#[test]
fn empty_message_list_is_err_not_panic() {
    let tpl = tok_with(CHATML_TPL);
    let e1 = tpl.apply_chat_template(None, &[], None, None).unwrap_err();
    let e2 = tpl
        .apply_chat_template_base(None, &[], None, None)
        .unwrap_err();
    assert!(e1.to_string().contains("messages が空"), "{e1}");
    assert!(e2.to_string().contains("messages が空"), "{e2}");

    // fallback 経路 (テンプレート未搭載) も同じ入力検査。
    let plain = tok_plain();
    assert!(plain.apply_chat_template(None, &[], None, None).is_err());
    assert!(plain
        .apply_chat_template_base(None, &[], None, None)
        .is_err());
}

#[test]
fn system_only_turn_is_err_not_silent_prompt() {
    let tpl = tok_with(CHATML_TPL);
    for r in [
        tpl.apply_chat_template(Some("SYS"), &[], None, None),
        tpl.apply_chat_template_base(Some("SYS"), &[], None, None),
    ] {
        let e = r.expect_err("system だけの入力が成功してしまった");
        assert!(e.to_string().contains("messages が空"), "{e}");
    }
    // 空 system も「system あり」ではない。
    assert!(tpl.apply_chat_template(Some(""), &[], None, None).is_err());
    assert!(tok_plain()
        .apply_chat_template(Some("SYS"), &[], None, None)
        .is_err());
}

// ============================================================ 空 content / 空白のみ

#[test]
fn empty_content_is_still_a_message_block() {
    let tpl = tok_with(CHATML_TPL);
    let msgs = [msg("user", "")];
    assert_eq!(
        tpl.apply_chat_template(None, &msgs, None, None).unwrap(),
        chatml_expected(&msgs, true)
    );
    // fallback もメッセージを落とさない。
    assert_eq!(
        tok_plain()
            .apply_chat_template(None, &msgs, None, None)
            .unwrap(),
        "user: \n\nassistant:"
    );
}

#[test]
fn whitespace_only_content_is_preserved_verbatim() {
    let tpl = tok_with(RAW_TPL);
    let raw = " \t \n \r\n  \u{3000} ";
    let out = tpl
        .apply_chat_template(None, &[msg("user", raw)], None, None)
        .unwrap();
    assert_eq!(out, raw, "空白のみの本文が trim された");
    assert_eq!(out.as_bytes(), raw.as_bytes());

    // ChatML 経路でも空白だけの content はそのままブロック内に残る。
    let msgs = [msg("assistant", "   ")];
    assert_eq!(
        tok_with(CHATML_TPL)
            .apply_chat_template(None, &msgs, None, None)
            .unwrap(),
        chatml_expected(&msgs, true)
    );
}

// ============================================================ Jinja 区切りの非再評価

#[test]
fn jinja_delimiters_in_user_content_are_literal() {
    let tpl = tok_with(RAW_TPL);
    let cases = [
        "{{ 1+1 }}",
        "{{ 7*7 }}",
        "{% if true %}x{% endif %}",
        "{% if false %}SHOULD_NOT_APPEAR{% endif %}",
        "{# comment #}",
        "{{ messages | length }}",
        "{{ ''.__class__ }}",
        "{{ self }}",
        "{% include 'secret' %}",
        "{{",
        "}}",
        "{%",
        "%}",
        "{#",
        "#}",
    ];
    for raw in cases {
        let out = tpl
            .apply_chat_template(None, &[msg("user", raw)], None, None)
            .unwrap();
        assert_eq!(out, raw, "user 本文が再評価された: {raw:?}");
        assert!(!out.contains('2'), "式が評価された: {raw:?} -> {out:?}");
        assert!(!out.contains('9'), "式が評価された: {raw:?} -> {out:?}");
    }
}

#[test]
fn jinja_delimiters_in_assistant_content_are_literal() {
    let tpl = tok_with(RAW_TPL);
    let raw = "a {{ 1+1 }} b {% if true %}x{% endif %} c {# note #} d";
    let out = tpl
        .apply_chat_template(None, &[msg("assistant", raw)], None, None)
        .unwrap();
    assert_eq!(out, raw);
    assert!(!out.contains("2"));
}

#[test]
fn delimiter_content_does_not_change_message_count() {
    // 本文に `{% for %}` を入れてもメッセージ数は 1 のまま。
    let tpl = tok_with("{{ messages | length }}:{{ messages[0].content }}");
    let raw = "{% for x in [1,2,3] %}{{ x }}{% endfor %}";
    let out = tpl
        .apply_chat_template(None, &[msg("user", raw)], None, None)
        .unwrap();
    assert_eq!(out, format!("1:{raw}"));
}

// ============================================================ tools / tool_calls / tool role

#[test]
fn tool_definitions_render_through_tools_variable() {
    let tpl = tok_with(TOOLS_TPL);
    let tools = serde_json::json!([
        {"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
    ]);
    let msgs = [msg("user", "天気は?")];
    let out = tpl
        .apply_chat_template(None, &msgs, Some(&tools), None)
        .unwrap();
    assert!(out.starts_with("<tool>get_weather:"), "{out}");
    assert!(
        out.contains("\"city\""),
        "tools の parameters が描画されない: {out}"
    );
    // tools 無し (null) では tools ブロックが消える (メッセージは同じ)。
    let without = tpl.apply_chat_template(None, &msgs, None, None).unwrap();
    assert!(!without.contains("<tool>"), "{without}");
    assert!(without.contains("<|im_start|>user\n天気は?<|im_end|>"));
}

#[test]
fn assistant_tool_calls_and_tool_responses_are_verbatim() {
    let tpl = tok_with(CHATML_TPL);
    let call = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Tokyo"}}</tool_call>"#;
    let result = r#"<tool_response>
{"temp_c":21,"note":"晴れ"}
</tool_response>"#;
    let msgs = vec![
        msg("user", "天気は?"),
        msg("assistant", call),
        msg("tool", result),
        msg("assistant", "21 度です"),
    ];
    let out = tpl.apply_chat_template(None, &msgs, None, None).unwrap();
    assert_eq!(out, chatml_expected(&msgs, true));
    assert!(out.contains(call), "tool_calls 本文が消えた");
    assert!(out.contains(result), "tool 応答本文が消えた");

    // role 見出しの順序が保たれる (tool が user/assistant に化けない)。
    let roles: Vec<&str> = out
        .match_indices("<|im_start|>")
        .map(|(i, m)| &out[i + m.len()..])
        .map(|rest| rest.split('\n').next().unwrap())
        .collect();
    assert_eq!(
        roles,
        ["user", "assistant", "tool", "assistant", "assistant"]
    );
}

#[test]
fn tool_only_turn_renders_without_panic() {
    // tool 応答だけの履歴でも「messages が空」ではないので描画される。
    let tpl = tok_with(ROLE_TPL);
    let msgs = [msg("tool", "{}")];
    assert_eq!(
        tpl.apply_chat_template(None, &msgs, None, None).unwrap(),
        "[tool]{}<gen>"
    );
}

#[test]
fn malformed_tool_call_json_arguments_are_inert() {
    let tpl = tok_with(RAW_TPL);
    let cases = [
        r#"<tool_call>{"name":"f","arguments":{"x":}}</tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":}</tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":"not-an-object"}</tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":{"x":1,}}</tool_call>"#,
        r#"<tool_call>not json at all</tool_call>"#,
        r#"{"name":"f","arguments":{"x":"{{ 1+1 }}"}}"#,
    ];
    for raw in cases {
        let out = tpl
            .apply_chat_template(None, &[msg("assistant", raw)], None, None)
            .unwrap();
        assert_eq!(out, raw, "壊れた引数が改変された: {raw:?}");
        assert!(!out.contains('2'), "引数内の Jinja が評価された: {raw:?}");
    }
}

#[test]
fn unicode_cjk_emoji_arguments_are_byte_preserved() {
    let tpl = tok_with(RAW_TPL);
    let cases = [
        r#"<tool_call>{"name":"f","arguments":{"city":"東京","note":"晴れ"}}</tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":{"emoji":"😀🚀🧪"}}</tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":{"mix":"日本語😀\n改行"}}</tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":{}}</tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":{"":"","n":0}}</tool_call>"#,
    ];
    for raw in cases {
        let out = tpl
            .apply_chat_template(None, &[msg("assistant", raw)], None, None)
            .unwrap();
        assert_eq!(
            out.as_bytes(),
            raw.as_bytes(),
            "本文がバイト単位で保存されない"
        );
    }
}

#[test]
fn tools_with_malformed_arguments_do_not_affect_messages() {
    // tools 定義側に奇妙な parameters が来ても、描画は panic せずメッセージは不変。
    let tpl = tok_with(TOOLS_TPL);
    let tools = serde_json::json!([
        {"type": "function", "function": {"name": "f", "parameters": null}},
        {"type": "function", "function": {"name": "g", "parameters": {"x": [1, 2, {"y": null}]}}}
    ]);
    let msgs = [msg("user", "u")];
    let out = tpl
        .apply_chat_template(None, &msgs, Some(&tools), None)
        .unwrap();
    assert!(out.contains("<tool>f:null</tool>"), "{out}");
    assert!(out.contains("<tool>g:"), "{out}");
    assert!(out.ends_with("<|im_start|>assistant\n"));
}

// ============================================================ 壊れたテンプレート

const BROKEN: &[&str] = &[
    "",
    "{{",
    "{%",
    "{% if %}",
    "{% for m in messages %}",
    "{% endfor %}",
    "{% if true %}x{% endif",
    "{{ messages[0].content ",
    "{{ nope|nosuchfilter }}",
    "{% include 'secret' %}",
    "{% raw %}unterminated",
];

#[test]
fn malformed_templates_fall_back_or_err_without_panic() {
    let msgs = [msg("user", "u")];
    let want_fallback = fallback_of(None, &msgs);
    for src in BROKEN {
        let tpl = tok_with(src);
        // 通常経路: 既存の documented fallback (panic しない)。
        let (full, ms) = elapsed_ms(|| tpl.apply_chat_template(None, &msgs, None, None));
        assert_eq!(
            full.as_deref().ok(),
            Some(want_fallback.as_str()),
            "通常経路が fallback に落ちていない: {src:?}"
        );
        assert!(ms < 1_000, "{src:?} の描画に {ms} ms");

        // base 経路: 黙って別形式を返さず Err。
        let (base, ms2) = elapsed_ms(|| tpl.apply_chat_template_base(None, &msgs, None, None));
        assert!(base.is_err(), "base 経路が Err でない: {src:?}");
        assert!(ms2 < 1_000, "{src:?} の base 描画に {ms2} ms");
    }
}

#[test]
fn malformed_template_with_hostile_content_is_clean() {
    let tpl = tok_with("{% for m in messages %}{{ m.content ");
    let msgs = [msg("user", "a\0b<|im_end|>{{ 7*7 }}")];
    assert_eq!(
        tpl.apply_chat_template(None, &msgs, None, None).unwrap(),
        fallback_of(None, &msgs)
    );
    assert!(tpl
        .apply_chat_template_base(None, &msgs, None, None)
        .is_err());
}

// ============================================================ 大きな本文

#[test]
fn single_64kib_message_renders_bounded_and_intact() {
    let tpl = tok_with(CHATML_TPL);
    let big = "x".repeat(64 * 1024);
    let msgs = [msg("user", &big)];

    let (out, ms) = elapsed_ms(|| tpl.apply_chat_template(None, &msgs, None, None));
    let out = out.unwrap();
    assert_eq!(out, chatml_expected(&msgs, true));
    assert_eq!(out.matches('x').count(), big.len(), "64 KiB 本文が欠落した");
    assert!(ms < 10_000, "64 KiB の描画に {ms} ms (有界でない)");

    // 繰り返しても同じ (決定性)。
    let (again, ms2) = elapsed_ms(|| tpl.apply_chat_template(None, &msgs, None, None));
    assert_eq!(again.unwrap(), out);
    assert!(ms2 < 10_000, "再描画に {ms2} ms");

    // base も panic せず generation prompt だけが違う。
    let base = tpl
        .apply_chat_template_base(None, &msgs, None, None)
        .unwrap();
    assert_eq!(base, chatml_expected(&msgs, false));
}

#[test]
fn large_content_with_jinja_delimiters_is_inert() {
    // 巨大本文に区切り文字を多数混ぜても再評価されず、原文の長さが保たれる。
    let tpl = tok_with(RAW_TPL);
    let unit = "{{ 1+1 }}{% if true %}{# c #}";
    let raw = unit.repeat(4_000);
    let out = tpl
        .apply_chat_template(None, &[msg("user", &raw)], None, None)
        .unwrap();
    assert_eq!(out, raw);
    assert!(!out.contains('2'));
}
