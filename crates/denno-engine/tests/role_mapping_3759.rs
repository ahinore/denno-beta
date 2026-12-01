//! Task 3759: API スタイル間でメッセージ role の写像が一致することの固定。
//!
//! 5 つの API スタイルのうち role を表現できる 4 経路
//! (`/v1/chat/completions` = openai / `/v1/messages` = anthropic /
//! `/api/chat` = ollama / `/api/generate` = ollama_generate) について、
//! リクエスト本文を **ハンドラと同じ純関数** (`denno_server::role_probe`) で
//! (system, messages) へ写し、engine の chat template (`qwen_style_tokenizer`)
//! で描画したプロンプト文字列を比較する。
//!
//! - 同じ会話を表現できる経路は、描画プロンプトがバイト単位で一致すること
//! - 表現できない形は 4xx (400) で、フィールド名を含むメッセージを返すこと
//!   (panic もメッセージの無言破棄もしない)
//! - 意図的に異なる形 (Anthropic の system ブロック連結など) は、その差分を
//!   明示的に assert して理由をコメントに残す
//!
//! CPU のみ・モデルファイル不要 (テスト用トークナイザの chat template を使う)。

use denno_engine::testutil::qwen_style_tokenizer;
use denno_engine::tokenizer::DennoTokenizer;
use denno_server::role_probe;
use serde_json::{json, Value};

/// 既定経路と同じ後処理 (brief_system) を通したうえで、既定の
/// `enable_thinking=false` で描画する。brief の前置きは全経路共通なので
/// 経路間比較には影響しないが、実際にモデルへ渡る文字列に合わせる。
fn render(tok: &DennoTokenizer, p: &role_probe::Parsed) -> String {
    let system = denno_server::brief_system(p.system.clone());
    tok.apply_chat_template(system.as_deref(), &p.messages, None, Some(false))
        .expect("chat template の描画に失敗")
}

fn parse_ok(style: &str, body: Value) -> role_probe::Parsed {
    role_probe::parse(style, &body).unwrap_or_else(|e| {
        panic!(
            "{style}: 想定外の 4xx status={} msg={}",
            e.status, e.message
        )
    })
}

fn parse_err(style: &str, body: Value) -> role_probe::ProbeError {
    match role_probe::parse(style, &body) {
        Ok(_) => panic!("{style}: 4xx になるはずが受理された"),
        Err(e) => e,
    }
}

fn assert_4xx_field(e: &role_probe::ProbeError, field: &str) {
    assert!(
        (400..500).contains(&e.status),
        "4xx でない: status={} msg={}",
        e.status,
        e.message
    );
    assert!(
        e.message.contains(field),
        "メッセージにフィールド名 {field:?} が無い: {}",
        e.message
    );
}

// ---------------------------------------------------------------------------
// 会話ケース (各スタイルが表現できる範囲で同じ会話を組む)
// ---------------------------------------------------------------------------

/// system + user。4 経路すべてが表現できる。
#[test]
fn system_plus_user_renders_identically_in_all_four_styles() {
    let tok = qwen_style_tokenizer().unwrap();

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"}
        ]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "system": "S", "messages": [
            {"role": "user", "content": "U"}
        ]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"}
        ]}),
    );
    let generate = parse_ok(
        "ollama_generate",
        json!({"model": "m", "system": "S", "prompt": "U"}),
    );

    let base = render(&tok, &openai);
    assert_eq!(base, render(&tok, &anthropic), "openai vs anthropic");
    assert_eq!(base, render(&tok, &ollama), "openai vs ollama");
    assert_eq!(base, render(&tok, &generate), "openai vs ollama_generate");
    // 期待する形: system と user が順に並び、assistant の生成プロンプトで終わる。
    assert!(base.contains("S<|im_end|>"));
    assert!(base.contains("<|im_start|>user\nU<|im_end|>"));
    assert!(base.contains("<|im_start|>assistant"));
}

/// 複数ターン (user / assistant / user)。
#[test]
fn several_turns_render_identically() {
    let tok = qwen_style_tokenizer().unwrap();

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"}
        ]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"}
        ]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"}
        ]}),
    );

    let base = render(&tok, &openai);
    assert_eq!(base, render(&tok, &anthropic));
    assert_eq!(base, render(&tok, &ollama));
    assert!(base.contains("<|im_start|>assistant\na1<|im_end|>"));
}

/// 空 content (空文字列) は全経路で同じ「空の user 発話」になる。
#[test]
fn empty_string_content_renders_identically() {
    let tok = qwen_style_tokenizer().unwrap();

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [{"role": "user", "content": ""}]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "messages": [{"role": "user", "content": ""}]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [{"role": "user", "content": ""}]}),
    );

    let base = render(&tok, &openai);
    assert_eq!(base, render(&tok, &anthropic));
    assert_eq!(base, render(&tok, &ollama));
    assert!(base.contains("<|im_start|>user\n<|im_end|>"));
}

/// 空 content 配列: OpenAI / Ollama は空文字として受理するが、Anthropic は
/// 仕様どおり 400 (`messages[].content`) にする。これは意図的な差。
#[test]
fn empty_content_array_is_accepted_by_two_styles_and_400_on_anthropic() {
    let tok = qwen_style_tokenizer().unwrap();

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [{"role": "user", "content": []}]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [{"role": "user", "content": []}]}),
    );
    assert_eq!(render(&tok, &openai), render(&tok, &ollama));

    let e = parse_err(
        "anthropic",
        json!({"model": "m", "messages": [{"role": "user", "content": []}]}),
    );
    assert_4xx_field(&e, "content");
}

/// content をテキスト part の配列で渡しても、3 経路で同じ本文に連結される。
#[test]
fn text_part_list_renders_identically() {
    let tok = qwen_style_tokenizer().unwrap();

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": ", world"}
        ]}]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": ", world"}
        ]}]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": ", world"}
        ]}]}),
    );

    let base = render(&tok, &openai);
    assert_eq!(base, render(&tok, &anthropic));
    assert_eq!(base, render(&tok, &ollama));
    assert!(base.contains("<|im_start|>user\nHello, world<|im_end|>"));
}

/// assistant が最後 (prefill) でも 3 経路で同じ描画になる。
#[test]
fn assistant_last_prefill_renders_identically() {
    let tok = qwen_style_tokenizer().unwrap();

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "pre"}
        ]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "pre"}
        ]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "pre"}
        ]}),
    );

    let base = render(&tok, &openai);
    assert_eq!(base, render(&tok, &anthropic));
    assert_eq!(base, render(&tok, &ollama));
    assert!(base.contains("<|im_start|>assistant\npre<|im_end|>"));
}

/// tool call (assistant) + tool result (user) は OpenAI と Anthropic で
/// 同一の `<tool_call>` / `<tool_response>` テキストになる。
/// Ollama の `/api/chat` は履歴の tool ロール非対応なので 400 (意図的な差)。
#[test]
fn tool_call_and_result_match_openai_and_anthropic() {
    let tok = qwen_style_tokenizer().unwrap();

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "42"}
        ]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"}
            ]}
        ]}),
    );

    let base = render(&tok, &openai);
    assert_eq!(base, render(&tok, &anthropic), "openai vs anthropic (tool)");
    assert!(base.contains(
        "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
    ));
    assert!(base.contains("<tool_response>\n42\n</tool_response>"));

    let e = parse_err(
        "ollama",
        json!({"model": "m", "messages": [
            {"role": "user", "content": "q"},
            {"role": "tool", "content": "42"}
        ]}),
    );
    assert_4xx_field(&e, "role");
    assert!(
        e.message.contains("tool"),
        "tool 非対応を明示していない: {}",
        e.message
    );
}

/// 未知ロールは全経路で 400 + `role` フィールド名。panic しない。
#[test]
fn unknown_role_is_400_naming_the_field_in_every_style() {
    for style in ["openai", "anthropic", "ollama"] {
        let e = parse_err(
            style,
            json!({"model": "m", "messages": [{"role": "wizard", "content": "x"}]}),
        );
        assert_4xx_field(&e, "role");
    }
}

/// system だけの会話は 4 経路すべてが 4xx で拒否する (生成に進まない)。
#[test]
fn system_only_is_4xx_everywhere() {
    let e = parse_err(
        "openai",
        json!({"model": "m", "messages": [{"role": "system", "content": "s"}]}),
    );
    assert_4xx_field(&e, "messages");

    let e = parse_err(
        "ollama",
        json!({"model": "m", "messages": [{"role": "system", "content": "s"}]}),
    );
    assert_4xx_field(&e, "messages");

    let e = parse_err("anthropic", json!({"model": "m", "messages": []}));
    assert_4xx_field(&e, "messages");

    let e = parse_err("ollama_generate", json!({"model": "m", "prompt": ""}));
    assert_4xx_field(&e, "prompt");
}

/// 複数の system メッセージ: OpenAI / Ollama は改行で連結し、空の system は
/// 落とす (task 3759 で Ollama を OpenAI に揃えた)。
#[test]
fn multiple_system_messages_join_with_newline_and_drop_empty() {
    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [
            {"role": "system", "content": "s1"},
            {"role": "system", "content": ""},
            {"role": "system", "content": "s2"},
            {"role": "user", "content": "u"}
        ]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [
            {"role": "system", "content": "s1"},
            {"role": "system", "content": ""},
            {"role": "system", "content": "s2"},
            {"role": "user", "content": "u"}
        ]}),
    );
    assert_eq!(openai.system.as_deref(), Some("s1\ns2"));
    assert_eq!(
        ollama.system.as_deref(),
        Some("s1\ns2"),
        "空 system の扱いが OpenAI と違う"
    );
}

/// 2 つの system ブロック (Anthropic のトップレベル system 配列) は区切り無しで
/// 連結される。これは「1 メッセージの複数ブロック」という Anthropic の意味論で、
/// 複数の system *メッセージ* を改行連結する OpenAI/Ollama とは形が違う。
/// 意図的な差として差分を固定する。
#[test]
fn two_system_blocks_on_anthropic_concatenate_without_separator() {
    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [
            {"role": "system", "content": "s1"},
            {"role": "system", "content": "s2"},
            {"role": "user", "content": "u"}
        ]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "system": [
            {"type": "text", "text": "s1"},
            {"type": "text", "text": "s2"}
        ], "messages": [{"role": "user", "content": "u"}]}),
    );
    assert_eq!(openai.system.as_deref(), Some("s1\ns2"));
    assert_eq!(
        anthropic.system.as_deref(),
        Some("s1s2"),
        "Anthropic はブロック連結 (区切り無し)"
    );
}

/// 非常に長い system プロンプトでも 3 経路で同一に描画され、panic しない。
#[test]
fn very_long_system_prompt_renders_identically() {
    let tok = qwen_style_tokenizer().unwrap();
    let long = "x".repeat(100_000);

    let openai = parse_ok(
        "openai",
        json!({"model": "m", "messages": [
            {"role": "system", "content": long},
            {"role": "user", "content": "u"}
        ]}),
    );
    let anthropic = parse_ok(
        "anthropic",
        json!({"model": "m", "system": long, "messages": [{"role": "user", "content": "u"}]}),
    );
    let ollama = parse_ok(
        "ollama",
        json!({"model": "m", "messages": [
            {"role": "system", "content": long},
            {"role": "user", "content": "u"}
        ]}),
    );

    let base = render(&tok, &openai);
    assert_eq!(base, render(&tok, &anthropic));
    assert_eq!(base, render(&tok, &ollama));
    assert!(base.len() > 100_000);
}
