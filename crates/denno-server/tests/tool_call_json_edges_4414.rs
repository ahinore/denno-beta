//! Task 4414 (server 側): tool_call JSON 引数の 1 バイト刻み復元と、
//! JSON Schema の深さ・nullable/enum/anyOf 境界の監査。
//!
//! 対象は公開 API のみ:
//! - `denno_server::extract_tool_calls` (非ストリーミング抽出器。ストリーム側
//!   `StreamAssembler` はこの関数と同じ意味論を delta へ移植している)
//! - `denno_server::json_schema::JsonSchemaSpec` (response_format の検証)
//!
//! 固定する不変量:
//! - 任意のバイト位置で切った (1 バイトずつ届いた相当の) 入力を渡しても
//!   panic せず、UTF-8 として妥当なテキストを返す。閉じ tag が揃った時点で
//!   引数 JSON が完全形と同じ値に復元される。
//! - 深い入れ子 (32/64/128)、エスケープされた引用符・バックスラッシュ・
//!   `\uXXXX` / サロゲートペア、数値端 (-0, 1e-9, 2^53+1) が保存される。
//! - max_tokens 相当の切詰め (エスケープ途中・コードポイント直前) では
//!   call を作らず、入力をそのままテキストとして残す (500 / panic なし)。
//! - JSON Schema の深さ上限・非対応キーワード・nullable (type 配列) は
//!   panic せず明示エラーになる。
//!
//! GPU・ネットワーク・乱数・時刻に依存しない。

use denno_server::extract_tool_calls;
use denno_server::json_schema::{parse_response_format, JsonSchemaSpec};
use serde_json::{json, Value};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// JSON 形式の tool_call block (OpenAI/Ollama が受ける形)。
fn json_block(body: &str) -> String {
    format!("{OPEN}\n{body}\n{CLOSE}")
}

/// 完全な呼び出しを含む文字列 (前後に本文)。
fn full_text(args: &str) -> String {
    format!(
        "前置き\n{}\n後置き",
        json_block(&format!(
            "{{\"name\":\"get_weather\",\"arguments\":{args}}}"
        ))
    )
}

// ---------------------------------------------------------------------------
// 1. 任意の 1 バイト位置での切詰め (panic / UTF-8 破壊なし)
// ---------------------------------------------------------------------------

#[test]
fn every_byte_prefix_is_panic_free_and_utf8_safe() {
    let full = full_text(r#"{"city":"東京🙂","esc":"a\"b\\c","n":[-0,1e-9,9007199254740993]}"#);
    // 完全形の期待値。
    let (_, expect) = extract_tool_calls(&full);
    assert_eq!(expect.len(), 1);
    assert_eq!(expect[0].name, "get_weather");
    assert_eq!(expect[0].input["city"], json!("東京🙂"));
    assert_eq!(expect[0].input["esc"], json!("a\"b\\c"));

    let mut saw_partial_block = false;
    for cut in 0..=full.len() {
        if !full.is_char_boundary(cut) {
            continue; // &str は非境界を渡せない (実ストリームは detok 済みのため同じ)
        }
        let prefix = &full[..cut];
        let (text, calls) = extract_tool_calls(prefix);
        // 返る text は常に妥当な UTF-8 (&str) で、prefix を超えない。
        assert!(text.len() <= prefix.len());
        if prefix.contains(OPEN) && !prefix.contains(CLOSE) {
            saw_partial_block = true;
            assert!(calls.is_empty(), "cut {cut}: 未完結 block が call になった");
            assert_eq!(text, prefix.trim(), "cut {cut}: 未完結 block が欠落した");
        } else if prefix.contains(CLOSE) {
            assert_eq!(calls.len(), 1, "cut {cut}: close 後なのに call が無い");
            assert_eq!(calls[0].input, expect[0].input, "cut {cut}");
        } else {
            assert!(calls.is_empty(), "cut {cut}: 途中で call が確定した");
        }
    }
    assert!(saw_partial_block, "部分 block のケースを通っていない");
}

#[test]
fn close_tag_completion_restores_full_value_at_every_boundary() {
    // close tag を含む完全な入力は、どこで分割して「連結」しても同じ値になる。
    // 1 バイトずつ連結する過程を prefix で模擬し、close が揃った cut では
    // 必ず完全形と同じ input になることを固定する。
    let args = r#"{"a":{"b":[1,2,{"c":"🙂"}]},"s":"x\"y\\z\u0041"}"#;
    let full = full_text(args);
    let (_, expect) = extract_tool_calls(&full);
    assert_eq!(expect.len(), 1);
    let close_end = full.find(CLOSE).unwrap() + CLOSE.len();
    for cut in close_end..=full.len() {
        if !full.is_char_boundary(cut) {
            continue;
        }
        let (_, calls) = extract_tool_calls(&full[..cut]);
        assert_eq!(calls.len(), 1, "cut {cut}");
        assert_eq!(calls[0].input, expect[0].input, "cut {cut}");
    }
    assert_eq!(expect[0].input["s"], json!("x\"y\\zA"));
}

// ---------------------------------------------------------------------------
// 2. 深い入れ子 + エスケープ + サロゲート + 数値端
// ---------------------------------------------------------------------------

fn nested_args(depth: usize) -> String {
    let mut s = String::from("{\"d\":");
    s.push_str(&"[".repeat(depth));
    s.push('0');
    s.push_str(&"]".repeat(depth));
    s.push_str(",\"e\":[],\"o\":{},\"s\":\"日本語🙂\",\"sur\":\"\\ud83d\\ude42\",");
    s.push_str("\"n\":[-0,1e-9,9007199254740993],\"esc\":\"q\\\"b\\\\s\\u0041\"}");
    s
}

#[test]
fn nested_arguments_depth_32_and_64_parse_exactly() {
    for depth in [32usize, 64] {
        let args = nested_args(depth);
        let full = full_text(&args);
        let (text, calls) = extract_tool_calls(&full);
        assert_eq!(calls.len(), 1, "depth {depth}");
        assert_eq!(text, "前置き\n\n後置き", "depth {depth}");
        let input = &calls[0].input;
        assert_eq!(input["s"], json!("日本語🙂"));
        // `\ud83d\ude42` はサロゲートペア -> 🙂 に復元される。
        assert_eq!(input["sur"], json!("🙂"));
        assert_eq!(input["esc"], json!("q\"b\\sA"));
        assert_eq!(input["e"], json!([]));
        assert_eq!(input["o"], json!({}));
        assert_eq!(input["n"][0], json!(-0.0));
        assert_eq!(input["n"][1], json!(1e-9));
        assert_eq!(input["n"][2], json!(9007199254740993u64));
        // 入れ子の最深部まで値が残る。
        let mut v = &input["d"];
        for _ in 0..depth {
            v = &v[0];
        }
        assert_eq!(*v, json!(0), "depth {depth}");
    }
}

#[test]
fn nested_arguments_depth_128_is_clean_not_panic() {
    // serde_json の再帰上限 (128) に当たる深さ。panic せず、block は
    // 「パース失敗 = テキストとして残す」規約どおり本文に戻る。
    let args = nested_args(128);
    let full = full_text(&args);
    let (text, calls) = extract_tool_calls(&full);
    assert!(calls.is_empty(), "深さ 128 が call になった");
    assert_eq!(text, full.trim(), "深さ 128 で block が欠落した");
}

// ---------------------------------------------------------------------------
// 3. max_tokens 相当の切詰め (エスケープ途中 / コードポイント直前)
// ---------------------------------------------------------------------------

#[test]
fn mid_escape_and_mid_codepoint_truncation_yields_text_not_call() {
    let cases = [
        // 文字列内のエスケープ開始直後 (末尾が `\`)
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"x\\",
        // Unicode エスケープ途中
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"x\\u00",
        // サロゲートペアの片割れまで
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"\\ud83d\\",
        // 絵文字の直前で切れる (コードポイントは完成、閉じ引用符/brace が無い)
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"🙂",
        // close tag の途中
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{}}\n</tool_ca",
    ];
    for case in cases {
        let (text, calls) = extract_tool_calls(case);
        assert!(calls.is_empty(), "切詰めが call になった: {case:?}");
        assert_eq!(text, case.trim(), "切詰めテキストが化けた: {case:?}");
    }
}

#[test]
fn empty_and_null_argument_values_are_objects() {
    // arguments が空 object / null のときの扱いを固定する。
    let (_, calls) = extract_tool_calls(&format!(
        "{OPEN}\n{{\"name\":\"f\",\"arguments\":{{}}}}\n{CLOSE}"
    ));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].input, json!({}));
    // null は非オブジェクト = 形式不一致として block をテキストに残す。
    let full = format!("{OPEN}\n{{\"name\":\"f\",\"arguments\":null}}\n{CLOSE}");
    let (text, calls) = extract_tool_calls(&full);
    assert!(calls.is_empty());
    assert_eq!(text, full.trim());
}

// ---------------------------------------------------------------------------
// 4. JSON Schema の深さ / nullable / enum / anyOf 境界
// ---------------------------------------------------------------------------

fn spec(schema: Value, strict: bool) -> Result<JsonSchemaSpec, String> {
    JsonSchemaSpec::parse(&json!({
        "name": "out",
        "strict": strict,
        "schema": schema,
    }))
}

#[test]
fn schema_depth_32_64_128_are_rejected_without_panic() {
    for depth in [32usize, 64, 128] {
        let mut s = json!({"type": "string"});
        for _ in 0..depth {
            s = json!({"type": "array", "items": s});
        }
        let e = spec(s.clone(), false).unwrap_err();
        assert!(e.contains("nested too deeply"), "depth {depth}: {e}");
        // strict でも同じ経路 (panic しない)。
        let e = spec(s, true).unwrap_err();
        assert!(e.contains("nested too deeply"), "depth {depth} strict: {e}");
    }
}

#[test]
fn nullable_enum_and_anyof_are_bounded_clean_errors_or_accepts() {
    // nullable の type 配列形式は非対応 -> 明示エラー (黙って通さない)。
    let e = spec(json!({"type": ["string", "null"]}), false).unwrap_err();
    assert!(e.contains("type must be a string"), "{e}");

    // 空 enum / enum 付き string は非 strict で受理 (enum は検査対象外)。
    assert!(spec(json!({"type": "string", "enum": []}), false).is_ok());
    assert!(spec(json!({"type": "string", "enum": ["a", "b"]}), false).is_ok());

    // anyOf は非 strict で受理・strict で拒否。
    let anyof = json!({"anyOf": [{"type": "string"}, {"type": "null"}]});
    assert!(spec(anyof.clone(), false).is_ok());
    let e = spec(anyof, true).unwrap_err();
    assert!(e.contains("anyOf"), "{e}");

    // 空 object / 真偽値スキーマは受理。
    assert!(spec(json!({}), false).is_ok());
    assert!(spec(json!(true), false).is_ok());

    // response_format 経由でも同じ (nullable は 400 メッセージ)。
    let e = parse_response_format(&json!({
        "type": "json_schema",
        "json_schema": {"name": "n", "schema": {"type": ["string", "null"]}}
    }))
    .unwrap_err();
    assert!(e.contains("type must be a string"), "{e}");
}

#[test]
fn schema_enum_and_nullable_properties_do_not_panic_at_depth_limit() {
    // 深さ上限の直前 (16 段) に enum / nullable 風ノードを置いても安定。
    let mut s = json!({"type": "string", "enum": []});
    for _ in 0..16 {
        s = json!({"type": "array", "items": s});
    }
    assert!(spec(s.clone(), false).is_ok(), "16 段は受理されるべき");
    // もう 1 段で上限超過。
    let s = json!({"type": "array", "items": s});
    let e = spec(s, false).unwrap_err();
    assert!(e.contains("nested too deeply"), "{e}");
}
