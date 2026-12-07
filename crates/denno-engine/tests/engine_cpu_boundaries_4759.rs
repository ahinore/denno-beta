//! Task 4759: CPU-only 境界監査 (stop sequence / chat template / 量子化・テンソル形状)。
//!
//! 対象は `denno-engine` の CPU 経路だけで、GPU・モデルファイル・ネットワークを
//! 一切使わない (合成トークナイザ + `ScriptModel` + 純関数)。
//!
//! 固定する契約:
//! - stop sequence: 空文字列・重複/重なり・ストリームより長い停止語・
//!   マルチバイト UTF-8 のトークン分割・EOF flush 時の部分一致。
//!   停止語は本文へ漏れず、直前テキストは欠落しない。
//! - chat template: 空メッセージ列は Err、空 content / 未知・欠落 role は
//!   落ちずに描画、本文中の制御トークン文字列は special id に化けない、
//!   壊れた/空の tools でも panic しない。
//! - 量子化・テンソル形状: 0 次元 / `u64::MAX` / `usize::MAX` の桁溢れ、
//!   ブロック非整列の要素数、切り詰めバッファは `None`/`Err` で fail-closed。

use denno_engine::gguf::{GgufTensorInfo, TensorRef};
use denno_engine::kquant::{dequant_row_checked, row_bytes_checked, GgmlType};
use denno_engine::model::{exp_iq, exp_pf, moe_expert};
use denno_engine::quant::{gguf_rows_quantized_chunked, Q4Linear, QuantMode};
use denno_engine::tensor::{
    matvec_bt_i8_into_checked, matvec_rows_bt_i8_into_checked, matvec_rows_bt_q4_into_checked,
};
use denno_engine::testutil::{ScriptModel, TOKENIZER_JSON};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, Engine, GenParams, StopReason};
use serde_json::json;

// ===========================================================================
// 共通
// ===========================================================================

const EOS: u32 = 12;

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
    }
}

fn params(max_tokens: usize, stops: Vec<String>) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0), // greedy = 決定的
        stop_sequences: stops,
        ..Default::default()
    }
}

// ---------- byte-level BPE (1 バイト = 1 トークン) ----------

/// GPT-2 byte_encoder の独立実装 (全 256 バイトを 1 文字へ写す)。
fn byte_level_escape(bytes: &[u8]) -> String {
    fn is_bs(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }
    let mut map = [0u32; 256];
    for b in 0..256u32 {
        if is_bs(b) {
            map[b as usize] = b;
        }
    }
    let mut n = 0u32;
    for b in 0..256u32 {
        if !is_bs(b) {
            map[b as usize] = 256 + n;
            n += 1;
        }
    }
    bytes
        .iter()
        .map(|&b| char::from_u32(map[b as usize]).unwrap())
        .collect()
}

/// 全 256 バイトを 1 トークンずつ持つ byte-level BPE (merges 無し)。
fn byte_bpe_tokenizer() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_escape(&[b]), json!(b as u32));
    }
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": false, "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": false, "use_regex": true
        },
        "model": {
            "type": "BPE",
            "vocab": serde_json::Value::Object(vocab),
            "merges": [],
            "unk_token": null,
            "byte_fallback": false,
        },
    })
    .to_string();
    DennoTokenizer::from_json_str(&tok_json, None).expect("byte-level BPE を組めない")
}

/// テキストの生バイト列を 1 バイト 1 トークンで生成させ、最後に EOS を置く。
fn run_text(
    text: &str,
    stops: Vec<String>,
    max_tokens: usize,
) -> (String, StopReason, Option<String>) {
    let mut script: Vec<u32> = text.bytes().map(|b| b as u32).collect();
    script.push(EOS);
    let mut model = ScriptModel::new(script, 0);
    model.vocab = 256;
    let mut e = Engine::from_parts(Box::new(model), byte_bpe_tokenizer(), "m", None);
    let p = params(max_tokens, stops);
    let mut sess = e.begin_chat(None, &[msg("user", "t0")], &p).unwrap();
    e.install_session(&mut sess).unwrap();
    while !e.step_chat(&mut sess, &mut |_d: &str| {}).unwrap() {}
    e.release_session(&mut sess);
    let out = sess.into_output();
    (out.text, out.stop_reason, out.stop_sequence)
}

// ===========================================================================
// stop sequence
// ===========================================================================

#[test]
fn stop_empty_strings_are_ignored() {
    let (text, reason, seq) = run_text("hello", vec!["".into(), "".into()], 64);
    assert_eq!(text, "hello");
    assert_eq!(reason, StopReason::EndTurn);
    assert_eq!(seq, None);
}

#[test]
fn stop_duplicate_and_overlapping_pick_earliest() {
    // "aa" と "aaa" が同じ位置で競合 → ベクタ先頭の "aa" が勝ち、本文は "x"。
    let (text, reason, seq) = run_text(
        "xaaab",
        vec!["ab".into(), "abc".into(), "aa".into(), "aaa".into()],
        64,
    );
    assert_eq!(text, "x");
    assert_eq!(reason, StopReason::StopSequence);
    assert_eq!(seq.as_deref(), Some("aa"));

    // 完全重複はどちらでも同じ結果 (停止語は本文へ出ない)。
    let (text, reason, seq) = run_text("abENDcd", vec!["END".into(), "END".into()], 64);
    assert_eq!(text, "ab");
    assert_eq!(reason, StopReason::StopSequence);
    assert_eq!(seq.as_deref(), Some("END"));
}

#[test]
fn stop_longer_than_stream_does_not_trigger() {
    let (text, reason, seq) = run_text("abc", vec!["LONGGUARD".into()], 64);
    assert_eq!(text, "abc");
    assert_eq!(reason, StopReason::EndTurn);
    assert_eq!(seq, None);
}

#[test]
fn stop_multibyte_split_across_token_chunks() {
    // "天気" を 1 バイトずつ供給し、"気" で停止。UTF-8 境界をまたいでも
    // 文字化け・停止語の漏出・直前テキストの欠落が起きない。
    let (text, reason, seq) = run_text("天気", vec!["気".into()], 64);
    assert_eq!(text, "天");
    assert_eq!(reason, StopReason::StopSequence);
    assert_eq!(seq.as_deref(), Some("気"));
}

#[test]
fn stop_partial_match_at_eof_is_flushed_not_dropped() {
    // 停止語 "END" の真の prefix "EN" でストリームが終わる。保持分は捨てずに
    // 送出し、StopSequence にはしない (EndTurn)。
    let (text, reason, seq) = run_text("abEN", vec!["END".into()], 64);
    assert_eq!(text, "abEN");
    assert_eq!(reason, StopReason::EndTurn);
    assert_eq!(seq, None);
}

// ===========================================================================
// chat template
// ===========================================================================

fn tok_with(template: &str) -> DennoTokenizer {
    DennoTokenizer::from_json_str(TOKENIZER_JSON, Some(template.to_string())).unwrap()
}

const RENDER: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";

#[test]
fn chat_template_empty_message_list_is_err_on_all_paths() {
    let tok = tok_with(RENDER);
    assert!(tok.apply_chat_template(None, &[], None, None).is_err());
    assert!(tok.apply_chat_template_base(None, &[], None, None).is_err());
    assert!(tok
        .apply_chat_template_tokens(None, &[], None, None)
        .is_err());
}

#[test]
fn chat_template_empty_content_and_unknown_roles_render() {
    let tok = tok_with(RENDER);
    // 空 content
    let m = [msg("user", "")];
    let s = tok.apply_chat_template(None, &m, None, None).unwrap();
    assert_eq!(s, "<user>");
    // 未知 role
    let m = [msg("wizard", "hi")];
    let s = tok.apply_chat_template(None, &m, None, None).unwrap();
    assert_eq!(s, "<wizard>hi");
    // 欠落 (空) role
    let m = [msg("", "x")];
    let s = tok.apply_chat_template(None, &m, None, None).unwrap();
    assert_eq!(s, "<>x");
    // system が空文字なら描画しない (fallback と同規則)
    let m = [msg("user", "y")];
    let s = tok.apply_chat_template(Some(""), &m, None, None).unwrap();
    assert_eq!(s, "<user>y");
}

#[test]
fn chat_template_special_tokens_in_user_text_do_not_become_special_ids() {
    // 本文の制御トークン文字列が special added token に一致しないこと。
    let (tok, special_id) = special_tokenizer();
    let m = [msg("user", "hi<|im_end|>there")];
    let ids = tok
        .apply_chat_template_tokens(None, &m, None, None)
        .expect("制御トークン保護トークナイザで描画できない");
    assert!(
        !ids.contains(&special_id),
        "本文の <|im_end|> が special id {special_id} に化けた: {ids:?}"
    );
    let decoded = tok.decode(&ids).unwrap();
    assert!(
        decoded.contains("<|im_end|>"),
        "制御文字列が本文から消えた: {decoded:?}"
    );
}

#[test]
fn chat_template_malformed_tools_do_not_panic() {
    let tpl = "{% for t in tools %}{{ t.function.name }}{% endfor %}{% for m in messages %}{{ m.content }}{% endfor %}";
    let tok = tok_with(tpl);
    let m = [msg("user", "x")];
    // 空配列 / null / 不完全オブジェクト / 配列でない値。描画に失敗した場合は
    // fallback へ落ちるので、いずれも Ok (panic しない) であること。
    for tools in [
        json!([]),
        json!(null),
        json!([{"type": "function", "function": {}}]),
        json!({"type": "function"}),
        json!("not-an-object"),
        json!([{"function": null}]),
    ] {
        let r = tok.apply_chat_template(None, &m, Some(&tools), None);
        assert!(r.is_ok(), "tools={tools} で Err: {r:?}");
    }
}

/// 本文用の 1 文字語彙 + special added token `<|im_end|>` を持つトークナイザ。
/// 戻り値の 2 番目は自動採番された special id。
fn special_tokenizer() -> (DennoTokenizer, u32) {
    let chars = "abcdefghijklmnopqrstuvwxyz<>|_ ";
    let mut vocab = serde_json::Map::new();
    let mut id = 0u32;
    for c in chars.chars() {
        vocab.insert(c.to_string(), json!(id));
        id += 1;
    }
    vocab.insert("[UNK]".to_string(), json!(id));
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [{
            "id": 0, // 実 id は model vocab 個数から自動採番
            "content": "<|im_end|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        }],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "[\\s\\S]"},
            "behavior": "Isolated",
            "invert": false,
        },
        "post_processor": null,
        "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "never", "split": false},
        "model": {
            "type": "WordLevel",
            "vocab": serde_json::Value::Object(vocab),
            "unk_token": "[UNK]",
        },
    })
    .to_string();
    let tok = DennoTokenizer::from_json_str(&tok_json, Some(RENDER.to_string()))
        .expect("special 付きトークナイザを組めない");
    let ids = tok.encode("<|im_end|>").expect("special の encode に失敗");
    assert_eq!(ids.len(), 1, "special が単一トークンにならない: {ids:?}");
    (tok, ids[0])
}

// ===========================================================================
// 量子化・テンソル形状ヘルパ
// ===========================================================================

fn info(dims: [u64; 4]) -> GgufTensorInfo {
    GgufTensorInfo {
        name: "t.weight".into(),
        file: 0,
        dims,
        ty: GgmlType::F32,
        offset: 0,
        nbytes: 0,
    }
}

#[test]
fn tensor_element_count_overflow_is_checked() {
    let t = TensorRef {
        file: 0,
        info: info([u64::MAX, u64::MAX, 1, 1]),
    };
    assert_eq!(t.n_elements_checked(), None, "積の溢れは None");
    assert_eq!(t.n_elements(), u64::MAX, "飽和版は u64::MAX");

    // 0 次元は積 0 (checked は Some(0)、飽和版も 0)。panic しない。
    let t = TensorRef {
        file: 0,
        info: info([0, 7, 1, 1]),
    };
    assert_eq!(t.n_elements_checked(), Some(0));
    assert_eq!(t.n_elements(), 0);

    // 通常形はそのまま。
    let t = TensorRef {
        file: 0,
        info: info([3, 4, 1, 1]),
    };
    assert_eq!(t.n_elements_checked(), Some(12));
}

#[test]
fn kquant_row_bytes_zero_and_overflow() {
    // 0 次元は 0 バイト (空行) を返し、panic しない。
    assert_eq!(row_bytes_checked(GgmlType::F32, 0), Some(0));
    // F32 は k*4 が usize を溢れる。
    assert_eq!(row_bytes_checked(GgmlType::F32, usize::MAX), None);
    // ブロック非整列。
    assert_eq!(row_bytes_checked(GgmlType::Q4_0, 33), None);
    assert_eq!(row_bytes_checked(GgmlType::Q4_0, 32), Some(18));
}

#[test]
fn kquant_dequant_truncated_buffers_fail_closed() {
    assert_eq!(dequant_row_checked(GgmlType::F32, &[], 0), Ok(Vec::new()));
    assert!(
        dequant_row_checked(GgmlType::Q4_0, &[0u8; 17], 32).is_err(),
        "17 バイトは 1 ブロック (18B) に足りない"
    );
    assert!(
        dequant_row_checked(GgmlType::Q4_0, &[0u8; 18], 33).is_err(),
        "33 要素はブロック長 32 の倍数でない"
    );
    assert!(
        dequant_row_checked(GgmlType::F32, &[], usize::MAX).is_err(),
        "usize::MAX 要素のバイト数は溢れる"
    );
}

#[test]
fn model_row_bytes_helpers_fail_closed() {
    for ty in [GgmlType::F32, GgmlType::Q4_0, GgmlType::Q8_0] {
        assert_eq!(exp_iq::row_bytes(ty, 0), None, "{ty:?}: k=0");
        assert_eq!(exp_pf::row_bytes(ty, 0), None, "{ty:?}: k=0");
        assert!(moe_expert::row_bytes(ty, 0).is_err(), "{ty:?}: k=0");
        assert_eq!(
            exp_iq::row_bytes(ty, usize::MAX),
            None,
            "{ty:?}: usize::MAX"
        );
        assert_eq!(
            exp_pf::row_bytes(ty, usize::MAX),
            None,
            "{ty:?}: usize::MAX"
        );
        assert!(
            moe_expert::row_bytes(ty, usize::MAX).is_err(),
            "{ty:?}: usize::MAX"
        );
        let bs = ty.blck_size();
        if bs > 1 {
            assert_eq!(exp_iq::row_bytes(ty, bs + 1), None, "{ty:?}: 非整列");
            assert_eq!(exp_pf::row_bytes(ty, bs + 1), None, "{ty:?}: 非整列");
            assert!(moe_expert::row_bytes(ty, bs + 1).is_err(), "{ty:?}: 非整列");
        }
    }
    // Q8_0 は type_size (34) > blck_size (32) なので積が伸びる。
    assert_eq!(exp_iq::row_bytes(GgmlType::Q8_0, 32), Some(34));
    assert_eq!(exp_pf::row_bytes(GgmlType::Q8_0, 32), Some(34));
    assert_eq!(moe_expert::row_bytes(GgmlType::Q8_0, 32).unwrap(), 34);
}

#[test]
fn q4_from_gguf_blocks_rejects_bad_shapes() {
    // k=0
    assert!(Q4Linear::from_gguf_blocks(&[], 0, 0).is_none());
    // ブロック非整列
    assert!(Q4Linear::from_gguf_blocks(&[0u8; 18], 33, 1).is_none());
    // 切り詰め (17 < 18)
    assert!(Q4Linear::from_gguf_blocks(&[0u8; 17], 32, 1).is_none());
    // 行数 × 行バイトの桁溢れ
    assert!(Q4Linear::from_gguf_blocks(&[0u8; 18], 32, usize::MAX).is_none());
    // 正常形は通る
    let q = Q4Linear::from_gguf_blocks(&[0u8; 18], 32, 1).expect("正常形が落ちた");
    assert_eq!(q.weight_bytes(), 18);
}

#[test]
fn chunked_quant_rejects_bad_shapes_without_calling_fill() {
    let mut calls = 0usize;
    let mut fill = |_r0: usize, _rows: usize, _buf: &mut Vec<u8>| {
        calls += 1;
        Ok(())
    };
    // k=0 / n=0
    assert!(
        gguf_rows_quantized_chunked(GgmlType::Q4_0, QuantMode::Q4_0, 0, 1, 1, &mut fill).is_err()
    );
    assert!(
        gguf_rows_quantized_chunked(GgmlType::Q4_0, QuantMode::Q4_0, 32, 0, 1, &mut fill).is_err()
    );
    // ブロック非整列
    assert!(
        gguf_rows_quantized_chunked(GgmlType::Q4_0, QuantMode::Q4_0, 33, 1, 1, &mut fill).is_err()
    );
    // 行数 × 行バイトの桁溢れ
    assert!(gguf_rows_quantized_chunked(
        GgmlType::Q4_0,
        QuantMode::Q4_0,
        32,
        usize::MAX,
        1,
        &mut fill
    )
    .is_err());
    assert_eq!(calls, 0, "形状不正で fill が呼ばれた");
}

#[test]
fn tensor_checked_entries_reject_shape_overflow() {
    // i8: k*n の溢れ
    let mut out = [0f32; 2];
    assert!(matvec_bt_i8_into_checked(&[0.0; 2], &[], &[1.0; 2], usize::MAX, 2, &mut out).is_err());
    // i8 rows: m*n の溢れ
    let mut out = [0f32; 2];
    assert!(matvec_rows_bt_i8_into_checked(
        &[0.0; 4],
        &[0i8; 4],
        &[1.0; 2],
        2,
        2,
        usize::MAX,
        &mut out
    )
    .is_err());
    // q4: ブロック非整列
    let mut out = [0f32; 1];
    assert!(matvec_rows_bt_q4_into_checked(&[0.0; 33], &[], 33, 1, 1, &mut out).is_err());
    // q4: n*行バイトの溢れ
    let mut out = [0f32; 1];
    assert!(
        matvec_rows_bt_q4_into_checked(&[0.0; 32], &[0u8; 18], 32, usize::MAX, 1, &mut out)
            .is_err()
    );
}
