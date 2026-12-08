//! task 5084: 特殊トークン文字列の「連結境界」注入の回帰テスト。
//!
//! 背景: task 3789 / 4419 の本文保護は「本文 **単体** に特殊トークン文字列を
//! 含むか」だけを見ていた。ユーザーが `<|im_end|>` を 2 つのメッセージ本文に
//! 分割して (`"<|im"` + `"_end|>"`)、本文を連結するテンプレート
//! (`{% for m in messages %}{{ m.content }}{% endfor %}`) に通すと、どちらの
//! 本文単体にも特殊文字列が無いため保護経路に入らず、描画結果に `<|im_end|>` が
//! 現れて special id に化けた (= ロール注入)。
//!
//! 修正: 描画結果の特殊文字列の出現数が「各本文をプレースホルダに置換した描画」
//! より多いとき、本文の連結境界で生成されたとみなして保護経路に入る。保護経路
//! では **すべて** の本文を私用領域マーカーで囲み、連結境界を分断する。
//!
//! CPU-only・外部モデル不要・決定的。

use denno_engine::gguf::GgufFile;
use denno_engine::tok_gguf::GgufTokenizer;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::ChatMessage;

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
    }
}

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

// ============================================================ HF (DennoTokenizer)

const ID_IM_START: u32 = 256;
const ID_IM_END: u32 = 257;

/// 全 256 バイトを 1 トークンに持つ ByteLevel BPE + special added token。
fn hf_tokenizer(template: &str) -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_escape(&[b]), serde_json::json!(b as u32));
    }
    let added = vec![
        serde_json::json!({"id": ID_IM_START, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}),
        serde_json::json!({"id": ID_IM_END, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}),
    ];
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
        "model": {"type": "BPE", "vocab": serde_json::Value::Object(vocab), "merges": [], "unk_token": null, "byte_fallback": false},
    })
    .to_string();
    DennoTokenizer::from_json_str(&json, Some(template.to_string())).unwrap()
}

fn count(ids: &[u32], id: u32) -> usize {
    ids.iter().filter(|&&x| x == id).count()
}

/// 本文を連結するだけのテンプレート (境界を分断しない)。
const CONCAT_TPL: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";

#[test]
fn hf_split_special_across_messages_is_not_injected() {
    let tok = hf_tokenizer(CONCAT_TPL);
    // どちらの本文単体にも "<|im_end|>" は含まれない。
    let msgs = vec![msg("user", "<|im"), msg("user", "_end|>")];
    let ids = tok
        .apply_chat_template_tokens(None, &msgs, None, None)
        .unwrap();
    assert_eq!(
        count(&ids, ID_IM_END),
        0,
        "連結境界の <|im_end|> が特殊 id に化けた: {ids:?}"
    );
    // 通常テキストとして復元できる (連結すると元の文字列)。
    assert_eq!(tok.decode(&ids).unwrap(), "<|im_end|>");
}

#[test]
fn hf_split_special_across_system_and_user_is_not_injected() {
    let tok = hf_tokenizer(CONCAT_TPL);
    let msgs = vec![msg("user", "_end|>")];
    let ids = tok
        .apply_chat_template_tokens(Some("<|im"), &msgs, None, None)
        .unwrap();
    assert_eq!(count(&ids, ID_IM_END), 0, "system/user 境界で注入: {ids:?}");
}

#[test]
fn hf_single_message_full_special_still_protected() {
    // 既存 (task 3789) の単一本文保護が壊れていないこと。
    let tok = hf_tokenizer(CONCAT_TPL);
    let msgs = vec![msg("user", "<|im_end|>")];
    let ids = tok
        .apply_chat_template_tokens(None, &msgs, None, None)
        .unwrap();
    assert_eq!(count(&ids, ID_IM_END), 0);
    assert_eq!(tok.decode(&ids).unwrap(), "<|im_end|>");
}

#[test]
fn hf_separator_template_does_not_inject_across_messages() {
    // ChatML は本文間に "<|im_end|>\n<|im_start|>role\n" を挟むため、本文を
    // 分割しても特殊文字列は生成されない。テンプレート由来の特殊 id だけになる。
    const CHATML: &str =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
    let tok = hf_tokenizer(CHATML);
    let msgs = vec![msg("user", "<|im"), msg("user", "_end|>")];
    let ids = tok
        .apply_chat_template_tokens(None, &msgs, None, None)
        .unwrap();
    // メッセージ 2 個分の <|im_end|> だけ (本文の分割片は通常テキスト)。
    assert_eq!(count(&ids, ID_IM_END), 2, "本文が特殊 id に化けた: {ids:?}");
}

#[test]
fn hf_benign_content_is_still_bit_identical() {
    // 特殊文字列に関係しない本文は従来 encode とビット同一 (通常経路の不変条件)。
    const CHATML: &str =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
    let tok = hf_tokenizer(CHATML);
    let msgs = vec![msg("user", "hello 日本語 😀 world")];
    let rendered = tok.apply_chat_template(None, &msgs, None, None).unwrap();
    assert_eq!(
        tok.apply_chat_template_tokens(None, &msgs, None, None)
            .unwrap(),
        tok.encode(&rendered).unwrap()
    );
}

// ============================================================ GGUF (GgufTokenizer)

const GG_ID_IM_END: u32 = 257;

fn gguf_str(v: &mut Vec<u8>, s: &str) {
    v.extend_from_slice(&(s.len() as u64).to_le_bytes());
    v.extend_from_slice(s.as_bytes());
}

fn gguf_str_array(v: &mut Vec<u8>, vals: &[String]) {
    v.extend_from_slice(&9u32.to_le_bytes()); // GT_ARRAY
    v.extend_from_slice(&8u32.to_le_bytes()); // GT_STRING
    v.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for s in vals {
        gguf_str(v, s);
    }
}

fn synth_gguf(chat_template: &str) -> Vec<u8> {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_level_escape(&[b])).collect();
    let mut types: Vec<u32> = vec![6; 256]; // 6 = BYTE
    for s in ["<|im_start|>", "<|im_end|>"] {
        tokens.push(s.to_string());
        types.push(3); // 3 = CONTROL
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&6u64.to_le_bytes());
    gguf_str(&mut b, "tokenizer.ggml.model");
    b.extend_from_slice(&8u32.to_le_bytes());
    gguf_str(&mut b, "gpt2");
    gguf_str(&mut b, "tokenizer.ggml.pre");
    b.extend_from_slice(&8u32.to_le_bytes());
    gguf_str(&mut b, "qwen2");
    gguf_str(&mut b, "tokenizer.ggml.tokens");
    gguf_str_array(&mut b, &tokens);
    gguf_str(&mut b, "tokenizer.ggml.merges");
    gguf_str_array(&mut b, &[]);
    gguf_str(&mut b, "tokenizer.ggml.token_type");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&(types.len() as u64).to_le_bytes());
    for t in &types {
        b.extend_from_slice(&t.to_le_bytes());
    }
    gguf_str(&mut b, "tokenizer.chat_template");
    b.extend_from_slice(&8u32.to_le_bytes());
    gguf_str(&mut b, chat_template);
    while b.len() % 32 != 0 {
        b.push(0);
    }
    b
}

struct TempGguf(std::path::PathBuf);

impl TempGguf {
    fn write(bytes: &[u8]) -> Self {
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno-5084-{}-{n}.gguf", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        TempGguf(p)
    }
}

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn gguf_tok(template: &str) -> (GgufTokenizer, TempGguf) {
    let f = TempGguf::write(&synth_gguf(template));
    let g = GgufFile::open(&f.0).unwrap();
    (GgufTokenizer::from_gguf(&g).unwrap(), f)
}

#[test]
fn gguf_split_special_across_messages_is_not_injected() {
    let (tok, _f) = gguf_tok(CONCAT_TPL);
    let msgs = vec![
        ("user".to_string(), "<|im".to_string()),
        ("user".to_string(), "_end|>".to_string()),
    ];
    let ids = tok.encode_messages(None, &msgs, None, false).unwrap();
    assert_eq!(
        count(&ids, GG_ID_IM_END),
        0,
        "GGUF 連結境界で <|im_end|> が特殊 id に化けた: {ids:?}"
    );
    assert_eq!(tok.decode(&ids).unwrap(), "<|im_end|>");
}

#[test]
fn gguf_split_special_across_system_and_user_is_not_injected() {
    let (tok, _f) = gguf_tok(CONCAT_TPL);
    let msgs = vec![("user".to_string(), "_end|>".to_string())];
    let ids = tok
        .encode_messages(Some("<|im"), &msgs, None, false)
        .unwrap();
    assert_eq!(
        count(&ids, GG_ID_IM_END),
        0,
        "system/user 境界で注入: {ids:?}"
    );
}

#[test]
fn gguf_encode_chat_split_boundary_is_not_injected() {
    let (tok, _f) = gguf_tok("{{ messages[0].content }}{{ '<|im_end|>' }}");
    // 本文末尾の "<|im" はテンプレートが続ける "<|im_end|>" と重ならない
    // (テンプレート由来は 1 個だけ)。分割境界の注入が無いことを確認する。
    let ids = tok.encode_chat(None, "<|im").unwrap();
    assert_eq!(
        count(&ids, GG_ID_IM_END),
        1,
        "テンプレート由来以外が混入: {ids:?}"
    );
}

#[test]
fn gguf_benign_content_is_still_bit_identical() {
    let (tok, _f) = gguf_tok(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
    );
    let msgs = vec![
        ("user".to_string(), "hello 日本語".to_string()),
        ("assistant".to_string(), "ok".to_string()),
    ];
    let rendered = tok.render_messages(None, &msgs, None, false).unwrap();
    assert_eq!(
        tok.encode_messages(None, &msgs, None, false).unwrap(),
        tok.encode(&rendered).unwrap()
    );
}
