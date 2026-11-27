//! Task 1789: `denno_engine::tok_gguf` のメタデータ解釈・特殊トークン・BPE 境界テスト。
//!
//! `GgufHeader::parse` に合成 GGUF のバイト列をそのまま渡してメタデータ層を確かめ、
//! `GgufTokenizer::from_gguf` は `GgufFile` (mmap) しか受け取らない公開 API なので、
//! 同じバイト列を一時ファイルへ書いてから渡す。外部モデル / ネットワーク / GPU は
//! 一切使わない (CPU のみ・決定的)。
//!
//! 対象:
//! - tokenizer.ggml.{model,pre,tokens,token_type,merges,bos_token_id,eos_token_id} の
//!   正常抽出と欠落時の既定値
//! - token_type = control(3) / user_defined(4) の特殊トークン化、unknown(2) の unk 登録、
//!   normal(1) が特殊扱いされないこと
//! - 空語彙 / 空トークン / 重複語彙 / 型違い / 要素数不一致 / bos/eos 範囲外 /
//!   壊れた merge 文字列がパニックせず `Err` になること
//! - encode → decode の往復 (空文字列 / ASCII / 日本語 UTF-8 / 制御文字 / 4 バイト符号点)
//! - 未対応 model (unigram = llama 系) と未知 pre の明示的な拒否
//!
//! デバッグ出力は出さない。

use std::path::PathBuf;

use denno_engine::gguf::{GgufError, GgufFile, GgufHeader};
use denno_engine::tok_gguf::GgufTokenizer;

// gguf.h の enum gguf_type と同一の値
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

// tokenizer.ggml.token_type の値 (llama_token_type)
const TT_NORMAL: i32 = 1;
const TT_UNKNOWN: i32 = 2;
const TT_CONTROL: i32 = 3;
const TT_USER_DEFINED: i32 = 4;

// ---------------------------------------------------------------------------
// 合成 GGUF の組み立て (メタデータのみ・テンソル 0 個)
// ---------------------------------------------------------------------------

/// 文字列値のバイト列 (u64 長 + UTF-8)。
fn str_val(s: &str) -> Vec<u8> {
    let mut v = (s.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(s.as_bytes());
    v
}

/// 配列値のバイト列 (要素型 u32 + 件数 u64 + 要素列)。
fn arr_val(elem_ty: u32, elems: &[Vec<u8>]) -> Vec<u8> {
    let mut v = elem_ty.to_le_bytes().to_vec();
    v.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    for e in elems {
        v.extend_from_slice(e);
    }
    v
}

struct Gguf {
    kvs: Vec<u8>,
    n: u64,
}

impl Gguf {
    fn new() -> Self {
        Gguf {
            kvs: Vec::new(),
            n: 0,
        }
    }

    /// 型タグを除いた値バイト列をそのまま書く (壊れた入力の再現用)。
    fn raw(mut self, key: &str, ty: u32, val: &[u8]) -> Self {
        self.kvs
            .extend_from_slice(&(key.len() as u64).to_le_bytes());
        self.kvs.extend_from_slice(key.as_bytes());
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.kvs.extend_from_slice(val);
        self.n += 1;
        self
    }

    fn str(self, key: &str, val: &str) -> Self {
        self.raw(key, GT_STRING, &str_val(val))
    }

    fn u32(self, key: &str, val: u32) -> Self {
        self.raw(key, GT_U32, &val.to_le_bytes())
    }

    fn arr_str(self, key: &str, vals: &[String]) -> Self {
        let elems: Vec<Vec<u8>> = vals.iter().map(|s| str_val(s)).collect();
        self.raw(key, GT_ARRAY, &arr_val(GT_STRING, &elems))
    }

    fn arr_i32(self, key: &str, vals: &[i32]) -> Self {
        let elems: Vec<Vec<u8>> = vals.iter().map(|v| v.to_le_bytes().to_vec()).collect();
        self.raw(key, GT_ARRAY, &arr_val(GT_I32, &elems))
    }

    /// magic / version / 件数 / KV 列を連結した先頭バッファ (v3・テンソル 0 個)。
    fn build(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&self.n.to_le_bytes());
        b.extend_from_slice(&self.kvs);
        b
    }
}

fn parse_header(b: &[u8]) -> Result<GgufHeader, GgufError> {
    GgufHeader::parse(b)
}

// ---------------------------------------------------------------------------
// 一時ファイル (GgufFile は mmap 経由でしか作れない)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("denno_tok1789_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 合成バイト列からトークナイザを組む。失敗は文字列で返す (パニックしない)。
fn try_tokenizer(bytes: &[u8]) -> Result<GgufTokenizer, String> {
    let dir = TempDir::new("open");
    let path = dir.path("synth.gguf");
    std::fs::write(&path, bytes).expect("合成 GGUF の書き出し");
    let f = GgufFile::open(&path).map_err(|e| e.0)?;
    GgufTokenizer::from_gguf(&f).map_err(|e| format!("{e}"))
}

fn tokenizer(bytes: &[u8]) -> GgufTokenizer {
    try_tokenizer(bytes).expect("トークナイザを組めるはず")
}

/// 失敗メッセージを取り出す。成功したらテスト失敗。
fn tokenizer_err(bytes: &[u8]) -> String {
    match try_tokenizer(bytes) {
        Ok(_) => panic!("Err になるはずが成功した"),
        Err(e) => e,
    }
}

// ---------------------------------------------------------------------------
// byte-level 語彙
// ---------------------------------------------------------------------------

/// GPT-2 / Qwen の byte-level 写像 (byte → 表示文字)。
fn byte_level_char(b: u8) -> char {
    fn printable(x: u8) -> bool {
        (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x)
    }
    if printable(b) {
        return b as char;
    }
    let mut n = 0u32;
    for x in 0u8..=255 {
        if printable(x) {
            continue;
        }
        if x == b {
            return char::from_u32(256 + n).unwrap();
        }
        n += 1;
    }
    unreachable!()
}

/// 256 個の byte-level 単体トークン (任意の UTF-8 を通せる)。
fn byte_tokens() -> Vec<String> {
    (0u8..=255)
        .map(|b| byte_level_char(b).to_string())
        .collect()
}

fn id_of(tokens: &[String], t: &str) -> u32 {
    tokens
        .iter()
        .position(|x| x == t)
        .unwrap_or_else(|| panic!("語彙に {t:?} が無い")) as u32
}

/// 最小限の正しいトークナイザ定義。
fn valid(tokens: &[String], types: &[i32], merges: &[String]) -> Gguf {
    Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", tokens)
        .arr_i32("tokenizer.ggml.token_type", types)
        .arr_str("tokenizer.ggml.merges", merges)
}

// ---------------------------------------------------------------------------
// 1. メタデータ層 (GgufHeader::parse をメモリ上のバイト列に直接使う)
// ---------------------------------------------------------------------------

#[test]
fn header_parse_reads_tokenizer_metadata_in_memory() {
    let tokens = vec!["a".to_string(), "b".to_string(), "<|eos|>".to_string()];
    let types = vec![TT_NORMAL, TT_NORMAL, TT_CONTROL];
    let merges = vec!["a b".to_string()];
    let bytes = valid(&tokens, &types, &merges)
        .u32("tokenizer.ggml.bos_token_id", 0)
        .u32("tokenizer.ggml.eos_token_id", 2)
        .str("tokenizer.chat_template", "{{ messages }}")
        .build();

    let h = parse_header(&bytes).expect("ヘッダを読めるはず");
    assert_eq!(
        h.get("tokenizer.ggml.model").and_then(|v| v.as_str()),
        Some("gpt2")
    );
    assert_eq!(
        h.get("tokenizer.ggml.pre").and_then(|v| v.as_str()),
        Some("qwen35")
    );

    let toks = h.get("tokenizer.ggml.tokens").expect("tokens");
    assert_eq!(toks.as_array_len(), Some(3));
    if let denno_engine::gguf::GgufValue::Arr(items) = toks {
        assert_eq!(items[0].as_str(), Some("a"));
        assert_eq!(items[2].as_str(), Some("<|eos|>"));
    } else {
        panic!("tokens が配列でない");
    }

    let tys = h.get("tokenizer.ggml.token_type").expect("token_type");
    if let denno_engine::gguf::GgufValue::Arr(items) = tys {
        assert_eq!(items[0].as_u64(), Some(TT_NORMAL as u64));
        assert_eq!(items[2].as_u64(), Some(TT_CONTROL as u64));
    } else {
        panic!("token_type が配列でない");
    }

    assert_eq!(
        h.get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64()),
        Some(0)
    );
    assert_eq!(
        h.get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64()),
        Some(2)
    );
    assert_eq!(
        h.get("tokenizer.chat_template").and_then(|v| v.as_str()),
        Some("{{ messages }}")
    );
}

#[test]
fn header_parse_truncated_metadata_is_an_error() {
    // tokens 配列の途中で切れたバイト列は Err (パニックしない)
    let tokens = vec!["a".to_string(), "b".to_string()];
    let types = vec![TT_NORMAL, TT_NORMAL];
    let full = valid(&tokens, &types, &[]).build();
    let cut = full.len() - 1;
    let e = parse_header(&full[..cut]).expect_err("切り詰めは Err のはず");
    assert!(e.0.starts_with("EOF"), "想定外: {}", e.0);
}

// ---------------------------------------------------------------------------
// 2. 正常な抽出 (語彙 / bos / eos / vocab_size / token_text)
// ---------------------------------------------------------------------------

#[test]
fn valid_metadata_is_extracted_end_to_end() {
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    let specials = [
        ("<|endoftext|>", TT_CONTROL),
        ("<|im_end|>", TT_USER_DEFINED),
        ("<|pad|>", TT_CONTROL),
    ];
    for (t, ty) in specials {
        tokens.push(t.to_string());
        types.push(ty);
    }
    // マージ後のトークンも語彙に置く (BPE は語彙に無い結合を拒否する)
    for t in ["Ġt", "Ġth", "Ġthe"] {
        tokens.push(t.to_string());
        types.push(TT_NORMAL);
    }
    let merges = vec!["Ġ t".to_string(), "Ġt h".to_string(), "Ġth e".to_string()];

    let bos = id_of(&tokens, "<|endoftext|>");
    let eos = id_of(&tokens, "<|im_end|>");
    let bytes = valid(&tokens, &types, &merges)
        .u32("tokenizer.ggml.bos_token_id", bos)
        .u32("tokenizer.ggml.eos_token_id", eos)
        .build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.bos(), Some(bos));
    assert_eq!(tok.eos(), Some(eos));
    // 特殊トークン 3 個は added_tokens として登録されるが、内容が BPE 語彙に
    // 既にあるため `get_vocab_size(true)` は増えない (二重計上しない)。
    assert_eq!(tok.vocab_size(), tokens.len());

    // id → 語彙文字列はそのまま (特殊トークンも含む)
    assert_eq!(tok.token_text(bos).as_deref(), Some("<|endoftext|>"));
    assert_eq!(tok.token_text(eos).as_deref(), Some("<|im_end|>"));
    assert_eq!(
        tok.token_text(id_of(&tokens, "Ġthe")).as_deref(),
        Some("Ġthe")
    );
    assert_eq!(tok.token_text(u32::MAX), None);

    // マージが効いている (空白込みの語が 1 トークン)
    assert_eq!(tok.encode(" the").unwrap(), vec![id_of(&tokens, "Ġthe")]);
}

#[test]
fn bos_eos_at_last_vocab_index_is_accepted() {
    let tokens = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let types = vec![TT_NORMAL; 3];
    let last = tokens.len() as u32 - 1;
    let bytes = valid(&tokens, &types, &[])
        .u32("tokenizer.ggml.bos_token_id", 0)
        .u32("tokenizer.ggml.eos_token_id", last)
        .build();
    let tok = tokenizer(&bytes);
    assert_eq!(tok.bos(), Some(0));
    assert_eq!(tok.eos(), Some(last));
}

// ---------------------------------------------------------------------------
// 3. 特殊トークン種別
// ---------------------------------------------------------------------------

#[test]
fn control_and_user_defined_tokens_are_added_as_special() {
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    for (t, ty) in [("<|ctrl|>", TT_CONTROL), ("<|ud|>", TT_USER_DEFINED)] {
        tokens.push(t.to_string());
        types.push(ty);
    }
    let bytes = valid(&tokens, &types, &[]).build();
    let tok = tokenizer(&bytes);

    for t in ["<|ctrl|>", "<|ud|>"] {
        let id = id_of(&tokens, t);
        // 地の文と混ざっても 1 個の id に固定される
        assert_eq!(tok.encode(t).unwrap(), vec![id], "{t} が分割された");
        assert_eq!(tok.encode(&format!("a{t}b")).unwrap().len(), 3);
        // 特殊トークンは decode (skip_special=true) で消える
        assert_eq!(tok.decode(&[id]).unwrap(), "", "{t} が decode で残った");
    }
}

#[test]
fn normal_token_type_is_not_special() {
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    tokens.push("<|plain|>".to_string());
    types.push(TT_NORMAL);
    let bytes = valid(&tokens, &types, &[]).build();
    let tok = tokenizer(&bytes);

    let id = id_of(&tokens, "<|plain|>");
    // normal は added_tokens にならないので 1 個の id にはならない
    assert_ne!(tok.encode("<|plain|>").unwrap(), vec![id]);
    // 特殊扱いでないので decode に本文が残る
    assert_eq!(tok.decode(&[id]).unwrap(), "<|plain|>");
}

#[test]
fn unknown_token_type_registers_unk() {
    // byte-level 語彙を置かず、unk だけを用意する。語彙に無い文字は unk に落ちる。
    let tokens = vec!["a".to_string(), "<unk>".to_string()];
    let types = vec![TT_NORMAL, TT_UNKNOWN];
    let bytes = valid(&tokens, &types, &[]).build();
    let tok = tokenizer(&bytes);
    let unk = id_of(&tokens, "<unk>");

    // 語彙に無い文字は byte-level の 1 文字ずつが unk に落ちる (☃ = 3 バイト)。
    // 既存実装の意味をそのまま固定する。
    assert_eq!(tok.encode("☃").unwrap(), vec![unk; 3]);
    assert_eq!(tok.token_text(unk).as_deref(), Some("<unk>"));
    // unk は特殊トークンではない (decode で本文が残る)
    assert_eq!(tok.decode(&[unk]).unwrap(), "<unk>");
}

// ---------------------------------------------------------------------------
// 4. 任意フィールドの欠落
// ---------------------------------------------------------------------------

#[test]
fn missing_token_type_and_bos_eos_are_optional() {
    let tokens = byte_tokens();
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen2")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.bos(), None);
    assert_eq!(tok.eos(), None);
    assert_eq!(tok.vocab_size(), tokens.len());
    assert_eq!(tok.encode("hello").unwrap().len(), 5);
    assert_eq!(tok.decode(&tok.encode("hello").unwrap()).unwrap(), "hello");
}

#[test]
fn missing_chat_template_blocks_chat_encoding() {
    let tokens = byte_tokens();
    let bytes = valid(&tokens, &vec![TT_NORMAL; tokens.len()], &[]).build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.chat_template(), None);
    let e = tok
        .encode_chat(Some("sys"), "hi")
        .expect_err("テンプレート無しのチャットは Err のはず");
    assert!(
        format!("{e}").contains("chat_template"),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn empty_merges_array_is_accepted() {
    let tokens = vec!["a".to_string(), "b".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL, TT_NORMAL], &[]).build();
    let tok = tokenizer(&bytes);
    assert_eq!(tok.encode("ab").unwrap(), vec![0, 1]);
    assert_eq!(tok.decode(&[0, 1]).unwrap(), "ab");
}

// ---------------------------------------------------------------------------
// 5. encode / decode の往復
// ---------------------------------------------------------------------------

#[test]
fn roundtrip_empty_ascii_japanese() {
    let tokens = byte_tokens();
    let bytes = valid(&tokens, &vec![TT_NORMAL; tokens.len()], &[]).build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
    assert_eq!(tok.decode(&[]).unwrap(), "");

    for s in ["hello world", "  leading and trailing  ", "こんにちは世界"] {
        let ids = tok.encode(s).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), s, "{s:?} が往復しない");
    }
}

#[test]
fn roundtrip_control_chars_and_astral_plane() {
    let tokens = byte_tokens();
    let bytes = valid(&tokens, &vec![TT_NORMAL; tokens.len()], &[]).build();
    let tok = tokenizer(&bytes);

    // NUL / DEL / タブ / 改行 / 4 バイト符号点はすべて byte-level で往復する
    for s in ["a\u{0}b", "\u{7f}\t\r\n", "𝄞音", "\u{80}\u{7ff}\u{ffff}"] {
        let ids = tok.encode(s).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), s, "{s:?} が往復しない");
    }
}

#[test]
fn special_token_literal_encodes_as_single_id_and_roundtrips_after_decode() {
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    tokens.push("<|im_end|>".to_string());
    types.push(TT_CONTROL);
    let bytes = valid(&tokens, &types, &[]).build();
    let tok = tokenizer(&bytes);

    let id = id_of(&tokens, "<|im_end|>");
    assert_eq!(tok.encode("<|im_end|>").unwrap(), vec![id]);
    // 特殊トークンは decode で落ちるので、本文だけが残る
    assert_eq!(
        tok.decode(&tok.encode("hi<|im_end|>").unwrap()).unwrap(),
        "hi"
    );
}

// ---------------------------------------------------------------------------
// 6. BPE のマージ順 / 語彙に無い結合
// ---------------------------------------------------------------------------

#[test]
fn bpe_merge_rank_is_respected() {
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    for t in ["ab", "abc"] {
        tokens.push(t.to_string());
        types.push(TT_NORMAL);
    }
    let merges = vec!["a b".to_string(), "ab c".to_string()];
    let bytes = valid(&tokens, &types, &merges).build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.encode("abc").unwrap(), vec![id_of(&tokens, "abc")]);
}

#[test]
fn merge_result_missing_from_vocab_is_an_error() {
    let tokens = vec!["a".to_string(), "b".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL, TT_NORMAL], &["a b".to_string()]).build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("構築に失敗"), "想定外のメッセージ: {e}");
}

// ---------------------------------------------------------------------------
// 7. 必須フィールドの欠落 / 未対応値
// ---------------------------------------------------------------------------

#[test]
fn missing_required_keys_are_errors() {
    let tokens = byte_tokens();
    let types = vec![TT_NORMAL; tokens.len()];
    let base = valid(&tokens, &types, &[]);
    // 1 つずつ欠落させる
    let cases: [(&str, Vec<u8>); 4] = [
        (
            "model",
            Gguf::new()
                .str("tokenizer.ggml.pre", "qwen35")
                .arr_str("tokenizer.ggml.tokens", &tokens)
                .arr_str("tokenizer.ggml.merges", &[])
                .build(),
        ),
        (
            "pre",
            Gguf::new()
                .str("tokenizer.ggml.model", "gpt2")
                .arr_str("tokenizer.ggml.tokens", &tokens)
                .arr_str("tokenizer.ggml.merges", &[])
                .build(),
        ),
        (
            "tokens",
            Gguf::new()
                .str("tokenizer.ggml.model", "gpt2")
                .str("tokenizer.ggml.pre", "qwen35")
                .arr_str("tokenizer.ggml.merges", &[])
                .build(),
        ),
        (
            "merges",
            Gguf::new()
                .str("tokenizer.ggml.model", "gpt2")
                .str("tokenizer.ggml.pre", "qwen35")
                .arr_str("tokenizer.ggml.tokens", &tokens)
                .build(),
        ),
    ];
    let _ = base; // base は組み立て確認のみ
    for (name, bytes) in cases {
        let e = tokenizer_err(&bytes);
        assert!(e.contains("が無い"), "{name} 欠落: 想定外のメッセージ {e}");
    }
}

#[test]
fn non_gpt2_model_including_unigram_is_rejected() {
    let tokens = byte_tokens();
    for model in ["llama", "bert", "gpt2 "] {
        let bytes = Gguf::new()
            .str("tokenizer.ggml.model", model)
            .str("tokenizer.ggml.pre", "qwen35")
            .arr_str("tokenizer.ggml.tokens", &tokens)
            .arr_str("tokenizer.ggml.merges", &[])
            .build();
        let e = tokenizer_err(&bytes);
        assert!(
            e.contains("未対応") && e.contains(model),
            "model={model:?}: 想定外のメッセージ {e}"
        );
    }
}

#[test]
fn unknown_pre_is_rejected_but_qwen_variants_are_accepted() {
    let tokens = byte_tokens();
    let types = vec![TT_NORMAL; tokens.len()];
    for pre in ["qwen35", "qwen2", "qwen3"] {
        let bytes = Gguf::new()
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", pre)
            .arr_str("tokenizer.ggml.tokens", &tokens)
            .arr_str("tokenizer.ggml.merges", &[])
            .build();
        let tok = tokenizer(&bytes);
        assert_eq!(tok.decode(&tok.encode("hi").unwrap()).unwrap(), "hi");
    }

    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen9")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("qwen9"), "想定外のメッセージ: {e}");
    let _ = types;
}

// ---------------------------------------------------------------------------
// 8. 語彙の壊れ方
// ---------------------------------------------------------------------------

#[test]
fn empty_vocab_is_an_error() {
    let bytes = valid(&[], &[], &[]).build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("空"), "想定外のメッセージ: {e}");
}

#[test]
fn empty_token_string_is_an_error() {
    let tokens = vec!["a".to_string(), "".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL, TT_NORMAL], &[]).build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("空文字列"), "想定外のメッセージ: {e}");
}

#[test]
fn duplicate_vocab_is_an_error() {
    let tokens = vec!["a".to_string(), "b".to_string(), "a".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL; 3], &[]).build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("重複") && e.contains("\"a\""),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn tokens_wrong_array_type_is_an_error() {
    // スカラ文字列
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .str("tokenizer.ggml.tokens", "a")
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("配列でない"), "想定外のメッセージ: {e}");

    // 整数配列 (要素型違い)
    let elems: Vec<Vec<u8>> = vec![0u32.to_le_bytes().to_vec()];
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .raw("tokenizer.ggml.tokens", GT_ARRAY, &arr_val(GT_U32, &elems))
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("tokens[0]") && e.contains("文字列でない"),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn merges_wrong_array_type_and_elements_are_errors() {
    let tokens = vec!["a".to_string(), "b".to_string()];
    let types = vec![TT_NORMAL, TT_NORMAL];

    // merges がスカラ
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .str("tokenizer.ggml.merges", "a b")
        .build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("配列でない"), "想定外のメッセージ: {e}");

    // merges 要素が整数
    let elems: Vec<Vec<u8>> = vec![1u32.to_le_bytes().to_vec()];
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .raw("tokenizer.ggml.merges", GT_ARRAY, &arr_val(GT_U32, &elems))
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("merges[0]") && e.contains("文字列でない"),
        "想定外のメッセージ: {e}"
    );
    let _ = types;
}

#[test]
fn malformed_merge_strings_are_errors() {
    let tokens = byte_tokens();
    let types = vec![TT_NORMAL; tokens.len()];
    for (m, needle) in [
        ("ab", "空白区切り"), // 区切り無し
        (" a", "片側が空"),   // 左が空
        ("a ", "片側が空"),   // 右が空
        ("a  b", "片側が空"), // 右側が空白で始まる (split_once で b 側が " b" でない)
    ] {
        let bytes = valid(&tokens, &types, &[m.to_string()]).build();
        let e = tokenizer_err(&bytes);
        // "a  b" は split_once で ("a", " b") になり、両方非空なので
        // 語彙に無い結合として構築時に落ちる。
        if m == "a  b" {
            assert!(e.contains("構築に失敗"), "merge={m:?}: 想定外 {e}");
        } else {
            assert!(e.contains(needle), "merge={m:?}: 想定外のメッセージ {e}");
        }
    }
}

// ---------------------------------------------------------------------------
// 9. token_type の壊れ方
// ---------------------------------------------------------------------------

#[test]
fn token_type_scalar_is_an_error() {
    let tokens = vec!["a".to_string()];
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .u32("tokenizer.ggml.token_type", 1)
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("配列でない"), "想定外のメッセージ: {e}");
}

#[test]
fn token_type_length_mismatch_is_an_error() {
    let tokens = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL, TT_NORMAL], &[]).build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("要素数") && e.contains("2") && e.contains("3"),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn token_type_non_integer_element_is_an_error() {
    let tokens = vec!["a".to_string()];
    let elems: Vec<Vec<u8>> = vec![str_val("control")];
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .raw(
            "tokenizer.ggml.token_type",
            GT_ARRAY,
            &arr_val(GT_STRING, &elems),
        )
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("token_type[0]") && e.contains("整数でない"),
        "想定外のメッセージ: {e}"
    );
}

// ---------------------------------------------------------------------------
// 10. bos / eos の範囲と型
// ---------------------------------------------------------------------------

#[test]
fn bos_eos_out_of_range_are_errors() {
    let tokens = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let types = vec![TT_NORMAL; 3];
    for (key, val) in [
        ("tokenizer.ggml.bos_token_id", 3u32), // == n_vocab
        ("tokenizer.ggml.eos_token_id", 3u32),
        ("tokenizer.ggml.bos_token_id", u32::MAX),
        ("tokenizer.ggml.eos_token_id", u32::MAX),
    ] {
        let bytes = valid(&tokens, &types, &[]).u32(key, val).build();
        let e = tokenizer_err(&bytes);
        assert!(
            e.contains(key) && e.contains("語彙数"),
            "key={key} val={val}: 想定外のメッセージ {e}"
        );
    }
}

#[test]
fn bos_non_integer_is_an_error() {
    let tokens = vec!["a".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL], &[])
        .str("tokenizer.ggml.bos_token_id", "0")
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("bos_token_id") && e.contains("整数でない"),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn non_string_model_or_pre_is_an_error() {
    let tokens = vec!["a".to_string()];
    let bytes = Gguf::new()
        .u32("tokenizer.ggml.model", 7)
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("model") && e.contains("文字列でない"),
        "想定外のメッセージ: {e}"
    );

    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .u32("tokenizer.ggml.pre", 7)
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("pre") && e.contains("文字列でない"),
        "想定外のメッセージ: {e}"
    );
}
