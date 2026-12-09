//! Task 2129: `denno_engine::tok_gguf` のマージ優先度・特殊トークン・壊れた語彙の境界テスト。
//!
//! `tok_gguf_edge_1789.rs` の補完。1789 が「正常抽出 / 欠落キー / 型違い」を広く押さえて
//! いるので、ここでは次の 3 点に絞る。
//!
//! - merges の優先度: 競合する 2 組のマージで rank 順が結果を決めること、
//!   同じペアの重複指定が後勝ちで rank を上書きすること、語彙に無い断片を含む
//!   merge が `Err` になること
//! - 特殊トークン: control / user_defined が bos / eos と同じ id を指しても語彙を
//!   二重計上しないこと、normal と重複した特殊トークンが `Err` になること、
//!   仕様外の token_type 値が特殊扱いにならないこと、unknown が複数あるときの unk
//! - 壊れた語彙: 空配列 / 欠落キー / 特殊トークンだけの語彙 (unk・byte トークン無し) /
//!   byte-fallback トークン (`<0xE3>` など) / GGUF 文字列の不正 UTF-8 バイトが
//!   パニックせず決定的に扱われること
//!
//! `GgufTokenizer::from_gguf` は `GgufFile` (mmap) しか受け取らないため、合成 GGUF を
//! 一時ファイルへ書いてから開く。外部モデル / ネットワーク / GPU は使わない。

use std::path::PathBuf;

use denno_engine::gguf::{GgufError, GgufFile, GgufHeader, GgufValue};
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

fn str_val(s: &str) -> Vec<u8> {
    str_bytes_val(s.as_bytes())
}

fn str_bytes_val(b: &[u8]) -> Vec<u8> {
    let mut v = (b.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(b);
    v
}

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

    fn arr_u32(self, key: &str, vals: &[u32]) -> Self {
        let elems: Vec<Vec<u8>> = vals.iter().map(|v| v.to_le_bytes().to_vec()).collect();
        self.raw(key, GT_ARRAY, &arr_val(GT_U32, &elems))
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
            std::env::temp_dir().join(format!("denno_tok2129_{tag}_{}_{n}", std::process::id()));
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
    let f = GgufFile::open(&path).map_err(|GgufError(e)| e)?;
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
// 1. merges の優先度
// ---------------------------------------------------------------------------

#[test]
fn merge_rank_order_decides_conflicting_merges() {
    // "abc" には "a b" と "b c" の両方が掛かる。先に書いた方 (= rank が小さい方) が
    // 先に結合され、結果のトークン列が変わる。
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    for t in ["ab", "bc"] {
        tokens.push(t.to_string());
        types.push(TT_NORMAL);
    }
    let ab = id_of(&tokens, "ab");
    let bc = id_of(&tokens, "bc");
    let a = id_of(&tokens, "a");
    let c = id_of(&tokens, "c");

    let ab_first = valid(&tokens, &types, &["a b".to_string(), "b c".to_string()]).build();
    let tok = tokenizer(&ab_first);
    assert_eq!(tok.encode("abc").unwrap(), vec![ab, c]);

    let bc_first = valid(&tokens, &types, &["b c".to_string(), "a b".to_string()]).build();
    let tok = tokenizer(&bc_first);
    assert_eq!(tok.encode("abc").unwrap(), vec![a, bc]);
}

#[test]
fn duplicate_merge_pair_last_occurrence_sets_rank() {
    // 同じペアを 2 回書くと、後の行の rank が有効になる (HashMap の後勝ち)。
    // 3 行目で "a b" の rank が 2 に下がるため、"abc" は "b c" 側から結合される。
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    for t in ["ab", "bc"] {
        tokens.push(t.to_string());
        types.push(TT_NORMAL);
    }
    let ab = id_of(&tokens, "ab");
    let bc = id_of(&tokens, "bc");
    let a = id_of(&tokens, "a");
    let c = id_of(&tokens, "c");

    let no_dup = valid(&tokens, &types, &["a b".to_string(), "b c".to_string()]).build();
    assert_eq!(tokenizer(&no_dup).encode("abc").unwrap(), vec![ab, c]);

    let dup = valid(
        &tokens,
        &types,
        &["a b".to_string(), "b c".to_string(), "a b".to_string()],
    )
    .build();
    assert_eq!(tokenizer(&dup).encode("abc").unwrap(), vec![a, bc]);
}

#[test]
fn merge_input_piece_outside_vocab_is_an_error() {
    // 断片 "a" が語彙に無い merge は構築時に Err (パニックしない)。
    let tokens = vec!["ab".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL], &["a b".to_string()]).build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("構築に失敗"), "想定外のメッセージ: {e}");
}

#[test]
fn merge_result_token_outside_vocab_is_an_error() {
    // 断片はあるが結合結果 "ab" が語彙に無い場合も Err。
    let tokens = vec!["a".to_string(), "b".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL, TT_NORMAL], &["a b".to_string()]).build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("構築に失敗"), "想定外のメッセージ: {e}");
}

// ---------------------------------------------------------------------------
// 2. 特殊トークン
// ---------------------------------------------------------------------------

#[test]
fn duplicate_special_and_normal_token_is_an_error() {
    // 特殊トークンと同名の normal トークンが並ぶと、語彙重複として Err。
    // どちらの id を特殊扱いするかを黙って決めない。
    let tokens = vec![
        "<|im_end|>".to_string(),
        "a".to_string(),
        "<|im_end|>".to_string(),
    ];
    let bytes = valid(&tokens, &[TT_NORMAL, TT_NORMAL, TT_CONTROL], &[]).build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("重複") && e.contains("<|im_end|>") && e.contains("(id 0 と 2)"),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn special_tokens_as_bos_eos_share_vocab_slots() {
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    for (t, ty) in [("<|bos|>", TT_CONTROL), ("<|im_end|>", TT_USER_DEFINED)] {
        tokens.push(t.to_string());
        types.push(ty);
    }
    let bos = id_of(&tokens, "<|bos|>");
    let eos = id_of(&tokens, "<|im_end|>");
    let bytes = valid(&tokens, &types, &[])
        .u32("tokenizer.ggml.bos_token_id", bos)
        .u32("tokenizer.ggml.eos_token_id", eos)
        .build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.bos(), Some(bos));
    assert_eq!(tok.eos(), Some(eos));
    // added_tokens と BPE 語彙で同じ文字列を二重計上しない。
    assert_eq!(tok.vocab_size(), tokens.len());
    assert_eq!(tok.token_text(bos).as_deref(), Some("<|bos|>"));
    assert_eq!(tok.token_text(eos).as_deref(), Some("<|im_end|>"));

    // 地の文に混ざっても 1 id、decode (skip_special=true) では消える。
    for (t, id) in [("<|bos|>", bos), ("<|im_end|>", eos)] {
        assert_eq!(tok.encode(t).unwrap(), vec![id], "{t} が分割された");
        assert_eq!(tok.decode(&[id]).unwrap(), "", "{t} が decode で残った");
    }
}

#[test]
fn token_type_values_outside_spec_are_not_special() {
    // llama_token_type は 1..=6 だが、実装は unknown(2) / control(3) /
    // user_defined(4) 以外を素通しする。0 / 5 / 6 が特殊扱いにならないことを固定する。
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    for (t, ty) in [("<|t0|>", 0), ("<|t5|>", 5), ("<|t6|>", 6)] {
        tokens.push(t.to_string());
        types.push(ty);
    }
    let bytes = valid(&tokens, &types, &[]).build();
    let tok = tokenizer(&bytes);

    for t in ["<|t0|>", "<|t5|>", "<|t6|>"] {
        let id = id_of(&tokens, t);
        assert_ne!(tok.encode(t).unwrap(), vec![id], "{t} が特殊扱いされた");
        assert_eq!(tok.decode(&[id]).unwrap(), t, "{t} が decode で消えた");
    }
}

#[test]
fn token_type_u32_max_is_accepted_and_not_special() {
    // token_type の要素が u32 全域でも整数として読み、未知値として素通しする
    // (i32 へ切り詰めて負数扱いにはしない)。
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL as u32; tokens.len()];
    tokens.push("<|huge|>".to_string());
    types.push(u32::MAX);
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_u32("tokenizer.ggml.token_type", &types)
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let tok = tokenizer(&bytes);

    let id = id_of(&tokens, "<|huge|>");
    assert_ne!(tok.encode("<|huge|>").unwrap(), vec![id]);
    assert_eq!(tok.decode(&[id]).unwrap(), "<|huge|>");
    assert_eq!(tok.vocab_size(), tokens.len());
}

#[test]
fn last_unknown_token_becomes_unk() {
    // unknown(2) が複数あるとき、実装は最後の 1 個を unk_token にする。
    let tokens = vec![
        "<unk-a>".to_string(),
        "<unk-b>".to_string(),
        "a".to_string(),
    ];
    let types = vec![TT_UNKNOWN, TT_UNKNOWN, TT_NORMAL];
    let bytes = valid(&tokens, &types, &[]).build();
    let tok = tokenizer(&bytes);
    let unk_b = id_of(&tokens, "<unk-b>");

    // 語彙に無い文字は最後の unknown に落ちる (byte トークンも無いので 1 バイト 1 unk)。
    assert_eq!(tok.encode("☃").unwrap(), vec![unk_b; 3]);
    // unk は特殊トークンではない。
    assert_eq!(tok.decode(&[unk_b]).unwrap(), "<unk-b>");
}

// ---------------------------------------------------------------------------
// 3. 壊れた語彙
// ---------------------------------------------------------------------------

#[test]
fn empty_token_array_is_an_error() {
    let bytes = valid(&[], &[], &[]).build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("tokens が空"), "想定外のメッセージ: {e}");
}

#[test]
fn missing_tokens_key_is_an_error_even_with_token_type() {
    // token_type だけがあっても tokens が無ければ Err (順序に依存せず欠落を報告)。
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_i32("tokenizer.ggml.token_type", &[TT_CONTROL])
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("tokens が無い"), "想定外のメッセージ: {e}");
}

#[test]
fn special_only_vocab_without_unk_drops_text() {
    // 特殊トークン 1 個だけの語彙: unk も byte-fallback トークンも無いため、
    // 語彙外の文字はエラーにならず黙って落ちる (既存実装の意味を固定する)。
    let tokens = vec!["<|im_end|>".to_string()];
    let bytes = valid(&tokens, &[TT_CONTROL], &[]).build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.vocab_size(), 1);
    assert_eq!(tok.encode("hi").unwrap(), Vec::<u32>::new());
    assert_eq!(tok.decode(&[]).unwrap(), "");
    // 特殊トークン自体は 1 id で通り、decode では消える。
    assert_eq!(tok.encode("<|im_end|>").unwrap(), vec![0]);
    assert_eq!(tok.decode(&[0]).unwrap(), "");
}

#[test]
fn byte_fallback_tokens_encode_bytes_but_decode_as_literals() {
    // byte-fallback の語彙 (`<0xXX>`) だけを持つ語彙。ByteLevel 事前分割を通ると
    // 文字は byte-level の表示文字へ写像されるため、フォールバックが成立するのは
    // 写像後も ASCII に留まる文字だけ ("a" → 0x61)。それ以外は語彙外として落ちる。
    // decoder は ByteLevel なので復号は生バイトではなくトークン文字列そのものに
    // なる (往復しないことを固定する)。
    let tokens = vec!["<0x61>".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL], &[]).build();
    let tok = tokenizer(&bytes);

    assert_eq!(tok.encode("a").unwrap(), vec![0]);
    // "<0x62>" が無いので "b" は unk も無く黙って落ちる。
    assert_eq!(tok.encode("b").unwrap(), Vec::<u32>::new());
    assert_eq!(tok.decode(&[0]).unwrap(), "<0x61>");
    // byte-fallback トークンは特殊トークンではないので、地の文の "<0x61>" は
    // そのまま 1 id にならず、語彙外の文字として落ちる。
    assert_eq!(tok.encode("<0x61>").unwrap(), Vec::<u32>::new());
}

#[test]
fn invalid_utf8_token_bytes_become_replacement_chars() {
    // GGUF の文字列は UTF-8 前提だが、不正バイトは lossy に読み替えられる。
    // パニックせず、置換文字 (U+FFFD) を含む 1 トークンとして語彙に入る。
    let good = b"a".to_vec();
    let bad = vec![0xFFu8, 0xFE];
    let elems = vec![str_bytes_val(&good), str_bytes_val(&bad)];
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .raw(
            "tokenizer.ggml.tokens",
            GT_ARRAY,
            &arr_val(GT_STRING, &elems),
        )
        .arr_i32("tokenizer.ggml.token_type", &[TT_NORMAL, TT_NORMAL])
        .arr_str("tokenizer.ggml.merges", &[])
        .build();

    // ヘッダ層は Err にせず置換文字で読む (lossy 復号は全メタデータ共通の既存挙動)。
    let h = GgufHeader::parse(&bytes).expect("ヘッダは読めるはず");
    let Some(GgufValue::Arr(items)) = h.get("tokenizer.ggml.tokens") else {
        panic!("tokens が配列でない");
    };
    assert_eq!(items[0].as_str(), Some("a"));
    assert_eq!(items[1].as_str(), Some("\u{fffd}\u{fffd}"));

    // task 5174: トークナイザ構築は U+FFFD を含む語彙を fail-closed で拒否する。
    // byte-level BPE の語彙は U+FFFD を含み得ないため、これは元が不正 UTF-8 の
    // 証拠。静かに置換文字トークンとして取り込まない。
    let e = tokenizer_err(&bytes);
    assert!(e.contains("不正な UTF-8"), "想定外のメッセージ: {e}");
}

#[test]
fn eos_out_of_range_is_reported_after_valid_bos() {
    // bos が正常でも eos の範囲外は Err。エラーメッセージが eos を指すこと。
    let tokens = vec!["a".to_string(), "b".to_string()];
    let bytes = valid(&tokens, &[TT_NORMAL, TT_NORMAL], &[])
        .u32("tokenizer.ggml.bos_token_id", 0)
        .u32("tokenizer.ggml.eos_token_id", 2)
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("eos_token_id") && e.contains("語彙数 2"),
        "想定外のメッセージ: {e}"
    );

    // 負値 (i32 の -1) は u64 へ符号拡張されて読まれ、範囲外として拒否される。
    // 黙って 0 や有効な id に丸めないことを固定する。
    let neg = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_str("tokenizer.ggml.merges", &[])
        .raw(
            "tokenizer.ggml.eos_token_id",
            GT_I32,
            &(-1i32).to_le_bytes(),
        )
        .build();
    let e = tokenizer_err(&neg);
    assert!(
        e.contains("eos_token_id") && e.contains("18446744073709551615"),
        "想定外のメッセージ: {e}"
    );
}
