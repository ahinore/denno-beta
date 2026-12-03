//! Task 4064: トークナイザ / モデル config のロード失敗経路。
//!
//! 壊れたモデル成果物 (tokenizer.json の欠落・空・切断・非 UTF-8、必須セクション
//! 欠落、空語彙、語彙外の eos/bos/pad id、壊れた chat_template メタデータ) が
//! `.unwrap()` や範囲外参照で panic せず、説明的な `Err` になることを固定する。
//! decode / encode の境界入力 (未知 id・NUL・CJK・絵文字・長い ASCII) も
//! panic しないことを確認する。
//!
//! CPU のみ・一時ディレクトリ内の合成フィクスチャ・決定的。外部モデル不要。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::testutil::dummy_tokenizer;
use denno_engine::tok_gguf::GgufTokenizer;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::ChatMessage;

// ---------------------------------------------------------------------------
// 一時ディレクトリ
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "denno_tokcfg4064_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.join(name), bytes).expect("fixture write");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// tokenizer.json / tokenizer_config.json フィクスチャ
// ---------------------------------------------------------------------------

/// 最小の WordLevel トークナイザ (語彙 [UNK]=0, a=1, b=2)。
const WORDLEVEL: &str = r#"{
  "version": "1.0",
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": null,
  "post_processor": null,
  "decoder": null,
  "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "a": 1, "b": 2}, "unk_token": "[UNK]"}
}"#;

/// 語彙が空の WordLevel (unk_token が語彙に無い)。
const WORDLEVEL_EMPTY_VOCAB: &str = r#"{
  "version": "1.0",
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": null,
  "post_processor": null,
  "decoder": null,
  "model": {"type": "WordLevel", "vocab": {}, "unk_token": "[UNK]"}
}"#;

/// merges が空の BPE (文字単位の語彙)。
const BPE_EMPTY_MERGES: &str = r#"{
  "version": "1.0",
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": null,
  "post_processor": null,
  "decoder": null,
  "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": [], "unk_token": null, "byte_fallback": false}
}"#;

fn load_dir(dir: &Path) -> Result<DennoTokenizer, String> {
    DennoTokenizer::load(dir).map_err(|e| format!("{e:#}"))
}

/// `DennoTokenizer` は Debug 未実装なので `expect_err` の代わりに Err を取り出す。
fn tok_err(r: Result<DennoTokenizer, String>, ctx: &str) -> String {
    match r {
        Ok(_) => panic!("{ctx}: 成功してはいけない"),
        Err(e) => e,
    }
}

fn write_pair(dir: &TempDir, tok: &str, cfg: &str) {
    dir.write("tokenizer.json", tok.as_bytes());
    dir.write("tokenizer_config.json", cfg.as_bytes());
}

fn msg(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

// ---------------------------------------------------------------------------
// 1. ファイル欠落 / パスがディレクトリ
// ---------------------------------------------------------------------------

#[test]
fn missing_tokenizer_file_is_a_clean_error() {
    let dir = TempDir::new("missing");
    dir.write("tokenizer_config.json", b"{}");
    let e = tok_err(load_dir(dir.path()), "tokenizer.json 無しで成功してはいけない");
    assert!(e.contains("tokenizer.json"), "パスがエラーに無い: {e}");
}

#[test]
fn tokenizer_path_that_is_a_directory_is_a_clean_error() {
    let dir = TempDir::new("dirpath");
    std::fs::create_dir(dir.join("tokenizer.json")).expect("mkdir tokenizer.json");
    dir.write("tokenizer_config.json", b"{}");
    let e = tok_err(load_dir(dir.path()), "ディレクトリを tokenizer.json として開けてはいけない");
    assert!(e.contains("tokenizer.json"), "パスがエラーに無い: {e}");
}

// ---------------------------------------------------------------------------
// 2. 空 / 切断 / 非 UTF-8
// ---------------------------------------------------------------------------

#[test]
fn empty_tokenizer_json_is_a_clean_error() {
    let dir = TempDir::new("empty");
    write_pair(&dir, "", "{}");
    let e = tok_err(load_dir(dir.path()), "空ファイルで成功してはいけない");
    assert!(e.contains("tokenizer.json"), "パスがエラーに無い: {e}");
}

#[test]
fn truncated_tokenizer_json_is_a_clean_error() {
    let dir = TempDir::new("truncated");
    write_pair(&dir, "{\"version\":\"1.0\",\"model\":{\"type\":", "{}");
    let e = tok_err(load_dir(dir.path()), "切断 JSON で成功してはいけない");
    assert!(e.contains("tokenizer.json"), "パスがエラーに無い: {e}");
}

#[test]
fn non_utf8_tokenizer_json_is_a_clean_error() {
    let dir = TempDir::new("nonutf8");
    dir.write("tokenizer.json", &[0xff, 0xfe, 0x00, 0x80, 0x81, 0xc3]);
    dir.write("tokenizer_config.json", b"{}");
    let e = tok_err(load_dir(dir.path()), "非 UTF-8 で成功してはいけない");
    assert!(e.contains("tokenizer.json"), "パスがエラーに無い: {e}");
}

#[test]
fn missing_and_corrupt_tokenizer_config_are_clean_errors() {
    let dir = TempDir::new("nocfg");
    dir.write("tokenizer.json", WORDLEVEL.as_bytes());
    let e = tok_err(load_dir(dir.path()), "tokenizer_config.json 無しで成功してはいけない");
    assert!(
        e.contains("tokenizer_config.json"),
        "パスがエラーに無い: {e}"
    );

    let dir = TempDir::new("badcfg");
    write_pair(&dir, WORDLEVEL, "{not json");
    let e = tok_err(load_dir(dir.path()), "壊れた tokenizer_config.json で成功してはいけない");
    assert!(
        e.contains("tokenizer_config.json"),
        "パスがエラーに無い: {e}"
    );
}

// ---------------------------------------------------------------------------
// 3. 必須セクション欠落 / 空語彙 / 空 merges
// ---------------------------------------------------------------------------

#[test]
fn valid_json_without_model_section_is_a_clean_error() {
    for (tag, tok) in [
        ("nover", r#"{"version":"1.0"}"#),
        ("nomodel", r#"{"version":"1.0","model":null}"#),
        (
            "novocab",
            r#"{"version":"1.0","model":{"type":"WordLevel","unk_token":"[UNK]"}}"#,
        ),
    ] {
        let dir = TempDir::new(tag);
        write_pair(&dir, tok, "{}");
        let e = tok_err(load_dir(dir.path()), tag);
        assert!(e.contains("tokenizer.json"), "{tag}: パスがエラーに無い: {e}");
    }
}

#[test]
fn empty_vocab_is_a_clean_error() {
    let dir = TempDir::new("emptyvocab");
    write_pair(&dir, WORDLEVEL_EMPTY_VOCAB, "{}");
    let e = tok_err(load_dir(dir.path()), "空語彙で成功してはいけない");
    assert!(e.contains("tokenizer.json"), "パスがエラーに無い: {e}");
}

#[test]
fn empty_merges_never_panics_and_encodes_safely() {
    // tokenizers クレートは merges 空の BPE を「マージ無しの文字 BPE」として
    // 受理する (不正ではない)。panic せず encode/decode が動くことだけを固定する。
    let dir = TempDir::new("emptymerges");
    write_pair(&dir, BPE_EMPTY_MERGES, "{}");
    match load_dir(dir.path()) {
        Ok(tok) => {
            let ids = tok.encode("ab").expect("encode");
            assert!(!ids.is_empty(), "encode が空");
            assert!(tok.decode(&ids).is_ok(), "decode が Err");
        }
        Err(e) => assert!(e.contains("tokenizer.json"), "想定外のエラー: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 4. tokenizer_config.json の特殊トークン id (範囲外 / 負数)
// ---------------------------------------------------------------------------

#[test]
fn out_of_range_special_ids_in_tokenizer_config_are_clean_errors() {
    // 語彙数 3 (id 0..=2)。
    let cases: [(&str, &str); 4] = [
        ("bos_token_id", "3"),
        ("eos_token_id", "-1"),
        ("pad_token_id", "999"),
        ("eos_token_id", "4294967296"),
    ];
    for (key, val) in cases {
        let dir = TempDir::new("badid");
        write_pair(&dir, WORDLEVEL, &format!("{{\"{key}\":{val}}}"));
        let e = tok_err(load_dir(dir.path()), key);
        assert!(e.contains(key), "{key}: キー名がエラーに無い: {e}");
        assert!(
            e.contains("範囲外") || e.contains("整数ではありません"),
            "{key}: 理由がエラーに無い: {e}"
        );
    }
}

#[test]
fn in_range_special_ids_are_accepted() {
    let dir = TempDir::new("okid");
    write_pair(
        &dir,
        WORDLEVEL,
        r#"{"bos_token_id":0,"eos_token_id":2,"pad_token_id":null}"#,
    );
    let tok = load_dir(dir.path()).expect("範囲内の id でロードが落ちた");
    assert_eq!(tok.encode("a").unwrap(), vec![1]);
}

// ---------------------------------------------------------------------------
// 5. 壊れた chat_template メタデータ
// ---------------------------------------------------------------------------

#[test]
fn corrupt_chat_template_metadata_never_panics() {
    // 型違い (数値) は template 無しとして扱われ、fallback で描画できる。
    let dir = TempDir::new("tpltype");
    write_pair(&dir, WORDLEVEL, r#"{"chat_template":12345}"#);
    let tok = load_dir(dir.path()).expect("数値 chat_template でロードが落ちた");
    let out = tok
        .apply_chat_template(None, &msg("hi"), None, None)
        .expect("fallback 描画");
    assert!(out.contains("user: hi"), "fallback 出力が想定外: {out:?}");
    assert!(
        tok.apply_chat_template_base(None, &msg("hi"), None, None)
            .is_err(),
        "template 無しの base 描画は Err のはず"
    );

    // 構文が壊れたテンプレート: 通常描画は fallback、base は Err (panic しない)。
    let dir = TempDir::new("tplbroken");
    write_pair(&dir, WORDLEVEL, r#"{"chat_template":"{% if %}"}"#);
    let tok = load_dir(dir.path()).expect("壊れテンプレートでロードが落ちた");
    let out = tok
        .apply_chat_template(None, &msg("hi"), None, None)
        .expect("fallback 描画");
    assert!(out.contains("user: hi"), "fallback 出力が想定外: {out:?}");
    let e = tok
        .apply_chat_template_base(None, &msg("hi"), None, None)
        .expect_err("壊れテンプレートの base 描画は Err のはず");
    assert!(
        e.to_string().contains("chat template"),
        "理由がエラーに無い: {e}"
    );
}

// ---------------------------------------------------------------------------
// 6. 合成 GGUF
// ---------------------------------------------------------------------------

const ALIGN: usize = 32;

// GGUF メタデータ型 id (gguf.h enum gguf_type)
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_I64: u32 = 11;

const TT_NORMAL: i32 = 1;

enum Kv {
    U32(u32),
    I64(i64),
    Str(String),
    ArrStr(Vec<String>),
    ArrI32(Vec<i32>),
}

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::U32(v) => {
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::I64(v) => {
                b.extend_from_slice(&GT_I64.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Str(s) => {
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                push_str(b, s);
            }
            Kv::ArrStr(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for s in v {
                    push_str(b, s);
                }
            }
            Kv::ArrI32(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_I32.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

fn write_gguf(path: &Path, kvs: &[(String, Kv)]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut out, k);
        v.write(&mut out);
    }
    out.resize(align_up(out.len(), ALIGN), 0);
    std::fs::write(path, out).expect("GGUF fixture write");
}

fn gguf_tokenizer(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> Result<GgufTokenizer, String> {
    let p = dir.join(name);
    write_gguf(&p, kvs);
    let f = GgufFile::open(&p).map_err(|e| format!("{e:#}"))?;
    GgufTokenizer::from_gguf(&f).map_err(|e| format!("{e:#}"))
}

/// `GgufTokenizer` は Debug 未実装なので `expect_err` の代わりに Err を取り出す。
fn gguf_err(r: Result<GgufTokenizer, String>, ctx: &str) -> String {
    match r {
        Ok(_) => panic!("{ctx}: 成功してはいけない"),
        Err(e) => e,
    }
}

fn base_kvs(tokens: Vec<String>) -> Vec<(String, Kv)> {
    vec![
        ("tokenizer.ggml.model".into(), Kv::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Kv::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Kv::ArrStr(tokens)),
        ("tokenizer.ggml.merges".into(), Kv::ArrStr(Vec::new())),
    ]
}

fn set_kv(kvs: &mut Vec<(String, Kv)>, key: &str, v: Kv) {
    let pos = kvs
        .iter()
        .position(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("fixture KV が無い: {key}"));
    kvs[pos].1 = v;
}

/// GPT-2 byte-level 写像 (256 バイトを表示文字へ)。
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

fn byte_level_tokens() -> Vec<String> {
    (0u8..=255).map(|b| byte_level_char(b).to_string()).collect()
}

fn byte_level_tokenizer(dir: &TempDir, name: &str) -> GgufTokenizer {
    let tokens = byte_level_tokens();
    let mut kvs = base_kvs(tokens.clone());
    kvs.insert(
        3,
        (
            "tokenizer.ggml.token_type".into(),
            Kv::ArrI32(vec![TT_NORMAL; tokens.len()]),
        ),
    );
    gguf_tokenizer(dir, name, &kvs).expect("byte-level GGUF トークナイザ")
}

// ---------------------------------------------------------------------------
// 7. GGUF の語彙 / bos / eos 異常
// ---------------------------------------------------------------------------

#[test]
fn gguf_missing_or_empty_vocab_is_a_clean_error() {
    let dir = TempDir::new("ggufnovocab");
    let mut kvs = base_kvs(vec!["a".into(), "b".into()]);
    kvs.retain(|(k, _)| k != "tokenizer.ggml.tokens");
    let e = gguf_err(gguf_tokenizer(&dir, "none.gguf", &kvs), "tokens 無しで成功してはいけない");
    assert!(e.contains("tokenizer.ggml.tokens"), "キー名がエラーに無い: {e}");

    let mut kvs = base_kvs(Vec::new());
    set_kv(&mut kvs, "tokenizer.ggml.merges", Kv::ArrStr(Vec::new()));
    let e = gguf_err(gguf_tokenizer(&dir, "empty.gguf", &kvs), "空語彙で成功してはいけない");
    assert!(e.contains("空"), "理由がエラーに無い: {e}");
}

#[test]
fn gguf_duplicate_and_bad_token_type_are_clean_errors() {
    let dir = TempDir::new("ggufdup");
    let kvs = base_kvs(vec!["a".into(), "a".into()]);
    let e = gguf_err(gguf_tokenizer(&dir, "dup.gguf", &kvs), "重複語彙で成功してはいけない");
    assert!(e.contains("重複"), "理由がエラーに無い: {e}");

    let mut kvs = base_kvs(vec!["a".into(), "b".into()]);
    kvs.insert(
        3,
        (
            "tokenizer.ggml.token_type".into(),
            Kv::ArrI32(vec![TT_NORMAL]),
        ),
    );
    let e = gguf_err(gguf_tokenizer(&dir, "types.gguf", &kvs), "要素数不一致で成功してはいけない");
    assert!(e.contains("要素数"), "理由がエラーに無い: {e}");
}

#[test]
fn gguf_out_of_range_bos_eos_are_clean_errors() {
    let dir = TempDir::new("ggufids");
    let tokens = || vec!["a".to_string(), "b".to_string(), "c".to_string()];

    // bos == vocab_size
    let mut kvs = base_kvs(tokens());
    kvs.push(("tokenizer.ggml.bos_token_id".into(), Kv::U32(3)));
    let e = gguf_err(gguf_tokenizer(&dir, "bos.gguf", &kvs), "範囲外 bos で成功してはいけない");
    assert!(e.contains("bos_token_id"), "キー名がエラーに無い: {e}");
    assert!(e.contains("外"), "理由がエラーに無い: {e}");

    // eos == u32::MAX
    let mut kvs = base_kvs(tokens());
    kvs.push(("tokenizer.ggml.eos_token_id".into(), Kv::U32(u32::MAX)));
    let e = gguf_err(gguf_tokenizer(&dir, "eos.gguf", &kvs), "範囲外 eos で成功してはいけない");
    assert!(e.contains("eos_token_id"), "キー名がエラーに無い: {e}");

    // 負の eos (i64 -1) は u64 へ変換すると巨大値 → 範囲外 Err (panic しない)
    let mut kvs = base_kvs(tokens());
    kvs.push(("tokenizer.ggml.eos_token_id".into(), Kv::I64(-1)));
    let e = gguf_err(gguf_tokenizer(&dir, "negeos.gguf", &kvs), "負の eos で成功してはいけない");
    assert!(e.contains("eos_token_id"), "キー名がエラーに無い: {e}");

    // 語彙内の bos/eos は通る
    let mut kvs = base_kvs(tokens());
    kvs.push(("tokenizer.ggml.bos_token_id".into(), Kv::U32(0)));
    kvs.push(("tokenizer.ggml.eos_token_id".into(), Kv::U32(2)));
    let tok = gguf_tokenizer(&dir, "ok.gguf", &kvs).expect("範囲内 bos/eos で落ちた");
    assert_eq!(tok.bos(), Some(0));
    assert_eq!(tok.eos(), Some(2));
}

// ---------------------------------------------------------------------------
// 8. decode / encode の境界入力 (panic しない)
// ---------------------------------------------------------------------------

#[test]
fn gguf_decode_of_unknown_ids_never_panics() {
    let dir = TempDir::new("ggufdecode");
    let tok = byte_level_tokenizer(&dir, "bytes.gguf");
    let vocab = tok.vocab_size();
    assert!(vocab > 0);

    for ids in [
        vec![u32::MAX],
        vec![vocab as u32],
        vec![vocab as u32 + 100],
        vec![0, u32::MAX, 1],
        vec![],
    ] {
        let out = tok.decode(&ids).expect("decode が Err");
        // 未知 id は落とされる (panic しない)。既知 id を含む列は非空。
        if ids.iter().any(|&i| (i as usize) < vocab) {
            assert!(!out.is_empty() || ids.iter().all(|&i| i == 0), "decode 出力: {out:?}");
        }
    }
    // 範囲外 id は語彙に無い
    assert!(tok.token_text(vocab as u32).is_none());
    assert!(tok.token_text(u32::MAX).is_none());
}

#[test]
fn gguf_encode_of_edge_inputs_never_panics_and_roundtrips() {
    let dir = TempDir::new("ggufencode");
    let tok = byte_level_tokenizer(&dir, "bytes.gguf");

    // 空文字列
    assert!(tok.encode("").unwrap().is_empty());

    // NUL バイト・CJK・絵文字 (byte-level なので往復できる)
    for text in ["\0", "こんにちは世界", "🙂🙂", "a\0b", "\u{10FFFF}"] {
        let ids = tok.encode(text).expect("encode");
        let back = tok.decode(&ids).expect("decode");
        assert_eq!(back, text, "往復で元に戻らない: {text:?} -> {ids:?}");
    }

    // 長い ASCII の繰り返し (マージ無し = 1 文字 1 id)
    let long = "a".repeat(100_000);
    let ids = tok.encode(&long).expect("long encode");
    assert_eq!(ids.len(), long.len(), "長い ASCII の id 数が想定外");
    assert_eq!(tok.decode(&ids).expect("long decode"), long);
}

#[test]
fn wordlevel_decode_of_unknown_ids_never_panics() {
    let tok = dummy_tokenizer().expect("dummy tokenizer");
    let vocab = tok.vocab_size();
    for ids in [
        vec![u32::MAX],
        vec![vocab as u32],
        vec![vocab as u32 + 100],
        vec![0, u32::MAX, 1],
        vec![],
    ] {
        let _ = tok.decode(&ids).expect("decode が Err");
    }
    assert!(tok.piece_bytes(u32::MAX).is_none());
    assert!(tok.piece_bytes(vocab as u32).is_none());

    // NUL / CJK / 絵文字 / 長い ASCII は語彙外なら [UNK] へ縮退し panic しない。
    for text in ["", "\0", "こんにちは", "🙂", &"a".repeat(100_000)] {
        let ids = tok.encode(text).expect("encode");
        let _ = tok.decode(&ids).expect("decode");
    }
}
