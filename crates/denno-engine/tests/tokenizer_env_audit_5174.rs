//! task 5174: 敵対的 CPU 監査 (後半) — GGUF BPE の語彙 / マージ読込と、
//! CPU 到達可能な chunk サイズ env パーサの fail-closed 性を固定する回帰テスト。
//!
//! 対象 (GPU / 外部モデル / ネットワーク不使用・決定的):
//! - `denno_engine::tok_gguf::GgufTokenizer` の語彙 / マージ組立:
//!   - 重複したマージ対は決定的に受理され、結果は 1 インスタンス内で安定
//!   - 自己対 (`a a`) のマージは「連結は必ず長くなる」ので循環にならず、語彙に
//!     結果があれば 1 id に畳まれる
//!   - 結果トークンが語彙に無いマージ (左右反転を含む) は構築時に fail-closed
//!   - 不正 UTF-8 の語彙バイト列は lossy 変換で受理されるが、**別々の不正列が
//!     同じ U+FFFD 列に潰れて重複した場合は重複エラーで fail-closed** になる
//! - CPU 到達可能な chunk サイズ env パーサが 0 / 巨大値でもゼロ除算しない:
//!   - `denno_engine::quant::chunk_rows_for`
//!   - `denno_engine::quant::{gguf_chunked_from_value, embed_ondemand_from_value}`
//!   - `denno_telemetry::env_parse` の数値境界 (usize::MAX / 桁あふれ / 負 / NaN)
//!
//! 実行:
//!   cargo test --release -p denno-engine --test tokenizer_env_audit_5174

use std::path::PathBuf;

use denno_engine::gguf::GgufFile;
use denno_engine::tok_gguf::GgufTokenizer;
use denno_telemetry::env_parse::{parse_f32, parse_usize};

// gguf.h の enum gguf_type と同一の値
const GT_I32: u32 = 5;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

// tokenizer.ggml.token_type の値 (llama_token_type)
const TT_NORMAL: i32 = 1;

// ---------------------------------------------------------------------------
// 合成 GGUF の組み立て (メタデータのみ・テンソル 0 個)
// ---------------------------------------------------------------------------

/// 文字列値のバイト列 (u64 長 + 生バイト)。不正 UTF-8 の再現にも使う。
fn raw_str_val(bytes: &[u8]) -> Vec<u8> {
    let mut v = (bytes.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(bytes);
    v
}

fn str_val(s: &str) -> Vec<u8> {
    raw_str_val(s.as_bytes())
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

    fn arr_str(self, key: &str, vals: &[String]) -> Self {
        let e: Vec<Vec<u8>> = vals.iter().map(|s| str_val(s)).collect();
        self.raw(key, GT_ARRAY, &arr_val(GT_STRING, &e))
    }

    fn arr_i32(self, key: &str, vals: &[i32]) -> Self {
        let e: Vec<Vec<u8>> = vals.iter().map(|v| v.to_le_bytes().to_vec()).collect();
        self.raw(key, GT_ARRAY, &arr_val(GT_I32, &e))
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
            std::env::temp_dir().join(format!("denno_tok5174_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 合成バイト列からトークナイザを組む。失敗は文字列で返す (panic しない)。
fn try_tokenizer(bytes: &[u8]) -> Result<GgufTokenizer, String> {
    let dir = TempDir::new("open");
    let path = dir.0.join("synth.gguf");
    std::fs::write(&path, bytes).expect("合成 GGUF の書き出し");
    let f = GgufFile::open(&path).map_err(|e| e.0)?;
    GgufTokenizer::from_gguf(&f).map_err(|e| format!("{e}"))
}

fn tokenizer(bytes: &[u8]) -> GgufTokenizer {
    try_tokenizer(bytes).expect("トークナイザを組めるはず")
}

fn tokenizer_err(bytes: &[u8]) -> String {
    match try_tokenizer(bytes) {
        Ok(_) => panic!("Err になるはずが成功した"),
        Err(e) => e,
    }
}

/// 最小限の正しいトークナイザ定義 (pre = qwen35 の byte-level BPE)。
fn valid(tokens: &[String], types: &[i32], merges: &[String]) -> Gguf {
    Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", tokens)
        .arr_i32("tokenizer.ggml.token_type", types)
        .arr_str("tokenizer.ggml.merges", merges)
}

fn id_of(tokens: &[String], t: &str) -> u32 {
    tokens
        .iter()
        .position(|x| x == t)
        .unwrap_or_else(|| panic!("語彙に {t:?} が無い")) as u32
}

// ---------------------------------------------------------------------------
// 1. マージの敵対形
// ---------------------------------------------------------------------------

#[test]
fn duplicate_merge_pair_is_deterministic() {
    // 同じ対を 2 回並べても panic せず、決定的に同じ結果へ畳まれる。
    let tokens = vec!["a".to_string(), "b".to_string(), "ab".to_string()];
    let types = vec![TT_NORMAL; tokens.len()];
    let merges = vec!["a b".to_string(), "a b".to_string()];
    let bytes = valid(&tokens, &types, &merges).build();

    let t1 = tokenizer(&bytes);
    let t2 = tokenizer(&bytes);
    let want = vec![id_of(&tokens, "ab")];
    assert_eq!(
        t1.encode("ab").expect("encode"),
        want,
        "重複マージで結果が変わる"
    );
    assert_eq!(
        t2.encode("ab").expect("encode"),
        want,
        "インスタンス間で不一致"
    );
    assert_eq!(t1.decode(&want).expect("decode"), "ab");
}

#[test]
fn self_pair_merge_is_not_cyclic() {
    // 自己対 "a a" は連結 "aa" が語彙にあれば 1 id に畳まれる。文字列ペアの
    // BPE では連結が必ず元より長いので循環 / 自己参照は構造的に起こらない。
    let tokens = vec!["a".to_string(), "aa".to_string()];
    let types = vec![TT_NORMAL; tokens.len()];
    let bytes = valid(&tokens, &types, &["a a".to_string()]).build();

    let tok = tokenizer(&bytes);
    let aa = vec![id_of(&tokens, "aa")];
    assert_eq!(tok.encode("aa").expect("encode"), aa);
    assert_eq!(tok.decode(&aa).expect("decode"), "aa");
}

#[test]
fn merge_with_absent_result_fails_closed() {
    // 結果トークンが語彙に無いマージは構築時に拒否される (左右反転した対で確認)。
    // 語彙 a / b / ab に対して "b a" は結果 "ba" が無いので fail-closed。
    let tokens = vec!["a".to_string(), "b".to_string(), "ab".to_string()];
    let types = vec![TT_NORMAL; tokens.len()];
    let e = tokenizer_err(&valid(&tokens, &types, &["b a".to_string()]).build());
    assert!(e.contains("構築に失敗"), "想定外のメッセージ: {e}");
}

// ---------------------------------------------------------------------------
// 2. 不正 UTF-8 の語彙バイト列
// ---------------------------------------------------------------------------

#[test]
fn invalid_utf8_token_fails_closed() {
    // task 5174: GGUF 文字列は lossy で復号されるため不正 UTF-8 は U+FFFD に潰れる。
    // byte-level BPE の語彙は U+FFFD を含み得ないので、これは元が不正だった証拠。
    // ロード時に fail-closed で拒否し、静かに壊れた語彙で動かさない。
    let mut elems = vec![str_val("a")];
    elems.push(raw_str_val(&[0xFF, 0xFE]));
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
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("不正な UTF-8") && e.contains("id 1"),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn invalid_utf8_merge_fails_closed() {
    // マージ文字列側の不正 UTF-8 も同様に fail-closed。
    let tokens = vec!["a".to_string(), "b".to_string(), "ab".to_string()];
    let types = vec![TT_NORMAL; tokens.len()];
    let mut elems = vec![str_val("a b")];
    elems.push(raw_str_val(&[0xFF]));
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_i32("tokenizer.ggml.token_type", &types)
        .raw(
            "tokenizer.ggml.merges",
            GT_ARRAY,
            &arr_val(GT_STRING, &elems),
        )
        .build();
    let e = tokenizer_err(&bytes);
    assert!(
        e.contains("不正な UTF-8") && e.contains("merges[1]"),
        "想定外のメッセージ: {e}"
    );
}

#[test]
fn distinct_invalid_utf8_tokens_fail_closed() {
    // 別々の不正列 [FF FE] と [FF FD] はどちらも lossy で U+FFFD に潰れる。
    // 修正前は重複検出で Err になっていたが、今は U+FFFD 検出が先に効いて
    // 不正 UTF-8 として名指しで fail-closed になる (無言で消えたり panic しない)。
    let mut elems = vec![str_val("a")];
    elems.push(raw_str_val(&[0xFF, 0xFE]));
    elems.push(raw_str_val(&[0xFF, 0xFD]));
    let bytes = Gguf::new()
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .raw(
            "tokenizer.ggml.tokens",
            GT_ARRAY,
            &arr_val(GT_STRING, &elems),
        )
        .arr_i32("tokenizer.ggml.token_type", &[TT_NORMAL; 3])
        .arr_str("tokenizer.ggml.merges", &[])
        .build();
    let e = tokenizer_err(&bytes);
    assert!(e.contains("不正な UTF-8"), "想定外のメッセージ: {e}");
}

// ---------------------------------------------------------------------------
// 3. chunk サイズ env パーサがゼロ除算しないこと
// ---------------------------------------------------------------------------

#[test]
fn chunk_rows_for_never_returns_zero_and_never_panics() {
    use denno_engine::quant::{chunk_rows_for, CHUNK_TARGET_ELEMS};

    // k == 0 は明示的に 1 行 (ゼロ除算しない)。
    assert_eq!(chunk_rows_for(0), 1);
    // 通常の k は目標要素数 / k を最低 1 で切り上げる。
    assert_eq!(chunk_rows_for(CHUNK_TARGET_ELEMS), 1);
    assert_eq!(chunk_rows_for(1), CHUNK_TARGET_ELEMS);
    // 巨大な k でも 0 で割らず最低 1 行。
    assert_eq!(chunk_rows_for(usize::MAX), 1);
    assert!(chunk_rows_for(7) >= 1);
}

#[test]
fn chunk_quant_env_bool_parsers_fail_closed() {
    use denno_engine::quant::{embed_ondemand_from_value, gguf_chunked_from_value};

    // 未設定 / 空は既定 on。明示 off だけ off。未知の綴りは on (= 既定) に落ちる。
    for f in [gguf_chunked_from_value, embed_ondemand_from_value] {
        assert!(f(None), "未設定で既定 on でない");
        assert!(f(Some("")), "空で既定 on でない");
        assert!(f(Some("   ")), "空白で既定 on でない");
        for off in ["0", "false", "no", "off", " OFF ", "False"] {
            assert!(!f(Some(off)), "off 表記 {off:?} が on になった");
        }
        for on in ["1", "true", "yes", "on", "garbage", "2"] {
            assert!(f(Some(on)), "on 表記 {on:?} が off になった");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. env_parse の数値境界 (chunk 名)
// ---------------------------------------------------------------------------

#[test]
fn env_numeric_boundaries_fail_closed_without_panic() {
    const CHUNK: &str = "DENNO_T5174_CHUNK";

    // usize::MAX はそのまま通る (ゼロ除算の源にならないよう呼び出し側で max(1))。
    assert_eq!(
        parse_usize(CHUNK, Some(&usize::MAX.to_string()), 9),
        usize::MAX
    );
    // 桁あふれ / 負 / 小数 / 単位付き / 空 / NUL は既定へ (panic しない)。
    for v in [
        "999999999999999999999",
        "-1",
        "1.5",
        "8k",
        "",
        "  ",
        "\u{0}",
    ] {
        assert_eq!(parse_usize(CHUNK, Some(v), 9), 9, "{v:?}");
    }
    // 前後の ASCII 空白は落とす。
    assert_eq!(parse_usize(CHUNK, Some(" 42\n"), 9), 42);
    // NaN / Inf は既定へ。
    for v in ["NaN", "inf", "-inf", "1e400"] {
        assert_eq!(parse_f32(CHUNK, Some(v), 1.5), 1.5, "{v:?}");
    }
}
