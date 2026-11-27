//! task 1856: `denno tokenize` の総合監査 (特殊トークン / チャットテンプレート /
//! 境界入力)。実モデル / ネットワーク / GPU は使わず、合成の GGUF トークナイザ
//! だけで確かめる。
//!
//! 既存の試験との分担:
//! - `tokenize_941`: 基本契約 (成功経路 / 終了コード 3・4 の代表例 / 分割 GGUF)
//! - `tokenize_edge_1149`: UTF-8 のバイト数と制御文字の表示
//! - `tokenize_edge_1634`: 引数の排他行列 / clap の解析エラー
//! - `tokenize_chat_1111`: チャットプレビューの描画
//!
//! ここは「監査」として、上のどれも固定していない契約を押さえる:
//!
//! 1. `--json` のスキーマ (キー集合・型・末尾改行・`chat` の非出現) と、
//!    テキスト表示との数値一致。
//! 2. `token_count` / `tokens` / `text_bytes` / `text_chars` / `decoded` の
//!    相互整合 (全 256 バイトを持つ語彙では bytes = tokens、merge 語彙では
//!    tokens < bytes)。
//! 3. 空入力 (3 経路) / 空白のみ (半角・全角・改行・タブ) / 4 バイト UTF-8 /
//!    ZWJ / 異体字セレクタ / NUL バイトの往復。
//! 4. GGUF を 1 バイトずつ切り詰めた全オフセットでパニックせず、終了コードが
//!    0 (データ部の欠けは読まないので成功) か 3 (ヘッダ/メタデータの欠け) の
//!    どちらかであること。
//! 5. `.gguf` で終わる名前のディレクトリ / 壊れたシンボリックリンクをモデルと
//!    して拾わないこと (P1856 で修正した契約)。
//! 6. 読めないディレクトリ / 読めないファイル / 存在しないパス / 壊れた GGUF は
//!    stdout を汚さず 1 行の診断で 3。使い方の誤りは 2。
//! 7. 一時ディレクトリに余計なファイルを残さない (成功・失敗の両方)。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

const STDERR_PREFIX: &str = "denno tokenize: ";

// ===== 一時ディレクトリ =====

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "denno1856_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn as_path(&self) -> &Path {
        &self.path
    }

    fn as_str(&self) -> &str {
        self.path.to_str().expect("temp dir is utf8")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// chmod したパスを Drop で元に戻す (TempDir の再帰削除を通すため)。
struct RestorePerm {
    path: PathBuf,
    mode: u32,
}

impl Drop for RestorePerm {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(self.mode));
    }
}

fn chmod(p: &Path, mode: u32) -> RestorePerm {
    use std::os::unix::fs::PermissionsExt;
    let old = std::fs::metadata(p)
        .expect("stat for chmod")
        .permissions()
        .mode()
        & 0o7777;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).expect("chmod");
    RestorePerm {
        path: p.to_path_buf(),
        mode: old,
    }
}

// ===== 合成 GGUF の書き出し =====

enum Kv<'a> {
    Str(&'a str),
    U32(u32),
    StrArr(&'a [String]),
    U32Arr(&'a [u32]),
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

/// GGML 型 id: F32 (データ部は読まれないので中身は 0 埋めでよい)
const T_F32: u32 = 0;

type TensorSpec = (&'static str, Vec<u64>, u32, u64);

fn gguf_bytes(kvs: &[(&str, Kv)], tensors: &[TensorSpec], data_len: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(0x4655_4747u32.to_le_bytes()); // "GGUF"
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kvs.len() as u64).to_le_bytes());

    for (k, v) in kvs {
        w_str(&mut b, k);
        match v {
            Kv::Str(s) => {
                b.extend(GT_STRING.to_le_bytes());
                w_str(&mut b, s);
            }
            Kv::U32(x) => {
                b.extend(GT_U32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Kv::StrArr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_STRING.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    w_str(&mut b, it);
                }
            }
            Kv::U32Arr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_U32.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    b.extend(it.to_le_bytes());
                }
            }
        }
    }

    for (name, dims, ty, off) in tensors {
        w_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
    }

    let data_start = b.len().div_ceil(32) * 32;
    b.resize(data_start + data_len as usize, 0);
    b
}

/// GPT-2 / llama.cpp の byte → unicode 写像 (全 256 バイト)。
fn byte_level_map() -> Vec<char> {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(0x21u32..=0x7E);
    bs.extend(0xA1u32..=0xAD);
    bs.extend(0xAEu32..=0xFF);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = vec![' '; 256];
    for i in 0..bs.len() {
        map[bs[i] as usize] = char::from_u32(cs[i]).expect("mapped char");
    }
    map
}

fn bl(s: &str, map: &[char]) -> String {
    s.as_bytes().iter().map(|&b| map[b as usize]).collect()
}

fn types_for(tokens: &[String], special: &[&str]) -> Vec<u32> {
    tokens
        .iter()
        .map(|t| if special.iter().any(|s| s == t) { 3 } else { 1 })
        .collect()
}

fn tokenizer_gguf(
    tokens: &[String],
    merges: &[String],
    special: &[&str],
    data_len: u64,
) -> Vec<u8> {
    let types = types_for(tokens, special);
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen4exp")),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen35")),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
        ("tokenizer.ggml.merges", Kv::StrArr(merges)),
        ("tokenizer.ggml.token_type", Kv::U32Arr(&types)),
        ("tokenizer.ggml.bos_token_id", Kv::U32(0)),
        ("tokenizer.ggml.eos_token_id", Kv::U32(1)),
    ];
    let tensors: Vec<TensorSpec> = vec![("token_embd.weight", vec![8, 4], T_F32, 0)];
    gguf_bytes(&kvs, &tensors, data_len)
}

/// 特殊トークン 1 個 + 全 256 バイトを 1 バイト 1 トークンで持つ語彙。
/// マージが無いので「バイト数 = トークン数」が常に成り立つ。
fn full_byte_gguf() -> Vec<u8> {
    let map = byte_level_map();
    let mut tokens = vec!["<|im_end|>".to_string()];
    tokens.extend((0..256u32).map(|b| map[b as usize].to_string()));
    tokenizer_gguf(&tokens, &[], &["<|im_end|>"], 0)
}

/// `ab` の merge を持つ小さな語彙 (tokens < bytes になる)。
fn merge_gguf() -> Vec<u8> {
    let map = byte_level_map();
    let tokens = vec![
        "<|im_end|>".to_string(),
        bl("a", &map),
        bl("b", &map),
        bl("ab", &map),
    ];
    let merges = vec![format!("{} {}", bl("a", &map), bl("b", &map))];
    tokenizer_gguf(&tokens, &merges, &["<|im_end|>"], 0)
}

// ===== CLI 起動 =====

fn denno() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_denno"));
    for k in [
        "DENNO_FLASH_DIR",
        "DENNO_FLASH_HOST",
        "DENNO_FLASH_PORT",
        "DENNO_EXPERT_CACHE_MB",
        "DENNO_AUTO_CONFIG",
        "DENNO_API_KEYS",
    ] {
        c.env_remove(k);
    }
    c
}

fn run_text(dir: &Path, text: &str, extra: &[&str]) -> Output {
    let mut c = denno();
    c.arg("tokenize")
        .arg("--dir")
        .arg(dir)
        .arg("--text")
        .arg(text);
    for e in extra {
        c.arg(e);
    }
    c.output().expect("run denno tokenize")
}

fn run_ok(dir: &Path, text: &str, extra: &[&str]) -> Output {
    let out = run_text(dir, text, extra);
    assert!(
        out.status.success(),
        "denno tokenize failed (exit {:?}): {}",
        out.status.code(),
        stderr_of(&out)
    );
    out
}

fn run_stdin(dir: &Path, bytes: &[u8], extra: &[&str]) -> Output {
    let mut child = denno()
        .arg("tokenize")
        .arg("--dir")
        .arg(dir)
        .arg("--stdin")
        .args(extra)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn denno");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(bytes)
        .expect("write stdin");
    child.wait_with_output().expect("wait denno")
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("stdout utf8")
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn json_of(out: &Output) -> serde_json::Value {
    serde_json::from_str(&stdout_of(out)).expect("stdout is one JSON object")
}

fn chars_of(s: &str) -> usize {
    s.chars().count()
}

// ===== 1. JSON スキーマ =====

#[test]
fn json_schema_is_exact_and_typed() {
    let td = TempDir::new("schema");
    td.write("m.gguf", &full_byte_gguf());

    let out = run_ok(td.as_path(), "ab", &["--json"]);
    let raw = stdout_of(&out);
    assert!(raw.ends_with('\n'), "JSON must end with one newline");
    assert!(
        raw.trim_end_matches('\n').lines().count() > 1,
        "pretty JSON must span multiple lines"
    );

    let v = json_of(&out);
    let obj = v.as_object().expect("top level is an object");
    let mut keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "bos",
            "decoded",
            "dir",
            "eos",
            "gguf",
            "text_bytes",
            "text_chars",
            "token_count",
            "tokens",
            "vocab_size",
        ],
        "--text では `chat` を出さない (既存キーのみ)"
    );

    assert_eq!(v["dir"], td.as_str(), "dir echoes --dir verbatim");
    let gguf = v["gguf"].as_array().expect("gguf array");
    assert_eq!(gguf.len(), 1);
    let g0 = gguf[0].as_str().expect("gguf entry string");
    assert!(g0.starts_with(td.as_str()), "{g0}");
    assert!(g0.ends_with(".gguf"), "{g0}");

    assert!(v["vocab_size"].as_u64().expect("vocab_size u64") >= 257);
    assert_eq!(v["bos"].as_u64(), Some(0));
    assert_eq!(v["eos"].as_u64(), Some(1));
    assert_eq!(v["text_bytes"].as_u64(), Some(2));
    assert_eq!(v["text_chars"].as_u64(), Some(2));
    assert_eq!(v["token_count"].as_u64(), Some(2));
    assert_eq!(v["decoded"].as_str(), Some("ab"));

    let tokens = v["tokens"].as_array().expect("tokens array");
    assert_eq!(tokens.len(), 2);
    for t in tokens {
        let o = t.as_object().expect("token entry is an object");
        let mut k: Vec<&str> = o.keys().map(|x| x.as_str()).collect();
        k.sort_unstable();
        assert_eq!(k, vec!["id", "piece", "raw"], "token entry keys");
        let id = t["id"].as_u64().expect("id u64");
        assert!(id < v["vocab_size"].as_u64().expect("vocab_size"));
        assert!(t["piece"].is_string(), "piece is a string");
        assert!(t["raw"].is_string(), "raw is a string");
    }
}

#[test]
fn text_output_agrees_with_json_numbers() {
    let td = TempDir::new("textvsjson");
    td.write("m.gguf", &full_byte_gguf());

    let src = "こんにちは 🙂";
    let j = json_of(&run_ok(td.as_path(), src, &["--json"]));
    let text = stdout_of(&run_ok(td.as_path(), src, &[]));

    let bytes = src.len();
    let chars = chars_of(src);
    assert_eq!(j["text_bytes"].as_u64(), Some(bytes as u64));
    assert_eq!(j["text_chars"].as_u64(), Some(chars as u64));

    assert!(
        text.contains(&format!("input: {bytes} bytes / {chars} chars")),
        "text header disagrees with JSON: {text}"
    );
    assert!(
        text.contains(&format!(
            "tokens: {}",
            j["token_count"].as_u64().expect("count")
        )),
        "token count disagrees with JSON: {text}"
    );
    assert!(
        text.contains(&format!("vocab: {}", j["vocab_size"])),
        "{text}"
    );
}

// ===== 2. 数の整合 =====

#[test]
fn token_count_matches_tokens_len_bytes_and_round_trip() {
    let td = TempDir::new("counts");
    td.write("m.gguf", &full_byte_gguf());

    for src in [
        "a",
        "ab",
        "hello world",
        "  ",
        "こんにちは",
        "🙂👍🏽",
        "a\tb\nc",
        "\u{3000}",
    ] {
        let v = json_of(&run_ok(td.as_path(), src, &["--json"]));
        let count = v["token_count"].as_u64().expect("token_count u64") as usize;
        let tokens = v["tokens"].as_array().expect("tokens array");
        assert_eq!(count, tokens.len(), "token_count vs tokens len for {src:?}");
        // 全 256 バイトの 1 バイト 1 トークン語彙なので、トークン数はバイト数。
        assert_eq!(count, src.len(), "1 token per byte for {src:?}");
        assert_eq!(v["text_bytes"].as_u64(), Some(src.len() as u64));
        assert_eq!(v["text_chars"].as_u64(), Some(chars_of(src) as u64));
        assert_eq!(v["decoded"].as_str(), Some(src), "round trip for {src:?}");
        // 1 バイト 1 トークンの語彙では、ASCII なら piece の連結が入力に戻る。
        // マルチバイト文字は 1 トークン = UTF-8 の途中バイトになるので、単体の
        // 復号は置換文字になり連結では戻らない (全体の decoded で往復を保証)。
        if src.is_ascii() {
            let joined: String = tokens
                .iter()
                .map(|t| t["piece"].as_str().expect("piece str"))
                .collect();
            assert_eq!(joined, src, "pieces concatenate to input for {src:?}");
        }
    }
}

#[test]
fn merge_vocab_yields_fewer_tokens_than_bytes() {
    let td = TempDir::new("merge");
    td.write("m.gguf", &merge_gguf());

    let v = json_of(&run_ok(td.as_path(), "aab", &["--json"]));
    assert_eq!(v["text_bytes"].as_u64(), Some(3));
    assert_eq!(v["token_count"].as_u64(), Some(2), "a + ab");
    assert_eq!(v["tokens"][1]["piece"].as_str(), Some("ab"));
    assert_eq!(v["decoded"].as_str(), Some("aab"));
}

#[test]
fn special_token_keeps_vocab_spelling_in_piece_and_raw() {
    let td = TempDir::new("special");
    td.write("m.gguf", &full_byte_gguf());

    let v = json_of(&run_ok(td.as_path(), "a<|im_end|>", &["--json"]));
    assert_eq!(v["token_count"].as_u64(), Some(2));
    assert_eq!(v["tokens"][1]["id"].as_u64(), Some(0));
    assert_eq!(v["tokens"][1]["piece"].as_str(), Some("<|im_end|>"));
    assert_eq!(v["tokens"][1]["raw"].as_str(), Some("<|im_end|>"));
    // skip_special_tokens の decode は特殊トークンを落とす。
    assert_eq!(v["decoded"].as_str(), Some("a"));
}

// ===== 3. 空入力 / 空白のみ / マルチバイト =====

#[test]
fn empty_input_agrees_across_text_stdin_and_text_mode() {
    let td = TempDir::new("empty");
    td.write("m.gguf", &full_byte_gguf());

    let from_text = json_of(&run_ok(td.as_path(), "", &["--json"]));
    let from_stdin = json_of(&run_stdin(td.as_path(), b"", &["--json"]));
    assert_eq!(from_text, from_stdin, "--text \"\" and empty stdin agree");

    assert_eq!(from_text["token_count"].as_u64(), Some(0));
    assert_eq!(from_text["text_bytes"].as_u64(), Some(0));
    assert_eq!(from_text["text_chars"].as_u64(), Some(0));
    assert_eq!(from_text["tokens"].as_array().map(|a| a.len()), Some(0));
    assert_eq!(from_text["decoded"].as_str(), Some(""));

    let text = stdout_of(&run_ok(td.as_path(), "", &[]));
    assert!(text.contains("tokens: 0"), "{text}");
    assert!(text.contains("decoded: \"\""), "{text}");
}

#[test]
fn whitespace_only_inputs_round_trip() {
    let td = TempDir::new("ws");
    td.write("m.gguf", &full_byte_gguf());

    for src in [
        " ",
        "   ",
        "\n",
        "\r\n",
        "\t\t",
        " \n\t ",
        "\u{3000}\u{3000}",
        " \u{3000} \n",
    ] {
        let v = json_of(&run_ok(td.as_path(), src, &["--json"]));
        assert_eq!(v["text_bytes"].as_u64(), Some(src.len() as u64), "{src:?}");
        assert_eq!(
            v["text_chars"].as_u64(),
            Some(chars_of(src) as u64),
            "{src:?}"
        );
        assert_eq!(
            v["token_count"].as_u64(),
            Some(src.len() as u64),
            "whitespace must not vanish for {src:?}"
        );
        assert_eq!(v["decoded"].as_str(), Some(src), "round trip for {src:?}");
        for t in v["tokens"].as_array().expect("tokens") {
            let piece = t["piece"].as_str().expect("piece str");
            assert!(!piece.is_empty(), "empty piece for {src:?}");
        }
    }
}

#[test]
fn multibyte_emoji_and_zwj_round_trip_with_scalar_chars() {
    let td = TempDir::new("emoji");
    td.write("m.gguf", &full_byte_gguf());

    for src in [
        "🙂",
        "👍🏽",
        "👨\u{200d}👩\u{200d}👧",
        "🇯🇵",
        "a🙂こ\u{3000}",
        "\u{fe0f}",
    ] {
        let v = json_of(&run_ok(td.as_path(), src, &["--json"]));
        assert_eq!(v["text_bytes"].as_u64(), Some(src.len() as u64), "{src:?}");
        assert_eq!(
            v["text_chars"].as_u64(),
            Some(chars_of(src) as u64),
            "text_chars counts Unicode scalars for {src:?}"
        );
        assert_eq!(v["token_count"].as_u64(), Some(src.len() as u64), "{src:?}");
        assert_eq!(v["decoded"].as_str(), Some(src), "round trip for {src:?}");
        assert!(
            src.len() > chars_of(src),
            "fixture should be multi-byte: {src:?}"
        );
    }
}

#[test]
fn nul_byte_on_stdin_is_kept() {
    let td = TempDir::new("nul");
    td.write("m.gguf", &full_byte_gguf());

    let v = json_of(&run_stdin(td.as_path(), b"a\x00b", &["--json"]));
    assert_eq!(v["text_bytes"].as_u64(), Some(3));
    assert_eq!(v["token_count"].as_u64(), Some(3));
    assert_eq!(v["decoded"].as_str(), Some("a\u{0}b"));
}

// ===== 4. 切り詰めた GGUF でパニックしない =====

#[test]
fn truncated_gguf_never_panics_at_any_offset() {
    let td = TempDir::new("trunc");
    let src = full_byte_gguf();
    let p = td.join("t.gguf");

    // ヘッダ / メタデータは先頭 400 B 強に収まる。そこは 1 バイト刻み、
    // データ部 (ゼロ埋め) は粗く刻んで、境界の取りこぼしを減らす。
    let mut offsets: Vec<usize> = (0..=src.len().min(512)).collect();
    let mut n = 512 + 37;
    while n < src.len() {
        offsets.push(n);
        n += 37;
    }
    offsets.push(src.len());

    for n in offsets {
        std::fs::write(&p, &src[..n]).expect("write truncated fixture");
        let out = run_text(&p, "ab", &[]);
        let code = out.status.code();
        let err = stderr_of(&out);
        assert!(
            code == Some(0) || code == Some(3),
            "truncated at {n}/{len}: exit {:?}, stderr={err}",
            code,
            len = src.len()
        );
        assert!(
            !err.contains("panicked"),
            "truncated at {n}/{} panicked: {err}",
            src.len()
        );
        if code == Some(3) {
            assert!(out.stdout.is_empty(), "load error wrote stdout at {n}");
            assert!(
                err.starts_with(STDERR_PREFIX) && err.lines().count() == 1,
                "truncated at {n}: diagnostic is not one prefixed line: {err}"
            );
        }
    }
}

#[test]
fn corrupt_and_empty_files_are_clean_exit_3() {
    let td = TempDir::new("corrupt");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty.gguf", Vec::new()),
        ("magic.gguf", b"GGUF".to_vec()),
        ("badmagic.gguf", 0xdead_beefu32.to_le_bytes().to_vec()),
        ("garbage.gguf", vec![0xff; 64]),
    ];
    for (name, bytes) in cases {
        td.write(name, &bytes);
        let out = run_text(&td.join(name), "ab", &[]);
        assert_eq!(
            out.status.code(),
            Some(3),
            "{name}: stderr={}",
            stderr_of(&out)
        );
        assert!(out.stdout.is_empty(), "{name}: stdout must stay empty");
        let e = stderr_of(&out);
        assert!(e.starts_with(STDERR_PREFIX), "{name}: {e}");
        assert_eq!(e.lines().count(), 1, "{name}: one line: {e}");
        assert!(!e.contains("panicked"), "{name}: {e}");
    }
}

// ===== 5. `.gguf` 名のディレクトリ / 壊れた symlink を拾わない =====

#[test]
fn gguf_named_directory_and_dangling_symlink_are_skipped() {
    let td = TempDir::new("nondir");
    td.write("m.gguf", &full_byte_gguf());
    std::fs::create_dir_all(td.join("cache.gguf")).expect("mkdir cache.gguf");
    std::os::unix::fs::symlink(td.join("missing-target"), td.join("dangling.gguf"))
        .expect("symlink");

    let out = run_ok(td.as_path(), "ab", &["--json"]);
    let v = json_of(&out);
    let gguf = v["gguf"].as_array().expect("gguf array");
    assert_eq!(gguf.len(), 1, "only the regular file: {v}");
    let only = gguf[0].as_str().expect("path");
    assert!(only.ends_with("m.gguf"), "{only}");
    assert_eq!(v["token_count"].as_u64(), Some(2));
}

#[test]
fn symlink_to_a_real_gguf_is_followed() {
    let td = TempDir::new("symlink");
    let real = td.write("real.gguf", &full_byte_gguf());
    let link_dir = td.join("links");
    std::fs::create_dir_all(&link_dir).expect("mkdir links");
    std::os::unix::fs::symlink(&real, link_dir.join("alias.gguf")).expect("symlink");

    let v = json_of(&run_ok(&link_dir, "ab", &["--json"]));
    assert_eq!(v["token_count"].as_u64(), Some(2));
    assert_eq!(v["gguf"].as_array().map(|a| a.len()), Some(1));
}

// ===== 6. 読めないパス / 不正フラグ =====

#[test]
fn unreadable_directory_and_file_are_clean_exit_3() {
    let td = TempDir::new("perm");
    let locked = td.join("locked");
    std::fs::create_dir_all(&locked).expect("mkdir locked");
    std::fs::write(locked.join("m.gguf"), full_byte_gguf()).expect("write in locked");
    // root で走ると chmod 000 でも読めてしまうので、その場合は契約を試さない。
    if std::fs::read_dir(&locked).is_err() {
        let _g = chmod(&locked, 0o000);
        let out = run_text(&locked, "ab", &[]);
        assert_eq!(out.status.code(), Some(3), "stderr={}", stderr_of(&out));
        assert!(out.stdout.is_empty());
        let e = stderr_of(&out);
        assert!(e.starts_with(STDERR_PREFIX), "{e}");
        assert!(e.contains("読めない"), "{e}");
        assert!(!e.contains("panicked"), "{e}");
    }

    let unreadable = td.write("u.gguf", &full_byte_gguf());
    let guard = chmod(&unreadable, 0o000);
    if std::fs::File::open(&unreadable).is_err() {
        let out = run_text(&unreadable, "ab", &[]);
        assert_eq!(out.status.code(), Some(3), "stderr={}", stderr_of(&out));
        assert!(out.stdout.is_empty());
        let e = stderr_of(&out);
        assert!(e.starts_with(STDERR_PREFIX), "{e}");
        assert!(!e.contains("panicked"), "{e}");
    }
    drop(guard);
}

#[test]
fn missing_and_non_gguf_paths_are_clean_exit_3() {
    let td = TempDir::new("missing");
    let missing = td.join("nope-1856");
    let out = run_text(&missing, "ab", &[]);
    assert_eq!(out.status.code(), Some(3));
    assert!(out.stdout.is_empty());
    let e = stderr_of(&out);
    assert!(
        e.starts_with(STDERR_PREFIX) && e.lines().count() == 1,
        "{e}"
    );
    assert!(e.contains("存在しない"), "{e}");

    td.write("readme.txt", b"not a model");
    let out = run_text(td.as_path(), "ab", &[]);
    assert_eq!(out.status.code(), Some(3));
    assert!(stderr_of(&out).contains(".gguf"), "{}", stderr_of(&out));
}

#[test]
fn invalid_flags_and_paths_exit_2_without_stdout() {
    let cases: &[(&[&str], &str)] = &[
        (
            &[
                "tokenize",
                "--dir",
                "/nonexistent-1856",
                "--text",
                "a",
                "--bogus-1856",
            ],
            "unexpected argument",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "/nonexistent-1856",
                "--text",
                "a",
                "--json=1",
            ],
            "unexpected value",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "/nonexistent-1856",
                "--text",
                "a",
                "extra",
            ],
            "unexpected argument",
        ),
        (&["tokenize", "--dir"], "a value is required"),
        (&["tokenize"], "required arguments were not provided"),
        (
            &[
                "tokenize",
                "--dir",
                "/nonexistent-1856",
                "--text",
                "a",
                "--stdin",
            ],
            "cannot be used with",
        ),
    ];
    for (args, needle) in cases {
        let out = denno().args(*args).output().expect("run denno");
        let shown = args.join(" ");
        assert_eq!(
            out.status.code(),
            Some(2),
            "`denno {shown}`: stderr={}",
            stderr_of(&out)
        );
        assert!(
            out.stdout.is_empty(),
            "`denno {shown}` wrote stdout: {}",
            stdout_of(&out)
        );
        let e = stderr_of(&out);
        assert!(e.contains("error:"), "`denno {shown}`: {e}");
        assert!(e.contains(needle), "`denno {shown}` lacks {needle:?}: {e}");
        assert!(!e.contains("panicked"), "`denno {shown}`: {e}");
    }

    // clap を通った後の使い方エラー (run 由来) も 2 で、`error:` は付かない。
    let out = denno()
        .args(["tokenize", "--dir", "/nonexistent-1856", "--system", "s"])
        .output()
        .expect("run denno");
    assert_eq!(out.status.code(), Some(2), "stderr={}", stderr_of(&out));
    assert!(out.stdout.is_empty());
    let e = stderr_of(&out);
    assert!(
        e.starts_with(STDERR_PREFIX) && e.lines().count() == 1,
        "{e}"
    );
    assert!(e.contains("--user"), "{e}");
    assert!(!e.contains("panicked"), "{e}");
}

#[test]
fn chat_mode_without_template_is_exit_3_not_a_panic() {
    let td = TempDir::new("notpl");
    td.write("m.gguf", &full_byte_gguf());
    let out = denno()
        .arg("tokenize")
        .arg("--dir")
        .arg(td.as_path())
        .arg("--user")
        .arg("hi")
        .output()
        .expect("run denno");
    assert_eq!(out.status.code(), Some(3), "stderr={}", stderr_of(&out));
    assert!(out.stdout.is_empty());
    let e = stderr_of(&out);
    assert!(
        e.starts_with(STDERR_PREFIX) && e.lines().count() == 1,
        "{e}"
    );
    assert!(e.contains("chat_template"), "{e}");
    assert!(!e.contains("panicked"), "{e}");
}

// ===== 7. 一時ディレクトリを汚さない =====

fn entries(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[test]
fn successful_and_failing_runs_leave_no_stray_files() {
    let td = TempDir::new("clean");
    td.write("m.gguf", &full_byte_gguf());
    let before = entries(td.as_path());
    assert_eq!(before, vec!["m.gguf".to_string()]);

    let _ = run_ok(td.as_path(), "hello こんにちは 🙂", &["--json"]);
    let _ = run_ok(td.as_path(), "", &[]);
    let _ = run_text(&td.join("nope-1856"), "a", &[]);
    let _ = run_stdin(td.as_path(), b"stdin text", &["--json"]);
    let _ = run_text(&td.join("m.gguf"), "a", &[]);

    assert_eq!(
        entries(td.as_path()),
        before,
        "tokenize must not create files next to the model"
    );
}
