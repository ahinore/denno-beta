//! task 4409: `.gguf` 拡張子の大文字小文字を CLI 全体で統一したことの回帰試験。
//!
//! 以前は `main.rs::find_gguf` (`info`) だけが ASCII 大小無視で、`doctor` /
//! `serve_flash` / `tokenize` は小文字 `"gguf"` の完全一致だった。`.GGUF` を
//! 置くと `info` だけが認識し、`doctor` は 0 シャード、`serve-flash` /
//! `tokenize` は見つけられない、という食い違いになる。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を tempdir 上で起動する。GPU も
//! ネットワークも使わない。すべて決定的。

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// tempdir / プロセス起動
// ---------------------------------------------------------------------------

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
            "denno4409_{}_{}_{}_{}",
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

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run(dir: &Path, list: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(dir);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.args(list.iter().map(OsStr::new));
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn parse_json(o: &Output) -> serde_json::Value {
    let s = stdout(o);
    serde_json::from_str(&s).unwrap_or_else(|e| {
        panic!(
            "stdout is not a single valid JSON document: {e}\n--- stdout ---\n{s}\n--- stderr ---\n{}",
            stderr(o)
        )
    })
}

fn assert_no_panic(o: &Output, what: &str) {
    assert_ne!(
        o.status.code(),
        Some(101),
        "{what}: panicked (exit 101)\nstderr:\n{}",
        stderr(o)
    );
    assert!(
        !stderr(o).contains("panicked at"),
        "{what}: panic in stderr:\n{}",
        stderr(o)
    );
}

fn line_value(text: &str, key: &str) -> String {
    text.lines()
        .find_map(|l| l.strip_prefix(key))
        .map(|v| v.trim().to_string())
        .unwrap_or_else(|| panic!("line {key:?} missing in:\n{text}"))
}

// ---------------------------------------------------------------------------
// 合成 GGUF
// ---------------------------------------------------------------------------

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

/// ヘッダだけで tensor 0 / kv 0 の妥当な GGUF (`inspect` が成功する最小形)。
fn valid_min_gguf() -> Vec<u8> {
    gguf_bytes(&[], &[], 0)
}

/// `denno info` が config.json 無しで次元を読める GGUF。
fn dims_gguf() -> Vec<u8> {
    let tokens = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen3")),
        ("qwen3.block_count", Kv::U32(5)),
        ("qwen3.embedding_length", Kv::U32(64)),
        ("qwen3.context_length", Kv::U32(2048)),
        ("tokenizer.ggml.tokens", Kv::StrArr(&tokens)),
    ];
    gguf_bytes(&kvs, &[], 0)
}

/// GPT-2 / llama.cpp の byte -> unicode 写像 (全 256 バイト)。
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

/// トークナイザ・メタデータ一式を持つ GGUF。
fn tokenizer_gguf(tokens: &[String], merges: &[String], special: &[&str]) -> Vec<u8> {
    let types: Vec<u32> = tokens
        .iter()
        .map(|t| if special.iter().any(|s| s == t) { 3 } else { 1 })
        .collect();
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
    gguf_bytes(&kvs, &tensors, 0)
}

/// `ab` の 1 トークン (merge) + ASCII の単独 2 トークン。
fn ascii_fixture() -> Vec<u8> {
    let map = byte_level_map();
    let tokens = vec![
        "<|im_end|>".to_string(),
        bl("a", &map),
        bl("b", &map),
        bl("ab", &map),
    ];
    let merges = vec![format!("{} {}", bl("a", &map), bl("b", &map))];
    tokenizer_gguf(&tokens, &merges, &["<|im_end|>"])
}

// ---------------------------------------------------------------------------
// 1. info: 単一ファイルの大小 / 混在
// ---------------------------------------------------------------------------

#[test]
fn info_discovers_uppercase_single_file() {
    let td = TempDir::new("info_upper");
    td.write("model.GGUF", &dims_gguf());
    let o = run(td.as_path(), &["info", td.as_path().to_str().unwrap()]);
    assert_no_panic(&o, "info .GGUF");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let t = stdout(&o);
    assert_eq!(line_value(&t, "layers:"), "5");
    assert_eq!(line_value(&t, "hidden:"), "64");
    assert_eq!(line_value(&t, "vocab:"), "3");
    assert_eq!(line_value(&t, "context:"), "2048");
    // GGUF が認識されている = quant 行が出る (壊れた/0 テンソルは "?")。
    assert_eq!(line_value(&t, "quant:"), "?");
}

#[test]
fn info_discovers_mixed_case_single_file() {
    let td = TempDir::new("info_mixed");
    td.write("model.Gguf", &dims_gguf());
    let o = run(td.as_path(), &["info", td.as_path().to_str().unwrap()]);
    assert_no_panic(&o, "info .Gguf");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(line_value(&stdout(&o), "layers:"), "5");
}

// ---------------------------------------------------------------------------
// 2. doctor: 大文字シャードの探索 / 欠け / 重複 / 非 GGUF 兄弟
// ---------------------------------------------------------------------------

fn shard_names(v: &serde_json::Value) -> Vec<String> {
    v["model"]["shards"]
        .as_array()
        .expect("model.shards array")
        .iter()
        .map(|s| s["name"].as_str().expect("name").to_string())
        .collect()
}

#[test]
fn doctor_json_discovers_uppercase_shards_and_reports_missing() {
    let td = TempDir::new("doc_missing");
    td.write("m-00001-of-00003.GGUF", b"aaa");
    td.write("m-00003-of-00003.Gguf", b"ccc");
    let dir = td.as_path().to_str().unwrap();
    let o = run(td.as_path(), &["doctor", "--json", "--dir", dir]);
    assert_no_panic(&o, "doctor uppercase missing");
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    let v = parse_json(&o);
    assert_eq!(
        shard_names(&v),
        vec!["m-00001-of-00003.GGUF", "m-00003-of-00003.Gguf"]
    );
    assert_eq!(v["model"]["expected_shards"], 3);
    assert_eq!(v["model"]["missing_shards"], serde_json::json!(["00002"]));
    assert_eq!(v["model"]["ok"], false);
}

#[test]
fn doctor_json_uppercase_complete_split_is_ok() {
    let td = TempDir::new("doc_ok");
    td.write("m-00001-of-00002.GGUF", b"abc");
    td.write("m-00002-of-00002.GGUF", b"de");
    let dir = td.as_path().to_str().unwrap();
    let o = run(td.as_path(), &["doctor", "--json", "--dir", dir]);
    assert_no_panic(&o, "doctor uppercase ok");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let v = parse_json(&o);
    assert_eq!(v["model"]["expected_shards"], 2);
    assert_eq!(v["model"]["missing_shards"], serde_json::json!([]));
    assert_eq!(v["model"]["ok"], true);
    assert_eq!(v["model"]["total_bytes"], 5);
}

#[test]
fn doctor_ignores_non_gguf_siblings() {
    let td = TempDir::new("doc_siblings");
    td.write("m-00001-of-00002.GGUF", b"abc");
    td.write("m-00002-of-00002.GGUF", b"de");
    td.write("m-00001-of-00002.gguf.bak", b"backup");
    td.write("notes.json", b"{}");
    td.write("weights.bin", b"bin");
    let dir = td.as_path().to_str().unwrap();
    let o = run(td.as_path(), &["doctor", "--json", "--dir", dir]);
    assert_no_panic(&o, "doctor siblings");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let v = parse_json(&o);
    assert_eq!(
        shard_names(&v),
        vec!["m-00001-of-00002.GGUF", "m-00002-of-00002.GGUF"]
    );
    assert_eq!(v["model"]["ok"], true);
}

#[test]
fn doctor_duplicate_shard_indices_do_not_panic() {
    let td = TempDir::new("doc_dup");
    td.write("a-00001-of-00003.GGUF", b"a");
    td.write("b-00001-of-00003.GGUF", b"b");
    let dir = td.as_path().to_str().unwrap();
    let o = run(td.as_path(), &["doctor", "--json", "--dir", dir]);
    assert_no_panic(&o, "doctor duplicate indices");
    // 同じ index が 2 本あっても panic せず、欠けの集計だけが残る。
    let v = parse_json(&o);
    assert_eq!(v["model"]["expected_shards"], 3);
    assert_eq!(
        v["model"]["missing_shards"],
        serde_json::json!(["00002", "00003"])
    );
    assert_eq!(shard_names(&v).len(), 2);
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
}

#[test]
fn doctor_text_reports_uppercase_zero_byte_shard() {
    let td = TempDir::new("doc_zero");
    td.write("m-00001-of-00001.GGUF", b"");
    let dir = td.as_path().to_str().unwrap();
    let o = run(td.as_path(), &["doctor", "--dir", dir]);
    assert_no_panic(&o, "doctor uppercase zero");
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert!(
        stderr(&o).contains("0 バイト 1"),
        "uppercase zero-byte shard must be reported\nstderr:\n{}",
        stderr(&o)
    );
}

// ---------------------------------------------------------------------------
// 3. inspect: 大文字ファイルを直接開ける
// ---------------------------------------------------------------------------

#[test]
fn inspect_uppercase_single_file_succeeds() {
    let td = TempDir::new("insp_upper");
    let p = td.write("model.GGUF", &valid_min_gguf());
    let o = run(td.as_path(), &["inspect", p.to_str().unwrap(), "--json"]);
    assert_no_panic(&o, "inspect .GGUF");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let v = parse_json(&o);
    assert_eq!(v["gguf_version"], 3);
}

#[test]
fn inspect_uppercase_split_part_succeeds() {
    let td = TempDir::new("insp_split");
    let p = td.write("m-00001-of-00002.GGUF", &valid_min_gguf());
    let o = run(td.as_path(), &["inspect", p.to_str().unwrap()]);
    assert_no_panic(&o, "inspect split .GGUF");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert!(stdout(&o).contains("gguf version: 3"), "{}", stdout(&o));
}

// ---------------------------------------------------------------------------
// 4. tokenize: 大文字ディレクトリを解決する
// ---------------------------------------------------------------------------

#[test]
fn tokenize_discovers_uppercase_single_file() {
    let td = TempDir::new("tok_upper");
    td.write("model.GGUF", &ascii_fixture());
    let dir = td.as_path().to_str().unwrap();
    let o = run(
        td.as_path(),
        &["tokenize", "--dir", dir, "--text", "ab", "--json"],
    );
    assert_no_panic(&o, "tokenize .GGUF");
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let v = parse_json(&o);
    assert_eq!(v["token_count"], 1);
    assert_eq!(v["tokens"][0]["piece"], "ab");
    assert_eq!(v["decoded"], "ab");
    assert_eq!(v["gguf"].as_array().expect("gguf array").len(), 1);
}

#[test]
fn tokenize_resolves_uppercase_split_dir_before_opening() {
    let td = TempDir::new("tok_split");
    // 中身は不正だが「見つかった」ことが分かる経路まで進めばよい。
    td.write("m-00001-of-00003.GGUF", b"GGUF");
    td.write("m-00003-of-00003.Gguf", b"GGUF");
    let dir = td.as_path().to_str().unwrap();
    let o = run(td.as_path(), &["tokenize", "--dir", dir, "--text", "a"]);
    assert_no_panic(&o, "tokenize split .GGUF");
    assert_eq!(o.status.code(), Some(3), "{}", stderr(&o));
    let err = stderr(&o);
    assert!(
        !err.contains("1 本も無い"),
        "uppercase shards were not discovered:\n{err}"
    );
    assert!(
        err.contains("GGUF"),
        "failure must explain the GGUF load path:\n{err}"
    );
}
