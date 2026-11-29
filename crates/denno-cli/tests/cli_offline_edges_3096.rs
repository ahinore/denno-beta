//! task 3096: オフライン系サブコマンド (`info` / `tokenize` / `bench`) の
//! 「境界の入力」と JSON 出力の決定性を固定する。
//!
//! CPU のみ。GPU / ネットワーク / 実モデルには触れない。GGUF はこのファイル内で
//! 合成し、実バイナリ (`CARGO_BIN_EXE_denno`) を隔離した cwd / `HOME` / 空の
//! 環境で起動して確かめる。
//!
//! 既存の試験との分担 (重複を避ける):
//! - `offline_cli_edge_1629` / `info_inspect_1631`: `info` の基本契約と config と
//!   GGUF のマージ規則。
//! - `cli_tokenize_errors_2569` / `tokenize_audit_1856`: `tokenize` の読めない
//!   入力と JSON スキーマ。
//! - `cli_bench_inspect_edges_2704` / `cli_bench_edge_2359`: `bench` の引数検証と
//!   `--compare` の判定。
//!
//! ここで足すのは:
//! 1. `info` の非 UTF-8 パス引数 (clap が終了コード 2 で拒否) / 0 バイトの
//!    `config.json` (GGUF へ落ちる) / 0 バイトと切り詰めた GGUF (quant は `?`)。
//! 2. `info` の出力が 2 回でバイト同一で、cwd / `HOME` に何も作らない。
//! 3. `tokenize` の JSON 出力が 2 回でバイト同一・キー順固定で、`--text` の
//!    テキスト出力とトークン数/id が一致する。壊れたパートが 1 本でもある
//!    ディレクトリは終了コード 3。
//! 4. `bench --help` は 2 回でバイト同一の終了コード 0。疎通不能な URL は
//!    事前疎通で即終了コード 1 になり、`--json` の出力ファイルを残さない。
//!    `--compare-json` の書き込み先が無いときは終了コード 1 で、`.tmp` を
//!    残さない。

use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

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
            "denno3096_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn mkdir(&self, rel: &str) -> PathBuf {
        let p = self.path.join(rel);
        std::fs::create_dir_all(&p).expect("create dir");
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

// ===== 合成 GGUF =====

enum Kv {
    Str(String),
    U32(u32),
    StrArr(Vec<String>),
    U32Arr(Vec<u32>),
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const T_F32: u32 = 0;
const T_Q8_0: u32 = 8;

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
                for it in items {
                    w_str(&mut b, it);
                }
            }
            Kv::U32Arr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_U32.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items {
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

/// byte-level BPE (gpt2) の byte → unicode 写像。全 256 バイト。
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

/// `info` 用のフィクスチャ: 次元 4 つ + テンソル 2 本 (Q8_0 が支配的)。
fn info_fixture() -> Vec<u8> {
    let tokens: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen4exp".to_string())),
        ("qwen4exp.block_count", Kv::U32(4)),
        ("qwen4exp.embedding_length", Kv::U32(64)),
        ("qwen4exp.context_length", Kv::U32(1024)),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
    ];
    let tensors: Vec<TensorSpec> = vec![
        ("token_embd.weight", vec![64, 3], T_F32, 0),
        ("blk.0.attn_q.weight", vec![64, 2], T_Q8_0, 1280),
    ];
    gguf_bytes(&kvs, &tensors, 0)
}

/// `tokenize` 用のフィクスチャ: 語彙 {a, b, ab} + merge ("a b")。`"ab"` は 1 トークン。
fn tokenizer_fixture() -> Vec<u8> {
    let map = byte_level_map();
    let tokens = vec![bl("a", &map), bl("b", &map), bl("ab", &map)];
    let merges = vec![format!("{} {}", bl("a", &map), bl("b", &map))];
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen4exp".to_string())),
        ("tokenizer.ggml.model", Kv::Str("gpt2".to_string())),
        ("tokenizer.ggml.pre", Kv::Str("qwen35".to_string())),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
        ("tokenizer.ggml.merges", Kv::StrArr(merges)),
        ("tokenizer.ggml.token_type", Kv::U32Arr(vec![1, 1, 1])),
        ("tokenizer.ggml.bos_token_id", Kv::U32(0)),
        ("tokenizer.ggml.eos_token_id", Kv::U32(1)),
    ];
    let tensors: Vec<TensorSpec> = vec![("token_embd.weight", vec![8, 3], T_F32, 0)];
    gguf_bytes(&kvs, &tensors, 0)
}

// ===== 隔離した実行環境 =====

fn isolated(cwd: &Path, home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(cwd);
    cmd.env_clear();
    cmd.env("HOME", home);
    cmd.env("USERPROFILE", home);
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("LANG", "C");
    cmd.env("LC_ALL", "C");
    cmd
}

fn run(cwd: &Path, home: &Path, args: &[&str]) -> Output {
    isolated(cwd, home)
        .args(args)
        .output()
        .expect("spawn denno")
}

fn stdout_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_no_panic(o: &Output, tag: &str) {
    let e = stderr_of(o);
    assert!(!e.contains("panicked"), "{tag}: panic の痕跡:\n{e}");
    assert!(
        !e.contains("RUST_BACKTRACE"),
        "{tag}: バックトレース要求の痕跡:\n{e}"
    );
}

fn assert_dir_empty(p: &Path, tag: &str) {
    let names: Vec<String> = std::fs::read_dir(p)
        .expect("read_dir")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(names.is_empty(), "{tag}: ファイルが作られた: {names:?}");
}

/// pretty 出力の行頭 2 空白からトップレベルのキー順を拾う
/// (`serde_json::Value` はキーを辞書順に並べるので、宣言順は生テキストで見る)。
fn top_level_key_order(raw: &str) -> Vec<String> {
    raw.lines()
        .filter_map(|l| {
            let rest = l.strip_prefix("  \"")?;
            let (k, _) = rest.split_once("\":")?;
            Some(k.to_string())
        })
        .collect()
}

/// JSON テキストの最初のキーが `key` であること (空白を無視して比較)。
fn stdout_starts_with_first_key(raw: &[u8], key: &str) -> bool {
    let text = String::from_utf8_lossy(raw);
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    compact.starts_with(&format!("{{\"{key}\":"))
}

/// `label: value` 形式の 1 行を拾う (行頭ラベルは空白詰めされている)。
fn value_of(text: &str, label: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        if k.trim() == label {
            Some(v.trim().to_string())
        } else {
            None
        }
    })
}

// ===========================================================================
// 1. info: 壊れた / 特殊な入力
// ===========================================================================

#[test]
fn info_missing_file_and_empty_dir_fail_cleanly() {
    let t = TempDir::new("info_bad");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    t.write("plain.txt", b"hello");

    let missing = t.as_path().join("nope");
    let missing_s = missing.to_str().expect("utf8").to_string();
    let file_s = t.as_path().join("plain.txt");
    let file_s = file_s.to_str().expect("utf8").to_string();
    let empty = t.mkdir("empty");
    let empty_s = empty.to_str().expect("utf8").to_string();

    for (arg, needle, tag) in [
        (missing_s.as_str(), "not cached", "missing"),
        (file_s.as_str(), "not cached", "regular-file"),
        (empty_s.as_str(), "config.json", "empty-dir"),
    ] {
        let o = run(&cwd, &home, &["info", arg]);
        assert_eq!(o.status.code(), Some(1), "{tag}: stderr:\n{}", stderr_of(&o));
        assert!(o.stdout.is_empty(), "{tag}: stdout は空であるべき");
        let e = stderr_of(&o);
        assert!(e.contains(needle), "{tag}: {needle:?} が無い:\n{e}");
        assert!(e.contains("Error:"), "{tag}: Error: 行が無い:\n{e}");
        assert_no_panic(&o, tag);
    }
}

#[test]
fn info_rejects_non_utf8_argument_with_usage_exit_2() {
    let t = TempDir::new("info_nonutf8");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");

    // `info` の repo は String なので clap が非 UTF-8 を拒否する
    // (`tokenize --dir` の PathBuf と違い、パスとして開こうとしない)。
    let bad = OsStr::from_bytes(b"bad\xff\xfe-name");
    let o = isolated(&cwd, &home)
        .arg("info")
        .arg(bad)
        .output()
        .expect("spawn denno info");

    assert_eq!(o.status.code(), Some(2), "stderr:\n{}", stderr_of(&o));
    assert!(o.stdout.is_empty(), "stdout は空であるべき");
    let e = stderr_of(&o);
    assert!(e.contains("invalid UTF-8"), "診断が変わった:\n{e}");
    assert_no_panic(&o, "non-utf8 arg");
    // cwd / HOME に副作用が無い。
    assert_dir_empty(&cwd, "cwd");
    assert_dir_empty(&home, "home");
}

#[test]
fn info_zero_byte_config_json_falls_back_to_gguf_metadata() {
    let t = TempDir::new("info_emptycfg");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let model = t.mkdir("model");
    std::fs::write(model.join("config.json"), b"").expect("empty config");
    std::fs::write(model.join("model.gguf"), info_fixture()).expect("gguf");

    let model_s = model.to_str().expect("utf8").to_string();
    let o = run(&cwd, &home, &["info", &model_s]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr_of(&o));
    let text = stdout_of(&o);

    // 0 バイトの config.json は読めないので GGUF の次元へ落ちる。
    assert_eq!(value_of(&text, "family"), Some("?".to_string()), "{text}");
    assert_eq!(value_of(&text, "layers"), Some("4".to_string()), "{text}");
    assert_eq!(value_of(&text, "hidden"), Some("64".to_string()), "{text}");
    assert_eq!(value_of(&text, "vocab"), Some("3".to_string()), "{text}");
    assert_eq!(value_of(&text, "context"), Some("1024".to_string()), "{text}");
    assert_eq!(value_of(&text, "quant"), Some("Q8_0 (8)".to_string()), "{text}");
    assert_eq!(
        value_of(&text, "quant_method"),
        Some("none".to_string()),
        "{text}"
    );
    assert_no_panic(&o, "empty config");
    assert_dir_empty(&cwd, "cwd");
}

#[test]
fn info_zero_byte_gguf_without_config_fails_cleanly() {
    let t = TempDir::new("info_zero_gguf");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let model = t.mkdir("model");
    std::fs::write(model.join("model.gguf"), b"").expect("empty gguf");

    let model_s = model.to_str().expect("utf8").to_string();
    let o = run(&cwd, &home, &["info", &model_s]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr_of(&o));
    assert!(o.stdout.is_empty(), "stdout は空であるべき:\n{}", stdout_of(&o));
    let e = stderr_of(&o);
    // 0 バイト GGUF から次元は取れないので config.json のエラーが残る。
    assert!(e.contains("config.json"), "診断が変わった:\n{e}");
    assert_no_panic(&o, "zero-byte gguf");
}

#[test]
fn info_truncated_gguf_with_valid_config_reports_unknown_quant() {
    let t = TempDir::new("info_trunc");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let model = t.mkdir("model");
    std::fs::write(
        model.join("config.json"),
        br#"{"model_type":"qwen3","num_hidden_layers":12,"hidden_size":64}"#,
    )
    .expect("config");
    // magic だけ (ヘッダの途中で切れている)。config.json があるので info は成功し、
    // quant 行だけが `?` になる (事実として型を出さない)。
    std::fs::write(model.join("model.gguf"), &info_fixture()[..16]).expect("truncated gguf");

    let model_s = model.to_str().expect("utf8").to_string();
    let o = run(&cwd, &home, &["info", &model_s]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr_of(&o));
    let text = stdout_of(&o);
    assert_eq!(value_of(&text, "family"), Some("qwen3".to_string()), "{text}");
    assert_eq!(value_of(&text, "layers"), Some("12".to_string()), "{text}");
    assert_eq!(value_of(&text, "hidden"), Some("64".to_string()), "{text}");
    // GGUF の語彙は読めないので `?` (config に vocab は無い)。
    assert_eq!(value_of(&text, "vocab"), Some("?".to_string()), "{text}");
    assert_eq!(value_of(&text, "quant"), Some("?".to_string()), "{text}");
    assert_no_panic(&o, "truncated gguf");
}

#[test]
fn info_output_is_byte_identical_across_runs_and_leaves_no_files() {
    let t = TempDir::new("info_det");
    let model = t.mkdir("model");
    std::fs::write(
        model.join("config.json"),
        br#"{"model_type":"qwen3","num_hidden_layers":12}"#,
    )
    .expect("config");
    std::fs::write(model.join("model.gguf"), info_fixture()).expect("gguf");
    let model_s = model.to_str().expect("utf8").to_string();

    let cwd_a = t.mkdir("cwd_a");
    let cwd_b = t.mkdir("cwd_b");
    let home_a = t.mkdir("home_a");
    let home_b = t.mkdir("home_b");

    let a = run(&cwd_a, &home_a, &["info", &model_s]);
    let b = run(&cwd_b, &home_b, &["info", &model_s]);
    assert_eq!(a.status.code(), Some(0), "stderr:\n{}", stderr_of(&a));
    assert_eq!(b.status.code(), Some(0), "stderr:\n{}", stderr_of(&b));
    assert_eq!(
        stdout_of(&a),
        stdout_of(&b),
        "info の 2 回の stdout が違う"
    );
    assert_dir_empty(&cwd_a, "cwd_a");
    assert_dir_empty(&cwd_b, "cwd_b");
    assert_dir_empty(&home_a, "home_a");
    assert_dir_empty(&home_b, "home_b");
}

// ===========================================================================
// 2. tokenize: JSON の決定性と壊れたパート
// ===========================================================================

#[test]
fn tokenize_json_is_byte_identical_and_key_order_is_fixed() {
    let t = TempDir::new("tok_json");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let gguf = t.write("m.gguf", &tokenizer_fixture());
    let gguf_s = gguf.to_str().expect("utf8").to_string();

    let a = run(
        &cwd,
        &home,
        &["tokenize", "--dir", &gguf_s, "--text", "ab", "--json"],
    );
    let b = run(
        &cwd,
        &home,
        &["tokenize", "--dir", &gguf_s, "--text", "ab", "--json"],
    );
    assert_eq!(a.status.code(), Some(0), "stderr:\n{}", stderr_of(&a));
    assert_eq!(b.status.code(), Some(0), "stderr:\n{}", stderr_of(&b));
    assert_eq!(a.stdout, b.stdout, "JSON が 2 回でバイト単位に違う");

    let v: serde_json::Value = serde_json::from_slice(&a.stdout).expect("json");
    // トップレベルは構造体の宣言順で書かれる (`serde_json::Value` に解くと
    // キーが辞書順に並ぶので、生テキストの行頭 2 空白から順序を拾う)。
    assert_eq!(
        top_level_key_order(&stdout_of(&a)),
        vec![
            "dir",
            "gguf",
            "vocab_size",
            "bos",
            "eos",
            "text_bytes",
            "text_chars",
            "token_count",
            "tokens",
            "decoded"
        ],
        "トップレベルのキー順が変わった"
    );
    // `--text` では `chat` キー自体を出さない (既存の互換)。
    assert!(v.get("chat").is_none(), "chat キーが混ざった: {v}");
    assert_eq!(v["token_count"], serde_json::json!(1));
    assert_eq!(v["decoded"], serde_json::json!("ab"));
    let tok = &v["tokens"][0];
    let tkeys: Vec<&str> = tok
        .as_object()
        .expect("token object")
        .keys()
        .map(|k| k.as_str())
        .collect();
    assert_eq!(tkeys, vec!["id", "piece", "raw"], "token のキー順が変わった");
    assert_eq!(tok["id"], serde_json::json!(2));
    assert_eq!(tok["piece"], serde_json::json!("ab"));

    // テキスト出力とも一致する (同じ入力で同じ id / 件数)。
    let text = run(&cwd, &home, &["tokenize", "--dir", &gguf_s, "--text", "ab"]);
    assert_eq!(text.status.code(), Some(0), "stderr:\n{}", stderr_of(&text));
    let text = stdout_of(&text);
    assert!(text.contains("tokens: 1"), "{text}");
    // 1 行 1 トークン: `  <index>  <id>  "<piece>"` の形で id 2 / piece "ab"。
    assert!(
        text.lines()
            .any(|l| l.trim_start().starts_with("0 ") && l.contains(" 2 ") && l.contains("\"ab\"")),
        "id 2 のトークン行が無い:\n{text}"
    );
    assert_no_panic(&a, "tokenize json");
    assert_dir_empty(&cwd, "cwd");
}

#[test]
fn tokenize_zero_byte_and_truncated_gguf_exit_3_without_stdout() {
    let t = TempDir::new("tok_bad");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let full = tokenizer_fixture();

    t.write("empty.gguf", b"");
    t.write("cut.gguf", &full[..16]);

    for name in ["empty.gguf", "cut.gguf"] {
        let p = t.as_path().join(name);
        let p_s = p.to_str().expect("utf8").to_string();
        let o = run(&cwd, &home, &["tokenize", "--dir", &p_s, "--text", "a"]);
        assert_eq!(o.status.code(), Some(3), "{name}: stderr:\n{}", stderr_of(&o));
        assert!(o.stdout.is_empty(), "{name}: stdout は空であるべき");
        let e = stderr_of(&o);
        assert!(
            e.starts_with("denno tokenize: "),
            "{name}: 1 行診断の前置きが無い:\n{e}"
        );
        assert_no_panic(&o, name);
    }
}

#[test]
fn tokenize_directory_with_one_unreadable_part_is_a_load_error() {
    let t = TempDir::new("tok_split");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let dir = t.mkdir("split");
    let full = tokenizer_fixture();
    // 名前順で先に来るパートを壊す。分割 GGUF は全パートが読める前提なので、
    // 1 本でも壊れていればモデル全体を開けない (部分的に読んで数えない)。
    std::fs::write(dir.join("a.gguf"), &full[..16]).expect("cut part");
    std::fs::write(dir.join("b.gguf"), &full).expect("full part");
    let dir_s = dir.to_str().expect("utf8").to_string();

    let o = run(&cwd, &home, &["tokenize", "--dir", &dir_s, "--text", "a"]);
    assert_eq!(o.status.code(), Some(3), "stderr:\n{}", stderr_of(&o));
    assert!(o.stdout.is_empty(), "stdout は空であるべき");
    let e = stderr_of(&o);
    assert!(e.contains("GGUF を開けない"), "診断が変わった:\n{e}");
    assert_no_panic(&o, "split with broken part");
}

// ===========================================================================
// 3. bench: help / 疎通不能 / 書き込み先の失敗
// ===========================================================================

#[test]
fn bench_help_is_byte_identical_and_exits_zero() {
    let t = TempDir::new("bench_help");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");

    let a = run(&cwd, &home, &["bench", "--help"]);
    let b = run(&cwd, &home, &["bench", "--help"]);
    assert_eq!(a.status.code(), Some(0), "stderr:\n{}", stderr_of(&a));
    assert_eq!(b.status.code(), Some(0), "stderr:\n{}", stderr_of(&b));
    assert_eq!(a.stdout, b.stdout, "--help が 2 回でバイト単位に違う");

    let text = stdout_of(&a);
    for needle in ["Usage: denno bench", "--compare", "--compare-json", "--json"] {
        assert!(text.contains(needle), "{needle:?} が help に無い:\n{text}");
    }
    assert_no_panic(&a, "bench help");
    assert_dir_empty(&cwd, "cwd");
    assert_dir_empty(&home, "home");
}

#[test]
fn bench_unreachable_url_fails_preflight_and_writes_no_report() {
    let t = TempDir::new("bench_dead");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let report = cwd.join("report.json");
    let report_s = report.to_str().expect("utf8").to_string();

    // 127.0.0.1 の閉じたポート。事前疎通で即座に終了コード 1 になる。
    let o = run(
        &cwd,
        &home,
        &[
            "bench",
            "--url",
            "http://127.0.0.1:1",
            "--pp",
            "8",
            "--tg",
            "1",
            "--depths",
            "0",
            "--rounds",
            "1",
            "--timeout",
            "2",
            "--json",
            &report_s,
        ],
    );
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr_of(&o));
    let e = stderr_of(&o);
    assert!(
        e.contains("preflight request to http://127.0.0.1:1 failed"),
        "診断が変わった:\n{e}"
    );
    assert_no_panic(&o, "bench dead url");
    // 失敗した実行はレポートを残さない (.tmp も含む)。
    assert!(!report.exists(), "失敗したのにレポートが書かれた");
    assert_dir_empty(&cwd, "cwd");
}

#[test]
fn bench_compare_json_unwritable_destination_fails_cleanly() {
    let t = TempDir::new("bench_cmpjson");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    t.write("base.json", b"{}");
    t.write("new.json", b"{}");
    let base = t.as_path().join("base.json");
    let new = t.as_path().join("new.json");
    let base_s = base.to_str().expect("utf8").to_string();
    let new_s = new.to_str().expect("utf8").to_string();
    // 存在しない親ディレクトリの下を書き出し先にする。
    let dst = t.as_path().join("missing_dir").join("cmp.json");
    let dst_s = dst.to_str().expect("utf8").to_string();

    let o = run(
        &cwd,
        &home,
        &[
            "bench",
            "--compare",
            &base_s,
            &new_s,
            "--compare-json",
            &dst_s,
        ],
    );
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr_of(&o));
    let e = stderr_of(&o);
    assert!(e.contains("missing_dir"), "書き出し先を名指ししない:\n{e}");
    assert_no_panic(&o, "compare-json unwritable");
    assert!(!dst.exists(), "失敗したのに JSON が書かれた");
    // アトミック書き込みの `.tmp` を残さない。
    let leftovers: Vec<String> = std::fs::read_dir(t.as_path())
        .expect("read_dir")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp-"))
        .collect();
    assert!(leftovers.is_empty(), "一時ファイルが残った: {leftovers:?}");
    assert_dir_empty(&cwd, "cwd");
}

#[test]
fn bench_compare_json_output_is_byte_identical_across_runs() {
    let t = TempDir::new("bench_cmpdet");
    let cwd = t.mkdir("cwd");
    let home = t.mkdir("home");
    let report = br#"{"model":"fixture","url":"http://127.0.0.1:8098","api":"anthropic",
        "rounds":1,"pp":[{"pp_tokens":8,"depth":0,"total_tokens":8,"ttft_ms":1.0,
        "pp_tok_s":100.0,"ttft_runs_ms":[1.0]}],"tg":[]}"#;
    t.write("base.json", report);
    t.write("new.json", report);
    let base_s = t
        .as_path()
        .join("base.json")
        .to_str()
        .expect("utf8")
        .to_string();
    let new_s = t
        .as_path()
        .join("new.json")
        .to_str()
        .expect("utf8")
        .to_string();

    let mut outs = Vec::new();
    for name in ["a.json", "b.json"] {
        let dst = t.as_path().join(name);
        let dst_s = dst.to_str().expect("utf8").to_string();
        let o = run(
            &cwd,
            &home,
            &[
                "bench",
                "--compare",
                &base_s,
                &new_s,
                "--compare-json",
                &dst_s,
            ],
        );
        assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr_of(&o));
        outs.push(std::fs::read(&dst).expect("read compare json"));
    }
    assert_eq!(outs[0], outs[1], "compare JSON が 2 回でバイト単位に違う");
    let v: serde_json::Value = serde_json::from_slice(&outs[0]).expect("json");
    // `json!` で組むのでキーは辞書順 (= 出力順) に固定される。
    let keys: Vec<&str> = v
        .as_object()
        .expect("object")
        .keys()
        .map(|k| k.as_str())
        .collect();
    assert_eq!(
        keys,
        vec![
            "base",
            "determinism",
            "exit_fail",
            "missing",
            "new",
            "regressions",
            "rows",
            "schema",
            "seed_mismatch",
            "threshold_pct",
            "turn2"
        ],
        "compare JSON のキー集合が変わった: {v}"
    );
    assert_eq!(v["schema"], serde_json::json!("denno.bench.compare/1"));
    // 同じレポート同士なので退行 0・決定性は比較対象が無く "missing"。
    assert_eq!(v["regressions"], serde_json::json!(0));
    assert_eq!(v["determinism"], serde_json::json!("missing"));
    assert_eq!(v["exit_fail"], serde_json::json!(false));
    // 生テキストの先頭キーも固定 (宣言順ではなく辞書順であることの記録)。
    assert!(
        stdout_starts_with_first_key(&outs[0], "base"),
        "compare JSON の先頭キーが変わった: {}",
        String::from_utf8_lossy(&outs[0])
    );
}
