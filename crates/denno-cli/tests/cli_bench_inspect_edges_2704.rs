//! task 2704: `inspect` / `bench` の引数検証と出力形式の端を固定する。
//!
//! CPU のみ。GPU・ネットワーク・外部モデルファイルには触れない。合成の
//! 最小 GGUF を一時ディレクトリに書き、実バイナリ (`CARGO_BIN_EXE_denno`)
//! を起動して確かめる。
//!
//! 対象:
//! 1. `inspect` に欠落ファイル / ディレクトリ / 空ファイル / 途中で切れた
//!    ヘッダ / magic 不正を渡しても、panic せず終了コード 1 で理由を出す。
//! 2. `bench --compare` に欠落 / 空 / 壊れた入力を渡しても同じ。
//! 3. `gguf` というサブコマンドは存在しない (`enum Commands` に無い)。
//!    未知サブコマンドとして clap が終了コード 2 で拒否し、panic しない。
//! 4. 有効な最小 GGUF の `inspect` は text / `--json` の両方で成功し、
//!    JSON はスキーマ (キー集合) とキー順が決定的。相対パスで渡したとき
//!    出力に一時ディレクトリの絶対パスが漏れない。
//! 5. `bench` の反復回数 / プロンプト長 / 生成トークン数が 0 または桁あふれ
//!    なら、サーバーへの事前疎通より前に終了コード 1 で拒否する。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ。Drop で再帰削除する。cwd と HOME に使う。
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
            "denno2704_{}_{}_{}_{}",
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
        std::fs::write(&p, bytes).expect("write fixture");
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

/// 隔離した環境で denno を起動する。cwd と HOME を一時ディレクトリへ差し替え、
/// `DENNO_*` / `RUST_LOG` / `RUST_BACKTRACE` を落として出力を決定的にする。
fn denno(t: &TempDir, args: &[&str]) -> Output {
    let home = t.path.join("home");
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.current_dir(t.as_path());
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    cmd.env_remove("RUST_LOG");
    cmd.env_remove("RUST_BACKTRACE");
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("DENNO_") {
            cmd.env_remove(&k);
        }
    }
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_no_panic(o: &Output, tag: &str) {
    let e = stderr(o);
    assert!(
        !e.contains("panicked at") && !e.contains("RUST_BACKTRACE"),
        "{tag}: must not panic (exit {:?}):\n{e}",
        o.status.code()
    );
    assert_ne!(o.status.code(), Some(101), "{tag}: panic exit code:\n{e}");
}

// ===== 合成 GGUF =====

enum Kv {
    Str(String),
    U32(u32),
    StrArr(Vec<String>),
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

/// `(名前, 次元, GGML 型 id, データ部オフセット)`。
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

/// 有効な最小ヘッダ (arch / 層数 / 次元 / vocab / テンソル 2 本)。
fn valid_fixture() -> Vec<u8> {
    let tokens: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("llama".to_string())),
        ("llama.block_count", Kv::U32(2)),
        ("llama.embedding_length", Kv::U32(32)),
        ("llama.context_length", Kv::U32(512)),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
    ];
    let tensors: Vec<TensorSpec> = vec![
        ("token_embd.weight", vec![32, 4], T_F32, 0),
        ("blk.0.attn_q.weight", vec![32, 1], T_Q8_0, 512),
    ];
    gguf_bytes(&kvs, &tensors, 0)
}

fn inspect(t: &TempDir, path: &str, extra: &[&str]) -> Output {
    let mut args: Vec<&str> = vec!["inspect", path];
    args.extend_from_slice(extra);
    denno(t, &args)
}

// ===========================================================================
// 1. inspect: 壊れた入力は panic せず終了コード 1
// ===========================================================================

#[test]
fn inspect_missing_file_exits_one_without_panic() {
    let t = TempDir::new("missing");
    let o = inspect(&t, "nope.gguf", &[]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout must stay empty:\n{}", stdout(&o));
    let e = stderr(&o);
    assert!(e.contains("Error:"), "no error line:\n{e}");
    assert!(e.contains("nope.gguf"), "error must name the path:\n{e}");
    assert_no_panic(&o, "missing");
}

#[test]
fn inspect_directory_exits_one_without_panic() {
    let t = TempDir::new("dir");
    let o = inspect(&t, ".", &[]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout must stay empty");
    let e = stderr(&o);
    assert!(e.contains("ディレクトリ"), "stderr:\n{e}");
    assert_no_panic(&o, "directory");
}

#[test]
fn inspect_empty_and_truncated_files_exit_one_without_panic() {
    let t = TempDir::new("trunc");
    t.write("empty.gguf", b"");
    let full = valid_fixture();
    // magic + version の途中、メタデータの途中の 2 通り。
    t.write("cut4.gguf", &full[..4]);
    t.write("cut10.gguf", &full[..10]);

    for (name, needle) in [
        ("empty.gguf", "EOF"),
        ("cut4.gguf", "EOF"),
        ("cut10.gguf", "EOF"),
    ] {
        let o = inspect(&t, name, &[]);
        assert_eq!(o.status.code(), Some(1), "{name}: stderr:\n{}", stderr(&o));
        assert!(
            stdout(&o).is_empty(),
            "{name}: stdout must stay empty:\n{}",
            stdout(&o)
        );
        let e = stderr(&o);
        assert!(e.contains(name), "{name}: error must name the file:\n{e}");
        assert!(e.contains(needle), "{name}: expected {needle}:\n{e}");
        assert_no_panic(&o, name);
    }
}

#[test]
fn inspect_corrupt_magic_exits_one_without_panic() {
    let t = TempDir::new("badmagic");
    let mut b = valid_fixture();
    b[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    t.write("bad.gguf", &b);

    let o = inspect(&t, "bad.gguf", &[]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout must stay empty");
    let e = stderr(&o);
    assert!(e.contains("not GGUF"), "stderr:\n{e}");
    assert_no_panic(&o, "bad magic");
}

// ===========================================================================
// 2. bench --compare: 壊れた入力は panic せず終了コード 1
// ===========================================================================

#[test]
fn bench_compare_bad_inputs_exit_one_without_panic() {
    let t = TempDir::new("cmpbad");
    // 空のレポートは全フィールドが既定値で妥当。
    t.write("ok.json", b"{}");
    t.write("empty.json", b"");
    t.write("bad.json", b"\xff\xfe\x00not json");
    t.write("cut.json", br#"{"model":"fixture-model","#);

    for name in ["empty.json", "bad.json", "cut.json"] {
        let o = denno(&t, &["bench", "--compare", "ok.json", name]);
        assert_eq!(o.status.code(), Some(1), "{name}: stderr:\n{}", stderr(&o));
        assert!(
            stdout(&o).trim().is_empty(),
            "{name}: no table may be printed:\n{}",
            stdout(&o)
        );
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{name}: no error line:\n{e}");
        assert!(e.contains(name), "{name}: error must name the file:\n{e}");
        assert_no_panic(&o, name);
    }

    // 欠落ファイルとディレクトリも同じ経路。
    for name in ["absent.json", "."] {
        let o = denno(&t, &["bench", "--compare", "ok.json", name]);
        assert_eq!(o.status.code(), Some(1), "{name}: stderr:\n{}", stderr(&o));
        assert!(stdout(&o).trim().is_empty(), "{name}: no table");
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{name}: no error line:\n{e}");
        assert_no_panic(&o, name);
    }
}

// ===========================================================================
// 3. `gguf` サブコマンドは存在しない (未知サブコマンドとして拒否)
// ===========================================================================

#[test]
fn gguf_subcommand_is_rejected_as_unknown_without_panic() {
    let t = TempDir::new("ggufsub");
    t.write("x.gguf", &valid_fixture());
    let o = denno(&t, &["gguf", "x.gguf"]);
    assert_eq!(o.status.code(), Some(2), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout must stay empty");
    let e = stderr(&o);
    assert!(
        e.contains("unrecognized subcommand") && e.contains("gguf"),
        "stderr:\n{e}"
    );
    assert!(e.contains("Usage:"), "no usage hint:\n{e}");
    assert_no_panic(&o, "gguf subcommand");
}

// ===========================================================================
// 4. 有効な GGUF: text / --json の両方、キー順、パス漏れなし
// ===========================================================================

const TOP_LEVEL_KEYS: &[&str] = &[
    "architecture",
    "context_length",
    "expert_count",
    "gguf_version",
    "hidden_size",
    "layer_count",
    "path",
    "quant",
    "quant_breakdown",
    "tensor_count",
    "total_tensor_bytes",
    "vocab_size",
    "vram",
];

#[test]
fn inspect_valid_fixture_text_and_json_modes() {
    let t = TempDir::new("valid");
    t.write("m.gguf", &valid_fixture());

    // 相対パスで渡す: 出力に一時ディレクトリの絶対パスが漏れないこと。
    let abs = t.as_path().to_string_lossy().into_owned();
    let text = inspect(&t, "m.gguf", &[]);
    assert_eq!(text.status.code(), Some(0), "stderr:\n{}", stderr(&text));
    let s = stdout(&text);
    assert!(s.contains("path: m.gguf"), "text:\n{s}");
    assert!(s.contains("architecture: llama"), "text:\n{s}");
    assert!(s.contains("layers: 2"), "text:\n{s}");
    assert!(s.contains("hidden size: 32"), "text:\n{s}");
    assert!(s.contains("context length: 512"), "text:\n{s}");
    assert!(s.contains("vocab size: 4"), "text:\n{s}");
    assert!(s.contains("tensors: 2"), "text:\n{s}");
    assert!(!s.contains(&abs), "temp dir leaked into text:\n{s}");

    let json = inspect(&t, "m.gguf", &["--json"]);
    assert_eq!(json.status.code(), Some(0), "stderr:\n{}", stderr(&json));
    let raw = stdout(&json);
    assert!(!raw.contains(&abs), "temp dir leaked into json:\n{raw}");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("stdout is one JSON object");
    assert_eq!(v["path"], "m.gguf");
    assert_eq!(v["gguf_version"], 3);
    assert_eq!(v["architecture"], "llama");
    assert_eq!(v["layer_count"], 2);
    assert_eq!(v["hidden_size"], 32);
    assert_eq!(v["context_length"], 512);
    assert_eq!(v["vocab_size"], 4);
    assert_eq!(v["tensor_count"], 2);
    // F32 [32,4] = 512 B, Q8_0 [32,1] = 34 B。
    assert_eq!(v["total_tensor_bytes"], 546);

    // スキーマ: 過不足の無いキー集合。
    let obj = v.as_object().expect("object");
    assert_eq!(obj.len(), TOP_LEVEL_KEYS.len(), "keys: {obj:?}");
    for k in TOP_LEVEL_KEYS {
        assert!(obj.contains_key(*k), "missing key {k}: {obj:?}");
    }

    // キー順は構造体の宣言順で固定 (serde は宣言順に書く)。
    let mut last = 0usize;
    for k in [
        "\"path\"",
        "\"gguf_version\"",
        "\"architecture\"",
        "\"layer_count\"",
        "\"hidden_size\"",
        "\"expert_count\"",
        "\"context_length\"",
        "\"vocab_size\"",
        "\"tensor_count\"",
        "\"total_tensor_bytes\"",
        "\"quant\"",
        "\"quant_breakdown\"",
        "\"vram\"",
    ] {
        let at = raw.find(k).unwrap_or_else(|| panic!("missing {k}:\n{raw}"));
        assert!(at >= last, "key order changed at {k}:\n{raw}");
        last = at;
    }

    // 2 回実行してもバイト単位で同一 (決定的)。
    let again = inspect(&t, "m.gguf", &["--json"]);
    assert_eq!(stdout(&again), raw, "JSON output must be deterministic");
}

// ===========================================================================
// 5. bench: 0 / 桁あふれは事前疎通より前に拒否
// ===========================================================================

#[test]
fn bench_zero_counts_are_rejected_before_any_request() {
    let t = TempDir::new("zero");
    let url = "http://127.0.0.1:1";
    let cases: &[(&[&str], &str)] = &[
        (&["--rounds", "0"], "--rounds must be >= 1"),
        (&["--pp", "0"], "--pp must be >= 1"),
        (&["--tg", "0"], "--tg must be >= 1"),
        (&["--det-tokens", "0"], "--det-tokens must be >= 1"),
    ];
    for (extra, needle) in cases {
        let mut args: Vec<&str> = vec!["bench", "--url", url];
        args.extend_from_slice(extra);
        let o = denno(&t, &args);
        assert_eq!(o.status.code(), Some(1), "{extra:?}: stderr:\n{}", stderr(&o));
        assert!(
            stdout(&o).trim().is_empty(),
            "{extra:?}: no report may be printed:\n{}",
            stdout(&o)
        );
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{extra:?}: no error line:\n{e}");
        assert!(e.contains(needle), "{extra:?}: expected {needle}:\n{e}");
        assert!(
            !e.to_lowercase().contains("preflight"),
            "{extra:?}: must fail before I/O:\n{e}"
        );
        assert_no_panic(&o, &format!("{extra:?}"));
    }
}

#[test]
fn bench_overflow_and_oversized_counts_are_rejected_before_any_request() {
    let t = TempDir::new("overflow");
    let url = "http://127.0.0.1:1";
    let cases: &[(&[&str], &str)] = &[
        // pp は上限内、depth が usize の天井: 加算が巻き戻る。
        (
            &["--pp", "512", "--depths", "18446744073709551615"],
            "overflows the token counter",
        ),
        // 上限 (1<<24) を超えるプロンプト長。
        (&["--pp", "16777217"], "must be <="),
        (&["--tg", "16777217"], "must be <="),
        (&["--det-tokens", "16777217"], "must be <="),
        // pp + depth が上限を超える (どちらも単体では上限内)。
        (
            &["--pp", "16777216", "--depths", "1"],
            "exceeds the",
        ),
    ];
    for (extra, needle) in cases {
        let mut args: Vec<&str> = vec!["bench", "--url", url];
        args.extend_from_slice(extra);
        let o = denno(&t, &args);
        assert_eq!(o.status.code(), Some(1), "{extra:?}: stderr:\n{}", stderr(&o));
        assert!(
            stdout(&o).trim().is_empty(),
            "{extra:?}: no report may be printed:\n{}",
            stdout(&o)
        );
        let e = stderr(&o);
        assert!(e.contains("Error:"), "{extra:?}: no error line:\n{e}");
        assert!(e.contains(needle), "{extra:?}: expected {needle}:\n{e}");
        assert!(
            !e.to_lowercase().contains("preflight"),
            "{extra:?}: must fail before I/O:\n{e}"
        );
        assert_no_panic(&o, &format!("{extra:?}"));
    }
}
