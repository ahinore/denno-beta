//! task 3009: オフライン系サブコマンドの出力決定性と終了コードの監査。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を、隔離したカレントディレクトリ /
//! `HOME` / 空の環境で 2 回起動し、次を固定する:
//!
//! 1. `--version` / `--help` / `inspect` (テキストと `--json`) は 2 回の
//!    stdout がバイト単位で同一。カレントには 1 ファイルも作らない。
//! 2. `doctor --json` は生値 (空き RAM / 空きディスク / カレントパス) だけが
//!    環境で変わる。それ以外は 2 回で完全一致し、タイムスタンプ系のキーを
//!    持たない。動的な値は別途「数値であり、パスは実行時の cwd」と検査する。
//! 3. stdout の読み手が先に閉じた (`| head` 相当) 場合、`doctor --json` の
//!    大きな出力でも panic せず終了コード 0 で終わる。`Broken pipe` の診断を
//!    出さない。
//!
//! すべてネットワークに触れない。GGUF はこのファイル内で合成する。

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ (Drop で再帰削除)。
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
            "denno3009_{}_{}_{}_{}",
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

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== 合成 GGUF (inspect 用の最小ヘッダ) =====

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

/// inspect の期待値計算に使う固定フィクスチャ。
fn fixture() -> Vec<u8> {
    let tokens = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "d".to_string(),
        "e".to_string(),
    ];
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen4exp".to_string())),
        ("qwen4exp.block_count", Kv::U32(4)),
        ("qwen4exp.embedding_length", Kv::U32(64)),
        ("qwen4exp.context_length", Kv::U32(1024)),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
    ];
    let tensors: Vec<TensorSpec> = vec![
        ("token_embd.weight", vec![64, 5], T_F32, 0),
        ("blk.0.attn_q.weight", vec![64, 2], T_Q8_0, 1280),
    ];
    gguf_bytes(&kvs, &tensors, 4096)
}

// ===== 隔離した実行環境 =====

/// カレントと `HOME` を隔離し、ホストの `DENNO_*` / ロケール / ログ設定を
/// 落とした Command を作る。出力を環境非依存にする。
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

fn stdout_bytes(o: &Output) -> &[u8] {
    &o.stdout
}

fn stderr_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// cwd に 1 エントリも無いこと (一時ファイル/キャッシュの漏れ検出)。
fn assert_dir_empty(p: &Path) {
    let names: Vec<String> = std::fs::read_dir(p)
        .expect("read_dir")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(names.is_empty(), "cwd にファイルが作られた: {names:?}");
}

fn assert_success(o: &Output, what: &str) {
    assert!(
        o.status.success(),
        "{what} が失敗: code={:?} stderr=\n{}",
        o.status.code(),
        stderr_of(o)
    );
}

// ===== 1. version / help / inspect のバイト同一性 =====

#[test]
fn version_help_and_inspect_are_byte_identical_and_leave_cwd_empty() {
    let fixture_dir = TempDir::new("fixture");
    let gguf = fixture_dir.write("m.gguf", &fixture());
    let gguf_s = gguf.to_str().expect("utf8 path").to_string();

    // (引数, 名前) の組を、それぞれ独立した cwd / HOME で 2 回走らせる。
    let cases: [(&[&str], &str); 4] = [
        (&["--version"], "version"),
        (&["--help"], "help"),
        (&["inspect", gguf_s.as_str()], "inspect-text"),
        (&["inspect", gguf_s.as_str(), "--json"], "inspect-json"),
    ];

    for (args, name) in cases {
        let cwd_a = TempDir::new(&format!("{name}_cwd_a"));
        let cwd_b = TempDir::new(&format!("{name}_cwd_b"));
        let home_a = TempDir::new(&format!("{name}_home_a"));
        let home_b = TempDir::new(&format!("{name}_home_b"));

        let a = run(cwd_a.as_path(), home_a.as_path(), args);
        let b = run(cwd_b.as_path(), home_b.as_path(), args);
        assert_success(&a, name);
        assert_success(&b, name);
        assert!(!a.stdout.is_empty(), "{name}: stdout が空");

        assert_eq!(
            stdout_bytes(&a),
            stdout_bytes(&b),
            "{name}: 2 回の stdout がバイト単位で違う\nA=\n{}\nB=\n{}",
            String::from_utf8_lossy(&a.stdout),
            String::from_utf8_lossy(&b.stdout)
        );
        assert_dir_empty(cwd_a.as_path());
        assert_dir_empty(cwd_b.as_path());
    }

    // inspect はフィクスチャ側にも余計なファイルを作らない。
    let names: Vec<String> = std::fs::read_dir(fixture_dir.as_path())
        .expect("read_dir")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["m.gguf".to_string()], "fixture dir: {names:?}");
}

// ===== 2. doctor --json の決定性 (動的な生値だけ除外) =====

/// doctor の生値 (空き RAM / 空きディスク / カレントパス) と、そこから
/// 派生する推奨文だけを潰す。それ以外は serde の pretty 出力ごと一致する
/// ことを要求する (値が同じなら出力バイトも同じ)。
fn normalize_doctor(raw: &[u8], cwd: &Path) -> String {
    let text = String::from_utf8(raw.to_vec()).expect("doctor stdout utf8");
    let mut v: serde_json::Value = serde_json::from_str(&text).expect("doctor json");

    assert!(
        v["memory"]["available_bytes"].is_u64(),
        "memory.available_bytes は数値: {text}"
    );
    assert!(
        v["disk"]["available_bytes"].is_u64(),
        "disk.available_bytes は数値: {text}"
    );
    assert_eq!(
        v["disk"]["path"].as_str().unwrap_or(""),
        cwd.display().to_string(),
        "disk.path は実行時の cwd"
    );

    v["memory"]["available_bytes"] = serde_json::Value::Null;
    v["disk"]["available_bytes"] = serde_json::Value::Null;
    v["disk"]["path"] = serde_json::Value::Null;
    if let Some(recs) = v["recommendations"].as_array_mut() {
        recs.retain(|r| {
            let s = r.as_str().unwrap_or("");
            !s.starts_with("空き RAM") && !s.starts_with("空きディスク")
        });
    }
    serde_json::to_string_pretty(&v).expect("re-serialize")
}

/// すべての JSON キーを集める。
fn collect_keys(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, val) in m {
                out.push(k.clone());
                collect_keys(val, out);
            }
        }
        serde_json::Value::Array(a) => {
            for val in a {
                collect_keys(val, out);
            }
        }
        _ => {}
    }
}

#[test]
fn doctor_json_is_deterministic_modulo_live_metrics() {
    let cwd_a = TempDir::new("doctor_cwd_a");
    let cwd_b = TempDir::new("doctor_cwd_b");
    let home_a = TempDir::new("doctor_home_a");
    let home_b = TempDir::new("doctor_home_b");

    let a = run(cwd_a.as_path(), home_a.as_path(), &["doctor", "--json"]);
    let b = run(cwd_b.as_path(), home_b.as_path(), &["doctor", "--json"]);
    assert_success(&a, "doctor --json");
    assert_success(&b, "doctor --json");

    let na = normalize_doctor(&a.stdout, cwd_a.as_path());
    let nb = normalize_doctor(&b.stdout, cwd_b.as_path());
    assert_eq!(na, nb, "doctor --json に動的な差分がある");

    // 動的でない値は 2 回で同一。
    let va: serde_json::Value = serde_json::from_slice(&a.stdout).unwrap();
    let vb: serde_json::Value = serde_json::from_slice(&b.stdout).unwrap();
    assert_eq!(va["memory"]["total_bytes"], vb["memory"]["total_bytes"]);
    assert_eq!(va["disk"]["total_bytes"], vb["disk"]["total_bytes"]);
    assert_eq!(va["cpu"], vb["cpu"]);
    assert_eq!(va["fd_limits"], vb["fd_limits"]);
    // env_clear なので DENNO_* は空で固定。
    assert_eq!(va["env"]["entries"], serde_json::json!([]));

    // タイムスタンプ系のキーを持たない。
    let mut keys = Vec::new();
    collect_keys(&va, &mut keys);
    for k in &keys {
        let lower = k.to_ascii_lowercase();
        assert!(
            lower != "timestamp"
                && lower != "time"
                && lower != "date"
                && lower != "now"
                && lower != "uptime"
                && !lower.ends_with("_ts")
                && !lower.contains("timestamp"),
            "動的な時刻キーが出力に混ざっている: {k}"
        );
    }

    assert_dir_empty(cwd_a.as_path());
    assert_dir_empty(cwd_b.as_path());
}

// ===== 3. 閉じた stdout (SIGPIPE / BrokenPipe) で panic しない =====

#[test]
fn short_reader_on_large_doctor_output_does_not_panic() {
    let cwd = TempDir::new("sigpipe_cwd");
    let home = TempDir::new("sigpipe_home");

    // DENNO_* を大量に積み、doctor --json をパイプ容量 (64 KiB) より大きくする。
    let build = || {
        let mut cmd = isolated(cwd.as_path(), home.as_path());
        for i in 0..3000 {
            cmd.env(format!("DENNO_X{i}"), "y");
        }
        cmd.arg("doctor").arg("--json");
        cmd
    };

    // まず全量を読んで「短い読み手では確実に EPIPE になる」ことを確かめる。
    let full = build().output().expect("spawn denno doctor");
    assert_success(&full, "doctor --json (full)");
    assert!(
        full.stdout.len() > 128 * 1024,
        "出力が小さすぎて EPIPE を再現できない: {} bytes",
        full.stdout.len()
    );

    let mut child = build()
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn denno doctor");
    let mut out = child.stdout.take().expect("stdout");
    let mut first = [0u8; 1];
    let n = out.read(&mut first).expect("read one byte");
    assert_eq!(n, 1, "stdout が空");
    assert_eq!(first[0], b'{', "doctor --json の先頭が JSON でない");
    // 読み手 (このテスト) が 1 バイトで閉じる。
    drop(out);

    let mut errbuf = String::new();
    child
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut errbuf)
        .expect("read stderr");
    let status = child.wait().expect("wait denno doctor");

    assert_eq!(
        status.code(),
        Some(0),
        "短い読み手で異常終了した: status={status:?} stderr=\n{errbuf}"
    );
    assert!(
        !errbuf.contains("panicked"),
        "panic の痕跡がある:\n{errbuf}"
    );
    assert!(
        !errbuf.contains("failed printing"),
        "stdout 書き込み失敗が panic している:\n{errbuf}"
    );
    assert!(
        !errbuf.contains("Broken pipe"),
        "BrokenPipe が診断として漏れている:\n{errbuf}"
    );
}
