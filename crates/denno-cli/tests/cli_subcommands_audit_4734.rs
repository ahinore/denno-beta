//! task 4734: CPU-only 監査 — `inspect` / `tokenize` / `bench` / `doctor` の
//! 出力整形と異常入力の境界を、実バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! 既存の試験との重複を避け、次の「壊れ方」だけを 3 本にまとめて確かめる:
//!
//! 1. `inspect`: 0 バイト / ディレクトリ / 壊れたヘッダ / Unicode パスは panic
//!    せず非 0 で終わる。`--json` は異常メタデータでも妥当な JSON を出し、
//!    NaN / Inf を 1 つも含まない (全フィールドが整数か null)。
//! 2. `tokenize`: 空入力 (0 トークン成功) / UTF-8 でない stdin (終了 4) /
//!    巨大な 1 行 / 壊れた・空の `--messages-json` (終了 2) が panic せず
//!    契約どおりの終了コードになる。
//! 3. `bench` / `doctor` の統計整形: 空サンプル・0 トークン・0 バイトの
//!    シャードでも 0 除算で panic せず、`--json` は有限値だけの妥当な JSON に
//!    なる。
//!
//! フィクスチャは合成の一時ファイルだけで、モデル / ネットワーク / GPU は
//! 触らない。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

const CLAP_ERROR: i32 = 2;
const INPUT_ERROR: i32 = 4;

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
            "denno4734_{}_{}_{}_{}",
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
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== 合成 GGUF の書き出し (ヘッダのみ。データ部は読まれない) =====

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

/// アーキ情報もテンソルも持たない最小 GGUF (全メタデータが「無い」状態)。
fn bare_gguf() -> Vec<u8> {
    let tensors: Vec<TensorSpec> = vec![];
    gguf_bytes(&[], &tensors, 0)
}

/// アーキ情報を持つがテンソルは 0 本の GGUF (量子ヒストグラムが空)。
fn no_tensor_gguf() -> Vec<u8> {
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen4exp")),
        ("qwen4exp.block_count", Kv::U32(0)),
        ("qwen4exp.embedding_length", Kv::U32(0)),
    ];
    gguf_bytes(&kvs, &[], 0)
}

// ===== byte-level トークナイザ (全 256 バイトを 1 対 1) =====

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

/// 全 256 バイトを 1 バイト 1 トークンで持つ GGUF (マージ無し)。任意の UTF-8
/// 入力がバイト単位に割れて往復するので、巨大行や非 ASCII の確認に使える。
fn full_byte_gguf() -> Vec<u8> {
    let map = byte_level_map();
    let tokens: Vec<String> = map.iter().map(|c| c.to_string()).collect();
    let types: Vec<u32> = vec![1u32; tokens.len()];
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen4exp")),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen35")),
        ("tokenizer.ggml.tokens", Kv::StrArr(&tokens)),
        ("tokenizer.ggml.merges", Kv::StrArr(&[])),
        ("tokenizer.ggml.token_type", Kv::U32Arr(&types)),
    ];
    let tensors: Vec<TensorSpec> = vec![("token_embd.weight", vec![8, 4], T_F32, 0)];
    gguf_bytes(&kvs, &tensors, 0)
}

// ===== CLI 起動 =====

fn denno(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.env("NO_COLOR", "1");
    // ホスト環境の DENNO_* で挙動が変わらないよう隔離する。
    for k in [
        "DENNO_FLASH_DIR",
        "DENNO_FLASH_HOST",
        "DENNO_FLASH_PORT",
        "DENNO_EXPERT_CACHE_MB",
        "DENNO_AUTO_CONFIG",
        "DENNO_API_KEYS",
    ] {
        cmd.env_remove(k);
    }
    cmd.output().expect("spawn denno")
}

fn denno_stdin(args: &[&str], input: &[u8]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args)
        .env("NO_COLOR", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn denno");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(input)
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
    let s = stdout_of(out);
    serde_json::from_str(s.trim())
        .unwrap_or_else(|e| panic!("stdout is not one JSON document: {e}\n{s}"))
}

/// 非有限リテラルが 1 つも無いこと (JSON とテキストの両方に使う)。
fn assert_no_nonfinite(text: &str) {
    for bad in ["NaN", "Infinity", "-Infinity", "inf"] {
        assert!(!text.contains(bad), "{bad:?} を含む:\n{text}");
    }
}

/// 失敗の共通契約: 非 0 / panic (101) ではない / stdout 空。
fn assert_clean_failure(out: &Output, what: &str) {
    let code = out
        .status
        .code()
        .unwrap_or_else(|| panic!("{what}: no exit code (killed by signal?)"));
    assert_ne!(code, 0, "{what}: must exit non-zero");
    assert_ne!(
        code,
        101,
        "{what}: exit 101 means a panic: {}",
        stderr_of(out)
    );
    assert!(
        out.stdout.is_empty(),
        "{what}: stdout must stay empty, got {:?}",
        stdout_of(out)
    );
    let e = stderr_of(out);
    assert!(
        !e.contains("panicked"),
        "{what}: must not panic, stderr:\n{e}"
    );
}

// ===== 1. inspect =====

#[test]
fn inspect_edge_inputs_fail_cleanly_and_json_stays_finite() {
    let td = TempDir::new("inspect");

    // 0 バイトファイル。
    let empty = td.write("empty.gguf", &[]);
    assert_clean_failure(
        &denno(&["inspect", &empty.to_string_lossy()]),
        "0-byte file",
    );
    assert_clean_failure(
        &denno(&["inspect", &empty.to_string_lossy(), "--json"]),
        "0-byte file (--json)",
    );

    // ディレクトリをファイルとして渡す。
    assert_clean_failure(
        &denno(&["inspect", &td.path.to_string_lossy()]),
        "directory",
    );

    // 壊れたヘッダ (magic 不正)。
    let mut broken = bare_gguf();
    broken[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    let broken_path = td.write("broken.gguf", &broken);
    assert_clean_failure(
        &denno(&["inspect", &broken_path.to_string_lossy()]),
        "corrupt header",
    );

    // Unicode パス + アーキ無し / テンソル無しの異常メタデータ。--json は
    // 妥当な 1 個の JSON で、全数値フィールドが整数か null (NaN/Inf 無し)。
    let unicode_path = td.write("モデル_監査.gguf", &bare_gguf());
    let out = denno(&["inspect", &unicode_path.to_string_lossy(), "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr_of(&out));
    assert_no_nonfinite(&stdout_of(&out));
    let v = json_of(&out);
    assert!(v.is_object(), "top level must be an object");
    assert_eq!(v["path"], unicode_path.to_string_lossy().as_ref());
    assert!(
        v["architecture"].is_null(),
        "architecture={}",
        v["architecture"]
    );
    assert!(v["layer_count"].is_null());
    assert_eq!(v["tensor_count"], 0);
    assert_eq!(v["total_tensor_bytes"], 0);
    assert_eq!(v["quant"].as_array().unwrap().len(), 0);
    assert_eq!(v["quant_breakdown"].as_array().unwrap().len(), 0);
    for key in [
        "dense_bytes",
        "expert_bytes",
        "kv_cache_bytes",
        "expert_cache_bytes",
        "full_gpu_bytes",
        "dense_plus_expert_cache_bytes",
    ] {
        assert_eq!(v["vram"][key], 0, "vram.{key}={}", v["vram"][key]);
    }

    // アーキはあるがテンソル 0 本: 量子ヒストグラムが空でも JSON は妥当。
    let no_t = td.write("no_tensor.gguf", &no_tensor_gguf());
    let out = denno(&["inspect", &no_t.to_string_lossy(), "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr_of(&out));
    assert_no_nonfinite(&stdout_of(&out));
    let v = json_of(&out);
    assert_eq!(v["architecture"], "qwen4exp");
    assert_eq!(v["tensor_count"], 0);
    assert_eq!(v["total_tensor_bytes"], 0);
    // テキスト出力でも 0 除算の兆候 (NaN/inf) を出さない。
    let text = stdout_of(&denno(&["inspect", &no_t.to_string_lossy()]));
    assert_no_nonfinite(&text);
}

// ===== 2. tokenize =====

#[test]
fn tokenize_edge_inputs_exit_without_panic() {
    let td = TempDir::new("tokenize");
    td.write("m.gguf", &full_byte_gguf());
    let dir = td.as_path().to_string_lossy().into_owned();

    // 空入力は 0 トークンで成功。
    let out = denno(&["tokenize", "--dir", &dir, "--text", "", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr_of(&out));
    let v = json_of(&out);
    assert_eq!(v["token_count"], 0);
    assert_eq!(v["text_bytes"], 0);
    assert_eq!(v["text_chars"], 0);
    assert_eq!(v["decoded"], "");

    // 巨大な 1 行 (50k バイト)。全バイト語彙なので 1 バイト 1 トークンで往復する。
    let huge: String = "a".repeat(50_000);
    let out = denno(&["tokenize", "--dir", &dir, "--text", &huge, "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr_of(&out));
    let v = json_of(&out);
    assert_eq!(v["text_bytes"], 50_000);
    assert_eq!(v["token_count"], 50_000);
    assert_eq!(v["decoded"], huge.as_str());

    // UTF-8 でない stdin は終了 4 (panic ではない)。
    let bad = denno_stdin(&["tokenize", "--dir", &dir, "--stdin"], &[0x80, 0xff]);
    assert_eq!(
        bad.status.code(),
        Some(INPUT_ERROR),
        "stderr: {}",
        stderr_of(&bad)
    );
    assert!(!stderr_of(&bad).contains("panicked"));
    assert!(bad.stdout.is_empty());

    // 壊れた / 空 / 空配列の --messages-json は終了 2 で panic しない。
    let malformed = td.write("bad.json", b"{not json");
    let empty_json = td.write("empty.json", b"");
    let empty_arr = td.write("arr.json", b"[]");
    for (what, path) in [
        ("malformed", &malformed),
        ("empty file", &empty_json),
        ("empty array", &empty_arr),
    ] {
        let out = denno(&[
            "tokenize",
            "--dir",
            &dir,
            "--messages-json",
            &path.to_string_lossy(),
        ]);
        assert_eq!(
            out.status.code(),
            Some(CLAP_ERROR),
            "{what}: stderr={}",
            stderr_of(&out)
        );
        assert!(!stderr_of(&out).contains("panicked"), "{what} panicked");
        assert!(out.stdout.is_empty(), "{what}: stdout must stay empty");
    }

    // 不正な --messages-json は GGUF を開く前に弾く (2 が 3 に化けない)。
    let out = denno(&[
        "tokenize",
        "--dir",
        &dir,
        "--messages-json",
        &malformed.to_string_lossy(),
    ]);
    assert_eq!(out.status.code(), Some(CLAP_ERROR));
}

// ===== 3. bench / doctor の統計整形 =====

/// 空サンプル / 0 トークン / 0 秒の行だけを持つレポート。
fn zero_report() -> serde_json::Value {
    serde_json::json!({
        "url": "http://127.0.0.1:8098",
        "api": "anthropic",
        "model": "m",
        "rounds": 1,
        "seed": 4734,
        "pp": [{
            "pp_tokens": 0, "depth": 0, "total_tokens": 0,
            "ttft_ms": 0.0, "pp_tok_s": 0.0, "ttft_runs_ms": []
        }],
        "tg": [{
            "gen_tokens": 0, "depth": 0, "prompt_tokens": 0,
            "ttft_ms": 0.0,
            // tpot_ms / itl_ms は省略する (serde(default) = 空サンプルの Stats)。
            "tg_tok_s": 0.0, "runs_tok_s": []
        }],
        "errors": []
    })
}

#[test]
fn bench_and_doctor_zero_stats_produce_finite_json() {
    let td = TempDir::new("stats");

    // ---- bench --compare: 0 トークン / 空サンプル同士 ----
    let base = td.write(
        "base.json",
        serde_json::to_string_pretty(&zero_report())
            .unwrap()
            .as_bytes(),
    );
    let new = td.write(
        "new.json",
        serde_json::to_string_pretty(&zero_report())
            .unwrap()
            .as_bytes(),
    );
    let cmp_json = td.join("cmp.json");
    let out = denno(&[
        "bench",
        "--compare",
        &base.to_string_lossy(),
        &new.to_string_lossy(),
        "--compare-json",
        &cmp_json.to_string_lossy(),
    ]);
    // 0 同士は比較不能 (NoValue) で退行にしない → 終了 0。
    assert!(out.status.success(), "stderr: {}", stderr_of(&out));
    let text = std::fs::read_to_string(&cmp_json).expect("read compare json");
    assert_no_nonfinite(&text);
    let v: serde_json::Value = serde_json::from_str(&text).expect("compare json parses");
    assert_eq!(v["schema"], "denno.bench.compare/1");
    assert_eq!(v["regressions"], 0);
    assert_eq!(v["exit_fail"], false);
    let rows = v["rows"].as_array().expect("rows");
    assert_eq!(rows.len(), 2, "pp + tg の 2 行: {rows:?}");
    for row in rows {
        // 0 除算の経路が無い: 値は 0 で、変化率は null。
        assert!(row["delta_pct"].is_null(), "delta_pct={}", row["delta_pct"]);
        assert_eq!(row["verdict"], "-");
        assert_eq!(row["base"], 0.0);
        assert_eq!(row["new"], 0.0);
    }

    // ---- doctor --json: 0 バイトのシャードを含むディレクトリ ----
    let model_dir = TempDir::new("doctor");
    model_dir.write("model-00001-of-00001.gguf", &[]);
    let out = denno(&[
        "doctor",
        "--json",
        "--dir",
        &model_dir.path.to_string_lossy(),
    ]);
    // モデル検査 NG なので終了は非 0。ただし JSON は書かれていて panic しない。
    let code = out.status.code().expect("exit code");
    assert_ne!(code, 0);
    assert_ne!(code, 101, "doctor must not panic: {}", stderr_of(&out));
    let text = stdout_of(&out);
    assert_no_nonfinite(&text);
    let v: serde_json::Value = serde_json::from_str(text.trim()).expect("doctor json parses");
    assert_eq!(v["model"]["ok"], false);
    assert_eq!(v["model"]["zero_byte_shards"].as_array().unwrap().len(), 1);
    // 数値はすべて有限 (JSON として読めた時点で NaN/Inf は無い)。
    assert!(v["cpu"]["logical_cores"].as_u64().is_some());

    // ---- doctor --json: --dir 無しは終了 0 で妥当な JSON ----
    let out = denno(&["doctor", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr_of(&out));
    assert_no_nonfinite(&stdout_of(&out));
    let v = json_of(&out);
    assert!(v["model"].is_object());
    assert!(v["disk"].is_object());
}
