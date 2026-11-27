//! task 1701: `denno inspect` を**分割 GGUF の各パート**に当て、次を確かめる。
//!
//! 1. パートごとのテンソル本数とバイト数の合計が、型 (Q8_0 / IQ3_XXS / F32) と
//!    次元から独立に計算した値に一致する。
//! 2. `--json` のスキーマはパート間で同一 (キーの集合が変わらない)。値が
//!    ヘッダに無い項目は `null` で、キー自体は消えない。
//! 3. `quant_breakdown` は型名の昇順で、`quant` と同じ値を持ち、`pct_bp` は
//!    合計に対して四捨五入した割合 (合計は丸め誤差の範囲で 10000)。
//! 4. 途中で切れたパート (ヘッダの任意の位置で切る) は panic せず非 0 で終わる。
//!    `inspect` はヘッダしか読まないので、**データ部だけ**が欠けたパートは
//!    正常にヘッダの値を出す (この契約も固定する)。
//!
//! 合成の GGUF を一時ディレクトリに書き、実バイナリ (`CARGO_BIN_EXE_denno`)
//! を起動して確かめる。エンジンのホットパスには触らない。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const MIB: u64 = 1 << 20;

/// `inspect::mib` と同じ丸め (最近傍 MiB)。
fn mib(bytes: u64) -> u64 {
    bytes.saturating_add(MIB / 2) / MIB
}

/// `inspect::pct_bp` と同じ式 (整数の四捨五入)。
fn pct_bp(bytes: u64, total: u64) -> u32 {
    if total == 0 {
        return 0;
    }
    (bytes.saturating_mul(10_000).saturating_add(total / 2) / total).min(10_000) as u32
}

static SEQ: AtomicUsize = AtomicUsize::new(0);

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
            "denno1701_{}_{}_{}_{}",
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
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== 合成 GGUF の書き出し (inspect_breakdown_1096 と同じ形) =====

enum Kv {
    Str(String),
    U32(u32),
    StrArr(Vec<String>),
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// gguf メタデータ型 id (gguf.h の enum gguf_type)。
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

/// GGML 型 id (ggml.h の enum ggml_type)。
const T_F32: u32 = 0;
const T_Q8_0: u32 = 8;
const T_IQ3_XXS: u32 = 18;

/// `(名前, 次元, GGML 型 id, データ部オフセット)`。
type TensorSpec = (&'static str, Vec<u64>, u32, u64);

/// ヘッダ + ゼロ埋めしたデータ部からなる GGUF を組み立てる。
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

    // データ部は既定 alignment 32 に整列する。
    let data_start = b.len().div_ceil(32) * 32;
    b.resize(data_start + data_len as usize, 0);
    b
}

/// アーキ情報のフルセット (shard 0 と shard 2 が持つ)。
fn arch_kvs() -> Vec<(&'static str, Kv)> {
    let tokens: Vec<String> = ["a", "b", "c", "d", "e"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    vec![
        ("general.architecture", Kv::Str("qwen4exp".to_string())),
        ("qwen4exp.block_count", Kv::U32(4)),
        ("qwen4exp.embedding_length", Kv::U32(64)),
        ("qwen4exp.expert_count", Kv::U32(8)),
        ("qwen4exp.context_length", Kv::U32(1024)),
        ("qwen4exp.full_attention_interval", Kv::U32(2)),
        ("qwen4exp.attention.head_count_kv", Kv::U32(2)),
        ("qwen4exp.attention.key_length", Kv::U32(32)),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
    ]
}

/// 分割 GGUF の共通メタデータ (`split.no` / `split.count` / 全体の本数)。
fn split_kvs(no: u32, count: u32, total_tensors: u64) -> Vec<(&'static str, Kv)> {
    vec![
        ("split.no", Kv::U32(no)),
        ("split.count", Kv::U32(count)),
        ("split.tensors.count", Kv::U32(total_tensors as u32)),
    ]
}

/// パートのメタデータ。`full` が false のパートはアーキ名だけを持つ
/// (トークナイザや層数は `null` になる = スキーマの欠落ではなく値の欠落)。
fn shard_kvs(no: u32, count: u32, total_tensors: u64, full: bool) -> Vec<(&'static str, Kv)> {
    let mut v = split_kvs(no, count, total_tensors);
    if full {
        v.extend(arch_kvs());
    } else {
        v.push(("general.architecture", Kv::Str("qwen4exp".to_string())));
    }
    v
}

// ===== 3 パートのフィクスチャ =====
//
// | パート | テンソル | 型 | 次元 | バイト数 |
// |---|---|---|---|---|
// | 0 | token_embd.weight | F32 | [64,5] | 1,280 |
// | 0 | blk.0.attn_q.weight | Q8_0 | [64,2] | 136 |
// | 1 | blk.1.attn_k.weight | F32 | [64,2] | 512 |
// | 1 | blk.1.ffn_gate_exps.weight | IQ3_XXS | [256,2,8] | 1,568 |
// | 2 | blk.2.attn_q.weight | Q8_0 | [256,4] | 1,088 |
// | 2 | blk.2.ffn_up_exps.weight | IQ3_XXS | [256,4,8] | 3,136 |
//
// 全体 6 本 / 7,720 B。バイト数は ggml のブロック定義
// (F32 = 4 B/elem、Q8_0 = 32 elem/34 B、IQ3_XXS = 256 elem/98 B) から
// 独立に計算した値。

fn shard0_tensors() -> Vec<TensorSpec> {
    vec![
        ("token_embd.weight", vec![64, 5], T_F32, 0),
        ("blk.0.attn_q.weight", vec![64, 2], T_Q8_0, 1280),
    ]
}

fn shard1_tensors() -> Vec<TensorSpec> {
    vec![
        ("blk.1.attn_k.weight", vec![64, 2], T_F32, 0),
        ("blk.1.ffn_gate_exps.weight", vec![256, 2, 8], T_IQ3_XXS, 512),
    ]
}

fn shard2_tensors() -> Vec<TensorSpec> {
    vec![
        ("blk.2.attn_q.weight", vec![256, 4], T_Q8_0, 0),
        ("blk.2.ffn_up_exps.weight", vec![256, 4, 8], T_IQ3_XXS, 1088),
    ]
}

/// 1 パートの期待値。`quant` は (型名, 本数, バイト数) で型名の昇順。
struct ShardSpec {
    file: &'static str,
    no: u32,
    full_meta: bool,
    tensors: fn() -> Vec<TensorSpec>,
    quant: &'static [(&'static str, u64, u64)],
}

const SHARD_SPECS: [ShardSpec; 3] = [
    ShardSpec {
        file: "model-00001-of-00003.gguf",
        no: 0,
        full_meta: true,
        tensors: shard0_tensors,
        quant: &[("F32", 1, 1280), ("Q8_0", 1, 136)],
    },
    ShardSpec {
        file: "model-00002-of-00003.gguf",
        no: 1,
        full_meta: false,
        tensors: shard1_tensors,
        quant: &[("F32", 1, 512), ("IQ3_XXS", 1, 1568)],
    },
    ShardSpec {
        file: "model-00003-of-00003.gguf",
        no: 2,
        full_meta: true,
        tensors: shard2_tensors,
        quant: &[("IQ3_XXS", 1, 3136), ("Q8_0", 1, 1088)],
    },
];

const TOTAL_TENSORS: u64 = 6;
const TOTAL_BYTES: u64 = 7_720;

impl ShardSpec {
    fn bytes(&self) -> Vec<u8> {
        let tensors = (self.tensors)();
        let data_len = tensors
            .iter()
            .map(|t| t.3 + tensor_nbytes(t))
            .max()
            .unwrap_or(0);
        gguf_bytes(
            &shard_kvs(self.no, 3, TOTAL_TENSORS, self.full_meta),
            &tensors,
            data_len,
        )
    }

    fn tensor_count(&self) -> u64 {
        self.quant.iter().map(|(_, t, _)| *t).sum()
    }

    fn total_bytes(&self) -> u64 {
        self.quant.iter().map(|(_, _, b)| *b).sum()
    }
}

/// テンソル 1 本のバイト数 (データ長を実ファイルに合わせるためだけに使う)。
fn tensor_nbytes(spec: &TensorSpec) -> u64 {
    let (_, dims, ty, _) = spec;
    let ne: u64 = dims.iter().product();
    match *ty {
        T_F32 => ne * 4,
        T_Q8_0 => ne / 32 * 34,
        T_IQ3_XXS => ne / 256 * 98,
        other => panic!("unexpected type id {other}"),
    }
}

// ===== プロセス起動 =====

fn run_inspect_path(path: &Path, extra: &[&str]) -> Output {
    let mut args: Vec<std::ffi::OsString> = vec![path.as_os_str().to_os_string()];
    for e in extra {
        args.push(std::ffi::OsString::from(*e));
    }
    Command::new(env!("CARGO_BIN_EXE_denno"))
        .arg("inspect")
        .args(&args)
        .output()
        .expect("run denno inspect")
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("stdout utf8")
}

fn json_of(out: &Output) -> serde_json::Value {
    serde_json::from_str(&stdout_of(out)).expect("stdout is a single JSON object")
}

/// 失敗の共通契約: 非 0 / panic (101) ではない / stdout 空 / panic 文字列なし。
fn assert_clean_failure(out: &Output, what: &str) {
    let code = out
        .status
        .code()
        .unwrap_or_else(|| panic!("{what}: no exit code (killed by signal?)"));
    assert_ne!(code, 0, "{what}: must exit non-zero");
    assert_ne!(code, 101, "{what}: exit 101 means a panic: {}", stderr_of(out));
    assert!(
        out.stdout.is_empty(),
        "{what}: stdout must stay empty, got {:?}",
        stdout_of(out)
    );
    let e = stderr_of(out);
    assert!(!e.is_empty(), "{what}: failure reason must be on stderr");
    assert!(
        !e.contains("panicked"),
        "{what}: must not panic, stderr:\n{e}"
    );
    assert!(
        !e.contains("RUST_BACKTRACE"),
        "{what}: must not print a backtrace, stderr:\n{e}"
    );
}

// ===== 1. 本数とバイト数の合計 =====

#[test]
fn shard_tensor_counts_and_byte_sums_match() {
    let dir = TempDir::new("sums");
    let mut sum_tensors = 0u64;
    let mut sum_bytes = 0u64;

    for spec in &SHARD_SPECS {
        let p = dir.write(spec.file, &spec.bytes());
        let out = run_inspect_path(&p, &["--json"]);
        assert!(
            out.status.success(),
            "{}: {}",
            spec.file,
            stderr_of(&out)
        );
        let v = json_of(&out);

        assert_eq!(
            v["tensor_count"].as_u64(),
            Some(spec.tensor_count()),
            "{}: tensor_count",
            spec.file
        );
        assert_eq!(
            v["total_tensor_bytes"].as_u64(),
            Some(spec.total_bytes()),
            "{}: total_tensor_bytes",
            spec.file
        );
        assert_eq!(
            v["path"].as_str(),
            Some(p.display().to_string().as_str()),
            "{}: path echoes the inspected part",
            spec.file
        );

        // `quant` と `quant_breakdown` の合計がトップレベルの合計に一致する。
        for key in ["quant", "quant_breakdown"] {
            let arr = v[key]
                .as_array()
                .unwrap_or_else(|| panic!("{}: {key} must be an array", spec.file));
            let t: u64 = arr.iter().map(|e| e["tensors"].as_u64().unwrap()).sum();
            let b: u64 = arr.iter().map(|e| e["bytes"].as_u64().unwrap()).sum();
            assert_eq!(t, spec.tensor_count(), "{}: {key} tensor sum", spec.file);
            assert_eq!(b, spec.total_bytes(), "{}: {key} byte sum", spec.file);
        }

        sum_tensors += spec.tensor_count();
        sum_bytes += spec.total_bytes();
    }

    // 3 パートを足すと全体の宣言値 (split.tensors.count) と一致する。
    assert_eq!(sum_tensors, TOTAL_TENSORS);
    assert_eq!(sum_bytes, TOTAL_BYTES);
}

// ===== 2. 型ヒストグラム =====

#[test]
fn shard_quant_histogram_matches_expected_types() {
    let dir = TempDir::new("hist");
    for spec in &SHARD_SPECS {
        let p = dir.write(spec.file, &spec.bytes());
        let out = run_inspect_path(&p, &["--json"]);
        assert!(out.status.success(), "{}: {}", spec.file, stderr_of(&out));
        let v = json_of(&out);

        let arr = v["quant_breakdown"].as_array().expect("quant_breakdown array");
        assert_eq!(
            arr.len(),
            spec.quant.len(),
            "{}: one entry per ggml type",
            spec.file
        );
        for (i, (ty, tensors, bytes)) in spec.quant.iter().enumerate() {
            let e = &arr[i];
            assert_eq!(e["ty"].as_str(), Some(*ty), "{}: entry {i} type", spec.file);
            assert_eq!(
                e["tensors"].as_u64(),
                Some(*tensors),
                "{}: {ty} tensors",
                spec.file
            );
            assert_eq!(e["bytes"].as_u64(), Some(*bytes), "{}: {ty} bytes", spec.file);
            assert_eq!(e["mib"].as_u64(), Some(mib(*bytes)), "{}: {ty} mib", spec.file);
        }

        // `quant` は同じ内容 (pct_bp を持たないだけ)。
        let q = v["quant"].as_array().expect("quant array");
        assert_eq!(q.len(), arr.len(), "{}: quant/breakdown length", spec.file);
        for (a, b) in q.iter().zip(arr.iter()) {
            for key in ["ty", "tensors", "bytes", "mib"] {
                assert_eq!(a[key], b[key], "{}: quant vs breakdown {key}", spec.file);
            }
        }
    }
}

// ===== 3. JSON スキーマのパート間一致 =====

fn key_set(v: &serde_json::Value) -> Vec<String> {
    let mut k: Vec<String> = v
        .as_object()
        .expect("object")
        .keys()
        .cloned()
        .collect();
    k.sort();
    k
}

#[test]
fn json_schema_is_identical_across_shards() {
    let dir = TempDir::new("schema");
    let mut baseline: Option<(Vec<String>, Vec<String>, Vec<String>)> = None;

    for spec in &SHARD_SPECS {
        let p = dir.write(spec.file, &spec.bytes());
        let out = run_inspect_path(&p, &["--json"]);
        assert!(out.status.success(), "{}: {}", spec.file, stderr_of(&out));
        let v = json_of(&out);

        let top = key_set(&v);
        let quant = key_set(&v["quant"][0]);
        let breakdown = key_set(&v["quant_breakdown"][0]);
        match &baseline {
            None => baseline = Some((top, quant, breakdown)),
            Some((t, q, b)) => {
                assert_eq!(&top, t, "{}: top-level keys differ", spec.file);
                assert_eq!(&quant, q, "{}: quant entry keys differ", spec.file);
                assert_eq!(&breakdown, b, "{}: breakdown entry keys differ", spec.file);
            }
        }

        // ヘッダに無い項目は null でもキーは残る (shard 1 は部分メタデータ)。
        for key in ["layer_count", "hidden_size", "vocab_size"] {
            assert!(
                v.get(key).is_some(),
                "{}: missing key {key}",
                spec.file
            );
        }
        if !spec.full_meta {
            assert!(v["layer_count"].is_null(), "{}: partial meta layer_count", spec.file);
            assert!(v["vocab_size"].is_null(), "{}: partial meta vocab_size", spec.file);
        } else {
            assert_eq!(v["layer_count"].as_u64(), Some(4), "{}: layer_count", spec.file);
            assert_eq!(v["vocab_size"].as_u64(), Some(5), "{}: vocab_size", spec.file);
        }

        // 割合: 型名の昇順、各値は四捨五入、合計は 10000 の近傍。
        let arr = v["quant_breakdown"].as_array().expect("breakdown");
        let names: Vec<&str> = arr.iter().map(|e| e["ty"].as_str().unwrap()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        assert_eq!(names, sorted, "{}: breakdown must be sorted by type", spec.file);

        let total = v["total_tensor_bytes"].as_u64().unwrap();
        let mut sum_bp = 0u64;
        for e in arr {
            let bp = e["pct_bp"].as_u64().expect("pct_bp integer");
            assert_eq!(
                bp as u32,
                pct_bp(e["bytes"].as_u64().unwrap(), total),
                "{}: pct_bp formula",
                spec.file
            );
            sum_bp += bp;
        }
        assert!(
            sum_bp.abs_diff(10_000) <= arr.len() as u64,
            "{}: pct_bp sum {sum_bp} should be ~10000",
            spec.file
        );
    }
}

// ===== 4. メタデータだけのパート (テンソル 0 本) =====

#[test]
fn metadata_only_part_has_empty_histogram() {
    let dir = TempDir::new("metasonly");
    let p = dir.write(
        "model-00001-of-00002.gguf",
        &gguf_bytes(&shard_kvs(0, 2, TOTAL_TENSORS, true), &[], 0),
    );

    let out = run_inspect_path(&p, &["--json"]);
    assert!(out.status.success(), "stderr: {}", stderr_of(&out));
    let v = json_of(&out);
    assert_eq!(v["tensor_count"].as_u64(), Some(0));
    assert_eq!(v["total_tensor_bytes"].as_u64(), Some(0));
    assert_eq!(
        v["quant_breakdown"].as_array().map(|a| a.len()),
        Some(0),
        "no tensors -> empty breakdown"
    );
    assert_eq!(v["quant"].as_array().map(|a| a.len()), Some(0));

    // テキストの合計行は 0 本 / 0 MiB / 0.00%。
    let text = run_inspect_path(&p, &[]);
    assert!(text.status.success(), "stderr: {}", stderr_of(&text));
    let s = stdout_of(&text);
    let want_total = format!(
        "  {:<10} tensors={:<8} {:>12} MiB {:>7}%",
        "total", 0, 0, "0.00"
    );
    assert!(s.contains(&want_total), "missing {want_total:?} in:\n{s}");
}

// ===== 5. 途中で切れたパート (ヘッダの全位置) =====

#[test]
fn truncated_shard_at_any_header_offset_never_panics() {
    let dir = TempDir::new("trunc");
    // 最小メタデータ + 2 テンソルのパート (ヘッダ ~300 B)。
    let full = gguf_bytes(
        &shard_kvs(0, 3, TOTAL_TENSORS, false),
        &shard0_tensors(),
        0,
    );
    // 掃引が空回りしていないこと (ヘッダは数百バイトある)。
    assert!(full.len() >= 100, "fixture too small: {} B", full.len());

    // データ部 0 バイトなので、1 バイトでも欠ければヘッダがデータ部開始に
    // 届かない = すべての切断位置が失敗する。
    for cut in 0..full.len() {
        let p = dir.write(&format!("cut_{cut}.gguf"), &full[..cut]);
        let out = run_inspect_path(&p, &[]);
        assert_clean_failure(&out, &format!("truncated at {cut}/{}", full.len()));
    }
}

#[test]
fn truncated_data_is_not_read_by_inspect() {
    let dir = TempDir::new("truncdata");
    let spec = &SHARD_SPECS[2];
    let full = spec.bytes();

    // データ部の開始位置 (ヘッダ長を 32 に切り上げた所) を求める。
    // テンソルが 2 本あり、データ長は最終テンソルの終端まで。
    let data_start = {
        // ヘッダだけのファイルを作り、その長さを 32 に切り上げる。
        let header_only = gguf_bytes(
            &shard_kvs(spec.no, 3, TOTAL_TENSORS, spec.full_meta),
            &(spec.tensors)(),
            0,
        );
        header_only.len() as u64
    };
    assert!(data_start < full.len() as u64, "fixture must carry data");

    // データ部の直前で切る → ヘッダは読めるがデータ部開始がファイル終端を
    // 超えるので、範囲の不正として弾く (panic しない)。
    let p_cut = dir.write("cut_before_data.gguf", &full[..(data_start as usize - 1)]);
    assert_clean_failure(&run_inspect_path(&p_cut, &[]), "cut before data");

    // データ部の途中で切る → `inspect` はヘッダしか読まないので成功し、
    // ヘッダ由来の本数・バイト数は完全なファイルと同じ。
    for extra in [0u64, 1, 64] {
        let cut = (data_start + extra) as usize;
        let p = dir.write(&format!("cut_data_{extra}.gguf"), &full[..cut]);
        let out = run_inspect_path(&p, &["--json"]);
        assert!(
            out.status.success(),
            "cut at data_start+{extra}: {}",
            stderr_of(&out)
        );
        let v = json_of(&out);
        assert_eq!(
            v["tensor_count"].as_u64(),
            Some(spec.tensor_count()),
            "cut at data_start+{extra}: header-derived count"
        );
        assert_eq!(
            v["total_tensor_bytes"].as_u64(),
            Some(spec.total_bytes()),
            "cut at data_start+{extra}: header-derived bytes"
        );
    }
}

// ===== 6. テキスト出力と決定性 =====

#[test]
fn text_summary_per_shard_and_deterministic() {
    let dir = TempDir::new("text");
    for spec in &SHARD_SPECS {
        let p = dir.write(spec.file, &spec.bytes());

        let out = run_inspect_path(&p, &[]);
        assert!(out.status.success(), "{}: {}", spec.file, stderr_of(&out));
        let s = stdout_of(&out);

        let want_tensors = format!(
            "tensors: {} ({} MiB)",
            spec.tensor_count(),
            mib(spec.total_bytes())
        );
        assert!(s.contains(&want_tensors), "{}: missing {want_tensors:?}", spec.file);

        let total = spec.total_bytes();
        for (ty, tensors, bytes) in spec.quant {
            let bp = pct_bp(*bytes, total);
            let want = format!(
                "  {:<10} tensors={:<8} {:>12} MiB {:>7}%",
                ty,
                tensors,
                mib(*bytes),
                format!("{}.{:02}", bp / 100, bp % 100)
            );
            assert!(s.contains(&want), "{}: missing row {want:?}", spec.file);
        }

        // 同じファイルを 2 回で stdout が 1 バイトも変わらない。
        let again = run_inspect_path(&p, &[]);
        assert!(again.status.success(), "{}: {}", spec.file, stderr_of(&again));
        assert_eq!(
            s,
            stdout_of(&again),
            "{}: output must be deterministic",
            spec.file
        );
    }
}
