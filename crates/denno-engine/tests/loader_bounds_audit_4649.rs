//! task 4649: safetensors / `model.safetensors.index.json` / `config.json` の
//! 敵対的・壊れた入力に対するローダ境界監査 (CPU のみ・ネットワーク無し)。
//!
//! 目的は「壊れたメタデータが panic / 0 除算 / 範囲外スライス / SIGBUS /
//! 過大確保に進まず、説明付きの `Err` になる」ことを固定すること。実モデルや
//! 外部ダウンロードは使わず、`std::env::temp_dir()` 配下の一意なディレクトリに
//! 合成バイト列だけを書く。ディレクトリは `Drop` で必ず削除する。
//!
//! 監査対象:
//! - `denno_engine::load::WeightStore` (safetensors ヘッダ / shard index)
//! - `denno_engine::model::load_model` (config.json の形状・必須キー・model_type)

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::load::WeightStore;
use denno_engine::model::load_model;
use denno_engine::quant::QuantMode;

// ---------------------------------------------------------------------------
// 一時ディレクトリ (Drop で必ず削除)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("denno_audit4649_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.0.join(name), bytes).expect("write file");
    }

    fn write_config(&self, cfg: &serde_json::Value) {
        let bytes = serde_json::to_vec(cfg).expect("json");
        std::fs::write(self.0.join("config.json"), bytes).expect("config.json");
    }

    fn write_index(&self, weight_map: serde_json::Value) {
        let index = serde_json::json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map,
        });
        let bytes = serde_json::to_vec(&index).expect("json");
        std::fs::write(self.0.join("model.safetensors.index.json"), bytes).expect("index.json");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// safetensors バイト列の組み立て
// ---------------------------------------------------------------------------

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// 8-byte LE ヘッダ長 + JSON ヘッダ + データ本体。
fn st_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

/// ヘッダ長プレフィックスだけを任意の u64 に差し替えたバッファ。
fn st_bytes_with_len(declared_len: u64, header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&declared_len.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

fn single_tensor_header(shape: &str, start: usize, end: usize) -> String {
    format!(
        r#"{{"w":{{"dtype":"F32","shape":[{}],"data_offsets":[{},{}]}}}}"#,
        shape, start, end
    )
}

fn open_err(dir: &TempDir) -> String {
    match WeightStore::open(dir.path()) {
        Ok(_) => panic!("壊れた入力で WeightStore::open が成功してはいけない"),
        Err(e) => format!("{e:#}"),
    }
}

// ---------------------------------------------------------------------------
// 1. safetensors ヘッダの境界
// ---------------------------------------------------------------------------

#[test]
fn file_shorter_than_eight_bytes_is_rejected() {
    // 8 バイトの長さプレフィックスに満たないファイルは、どの長さでも Err。
    for len in [0usize, 1, 4, 7] {
        let dir = TempDir::new(&format!("short{len}"));
        dir.write("model.safetensors", &vec![0u8; len]);
        assert!(WeightStore::open(dir.path()).is_err(), "len={len}");
    }
}

#[test]
fn declared_header_len_exceeding_file_is_rejected() {
    // 実ファイルは 8 + 2("{}") バイトしか無いのに 4096 と宣言。
    let dir = TempDir::new("len-past-eof");
    dir.write("model.safetensors", &st_bytes_with_len(4096, "{}", &[]));
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn header_len_u64_max_is_rejected_without_allocation() {
    // 8 + u64::MAX は checked_add で落ち、確保に進まない。
    let dir = TempDir::new("len-u64max");
    dir.write("model.safetensors", &st_bytes_with_len(u64::MAX, "{}", &[]));
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn non_utf8_header_json_is_rejected() {
    let dir = TempDir::new("bad-utf8");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&[0xFF, 0xFE]); // 不正な UTF-8
    dir.write("model.safetensors", &bytes);
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn invalid_json_header_is_rejected() {
    for (tag, header) in [("not-json", "not-json"), ("truncated", r#"{"w":{"dtype""#)] {
        let dir = TempDir::new(tag);
        dir.write("model.safetensors", &st_bytes(header, &[]));
        assert!(WeightStore::open(dir.path()).is_err(), "header={header:?}");
    }
}

#[test]
fn data_offsets_start_after_end_is_rejected() {
    // start(8) > end(4)
    let dir = TempDir::new("start-gt-end");
    dir.write(
        "model.safetensors",
        &st_bytes(&single_tensor_header("1", 8, 4), &f32_bytes(&[0.0; 3])),
    );
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn data_offsets_end_beyond_data_is_rejected() {
    // データは 4 バイトしか無いのに [0,8] を指す。
    let dir = TempDir::new("end-oob");
    dir.write(
        "model.safetensors",
        &st_bytes(&single_tensor_header("2", 0, 8), &f32_bytes(&[1.0])),
    );
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn shape_product_overflow_usize_max_is_rejected() {
    // shape の総積が usize を溢れる。crate は checked_mul で ValidationOverflow。
    let dir = TempDir::new("shape-overflow");
    let header = r#"{"w":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,16]}}"#;
    dir.write(
        "model.safetensors",
        &st_bytes(header, &f32_bytes(&[0.0; 4])),
    );
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn dtype_byte_length_mismatch_is_rejected() {
    // F16 shape [2] は 4 バイト必要だが data_offsets は 2 バイト分。
    let dir = TempDir::new("dtype-len");
    let header = r#"{"w":{"dtype":"F16","shape":[2],"data_offsets":[0,2]}}"#;
    dir.write("model.safetensors", &st_bytes(header, &[0u8; 2]));
    assert!(WeightStore::open(dir.path()).is_err());
}

// ---------------------------------------------------------------------------
// 2. model.safetensors.index.json の敵対的入力
// ---------------------------------------------------------------------------

fn valid_shard() -> Vec<u8> {
    st_bytes(&single_tensor_header("1", 0, 4), &f32_bytes(&[1.0]))
}

#[test]
fn index_shard_name_path_traversal_is_rejected() {
    for (tag, bad) in [
        ("dotdot", "../outside.safetensors"),
        ("subdir", "sub/model.safetensors"),
        ("backslash", "..\\outside.safetensors"),
        ("nul", "model.safetensors\0"),
    ] {
        let dir = TempDir::new(tag);
        dir.write("outside.safetensors", &valid_shard());
        dir.write_index(serde_json::json!({ "w": bad }));
        assert!(WeightStore::open(dir.path()).is_err(), "shard={bad:?}");
    }
}

#[test]
fn index_absolute_shard_path_is_rejected() {
    let dir = TempDir::new("abs");
    let abs = dir.path().join("outside.safetensors");
    let abs = abs.to_string_lossy().to_string();
    dir.write("outside.safetensors", &valid_shard());
    dir.write_index(serde_json::json!({ "w": abs }));
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn index_pointing_at_missing_shard_is_rejected() {
    let dir = TempDir::new("missing-shard");
    dir.write_index(serde_json::json!({ "w": "model-00001-of-00002.safetensors" }));
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn index_duplicate_tensor_name_across_shards_is_rejected() {
    // 同名テンソル `w` が 2 shard に存在する → どちらを読むか不定なので拒否。
    let dir = TempDir::new("dup-name");
    dir.write("s0.safetensors", &valid_shard());
    dir.write("s1.safetensors", &valid_shard());
    dir.write_index(serde_json::json!({
        "w": "s0.safetensors",
        "w_again": "s1.safetensors"
    }));
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn index_empty_weight_map_is_rejected() {
    let dir = TempDir::new("empty-map");
    dir.write_index(serde_json::json!({}));
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn index_malformed_json_is_rejected() {
    let dir = TempDir::new("index-badjson");
    dir.write("model.safetensors.index.json", b"{not json");
    assert!(WeightStore::open(dir.path()).is_err());
}

#[test]
fn index_non_object_weight_map_is_rejected() {
    let dir = TempDir::new("map-not-obj");
    dir.write_index(serde_json::json!(["model.safetensors"]));
    assert!(WeightStore::open(dir.path()).is_err());
}

// ---------------------------------------------------------------------------
// 3. config.json の退化・不整合
// ---------------------------------------------------------------------------

fn base_qwen2_cfg() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "vocab_size": 8,
        "num_hidden_layers": 1
    })
}

fn config_err(dir: &TempDir) -> String {
    match load_model(dir.path(), QuantMode::Fp32) {
        Ok(_) => panic!("壊れた config.json でロードが成功してはいけない"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn zero_required_dimensions_are_rejected_before_weights() {
    let cases = [
        ("num_hidden_layers", "num_hidden_layers が 0"),
        ("hidden_size", "hidden_size が 0"),
        ("num_attention_heads", "num_attention_heads が 0"),
        ("num_key_value_heads", "num_key_value_heads が 0"),
        ("vocab_size", "vocab_size が 0"),
    ];
    for (key, want) in cases {
        let dir = TempDir::new(&format!("zero-{key}"));
        let mut cfg = base_qwen2_cfg();
        cfg[key] = serde_json::json!(0);
        dir.write_config(&cfg);
        let m = config_err(&dir);
        assert!(m.contains(want), "{key}: {m}");
        // 重みを開く前に拒否していること。
        assert!(
            !m.contains("重みファイル"),
            "{key}: 重みを開こうとした: {m}"
        );
    }
}

#[test]
fn kv_heads_greater_than_heads_is_rejected() {
    let dir = TempDir::new("kv-gt-heads");
    let mut cfg = base_qwen2_cfg();
    cfg["num_attention_heads"] = serde_json::json!(2);
    cfg["num_key_value_heads"] = serde_json::json!(4);
    dir.write_config(&cfg);
    let m = config_err(&dir);
    assert!(m.contains("整数倍でない"), "{m}");
    assert!(!m.contains("重みファイル"), "{m}");
}

#[test]
fn hidden_size_not_divisible_by_heads_is_rejected() {
    let dir = TempDir::new("hidden-not-div");
    let mut cfg = base_qwen2_cfg();
    cfg["hidden_size"] = serde_json::json!(10);
    cfg["num_attention_heads"] = serde_json::json!(3);
    cfg["num_key_value_heads"] = serde_json::json!(1);
    dir.write_config(&cfg);
    let m = config_err(&dir);
    assert!(m.contains("と違う"), "{m}");
    assert!(!m.contains("重みファイル"), "{m}");
}

#[test]
fn missing_required_config_fields_are_rejected() {
    for key in [
        "hidden_size",
        "num_attention_heads",
        "intermediate_size",
        "vocab_size",
        "num_hidden_layers",
    ] {
        let dir = TempDir::new(&format!("missing-{key}"));
        let mut cfg = base_qwen2_cfg();
        cfg.as_object_mut().unwrap().remove(key);
        dir.write_config(&cfg);
        let m = config_err(&dir);
        assert!(m.contains(key), "{key}: {m}");
        assert!(
            !m.contains("重みファイル"),
            "{key}: 重みを開こうとした: {m}"
        );
    }
}

#[test]
fn unknown_model_type_is_rejected() {
    for ty in ["llama", "gemma", "unknown", ""] {
        let dir = TempDir::new("bad-model-type");
        let mut cfg = base_qwen2_cfg();
        cfg["model_type"] = serde_json::json!(ty);
        dir.write_config(&cfg);
        let m = config_err(&dir);
        assert!(m.contains("未対応の model_type"), "model_type={ty:?}: {m}");
    }
}

#[test]
fn unknown_architectures_metadata_does_not_break_dispatch() {
    // ローダは `architectures` ではなく `model_type` で振り分ける。未知の
    // `architectures` は無視され、panic せず重み解決へ進む (重みが無ければ Err)。
    let dir = TempDir::new("bad-arch");
    let mut cfg = base_qwen2_cfg();
    cfg["architectures"] = serde_json::json!(["BogusForCausalLM"]);
    dir.write_config(&cfg);
    let m = config_err(&dir);
    assert!(!m.contains("未対応の model_type"), "{m}");
    assert!(m.contains("重みファイル"), "{m}");
}

#[test]
fn malformed_config_json_is_rejected() {
    let dir = TempDir::new("bad-config");
    dir.write("config.json", b"{not json");
    assert!(load_model(dir.path(), QuantMode::Fp32).is_err());

    // 妥当な JSON だが object ではない → 未対応の model_type。
    let dir = TempDir::new("array-config");
    dir.write("config.json", b"[]");
    let m = config_err(&dir);
    assert!(m.contains("未対応の model_type"), "{m}");
}
