//! task 4454: safetensors ローダ (単一ファイル / 分割 index / MTP) の
//! 破損ヘッダ境界テスト。
//!
//! 対象:
//! - `denno_engine::load::WeightStore` (HF 形式 `model.safetensors` /
//!   `model.safetensors.index.json` + shard 群)
//! - `denno_engine::model::mtp::MtpModel` (mmap ベースの `MtpFile`)
//!
//! すべて CPU のみ・ネットワーク無し・一時ディレクトリ内で完結する。
//! 破損入力は「panic せず、有界メモリで `Err` を返す」ことを確認する。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::load::WeightStore;
use denno_engine::model::mtp::{expected_tensor_shapes, MtpConfig, MtpModel};

// ---------------------------------------------------------------------------
// 一時ディレクトリ (外部 crate を足さない)
// ---------------------------------------------------------------------------

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "denno-st-fuzz-4454-{}-{}-{}-{}",
            std::process::id(),
            tag,
            nanos,
            seq
        ));
        std::fs::create_dir_all(&path).unwrap();
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// safetensors バイト列の組み立て
// ---------------------------------------------------------------------------

/// 8 バイトのヘッダ長 + ヘッダ + データ、をそのまま書く。
fn wrap(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header);
    out.extend_from_slice(data);
    out
}

/// ヘッダ長だけ指定したファイル (境界テスト用)。
fn with_header_len(len: u64, tail: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + tail.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(tail);
    out
}

/// 生のヘッダ文字列 + データから safetensors ファイルを作る。
fn raw_file(header: &str, data: &[u8]) -> Vec<u8> {
    wrap(header.as_bytes(), data)
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// 昇順・隙間なしの data_offsets を持つヘッダを組み立てる。
/// `prefix` は `{` の直後にそのまま挿す (例: `"__metadata__":{},`).
struct StBuilder {
    header: String,
    data: Vec<u8>,
    count: usize,
}

impl StBuilder {
    fn new(prefix: &str) -> Self {
        StBuilder {
            header: format!("{{{prefix}"),
            data: Vec::new(),
            count: 0,
        }
    }

    fn add(&mut self, name: &str, dtype: &str, shape: &[u64], bytes: &[u8]) -> &mut Self {
        if self.count > 0 {
            self.header.push(',');
        }
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        let shape = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        self.header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape}],\"data_offsets\":[{start},{}]}}",
            self.data.len()
        ));
        self.count += 1;
        self
    }

    fn add_raw(&mut self, raw_entry: &str) -> &mut Self {
        if self.count > 0 {
            self.header.push(',');
        }
        self.header.push_str(raw_entry);
        self.count += 1;
        self
    }

    /// ヘッダに手書きしたエントリ用のデータ領域を後から足す。
    fn push_data(&mut self, bytes: &[u8]) -> &mut Self {
        self.data.extend_from_slice(bytes);
        self
    }

    fn finish(&self) -> Vec<u8> {
        let header = format!("{}}}", self.header);
        wrap(header.as_bytes(), &self.data)
    }
}

// ---------------------------------------------------------------------------
// WeightStore (単一ファイル / index) ヘルパー
// ---------------------------------------------------------------------------

fn weight_open_err(tag: &str, file_name: &str, bytes: &[u8]) -> String {
    let dir = TempDir::new(tag);
    std::fs::write(dir.join(file_name), bytes).unwrap();
    match WeightStore::open(dir.path()) {
        Ok(_) => panic!("{tag}: 破損 safetensors が Ok になった"),
        Err(e) => e.to_string(),
    }
}

fn single_file_err(tag: &str, bytes: &[u8]) -> String {
    weight_open_err(tag, "model.safetensors", bytes)
}

/// index.json と shard を書いて開く。shards は (ファイル名, バイト列)。
fn index_open_err(tag: &str, index: &serde_json::Value, shards: &[(&str, Vec<u8>)]) -> String {
    let dir = TempDir::new(tag);
    for (name, bytes) in shards {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(index).unwrap(),
    )
    .unwrap();
    match WeightStore::open(dir.path()) {
        Ok(_) => panic!("{tag}: 破損 index が Ok になった"),
        Err(e) => e.to_string(),
    }
}

// ---------------------------------------------------------------------------
// MTP ヘルパー
// ---------------------------------------------------------------------------

fn tiny_cfg() -> MtpConfig {
    MtpConfig {
        n_embd: 8,
        hc: 2,
        low_rank: 4,
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 4,
        n_rot: 2,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        n_expert: 4,
        n_expert_used: 2,
        n_ff_exp: 3,
        n_ff_shexp: 3,
        indexer_n_head: 2,
        indexer_head_dim: 2,
        indexer_top_k: 16,
    }
}

fn mtp_open_err(tag: &str, bytes: &[u8]) -> String {
    let dir = TempDir::new(tag);
    let path = dir.join("mtp.safetensors");
    std::fs::write(&path, bytes).unwrap();
    match MtpModel::open_with_config(&path, tiny_cfg()) {
        Ok(_) => panic!("{tag}: 破損 MTP safetensors が Ok になった"),
        Err(e) => e.to_string(),
    }
}

/// tiny config の期待テンソルを全て F32 で埋めた正常ファイル。
fn valid_tiny_mtp(prefix: &str) -> Vec<u8> {
    let cfg = tiny_cfg();
    let mut b = StBuilder::new(prefix);
    for (name, shape) in expected_tensor_shapes(&cfg) {
        let n: usize = shape.iter().product();
        let bytes = f32_le(&vec![0.5f32; n]);
        let shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
        b.add(&name, "F32", &shape, &bytes);
    }
    b.finish()
}

// ---------------------------------------------------------------------------
// WeightStore: 単一ファイルの破損ヘッダ
// ---------------------------------------------------------------------------

#[test]
fn single_file_rejects_huge_header_len() {
    let start = std::time::Instant::now();
    let err = single_file_err("huge-hlen", &with_header_len(u64::MAX, b""));
    assert!(!err.is_empty(), "エラー文が空");
    // 8 バイトのファイルで巨大ヘッダを確保しに行かないこと (有界メモリ)。
    assert!(
        start.elapsed().as_secs() < 5,
        "巨大ヘッダ長の拒否に時間がかかりすぎた: {err}"
    );
}

#[test]
fn single_file_rejects_zero_and_short_header_len() {
    for (tag, len) in [("hlen-zero", 0u64), ("hlen-short", 4u64)] {
        let err = single_file_err(tag, &with_header_len(len, b"{}"));
        assert!(!err.is_empty());
    }
}

#[test]
fn single_file_rejects_header_len_past_eof() {
    let err = single_file_err("hlen-past-eof", &with_header_len(1024, b"{}"));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn single_file_rejects_empty_and_tiny_file() {
    for (tag, bytes) in [
        ("empty", Vec::new()),
        ("one-byte", vec![0u8]),
        ("seven-bytes", vec![0u8; 7]),
    ] {
        let err = single_file_err(tag, &bytes);
        assert!(!err.is_empty());
    }
}

#[test]
fn single_file_rejects_truncated_json() {
    // ヘッダ長はファイル内に収まるが JSON が途中で切れている。
    let mut file = with_header_len(6, b"{\"a\":1");
    file.truncate(8 + 6);
    let err = single_file_err("truncated-json", &file);
    assert!(!err.is_empty());

    // ヘッダ長 > 実ヘッダ長 (末尾にデータ扱いのバイトが残る)。
    let err = single_file_err("header-too-long", &raw_file("{\"a\":1}", &[]));
    assert!(!err.is_empty());
}

#[test]
fn single_file_rejects_non_utf8_header() {
    let header = b"{\"a\":\"\xff\xfe\"}";
    let err = single_file_err("non-utf8", &wrap(header, &[]));
    assert!(!err.is_empty());
}

#[test]
fn single_file_rejects_out_of_bounds_offsets() {
    let header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4096]}}";
    let err = single_file_err("oob", &raw_file(header, &[0u8; 4]));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn single_file_rejects_start_after_end() {
    let header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}";
    let err = single_file_err("start-after-end", &raw_file(header, &[0u8; 8]));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn single_file_rejects_overlapping_offsets() {
    let header = concat!(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},",
        "\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[2,6]}}"
    );
    let err = single_file_err("overlap", &raw_file(header, &[0u8; 6]));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn single_file_rejects_gap_before_first_tensor() {
    let header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    let err = single_file_err("gap", &raw_file(header, &[0u8; 8]));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn single_file_rejects_invalid_dtype_strings() {
    for dtype in ["F8_E4M3", "NOT_A_DTYPE", "", "f32"] {
        let header =
            format!("{{\"a\":{{\"dtype\":\"{dtype}\",\"shape\":[1],\"data_offsets\":[0,4]}}}}");
        let err = single_file_err("bad-dtype", &raw_file(&header, &[0u8; 4]));
        assert!(!err.is_empty(), "dtype={dtype:?} err={err}");
    }
}

#[test]
fn single_file_rejects_shape_overflow() {
    let start = std::time::Instant::now();
    for shape in [
        format!("[{},2]", u64::MAX),
        format!("[{},{}]", 1u64 << 32, 1u64 << 32),
    ] {
        let header =
            format!("{{\"a\":{{\"dtype\":\"F32\",\"shape\":{shape},\"data_offsets\":[0,0]}}}}");
        let err = single_file_err("shape-overflow", &raw_file(&header, &[]));
        assert!(!err.is_empty(), "shape={shape} err={err}");
    }
    // 巨大 shape を信じて確保しに行かないこと。
    assert!(start.elapsed().as_secs() < 5, "shape 桁あふれの拒否が遅い");
}

#[test]
fn single_file_rejects_misaligned_byte_length() {
    // F32 shape [2] は 8 バイト必要だが data_offsets の幅が 4。
    let header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    let err = single_file_err("misaligned", &raw_file(header, &[0u8; 4]));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn single_file_rejects_duplicate_tensor_keys() {
    // serde_json は後勝ちで畳むため、ローダ側で検出できないと静かに通る。
    let header = concat!(
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},",
        "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}"
    );
    let err = single_file_err("dup-key", &raw_file(header, &f32_le(&[1.0])));
    assert!(err.contains("重複"), "err={err}");
}

#[test]
fn single_file_rejects_duplicate_metadata_key() {
    // safetensors crate の Metadata は `__metadata__` の重複を deserialize で
    // 拒否する。ローダはその Err をそのまま返す (panic しない)。
    let header = concat!(
        "{\"__metadata__\":{},\"__metadata__\":{},",
        "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}"
    );
    let err = single_file_err("dup-meta", &raw_file(header, &f32_le(&[2.5])));
    assert!(!err.is_empty(), "err={err}");
}

// ---------------------------------------------------------------------------
// WeightStore: index.json の敵対的入力
// ---------------------------------------------------------------------------

fn valid_single_shard(name: &str) -> Vec<u8> {
    let mut b = StBuilder::new("");
    b.add(name, "F32", &[2], &f32_le(&[1.0, 2.0]));
    b.finish()
}

#[test]
fn index_rejects_path_traversal_shard_names() {
    let bad_names = [
        "../../etc/passwd",
        "/etc/passwd",
        "sub/model.safetensors",
        "..",
        ".",
        "",
        "a\\b.safetensors",
        "model\0.safetensors",
    ];
    for bad in bad_names {
        let index = serde_json::json!({ "weight_map": { "w": bad } });
        let err = index_open_err("traversal", &index, &[]);
        assert!(
            err.contains("不正な shard 名"),
            "bad={bad:?} が拒否されていない: {err}"
        );
    }
}

#[test]
fn index_rejects_missing_or_malformed_weight_map() {
    for (tag, index) in [
        ("no-weight-map", serde_json::json!({ "metadata": {} })),
        (
            "weight-map-not-object",
            serde_json::json!({ "weight_map": [] }),
        ),
        ("weight-map-empty", serde_json::json!({ "weight_map": {} })),
        (
            "weight-map-non-string",
            serde_json::json!({ "weight_map": { "w": 5 } }),
        ),
    ] {
        let err = index_open_err(tag, &index, &[]);
        assert!(!err.is_empty(), "{tag}: エラー文が空");
    }
}

#[test]
fn index_rejects_unparsable_json() {
    let dir = TempDir::new("index-bad-json");
    std::fs::write(dir.join("model.safetensors.index.json"), b"{not json").unwrap();
    match WeightStore::open(dir.path()) {
        Ok(_) => panic!("壊れた index.json が Ok になった"),
        Err(e) => assert!(!e.to_string().is_empty()),
    }
}

#[test]
fn index_rejects_missing_shard_file() {
    let index = serde_json::json!({
        "weight_map": { "w": "model-00001-of-00001.safetensors" }
    });
    let err = index_open_err("missing-shard", &index, &[]);
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn index_rejects_duplicate_tensor_across_shards() {
    let index = serde_json::json!({
        "weight_map": {
            "w": "model-00001-of-00002.safetensors",
            "w2": "model-00002-of-00002.safetensors"
        }
    });
    let shards = [
        ("model-00001-of-00002.safetensors", valid_single_shard("w")),
        ("model-00002-of-00002.safetensors", valid_single_shard("w")),
    ];
    let err = index_open_err("dup-across", &index, &shards);
    assert!(err.contains("複数の shard"), "err={err}");
}

#[test]
fn index_rejects_duplicate_key_in_shard_header() {
    let header = concat!(
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},",
        "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}"
    );
    let index = serde_json::json!({
        "weight_map": { "w": "model-00001-of-00001.safetensors" }
    });
    let shards = [(
        "model-00001-of-00001.safetensors",
        raw_file(header, &f32_le(&[1.0])),
    )];
    let err = index_open_err("dup-in-shard", &index, &shards);
    assert!(err.contains("重複"), "err={err}");
}

#[test]
fn index_rejects_corrupt_shard_bytes() {
    let index = serde_json::json!({
        "weight_map": { "w": "model-00001-of-00001.safetensors" }
    });
    let shards = [(
        "model-00001-of-00001.safetensors",
        with_header_len(u64::MAX, b""),
    )];
    let err = index_open_err("corrupt-shard", &index, &shards);
    assert!(!err.is_empty());
}

#[test]
fn index_accepts_valid_sharded_checkpoint() {
    let dir = TempDir::new("valid-sharded");
    std::fs::write(
        dir.join("model-00001-of-00002.safetensors"),
        valid_single_shard("w1"),
    )
    .unwrap();
    std::fs::write(
        dir.join("model-00002-of-00002.safetensors"),
        valid_single_shard("w2"),
    )
    .unwrap();
    let index = serde_json::json!({
        "weight_map": {
            "w1": "model-00001-of-00002.safetensors",
            "w2": "model-00002-of-00002.safetensors"
        }
    });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
    let ws = WeightStore::open(dir.path()).unwrap();
    assert_eq!(ws.get_f32("w1").unwrap(), vec![1.0, 2.0]);
    assert_eq!(ws.get_f32("w2").unwrap(), vec![1.0, 2.0]);
}

// ---------------------------------------------------------------------------
// MTP (MtpFile) の破損ヘッダ
// ---------------------------------------------------------------------------

#[test]
fn mtp_rejects_huge_header_len() {
    let start = std::time::Instant::now();
    let err = mtp_open_err("mtp-huge-hlen", &with_header_len(u64::MAX, b""));
    assert!(!err.is_empty());
    assert!(start.elapsed().as_secs() < 5, "巨大ヘッダ長の拒否が遅い");
}

#[test]
fn mtp_rejects_zero_header_len() {
    let err = mtp_open_err("mtp-hlen-zero", &with_header_len(0, b""));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn mtp_rejects_header_len_past_eof() {
    let err = mtp_open_err("mtp-past-eof", &with_header_len(4096, b"{}"));
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn mtp_rejects_too_short_file() {
    for (tag, bytes) in [("mtp-empty", Vec::new()), ("mtp-seven", vec![0u8; 7])] {
        let err = mtp_open_err(tag, &bytes);
        assert!(!err.is_empty());
    }
}

#[test]
fn mtp_rejects_truncated_json() {
    let mut file = with_header_len(4, b"{\"a\"");
    file.truncate(12);
    let err = mtp_open_err("mtp-truncated", &file);
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn mtp_rejects_non_object_header() {
    let err = mtp_open_err("mtp-non-object", &raw_file("[1,2,3]", &[]));
    assert!(err.contains("object"), "err={err}");
}

#[test]
fn mtp_rejects_start_after_end() {
    let mut b = StBuilder::new("");
    b.add_raw("\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}");
    let err = mtp_open_err("mtp-start-end", &b.finish());
    assert!(!err.is_empty(), "err={err}");
}

#[test]
fn mtp_rejects_end_out_of_bounds() {
    let mut b = StBuilder::new("");
    b.add_raw("\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4096]}");
    let err = mtp_open_err("mtp-oob", &b.finish());
    assert!(err.contains("データ領域"), "err={err}");
}

#[test]
fn mtp_rejects_overlapping_data() {
    let mut b = StBuilder::new("");
    b.add_raw("\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}");
    b.add_raw("\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[2,6]}");
    b.push_data(&[0u8; 6]);
    let err = mtp_open_err("mtp-overlap", &b.finish());
    assert!(err.contains("重なっている"), "err={err}");
}

#[test]
fn mtp_rejects_invalid_dtype() {
    for dtype in ["F8_E4M3", "NOT_A_DTYPE", ""] {
        let mut b = StBuilder::new("");
        b.add_raw(&format!(
            "\"a\":{{\"dtype\":\"{dtype}\",\"shape\":[1],\"data_offsets\":[0,0]}}"
        ));
        let err = mtp_open_err("mtp-dtype", &b.finish());
        assert!(!err.is_empty(), "dtype={dtype:?} err={err}");
    }
}

#[test]
fn mtp_rejects_shape_overflow() {
    let start = std::time::Instant::now();
    for shape in [
        format!("[{},2]", u64::MAX),
        format!("[{},{}]", 1u64 << 32, 1u64 << 32),
    ] {
        let mut b = StBuilder::new("");
        b.add_raw(&format!(
            "\"a\":{{\"dtype\":\"F32\",\"shape\":{shape},\"data_offsets\":[0,0]}}"
        ));
        let err = mtp_open_err("mtp-shape-overflow", &b.finish());
        assert!(err.contains("桁あふれ"), "shape={shape} err={err}");
    }
    assert!(start.elapsed().as_secs() < 5, "shape 桁あふれの拒否が遅い");
}

#[test]
fn mtp_rejects_misaligned_byte_length() {
    let mut b = StBuilder::new("");
    b.add_raw("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}");
    b.push_data(&[0u8; 4]);
    let err = mtp_open_err("mtp-misaligned", &b.finish());
    assert!(err.contains("期待バイト数"), "err={err}");
}

#[test]
fn mtp_rejects_bad_data_offsets() {
    for (tag, offsets) in [
        ("mtp-offsets-len", "[0]"),
        ("mtp-offsets-3", "[0,4,8]"),
        ("mtp-offsets-negative", "[-1,4]"),
        ("mtp-offsets-string", "[\"0\",4]"),
        ("mtp-offsets-object", "{}"),
    ] {
        let mut b = StBuilder::new("");
        b.add_raw(&format!(
            "\"a\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":{offsets}}}"
        ));
        let err = mtp_open_err(tag, &b.finish());
        assert!(!err.is_empty(), "{tag}: err={err}");
    }
}

#[test]
fn mtp_rejects_missing_dtype_or_shape() {
    let mut b = StBuilder::new("");
    b.add_raw("\"a\":{\"shape\":[1],\"data_offsets\":[0,4]}");
    let err = mtp_open_err("mtp-no-dtype", &b.finish());
    assert!(err.contains("dtype"), "err={err}");

    let mut b = StBuilder::new("");
    b.add_raw("\"a\":{\"dtype\":\"F32\",\"data_offsets\":[0,4]}");
    let err = mtp_open_err("mtp-no-shape", &b.finish());
    assert!(err.contains("shape"), "err={err}");
}

#[test]
fn mtp_rejects_duplicate_tensor_keys() {
    let header = concat!(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},",
        "\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}"
    );
    let err = mtp_open_err("mtp-dup-key", &raw_file(header, &f32_le(&[1.0, 2.0])));
    assert!(err.contains("重複"), "err={err}");
}

#[test]
fn mtp_allows_duplicate_metadata_key() {
    let bytes = valid_tiny_mtp("\"__metadata__\":{},\"__metadata__\":{},");
    let dir = TempDir::new("mtp-dup-meta-ok");
    let path = dir.join("mtp.safetensors");
    std::fs::write(&path, bytes).unwrap();
    let m = MtpModel::open_with_config(&path, tiny_cfg()).unwrap();
    assert_eq!(m.tensor_count(), expected_tensor_shapes(&tiny_cfg()).len());
}

#[test]
fn mtp_accepts_valid_tiny_file() {
    let dir = TempDir::new("mtp-valid");
    let path = dir.join("mtp.safetensors");
    std::fs::write(&path, valid_tiny_mtp("")).unwrap();
    let m = MtpModel::open_with_config(&path, tiny_cfg()).unwrap();
    assert_eq!(m.tensor_count(), 31);
}
