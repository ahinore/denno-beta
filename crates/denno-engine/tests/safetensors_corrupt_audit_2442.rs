//! P2442: `denno_engine::load` の safetensors ヘッダ境界監査。
//!
//! 敵対的ヘッダ (巨大ヘッダ長プレフィックス、データ領域外を指す
//! `data_offsets`、`start > end`、テンソル間の重複・隙間、shape と
//! バイト長の不一致、未知 dtype) を与えても panic / 過大確保せず
//! `Err` を返すことを固定する。index.json の shard 名検証と、
//! shard 間のテンソル名重複の拒否も固定する。
//!
//! 一時ディレクトリは Drop で必ず削除する。

use denno_engine::load::WeightStore;
use std::path::{Path, PathBuf};

/// テスト用の一時モデルディレクトリ。Drop で丸ごと削除する。
struct TempModel {
    dir: PathBuf,
}

impl TempModel {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "denno-st-2442-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn dir(&self) -> &Path {
        &self.dir
    }

    /// 生バイト列を `model.safetensors` として書き出す。
    fn write_model(&self, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join("model.safetensors");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn write_file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn write_index(&self, weight_map: serde_json::Value) {
        let index = serde_json::json!({
            "metadata": {"total_size": 0},
            "weight_map": weight_map,
        });
        std::fs::write(
            self.dir.join("model.safetensors.index.json"),
            serde_json::to_string(&index).unwrap(),
        )
        .unwrap();
    }
}

impl Drop for TempModel {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// 8-byte LE ヘッダ長 + JSON ヘッダ + データ本体から safetensors を組み立てる。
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

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// 単一テンソル `w` の F32 ヘッダ。
fn f32_header(shape: &str, start: usize, end: usize) -> String {
    format!(
        r#"{{"w":{{"dtype":"F32","shape":[{}],"data_offsets":[{},{}]}}}}"#,
        shape, start, end
    )
}

// ---------------------------------------------------------------------------
// 1. ヘッダ長プレフィックスの境界
// ---------------------------------------------------------------------------

#[test]
fn huge_header_len_prefixes_are_rejected_without_allocation() {
    for (tag, len) in [
        ("u64-max", u64::MAX),
        ("usize-max", usize::MAX as u64),
        ("just-over-crate-cap", 100_000_001),
        ("one-byte-over-file", 9),
    ] {
        let model = TempModel::new(tag);
        model.write_model(&st_bytes_with_len(len, "{}", &[]));
        let r = WeightStore::open(model.dir());
        assert!(r.is_err(), "declared header len {} must be rejected", len);
    }
}

#[test]
fn header_len_shorter_than_json_is_rejected() {
    // 実ヘッダは 50 バイトだが 10 バイトと宣言 → JSON が途中で切れる
    let header = f32_header("1", 0, 4);
    let model = TempModel::new("short-len");
    model.write_model(&st_bytes_with_len(10, &header, &f32_bytes(&[1.0])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn trailing_bytes_after_data_are_rejected() {
    let header = f32_header("1", 0, 4);
    let mut bytes = st_bytes(&header, &f32_bytes(&[1.0]));
    bytes.extend_from_slice(&[0u8; 3]);
    let model = TempModel::new("trailing");
    model.write_model(&bytes);
    assert!(WeightStore::open(model.dir()).is_err());
}

// ---------------------------------------------------------------------------
// 2. data_offsets の境界
// ---------------------------------------------------------------------------

#[test]
fn offsets_beyond_data_are_rejected() {
    // データ 4 バイトしかないのに [0,8] を指す
    let model = TempModel::new("oob-end");
    model.write_model(&st_bytes(&f32_header("2", 0, 8), &f32_bytes(&[1.0])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn reversed_offsets_are_rejected() {
    let model = TempModel::new("reversed");
    model.write_model(&st_bytes(
        &f32_header("1", 8, 4),
        &f32_bytes(&[0.0, 0.0, 0.0]),
    ));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn overlapping_tensor_offsets_are_rejected() {
    // 2 テンソルが同じ領域 [0,4] を指す
    let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let model = TempModel::new("overlap");
    model.write_model(&st_bytes(header, &f32_bytes(&[1.0])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn gap_between_tensor_offsets_is_rejected() {
    // a=[0,4], b=[8,12] は 4 バイトの隙間がある
    let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#;
    let model = TempModel::new("gap");
    model.write_model(&st_bytes(header, &f32_bytes(&[1.0, 0.0, 2.0])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn contiguous_two_tensor_layout_is_accepted() {
    // 正常系: a=[0,4], b=[4,12] は隣接して連続
    let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
    let model = TempModel::new("contiguous");
    model.write_model(&st_bytes(header, &f32_bytes(&[1.0, 2.0, 3.0])));
    let ws = WeightStore::open(model.dir()).unwrap();
    assert_eq!(ws.get_f32("a").unwrap(), vec![1.0]);
    assert_eq!(ws.get_f32("b").unwrap(), vec![2.0, 3.0]);
}

// ---------------------------------------------------------------------------
// 3. shape とバイト長の不一致
// ---------------------------------------------------------------------------

#[test]
fn shape_byte_length_mismatch_is_rejected() {
    // shape [2,2] F32 = 16 バイト必要だが offsets は 8 バイト分
    let model = TempModel::new("shape-short");
    model.write_model(&st_bytes(&f32_header("2,2", 0, 8), &f32_bytes(&[1.0, 2.0])));
    assert!(WeightStore::open(model.dir()).is_err());

    // 逆に offsets が shape より広い (shape [2] で 12 バイト)
    let model = TempModel::new("shape-long");
    model.write_model(&st_bytes(
        &f32_header("2", 0, 12),
        &f32_bytes(&[1.0, 2.0, 3.0]),
    ));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn overflowing_shape_dimension_is_rejected_not_panicking() {
    // 2 * 4611686018427387900 は usize で溢れる (crate の checked_mul で弾く)
    let header = r#"{"w":{"dtype":"F32","shape":[2,4611686018427387900],"data_offsets":[0,16]}}"#;
    let model = TempModel::new("shape-overflow");
    model.write_model(&st_bytes(header, &f32_bytes(&[0.0; 4])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn zero_length_and_scalar_tensors_are_accepted() {
    // shape [0] は 0 バイト、shape [] はスカラー 1 要素
    let header = r#"{"z":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#;
    let model = TempModel::new("zero-scalar");
    model.write_model(&st_bytes(header, &f32_bytes(&[4.5])));
    let ws = WeightStore::open(model.dir()).unwrap();
    assert!(ws.get_f32("z").unwrap().is_empty());
    assert_eq!(ws.get_f32("s").unwrap(), vec![4.5]);
}

// ---------------------------------------------------------------------------
// 4. dtype
// ---------------------------------------------------------------------------

#[test]
fn unknown_dtype_string_is_rejected_at_open() {
    let header = r#"{"w":{"dtype":"QWEN9","shape":[1],"data_offsets":[0,4]}}"#;
    let model = TempModel::new("dtype-unknown");
    model.write_model(&st_bytes(header, &f32_bytes(&[1.0])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn known_but_unsupported_dtypes_error_on_read_not_panic() {
    // crate は I32/U8/F64 を解釈できるが tensor_to_f32 は F32/F16/BF16 のみ対応
    for (tag, dtype, size) in [("i32", "I32", 4usize), ("u8", "U8", 1), ("f64", "F64", 8)] {
        let header = format!(
            r#"{{"w":{{"dtype":"{}","shape":[1],"data_offsets":[0,{}]}}}}"#,
            dtype, size
        );
        let model = TempModel::new(tag);
        model.write_model(&st_bytes(&header, &vec![0u8; size]));
        let ws = WeightStore::open(model.dir()).unwrap();
        let err = ws.get_f32("w").unwrap_err().to_string();
        assert!(
            err.contains("unsupported dtype"),
            "{}: unexpected error {:?}",
            dtype,
            err
        );
        // get_f32_opt も同じ経路でエラーになる (存在するが読めない)
        assert!(ws.get_f32_opt("w").is_err());
    }
}

// ---------------------------------------------------------------------------
// 5. ヘッダの __metadata__
// ---------------------------------------------------------------------------

#[test]
fn metadata_entry_is_not_exposed_as_tensor() {
    let header =
        r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let model = TempModel::new("metadata");
    model.write_model(&st_bytes(header, &f32_bytes(&[9.0])));
    let ws = WeightStore::open(model.dir()).unwrap();
    assert_eq!(ws.get_f32("w").unwrap(), vec![9.0]);
    assert!(ws.get_f32("__metadata__").is_err());
    assert_eq!(ws.get_f32_opt("__metadata__").unwrap(), None);
}

// ---------------------------------------------------------------------------
// 6. index.json / 分割 shard の敵対的入力
// ---------------------------------------------------------------------------

#[test]
fn index_with_empty_weight_map_is_rejected() {
    let model = TempModel::new("empty-map");
    model.write_index(serde_json::json!({}));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn index_with_non_string_shard_value_is_rejected() {
    let header = f32_header("1", 0, 4);
    let model = TempModel::new("non-string-shard");
    model.write_file("model.safetensors", &st_bytes(&header, &f32_bytes(&[1.0])));
    model.write_index(serde_json::json!({"w": "model.safetensors", "bad": 123}));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn index_shard_name_escaping_directory_is_rejected() {
    // 親ディレクトリに置いた正当な safetensors を ../ で参照させる
    let header = f32_header("1", 0, 4);
    let model = TempModel::new("traversal");
    model.write_file(
        "outside.safetensors",
        &st_bytes(&header, &f32_bytes(&[1.0])),
    );
    model.write_index(serde_json::json!({"w": "../outside.safetensors"}));
    assert!(
        WeightStore::open(model.dir()).is_err(),
        "shard 名のディレクトリ脱出を拒否すること"
    );

    // 絶対パスも同様
    let abs = model.dir().join("outside.safetensors");
    let abs = abs.to_string_lossy().to_string();
    let model = TempModel::new("traversal-abs");
    model.write_file(
        "outside.safetensors",
        &st_bytes(&header, &f32_bytes(&[1.0])),
    );
    model.write_index(serde_json::json!({"w": abs}));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn index_pointing_at_missing_shard_is_rejected() {
    let model = TempModel::new("missing-shard");
    model.write_index(serde_json::json!({"w": "model-00001-of-00002.safetensors"}));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn duplicate_tensor_name_across_shards_is_rejected() {
    let header = f32_header("1", 0, 4);
    let model = TempModel::new("dup-name");
    model.write_file("s0.safetensors", &st_bytes(&header, &f32_bytes(&[1.0])));
    model.write_file("s1.safetensors", &st_bytes(&header, &f32_bytes(&[2.0])));
    model.write_index(serde_json::json!({
        "w": "s0.safetensors",
        "w_again": "s1.safetensors"
    }));
    // 同一テンソル `w` が 2 shard に存在する → どちらを読むか不定なので拒否
    assert!(
        WeightStore::open(model.dir()).is_err(),
        "shard 間のテンソル名重複を拒否すること"
    );
}

#[test]
fn missing_single_file_model_is_rejected() {
    let model = TempModel::new("no-file");
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn empty_file_is_rejected() {
    let model = TempModel::new("empty-file");
    model.write_model(&[]);
    assert!(WeightStore::open(model.dir()).is_err());
}
