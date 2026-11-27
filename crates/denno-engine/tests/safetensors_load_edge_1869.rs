//! P1869: `denno_engine::load` の safetensors ヘッダ解析・欠損テンソル・
//! 破損入力に対する CPU-only 公開 API エッジテスト。
//!
//! 合成した最小 safetensors バッファを一時ディレクトリへ書き出し、
//! `WeightStore::open` / `get_f32` / `get_f32_opt` の振る舞いを検証する。
//! 一時ディレクトリは Drop で必ず削除する。

use denno_engine::load::{get_f32, get_f32_opt, WeightStore};
use std::path::{Path, PathBuf};

/// テスト用の一時モデルディレクトリ。Drop で丸ごと削除する。
struct TempModel {
    dir: PathBuf,
}

impl TempModel {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "denno-st-edge-1869-{}-{}-{}",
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

    /// `model.safetensors` として生バイト列を書き出す。
    fn write_model(&self, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join("model.safetensors");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn dir(&self) -> &Path {
        &self.dir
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

/// ヘッダ長だけを任意の u64 に差し替えたバッファ。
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

fn u16_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// 単一テンソルを持つ F32 モデルを開く。
fn open_single(tag: &str, header: &str, data: &[u8]) -> (TempModel, WeightStore) {
    let model = TempModel::new(tag);
    model.write_model(&st_bytes(header, data));
    let store = WeightStore::open(model.dir()).unwrap();
    (model, store)
}

#[test]
fn loads_f32_exact_values_and_is_deterministic() {
    let header = r#"{"w":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}}"#;
    let data = f32_bytes(&[1.5, -0.25, 3.0]);
    let model = TempModel::new("f32");
    model.write_model(&st_bytes(header, &data));

    let first = WeightStore::open(model.dir()).unwrap();
    let second = WeightStore::open(model.dir()).unwrap();

    let a = first.get_f32("w").unwrap();
    let b = second.get_f32("w").unwrap();
    assert_eq!(a, vec![1.5f32, -0.25, 3.0]);
    assert_eq!(a, b);
    // 同じストアから複数回読んでも同じ値
    assert_eq!(first.get_f32("w").unwrap(), a);
    // ビット単位でも一致する
    let bits: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        bits,
        vec![1.5f32.to_bits(), (-0.25f32).to_bits(), 3.0f32.to_bits()]
    );
    assert_eq!(first.get_f32_opt("w").unwrap(), Some(vec![1.5, -0.25, 3.0]));
}

#[test]
fn loads_f16_exact_values() {
    // 1.0, -2.5, 0.5 の f16 ビット列
    let header = r#"{"w":{"dtype":"F16","shape":[3],"data_offsets":[0,6]}}"#;
    let data = u16_bytes(&[0x3C00, 0xC100, 0x3800]);
    let (_model, store) = open_single("f16", header, &data);
    assert_eq!(store.get_f32("w").unwrap(), vec![1.0f32, -2.5, 0.5]);
}

#[test]
fn loads_bf16_exact_values() {
    // 1.0, -2.0, 0.5 の bf16 ビット列
    let header = r#"{"w":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}"#;
    let data = u16_bytes(&[0x3F80, 0xC000, 0x3F00]);
    let (_model, store) = open_single("bf16", header, &data);
    assert_eq!(store.get_f32("w").unwrap(), vec![1.0f32, -2.0, 0.5]);
}

#[test]
fn empty_header_opens_with_no_tensors() {
    let (_model, store) = open_single("empty", "{}", &[]);
    assert!(store.get_f32("anything").is_err());
    assert_eq!(store.get_f32_opt("anything").unwrap(), None);
}

#[test]
fn missing_tensor_lookup_errors_and_opt_returns_none() {
    let header = r#"{"present":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let data = f32_bytes(&[7.0]);
    let (_model, store) = open_single("missing", header, &data);

    assert_eq!(store.get_f32("present").unwrap(), vec![7.0]);
    assert!(store.get_f32("absent").is_err());
    assert_eq!(store.get_f32_opt("absent").unwrap(), None);
}

#[test]
fn truncated_length_prefix_is_rejected() {
    let model = TempModel::new("truncated-prefix");
    // 8 バイトの長さプレフィックスに満たない入力
    model.write_model(&[0x00, 0x00, 0x00, 0x00]);
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn declared_header_len_exceeding_file_is_rejected() {
    let model = TempModel::new("len-too-big");
    model.write_model(&st_bytes_with_len(4096, "{}", &[]));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn header_len_u64_max_is_rejected_without_allocation() {
    let model = TempModel::new("len-u64-max");
    model.write_model(&st_bytes_with_len(u64::MAX, "{}", &[]));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn invalid_utf8_header_is_rejected() {
    let model = TempModel::new("bad-utf8");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&[0xFF, 0xFE]);
    model.write_model(&bytes);
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn invalid_json_header_is_rejected() {
    let model = TempModel::new("bad-json");
    model.write_model(&st_bytes("not-json", &[]));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn out_of_bounds_data_offsets_are_rejected() {
    let model = TempModel::new("oob-offsets");
    // shape [4] F32 は 16 バイト必要だが、データ本体は 4 バイトしかない
    let header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    model.write_model(&st_bytes(header, &f32_bytes(&[1.0])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn inverted_start_end_offsets_are_rejected() {
    let model = TempModel::new("inverted-offsets");
    // start(8) > end(4)
    let header = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#;
    model.write_model(&st_bytes(header, &f32_bytes(&[0.0, 0.0, 0.0])));
    assert!(WeightStore::open(model.dir()).is_err());
}

#[test]
fn free_functions_handle_valid_and_missing_tensors() {
    // 公開ヘルパー get_f32 / get_f32_opt を SafeTensors 経由で直接検証する。
    let header = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let bytes = st_bytes(header, &f32_bytes(&[-1.0, 2.0]));
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();

    assert_eq!(get_f32(&st, "w").unwrap(), vec![-1.0, 2.0]);
    assert_eq!(get_f32_opt(&st, "w").unwrap(), Some(vec![-1.0, 2.0]));
    assert!(get_f32(&st, "absent").is_err());
    assert_eq!(get_f32_opt(&st, "absent").unwrap(), None);
}
