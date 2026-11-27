//! P2034: `denno_engine::load::WeightStore::open` の欠損パス・0 バイト・
//! 切り詰めヘッダ・不正な shard 命名に対する CPU-only 公開 API エッジテスト。
//!
//! すべての入力は一時ディレクトリ内に合成し、Drop で必ず削除する。
//! 外部モデルファイル・ネットワーク・GPU は一切使わない。

use denno_engine::load::WeightStore;
use std::path::{Path, PathBuf};

/// テスト用の一時ディレクトリ。Drop で丸ごと削除する。
struct TempDir {
    dir: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "denno-load-edge-2034-{}-{}-{}",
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

    fn path(&self) -> &Path {
        &self.dir
    }

    fn join(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn write_index(&self, json: &str) {
        self.write("model.safetensors.index.json", json.as_bytes());
    }
}

impl Drop for TempDir {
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

/// 単一 F32 テンソル `w` を持つ最小の safetensors バイト列。
fn single_f32_model(name: &str, vals: &[f32]) -> Vec<u8> {
    let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let header = format!(
        r#"{{"{}":{{"dtype":"F32","shape":[{}],"data_offsets":[0,{}]}}}}"#,
        name,
        vals.len(),
        data.len()
    );
    st_bytes(&header, &data)
}

/// `WeightStore::open` が失敗することを確認し、そのエラーメッセージを返す。
fn open_err_msg(dir: &Path) -> String {
    match WeightStore::open(dir) {
        Ok(_) => panic!("失敗するはずの入力で WeightStore::open が成功しました"),
        Err(e) => e.to_string(),
    }
}

/// エラー文字列が「空でなく、対象ファイル名に言及している」ことを確認する。
fn assert_descriptive(msg: &str, needle: &str) {
    assert!(!msg.trim().is_empty(), "エラーメッセージが空です");
    assert!(
        msg.contains(needle),
        "エラーメッセージに {:?} が含まれません: {:?}",
        needle,
        msg
    );
}

#[test]
fn missing_directory_is_reported_with_path() {
    let base = TempDir::new("missing-dir");
    let absent = base.join("no-such-model-dir");
    let msg = open_err_msg(&absent);
    assert_descriptive(&msg, "model.safetensors");
}

#[test]
fn empty_directory_without_model_file_is_rejected() {
    let base = TempDir::new("empty-dir");
    let msg = open_err_msg(base.path());
    assert_descriptive(&msg, "model.safetensors");
}

#[test]
fn directory_named_like_model_file_is_rejected() {
    let base = TempDir::new("dir-as-file");
    // `model.safetensors` という名前のディレクトリをモデルファイルとして渡す。
    std::fs::create_dir_all(base.join("model.safetensors")).unwrap();
    assert!(WeightStore::open(base.path()).is_err());
}

#[test]
fn zero_byte_model_file_is_rejected() {
    let base = TempDir::new("zero-byte");
    base.write("model.safetensors", &[]);
    let msg = open_err_msg(base.path());
    assert!(!msg.trim().is_empty(), "エラーメッセージが空です");
}

#[test]
fn truncated_length_prefixes_one_to_seven_bytes_are_rejected() {
    for len in 1..8usize {
        let base = TempDir::new(&format!("prefix-{}", len));
        base.write("model.safetensors", &vec![0u8; len]);
        assert!(
            WeightStore::open(base.path()).is_err(),
            "{} バイトの長さプレフィックスは拒否されるべき",
            len
        );
    }
}

#[test]
fn length_prefix_without_json_header_is_rejected() {
    let base = TempDir::new("prefix-only");
    // 長さだけあってヘッダ JSON が続かない入力を 1..=64 で試す。
    for declared in [1u64, 16, 64, 4096] {
        let mut bytes = declared.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}\n");
        base.write("model.safetensors", &bytes);
        assert!(
            WeightStore::open(base.path()).is_err(),
            "宣言長 {} に対してヘッダが切り詰められた入力は拒否されるべき",
            declared
        );
    }
}

#[test]
fn zero_byte_index_json_is_rejected_with_context() {
    let base = TempDir::new("index-empty");
    base.write("model.safetensors.index.json", &[]);
    let msg = open_err_msg(base.path());
    assert_descriptive(&msg, "model.safetensors.index.json");
}

#[test]
fn index_without_weight_map_is_rejected() {
    let base = TempDir::new("index-no-map");
    base.write_index(r#"{"metadata":{"total_size":0}}"#);
    let msg = open_err_msg(base.path());
    assert_descriptive(&msg, "weight_map");
}

#[test]
fn index_with_non_object_weight_map_is_rejected() {
    let base = TempDir::new("index-bad-map");
    base.write_index(r#"{"weight_map":[1,2,3]}"#);
    assert!(WeightStore::open(base.path()).is_err());
}

#[test]
fn index_with_empty_weight_map_is_rejected() {
    let base = TempDir::new("index-empty-map");
    base.write_index(r#"{"weight_map":{}}"#);
    let msg = open_err_msg(base.path());
    assert_descriptive(&msg, "空");
}

#[test]
fn index_with_non_string_shard_values_is_rejected() {
    let base = TempDir::new("index-bad-values");
    base.write_index(r#"{"weight_map":{"w":123,"v":null}}"#);
    // 文字列以外の shard 指定は解決できず、実質空の shard 集合になる。
    assert!(WeightStore::open(base.path()).is_err());
}

#[test]
fn index_referencing_missing_shard_names_the_file() {
    let base = TempDir::new("missing-shard");
    base.write_index(
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00002.safetensors"}}"#,
    );
    let msg = open_err_msg(base.path());
    assert_descriptive(&msg, "model-00001-of-00002.safetensors");
}

#[test]
fn index_referencing_invalid_shard_naming_patterns_is_rejected() {
    let base = TempDir::new("bad-shard-name");
    let cases = [
        "shard_1.bin",
        "model-1.safetensors",
        "model-00001-of.safetensors",
        "../escape.safetensors",
    ];
    for name in cases {
        base.write_index(&format!(r#"{{"weight_map":{{"w":"{}"}}}}"#, name));
        assert!(
            WeightStore::open(base.path()).is_err(),
            "不正な shard 名 {:?} は解決できないはず",
            name
        );
    }
}

#[test]
fn shard_with_non_safetensors_content_is_rejected() {
    let base = TempDir::new("shard-garbage");
    base.write(
        "model-00001-of-00001.safetensors",
        b"not a safetensors file",
    );
    base.write_index(r#"{"weight_map":{"w":"model-00001-of-00001.safetensors"}}"#);
    assert!(WeightStore::open(base.path()).is_err());
}

#[test]
fn zero_byte_shard_among_valid_ones_is_rejected() {
    let base = TempDir::new("shard-zero");
    base.write(
        "model-00001-of-00002.safetensors",
        &single_f32_model("a", &[1.0]),
    );
    base.write("model-00002-of-00002.safetensors", &[]);
    base.write_index(
        r#"{"weight_map":{
            "a":"model-00001-of-00002.safetensors",
            "b":"model-00002-of-00002.safetensors"
        }}"#,
    );
    assert!(WeightStore::open(base.path()).is_err());
}

#[test]
fn valid_shard_discovery_reads_across_files() {
    // 正常系の対照: 正しい命名の 2 shard は透過的に読める。
    let base = TempDir::new("shard-ok");
    base.write(
        "model-00001-of-00002.safetensors",
        &single_f32_model("a", &[1.5, -2.5]),
    );
    base.write(
        "model-00002-of-00002.safetensors",
        &single_f32_model("b", &[3.0]),
    );
    base.write_index(
        r#"{"weight_map":{
            "a":"model-00001-of-00002.safetensors",
            "b":"model-00002-of-00002.safetensors"
        }}"#,
    );

    let store = WeightStore::open(base.path()).unwrap();
    assert_eq!(store.get_f32("a").unwrap(), vec![1.5, -2.5]);
    assert_eq!(store.get_f32("b").unwrap(), vec![3.0]);
    assert_eq!(store.get_f32_opt("c").unwrap(), None);
    assert!(store.get_f32("c").is_err());
}
