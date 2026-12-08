//! safetensors からの重み読込ヘルパー(F16/BF16/F32 → f32)。
//! 単一 model.safetensors と分割 checkpoint(model.safetensors.index.json +
//! model-xxxxx-of-xxxxx.safetensors 群)の両対応。

use anyhow::{bail, Context, Result};
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::Path;

/// SafeTensors から named tensor を f32 で取り出すヘルパー
pub fn get_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .map_err(|e| anyhow::anyhow!("tensor {:?} not found: {}", name, e))?;
    tensor_to_f32(&view)
}

/// 存在しない場合は None (例: bias の有無がモデルにより異なる)
pub fn get_f32_opt(st: &SafeTensors, name: &str) -> Result<Option<Vec<f32>>> {
    match st.tensor(name) {
        Ok(view) => Ok(Some(tensor_to_f32(&view)?)),
        Err(_) => Ok(None),
    }
}

/// TensorView のデータを f32 に変換
pub fn tensor_to_f32(view: &safetensors::tensor::TensorView) -> Result<Vec<f32>> {
    // shape の総積とバイト長は桁あふれしうるので checked で計算する
    // (safetensors crate は検証済みだが、TensorView を直接組む経路も守る)。
    let n: usize = view
        .shape()
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("tensor shape の要素数が桁あふれ: {:?}", view.shape()))?;
    let data = view.data();
    let need = |size: usize| {
        n.checked_mul(size)
            .ok_or_else(|| anyhow::anyhow!("tensor のバイト長が桁あふれ: shape={:?}", view.shape()))
    };
    match view.dtype() {
        Dtype::F32 => {
            if data.len() != need(4)? {
                bail!("F32 tensor size mismatch");
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        Dtype::F16 => {
            if data.len() != need(2)? {
                bail!("F16 tensor size mismatch");
            }
            Ok(data
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        Dtype::BF16 => {
            if data.len() != need(2)? {
                bail!("BF16 tensor size mismatch");
            }
            // bf16 は f32 の上位16bit。bitを左に16シフトすれば f32 になる。
            Ok(data
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect())
        }
        other => bail!("unsupported dtype: {:?}", other),
    }
}

/// index.json の weight_map が指す shard 名として妥当か。
/// ディレクトリ脱出(`..`)、絶対パス、サブディレクトリ指定を拒否する。
fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains(['/', '\\'])
        && !name.contains('\0')
}

/// safetensors ヘッダ JSON のトップレベルでテンソル名が重複していないか。
///
/// serde_json は重複キーを後勝ちで黙って畳むため、`SafeTensors::deserialize`
/// だけでは「同名テンソルを 2 回宣言した」ヘッダを検出できない (task 3874)。
/// ここではヘッダを自前で 1 回走査し、最初に見つかった重複名を返す。
/// ヘッダ長・UTF-8・JSON 自体が壊れている場合は `None` を返し、
/// `SafeTensors::deserialize` のエラーに委ねる。
///
/// task 4454: MTP (`MtpFile`) 側も同じ穴を持つため crate 内に公開する。
pub(crate) fn duplicate_tensor_name_in_header(buf: &[u8]) -> Option<String> {
    /// トップレベル object のキーを集め、最初の重複名を記録する。
    struct Keys {
        duplicate: Option<String>,
    }

    impl<'de> serde::Deserialize<'de> for Keys {
        fn deserialize<D>(d: D) -> Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct V;
            impl<'de> serde::de::Visitor<'de> for V {
                type Value = Keys;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("safetensors ヘッダの object")
                }
                fn visit_map<A>(self, mut map: A) -> Result<Keys, A::Error>
                where
                    A: serde::de::MapAccess<'de>,
                {
                    let mut seen = std::collections::HashSet::new();
                    let mut duplicate = None;
                    while let Some(key) = map.next_key::<String>()? {
                        // __metadata__ はテンソルではないので重複を許す。
                        if key != "__metadata__" && !seen.insert(key.clone()) && duplicate.is_none()
                        {
                            duplicate = Some(key);
                        }
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                    Ok(Keys { duplicate })
                }
            }
            d.deserialize_map(V)
        }
    }

    let len = u64::from_le_bytes(buf.get(..8)?.try_into().ok()?);
    let len = usize::try_from(len).ok()?;
    let end = 8usize.checked_add(len)?;
    let header = std::str::from_utf8(buf.get(8..end)?).ok()?;
    serde_json::from_str::<Keys>(header).ok()?.duplicate
}

/// index.json の上限。実モデルの index は数百 KB 程度で、これを超えるものは
/// 壊れた / 敵対的な入力とみなして読まない (task 5109)。
const MAX_INDEX_BYTES: u64 = 256 * 1024 * 1024;

/// 開く前に「通常ファイルか」を確かめる (fail-closed, task 5109)。
///
/// FIFO / ディレクトリ / ソケットを `File::open` すると、FIFO は書き手が
/// 現れるまで無期限にブロックし、ディレクトリは mmap で初めて失敗する。
/// `metadata` は open しないので、ここで弾けばハングしない。
/// シンボリックリンクは `metadata` が辿るため、指す先が通常ファイルなら通す
/// (steer の `check_readable_file` と同じ扱い)。
fn check_regular_file(path: &Path, what: &str) -> Result<()> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            if !meta.is_file() {
                bail!("{}: {what}が通常ファイルでない", path.display());
            }
            Ok(())
        }
        // 存在しない場合は従来どおり `File::open` 側のエラー文に委ねる
        // (呼び出し元のテスト・診断メッセージを変えない)。
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => {
            Err(anyhow::Error::new(e).context(format!("{}: {what}の stat に失敗", path.display())))
        }
    }
}

/// safetensors の重みストア。単一 `model.safetensors` と、HF 形式の分割
/// checkpoint (`model.safetensors.index.json` の weight_map が指す shard 群)の
/// 両方を透過的に扱う。
///
/// 全 shard を mmap し、tensor 名 → shard 番号の対応表を index.json(または
/// 単一ファイルの header)から構築する。呼び出し側はテンソル名だけで
/// shard の存在を意識せずに読める(untied lm_head の `lm_head.weight` が
/// どの shard にあっても同じ API で読める)。
pub struct WeightStore {
    /// `shards` が借用するメモリ領域。ライフタイムを 'static にエスケープして
    /// いるため、ここに保持し続けることで実質的な生存期間を担保する
    /// (mmap はストアが生きている間マップされ続ける)。
    _mmaps: Vec<memmap2::Mmap>,
    shards: Vec<SafeTensors<'static>>,
    map: HashMap<String, usize>,
}

impl WeightStore {
    /// モデルディレクトリ(HF形式)から開く。`model.safetensors.index.json` が
    /// あれば weight_map に現れる全 shard を開き、無ければ単一
    /// `model.safetensors` にフォールバックする。
    pub fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        // task 5109: `exists()` は stat エラー (権限など) を握り潰して false を
        // 返すため、index があるのに単一ファイルへ黙ってフォールバックし得た。
        // `try_exists` で I/O エラーを伝播させる。
        let has_index = index_path
            .try_exists()
            .with_context(|| format!("{} の存在確認に失敗", index_path.display()))?;
        let files: Vec<String> = if has_index {
            // task 5109: index.json も通常ファイルだけを受け付け、サイズを
            // 上限で切る (FIFO でのハング / 巨大 JSON の無制限読み込みを防ぐ)。
            check_regular_file(&index_path, "index.json")?;
            let index_len = std::fs::metadata(&index_path)
                .with_context(|| format!("{} の stat に失敗", index_path.display()))?
                .len();
            if index_len > MAX_INDEX_BYTES {
                bail!(
                    "{} が大きすぎる ({} > {MAX_INDEX_BYTES} バイト)",
                    index_path.display(),
                    index_len
                );
            }
            let index: serde_json::Value =
                serde_json::from_reader(std::fs::File::open(&index_path)?)
                    .with_context(|| format!("{} の解析に失敗", index_path.display()))?;
            let weight_map = index
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    anyhow::anyhow!("{} に weight_map がありません", index_path.display())
                })?;
            let mut files: Vec<String> = Vec::with_capacity(weight_map.len());
            for (tensor, shard) in weight_map {
                let shard = shard.as_str().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} の weight_map[{}] が文字列ではありません",
                        index_path.display(),
                        tensor
                    )
                })?;
                if !is_plain_file_name(shard) {
                    bail!(
                        "{} の weight_map[{}] が不正な shard 名です: {:?}",
                        index_path.display(),
                        tensor,
                        shard
                    );
                }
                files.push(shard.to_string());
            }
            files.sort();
            files.dedup();
            if files.is_empty() {
                bail!("{} の weight_map が空です", index_path.display());
            }
            files
        } else {
            vec!["model.safetensors".to_string()]
        };

        let mut mmaps = Vec::with_capacity(files.len());
        let mut shards = Vec::with_capacity(files.len());
        let mut map = HashMap::new();
        for (si, fname) in files.iter().enumerate() {
            let path = dir.join(fname);
            // task 5109: FIFO / ディレクトリを開く前に弾く (open でのハング防止)。
            check_regular_file(&path, "重みファイル")?;
            let file = std::fs::File::open(&path)
                .with_context(|| format!("重みファイルを開けません: {}", path.display()))?;
            let mmap = unsafe { memmap2::Mmap::map(&file)? };
            // 2026-12-03 (task 3874): 同名テンソルを 2 回宣言したヘッダは破損。
            // serde_json の後勝ちで黙って畳まれる前に弾く。
            if let Some(name) = duplicate_tensor_name_in_header(&mmap) {
                bail!("{} のヘッダでテンソル名が重複: {:?}", path.display(), name);
            }
            let st = unsafe {
                // mmap は self._mmaps に保持され、ストア生存中はマップされ続ける
                std::mem::transmute::<SafeTensors<'_>, SafeTensors<'static>>(
                    SafeTensors::deserialize(&mmap)?,
                )
            };
            for name in st.names() {
                if map.contains_key(name) {
                    bail!(
                        "テンソル {:?} が複数の shard に存在します ({})",
                        name,
                        path.display()
                    );
                }
                map.insert(name.to_string(), si);
            }
            mmaps.push(mmap);
            shards.push(st);
        }
        Ok(Self {
            _mmaps: mmaps,
            shards,
            map,
        })
    }

    /// tensor 名から shard を解決して TensorView を返す
    pub fn tensor(&self, name: &str) -> Result<safetensors::tensor::TensorView<'_>> {
        let si = *self
            .map
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor {:?} が checkpoint に存在しません", name))?;
        Ok(self.shards[si].tensor(name)?)
    }

    /// named tensor を f32 で取り出す(単一ファイル時代の get_f32 相当)
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>> {
        tensor_to_f32(&self.tensor(name)?)
    }

    /// 存在しない場合は None(単一ファイル時代の get_f32_opt 相当)
    pub fn get_f32_opt(&self, name: &str) -> Result<Option<Vec<f32>>> {
        match self.map.get(name) {
            Some(_) => Ok(Some(self.get_f32(name)?)),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// テスト用に safetensors ファイルを書き出す
    /// entries: (tensor名, shape, f32データ)
    fn write_st_file(path: &Path, entries: &[(&str, Vec<usize>, Vec<f32>)]) {
        // 先に全バイト列を確保してから view を作る (TensorView はデータを借用する)
        let mut all_bytes = Vec::with_capacity(entries.len());
        for (_, _, data) in entries {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            all_bytes.push(bytes);
        }
        let mut map = HashMap::new();
        for ((name, shape, _), bytes) in entries.iter().zip(all_bytes.iter()) {
            let view =
                safetensors::tensor::TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap();
            map.insert(name.to_string(), view);
        }
        safetensors::tensor::serialize_to_file(map, &None, path).unwrap();
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "denno-load-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn weight_store_reads_across_shards() {
        let dir = temp_dir("sharded");
        // shard 0: embed と layer.0、shard 1: lm_head と layer.1 (HF分割の典型配置)
        write_st_file(
            &dir.join("model-00001-of-00002.safetensors"),
            &[
                (
                    "model.embed_tokens.weight",
                    vec![2, 2],
                    vec![1.0, 2.0, 3.0, 4.0],
                ),
                ("model.layers.0.weight", vec![2], vec![10.0, 20.0]),
            ],
        );
        write_st_file(
            &dir.join("model-00002-of-00002.safetensors"),
            &[
                ("lm_head.weight", vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]),
                ("model.layers.1.weight", vec![2], vec![30.0, 40.0]),
            ],
        );
        let index = serde_json::json!({
            "metadata": {"total_size": 48},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
                "model.layers.1.weight": "model-00002-of-00002.safetensors"
            }
        });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string(&index).unwrap(),
        )
        .unwrap();

        let ws = WeightStore::open(&dir).unwrap();
        assert_eq!(
            ws.get_f32("model.embed_tokens.weight").unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            ws.get_f32("model.layers.0.weight").unwrap(),
            vec![10.0, 20.0]
        );
        // 別 shard の tensor (untied lm_head) も透過的に読める
        assert_eq!(
            ws.get_f32("lm_head.weight").unwrap(),
            vec![5.0, 6.0, 7.0, 8.0]
        );
        assert_eq!(
            ws.get_f32("model.layers.1.weight").unwrap(),
            vec![30.0, 40.0]
        );
        // 存在しない tensor: required はエラー、opt は None
        assert!(ws.get_f32("model.norm.weight").is_err());
        assert_eq!(ws.get_f32_opt("model.norm.weight").unwrap(), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn weight_store_falls_back_to_single_file() {
        let dir = temp_dir("single");
        write_st_file(
            &dir.join("model.safetensors"),
            &[(
                "model.embed_tokens.weight",
                vec![2, 2],
                vec![1.0, 2.0, 3.0, 4.0],
            )],
        );

        let ws = WeightStore::open(&dir).unwrap();
        assert_eq!(
            ws.get_f32("model.embed_tokens.weight").unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(ws.get_f32_opt("lm_head.weight").unwrap(), None); // tied 前提
        assert!(ws.get_f32("lm_head.weight").is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
