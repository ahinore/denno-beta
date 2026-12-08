//! task 5109: safetensors / MTP ローダの非通常ファイルと巨大ヘッダの監査。
//!
//! 対象は `denno_engine::load::WeightStore` と `denno_engine::model::mtp`。
//!
//! 不変条件:
//!
//! 1. ディレクトリ / Unix ソケット / FIFO のような非通常ファイルは、`open`
//!    でブロックせず `Err` (fail-closed) になる。FIFO は書き手が無いと
//!    `File::open` が無期限に止まるため、タイムアウト付きで確認する。
//! 2. 通常ファイルを指すシンボリックリンクは従来どおり通す。
//! 3. `index.json` と MTP の safetensors ヘッダは上限を超えたら、中身を
//!    走査する前に `Err` になる (疎ファイルでディスクを食わずに作る)。
//!
//! CPU のみ・ネットワーク無し・決定的。実モデルは開かない。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use anyhow::Result;

use denno_engine::load::WeightStore;
use denno_engine::model::mtp::{MtpConfig, MtpModel};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_loader_5109_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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
        indexer_top_k: 32,
    }
}

/// 8-byte LE ヘッダ長 + JSON ヘッダ + データ本体。
fn st_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

fn single_f32_file() -> Vec<u8> {
    st_bytes(
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        1.0f32.to_le_bytes().as_slice(),
    )
}

fn write_index(dir: &TempDir, shard: &str) {
    let index = serde_json::json!({
        "metadata": {"total_size": 4},
        "weight_map": {"w": shard},
    });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
}

/// タイムアウト付きで `f` を別スレッドで走らせ、`Err` の文言を返す。
/// 5 秒以内に戻らなければハングとみなして失敗する。
fn err_within<F>(what: &str, f: F) -> String
where
    F: FnOnce() -> Result<()> + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<Option<String>>();
    std::thread::spawn(move || {
        let msg = match f() {
            Ok(()) => None,
            Err(e) => Some(format!("{e:#}")),
        };
        let _ = tx.send(msg);
    });
    match rx.recv_timeout(Duration::from_secs(5)) {
        Ok(Some(msg)) => msg,
        Ok(None) => panic!("{what}: Ok になった (Err のはず)"),
        Err(_) => panic!("{what}: 5 秒以内に戻らない (open でハング)"),
    }
}

fn mkfifo(path: &Path) {
    let status = std::process::Command::new("mkfifo")
        .arg(path)
        .status()
        .expect("mkfifo を起動できない");
    assert!(status.success(), "mkfifo が失敗: {status}");
}

// ---------------------------------------------------------------------------
// WeightStore: 非通常ファイル
// ---------------------------------------------------------------------------

#[test]
fn weight_store_rejects_directory_as_model_file() {
    let dir = TempDir::new("ws_dir");
    std::fs::create_dir(dir.join("model.safetensors")).unwrap();
    let err = WeightStore::open(dir.path()).err().expect("Err のはず");
    let msg = format!("{err:#}");
    assert!(msg.contains("通常ファイルでない"), "msg={msg}");
}

#[test]
fn weight_store_rejects_socket_shard() {
    let dir = TempDir::new("ws_sock");
    write_index(&dir, "shard.safetensors");
    let _sock = std::os::unix::net::UnixListener::bind(dir.join("shard.safetensors")).unwrap();
    let err = WeightStore::open(dir.path()).err().expect("Err のはず");
    let msg = format!("{err:#}");
    assert!(msg.contains("通常ファイルでない"), "msg={msg}");
}

#[test]
fn weight_store_fifo_shard_does_not_hang() {
    let dir = TempDir::new("ws_fifo");
    write_index(&dir, "shard.safetensors");
    mkfifo(&dir.join("shard.safetensors"));
    let p = dir.path().to_path_buf();
    let msg = err_within("WeightStore::open(FIFO)", move || {
        WeightStore::open(&p).map(|_| ())
    });
    assert!(msg.contains("通常ファイルでない"), "msg={msg}");
}

#[test]
fn weight_store_accepts_symlink_to_regular_shard() {
    let dir = TempDir::new("ws_link");
    std::fs::write(dir.join("real.safetensors"), single_f32_file()).unwrap();
    std::os::unix::fs::symlink(dir.join("real.safetensors"), dir.join("model.safetensors"))
        .unwrap();
    let ws = WeightStore::open(dir.path()).expect("通常ファイルへの symlink は通す");
    assert_eq!(ws.get_f32("w").unwrap(), vec![1.0f32]);
}

#[test]
fn weight_store_does_not_silently_ignore_unreadable_index() {
    // シンボリックリンクのループは stat が ELOOP で失敗する。旧 `exists()` は
    // これを false とみなし、index があるのに単一ファイルへ黙って落ちていた。
    // `try_exists` は I/O エラーを伝播するので Err になる。
    let dir = TempDir::new("ws_eloop");
    std::fs::write(dir.join("model.safetensors"), single_f32_file()).unwrap();
    std::os::unix::fs::symlink("loop_b", dir.join("model.safetensors.index.json")).unwrap();
    std::os::unix::fs::symlink("model.safetensors.index.json", dir.join("loop_b")).unwrap();
    let err = WeightStore::open(dir.path())
        .err()
        .expect("stat 不能な index を黙って無視した");
    let msg = format!("{err:#}");
    assert!(msg.contains("存在確認に失敗"), "msg={msg}");
}

#[test]
fn weight_store_rejects_oversized_index_json() {
    let dir = TempDir::new("ws_bigidx");
    let path = dir.join("model.safetensors.index.json");
    let f = std::fs::File::create(&path).unwrap();
    // 256 MiB + 1 の疎ファイル。中身は読まれないのでディスクを食わない。
    f.set_len(256 * 1024 * 1024 + 1).unwrap();
    drop(f);
    let err = WeightStore::open(dir.path()).err().expect("Err のはず");
    let msg = format!("{err:#}");
    assert!(msg.contains("大きすぎる"), "msg={msg}");
}

// ---------------------------------------------------------------------------
// MTP: 非通常ファイルとヘッダ長上限
// ---------------------------------------------------------------------------

#[test]
fn mtp_rejects_directory() {
    let dir = TempDir::new("mtp_dir");
    let p = dir.join("mtp.safetensors");
    std::fs::create_dir(&p).unwrap();
    let err = MtpModel::open_with_config(&p, tiny_cfg())
        .err()
        .expect("Err のはず");
    let msg = format!("{err:#}");
    assert!(msg.contains("通常ファイルでない"), "msg={msg}");
}

#[test]
fn mtp_fifo_does_not_hang() {
    let dir = TempDir::new("mtp_fifo");
    let p = dir.join("mtp.safetensors");
    mkfifo(&p);
    let msg = err_within("MtpModel::open_with_config(FIFO)", move || {
        MtpModel::open_with_config(&p, tiny_cfg()).map(|_| ())
    });
    assert!(msg.contains("通常ファイルでない"), "msg={msg}");
}

#[test]
fn mtp_rejects_oversized_header_before_parsing() {
    let dir = TempDir::new("mtp_bighdr");
    let p = dir.join("mtp.safetensors");
    let hlen: u64 = 100_000_001; // safetensors crate の上限 + 1
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(&hlen.to_le_bytes()).unwrap();
    // ヘッダ本体は疎領域 (ゼロ)。上限判定は JSON 走査より前に行われる。
    f.set_len(8 + hlen).unwrap();
    drop(f);
    let err = MtpModel::open_with_config(&p, tiny_cfg())
        .err()
        .expect("Err のはず");
    let msg = format!("{err:#}");
    assert!(msg.contains("上限"), "msg={msg}");
}
