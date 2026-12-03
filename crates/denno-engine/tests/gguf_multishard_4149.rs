//! Task 4149: 分割 GGUF (multi-shard) の名前解析・順序・欠け・破損の契約。
//!
//! 対象は公開 API の [`discover_shard_paths`] / [`GgufFile::open_sharded`] と、
//! 既存の [`GgufFile::open_split`] (1 パートだけ渡された場合の欠け検出)。
//! すべて CPU のみ・合成 GGUF・一時ディレクトリで決定的に動く。
//!
//! 固定する契約:
//! - 2/3 分割の正しい命名は index 昇順のリストになり、先頭でも中間でも同じ結果
//! - `00000-of-...` / `...-of-00000` / `index > total` / 巨大 `of-999999999` は
//!   パニックも巨大確保もせず `Err`
//! - 中間シャード欠けは欠けているファイル名を名指しして `Err`
//! - 2 番目シャードの破損 (bad magic / 切り詰め) は `Err`
//! - シャード跨ぎの同名テンソルは `Err`、0 テンソルのシャードは受理 (既存仕様)
//! - シャード間のメタデータ衝突は split.no==0 を正とする (既存仕様)
//! - 命名規則に合わない通常ファイルは単一ファイルとして開ける (従来経路)

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use denno_engine::gguf::{discover_shard_paths, GgufFile};

// ===== 巨大確保の検出 =====
//
// タスク実行は `--test-threads=1` なので、このテストバイナリ内の単一確保の最大値を
// グローバルに記録して「巨大な shard 数で巨大確保をしない」ことを実測できる。
struct MaxAlloc;

static MAX_SINGLE: AtomicUsize = AtomicUsize::new(0);

unsafe impl std::alloc::GlobalAlloc for MaxAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        MAX_SINGLE.fetch_max(layout.size(), Ordering::SeqCst);
        std::alloc::System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        std::alloc::System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, old: std::alloc::Layout, new_size: usize) -> *mut u8 {
        MAX_SINGLE.fetch_max(new_size, Ordering::SeqCst);
        std::alloc::System.realloc(ptr, old, new_size)
    }
}

#[global_allocator]
static ALLOC: MaxAlloc = MaxAlloc;

// ===== 合成 GGUF =====

const GT_STRING: u32 = 8;
const GT_U32: u32 = 4;
const GT_U64: u32 = 10;

const TY_Q4_0: u32 = 2;
const DEFAULT_ALIGN: usize = 32;

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn strb(v: &mut Vec<u8>, s: &str) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

#[derive(Clone)]
enum Val<'a> {
    Str(&'a str),
    U32(u32),
    U64(u64),
}

impl Val<'_> {
    fn write(&self, v: &mut Vec<u8>) {
        match *self {
            Val::Str(s) => {
                u32b(v, GT_STRING);
                strb(v, s);
            }
            Val::U32(x) => {
                u32b(v, GT_U32);
                u32b(v, x);
            }
            Val::U64(x) => {
                u32b(v, GT_U64);
                u64b(v, x);
            }
        }
    }
}

struct TensorSpec<'a> {
    name: &'a str,
    dims: &'a [u64],
    ty: u32,
    offset: u64,
}

/// 合成 GGUF を返す。ヘッダの後に `data_len` バイトのデータ部を付ける。
fn synth(kvs: &[(&str, Val)], tensors: &[TensorSpec], data_len: usize) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3); // version
    u64b(&mut b, tensors.len() as u64);
    u64b(&mut b, kvs.len() as u64);
    for (k, val) in kvs {
        strb(&mut b, k);
        val.write(&mut b);
    }
    for t in tensors {
        strb(&mut b, t.name);
        u32b(&mut b, t.dims.len() as u32);
        for d in t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    while b.len() % DEFAULT_ALIGN != 0 {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0);
    b
}

fn q4_bytes(k: u64, n: u64) -> usize {
    ((k / 32) * 18 * n) as usize
}

/// 1 パート分の合成 split GGUF。`no` は 0 始まり (split.no)。
fn shard_bytes(
    no: u64,
    count: u64,
    tensors_total: Option<u64>,
    extra: &[(&str, Val)],
    tensors: &[TensorSpec],
    data_len: usize,
    data_byte: u8,
) -> Vec<u8> {
    let mut kvs: Vec<(&str, Val)> =
        vec![("split.no", Val::U64(no)), ("split.count", Val::U64(count))];
    if let Some(t) = tensors_total {
        kvs.push(("split.tensors.count", Val::U64(t)));
    }
    kvs.extend_from_slice(extra);
    let mut bytes = synth(&kvs, tensors, data_len);
    let ds = bytes.len() - data_len;
    for b in &mut bytes[ds..] {
        *b = data_byte;
    }
    bytes
}

// ===== 一時ディレクトリ =====

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::AtomicU32;
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_4149_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("write gguf");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn names(paths: &[PathBuf]) -> Vec<String> {
    paths
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect()
}

fn one_tensor<'a>(name: &'a str, dims: &'a [u64], offset: u64) -> TensorSpec<'a> {
    TensorSpec {
        name,
        dims,
        ty: TY_Q4_0,
        offset,
    }
}

// ===== 正常系: 順序と中間シャードからの解決 =====

#[test]
fn two_shards_from_first_are_ordered_and_open() {
    let dir = TempDir::new("two");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "m-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    let p2 = dir.write(
        "m-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );

    let got = discover_shard_paths(&p1).expect("discover from first");
    assert_eq!(
        names(&got),
        vec!["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    );

    let f = GgufFile::open_sharded(&p1).expect("open_sharded from first");
    assert_eq!(f.part_count(), 2);
    assert_eq!(f.tensor_order, vec!["a.weight", "b.weight"]);
    assert!(!f
        .tensor_bytes("a.weight")
        .expect("a")
        .iter()
        .any(|&b| b != 0x11));
    assert!(!f
        .tensor_bytes("b.weight")
        .expect("b")
        .iter()
        .any(|&b| b != 0x22));
    assert_eq!(f.tensor("b.weight").expect("b").file, 1);

    // 同じディレクトリを別の入口 (末尾シャード) から解決しても同じ順序
    let got2 = discover_shard_paths(&p2).expect("discover from last");
    assert_eq!(names(&got2), names(&got));
}

#[test]
fn three_shards_from_middle_are_ordered_and_open() {
    let dir = TempDir::new("three");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let _p1 = dir.write(
        "q-00001-of-00003.gguf",
        &shard_bytes(
            0,
            3,
            Some(3),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x31,
        ),
    );
    let p2 = dir.write(
        "q-00002-of-00003.gguf",
        &shard_bytes(
            1,
            3,
            Some(3),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x32,
        ),
    );
    let _p3 = dir.write(
        "q-00003-of-00003.gguf",
        &shard_bytes(
            2,
            3,
            Some(3),
            &[],
            &[one_tensor("c.weight", &dims, 0)],
            nb,
            0x33,
        ),
    );

    let got = discover_shard_paths(&p2).expect("discover from middle");
    assert_eq!(
        names(&got),
        vec![
            "q-00001-of-00003.gguf",
            "q-00002-of-00003.gguf",
            "q-00003-of-00003.gguf"
        ]
    );

    let f = GgufFile::open_sharded(&p2).expect("open_sharded from middle");
    assert_eq!(f.part_count(), 3);
    assert_eq!(f.tensor_order, vec!["a.weight", "b.weight", "c.weight"]);
    assert_eq!(f.tensor("a.weight").expect("a").file, 0);
    assert_eq!(f.tensor("b.weight").expect("b").file, 1);
    assert_eq!(f.tensor("c.weight").expect("c").file, 2);
    assert!(!f
        .tensor_bytes("c.weight")
        .expect("c")
        .iter()
        .any(|&b| b != 0x33));
}

#[test]
fn open_split_with_single_middle_shard_is_error() {
    let dir = TempDir::new("single_middle");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p2 = dir.write(
        "s-00002-of-00003.gguf",
        &shard_bytes(
            1,
            3,
            Some(3),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x40,
        ),
    );
    // open_split は 1 本だけ渡されると従来は黙って単一ファイルとして開いていた。
    // split.count>1 なら欠けとして明示エラーにする (silent missing-shard の修正)。
    let e = GgufFile::open_split(&[p2.clone()])
        .err()
        .expect("single middle shard が通った");
    assert!(e.0.contains("パートが欠け"), "予期しないエラー: {}", e.0);
    assert!(e.0.contains("split.count=3"), "予期しないエラー: {}", e.0);
}

// ===== 不正な命名: 走査前に弾く (OOM しない) =====

#[test]
fn malformed_shard_names_are_clean_errors() {
    let dir = TempDir::new("malformed");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);

    // index 0 (1 始まり違反)
    let p = dir.write(
        "m-00000-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x50,
        ),
    );
    let e = discover_shard_paths(&p).err().expect("00000-of が通った");
    assert!(
        e.0.contains("シャード番号が 0"),
        "予期しないエラー: {}",
        e.0
    );

    // total 0
    let p = dir.write(
        "m-00001-of-00000.gguf",
        &shard_bytes(
            0,
            0,
            Some(1),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x50,
        ),
    );
    let e = discover_shard_paths(&p).err().expect("of-00000 が通った");
    assert!(e.0.contains("総数が 0"), "予期しないエラー: {}", e.0);

    // index > total
    let p = dir.write(
        "m-00004-of-00003.gguf",
        &shard_bytes(
            3,
            3,
            Some(3),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x50,
        ),
    );
    let e = discover_shard_paths(&p)
        .err()
        .expect("00004-of-00003 が通った");
    assert!(e.0.contains("超える"), "予期しないエラー: {}", e.0);

    // 巨大 total: 上限で弾き、巨大な Vec を確保しない
    let p = dir.write(
        "m-00001-of-999999999.gguf",
        &shard_bytes(
            0,
            2,
            Some(1),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x50,
        ),
    );
    MAX_SINGLE.store(0, Ordering::SeqCst);
    let e = discover_shard_paths(&p)
        .err()
        .expect("of-999999999 が通った");
    let peak = MAX_SINGLE.load(Ordering::SeqCst);
    assert!(e.0.contains("上限"), "予期しないエラー: {}", e.0);
    assert!(
        peak < 1 << 20,
        "巨大 shard 数で {peak} バイトを確保した (OOM 防止の上限が効いていない)"
    );

    // 数字でない index/total はパターン不一致 = 単一ファイル扱い (安全側)
    let p = dir.write(
        "m-abc-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(1),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x50,
        ),
    );
    let got = discover_shard_paths(&p).expect("非数値 index は単一ファイル扱い");
    assert_eq!(got, vec![p]);
}

// ===== 欠けている中間シャード =====

#[test]
fn missing_middle_shard_names_the_missing_file() {
    let dir = TempDir::new("missing");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "m-00001-of-00003.gguf",
        &shard_bytes(
            0,
            3,
            Some(3),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x61,
        ),
    );
    // shard 2 を置かない
    let _p3 = dir.write(
        "m-00003-of-00003.gguf",
        &shard_bytes(
            2,
            3,
            Some(3),
            &[],
            &[one_tensor("c.weight", &dims, 0)],
            nb,
            0x63,
        ),
    );

    let e = discover_shard_paths(&p1).err().expect("欠けが通った");
    assert!(
        e.0.contains("シャードが欠けている"),
        "予期しないエラー: {}",
        e.0
    );
    assert!(
        e.0.contains("m-00002-of-00003.gguf"),
        "欠けファイル名が出ていない: {}",
        e.0
    );
    assert!(e.0.contains("split.count=3"), "予期しないエラー: {}", e.0);

    // open_sharded も同じく Err (パニックしない)
    assert!(GgufFile::open_sharded(&p1).is_err());
}

// ===== 2 番目シャードの破損 =====

#[test]
fn corrupt_second_shard_is_clean_error() {
    let dir = TempDir::new("corrupt");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "c-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x71,
        ),
    );
    // bad magic
    let p2 = dir.write(
        "c-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x72,
        ),
    );
    let mut bad = std::fs::read(&p2).expect("read");
    bad[0] = b'X';
    std::fs::write(&p2, &bad).expect("write bad");

    assert_eq!(discover_shard_paths(&p1).expect("discover").len(), 2);
    let e = GgufFile::open_sharded(&p1)
        .err()
        .expect("bad magic が通った");
    assert!(e.0.contains("bad magic"), "予期しないエラー: {}", e.0);

    // 切り詰め (ヘッダ途中で終わる)
    let mut trunc = shard_bytes(
        1,
        2,
        Some(2),
        &[],
        &[one_tensor("b.weight", &dims, 0)],
        nb,
        0x72,
    );
    trunc.truncate(16);
    std::fs::write(&p2, &trunc).expect("write trunc");
    let e = GgufFile::open_sharded(&p1)
        .err()
        .expect("truncated が通った");
    assert!(e.0.starts_with("EOF"), "予期しないエラー: {}", e.0);
}

// ===== シャード跨ぎの同名テンソル / 0 テンソル =====

#[test]
fn duplicate_tensor_across_shards_is_error() {
    let dir = TempDir::new("dup");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let _p1 = dir.write(
        "d-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("same.weight", &dims, 0)],
            nb,
            0x81,
        ),
    );
    let p2 = dir.write(
        "d-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[],
            &[one_tensor("same.weight", &dims, 0)],
            nb,
            0x82,
        ),
    );
    let e = GgufFile::open_sharded(&p2).err().expect("重複が通った");
    assert!(e.0.contains("重複"), "予期しないエラー: {}", e.0);
}

#[test]
fn zero_tensor_shard_is_accepted() {
    // 既存仕様: メタデータだけのパート (テンソル 0 本) は壊れていない。
    // split.tensors.count はモデル全体の本数 (ここでは 1) なので一致する。
    let dir = TempDir::new("zero");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "z-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(1),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x91,
        ),
    );
    let _p2 = dir.write(
        "z-00002-of-00002.gguf",
        &shard_bytes(1, 2, Some(1), &[], &[], 0, 0),
    );
    let f = GgufFile::open_sharded(&p1).expect("0 テンソル shard が開けない");
    assert_eq!(f.part_count(), 2);
    assert_eq!(f.tensor_order, vec!["a.weight"]);
    assert!(!f
        .tensor_bytes("a.weight")
        .expect("a")
        .iter()
        .any(|&b| b != 0x91));
}

// ===== シャード間メタデータ衝突 =====

#[test]
fn metadata_conflict_resolves_to_first_shard() {
    let dir = TempDir::new("meta");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "x-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[
                ("general.architecture", Val::Str("alpha")),
                ("alpha.only", Val::U32(1)),
            ],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0xa1,
        ),
    );
    let _p2 = dir.write(
        "x-00002-of-00002.gguf",
        &shard_bytes(
            1,
            2,
            Some(2),
            &[
                ("general.architecture", Val::Str("beta")),
                ("beta.only", Val::U32(2)),
            ],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0xa2,
        ),
    );
    let f = GgufFile::open_sharded(&p1).expect("open_sharded");
    // split.no==0 を正とし、他パートにしか無いキーだけ補う (上書きしない)。
    assert_eq!(
        f.get("general.architecture").and_then(|v| v.as_str()),
        Some("alpha")
    );
    assert_eq!(f.get("alpha.only").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(f.get("beta.only").and_then(|v| v.as_u64()), Some(2));
}

// ===== 単一ファイルのフォールバック (従来経路を壊さない) =====

#[test]
fn plain_single_file_falls_back() {
    let dir = TempDir::new("single");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p = dir.write(
        "model.gguf",
        &synth(
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
        ),
    );
    assert_eq!(discover_shard_paths(&p).expect("fallback"), vec![p.clone()]);

    let f = GgufFile::open_sharded(&p).expect("open_sharded single");
    assert_eq!(f.part_count(), 1);
    assert_eq!(f.tensor_order, vec!["a.weight"]);

    // open_split の 1 本経路も従来どおり (split.count 無し)
    let g = GgufFile::open_split(&[p]).expect("open_split single");
    assert_eq!(g.part_count(), 1);
}

#[test]
fn single_shard_of_one_is_single_file() {
    let dir = TempDir::new("one");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p = dir.write(
        "o-00001-of-00001.gguf",
        &shard_bytes(
            0,
            1,
            Some(1),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0xb1,
        ),
    );
    assert_eq!(discover_shard_paths(&p).expect("total 1"), vec![p.clone()]);
    let f = GgufFile::open_sharded(&p).expect("open_sharded total 1");
    assert_eq!(f.part_count(), 1);
    assert_eq!(f.tensor_order, vec!["a.weight"]);
}
