//! Task 4604: 分割 GGUF の **境界** 監査 — 欠け・重複 index・無関係ファイル混在・
//! シャード跨ぎの同名テンソル・切り詰めシャード・Unicode パス・空ディレクトリ。
//!
//! 対象は公開 API の [`discover_shard_paths`] / [`GgufFile::open_sharded`] /
//! [`GgufFile::open_split`] と、読み出し時の範囲検査 ([`GgufFile::tensor_bytes`] /
//! [`GgufFile::validate_layout`])。すべて CPU のみ・合成 GGUF・一時ディレクトリ
//! (`Drop` で必ず削除) で決定的に動く。
//!
//! 固定する契約:
//! - 中間シャード欠けは欠けファイル名を名指しした `Err` (パニックしない)
//! - 同じ index のシャードが 2 本あれば `Err`。本文はパス順に正規化され、
//!   何度走らせても同じ (read_dir の列挙順に依存しない)
//! - 無関係な `.gguf` (別 stem の分割 / 単一ファイル) は解決結果に混ざらない。
//!   `--dir` 相当 (全 `.gguf` を open_split に渡す) では fail-closed の `Err`
//! - シャード跨ぎの同名テンソルは `Err` (黙って上書きしない)
//! - データ部が 1 B 欠けたシャードは、open はヘッダのみなので通りうるが、
//!   読み出し / `validate_layout` / ゲート on の open が必ず `Err`
//!   (パニック・SIGBUS・範囲外スライスなし)
//! - Unicode ディレクトリでも同じ順序・同じ `Err`
//! - 空ディレクトリ / 存在しないパス / 0 B シャード / シャード名のディレクトリは
//!   すべて `Err`

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::{discover_shard_paths, GgufFile};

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

/// データ部が始まるファイル内オフセット。
fn data_start_of(bytes: &[u8], data_len: usize) -> usize {
    bytes.len() - data_len
}

// ===== 一時ディレクトリ (Drop で必ず削除) =====

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_4604_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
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

// ===== env ゲートの直列化 =====

/// env はプロセス全体で共有なので、このテストバイナリ内のテストを直列化する
/// (どれも合成ファイル 1 個ぶんで速い)。
fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

struct EnvVar {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvVar {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, val);
        EnvVar { key, prev }
    }
}

impl Drop for EnvVar {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

// ===== 1. 中間シャード欠け =====

#[test]
fn missing_middle_shard_is_clean_error() {
    let _g = env_lock();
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
            0x11,
        ),
    );
    // 00002 を置かない (00003 は置く)
    let _p3 = dir.write(
        "m-00003-of-00003.gguf",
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
    assert!(
        GgufFile::open_sharded(&p1).is_err(),
        "open_sharded が欠けを通した"
    );

    // 末尾シャードから入っても同じ欠けを名指しする
    let e2 = discover_shard_paths(&_p3)
        .err()
        .expect("末尾からの欠けが通った");
    assert!(
        e2.0.contains("m-00002-of-00003.gguf"),
        "予期しないエラー: {}",
        e2.0
    );
}

// ===== 2. 同じ index のシャードが 2 本 (桁違いの名前) =====

#[test]
fn duplicate_shard_index_is_deterministic_error() {
    let _g = env_lock();
    let dir = TempDir::new("dupindex");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "m-00001-of-00003.gguf",
        &shard_bytes(
            0,
            3,
            Some(3),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    // 同じ index 2 の 2 本 (ゼロ詰めが違うだけ)
    dir.write(
        "m-00002-of-00003.gguf",
        &shard_bytes(
            1,
            3,
            Some(3),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    dir.write(
        "m-2-of-00003.gguf",
        &shard_bytes(
            1,
            3,
            Some(3),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    dir.write(
        "m-00003-of-00003.gguf",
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

    let first = discover_shard_paths(&p1)
        .err()
        .expect("重複 index が通った");
    assert!(first.0.contains("重複"), "予期しないエラー: {}", first.0);
    assert!(
        first.0.contains("m-00002-of-00003.gguf"),
        "予期しないエラー: {}",
        first.0
    );
    assert!(
        first.0.contains("m-2-of-00003.gguf"),
        "予期しないエラー: {}",
        first.0
    );

    // read_dir の列挙順に依存しない (何度でも同じ本文)
    for _ in 0..24 {
        let e = discover_shard_paths(&p1)
            .err()
            .expect("重複 index が通った");
        assert_eq!(e.0, first.0, "重複エラーの本文が実行ごとに変わった");
    }
    assert!(
        GgufFile::open_sharded(&p1).is_err(),
        "open_sharded が重複を通した"
    );

    // 同じパスを 2 回 open_split に渡しても重複として弾く
    // (split.count=3 に対して 2 本なので件数不一致が先に出る)
    let e = GgufFile::open_split(&[p1.clone(), p1.clone()])
        .err()
        .expect("同一パス 2 回が通った");
    assert!(
        e.0.contains("連番") || e.0.contains("一致しない"),
        "予期しないエラー: {}",
        e.0
    );

    // split.count が渡した本数と合う 2 分割で同一パスを 2 回渡すと、
    // split.no の連番検査 (重複) で弾く
    let same = dir.write(
        "s-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(1),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    let e = GgufFile::open_split(&[same.clone(), same])
        .err()
        .expect("同一パス 2 回 (2 分割) が通った");
    assert!(e.0.contains("連番"), "予期しないエラー: {}", e.0);
}

// ===== 3. 無関係な .gguf の混在 =====

#[test]
fn mixed_unrelated_gguf_files_are_ignored_by_discovery() {
    let _g = env_lock();
    let dir = TempDir::new("mixed");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "m-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[
                ("general.architecture", Val::Str("qwen4exp")),
                ("qwen4exp.block_count", Val::U32(1)),
            ],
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
    // 単一ファイル (split メタデータ無し) — トークナイザだけの GGUF のつもり
    let plain = dir.write(
        "tokenizer.gguf",
        &synth(
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("tok.weight", &dims, 0)],
            nb,
        ),
    );
    // 別 stem の分割シリーズ
    dir.write(
        "other-00001-of-00003.gguf",
        &shard_bytes(
            0,
            3,
            Some(1),
            &[],
            &[one_tensor("o.weight", &dims, 0)],
            nb,
            0x44,
        ),
    );
    // 関係ない拡張子
    dir.write("notes.txt", b"not a model");

    let got = discover_shard_paths(&p1).expect("無関係ファイル混在で落ちた");
    assert_eq!(
        names(&got),
        vec!["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    );
    // 末尾シャードから入っても同じ順序
    let got2 = discover_shard_paths(&p2).expect("末尾から解決できない");
    assert_eq!(names(&got2), names(&got));

    let f = GgufFile::open_sharded(&p1).expect("無関係ファイル混在で開けない");
    assert_eq!(f.part_count(), 2);
    assert_eq!(f.tensor_order, vec!["a.weight", "b.weight"]);
    assert!(
        f.tensor("tok.weight").is_none(),
        "無関係ファイルのテンソルが混ざった"
    );
    assert!(
        f.tensor("o.weight").is_none(),
        "別 stem のテンソルが混ざった"
    );
    assert!(!f
        .tensor_bytes("b.weight")
        .expect("b")
        .iter()
        .any(|&b| b != 0x22));

    // パターンに合わない名前は従来どおり単一ファイル扱い
    assert_eq!(
        discover_shard_paths(&plain).expect("plain"),
        vec![plain.clone()]
    );

    // `serve-flash --dir` 相当: ディレクトリ直下の .gguf を全部 open_split に渡す形。
    // 無関係ファイルをパートとして数えるので fail-closed の Err (黙って部分モデルを
    // 開かない)。パニックしないことだけを固定する。
    let mut all = vec![p1.clone(), p2.clone(), plain];
    all.push(dir.path().join("other-00001-of-00003.gguf"));
    all.sort();
    let e = GgufFile::open_split(&all)
        .err()
        .expect("無関係ファイルを混ぜた open_split が成功した");
    assert!(
        e.0.contains("split.no") || e.0.contains("split.count") || e.0.contains("一致しない"),
        "予期しないエラー: {}",
        e.0
    );
}

// ===== 4. シャード跨ぎの同名テンソル =====

#[test]
fn duplicate_tensor_across_shards_is_rejected() {
    let _g = env_lock();
    let dir = TempDir::new("duptensor");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    // 3 分割で shard 0 と shard 2 が同じ名前を持つ
    let p1 = dir.write(
        "d-00001-of-00003.gguf",
        &shard_bytes(
            0,
            3,
            Some(3),
            &[("general.architecture", Val::Str("qwen4exp"))],
            &[one_tensor("same.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    dir.write(
        "d-00002-of-00003.gguf",
        &shard_bytes(
            1,
            3,
            Some(3),
            &[],
            &[one_tensor("b.weight", &dims, 0)],
            nb,
            0x22,
        ),
    );
    dir.write(
        "d-00003-of-00003.gguf",
        &shard_bytes(
            2,
            3,
            Some(3),
            &[],
            &[one_tensor("same.weight", &dims, 0)],
            nb,
            0x33,
        ),
    );

    let e = GgufFile::open_sharded(&p1)
        .err()
        .expect("シャード跨ぎの同名テンソルが通った");
    assert!(e.0.contains("重複"), "予期しないエラー: {}", e.0);
    assert!(
        e.0.contains("same.weight"),
        "テンソル名が出ていない: {}",
        e.0
    );
    assert!(
        e.0.contains("d-00003-of-00003.gguf"),
        "重複側のパスが出ていない: {}",
        e.0
    );
    // ファイルはそのまま (読み取り専用) で、再実行しても同じ Err
    let e2 = GgufFile::open_sharded(&p1).err().expect("2 回目が通った");
    assert_eq!(e.0, e2.0, "重複エラーが決定的でない");
}

// ===== 5. データ部が 1 B 欠けたシャード =====

#[test]
fn truncated_payload_one_byte_short_fails_closed() {
    let _g = env_lock();
    let dir = TempDir::new("trunc1");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "t-00001-of-00002.gguf",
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
    let mut s2 = shard_bytes(
        1,
        2,
        Some(2),
        &[],
        &[one_tensor("b.weight", &dims, 0)],
        nb,
        0x22,
    );
    s2.truncate(s2.len() - 1); // ヘッダは完全、データ部だけ 1 B 短い
    let p2 = dir.write("t-00002-of-00002.gguf", &s2);

    // 既定 (レイアウト検査 off) の open はヘッダだけ見るので通る
    let f = GgufFile::open_sharded(&p1).expect("ヘッダが完全なら open は通る (既存仕様)");
    assert_eq!(f.part_count(), 2);
    assert_eq!(f.tensor_order, vec!["a.weight", "b.weight"]);
    assert_eq!(f.tensor("b.weight").expect("b").file, 1);

    // 欠けた側の読み出しは必ず Err (パニックも範囲外スライスもしない)
    let e = f
        .tensor_bytes("b.weight")
        .err()
        .expect("1 B 欠けのテンソルが読めた");
    assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);
    assert!(f.tensor_mapping_parts("b.weight").is_none(), "範囲が返った");
    let e = f
        .validate_layout()
        .err()
        .expect("validate_layout が欠けを通した");
    assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);

    // 欠けていないパートはそのまま読める (欠けが他パートへ波及しない)
    let a = f.tensor_bytes("a.weight").expect("a が読めない");
    assert_eq!(a.len(), nb);
    assert!(!a.iter().any(|&b| b != 0x11), "a のバイト列が壊れた");

    // ゲート on なら open 自体が Err
    {
        let _env = EnvVar::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e = GgufFile::open_sharded(&p1)
            .err()
            .expect("ゲート on で 1 B 欠けの open が通った");
        assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);
        // 欠けの無いディレクトリはゲート on でも開ける (基準線)
        let ok_dir = TempDir::new("trunc1_ok");
        let q1 = ok_dir.write(
            "u-00001-of-00002.gguf",
            &shard_bytes(
                0,
                2,
                Some(2),
                &[],
                &[one_tensor("a.weight", &dims, 0)],
                nb,
                0x11,
            ),
        );
        ok_dir.write(
            "u-00002-of-00002.gguf",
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
        GgufFile::open_sharded(&q1).expect("ゲート on で完全な split が落ちた");
    }
    let _ = p2;
}

// ===== 6. データ部が丸ごと無いシャード (ヘッダのみ) =====

#[test]
fn payload_missing_entirely_is_error_at_open() {
    let _g = env_lock();
    let dir = TempDir::new("nodata");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "n-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    let s2 = shard_bytes(
        1,
        2,
        Some(2),
        &[],
        &[one_tensor("b.weight", &dims, 0)],
        nb,
        0x22,
    );
    let ds = data_start_of(&s2, nb);
    // データ部の直前まで削る = 整列パディングも無い
    let p2 = dir.write("n-00002-of-00002.gguf", &s2[..ds - 1]);

    let e = GgufFile::open_sharded(&p1)
        .err()
        .expect("データ部が丸ごと無いシャードが通った");
    assert!(
        e.0.contains("ファイル終端を超えている") || e.0.contains("EOF"),
        "予期しないエラー: {}",
        e.0
    );
    let _ = p2;
}

// ===== 7. テンソル offset が EOF の彼方 / 桁溢れ / 非整列 =====

#[test]
fn tensor_offset_past_eof_and_overflow_are_clean_errors() {
    let _g = env_lock();
    let dir = TempDir::new("offsets");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);

    // (a) 1<<40 の彼方: open は通り、読み出しが Err
    let p1 = dir.write(
        "o-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("far.weight", &dims, 1 << 40)],
            nb,
            0x11,
        ),
    );
    dir.write(
        "o-00002-of-00002.gguf",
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
    let f = GgufFile::open_sharded(&p1).expect("ヘッダのみの open が落ちた");
    let e = f
        .tensor_bytes("far.weight")
        .err()
        .expect("EOF の彼方の offset が読めた");
    assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);
    assert!(f.validate_layout().is_err(), "validate_layout が通した");

    // (b) u64::MAX の offset: 加算の桁溢れを Err にする (wrap しない)
    let d2 = TempDir::new("overflow");
    let q1 = d2.write(
        "p-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("huge.weight", &dims, u64::MAX)],
            nb,
            0x11,
        ),
    );
    d2.write(
        "p-00002-of-00002.gguf",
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
    let f = GgufFile::open_sharded(&q1).expect("ヘッダのみの open が落ちた (overflow)");
    let e = f
        .tensor_bytes("huge.weight")
        .err()
        .expect("u64::MAX offset が読めた");
    assert!(e.0.contains("桁溢れ"), "予期しないエラー: {}", e.0);

    // (c) 整列していないが範囲内の offset は「その位置から読む」(誤検出しない)
    let d3 = TempDir::new("unaligned");
    let off = 33u64;
    let r1 = d3.write(
        "r-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("mis.weight", &dims, off)],
            off as usize + nb,
            0x44,
        ),
    );
    d3.write(
        "r-00002-of-00002.gguf",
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
    let f = GgufFile::open_sharded(&r1).expect("非整列 offset の open が落ちた");
    let bytes = f
        .tensor_bytes("mis.weight")
        .expect("非整列 offset が読めない");
    assert_eq!(bytes.len(), nb);
    assert!(!bytes.iter().any(|&b| b != 0x44), "読み出し位置が違う");
    f.validate_layout()
        .expect("非整列でも範囲内なら validate_layout は通る");
}

// ===== 8. Unicode ディレクトリ =====

#[test]
fn unicode_directory_paths_work() {
    let _g = env_lock();
    let dir = TempDir::new("モデル_測試_ñ");
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);
    let p1 = dir.write(
        "u-00001-of-00002.gguf",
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
        "u-00002-of-00002.gguf",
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

    let got = discover_shard_paths(&p1).expect("Unicode ディレクトリで解決できない");
    assert_eq!(
        names(&got),
        vec!["u-00001-of-00002.gguf", "u-00002-of-00002.gguf"]
    );
    let f = GgufFile::open_sharded(&p1).expect("Unicode ディレクトリで開けない");
    assert_eq!(f.part_count(), 2);
    assert_eq!(f.tensor_order, vec!["a.weight", "b.weight"]);
    assert!(!f
        .tensor_bytes("b.weight")
        .expect("b")
        .iter()
        .any(|&b| b != 0x22));

    // Unicode ディレクトリでも欠けは名指しの Err
    std::fs::remove_file(&p2).expect("remove shard 2");
    let e = discover_shard_paths(&p1).err().expect("欠けが通った");
    assert!(
        e.0.contains("u-00002-of-00002.gguf"),
        "予期しないエラー: {}",
        e.0
    );
    assert!(e.0.contains("欠けている"), "予期しないエラー: {}", e.0);
}

// ===== 9. 空ディレクトリ / 存在しないパス / 0 B シャード / ディレクトリ名 =====

#[test]
fn empty_dir_and_degenerate_shards_fail_closed() {
    let _g = env_lock();
    let dims = [64u64, 1];
    let nb = q4_bytes(64, 1);

    // (a) 空ディレクトリ: シャード名を指しても「1 本目が無い」
    let empty = TempDir::new("empty");
    let ghost = empty.path().join("e-00001-of-00002.gguf");
    let e = discover_shard_paths(&ghost)
        .err()
        .expect("空ディレクトリが通った");
    assert!(e.0.contains("欠けている"), "予期しないエラー: {}", e.0);
    assert!(
        e.0.contains("e-00001-of-00002.gguf"),
        "予期しないエラー: {}",
        e.0
    );
    assert!(GgufFile::open_sharded(&ghost).is_err());
    // 存在しないパスの単一ファイル open も Err (パニックしない)
    assert!(GgufFile::open(&ghost).is_err());

    // (b) 0 B のシャード: mmap が失敗して Err (パニックしない)
    let zb = TempDir::new("zerobyte");
    let p1 = zb.write(
        "z-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    zb.write("z-00002-of-00002.gguf", b"");
    let e = GgufFile::open_sharded(&p1)
        .err()
        .expect("0 B シャードが開けた");
    assert!(!e.0.is_empty(), "エラー本文が空");
    // 0 B でも discover 自体はパスを返す (存在検査は open が行う)
    assert_eq!(discover_shard_paths(&p1).expect("discover").len(), 2);

    // (c) シャード名のディレクトリ: パートとして数えず「欠け」にする
    let dd = TempDir::new("dirdummy");
    let q1 = dd.write(
        "w-00001-of-00002.gguf",
        &shard_bytes(
            0,
            2,
            Some(2),
            &[],
            &[one_tensor("a.weight", &dims, 0)],
            nb,
            0x11,
        ),
    );
    std::fs::create_dir(dd.path().join("w-00002-of-00002.gguf")).expect("mkdir shard name");
    let e = discover_shard_paths(&q1)
        .err()
        .expect("ディレクトリをシャードとして数えた");
    assert!(e.0.contains("欠けている"), "予期しないエラー: {}", e.0);
}
