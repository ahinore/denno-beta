//! task 3171: denno-cli のモデルパス解決・シンボリックリンク・分割 GGUF の
//! 欠け検出・エラー文言を実バイナリ (`CARGO_BIN_EXE_denno`) で黒箱監査する。
//!
//! 対象は CPU だけで動くサブコマンド (`inspect` / `tokenize` / `doctor`)。
//! 確かめること:
//! 1. `inspect` はディレクトリ / 存在しないパス / 壊れたシンボリックリンク /
//!    ディレクトリへのシンボリックリンク / 読めないパーミッションで panic せず
//!    非 0 で終わり、stderr に理由を出す。実体ファイルへのシンボリックリンクは通る。
//! 2. `tokenize --dir` はディレクトリ内の壊れたシンボリックリンク (.gguf 名) を
//!    黙って無視する (P1856 の回帰防止)。ディレクトリ自体へのシンボリックリンクは通る。
//! 3. 分割 GGUF のパートが欠けたディレクトリ / 単一パートを直接指定 / 重複パートは
//!    終了コード 3 で、欠けや重複を名指しする (task 3171 の修正点)。
//! 4. `doctor --dir` はファイル名 (`-NNNNN-of-MMMMM.gguf`) から欠けを検出し非 0。
//!
//! どの経路でも `panicked at` を出さない (終了コード 101 にしない) ことを固定する。

use std::os::unix::fs::symlink;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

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
            "denno3171_{}_{}_{}_{}",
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

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // パーミッションを落としたディレクトリ/ファイルを消せるように戻す。
        if let Ok(rd) = std::fs::read_dir(&self.path) {
            for e in rd.flatten() {
                let p = e.path();
                let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755));
            }
        }
        let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o755));
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== 合成 GGUF の書き出し (tokenize_941 / inspect_shards_1701 と同じ形) =====

enum Kv<'a> {
    Str(&'a str),
    U32(u32),
    StrArr(&'a [String]),
    U32Arr(&'a [u32]),
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const T_F32: u32 = 0;

/// `(名前, 次元, 型 id, データ部オフセット)`
type TensorSpec = (&'static str, Vec<u64>, u32, u64);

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
                for it in items.iter() {
                    w_str(&mut b, it);
                }
            }
            Kv::U32Arr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_U32.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    b.extend(it.to_le_bytes());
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

    let data_start = b.len().div_ceil(32) * 32;
    b.resize(data_start + data_len as usize, 0);
    b
}

/// GPT-2 / llama.cpp の byte → unicode 写像 (全 256 バイト)。
fn byte_level_map() -> Vec<char> {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(0x21u32..=0x7E);
    bs.extend(0xA1u32..=0xAD);
    bs.extend(0xAEu32..=0xFF);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = vec![' '; 256];
    for i in 0..bs.len() {
        map[bs[i] as usize] = char::from_u32(cs[i]).expect("mapped char");
    }
    map
}

fn bl(s: &str, map: &[char]) -> String {
    s.as_bytes().iter().map(|&b| map[b as usize]).collect()
}

/// トークナイザ・メタデータ一式 (これだけで `tokenize` が成功する最小構成)。
fn tokenizer_kvs<'a>(
    tokens: &'a [String],
    merges: &'a [String],
    types: &'a [u32],
) -> Vec<(&'a str, Kv<'a>)> {
    vec![
        ("general.architecture", Kv::Str("qwen4exp")),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen35")),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
        ("tokenizer.ggml.merges", Kv::StrArr(merges)),
        ("tokenizer.ggml.token_type", Kv::U32Arr(types)),
    ]
}

/// 正常な単一 GGUF (トークナイザあり)。
fn valid_gguf() -> Vec<u8> {
    let map = byte_level_map();
    let tokens = vec![bl("a", &map), bl("ab", &map), bl("b", &map)];
    let merges = vec![format!("{} {}", bl("a", &map), bl("b", &map))];
    let types = vec![1u32, 1, 1];
    let kvs = tokenizer_kvs(&tokens, &merges, &types);
    let tensors: Vec<TensorSpec> = vec![("token_embd.weight", vec![8, 4], T_F32, 0)];
    gguf_bytes(&kvs, &tensors, 0)
}

/// 分割 GGUF の 1 パート。`split.no` / `split.count` / `split.tensors.count` を持つ。
/// トークナイザは part 0 にだけ置く。
fn split_part(no: u32, count: u32, tensors_count: u32) -> Vec<u8> {
    let map = byte_level_map();
    let mut kvs: Vec<(&str, Kv)> = vec![
        ("split.no", Kv::U32(no)),
        ("split.count", Kv::U32(count)),
        ("split.tensors.count", Kv::U32(tensors_count)),
    ];
    let tokens = vec![bl("a", &map), bl("ab", &map), bl("b", &map)];
    let merges = vec![format!("{} {}", bl("a", &map), bl("b", &map))];
    let types = vec![1u32, 1, 1];
    if no == 0 {
        kvs.extend(tokenizer_kvs(&tokens, &merges, &types));
    }
    let tname = if no == 0 {
        "token_embd.weight"
    } else {
        "blk.0.attn_q.weight"
    };
    let tensors: Vec<TensorSpec> = vec![(tname, vec![8, 4], T_F32, 0)];
    gguf_bytes(&kvs, &tensors, 0)
}

// ===== CLI 起動 =====

fn denno() -> Command {
    Command::new(env!("CARGO_BIN_EXE_denno"))
}

fn inspect(path: &Path) -> Output {
    denno()
        .arg("inspect")
        .arg(path)
        .output()
        .expect("run denno inspect")
}

fn tokenize(dir: &Path, text: &str) -> Output {
    denno()
        .arg("tokenize")
        .arg("--dir")
        .arg(dir)
        .arg("--text")
        .arg(text)
        .output()
        .expect("run denno tokenize")
}

fn doctor_dir(dir: &Path) -> Output {
    denno()
        .arg("doctor")
        .arg("--dir")
        .arg(dir)
        .output()
        .expect("run denno doctor")
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// panic していないこと (終了コード 101 でなく、stderr に `panicked at` が無い)。
fn assert_no_panic(out: &Output, what: &str) {
    let code = out.status.code();
    assert_ne!(code, Some(101), "{what}: panicked (code 101)\n{}", stderr_of(out));
    assert!(
        !stderr_of(out).contains("panicked at"),
        "{what}: panic in stderr\n{}",
        stderr_of(out)
    );
}

/// 非 0 で終わり、panic せず、stderr に `needle` を含む。
fn assert_fails_with(out: &Output, what: &str, code: i32, needle: &str) {
    assert_no_panic(out, what);
    assert_eq!(
        out.status.code(),
        Some(code),
        "{what}: expected exit {code}, got {:?}\nstderr: {}",
        out.status.code(),
        stderr_of(out)
    );
    let err = stderr_of(out);
    assert!(
        err.contains(needle),
        "{what}: stderr must mention {needle:?}\nstderr: {err}"
    );
}

/// root で走るとパーミッションを無視して読めてしまうので、その確認だけ飛ばす。
fn skip_if_root() -> bool {
    // SAFETY: `geteuid` は引数も副作用も無い単純な libc 呼び出し。
    unsafe { libc::geteuid() == 0 }
}

// ===== 1. inspect: パス解決とシンボリックリンク =====

#[test]
fn inspect_directory_exits_nonzero_and_names_directory() {
    let td = TempDir::new("insp_dir");
    let out = inspect(td.as_path());
    assert_fails_with(&out, "inspect dir", 1, "ディレクトリ");
}

#[test]
fn inspect_missing_path_exits_nonzero_without_panic() {
    let td = TempDir::new("insp_missing");
    let missing = td.as_path().join("nope.gguf");
    let out = inspect(&missing);
    assert_no_panic(&out, "inspect missing");
    assert_eq!(out.status.code(), Some(1), "{}", stderr_of(&out));
    assert!(!stderr_of(&out).is_empty(), "must explain the failure");
}

#[test]
fn inspect_broken_symlink_exits_nonzero_without_panic() {
    let td = TempDir::new("insp_broken");
    let link = td.as_path().join("broken.gguf");
    symlink(td.as_path().join("does-not-exist-3171"), &link).expect("symlink");
    let out = inspect(&link);
    assert_no_panic(&out, "inspect broken symlink");
    assert_eq!(out.status.code(), Some(1), "{}", stderr_of(&out));
    assert!(!stderr_of(&out).is_empty(), "must explain the failure");
}

#[test]
fn inspect_symlink_to_directory_reports_directory() {
    let td = TempDir::new("insp_linkdir");
    let link = td.as_path().join("dirlink.gguf");
    symlink(td.as_path(), &link).expect("symlink");
    let out = inspect(&link);
    assert_fails_with(&out, "inspect symlink->dir", 1, "ディレクトリ");
}

#[test]
fn inspect_symlink_to_valid_file_succeeds() {
    let td = TempDir::new("insp_linkfile");
    let real = td.write("m.gguf", &valid_gguf());
    let link = td.as_path().join("link.gguf");
    symlink(&real, &link).expect("symlink");
    let out = inspect(&link);
    assert_no_panic(&out, "inspect symlink->file");
    assert_eq!(out.status.code(), Some(0), "{}", stderr_of(&out));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("path:"), "stdout must be a report:\n{s}");
}

#[test]
fn inspect_unreadable_file_exits_nonzero_without_panic() {
    if skip_if_root() {
        return;
    }
    let td = TempDir::new("insp_perm");
    let p = td.write("m.gguf", &valid_gguf());
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).expect("chmod");
    let out = inspect(&p);
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).expect("restore");
    assert_no_panic(&out, "inspect unreadable");
    assert_eq!(out.status.code(), Some(1), "{}", stderr_of(&out));
    assert!(!stderr_of(&out).is_empty(), "must explain the failure");
}

// ===== 2. tokenize: 壊れたシンボリックリンクの無視 / ディレクトリのシンボリックリンク =====

#[test]
fn tokenize_ignores_broken_symlink_named_gguf() {
    let td = TempDir::new("tok_broken_in_dir");
    td.write("m.gguf", &valid_gguf());
    // 正当なモデルの隣に壊れた .gguf シンボリックリンクがあっても開ける (P1856)。
    symlink(td.as_path().join("gone-3171"), td.as_path().join("bad.gguf")).expect("symlink");
    let out = tokenize(td.as_path(), "ab");
    assert_no_panic(&out, "tokenize broken symlink in dir");
    assert_eq!(
        out.status.code(),
        Some(0),
        "broken .gguf symlink must be ignored\nstderr: {}",
        stderr_of(&out)
    );
}

#[test]
fn tokenize_symlink_to_dir_succeeds() {
    let td = TempDir::new("tok_linkdir");
    td.write("m.gguf", &valid_gguf());
    let link = td.as_path().join("dirlink");
    symlink(td.as_path(), &link).expect("symlink");
    let out = tokenize(&link, "ab");
    assert_no_panic(&out, "tokenize symlink->dir");
    assert_eq!(out.status.code(), Some(0), "{}", stderr_of(&out));
}

#[test]
fn tokenize_broken_symlink_as_dir_exits_3() {
    let td = TempDir::new("tok_broken_dir");
    let link = td.as_path().join("dirlink");
    symlink(td.as_path().join("gone-3171"), &link).expect("symlink");
    let out = tokenize(&link, "ab");
    assert_fails_with(&out, "tokenize broken symlink dir", 3, "存在しない");
}

#[test]
fn tokenize_missing_dir_exits_3() {
    let td = TempDir::new("tok_missing");
    let out = tokenize(&td.as_path().join("nope"), "ab");
    assert_fails_with(&out, "tokenize missing dir", 3, "存在しない");
}

#[test]
fn tokenize_unreadable_dir_exits_3_without_panic() {
    if skip_if_root() {
        return;
    }
    let td = TempDir::new("tok_perm");
    let sub = td.as_path().join("model");
    std::fs::create_dir_all(&sub).expect("mkdir");
    std::fs::write(sub.join("m.gguf"), valid_gguf()).expect("write");
    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000)).expect("chmod");
    let out = tokenize(&sub, "ab");
    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755)).expect("restore");
    assert_fails_with(&out, "tokenize unreadable dir", 3, "読めない");
}

// ===== 3. tokenize: 分割 GGUF の欠け検出 (task 3171 の修正点) =====

#[test]
fn tokenize_missing_shard_in_dir_exits_3_and_names_split_count() {
    let td = TempDir::new("tok_missing_shard");
    // part 0 of 2 だけを置く (part 1 が欠けている)。
    td.write("m-00001-of-00002.gguf", &split_part(0, 2, 2));
    let out = tokenize(td.as_path(), "ab");
    assert_fails_with(&out, "tokenize missing shard", 3, "パートが欠け");
    assert!(
        stderr_of(&out).contains("split.count=2"),
        "must report the declared count\nstderr: {}",
        stderr_of(&out)
    );
}

#[test]
fn tokenize_single_split_part_file_exits_3() {
    let td = TempDir::new("tok_missing_shard_file");
    // 分割の part 0 を --dir に直接渡す (part 1 が無い)。
    let p = td.write("m-00001-of-00002.gguf", &split_part(0, 2, 2));
    let out = tokenize(&p, "ab");
    assert_fails_with(&out, "tokenize single split part", 3, "パートが欠け");
}

#[test]
fn tokenize_complete_split_dir_succeeds() {
    let td = TempDir::new("tok_split_ok");
    td.write("m-00001-of-00002.gguf", &split_part(0, 2, 2));
    td.write("m-00002-of-00002.gguf", &split_part(1, 2, 2));
    let out = tokenize(td.as_path(), "ab");
    assert_no_panic(&out, "tokenize complete split");
    assert_eq!(out.status.code(), Some(0), "{}", stderr_of(&out));
}

#[test]
fn tokenize_duplicate_shard_no_exits_3() {
    let td = TempDir::new("tok_dup_shard");
    // どちらも split.no=0 (連番でない) → open_split が弾く。
    td.write("m-a-00001-of-00002.gguf", &split_part(0, 2, 2));
    td.write("m-b-00001-of-00002.gguf", &split_part(0, 2, 2));
    let out = tokenize(td.as_path(), "ab");
    assert_no_panic(&out, "tokenize duplicate shard");
    assert_eq!(out.status.code(), Some(3), "{}", stderr_of(&out));
    assert!(
        stderr_of(&out).contains("split.no"),
        "must name split.no\nstderr: {}",
        stderr_of(&out)
    );
}

// ===== 4. doctor: ファイル名からの欠け検出 =====

#[test]
fn doctor_missing_shard_exits_nonzero_with_message() {
    let td = TempDir::new("doc_missing_shard");
    td.write("m-00001-of-00002.gguf", &split_part(0, 2, 2));
    let out = doctor_dir(td.as_path());
    assert_no_panic(&out, "doctor missing shard");
    assert_eq!(out.status.code(), Some(1), "{}", stderr_of(&out));
    // レポート本体 (stdout) に欠けを名指しし、stderr は NG の要約を出す。
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(
        s.contains("シャードが欠けている"),
        "report must name the missing shard\nstdout: {s}"
    );
    assert!(
        stderr_of(&out).contains("欠け 1"),
        "stderr must summarize the NG check\nstderr: {}",
        stderr_of(&out)
    );
}

#[test]
fn doctor_complete_shard_dir_does_not_fail() {
    let td = TempDir::new("doc_shard_ok");
    td.write("m-00001-of-00002.gguf", &split_part(0, 2, 2));
    td.write("m-00002-of-00002.gguf", &split_part(1, 2, 2));
    let out = doctor_dir(td.as_path());
    assert_no_panic(&out, "doctor complete shard");
    assert_eq!(out.status.code(), Some(0), "{}", stderr_of(&out));
}
