//! task 4899: denno-telemetry / denno-cli の永続化・統計・メトリクス I/O の
//! 敵対的 CPU 監査。
//!
//! 見ていること:
//!
//! 1. pop-dnnoexps / 人気順サイドカーの読み込み: 全バイト境界の切り詰め、
//!    壊れた magic / 版、巨大な長さヘッダ (u32::MAX)、空ファイル、末尾ゴミを
//!    panic せず 1 行の `Err` に落とす。非通常ファイル (ディレクトリ) と
//!    上限を超える大きさのファイルは `fs::read` の前に弾く。
//! 2. メトリクス: 0 秒 / NaN / ±Inf の継続時間でも tok/s と Prometheus text が
//!    壊れない (生の NaN / Inf を出さない、ヒストグラムの +Inf == count)。
//! 3. 保存: 親が無い / 親が通常ファイル / 読み取り専用ディレクトリで
//!    panic せず `Err` を返し、一時ファイルを残さない。
//!
//! denno-cli は bin クレートなので、既存の監査試験 (task 4754) と同じく
//! `#[path]` で実ファイルを取り込む。CPU のみ。GPU / ポート / 数値経路は触らない。

#[path = "../src/serve_metrics.rs"]
#[allow(dead_code)]
mod serve_metrics;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::model::{exp_stats, pop_init};

// ---------------------------------------------------------------------------
// 一時ディレクトリ (テスト終了で丸ごと消す)
// ---------------------------------------------------------------------------

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("d4899-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("一時ディレクトリを作れない");
        Self { path }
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
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sample_counts() -> exp_stats::Counts {
    let mut c = exp_stats::Counts::zeros("model-x", 12_345, 3, 4);
    c.fingerprint = 0x0102_0304_0506_0708;
    for (i, v) in c.cells.iter_mut().enumerate() {
        *v = (i as u32) * 7 + 1;
    }
    c
}

fn sample_profile() -> pop_init::Profile {
    pop_init::Profile {
        n_layer: 2,
        n_expert: 4,
        ranks: vec![vec![3, 1, 0], vec![2]],
    }
}

fn write_bytes(path: &Path, bytes: &[u8]) {
    let mut f = fs::File::create(path).expect("作れない");
    f.write_all(bytes).expect("書けない");
    f.sync_all().expect("sync できない");
}

fn is_root() -> bool {
    // SAFETY: `geteuid` は引数を取らず、プロセスの実効 UID を返すだけの
    // 副作用の無い libc 呼び出し。
    unsafe { libc::geteuid() == 0 }
}

// ---------------------------------------------------------------------------
// 1. exp_stats: 全バイト境界の切り詰めと壊れたヘッダ
// ---------------------------------------------------------------------------

/// 正常な記録を 1 バイトずつ削ったものは、すべて `Err` (panic しない)。
/// 全長ちょうどだけが読める。
#[test]
fn stats_truncated_at_every_byte_boundary_is_err() {
    let c = sample_counts();
    let full = exp_stats::encode(&c);
    assert!(exp_stats::decode(&full).is_ok(), "全長は読めるはず");
    for len in 0..full.len() {
        let r = exp_stats::decode(&full[..len]);
        assert!(r.is_err(), "len={len} で読めてしまった: {r:?}");
    }
}

/// magic / 版 / 長さヘッダの破壊は確保に進む前に `Err`。
#[test]
fn stats_corrupt_header_and_huge_lengths_are_rejected_cheaply() {
    let c = sample_counts();
    let full = exp_stats::encode(&c);

    let mut bad = full.clone();
    bad[0] ^= 0xff; // magic
    assert!(exp_stats::decode(&bad).is_err());

    let mut bad = full.clone();
    bad[8..12].copy_from_slice(&999u32.to_le_bytes()); // 未知の版
    assert!(exp_stats::decode(&bad).is_err());

    // 24 バイトのヘッダだけで u32::MAX 層 x u32::MAX expert を宣言する。
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&exp_stats::MAGIC);
    hdr.extend_from_slice(&exp_stats::FORMAT_VERSION.to_le_bytes());
    hdr.extend_from_slice(&u32::MAX.to_le_bytes()); // n_layer
    hdr.extend_from_slice(&u32::MAX.to_le_bytes()); // n_expert
    hdr.extend_from_slice(&0u32.to_le_bytes()); // dir_len
    assert_eq!(hdr.len(), 24);
    let r = exp_stats::decode(&hdr);
    assert!(r.is_err(), "巨大なセル数を弾けていない: {r:?}");

    // dir_len = u32::MAX でもファイル長で弾く。
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&exp_stats::MAGIC);
    hdr.extend_from_slice(&exp_stats::FORMAT_VERSION.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(exp_stats::decode(&hdr).is_err());

    // 末尾ゴミ。
    let mut trailing = full.clone();
    trailing.push(0);
    assert!(exp_stats::decode(&trailing).is_err());

    // 空。
    assert!(exp_stats::decode(&[]).is_err());
}

/// load_file: ディレクトリ / 上限超過は `fs::read` の前に `Err`、
/// 通常ファイルを指すシンボリックリンクは通る。
#[test]
fn stats_load_rejects_non_regular_and_oversized_files() {
    let tmp = TempDir::new("stats-load");

    // ディレクトリ。
    let dir = tmp.join("a-dir");
    fs::create_dir(&dir).unwrap();
    let e = exp_stats::load_file(&dir, "model-x", 12_345, 0).unwrap_err();
    assert!(e.contains("通常ファイル") || e.contains("読めない"), "{e}");

    // 上限 +1 のスパースファイル (実際には書かない)。確保に進まず Err。
    let big = tmp.join("big.bin");
    let f = fs::File::create(&big).unwrap();
    f.set_len(exp_stats::MAX_STATS_FILE_BYTES + 1).unwrap();
    drop(f);
    let e = exp_stats::load_file(&big, "model-x", 12_345, 0).unwrap_err();
    assert!(e.contains("大きすぎる"), "{e}");

    // 通常ファイルへのシンボリックリンクは通る。
    let real = tmp.join("real.bin");
    write_bytes(&real, &exp_stats::encode(&sample_counts()));
    let link = tmp.join("link.bin");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let c = exp_stats::load_file(&link, "model-x", 12_345, 0x0102_0304_0506_0708)
        .expect("リンク先の通常ファイルは読めるはず");
    assert_eq!(c.cells, sample_counts().cells);
}

// ---------------------------------------------------------------------------
// 2. pop_init: 全バイト境界の切り詰めと範囲外 id
// ---------------------------------------------------------------------------

#[test]
fn pop_truncated_at_every_byte_boundary_is_err() {
    let p = sample_profile();
    let full = pop_init::encode(&p);
    assert!(pop_init::decode(&full).is_ok());
    for len in 0..full.len() {
        let r = pop_init::decode(&full[..len]);
        assert!(r.is_err(), "len={len} で読めてしまった: {r:?}");
    }
}

#[test]
fn pop_corrupt_header_and_out_of_range_ids_are_rejected() {
    let p = sample_profile();
    let full = pop_init::encode(&p);

    let mut bad = full.clone();
    bad[0] ^= 0xff;
    assert!(pop_init::decode(&bad).is_err());

    let mut bad = full.clone();
    bad[8..12].copy_from_slice(&77u32.to_le_bytes());
    assert!(pop_init::decode(&bad).is_err());

    // n_layer = 0 / n_expert = 0 は範囲外。
    let mut bad = full.clone();
    bad[12..16].copy_from_slice(&0u32.to_le_bytes());
    assert!(pop_init::decode(&bad).is_err());
    let mut bad = full.clone();
    bad[16..20].copy_from_slice(&0u32.to_le_bytes());
    assert!(pop_init::decode(&bad).is_err());

    // 層 0 の本数を expert 数 (4) 超にする。
    let mut bad = full.clone();
    bad[20..24].copy_from_slice(&5u32.to_le_bytes());
    assert!(pop_init::decode(&bad).is_err());

    // 層 0 の先頭 expert id を範囲外 (4) にする。
    let mut bad = full.clone();
    bad[24..26].copy_from_slice(&4u16.to_le_bytes());
    assert!(pop_init::decode(&bad).is_err());
}

#[test]
fn pop_load_rejects_non_regular_and_oversized_files() {
    let tmp = TempDir::new("pop-load");

    let dir = tmp.join("a-dir");
    fs::create_dir(&dir).unwrap();
    assert!(pop_init::load(&dir).is_err());

    let big = tmp.join("big.bin");
    let f = fs::File::create(&big).unwrap();
    f.set_len(pop_init::MAX_PROFILE_FILE_BYTES + 1).unwrap();
    drop(f);
    let e = pop_init::load(&big).unwrap_err();
    assert!(e.contains("大きすぎる"), "{e}");

    let real = tmp.join("real.bin");
    write_bytes(&real, &pop_init::encode(&sample_profile()));
    assert_eq!(pop_init::load(&real).unwrap(), sample_profile());
}

// ---------------------------------------------------------------------------
// 3. 保存: 失敗しても panic せず、一時ファイルを残さない
// ---------------------------------------------------------------------------

fn leftover_tmp(dir: &Path) -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.contains(".tmp.") {
                v.push(n);
            }
        }
    }
    v
}

#[test]
fn save_into_missing_parent_or_file_parent_is_err_without_tmp() {
    let tmp = TempDir::new("save-err");
    let c = sample_counts();

    // 親が無い。
    let missing = tmp.join("nope").join("s.bin");
    assert!(exp_stats::save_atomic(&missing, &c).is_err());

    // 親が通常ファイル (ENOTDIR)。
    let file_parent = tmp.join("plain");
    write_bytes(&file_parent, b"x");
    let under_file = file_parent.join("s.bin");
    assert!(exp_stats::save_atomic(&under_file, &c).is_err());
    assert!(leftover_tmp(tmp.path()).is_empty(), "一時ファイルが残った");

    // 人気順サイドカーは親を `create_dir_all` するので、親が通常ファイルなら
    // ENOTDIR で `Err`。既存の正常パスへの保存は通る。
    let p = sample_profile();
    let under_file_pop = file_parent.join("pop.bin");
    assert!(pop_init::save_atomic(&under_file_pop, &p).is_err());
    assert!(exp_stats::save_atomic(&tmp.join("ok.bin"), &c).is_ok());
    assert!(leftover_tmp(tmp.path()).is_empty(), "一時ファイルが残った");
}

#[test]
fn save_into_read_only_dir_is_err_not_panic() {
    use std::os::unix::fs::PermissionsExt;
    if is_root() {
        return; // root は読み取り専用でも書けるので意味がない
    }
    let tmp = TempDir::new("save-ro");
    let ro = tmp.join("ro");
    fs::create_dir(&ro).unwrap();
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).unwrap();

    let path = ro.join("s.bin");
    let r = exp_stats::save_atomic(&path, &sample_counts());
    assert!(r.is_err(), "読み取り専用ディレクトリに書けてしまった");
    assert!(!path.exists());
    assert!(leftover_tmp(&ro).is_empty(), "一時ファイルが残った");

    // 後始末のために戻す。
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o755)).unwrap();
}

// ---------------------------------------------------------------------------
// 4. メトリクス: 0 秒 / 非有限でも tok/s と text が壊れない
// ---------------------------------------------------------------------------

/// 非コメント行の値がすべて有限で、生の `NaN` / `inf` を含まないこと。
fn assert_metrics_text_sane(text: &str) {
    assert!(!text.contains('\r'), "CR が混じった");
    for line in text.lines() {
        if line.starts_with('#') {
            continue;
        }
        assert!(!line.is_empty(), "空行");
        let (_, val) = line.rsplit_once(' ').expect("値が無い");
        let v: f64 = val.parse().unwrap_or_else(|_| panic!("数値でない: {line}"));
        assert!(v.is_finite(), "非有限の値: {line}");
        assert!(!val.contains("NaN") && !val.contains("inf"), "{line}");
    }
}

fn metric_value(text: &str, prefix: &str) -> f64 {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            if rest.starts_with(' ') || rest.starts_with('{') {
                return line.rsplit(' ').next().unwrap().parse().unwrap();
            }
        }
    }
    panic!("系列が無い: {prefix}");
}

#[test]
fn zero_and_non_finite_durations_never_emit_invalid_metrics() {
    use serve_metrics::{record_request, render, set_enabled, ReqSample};

    set_enabled(true);
    let before = render();
    let tok_s_before = metric_value(&before, "denno_last_prefill_tokens_per_second");

    // prefill_secs = 0 は tok/s を更新しない (0 除算で Inf/NaN を出さない)。
    record_request(&ReqSample {
        prompt_tokens: 100,
        reused_tokens: 0,
        output_tokens: 10,
        prefill_secs: 0.0,
        e2e_secs: 0.0,
        inter_token_secs: Some(0.0),
        decode_ms_per_token: Some(0.0),
        failed: false,
        ctx_tokens: 0,
    });
    let after_zero = render();
    assert_eq!(
        metric_value(&after_zero, "denno_last_prefill_tokens_per_second"),
        tok_s_before,
        "prefill_secs=0 で tok/s を更新した (0 除算)"
    );
    assert_metrics_text_sane(&after_zero);

    // 非有限・巨大値でも text は全行有限。
    record_request(&ReqSample {
        prompt_tokens: u64::MAX,
        reused_tokens: u64::MAX,
        output_tokens: u64::MAX,
        prefill_secs: f64::NAN,
        e2e_secs: f64::INFINITY,
        inter_token_secs: Some(f64::NEG_INFINITY),
        decode_ms_per_token: Some(f64::NAN),
        failed: true,
        ctx_tokens: u64::MAX,
    });
    let text = render();
    assert_metrics_text_sane(&text);

    for base in [
        "vllm:time_to_first_token_seconds",
        "vllm:e2e_request_latency_seconds",
        "vllm:request_prefill_time_seconds",
    ] {
        let count = metric_value(&text, &format!("{base}_count"));
        let mut inf = None;
        for line in text.lines() {
            if line.starts_with(&format!("{base}_bucket")) && line.contains("le=\"+Inf\"") {
                inf = Some(line.rsplit(' ').next().unwrap().parse::<f64>().unwrap());
            }
        }
        assert_eq!(inf.expect("+Inf が無い"), count, "{base}: +Inf != count");
    }
}
