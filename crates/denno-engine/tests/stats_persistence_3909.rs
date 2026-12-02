//! task 3909: 使用回数 (`dnnoexps-*.bin`) と起動時の人気順キャッシュ
//! (`pop-dnnoexps-*.bin`) のファイル永続化を固定する。
//!
//! 対象は保存・再読込の往復、破損 (切り詰め・識別子/版の反転・末尾の余り・
//! 過大なヘッダ)、権限エラー、そして同じディレクトリに 2 形式と `.tmp` が
//! 同居しても各自が自分のファイルだけを選ぶこと。エンジンの数値経路や既定は
//! 一切変えない。
//!
//! すべて決定的 (乱数・時刻に依存しない)。一時ディレクトリは [`TempDir`] が
//! Drop で消す。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::model::exp_stats;
use denno_engine::model::pop_init;

// ---------------------------------------------------------------------------
// 一時ディレクトリ (Drop で消す)
// ---------------------------------------------------------------------------

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("denno-p3909-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).expect("一時ディレクトリを作れない");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// サンプル
// ---------------------------------------------------------------------------

fn sample_counts() -> exp_stats::Counts {
    let mut c = exp_stats::Counts::zeros("modelA", 3_072_000, 3, 4);
    c.fingerprint = 0x0123_4567_89ab_cdef;
    c.cells = vec![
        0, 3, 0, 1, //
        5, 0, 2, 0, //
        0, 0, 9, 4,
    ];
    c
}

fn sample_profile() -> pop_init::Profile {
    pop_init::Profile {
        n_layer: 3,
        n_expert: 4,
        ranks: vec![vec![1, 3], vec![2], vec![]],
    }
}

fn list_names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    v.sort();
    v
}

/// 保存先ディレクトリから使用回数ファイルだけを選ぶ (実運用の探索規則)。
fn stats_candidates(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("dnnoexps-") && n.ends_with(".bin"))
                .unwrap_or(false)
        })
        .collect();
    v.sort();
    v
}

/// 保存先ディレクトリから人気順キャッシュだけを選ぶ (実運用の探索規則)。
fn pop_candidates(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("pop-dnnoexps-") && n.ends_with(".bin"))
                .unwrap_or(false)
        })
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------------------
// 往復 (保存 → 再読込)
// ---------------------------------------------------------------------------

#[test]
fn stats_roundtrip_save_and_reload() {
    let dir = TempDir::new("stats-rt");
    let name = exp_stats::stats_file_name("modelA", 3_072_000);
    assert!(name.starts_with("dnnoexps-"), "{name}");
    assert!(!name.starts_with("pop-"), "{name}");
    let path = dir.path().join(&name);
    let c = sample_counts();

    exp_stats::save_atomic(&path, &c).expect("保存");
    let got = exp_stats::load_file(&path, "modelA", 3_072_000, c.fingerprint).expect("読める");
    assert_eq!(got, c);
    // 別モデル・別指紋としては読めない (fail closed)
    assert!(exp_stats::load_file(&path, "modelB", 3_072_000, c.fingerprint).is_err());
    assert!(exp_stats::load_file(&path, "modelA", 1, c.fingerprint).is_err());
    assert!(exp_stats::load_file(&path, "modelA", 3_072_000, c.fingerprint ^ 1).is_err());
}

#[test]
fn pop_roundtrip_save_and_reload() {
    let dir = TempDir::new("pop-rt");
    let path = pop_init::resolve_path(None, dir.path().to_str(), "modelA", 3_072_000);
    let fname = path.file_name().unwrap().to_string_lossy().to_string();
    assert!(fname.starts_with("pop-dnnoexps-"), "{fname}");
    assert!(fname.ends_with(".bin"), "{fname}");
    let p = sample_profile();

    pop_init::save_atomic(&path, &p).expect("保存");
    assert_eq!(pop_init::load(&path).expect("読める"), p);
}

// ---------------------------------------------------------------------------
// 破損: 切り詰め
// ---------------------------------------------------------------------------

#[test]
fn stats_truncated_bytes_are_rejected_without_panic() {
    let full = exp_stats::encode(&sample_counts());
    // 0..=32 バイト (ヘッダ境界を含む) はすべて Err。
    for len in 0..=32usize.min(full.len()) {
        assert!(
            exp_stats::decode(&full[..len]).is_err(),
            "{len} バイトで読めてしまった"
        );
    }
    // 途中で切る (本文の半ば) も Err。
    for len in [33usize, full.len() / 2, full.len() - 1] {
        if len < full.len() {
            assert!(
                exp_stats::decode(&full[..len]).is_err(),
                "{len} バイト (全 {} ) で読めてしまった",
                full.len()
            );
        }
    }
    // 完全なバイト列だけが通る。
    assert!(exp_stats::decode(&full).is_ok());
}

#[test]
fn pop_truncated_bytes_are_rejected_without_panic() {
    let full = pop_init::encode(&sample_profile());
    for len in 0..=32usize.min(full.len()) {
        assert!(
            pop_init::decode(&full[..len]).is_err(),
            "{len} バイトで読めてしまった"
        );
    }
    for len in [33usize, full.len() / 2, full.len() - 1] {
        if len < full.len() {
            assert!(
                pop_init::decode(&full[..len]).is_err(),
                "{len} バイト (全 {} ) で読めてしまった",
                full.len()
            );
        }
    }
    assert!(pop_init::decode(&full).is_ok());
}

// ---------------------------------------------------------------------------
// 破損: 識別子・版のビット反転
// ---------------------------------------------------------------------------

#[test]
fn stats_magic_and_version_bitflips_are_rejected() {
    let full = exp_stats::encode(&sample_counts());
    for i in 0..8 {
        let mut b = full.clone();
        b[i] ^= 0x01;
        assert!(exp_stats::decode(&b).is_err(), "識別子 {i} の反転が通った");
    }
    for bit in 0..32 {
        let mut b = full.clone();
        b[8 + bit / 8] ^= 1 << (bit % 8);
        assert!(
            exp_stats::decode(&b).is_err(),
            "版 bit {bit} の反転が通った"
        );
    }
}

#[test]
fn pop_magic_and_version_bitflips_are_rejected() {
    let full = pop_init::encode(&sample_profile());
    for i in 0..8 {
        let mut b = full.clone();
        b[i] ^= 0x01;
        assert!(pop_init::decode(&b).is_err(), "識別子 {i} の反転が通った");
    }
    for bit in 0..32 {
        let mut b = full.clone();
        b[8 + bit / 8] ^= 1 << (bit % 8);
        assert!(pop_init::decode(&b).is_err(), "版 bit {bit} の反転が通った");
    }
}

// ---------------------------------------------------------------------------
// 破損: 末尾の余り
// ---------------------------------------------------------------------------

#[test]
fn trailing_garbage_is_rejected() {
    let stats = exp_stats::encode(&sample_counts());
    for extra in [1usize, 4, 8] {
        let mut b = stats.clone();
        b.extend(std::iter::repeat(0xAB).take(extra));
        assert!(
            exp_stats::decode(&b).is_err(),
            "使用回数に {extra} バイトの余りが通った"
        );
    }

    let pop = pop_init::encode(&sample_profile());
    for extra in [1usize, 2, 4] {
        let mut b = pop.clone();
        b.extend(std::iter::repeat(0xCD).take(extra));
        assert!(
            pop_init::decode(&b).is_err(),
            "人気順に {extra} バイトの余りが通った"
        );
    }
}

// ---------------------------------------------------------------------------
// 破損: 過大なヘッダ (巨大確保・パニックをしない)
// ---------------------------------------------------------------------------

#[test]
fn oversized_count_headers_are_rejected_cheaply() {
    // 使用回数: n_layer = n_expert = u32::MAX を主張するヘッダだけ。
    let mut b = Vec::new();
    b.extend_from_slice(&exp_stats::MAGIC);
    b.extend_from_slice(&exp_stats::FORMAT_VERSION.to_le_bytes());
    b.extend_from_slice(&u32::MAX.to_le_bytes()); // n_layer
    b.extend_from_slice(&u32::MAX.to_le_bytes()); // n_expert
    b.extend_from_slice(&0u32.to_le_bytes()); // dir_len
    assert!(exp_stats::decode(&b).is_err(), "過大なセル数ヘッダが通った");

    // 1 億 x 1 億 (掛け算は溢れないがバイト数が過大) も Err。
    let mut b = Vec::new();
    b.extend_from_slice(&exp_stats::MAGIC);
    b.extend_from_slice(&exp_stats::FORMAT_VERSION.to_le_bytes());
    b.extend_from_slice(&100_000_000u32.to_le_bytes());
    b.extend_from_slice(&100_000_000u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    assert!(exp_stats::decode(&b).is_err(), "1e8 x 1e8 のヘッダが通った");

    // 人気順: 層数が u16 の範囲外。
    let mut b = Vec::new();
    b.extend_from_slice(pop_init::MAGIC);
    b.extend_from_slice(&pop_init::VERSION.to_le_bytes());
    b.extend_from_slice(&70_000u32.to_le_bytes()); // n_layer > u16::MAX
    b.extend_from_slice(&512u32.to_le_bytes());
    assert!(pop_init::decode(&b).is_err(), "層数 70000 が通った");

    // 人気順: 層数は範囲内だが本文が無い (層 0 の本数が読めない)。
    let mut b = Vec::new();
    b.extend_from_slice(pop_init::MAGIC);
    b.extend_from_slice(&pop_init::VERSION.to_le_bytes());
    b.extend_from_slice(&65_535u32.to_le_bytes()); // u16::MAX 層を主張
    b.extend_from_slice(&512u32.to_le_bytes());
    assert!(pop_init::decode(&b).is_err(), "本文の無い 65535 層が通った");

    // 人気順: 本数が expert 数を超える。
    let mut b = Vec::new();
    b.extend_from_slice(pop_init::MAGIC);
    b.extend_from_slice(&pop_init::VERSION.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes()); // n_layer
    b.extend_from_slice(&4u32.to_le_bytes()); // n_expert
    b.extend_from_slice(&5u32.to_le_bytes()); // count > n_expert
    assert!(pop_init::decode(&b).is_err(), "本数 5 > expert 4 が通った");
}

// ---------------------------------------------------------------------------
// 権限エラー (読み書き) は panic せず Err になる
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn permission_errors_return_err_without_panic() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("perm");

    // 読めないファイル (mode 000) は load_file が Err。
    let stats_path = dir
        .path()
        .join(exp_stats::stats_file_name("modelA", 3_072_000));
    exp_stats::save_atomic(&stats_path, &sample_counts()).expect("保存");
    let pop_path = pop_init::resolve_path(None, dir.path().to_str(), "modelA", 3_072_000);
    pop_init::save_atomic(&pop_path, &sample_profile()).expect("保存");

    std::fs::set_permissions(&stats_path, std::fs::Permissions::from_mode(0o000)).expect("chmod");
    std::fs::set_permissions(&pop_path, std::fs::Permissions::from_mode(0o000)).expect("chmod");

    // 特権 (root) で走ると読めてしまうので、その場合はスキップする。
    if std::fs::read(&stats_path).is_err() {
        assert!(exp_stats::load_file(&stats_path, "modelA", 3_072_000, 0).is_err());
        assert!(pop_init::load(&pop_path).is_err());
    }
    // 後始末 (Drop の remove_dir_all が通るように戻す)
    let _ = std::fs::set_permissions(&stats_path, std::fs::Permissions::from_mode(0o644));
    let _ = std::fs::set_permissions(&pop_path, std::fs::Permissions::from_mode(0o644));

    // 書き込めないディレクトリ (mode 0555) への保存は Err。
    let ro = dir.path().join("ro");
    std::fs::create_dir_all(&ro).expect("dir");
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).expect("chmod");
    let can_write = std::fs::write(ro.join("probe"), b"x").is_ok();
    let _ = std::fs::remove_file(ro.join("probe"));
    if !can_write {
        let p = ro.join(exp_stats::stats_file_name("modelA", 3_072_000));
        assert!(exp_stats::save_atomic(&p, &sample_counts()).is_err());
        let q = ro.join("pop-dnnoexps-modelA-3072000.bin");
        assert!(pop_init::save_atomic(&q, &sample_profile()).is_err());
    }
    let _ = std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755));
}

// ---------------------------------------------------------------------------
// 同居: 2 形式 + 余計な .tmp が同じディレクトリにあっても混ざらない
// ---------------------------------------------------------------------------

#[test]
fn both_formats_and_stray_tmp_coexist_without_collision() {
    let dir = TempDir::new("coexist");
    let stats_name = exp_stats::stats_file_name("modelA", 3_072_000);
    let pop_path = pop_init::resolve_path(None, dir.path().to_str(), "modelA", 3_072_000);
    let pop_name = pop_path.file_name().unwrap().to_string_lossy().to_string();

    // 名前の規則が重ならない (探索述語が互いに素)。
    assert!(stats_name.starts_with("dnnoexps-"));
    assert!(!stats_name.starts_with("pop-"));
    assert!(pop_name.starts_with("pop-dnnoexps-"));
    assert_ne!(stats_name, pop_name);

    let stats_path = dir.path().join(&stats_name);
    exp_stats::save_atomic(&stats_path, &sample_counts()).expect("stats 保存");
    pop_init::save_atomic(&pop_path, &sample_profile()).expect("pop 保存");

    // 余計な一時ファイル (書き込み途中の残骸) を置く。
    std::fs::write(dir.path().join(format!("{stats_name}.tmp.999")), b"junk").expect("tmp");
    std::fs::write(dir.path().join(format!("{pop_name}.tmp.999")), b"junk").expect("tmp");
    std::fs::write(dir.path().join("dnnoexps-stray.tmp"), b"junk").expect("tmp");

    // 探索順に関係なく、各自 1 個ずつだけを選ぶ。
    let stats = stats_candidates(dir.path());
    let pops = pop_candidates(dir.path());
    assert_eq!(stats, vec![stats_path.clone()], "使用回数の候補: {stats:?}");
    assert_eq!(pops, vec![pop_path.clone()], "人気順の候補: {pops:?}");
    // read_dir の順序に依存しない (並べ替えても同じ)。
    let mut rev = stats.clone();
    rev.reverse();
    assert_eq!(rev, stats);
    let mut rev = pops.clone();
    rev.reverse();
    assert_eq!(rev, pops);

    // それぞれのローダーで中身が正しく読める。
    let c = exp_stats::load_file(
        &stats_path,
        "modelA",
        3_072_000,
        sample_counts().fingerprint,
    )
    .expect("stats 読める");
    assert_eq!(c, sample_counts());
    assert_eq!(
        pop_init::load(&pop_path).expect("pop 読める"),
        sample_profile()
    );
    // 人気順のローダーは使用回数ファイルを読まない (識別子が違う)。
    assert!(pop_init::load(&stats_path).is_err());
    // 使用回数のローダーは人気順ファイルを読まない。
    assert!(exp_stats::load_file(&pop_path, "modelA", 3_072_000, 0).is_err());

    // ディレクトリには 2 形式 + 一時ファイルだけが残る。
    let names = list_names(dir.path());
    assert_eq!(
        names,
        {
            let mut v = vec![
                stats_name.clone(),
                pop_name.clone(),
                format!("{stats_name}.tmp.999"),
                format!("{pop_name}.tmp.999"),
                "dnnoexps-stray.tmp".to_string(),
            ];
            v.sort();
            v
        },
        "残ったファイル: {names:?}"
    );
}

// ---------------------------------------------------------------------------
// 原子的な上書き (半端な対象を残さない)
// ---------------------------------------------------------------------------

#[test]
fn stats_atomic_overwrite_replaces_target_and_cleans_tmp() {
    let dir = TempDir::new("stats-atomic");
    let path = dir
        .path()
        .join(exp_stats::stats_file_name("modelA", 3_072_000));

    let first = sample_counts();
    exp_stats::save_atomic(&path, &first).expect("1 回目");
    let mut second = sample_counts();
    second.cells[0] = 42;
    exp_stats::save_atomic(&path, &second).expect("2 回目");

    // 対象は 2 回目の内容で丸ごと置き換わる (半端に混ざらない)。
    let got = exp_stats::load_file(&path, "modelA", 3_072_000, second.fingerprint).expect("読める");
    assert_eq!(got, second);
    // 一時ファイルは残らない。
    let tmp_left: Vec<String> = list_names(dir.path())
        .into_iter()
        .filter(|n| n.contains(".tmp."))
        .collect();
    assert!(tmp_left.is_empty(), "一時ファイルが残った: {tmp_left:?}");

    // 一時ファイルの名前がディレクトリとして既に存在しても、対象は壊れない。
    let tmp_dir = dir.path().join(format!(
        "{}.tmp.{}",
        path.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("tmp ディレクトリ");
    let mut third = sample_counts();
    third.cells[0] = 7;
    assert!(
        exp_stats::save_atomic(&path, &third).is_err(),
        "tmp がディレクトリでも保存が成功してしまった"
    );
    // 直前の内容 (second) がそのまま読める。
    let got = exp_stats::load_file(&path, "modelA", 3_072_000, second.fingerprint).expect("無傷");
    assert_eq!(got, second, "失敗した保存で対象が壊れた");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn pop_atomic_overwrite_replaces_target_and_cleans_tmp() {
    let dir = TempDir::new("pop-atomic");
    let path = pop_init::resolve_path(None, dir.path().to_str(), "modelA", 3_072_000);

    let first = sample_profile();
    pop_init::save_atomic(&path, &first).expect("1 回目");
    let second = pop_init::Profile {
        n_layer: 3,
        n_expert: 4,
        ranks: vec![vec![0], vec![1, 2, 3], vec![]],
    };
    pop_init::save_atomic(&path, &second).expect("2 回目");
    assert_eq!(pop_init::load(&path).expect("読める"), second);
    let tmp_left: Vec<String> = list_names(dir.path())
        .into_iter()
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(tmp_left.is_empty(), "一時ファイルが残った: {tmp_left:?}");

    // 一時ファイルの名前がディレクトリとして既に存在しても、対象は壊れない。
    let tmp_dir = dir.path().join(format!(
        "{}.tmp.{}",
        path.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("tmp ディレクトリ");
    let third = pop_init::Profile {
        n_layer: 3,
        n_expert: 4,
        ranks: vec![vec![3, 2, 1, 0], vec![], vec![]],
    };
    assert!(
        pop_init::save_atomic(&path, &third).is_err(),
        "tmp がディレクトリでも保存が成功してしまった"
    );
    assert_eq!(
        pop_init::load(&path).expect("無傷"),
        second,
        "失敗した保存で対象が壊れた"
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

// ---------------------------------------------------------------------------
// 保存先の親が無い場合は panic せず Err
// ---------------------------------------------------------------------------

#[test]
fn save_into_missing_parent_is_err_not_panic() {
    let dir = TempDir::new("missing-parent");
    let missing = dir.path().join("no").join("such").join("dir");
    let p = missing.join("dnnoexps-modelA-3072000.bin");
    // 使用回数の保存は親を作らない (configure が作る前提) ので Err。
    assert!(exp_stats::save_atomic(&p, &sample_counts()).is_err());
    // 人気順の保存は親を作るので成功してよい。
    let q = missing.join("pop-dnnoexps-modelA-3072000.bin");
    let r = pop_init::save_atomic(&q, &sample_profile());
    assert!(r.is_ok(), "人気順の保存が親を作れなかった: {r:?}");
    assert!(q.exists());
}
