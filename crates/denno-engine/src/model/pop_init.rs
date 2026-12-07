//! task 3857: 起動時の人気順 VRAM 配置 (`DENNO_EXPERT_POP_INIT`)。
//!
//! # なぜ要るか
//!
//! いまの起動は VRAM の expert を**空**から始め、decode / prefill が使った順に
//! 埋める (LRU)。そのため
//!
//! - 起動直後の短いリクエストのヒット率は 0.82 前後 (lab t3841d)、
//! - cold プロンプトの直後は、VRAM がそのプロンプトの expert で埋まっているので
//!   decode のヒット率が 0.89-0.90 まで落ちる (P3817 の 0.747 は 3,826 cold 直後の値)。
//!
//! 比較対象のエンジンは起動時に 22.7 GiB の expert を VRAM に置いており、cold
//! プロンプトの直後でも decode が落ちない (task 3857 の Context)。ここでは
//! **自分の走行から採った人気順の表**を起動時に VRAM へ積む。
//!
//! # 何をするか
//!
//! 1. 起動時、`(層, expert)` の人気順 (降順) の表を読む。表は
//!    - 明示のサイドカー (`DENNO_EXPERT_POP_FILE`)、
//!    - 無ければ**同梱の表** ([`BUILTIN`]、48 層 x 512 expert のときだけ使う)、
//!    - それも形が合わなければ**何もしない** (fail closed。起動時の挙動を変えない)。
//!      `DENNO_EXPERT_POP_FALLBACK=uniform` を明示したときだけ一様に積む
//!      ([`Profile::uniform`])。一様は「積んだ割合」しか当たらないので既定 off。
//! 2. 予算 (`DENNO_EXPERT_VRAM_MB` から予備と dense 重みを引いたぶん) まで、
//!    **層を交互に**人気順で積む (層ごとの本数を揃える。1 層に偏ると層の
//!    ヒット率の最小値が壊れる)。
//! 3. decode / prefill の選択を数え (既存の [`crate::model::exp_stats`] の
//!    カウンタをそのまま使う)、リクエスト終端で**その走行の人気順**をサイドカー
//!    へ原子的に書く。次回の起動はそれを読む。
//!
//! # 同梱の表の出どころ
//!
//! [`BUILTIN`] は**このツリーの lab 実行 (t798a) が書いた expert 使用回数**から
//! 作った層ごとの上位 320 本の順位表 (48 x 512、30 KB)。t798a は既定モデルと
//! 同じ配布 (flash-next 1113) の UD-Q4_K_XL を depth8k で回したもので、router は
//! 量子化の対象ではないので選択の分布は既定モデル (UD-IQ3_XXS) と共通と見る。
//! 外部のコード・データは使っていない。表が無い / 形が違うモデルでは
//! フォールバックに落ちる (fail closed)。
//!
//! # lab 実測 (task 3857、既定モデル UD-IQ3_XXS、SCENARIO=depth8k)
//!
//! 全 COND に `DENNO_EXPERT_IQ_GPU=1 DENNO_EXPERT_VRAM_MB=22000
//! DENNO_EXPERT_GPU_MIN_HIT=0 DENNO_GPU_WEIGHT_MB=12000`。COND は
//! base0 / base / pop / base2 の 4 本 x 2 ラウンド。
//!
//! t3857b (pop を明示 on):
//!
//! | 段 | base (3 本とも同じ) | pop round 1 (同梱) | pop round 2 (サイドカー) |
//! | --- | --- | --- | --- |
//! | 起動直後 128 tok のヒット率 | 0.822 | **0.954** | **0.953** |
//! | 2 本目 128 tok | 0.990 | 0.999 | 0.999 |
//! | b 48 tok | 0.929 | 0.952 | 0.955 |
//! | c2000 cold 直後 | 0.895 | **0.918** | **0.929** |
//! | c2000 turn2 | 0.936 | 0.939 | 0.940 |
//! | c8000 cold 直後 | 0.967 | 0.967 | - |
//! | 起動直後 128 tok の decode (base_1 / base_2) | 1.32 s / 1.24 s | 1.22 s | 1.19 s |
//! | c2000 cold 直後の decode (base_1 / base_2) | 1.77 s / 1.70 s | 1.69 s | 1.60 s |
//! | c8000 cold 直後の decode | 1.32 s | 1.33 s | - |
//! | load= | 4.58 s / 3.06 s | 3.26 s | 2.46 s |
//!
//! t3857c (既定 on。base 側は `DENNO_EXPERT_POP_INIT=0`): ヒット率は b と
//! 同じ (a1 0.958/0.949、c2000 cold 直後 0.917/0.930)、c2000 cold 直後の
//! decode は 1.65 s / 1.60 s (base 1.73 s / 1.73 s)。t3857a は機械の負荷が
//! 高く (base の b が 29-46 ms/tok)、c2000 cold 直後が +8 % だった。
//! 3 本の合計 decode 時間は base 比 -7.4 % / -1.2 % / +2.2 %。
//!
//! 積んだ本数は 8,219-8,221 本 / 20.9-21.4 GiB (予算 18,110 MiB で停止)、
//! 起動スレッドの所要は 4.3-4.7 s (うち 2.2-2.3 s はリクエストに譲った)。
//! `load=` は pop が base より短い (充填が背景なので待たない)。
//!
//! # 数値の扱い
//!
//! 積む**集合**が変わるだけで、計算の順序・丸めは変えない (md5 は VRAM の
//! 常駐集合が変わるぶんだけ動き得る)。ゲート off では `enabled()` の atomic
//! load 1 回だけで、経路も値も変わらない。
//!
//! # 形式 (版 1、リトルエンディアン)
//!
//! ```text
//! 0   magic[8] = "DNNOPOP1"
//! 8   version u32 (= 1)
//! 12  n_layer u32
//! 16  n_expert u32
//! 20  層ごと: count u32, 続いて count 個の u16 (expert id、人気の降順)
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// 起動時の人気順 VRAM 配置のゲート。
pub const ENV_ON: &str = "DENNO_EXPERT_POP_INIT";
/// 人気順の表 (サイドカー) のパス。未設定なら `DENNO_EXPERT_STATS_DIR` か
/// 一時ディレクトリの下にモデルごとの名前で置く。
pub const ENV_FILE: &str = "DENNO_EXPERT_POP_FILE";
/// 走行中の選択をサイドカーへ書くか (既定 on。`0` で書かない)。
pub const ENV_SAVE: &str = "DENNO_EXPERT_POP_SAVE";
/// 表が無いときの一様のフォールバック (`uniform` / `1` で使う。既定 off)。
///
/// 一様に選んだ本を VRAM に積んでも、そのリクエストが使う割合は「積んだ割合」
/// 程度にしかならない (実測の初回ヒット率 0.82 より低い)。既定は **何もしない**
/// (fail closed)。形の合う同梱の表が無いモデルでは、起動時の挙動を変えない。
pub const ENV_FALLBACK: &str = "DENNO_EXPERT_POP_FALLBACK";

/// ファイルの識別子。
pub const MAGIC: &[u8; 8] = b"DNNOPOP1";
/// 形式の版。
pub const VERSION: u32 = 1;
/// 1 層あたりに保存する本数の上限 (これより下位は保存しない)。
pub const MAX_KEEP_PER_LAYER: usize = 320;

/// 読み込む人気順サイドカーの上限 (バイト)。
///
/// 同梱の表は 48 層 x 320 本 x 2 バイトで約 30 KiB。`decode` は長さを
/// 1 行ずつ検証するが、`fs::read` は実ファイル長ぶん先に確保するので、
/// 取り違えた巨大ファイル (モデル等) を読まないよう先に上限で弾く。
pub const MAX_PROFILE_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// 同梱の表 (48 層 x 512 expert、層ごとに上位 320 本)。
pub const BUILTIN: &[u8] = include_bytes!("../../assets/pop_flash_next_48x512_v1.bin");

/// 未設定時の既定。lab t3857b で短い decode と c2000 cold 直後の decode が
/// 速くなったので on (根拠は module doc の「lab 実測」)。
pub const DEFAULT_ON: bool = true;

/// ゲートの解釈 (純関数)。
pub fn enabled_from(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_ON)
}

/// ゲートが on か (プロセスで 1 回だけ env を読む)。
///
/// **テストでは既定 off** (env 未設定のとき)。合成モデルを組むテストが
/// 起動プランや計数のグローバル状態を触らないようにする (expert_ram と同じ)。
/// env を明示したときはテストでもその値に従う。
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if cfg!(test) && std::env::var(ENV_ON).is_err() {
            return false;
        }
        enabled_from(std::env::var(ENV_ON).ok().as_deref())
    })
}

/// サイドカーへ書くかの解釈 (純関数、既定 on)。
pub fn save_from(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, true)
}

/// 一様のフォールバックを使うかの解釈 (純関数、既定 off)。
pub fn fallback_from(v: Option<&str>) -> bool {
    match v.map(str::trim).map(|s| s.to_ascii_lowercase()) {
        Some(s) => matches!(s.as_str(), "uniform" | "1" | "on" | "true" | "yes"),
        None => false,
    }
}

/// 一様のフォールバックを使うか (プロセスで 1 回だけ env を読む)。
pub fn fallback_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| fallback_from(std::env::var(ENV_FALLBACK).ok().as_deref()))
}

/// サイドカーへ書くか (プロセスで 1 回だけ env を読む)。
pub fn save_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| save_from(std::env::var(ENV_SAVE).ok().as_deref()))
}

/// 表がどこから来たか (ログ用)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// 明示パスか、前回の走行が書いたサイドカー。
    Sidecar,
    /// 同梱の表 (外部のプロファイルが無いときの決定的な既定)。
    Builtin,
    /// 決定的な一様のフォールバック (`DENNO_EXPERT_POP_FALLBACK` を明示したときだけ)。
    Uniform,
    /// 表が無い (何もしない。fail closed)。
    None,
}

impl Source {
    /// 1 語の名前。
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Sidecar => "sidecar",
            Source::Builtin => "builtin",
            Source::Uniform => "uniform",
            Source::None => "none",
        }
    }
}

/// 層ごとの人気順 (降順)。`ranks[l][0]` が一番よく使われる。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub n_layer: u32,
    pub n_expert: u32,
    pub ranks: Vec<Vec<u16>>,
}

impl Profile {
    /// 空の表 (全層 0 本)。
    pub fn empty(n_layer: usize, n_expert: usize) -> Self {
        Self {
            n_layer: n_layer as u32,
            n_expert: n_expert as u32,
            ranks: vec![Vec::new(); n_layer],
        }
    }

    /// 形が合うか。
    pub fn matches(&self, n_layer: usize, n_expert: usize) -> bool {
        self.n_layer as usize == n_layer
            && self.n_expert as usize == n_expert
            && self.ranks.len() == n_layer
            && self
                .ranks
                .iter()
                .all(|r| r.iter().all(|&e| (e as usize) < n_expert))
    }

    /// 使用回数から作る (層ごとに回数の降順、同数は id 昇順、上位 `keep` 本)。
    ///
    /// 回数 0 の本は入れない (1 度も選ばれていない本を人気順に混ぜない)。
    pub fn from_counts(c: &crate::model::exp_stats::Counts, keep: usize) -> Self {
        let nl = c.n_layer as usize;
        let ne = c.n_expert as usize;
        let mut p = Profile::empty(nl, ne);
        if ne == 0 || c.cells.len() < nl * ne {
            return p;
        }
        let keep = keep.min(ne);
        for l in 0..nl {
            let row = &c.cells[l * ne..(l + 1) * ne];
            let mut order: Vec<u16> = (0..ne)
                .filter(|&e| row[e] > 0 && e <= u16::MAX as usize)
                .map(|e| e as u16)
                .collect();
            order.sort_unstable_by(|&a, &b| {
                row[b as usize]
                    .cmp(&row[a as usize])
                    .then(a.cmp(&b))
            });
            order.truncate(keep);
            p.ranks[l] = order;
        }
        p
    }

    /// 決定的な一様の表 (データが無いときの最後の砦)。
    ///
    /// 各層で `(i * 129) % n_expert` の順 (129 は 2 の冪と互いに素なので
    /// 全 expert の置換になる)。層ごとに同じ順なので、層を交互に積むと
    /// 層あたりの本数が揃う。乱数も時刻も使わない。
    pub fn uniform(n_layer: usize, n_expert: usize) -> Self {
        let mut p = Profile::empty(n_layer, n_expert);
        if n_expert == 0 {
            return p;
        }
        let stride = if n_expert % 2 == 1 { 129 % n_expert } else { 129 };
        let stride = if stride == 0 { 1 } else { stride };
        let order: Vec<u16> = (0..n_expert)
            .map(|i| ((i * stride) % n_expert) as u16)
            .collect();
        for r in p.ranks.iter_mut() {
            *r = order.clone();
        }
        p
    }

    /// 積む順 (人気の**昇順** = 最後に積むものが一番熱い)。
    ///
    /// 層を交互に並べる (`rank 0` の全層 → `rank 1` の全層 → ...)。こうすると
    /// 予算が途中で尽きても、どの層も同じ本数だけ載る。既存の起動プラン
    /// ([`crate::model::exp_stats::preload_order`]) と同じ「昇順で返す」約束。
    pub fn plan_ascending(&self) -> Vec<(u16, u16)> {
        let nl = self.ranks.len();
        let maxk = self.ranks.iter().map(|r| r.len()).max().unwrap_or(0);
        let mut v = Vec::with_capacity(nl * maxk);
        for k in 0..maxk {
            for (l, row) in self.ranks.iter().enumerate() {
                if let Some(&e) = row.get(k) {
                    v.push((l as u16, e));
                }
            }
        }
        v.reverse();
        v
    }

    /// 人気の順位 (0 = 一番熱い)。表に無ければ `None`。
    pub fn rank_of(&self, layer: usize, expert: usize) -> Option<usize> {
        self.ranks
            .get(layer)?
            .iter()
            .position(|&e| e as usize == expert)
    }

    /// 本数 (全層の合計)。
    pub fn len(&self) -> usize {
        self.ranks.iter().map(|r| r.len()).sum()
    }

    /// 1 本も無いか。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---------------------------------------------------------------------------
// ファイル (純関数の encode / decode と、原子的な書き込み)
// ---------------------------------------------------------------------------

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn take_u32(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn take_u16(b: &[u8], at: usize) -> Option<u16> {
    let s = b.get(at..at + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

/// 表をバイト列にする。
pub fn encode(p: &Profile) -> Vec<u8> {
    let n = p.ranks.iter().map(|r| r.len()).sum::<usize>();
    let mut out = Vec::with_capacity(20 + p.ranks.len() * 4 + n * 2);
    out.extend_from_slice(MAGIC);
    put_u32(&mut out, VERSION);
    put_u32(&mut out, p.n_layer);
    put_u32(&mut out, p.n_expert);
    for row in &p.ranks {
        put_u32(&mut out, row.len() as u32);
        for &e in row {
            out.extend_from_slice(&e.to_le_bytes());
        }
    }
    out
}

/// バイト列を読む。形式・版・長さ・範囲のどれかが違えば 1 行の理由を返す。
pub fn decode(b: &[u8]) -> Result<Profile, String> {
    if b.len() < 20 {
        return Err(format!("短すぎる ({} バイト < ヘッダ 20)", b.len()));
    }
    if &b[..8] != MAGIC {
        return Err("識別子が違う (人気順の表ではない)".to_string());
    }
    let version = take_u32(b, 8).ok_or("版が読めない")?;
    if version != VERSION {
        return Err(format!("版が違う ({version} != {VERSION})"));
    }
    let n_layer = take_u32(b, 12).ok_or("n_layer が読めない")? as usize;
    let n_expert = take_u32(b, 16).ok_or("n_expert が読めない")? as usize;
    if n_layer == 0 || n_layer > u16::MAX as usize {
        return Err(format!("層数が範囲外 ({n_layer})"));
    }
    if n_expert == 0 || n_expert > u16::MAX as usize {
        return Err(format!("expert 数が範囲外 ({n_expert})"));
    }
    let mut ranks = Vec::with_capacity(n_layer);
    let mut at = 20usize;
    for l in 0..n_layer {
        let count = take_u32(b, at).ok_or_else(|| format!("層 {l} の本数が読めない"))? as usize;
        at += 4;
        if count > n_expert {
            return Err(format!("層 {l} の本数 {count} が expert 数 {n_expert} を超える"));
        }
        let mut row = Vec::with_capacity(count);
        for i in 0..count {
            let e = take_u16(b, at).ok_or_else(|| format!("層 {l} の {i} 本目が読めない"))?;
            if e as usize >= n_expert {
                return Err(format!("層 {l} の expert id {e} が範囲外"));
            }
            row.push(e);
            at += 2;
        }
        ranks.push(row);
    }
    if at != b.len() {
        return Err(format!("長さが違う ({} バイト、読んだ {at})", b.len()));
    }
    Ok(Profile {
        n_layer: n_layer as u32,
        n_expert: n_expert as u32,
        ranks,
    })
}

/// ファイルを読む。
pub fn load(path: &Path) -> Result<Profile, String> {
    let b = crate::model::exp_stats::read_regular_bounded(path, MAX_PROFILE_FILE_BYTES)?;
    decode(&b)
}

/// 原子的に書く (`一時ファイル → rename`)。親が無ければ作る。
///
/// task 3909: 使用回数側 ([`crate::model::exp_stats::save_atomic`]) と同じ
/// 「プロセス固有の一時名 + sync + 失敗時の後始末」に揃える。固定名
/// (`path.tmp`) だと 2 プロセスが同じ保存先へ書いたとき一時ファイルを取り合い、
/// 片方の rename が他方の書きかけを公開してしまう。失敗時に一時ファイルを
/// 残さないので、同じディレクトリに余計な `.tmp` も溜まらない。
pub fn save_atomic(path: &Path, p: &Profile) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let bytes = encode(p);
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(format!(".tmp.{}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    let write = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        // 電源断で「長さ 0 のファイル」を残さない (rename 前後の保険)。
        f.sync_all()
    })();
    if let Err(e) = write {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

// ---------------------------------------------------------------------------
// 置き場所 (モデルごと)
// ---------------------------------------------------------------------------

static PATH: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

fn path_slot() -> &'static Mutex<Option<PathBuf>> {
    PATH.get_or_init(|| Mutex::new(None))
}

/// サイドカーのパスを決める (純関数)。
///
/// 1. `DENNO_EXPERT_POP_FILE` (明示パス) があればそれ。
/// 2. `DENNO_EXPERT_STATS_DIR` があればその下。
/// 3. どちらも無ければ一時ディレクトリの `denno-pop` の下。
///
/// ファイル名は [`crate::model::exp_stats::stats_file_name`] と同じ規則
/// (モデル名 + expert 合計バイト) に `pop-` を付けたもの。モデルを切り替えても
/// 混ざらない。
pub fn resolve_path(file: Option<&str>, dir: Option<&str>, model_dir: &str, expert_bytes: u64) -> PathBuf {
    if let Some(p) = file.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(p);
    }
    let name = format!(
        "pop-{}",
        crate::model::exp_stats::stats_file_name(model_dir, expert_bytes)
    );
    let base = match dir.map(str::trim).filter(|s| !s.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => std::env::temp_dir().join("denno-pop"),
    };
    base.join(name)
}

/// このプロセスのサイドカーのパス (起動時に 1 回決める)。
pub fn set_model_path(model_dir: &str, expert_bytes: u64) -> PathBuf {
    let p = resolve_path(
        std::env::var(ENV_FILE).ok().as_deref(),
        std::env::var(crate::model::exp_stats::STATS_DIR_ENV)
            .ok()
            .as_deref(),
        model_dir,
        expert_bytes,
    );
    *path_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(p.clone());
    p
}

/// 決まっているサイドカーのパス。
pub fn model_path() -> Option<PathBuf> {
    path_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

// ---------------------------------------------------------------------------
// 起動時の表の決定
// ---------------------------------------------------------------------------

/// 起動時に使う表を決める。
///
/// サイドカー (前回の走行が書いたもの) → 同梱の表 → (明示があれば) 一様 →
/// 何もしない、の順。形が合わない表は捨てる (fail closed)。`note` に捨てた
/// 理由を積む。`Source::None` は「積む本が無い」= 起動時の挙動を変えない。
pub fn startup_profile(
    path: Option<&Path>,
    n_layer: usize,
    n_expert: usize,
    note: &mut Vec<String>,
) -> (Profile, Source) {
    if let Some(p) = path {
        match load(p) {
            Ok(prof) if prof.matches(n_layer, n_expert) => return (prof, Source::Sidecar),
            Ok(_) => note.push(format!(
                "サイドカー {} の形が違う ({}x{})",
                p.display(),
                n_layer,
                n_expert
            )),
            Err(e) => note.push(e),
        }
    }
    match decode(BUILTIN) {
        Ok(prof) if prof.matches(n_layer, n_expert) => return (prof, Source::Builtin),
        Ok(_) => note.push(format!("同梱の表の形が違う (このモデルは {n_layer}x{n_expert})")),
        Err(e) => note.push(format!("同梱の表が読めない: {e}")),
    }
    if fallback_enabled() {
        (Profile::uniform(n_layer, n_expert), Source::Uniform)
    } else {
        (Profile::empty(n_layer, n_expert), Source::None)
    }
}

// ---------------------------------------------------------------------------
// 走行中の選択をサイドカーへ書く
// ---------------------------------------------------------------------------

/// 書いたかどうか (2 回目以降の空書きを避けるため、内容のハッシュを覚える)。
static LAST_HASH: OnceLock<Mutex<u64>> = OnceLock::new();
static WROTE: AtomicBool = AtomicBool::new(false);

fn last_hash() -> &'static Mutex<u64> {
    LAST_HASH.get_or_init(|| Mutex::new(0))
}

/// いまの回数から表を作り、サイドカーへ書く (decode の外で呼ぶ)。
///
/// 新しい回数が無い (dirty でない) とき、表が前回と 1 バイトも同じときは
/// 書かない。戻り値は 1 行のログ。
pub fn maybe_save() -> Option<String> {
    if !enabled() || !save_enabled() {
        return None;
    }
    let path = model_path()?;
    if !crate::model::exp_stats::dirty() {
        return None;
    }
    let counts = crate::model::exp_stats::current_counts()?;
    let prof = Profile::from_counts(&counts, MAX_KEEP_PER_LAYER);
    if prof.is_empty() {
        return None;
    }
    let bytes = encode(&prof);
    let mut h: u64 = crate::model::exp_stats::FNV_OFFSET;
    for &b in &bytes {
        h ^= b as u64;
        h = h.wrapping_mul(crate::model::exp_stats::FNV_PRIME);
    }
    {
        let mut last = last_hash().lock().unwrap_or_else(|e| e.into_inner());
        if WROTE.load(Ordering::Relaxed) && *last == h {
            return None;
        }
        *last = h;
    }
    match save_atomic(&path, &prof) {
        Ok(()) => {
            WROTE.store(true, Ordering::Relaxed);
            Some(format!(
                "[exp-pop] saved {} layers={} experts={} bytes={}",
                path.display(),
                prof.n_layer,
                prof.len(),
                bytes.len()
            ))
        }
        Err(e) => Some(format!("[exp-pop] save failed {}: {e}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exp_stats::Counts;

    fn counts(cells: Vec<u32>, nl: u32, ne: u32) -> Counts {
        Counts {
            dir: "m".to_string(),
            expert_bytes: 1,
            fingerprint: 0,
            n_layer: nl,
            n_expert: ne,
            cells,
        }
    }

    #[test]
    fn gate_defaults_on_and_explicit_values_parse() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some("on")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("off")));
        assert!(save_from(None));
        assert!(!save_from(Some("0")));
        assert!(!fallback_from(None));
        assert!(!fallback_from(Some("0")));
        assert!(fallback_from(Some("uniform")));
        assert!(fallback_from(Some("1")));
    }

    #[test]
    fn from_counts_ranks_by_count_desc_then_id() {
        // 2 層 x 4 expert。層 0: e2=9, e0=9, e3=1, e1=0
        let c = counts(vec![9, 0, 9, 1, 0, 5, 0, 0], 2, 4);
        let p = Profile::from_counts(&c, 8);
        assert_eq!(p.ranks[0], vec![0, 2, 3]);
        assert_eq!(p.ranks[1], vec![1]);
        assert_eq!(p.rank_of(0, 2), Some(1));
        assert_eq!(p.rank_of(0, 1), None);
    }

    #[test]
    fn from_counts_honours_keep() {
        let c = counts(vec![1, 2, 3, 4], 1, 4);
        let p = Profile::from_counts(&c, 2);
        assert_eq!(p.ranks[0], vec![3, 2]);
    }

    #[test]
    fn encode_decode_roundtrip() {
        let p = Profile {
            n_layer: 2,
            n_expert: 4,
            ranks: vec![vec![3, 1], vec![]],
        };
        let b = encode(&p);
        assert_eq!(b.len(), 20 + 4 + 4 + 4);
        assert_eq!(decode(&b).unwrap(), p);
    }

    #[test]
    fn decode_rejects_bad_input() {
        let p = Profile {
            n_layer: 1,
            n_expert: 4,
            ranks: vec![vec![0, 1]],
        };
        let b = encode(&p);
        assert!(decode(b"short").is_err());
        let mut wrong_magic = b.clone();
        wrong_magic[0] = b'X';
        assert!(decode(&wrong_magic).is_err());
        let mut wrong_version = b.clone();
        wrong_version[8] = 9;
        assert!(decode(&wrong_version).is_err());
        // 長さ 1 バイト余分
        let mut long = b.clone();
        long.push(0);
        assert!(decode(&long).is_err());
        // expert id が範囲外
        let bad = Profile {
            n_layer: 1,
            n_expert: 2,
            ranks: vec![vec![7]],
        };
        assert!(decode(&encode(&bad)).is_err());
        // 本数が expert 数を超える
        let mut many = encode(&p);
        many[20] = 9;
        assert!(decode(&many).is_err());
    }

    #[test]
    fn builtin_profile_parses_and_matches_the_default_model() {
        let p = decode(BUILTIN).expect("同梱の表が読めない");
        assert!(p.matches(48, 512));
        assert!(p.ranks.iter().all(|r| !r.is_empty()));
        assert!(p.len() <= 48 * MAX_KEEP_PER_LAYER);
        // 層ごとに重複が無い
        for row in &p.ranks {
            let mut s = row.clone();
            s.sort_unstable();
            s.dedup();
            assert_eq!(s.len(), row.len());
        }
    }

    #[test]
    fn startup_profile_prefers_sidecar_then_builtin_then_uniform() {
        let dir = std::env::temp_dir().join(format!("popinit-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pop.bin");

        // サイドカー無し → 同梱
        let mut note = Vec::new();
        let (p, src) = startup_profile(Some(&path), 48, 512, &mut note);
        assert_eq!(src, Source::Builtin);
        assert!(!note.is_empty()); // 「読めない」理由が残る

        // 形の合うサイドカー → サイドカー
        let side = Profile {
            n_layer: 48,
            n_expert: 512,
            ranks: vec![vec![7, 3]; 48],
        };
        save_atomic(&path, &side).unwrap();
        let mut note = Vec::new();
        let (p2, src2) = startup_profile(Some(&path), 48, 512, &mut note);
        assert_eq!(src2, Source::Sidecar);
        assert_eq!(p2, side);

        // 形の違うモデル → 何もしない (fail closed)
        let mut note = Vec::new();
        let (p3, src3) = startup_profile(Some(&path), 4, 8, &mut note);
        assert_eq!(src3, Source::None);
        assert!(p3.matches(4, 8));
        assert!(p3.is_empty());
        assert!(note.iter().any(|s| s.contains("形が違う")));

        let _ = std::fs::remove_dir_all(&dir);
        let _ = p;
    }

    #[test]
    fn uniform_is_deterministic_permutation() {
        let a = Profile::uniform(3, 8);
        let b = Profile::uniform(3, 8);
        assert_eq!(a, b);
        let mut s = a.ranks[0].clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 8, "全 expert の置換でない: {:?}", a.ranks[0]);
        assert_eq!(a.ranks[0], a.ranks[2]);
        // 奇数個でも置換
        let u = Profile::uniform(1, 7);
        let mut s = u.ranks[0].clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 7);
    }

    #[test]
    fn plan_ascending_interleaves_layers_and_ends_with_the_hottest() {
        let p = Profile {
            n_layer: 3,
            n_expert: 4,
            ranks: vec![vec![1, 0], vec![2], vec![3, 2, 1]],
        };
        let plan = p.plan_ascending();
        // 昇順 = 熱い側が末尾
        assert_eq!(plan.last(), Some(&(0u16, 1u16)));
        // 3 層すべてが末尾 3 本に入る (層を交互に積む)
        let tail: Vec<u16> = plan[plan.len() - 3..].iter().map(|&(l, _)| l).collect();
        let mut t = tail.clone();
        t.sort_unstable();
        assert_eq!(t, vec![0, 1, 2]);
        // 本数は全層の合計、重複なし
        assert_eq!(plan.len(), 6);
        let mut s = plan.clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 6);
    }

    #[test]
    fn plan_ascending_keeps_layers_balanced_when_budget_cuts() {
        // 2 層 x 3 本。予算で末尾 4 本だけ積むと、各層 2 本ずつになる。
        let p = Profile {
            n_layer: 2,
            n_expert: 3,
            ranks: vec![vec![0, 1, 2], vec![0, 1, 2]],
        };
        let plan = p.plan_ascending();
        let take = &plan[plan.len() - 4..];
        let mut per = [0usize; 2];
        for &(l, _) in take {
            per[l as usize] += 1;
        }
        assert_eq!(per, [2, 2]);
    }

    #[test]
    fn resolve_path_uses_explicit_then_stats_dir_then_temp() {
        let a = resolve_path(Some("/x/pop.bin"), Some("/d"), "m", 7);
        assert_eq!(a, PathBuf::from("/x/pop.bin"));
        let b = resolve_path(None, Some("/d"), "m", 7);
        assert_eq!(b, PathBuf::from("/d").join("pop-dnnoexps-m-7.bin"));
        let c = resolve_path(None, None, "m", 7);
        assert!(c.starts_with(std::env::temp_dir().join("denno-pop")));
        assert!(c.file_name().unwrap().to_string_lossy().starts_with("pop-"));
    }
}
