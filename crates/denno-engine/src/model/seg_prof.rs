//! task 278: 層一括 expert 経路の区間計測 (`DENNO_SEG_PROF=1`、**既定 off**)。
//!
//! # 何のために
//!
//! lab t268b の `[q4ledger]` は K 型 (UD-Q4_K_XL) の decode で 1 トークンあたり
//! `launches=143 syncs=96 h2d=235.7MB/554回 d2h=7.3MB/143回`、`loop` 行の
//! `sync=23.2ms` を出した。だが**どの区間が何 ms か**は行の粒度が粗く読めない
//! (host の `cpu` 列にミスの読みと表の構築が混ざる)。ここでは 1 層を
//! ・VRAM 参照 / 表の構築 / prologue の H2D / 起動 / 待ち / D2H / ミスの CPU 計算
//! に分け、カーネルの GPU 時間は**イベントで**測って 1 行にまとめる。
//!
//! # 使い方
//!
//! `DENNO_SEG_PROF=1` で serve を起動し、リクエストを 1 本流す。トークンの
//! 先頭 (層 0 の入口) で前のトークンぶんを 1 行出して 0 に戻す。
//!
//! ```text
//! [seg-prof] tok=128 layers=48 host_us/layer: lookup=.. table=.. h2d=../..calls ...
//!            gpu_us/layer: gate=.. up=.. silu=.. down=.. sum=.. | gbs: gate=.. up=.. down=..
//! ```
//!
//! 数値経路には触れない (カウンタは `AtomicU64`、off のときは `stamp()` が
//! `None` を返すだけで分岐 1 回)。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// 計測を有効にする env。
pub const ENV: &str = "DENNO_SEG_PROF";

/// ホスト区間: VRAM の LRU 参照 ([`crate::model::expert_vram::lookup_many`])。
pub const PH_LOOKUP: usize = 0;
/// ホスト区間: segment 表 / ポインタ表 / prologue バッファの構築。
pub const PH_TABLE: usize = 1;
/// ホスト区間: prologue の H2D (1 回)。
pub const PH_H2D: usize = 2;
/// ホスト区間: カーネルの発行。
pub const PH_LAUNCH: usize = 3;
/// ホスト区間: 待ち (イベント同期 / 文脈同期)。
pub const PH_SYNC: usize = 4;
/// ホスト区間: 結果の D2H。
pub const PH_D2H: usize = 5;
/// ホスト区間: `silu(g) * u` (旧経路はホストで回す)。
pub const PH_SILU: usize = 6;
/// ホスト区間: 重み付きの足し込み。
pub const PH_SUM: usize = 7;
/// ホスト区間: ミス expert の CPU 計算。
pub const PH_MISS: usize = 8;
/// ホスト区間: 作業域の確保。
pub const PH_ALLOC: usize = 9;
/// ホスト区間: VRAM への積み込み (旧経路の `acquire`)。
pub const PH_ACQUIRE: usize = 10;
/// ホスト区間: VRAM LRU のロック取得待ち (task 3867)。`lookup` の内側。
pub const PH_LKWAIT: usize = 11;
/// ホスト区間: ロックを取ったあとの参照ループ (task 3867)。`lookup` の内側。
pub const PH_LKLOOP: usize = 12;
/// ホスト区間の数。
pub const NPH: usize = 13;

/// [`NPH`] 本の名前 (レポート用)。
pub const PH_NAMES: [&str; NPH] = [
    "lookup", "table", "h2d", "launch", "sync", "d2h", "silu", "sum", "miss", "alloc", "acquire",
    "lk_wait", "lk_loop",
];

/// GPU 区間: gate の GEMV。
pub const GP_GATE: usize = 0;
/// GPU 区間: up の GEMV。
pub const GP_UP: usize = 1;
/// GPU 区間: `silu(g) * u` のカーネル。
pub const GP_SILU: usize = 2;
/// GPU 区間: down の GEMV。
pub const GP_DOWN: usize = 3;
/// GPU 区間: 重み付き和のカーネル。
pub const GP_SUM: usize = 4;
/// GPU 区間の数。
pub const NGPU: usize = 5;

/// [`NGPU`] 本の名前。
pub const GP_NAMES: [&str; NGPU] = ["gate", "up", "silu", "down", "sum"];

static PH_NS: [AtomicU64; NPH] = [const { AtomicU64::new(0) }; NPH];
static PH_CALLS: [AtomicU64; NPH] = [const { AtomicU64::new(0) }; NPH];
static GP_NS: [AtomicU64; NGPU] = [const { AtomicU64::new(0) }; NGPU];
static GP_BYTES: [AtomicU64; NGPU] = [const { AtomicU64::new(0) }; NGPU];
/// task 3867: 犠牲者選び (`VramLru::victim`) の累積時間と回数。全件走査が
/// ロックを持ったまま走る時間を、層あたりでなく**絶対値**で読むためのもの。
static VICTIM_NS: AtomicU64 = AtomicU64::new(0);
static VICTIM_CALLS: AtomicU64 = AtomicU64::new(0);
static LAYERS: AtomicU64 = AtomicU64::new(0);
static TOKENS: AtomicU64 = AtomicU64::new(0);
static ON: AtomicBool = AtomicBool::new(false);
static ENV_READ: AtomicBool = AtomicBool::new(false);

/// テスト用の強制 (env はプロセスで 1 回しか読めない)。
pub fn set_for_test(v: bool) {
    ON.store(v, Ordering::Relaxed);
    ENV_READ.store(true, Ordering::Relaxed);
}

/// 計測が要るか (初回だけ env を読む)。
pub fn enabled() -> bool {
    if !ENV_READ.load(Ordering::Relaxed) {
        let on = matches!(
            std::env::var(ENV).ok().as_deref().map(str::trim),
            Some("1") | Some("on") | Some("true")
        );
        ON.store(on, Ordering::Relaxed);
        ENV_READ.store(true, Ordering::Relaxed);
    }
    ON.load(Ordering::Relaxed)
}

/// 計測が要るときだけ `Instant` を取る。
#[inline]
pub fn stamp() -> Option<Instant> {
    if enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

/// ホスト区間 1 回ぶんを積む (`t` は区間の入口)。
#[inline]
pub fn add(ph: usize, t: Option<Instant>) {
    let Some(t) = t else { return };
    let ns = t.elapsed().as_nanos() as u64;
    PH_NS[ph.min(NPH - 1)].fetch_add(ns, Ordering::Relaxed);
    PH_CALLS[ph.min(NPH - 1)].fetch_add(1, Ordering::Relaxed);
}

/// 区間の入口を取らずに ns を直接積む (cuda 側で測った値を渡す)。
#[inline]
pub fn add_ns(ph: usize, ns: u64) {
    if !enabled() {
        return;
    }
    PH_NS[ph.min(NPH - 1)].fetch_add(ns, Ordering::Relaxed);
    PH_CALLS[ph.min(NPH - 1)].fetch_add(1, Ordering::Relaxed);
}

/// 呼び出し回数だけ積む (0 ns の区間)。
#[inline]
pub fn bump(ph: usize) {
    if !enabled() {
        return;
    }
    PH_CALLS[ph.min(NPH - 1)].fetch_add(1, Ordering::Relaxed);
}

/// GPU 区間 (ns) と読んだバイト数を積む。
#[inline]
pub fn add_gpu(g: usize, ns: u64, bytes: usize) {
    if !enabled() {
        return;
    }
    let g = g.min(NGPU - 1);
    GP_NS[g].fetch_add(ns, Ordering::Relaxed);
    GP_BYTES[g].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// task 3867: 犠牲者選び 1 回ぶんの時間 (ns) を積む。
#[inline]
pub fn note_victim_scan(ns: u64) {
    if !enabled() {
        return;
    }
    VICTIM_NS.fetch_add(ns, Ordering::Relaxed);
    VICTIM_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// 1 層ぶんを数える。
#[inline]
pub fn note_layer() {
    if !enabled() {
        return;
    }
    LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// 積算を 0 に戻す。
pub fn reset() {
    for c in &PH_NS {
        c.store(0, Ordering::Relaxed);
    }
    for c in &PH_CALLS {
        c.store(0, Ordering::Relaxed);
    }
    for c in &GP_NS {
        c.store(0, Ordering::Relaxed);
    }
    for c in &GP_BYTES {
        c.store(0, Ordering::Relaxed);
    }
    VICTIM_NS.store(0, Ordering::Relaxed);
    VICTIM_CALLS.store(0, Ordering::Relaxed);
    LAYERS.store(0, Ordering::Relaxed);
}

/// 積算の読み ([`NPH`], [`NGPU`] の生値)。
#[derive(Clone, Copy, Default, Debug)]
pub struct Snap {
    pub ph_ns: [u64; NPH],
    pub ph_calls: [u64; NPH],
    pub gp_ns: [u64; NGPU],
    pub gp_bytes: [u64; NGPU],
    pub layers: u64,
    /// task 3867: 犠牲者選びの累積時間 (ns) と回数。
    pub victim_ns: u64,
    pub victim_calls: u64,
}

/// いまの積算を読む (テストと [`flush`] 用)。
pub fn snap() -> Snap {
    let mut s = Snap::default();
    for i in 0..NPH {
        s.ph_ns[i] = PH_NS[i].load(Ordering::Relaxed);
        s.ph_calls[i] = PH_CALLS[i].load(Ordering::Relaxed);
    }
    for i in 0..NGPU {
        s.gp_ns[i] = GP_NS[i].load(Ordering::Relaxed);
        s.gp_bytes[i] = GP_BYTES[i].load(Ordering::Relaxed);
    }
    s.layers = LAYERS.load(Ordering::Relaxed);
    s.victim_ns = VICTIM_NS.load(Ordering::Relaxed);
    s.victim_calls = VICTIM_CALLS.load(Ordering::Relaxed);
    s
}

/// [`Snap`] を 1 行にする (**純関数**。テストが突き合わせる)。
///
/// `tok` は区間の対象トークン数 (通常は積んだ層数 / 層数)。
pub fn format_line(s: &Snap, tok: u64) -> String {
    let tok = tok.max(1);
    let ly = s.layers.max(1);
    let us = |ns: u64| ns as f64 / 1e3 / ly as f64; // 1 層あたり
    let mut host = String::new();
    for i in 0..NPH {
        if s.ph_calls[i] == 0 {
            continue;
        }
        if host.is_empty() {
            host.push_str("host_us/layer:");
        }
        host.push_str(&format!(
            " {}={:.1}/{}",
            PH_NAMES[i],
            us(s.ph_ns[i]),
            s.ph_calls[i] / ly.max(1)
        ));
    }
    let mut gpu = String::new();
    for i in 0..NGPU {
        if s.gp_ns[i] == 0 && s.gp_bytes[i] == 0 {
            continue;
        }
        if gpu.is_empty() {
            gpu.push_str("gpu_us/layer:");
        }
        gpu.push_str(&format!(" {}={:.1}", GP_NAMES[i], us(s.gp_ns[i])));
    }
    let mut gbs = String::new();
    for i in 0..NGPU {
        if s.gp_bytes[i] == 0 {
            continue;
        }
        // 1 層あたりのバイト数を、その層あたりの GPU 時間で割る。
        let ns = s.gp_ns[i] as f64;
        let bytes = s.gp_bytes[i] as f64;
        let g = if ns > 0.0 {
            bytes / (ns / 1e9) / 1e9
        } else {
            0.0
        };
        if gbs.is_empty() {
            gbs.push_str("gbs:");
        }
        gbs.push_str(&format!(" {}={g:.1}", GP_NAMES[i]));
    }
    // task 3867: 犠牲者選びは層に比例しない (追い出しのたび) ので絶対値で出す。
    let vic = if s.victim_calls > 0 {
        format!(
            " | lru_victim={:.1}ms/{}",
            s.victim_ns as f64 / 1e6,
            s.victim_calls
        )
    } else {
        String::new()
    };
    format!(
        "[seg-prof] tok={tok} layers={} {host} | {gpu} | {gbs}{vic}",
        s.layers
    )
}

/// 溜まった積算を 1 行で出して 0 に戻す (何も積んでいなければ `None`)。
pub fn flush() -> Option<String> {
    if !enabled() {
        return None;
    }
    let s = snap();
    if s.layers == 0 {
        return None;
    }
    reset();
    let tok = TOKENS.fetch_add(1, Ordering::Relaxed) + 1;
    Some(format_line(&s, tok))
}

// ---------------------------------------------------------------------------
// task 498: seg 層の和 (e*4 B) の D2H を小さな pinned バウンス経由にする
// ---------------------------------------------------------------------------
//
// 動機 (lab t498b の `[seg-prof]`、UD-Q4_K_XL、decode 定常):
// `d2h=13.3-14.8 us/層` が 1 層 1 本 (= e*4 = 10 KB) の **pageable な同期 D2H** で、
// 48 層/token で 0.64-0.71 ms/token = decode 13.4 ms の 5%。pageable の D2H は
// driver が内部ステージングを取ってから写すため 0.7 GB/s しか出ない。
// 転送の実体は cuda 側 (`cuda::seg_pin_copy_d2h`) に置き、**ゲートとカウンタはここ**
// に置く (CUDA 無しのビルドでも起動ログとリクエスト終端の行が出せる)。

/// ゲート env。**既定 off** (明示的な真値だけ on)。
pub const SEG_PIN_ENV: &str = "DENNO_SEG_SUM_PIN";

/// [`SEG_PIN_ENV`] の解釈 (純関数)。
pub fn seg_sum_pin_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("on") | Some("true") | Some("yes")
    )
}

/// seg 和の D2H を pinned バウンス経由にするか (プロセスで 1 回だけ env を読む)。
pub fn seg_sum_pin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| seg_sum_pin_from_value(std::env::var(SEG_PIN_ENV).ok().as_deref()))
}

/// 発火した回数 (pinned 経由で写せた) と、従来の pageable へ落ちた回数。
static SEG_PIN_CALLS: AtomicU64 = AtomicU64::new(0);
static SEG_PIN_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// 発火を 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_pin_call() {
    SEG_PIN_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// 従来経路へ落ちたことを 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_pin_fallback() {
    SEG_PIN_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// (発火, 落ちた) の回数。
pub fn seg_pin_counts() -> (u64, u64) {
    (
        SEG_PIN_CALLS.load(Ordering::Relaxed),
        SEG_PIN_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// テスト用: 積算を 0 に戻す。
#[cfg(test)]
pub fn seg_pin_reset() {
    SEG_PIN_CALLS.store(0, Ordering::Relaxed);
    SEG_PIN_FALLBACKS.store(0, Ordering::Relaxed);
}

/// 起動ログ用: ゲートの状態 (COND の env が届いたかを確かめる)。
pub fn seg_sum_pin_boot_line() -> String {
    format!(
        "[flash] seg sum pin: {} ({SEG_PIN_ENV})",
        if seg_sum_pin_on() { "on" } else { "off" }
    )
}

/// リクエスト終端の診断行 (ゲート on のときだけ)。`calls` が 0 なら**分岐が
/// 発火していない**ので、そのときは採否の判断をしない (fail closed の証拠)。
pub fn seg_sum_pin_report() -> Option<String> {
    if !seg_sum_pin_on() {
        return None;
    }
    let (calls, fallbacks) = seg_pin_counts();
    Some(format!(
        "[seg-pin] calls={calls} fallbacks={fallbacks} ({SEG_PIN_ENV})"
    ))
}

// ---------------------------------------------------------------------------
// task 502: seg 層の和 (e*4 B) の D2H を**非同期**にして CPU ミスの裏で流す
// ---------------------------------------------------------------------------
//
// 動機 (lab t498b/t498c):
// - `[seg-prof] d2h` は 12-17 us/層 (10 KB) で 48 層 = 0.6-0.7 ms/token (decode の 5%)。
// - task 498 が**同期**の pinned 版 (`DENNO_SEG_SUM_PIN`) を試したが 1 us も縮まなかった。
//   同期の `cuMemcpyDtoH` は「この文脈の仕事を待つ」ので、ミスの CPU 計算の後ろに
//   直列で挟まるうえ、待ちの中身がこの層のカーネルより広い。
// - ここでは**和カーネルの直後**に `cuMemcpyDtoHAsync` を pinned へ出し、
//   ミスの CPU 計算 (1 層 ~100 us) の裏で流す。待ちは「コピーの後に打ったイベント 1 本」
//   だけなので、コピーはミス計算に完全に隠れる。
//
// 数値は同じバイト列 (和カーネルの出力をそのまま写す)。失敗したら false を返し、
// 呼び出し側は従来の同期経路へ丸ごと落ちる (fail closed)。

/// 非同期 D2H のゲート env。**既定 off**。
pub const SEG_ASYNC_ENV: &str = "DENNO_SEG_SUM_ASYNC";

/// [`SEG_ASYNC_ENV`] の解釈 (純関数)。
pub fn seg_sum_async_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("on") | Some("true") | Some("yes")
    )
}

/// seg 和の D2H を非同期にするか (プロセスで 1 回だけ env を読む)。
pub fn seg_sum_async_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| seg_sum_async_from_value(std::env::var(SEG_ASYNC_ENV).ok().as_deref()))
}

/// 非同期コピーを出せた回数 / 落ちた回数。
static SEG_ASYNC_CALLS: AtomicU64 = AtomicU64::new(0);
static SEG_ASYNC_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// 発火を 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_async_call() {
    SEG_ASYNC_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// 従来経路へ落ちたことを 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_async_fallback() {
    SEG_ASYNC_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// (発火, 落ちた) の回数。
pub fn seg_async_counts() -> (u64, u64) {
    (
        SEG_ASYNC_CALLS.load(Ordering::Relaxed),
        SEG_ASYNC_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// テスト用: 積算を 0 に戻す。
#[cfg(test)]
pub fn seg_async_reset() {
    SEG_ASYNC_CALLS.store(0, Ordering::Relaxed);
    SEG_ASYNC_FALLBACKS.store(0, Ordering::Relaxed);
}

/// 起動ログ用: ゲートの状態。
pub fn seg_sum_async_boot_line() -> String {
    format!(
        "[flash] seg sum async: {} ({SEG_ASYNC_ENV})",
        if seg_sum_async_on() { "on" } else { "off" }
    )
}

/// リクエスト終端の診断行 (ゲート on のときだけ)。`calls` が 0 なら分岐が
/// 発火していないので採否に使わない。
pub fn seg_sum_async_report() -> Option<String> {
    if !seg_sum_async_on() {
        return None;
    }
    let (calls, fallbacks) = seg_async_counts();
    Some(format!(
        "[seg-async] calls={calls} fallbacks={fallbacks} ({SEG_ASYNC_ENV})"
    ))
}

// ---------------------------------------------------------------------------
// task 594: seg prologue (約 10.8 KB) の H2D を pinned バウンス + 非同期 DMA に
// ---------------------------------------------------------------------------
//
// 動機 (lab t594a の `[seg-prof]`、UD-Q4_K_XL、decode):
// - ホストは 1 層あたり h2d 8.0 us を払っていた (`stage.copy_from`)。
//   pageable の同期 `cuMemcpyHtoD` で 10.8 KB が 1.3 GB/s しか出ない。
// - 48 層/token で 0.38 ms/token = 短い decode 12.3 ms の 3.1%。
// - 同じ層の `sync` は 20 us あり、ホストのミス計算 (65 us) と重ねている
//   最中に**先頭で 8 us 止まっている**。pinned から同じストリームへ DMA を
//   出せば、ホストは待たずにミス計算へ進める。
//
// 数値は同じバイト列を同じ宛先へ送るだけ (丸めも順序も変わらない)。失敗したら
// `false` を返し、呼び出し側は従来の pageable 同期経路へ丸ごと落ちる。

/// ゲート env。**既定 on** (`=0` / `off` / `false` / `no` で従来の pageable 同期へ)。
pub const SEG_H2D_PIN_ENV: &str = "DENNO_SEG_H2D_PIN";

/// [`SEG_H2D_PIN_ENV`] の解釈 (純関数)。既定 on、明示的な偽値だけ off。
///
/// 既定 on の根拠 (lab t594b、UD-Q4_K_XL、depth8k、同じ run の b / b2 の柵):
/// 短い decode が 2 ラウンドとも **-3.4% / -2.8%** (22.53/22.67 -> 21.77/22.03 ms の
/// per-token 和)、experts 段が **4.10 -> 3.75 / 3.82 ms/token (-8.5% / -6.8%)**、
/// 他の段は動かず (mix 2.15 / ssm 2.71-2.74 / full 0.95 / shared 0.48 / head 0.46)、
/// md5 は全 6 文脈 SAME、errors 0、発火は `[seg-h2d] calls=6050 fallbacks=0`。
/// `[seg-prof]` では h2d **8.0 -> 0.0 us/層** (table 0.5 -> 2.2 は pinned へ組む分)。
pub fn seg_h2d_pin_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("off") | Some("false") | Some("no") => false,
        _ => true,
    }
}

/// seg prologue の H2D を pinned + 非同期にするか (プロセスで 1 回だけ env を読む)。
pub fn seg_h2d_pin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| seg_h2d_pin_from_value(std::env::var(SEG_H2D_PIN_ENV).ok().as_deref()))
}

static SEG_H2D_CALLS: AtomicU64 = AtomicU64::new(0);
static SEG_H2D_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// 非同期 DMA を出せた回数を 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_h2d_call() {
    SEG_H2D_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// 従来経路へ落ちたことを 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_h2d_fallback() {
    SEG_H2D_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// (発火, 落ちた) の回数。
pub fn seg_h2d_counts() -> (u64, u64) {
    (
        SEG_H2D_CALLS.load(Ordering::Relaxed),
        SEG_H2D_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// テスト用: 積算を 0 に戻す。
#[cfg(test)]
pub fn seg_h2d_reset() {
    SEG_H2D_CALLS.store(0, Ordering::Relaxed);
    SEG_H2D_FALLBACKS.store(0, Ordering::Relaxed);
}

/// リクエスト終端の診断行 (ゲート on のときだけ)。`calls` が 0 なら分岐が
/// 発火していないので採否に使わない。
pub fn seg_h2d_report() -> Option<String> {
    if !seg_h2d_pin_on() {
        return None;
    }
    let (calls, fallbacks) = seg_h2d_counts();
    Some(format!(
        "[seg-h2d] calls={calls} fallbacks={fallbacks} ({SEG_H2D_PIN_ENV})"
    ))
}

#[cfg(test)]
mod t594_seg_h2d_tests {
    use super::*;

    /// 既定 on。明示的な偽値だけ off (t594b で採った)。
    #[test]
    fn seg_h2d_pin_truth_table() {
        assert!(seg_h2d_pin_from_value(None), "未設定は既定 on");
        assert!(seg_h2d_pin_from_value(Some("")), "空も既定 on");
        assert!(seg_h2d_pin_from_value(Some("x")), "解析不能は既定 on");
        assert!(!seg_h2d_pin_from_value(Some("0")), "切り戻し");
        assert!(!seg_h2d_pin_from_value(Some("off")));
        assert!(!seg_h2d_pin_from_value(Some("FALSE")));
        assert!(!seg_h2d_pin_from_value(Some(" no ")));
        assert!(seg_h2d_pin_from_value(Some("1")));
    }

    /// 台帳は呼んだ分だけ増える (発火の証拠を数えられる)。
    #[test]
    fn seg_h2d_counters_accumulate() {
        seg_h2d_reset();
        assert_eq!(seg_h2d_counts(), (0, 0));
        note_seg_h2d_call();
        note_seg_h2d_call();
        note_seg_h2d_fallback();
        assert_eq!(seg_h2d_counts(), (2, 1));
        seg_h2d_reset();
        assert_eq!(seg_h2d_counts(), (0, 0));
    }
}

/// task 534: 8 バイトロード版 (gu8 / dn8) と Q5_1 の 4 バイト版 (dnv4) の起動回数。
/// task 562: Q4_K の 16 バイト版 (gu16) も同じ台帳に積む。**発火の証拠**。
static SEG_GU8_CALLS: AtomicU64 = AtomicU64::new(0);
static SEG_DN8_CALLS: AtomicU64 = AtomicU64::new(0);
static SEG_DNV4_CALLS: AtomicU64 = AtomicU64::new(0);
static SEG_GU16_CALLS: AtomicU64 = AtomicU64::new(0);

/// gu16 (Q4_K の 16 バイトロード融合版) の起動を 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_gu16_call() {
    SEG_GU16_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// gu16 の回数 (task 562 の A/B で発火を数える)。
pub fn seg_gu16_calls() -> u64 {
    SEG_GU16_CALLS.load(Ordering::Relaxed)
}

/// gu8 の起動を 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_gu8_call() {
    SEG_GU8_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// dn8 の起動を 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_dn8_call() {
    SEG_DN8_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// down の Q5_1 4 バイト版の起動を 1 回積む (cuda 側から呼ぶ)。
pub fn note_seg_dnv4_call() {
    SEG_DNV4_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// (gu8, dn8, dnv4) の回数。
pub fn seg_fast_counts() -> (u64, u64, u64) {
    (
        SEG_GU8_CALLS.load(Ordering::Relaxed),
        SEG_DN8_CALLS.load(Ordering::Relaxed),
        SEG_DNV4_CALLS.load(Ordering::Relaxed),
    )
}

/// テスト用: 積算を 0 に戻す。
#[cfg(test)]
pub fn seg_fast_reset() {
    SEG_GU8_CALLS.store(0, Ordering::Relaxed);
    SEG_DN8_CALLS.store(0, Ordering::Relaxed);
    SEG_DNV4_CALLS.store(0, Ordering::Relaxed);
    SEG_GU16_CALLS.store(0, Ordering::Relaxed);
}

/// リクエスト終端の診断行 (どちらかのゲートが on のときだけ)。
/// `gu8` が 0 なら融合の 8 バイト版は発火していない。
pub fn seg_fast_report() -> Option<String> {
    // cuda feature 無しではこの経路自体が無効 (cuda 専用の関数は呼べない)。
    #[cfg(feature = "cuda")]
    let on =
        crate::cuda::seg_gu8_enabled() || crate::cuda::seg_dn8_enabled() || crate::cuda::seg_gu16_enabled();
    #[cfg(not(feature = "cuda"))]
    let on = false;
    if !on {
        return None;
    }
    let (gu8, dn8, dnv4) = seg_fast_counts();
    let gu16 = seg_gu16_calls();
    Some(format!(
        "[seg-fast] gu8={gu8} dn8={dn8} dnv4={dnv4} gu16={gu16}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// task 502: `DENNO_SEG_SUM_ASYNC` の真理値表。**既定は off**。
    #[test]
    fn t502_seg_sum_async_truth_table() {
        assert!(!seg_sum_async_from_value(None), "未設定は既定 off");
        assert!(!seg_sum_async_from_value(Some("")));
        assert!(!seg_sum_async_from_value(Some("0")));
        assert!(!seg_sum_async_from_value(Some("off")));
        assert!(!seg_sum_async_from_value(Some(" no ")));
        assert!(seg_sum_async_from_value(Some("1")));
        assert!(seg_sum_async_from_value(Some("on")));
        assert!(seg_sum_async_from_value(Some(" TRUE ")));
        assert!(seg_sum_async_from_value(Some("yes")));
    }

    /// task 534: gu8 / dn8 / dnv4 の起動回数が別々に積まれること。
    #[test]
    fn t534_seg_fast_counts_accumulate() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        seg_fast_reset();
        note_seg_gu8_call();
        note_seg_gu8_call();
        note_seg_dn8_call();
        note_seg_dnv4_call();
        assert_eq!(seg_fast_counts(), (2, 1, 1));
        seg_fast_reset();
        assert_eq!(seg_fast_counts(), (0, 0, 0));
    }

    /// task 562: gu16 (Q4_K の 16 バイト版) の回数が独立に積まれ、リセットで
    /// 0 に戻ること。発火の証拠は lab の `[seg-fast] gu16=N` で数える。
    #[test]
    fn t562_seg_gu16_counts_accumulate() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        seg_fast_reset();
        assert_eq!(seg_gu16_calls(), 0);
        note_seg_gu16_call();
        note_seg_gu16_call();
        note_seg_gu16_call();
        assert_eq!(seg_gu16_calls(), 3);
        // 他の台帳を汚さないこと。
        assert_eq!(seg_fast_counts(), (0, 0, 0));
        seg_fast_reset();
        assert_eq!(seg_gu16_calls(), 0);
    }

    /// task 502: 発火 / 落ちた回数が別々に積まれる。
    #[test]
    fn t502_seg_async_counts_accumulate() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        seg_async_reset();
        note_seg_async_call();
        note_seg_async_call();
        note_seg_async_call();
        note_seg_async_fallback();
        assert_eq!(seg_async_counts(), (3, 1));
        seg_async_reset();
        assert_eq!(seg_async_counts(), (0, 0));
    }

    /// グローバルの積算を使うのでテストは直列化する。
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// task 498: `DENNO_SEG_SUM_PIN` の真理値表。**既定は off**。
    #[test]
    fn t498_seg_sum_pin_truth_table() {
        assert!(!seg_sum_pin_from_value(None), "未設定は既定 off");
        assert!(!seg_sum_pin_from_value(Some("")));
        assert!(!seg_sum_pin_from_value(Some("0")));
        assert!(!seg_sum_pin_from_value(Some("off")));
        assert!(!seg_sum_pin_from_value(Some(" no ")));
        assert!(!seg_sum_pin_from_value(Some("FALSE")));
        assert!(seg_sum_pin_from_value(Some("1")));
        assert!(seg_sum_pin_from_value(Some("on")));
        assert!(seg_sum_pin_from_value(Some(" true ")));
        assert!(seg_sum_pin_from_value(Some("YES")));
    }

    /// task 498: 発火 / 落ちた回数が別々に積まれる。
    #[test]
    fn t498_seg_pin_counts_accumulate() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        seg_pin_reset();
        note_seg_pin_call();
        note_seg_pin_call();
        note_seg_pin_fallback();
        assert_eq!(seg_pin_counts(), (2, 1));
        seg_pin_reset();
        assert_eq!(seg_pin_counts(), (0, 0));
    }

    /// off のときは何も積まない (既定の経路にカウンタが乗らない)。
    #[test]
    fn off_records_nothing() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_for_test(false);
        reset();
        // 呼び出し側は `stamp()` が None なら積まない (これが off の保証)。
        add(PH_SYNC, stamp());
        add_gpu(GP_GATE, 1_000, 1_000);
        note_layer();
        assert_eq!(snap().layers, 0);
        assert_eq!(snap().ph_calls[PH_SYNC], 0);
        assert!(flush().is_none());
    }

    /// on のときは区間ごとに積み、行に ms ではなく us/層で出る。
    #[test]
    fn on_accumulates_and_formats() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_for_test(true);
        reset();
        // 2 層ぶん: sync 100 us/層、gate 50 us/層 (10 MB/層 -> 200 GB/s)
        for _ in 0..2 {
            add_ns(PH_SYNC, 100_000);
            add_gpu(GP_GATE, 50_000, 10_000_000);
            note_layer();
        }
        let s = snap();
        assert_eq!(s.layers, 2);
        assert_eq!(s.ph_ns[PH_SYNC], 200_000);
        assert_eq!(s.ph_calls[PH_SYNC], 2);
        let line = format_line(&s, 1);
        assert!(line.contains("sync=100.0"), "行: {line}");
        assert!(line.contains("gate=50.0"), "行: {line}");
        assert!(line.contains("gate=200.0"), "GB/s が 200 でない: {line}");
        let flushed = flush().expect("行");
        assert!(flushed.starts_with("[seg-prof] tok=1 layers=2"));
        assert_eq!(snap().layers, 0, "flush で 0 に戻る");
        set_for_test(false);
    }
}
