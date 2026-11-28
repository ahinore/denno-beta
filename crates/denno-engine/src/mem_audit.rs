//! task 149: デバイス確保の**タグ付き台帳**と、カード実容量からの expert 予算。
//!
//! # なぜ要るか
//!
//! 実測 (lab t147a, swift15-abl IQ3_S) では、expert を VRAM に載せない条件でも
//! プロセスの VRAM が約 7.2 GB あった。`[flash] vram budget` の 1 行は
//! `weights=445 MiB` としか言っておらず、残りの数 GB が何なのかを誰も説明できて
//! いなかった。ここでは `DevBuffer` の確保・解放を全部 1 本の台帳に通し、
//! 「どのタグが何本・何 MiB 持っているか」を 1 表で出す。
//!
//! # 契約
//!
//! - [`note_alloc`] / [`note_free`] は**必ず対**で呼ぶ (`DevBuffer` の Drop から)。
//! - 合計 (`LIVE_BYTES`) と expert 分 (`LIVE_EXPERTS`) は**常に**数える。
//!   予算 (expert が他に譲る量) は計測 OFF でも要るため。
//! - タグ別の内訳と表の印刷は `DENNO_Q4_PROFILE` があるときだけ
//!   (計測の副作用を本番経路に足さない)。
//! - 数値・カーネル引数・発行順には一切触らない (数えるだけ)。
//!
//! # 表の読み方
//!
//! `residual = デバイスの使用量 - 台帳の合計` で、これは
//! CUDA context / JIT されたカーネルのコード / 断片化 の合計にあたる
//! (ドライバはコードの実バイト数を公開しないので、ここでは差分として出す)。

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// デバイス常駐の dense 重み (gguf レジストリ)
pub const TAG_WEIGHTS: &str = "w:gguf";
/// f32 lm_head のレジストリ (s49)
pub const TAG_LMHEAD: &str = "w:lm_head";
/// router f32 のレジストリ
pub const TAG_ROUTER: &str = "w:router";
/// hc mix の f32 展開済み重み (task 110)
pub const TAG_MIX_F32: &str = "w:mix_f32";
/// hc mix の BF16 生バイト常駐 (task 152。f32 展開しない経路)
pub const TAG_MIX_BF16: &str = "w:mix_bf16";
/// GDN の重み (層ごとに差し替える 3 本)
pub const TAG_GDN_W: &str = "w:gdn";
/// expert の LRU (decode のヒット/ミス)
pub const TAG_EXPERTS: &str = "experts";
/// prefill のパック済み expert 重み (grouped GEMM)
pub const TAG_GROUPED_PACKED: &str = "grouped packed";
/// grouped GEMM の入出力スクラッチ
pub const TAG_GROUPED: &str = "grouped scratch";
/// prefill の層一括 GEMV (segment) スクラッチ
pub const TAG_SEG: &str = "seg scratch";
/// task 248: prefill のミス expert ストリーミング用ステージング (3 枚)
pub const TAG_PF_STAGE: &str = "pf staging";
/// `moe_gemv_dev` の入出力スクラッチ
pub const TAG_GEMV: &str = "gemv scratch";
/// GDN スキャンの作業領域
pub const TAG_GDN_SC: &str = "gdn scratch";
/// KV ミラー (attention の K/V 複製)
pub const TAG_KV_MIRROR: &str = "kv mirror";
/// q4 attention の K/V ミラー
pub const TAG_ATTN_MIRROR: &str = "q4attn mirror";
/// GDN 状態のデバイスミラー
pub const TAG_GDN_MIRROR: &str = "gdn mirror";
/// prefill スクラッチの arena チャンク
pub const TAG_ARENA: &str = "scratch arena";
/// デバイス常駐チェーンの入出力 (arena が使えないときの個別確保)
pub const TAG_CHAIN: &str = "chain scratch";
/// GEMM (int8 / q4) の一時バッファ
pub const TAG_GEMM: &str = "gemm scratch";
/// タグを付けていない確保 (表の `other` 行)
pub const TAG_OTHER: &str = "other";

/// 合計 (常時)
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
/// expert LRU が持っているバイト数 (常時)
static LIVE_EXPERTS: AtomicUsize = AtomicUsize::new(0);

/// タグ別の内訳 (`DENNO_Q4_PROFILE` のときだけ更新)
#[derive(Debug, Default, Clone)]
struct Ledger {
    map: HashMap<&'static str, (usize, usize)>,
}

static LEDGER: OnceLock<Mutex<Ledger>> = OnceLock::new();

/// ロード済みカーネルモジュール (名前, PTX のバイト数)。JIT 後のコード量は
/// ドライバが公開しないので、ここでは PTX の大きさだけを「推定の材料」として持つ。
static MODULES: OnceLock<Mutex<Vec<(&'static str, usize)>>> = OnceLock::new();

fn ledger() -> &'static Mutex<Ledger> {
    LEDGER.get_or_init(|| Mutex::new(Ledger::default()))
}

fn modules() -> &'static Mutex<Vec<(&'static str, usize)>> {
    MODULES.get_or_init(|| Mutex::new(Vec::new()))
}

/// `DENNO_Q4_PROFILE` があるか (値は見ない。q4ledger と同じ解釈)。
pub fn audit_on() -> bool {
    #[cfg(test)]
    if let Some(v) = tests::force_enabled() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DENNO_Q4_PROFILE").is_some())
}

/// 合計に足す (飽和)。`fetch_add` は `usize` の上限で黙って回り込むので、
/// 極端な値でも表が小さい数に化けないよう現在値を見てから足す。
/// 戻り値は加算後の値 (ピークの判定に使う)。
fn add_saturating(a: &AtomicUsize, bytes: usize) -> usize {
    a.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_add(bytes))
    })
    .map(|prev| prev.saturating_add(bytes))
    .unwrap_or_else(|cur| cur)
}

/// 合計から引く (0 で止まる)。
///
/// 以前は「現在値を load -> `min` -> `fetch_sub`」だったので、複数スレッドが
/// 同時に引きすぎると 0 を通り越して `usize::MAX` 付近へ回り込んだ
/// (task 2502: 8 スレッドで再現)。CAS で現在値を読み直してから引く。
fn sub_saturating(a: &AtomicUsize, bytes: usize) {
    let _ = a.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

/// 1 本ぶんの確保を記帳する。
pub fn note_alloc(tag: &'static str, bytes: usize) {
    let live = add_saturating(&LIVE_BYTES, bytes);
    if tag == TAG_EXPERTS {
        add_saturating(&LIVE_EXPERTS, bytes);
    }
    if !audit_on() {
        return;
    }
    if let Ok(mut g) = ledger().lock() {
        let e = g.map.entry(tag).or_insert((0, 0));
        e.0 = e.0.saturating_add(1);
        e.1 = e.1.saturating_add(bytes);
    }
    // task 248: prefill の窓が開いていれば、合計の最大を控える
    // (窓が閉じているときは atomic 1 回で戻る)。
    peak_note(live);
}

/// 1 本ぶんの解放を記帳する (`note_alloc` と対)。
pub fn note_free(tag: &'static str, bytes: usize) {
    sub_saturating(&LIVE_BYTES, bytes);
    if tag == TAG_EXPERTS {
        sub_saturating(&LIVE_EXPERTS, bytes);
    }
    if !audit_on() {
        return;
    }
    if let Ok(mut g) = ledger().lock() {
        if let Some(e) = g.map.get_mut(tag) {
            e.0 = e.0.saturating_sub(1);
            e.1 = e.1.saturating_sub(bytes);
        }
    }
}

/// 台帳の合計 (常時更新)。
pub fn live_bytes() -> usize {
    LIVE_BYTES.load(Ordering::Relaxed)
}

/// expert LRU が持っているバイト数 (常時更新)。
pub fn experts_live_bytes() -> usize {
    LIVE_EXPERTS.load(Ordering::Relaxed)
}

/// タグ別の内訳 (バイト数の大きい順)。計測 OFF なら空。
pub fn ledger_rows() -> Vec<(&'static str, usize, usize)> {
    if !audit_on() {
        return Vec::new();
    }
    let Ok(g) = ledger().lock() else {
        return Vec::new();
    };
    let mut v: Vec<(&'static str, usize, usize)> = g
        .map
        .iter()
        .filter(|(_, (_, b))| *b > 0)
        .map(|(k, (c, b))| (*k, *c, *b))
        .collect();
    v.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(b.0)));
    v
}

/// モジュール 1 本を記帳する (PTX のバイト数)。
pub fn note_module(name: &'static str, ptx_bytes: usize) {
    if !audit_on() {
        return;
    }
    if let Ok(mut g) = modules().lock() {
        if !g.iter().any(|(n, _)| *n == name) {
            g.push((name, ptx_bytes));
        }
    }
}

/// モジュールの本数と PTX の合計バイト数。
pub fn module_stats() -> (usize, usize) {
    match modules().lock() {
        Ok(g) => (g.len(), g.iter().map(|(_, b)| *b).sum()),
        Err(_) => (0, 0),
    }
}

/// MiB (切り上げ。0 は 0 のまま)。
fn mib(bytes: usize) -> usize {
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(1 << 20)
    }
}

/// 1 表ぶんの行を組む (純関数。GPU 無しで検証できる)。
///
/// `dev` は `(空き MiB, 総 MiB)`。`None` は「ドライバに聞けなかった」。
///
/// task 2032: 合計と `総 MiB × 1 MiB` の変換は飽和させる。極端な総量
/// (usize の上限付近) でも溢れず、表の値が回り込まない。
pub fn table_lines(
    reason: &str,
    dev: Option<(usize, usize)>,
    rows: &[(&'static str, usize, usize)],
) -> Vec<String> {
    let total: usize = rows
        .iter()
        .fold(0usize, |acc, (_, _, b)| acc.saturating_add(*b));
    let n: usize = rows
        .iter()
        .fold(0usize, |acc, (_, c, _)| acc.saturating_add(*c));
    let mut out = Vec::new();
    match dev {
        Some((free, tot)) => {
            let used = tot.saturating_sub(free).saturating_mul(1 << 20);
            let residual = used.saturating_sub(total);
            out.push(format!(
                "[mem-audit] {reason}: dev used {} MiB / free {} MiB / total {} MiB, ledger {} MiB ({} 本), residual {} MiB (context + JIT + 断片)",
                mib(used),
                free,
                tot,
                mib(total),
                n,
                mib(residual)
            ));
        }
        None => {
            out.push(format!(
                "[mem-audit] {reason}: dev 不明, ledger {} MiB ({} 本)",
                mib(total),
                n
            ));
        }
    }
    for (tag, c, b) in rows {
        out.push(format!(
            "[mem-audit]   {tag:<16} {c:>6} 本 {b:>8} MiB",
            b = mib(*b)
        ));
    }
    out.push(format!(
        "[mem-audit]   {:<16} {n:>6} 本 {t:>8} MiB",
        "sum",
        t = mib(total)
    ));
    out
}

/// 1 表ぶんの行を出す (`DENNO_Q4_PROFILE` が無ければ何もしない)。
///
/// task 2222: リクエスト終端の表 (現在値) と prefill のピーク表 (控えた内訳) が
/// 同じ整形を通るように切り出した。呼び出し側は**出す行**を選ぶ。
fn print_rows(reason: &str, dev: Option<(usize, usize)>, rows: &[(&'static str, usize, usize)]) {
    for line in table_lines(reason, dev, rows) {
        tracing::info!("{line}");
    }
    let (n, bytes) = module_stats();
    tracing::info!(
        "[mem-audit]   modules {n} 本 (PTX {} MiB。JIT 後のコード量は未計測)",
        mib(bytes)
    );
}

/// 表を 1 回出す (`DENNO_Q4_PROFILE` が無ければ何もしない)。
pub fn print_table(reason: &str, dev: Option<(usize, usize)>) {
    if !audit_on() {
        return;
    }
    let rows = ledger_rows();
    print_rows(reason, dev, &rows);
}

// ---------------------------------------------------------------------------
// task 248: prefill のピーク台帳
// ---------------------------------------------------------------------------
// リクエスト終端の表は「decode まで終わった後」なので、prefill の途中で
// 一時領域 (ステージング・作業域・KV ミラー) が重なった瞬間のピークを見られない。
// ここでは prefill の入口で窓を開け、`note_alloc` が台帳の合計を更新するたびに
// 「合計が最大になった瞬間」の内訳と空き VRAM を 1 枚だけ控える。
//
// 契約:
// - 窓が閉じているときの追加コストは atomic 1 回の load だけ (`note_alloc` の
//   ホットパスに効かせない)。
// - 表を出すのは窓を閉じたとき 1 回。`DENNO_Q4_PROFILE` が無ければ何もしない。
// - 数値・確保順には触らない (数えるだけ)。

/// ピークの 1 枚。
#[derive(Debug, Clone)]
struct PeakSnap {
    label: &'static str,
    live: usize,
    free_mb: usize,
    total_mb: usize,
    rows: Vec<(&'static str, usize, usize)>,
    /// ピーク時の arena (確保バイト, 使用ピーク)。
    arena: Option<(usize, usize)>,
}

static PEAK: Mutex<Option<PeakSnap>> = Mutex::new(None);
/// 窓が開いているか (note_alloc のホットパスはこれ 1 個だけ見る)。
static PEAK_OPEN: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "cuda")]
fn dev_now() -> Option<(usize, usize)> {
    crate::cuda::dev_mem_mb_cached()
}

#[cfg(not(feature = "cuda"))]
fn dev_now() -> Option<(usize, usize)> {
    None
}

/// task 248: 他のモジュールのテストから計測を強制的に on/off する
/// (`--test-threads=1` 前提。env を書き換えずに `audit_on()` を差し替える)。
#[cfg(test)]
pub(crate) fn force_audit_for_test(v: Option<bool>) {
    tests::set_force_for_test(v);
}

#[cfg(feature = "cuda")]
fn arena_now() -> Option<(usize, usize)> {
    crate::cuda::arena_usage()
}

#[cfg(not(feature = "cuda"))]
fn arena_now() -> Option<(usize, usize)> {
    None
}

fn peak_note(live: usize) {
    if !PEAK_OPEN.load(Ordering::Relaxed) {
        return;
    }
    let Ok(mut g) = PEAK.lock() else {
        return;
    };
    let better = match g.as_ref() {
        Some(p) => live > p.live,
        None => true,
    };
    if !better {
        return;
    }
    let label = g.as_ref().map(|p| p.label).unwrap_or("window");
    // 内訳を先に取る (`dev_now` は driver を叩くので、その間に別スレッドが
    // 解放したぶんと食い違わないように)。
    //
    // **ここで thread_local (RefCell) を触らないこと**。`note_alloc` は
    // prefill ステージングの確保 (PF_STREAM を borrow_mut 中) からも呼ばれるので、
    // `PF_STREAM.with(..)` を読むと RefCell の二重借用で panic する (t248b)。
    // ステージングのバイト数は台帳の `pf staging` 行が出す。
    let rows = ledger_rows();
    let sum: usize = rows.iter().map(|(_, _, b)| *b).sum();
    // 控える合計は**内訳の合計**にする (atomic の合計は別スレッドの確保を
    // 先に含むので、内訳と食い違う)。食い違ったまま控えると、表の
    // 「台帳 X MiB」と sum 行がずれる (task 2502)。
    if let Some(p) = g.as_ref() {
        if sum <= p.live {
            return;
        }
    }
    let arena = arena_now();
    let (free_mb, total_mb) = dev_now().unwrap_or((0, 0));
    *g = Some(PeakSnap {
        label,
        live: sum,
        free_mb,
        total_mb,
        rows,
        arena,
    });
}

/// prefill の窓を開ける (戻り値の guard を drop すると表を出す)。
pub fn peak_window(label: &'static str) -> PeakWindow {
    if !audit_on() {
        return PeakWindow { open: false };
    }
    {
        let Ok(mut g) = PEAK.lock() else {
            return PeakWindow { open: false };
        };
        *g = Some(PeakSnap {
            label,
            live: 0,
            free_mb: 0,
            total_mb: 0,
            rows: Vec::new(),
            arena: None,
        });
    }
    PEAK_OPEN.store(true, Ordering::Relaxed);
    PeakWindow { open: true }
}

/// 窓の guard。drop で [`peak_end`] を呼ぶ。
pub struct PeakWindow {
    open: bool,
}

#[cfg(test)]
fn peak_test_live() -> Option<usize> {
    PEAK.lock().ok()?.as_ref().map(|p| p.live)
}

/// task 2222: ピークの 1 枚に控えたタグ別内訳 (テスト用)。
#[cfg(test)]
fn peak_test_rows() -> Option<Vec<(&'static str, usize, usize)>> {
    PEAK.lock().ok()?.as_ref().map(|p| p.rows.clone())
}

/// task 2502: 窓が開いている間のピークの 1 枚 `(合計バイト, タグ別内訳)`。
///
/// 控えた合計と内訳の合計は常に一致する (並行更新でも食い違わない) ことを
/// 外から確かめるための読み出し口。窓を開いていなければ `None`。
pub fn peak_snapshot() -> Option<(usize, Vec<(&'static str, usize, usize)>)> {
    let g = PEAK.lock().ok()?;
    g.as_ref().map(|p| (p.live, p.rows.clone()))
}

impl Drop for PeakWindow {
    fn drop(&mut self) {
        if self.open {
            peak_end();
        }
    }
}

/// ピークの 1 枚を表にする (task 2222: 控えた**内訳**を出す)。
///
/// 以前は `print_table` を呼んでいたため、表のタグ別内訳が「窓を閉じた瞬間の
/// 現在値」になっていた (控えた `rows` は未使用)。ピークの意味を保つため、
/// ここでは `p.rows` を整形する。
fn peak_lines(p: &PeakSnap) -> Vec<String> {
    let dev = if p.total_mb > 0 {
        Some((p.free_mb, p.total_mb))
    } else {
        None
    };
    let reason = format!("{} のピーク (台帳 {} MiB)", p.label, mib(p.live));
    table_lines(&reason, dev, &p.rows)
}

/// 窓を閉じて、ピークの 1 枚を出す (`peak_window` の guard が呼ぶ)。
pub fn peak_end() {
    PEAK_OPEN.store(false, Ordering::Relaxed);
    if !audit_on() {
        return;
    }
    let snap = PEAK.lock().ok().and_then(|mut g| g.take());
    let Some(p) = snap else {
        return;
    };
    if p.live == 0 {
        return;
    }
    for line in peak_lines(&p) {
        tracing::info!("{line}");
    }
    let (n, bytes) = module_stats();
    tracing::info!(
        "[mem-audit]   modules {n} 本 (PTX {} MiB。JIT 後のコード量は未計測)",
        mib(bytes)
    );
    // task 248: ピーク時の作業域の内訳。arena は「確保」と「実際の使用」の差が
    // 大きいほど expert に回せる VRAM がある (このモデルでは arena は未使用)。
    // ステージングは台帳の `pf staging` 行に出る。
    #[cfg(feature = "cuda")]
    if let Some((cap, high)) = p.arena {
        tracing::info!(
            "[mem-audit]   scratch arena: 確保 {} MiB / 使用ピーク {} MiB",
            mib(cap),
            mib(high)
        );
    }
    #[cfg(not(feature = "cuda"))]
    let _ = &p;
}

/// リクエスト境界の後始末 (serve-flash / engine の両方から呼ぶ)。
///
/// 1. その時点の確保の内訳を表に出す ([`request_end`]。1 本目と長い文脈の 1 回だけ)。
/// 2. prefill の arena チャンクを返す (`cuda::pf_scratch_release`。
///    `DENNO_SCRATCH_FREE=0` で従来どおり)。
///
/// denno-engine を cuda 無しでビルドしたときは両方とも no-op。
pub fn request_boundary(ctx_tokens: usize, long_ctx: usize) {
    #[cfg(feature = "cuda")]
    {
        request_end(ctx_tokens, long_ctx, crate::cuda::dev_mem_mb());
        // task 152: 次のリクエストのカード予算は新しい値を出す (キャッシュを捨てる)。
        crate::cuda::dev_mem_refresh();
        crate::cuda::pf_scratch_release();
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ctx_tokens, long_ctx);
    }
}

static REQ_N: AtomicUsize = AtomicUsize::new(0);
static DONE_4K: AtomicBool = AtomicBool::new(false);
static DONE_12K: AtomicBool = AtomicBool::new(false);

/// 表を出す文脈長の段 (1 段目: 3,826 token 級 / 2 段目: 14,018 token 級)。
/// lab の depth8k は 3,826 と 14,018 なので、両方が 1 回ずつ入るように取る。
pub const CTX_STAGE_1: usize = 3072;
pub const CTX_STAGE_2: usize = 12288;

/// このリクエストの後で表を出すか (純関数)。
///
/// - 1 本目の後は必ず出す。
/// - 長い文脈は段ごとに 1 回だけ (`CTX_STAGE_1` / `CTX_STAGE_2`)。
///   戻り値は「2 段目か」。
/// - 毎リクエスト出すとログが埋まるので、これで最大 3 表。
pub fn print_decision(n: usize, ctx: usize, done_4k: bool, done_12k: bool) -> Option<bool> {
    if n == 1 {
        return Some(false);
    }
    if ctx >= CTX_STAGE_2 && !done_12k {
        return Some(true);
    }
    if ctx >= CTX_STAGE_1 && !done_4k {
        return Some(false);
    }
    None
}

/// リクエスト完了時に呼ぶ。最初の中身のあるリクエストの後と、長い文脈の段ごとに
/// 1 回だけ表を出す。
///
/// task 248: 起動時の空リクエスト (ctx=0) は数えない。サーバはモデルを最初の
/// リクエストで遅延ロードするので、ctx>0 の 1 本目の後 = 重みが載り切った直後が
/// 「ロード直後の台帳」になる。
pub fn request_end(ctx_tokens: usize, _long_ctx: usize, dev: Option<(usize, usize)>) {
    if !audit_on() {
        return;
    }
    if ctx_tokens == 0 {
        return;
    }
    let n = REQ_N.fetch_add(1, Ordering::Relaxed) + 1;
    let d4 = DONE_4K.load(Ordering::Relaxed);
    let d12 = DONE_12K.load(Ordering::Relaxed);
    let Some(is_stage2) = print_decision(n, ctx_tokens, d4, d12) else {
        return;
    };
    if ctx_tokens >= CTX_STAGE_1 {
        DONE_4K.store(true, Ordering::Relaxed);
    }
    if ctx_tokens >= CTX_STAGE_2 || is_stage2 {
        DONE_12K.store(true, Ordering::Relaxed);
    }
    let reason = if n == 1 {
        format!("モデルのロード直後 (最初のリクエスト ctx={ctx_tokens})")
    } else {
        format!("request #{n} の後 (ctx={ctx_tokens})")
    };
    print_table(&reason, dev);
}

// ---------------------------------------------------------------------------
// task 149: カード実容量からの expert 予算
// ---------------------------------------------------------------------------

/// `DENNO_VRAM_RESERVE_MB` の既定 (MiB)。CUDA context + JIT + 断片の余裕。
pub const VRAM_RESERVE_MB_DEFAULT: u64 = 1024;

/// task 248: `DENNO_EXPERT_FILL_FREE` の解釈 (純関数)。未設定・読めない値は既定。
pub fn parse_fill_free(v: Option<&str>, default_on: bool) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()) {
        Some(s) if matches!(s.as_str(), "1" | "true" | "on" | "yes") => true,
        Some(s) if matches!(s.as_str(), "0" | "false" | "off" | "no") => false,
        _ => default_on,
    }
}

/// task 248: 既定 (**off**)。
///
/// lab t248a の実測: `DENNO_EXPERT_FILL_FREE=1` (env 22,000 のまま) と
/// `DENNO_EXPERT_VRAM_MB=24000/26000` は、どれも 14k cold prefill で
/// **カードの空きを 17 MiB まで使い切り**、1〜3 MiB の確保が error 2 で
/// 失敗し続けた (prefill のステージングが取れず PF_DEAD → CPU 経路 →
/// 14k はテキスト空)。理由は `effective_expert_cap` が
/// `experts_live` (= slab の**確保済みチャンク** bytes) を使っていて、
/// チャンクを足すと上限も同じだけ上がる帰還ループになるため。22,000 の
/// env 上限があるからこそ 14k のピーク (空き 399 MiB) が保てている。
/// 既定 off のまま (採否は REPORT_P248)。
pub const FILL_FREE_DEFAULT: bool = false;

/// task 248: expert の上限を「カードの空き - 余裕」まで使うか
/// (`DENNO_EXPERT_FILL_FREE`)。
///
/// on では `DENNO_EXPERT_VRAM_MB` を**下限**として扱い、上限はカードの実情
/// (`experts_live + free - reserve`) にする。slab の空きスロット (チャンクは
/// 確保済みで実メモリを食っている) を expert で埋められるぶん、env の値より
/// 大きく取れる。off は従来どおり env とカードの小さい方。
pub fn fill_free_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_fill_free(
            std::env::var("DENNO_EXPERT_FILL_FREE").ok().as_deref(),
            FILL_FREE_DEFAULT,
        )
    })
}

/// `DENNO_VRAM_BUDGET_CARD` の解釈 (未設定 = `default_on`)。
pub fn parse_card_budget(v: Option<&str>, default_on: bool) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()) {
        Some(s) if matches!(s.as_str(), "1" | "true" | "on" | "yes") => true,
        Some(s) if matches!(s.as_str(), "0" | "false" | "off" | "no") => false,
        _ => default_on,
    }
}

/// カード予算が有効か。既定は採用時に true (env で切り戻せる)。
pub fn card_budget_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_card_budget(
            std::env::var("DENNO_VRAM_BUDGET_CARD").ok().as_deref(),
            CARD_BUDGET_DEFAULT,
        )
    })
}

/// 既定値 (**on**)。
///
/// 履歴: lab t149c では (a) expert 以外の常駐が減らない、(b) 実効常駐が
/// 22,000 MiB より少ない、(c) 28 token の prefill が +3.3% (`cuMemGetInfo` を
/// expert 1 本ごとに呼んでいたのが主因と推定) で **no** だった (`REPORT_P149.md`)。
/// task 152 で (c) をキャッシュ (64 MiB / 2 秒) にしたので、lab t152b の
/// g22/g24r (カード予算 on) では短い prefill の悪化が消え、24,000 では
/// 26,000 を要求しても実効 24,002 MiB で頭打ちになり確保失敗が出なくなった。
/// よって既定 on (`DENNO_VRAM_BUDGET_CARD=0` で従来の env 予算だけに戻せる)。
pub const CARD_BUDGET_DEFAULT: bool = true;

/// `DENNO_VRAM_RESERVE_MB` (MiB)。
pub fn vram_reserve_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("DENNO_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(VRAM_RESERVE_MB_DEFAULT)
    })
}

/// expert の実効上限 (純関数)。
///
/// `total` はカードの総バイト数、`others` は expert 以外が**いま**使っている
/// バイト数 ([`live_bytes`] - [`experts_live_bytes`])、`reserve` は余裕。
/// `env_cap` が 0 のときは「無制限」ではなくカード側の上限になる (これが
/// 「予算を本物にする」という変更の本体)。`env_cap > 0` なら小さい方を採る。
pub fn card_expert_cap(env_cap: usize, total: usize, reserve: usize, others: usize) -> usize {
    let card = total.saturating_sub(reserve).saturating_sub(others);
    if env_cap == 0 {
        card
    } else {
        env_cap.min(card)
    }
}

/// expert の実効上限を**いまの空き**から引く (純関数)。
///
/// `card_expert_cap` の `total - others` は `free + residual` (residual =
/// context + JIT + 断片) に等しいが、prefill の一時バッファのように
/// 台帳に載らない/一瞬だけ載る分を `free` はそのまま含む。CUDA context と
/// JIT の実バイトはドライバが公開しないので、**空き**を直接使うほうが確実。
///
/// `experts_live` は現在 LRU が持っているバイト数。`cap` を
/// 「expert 使用量 + (空き - 余裕)」にすると、確保のたびに
/// 「入れても余裕が残る」ところまでしか expert を増やさない。
pub fn card_expert_cap_from_free(
    env_cap: usize,
    experts_live: usize,
    free: usize,
    reserve: usize,
) -> usize {
    card_expert_cap_from_free_with(env_cap, experts_live, free, reserve, false)
}

/// [`card_expert_cap_from_free`] の task 248 版。`fill == true` なら env を
/// 下限として扱い、上限は常にカードの実情にする。
pub fn card_expert_cap_from_free_with(
    env_cap: usize,
    experts_live: usize,
    free: usize,
    reserve: usize,
    fill: bool,
) -> usize {
    let card = experts_live.saturating_add(free.saturating_sub(reserve));
    if fill || env_cap == 0 {
        card
    } else {
        env_cap.min(card)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicI8;
    use std::sync::Mutex as StdMutex;

    static SERIAL: StdMutex<()> = StdMutex::new(());

    /// `audit_on()` を env を触らずに差し替えるためのフック
    /// (env を書き換えると並走テストの解釈を揺らすため)。
    static FORCE: AtomicI8 = AtomicI8::new(-1);

    /// task 248: 他のモジュールのテスト (cuda の PF_STREAM 回帰) から
    /// 計測を強制的に on/off する。`--test-threads=1` 前提。
    #[cfg(test)]
    pub(super) fn set_force_for_test(v: Option<bool>) {
        set_force(v);
    }

    pub(super) fn force_enabled() -> Option<bool> {
        match FORCE.load(Ordering::Relaxed) {
            1 => Some(true),
            0 => Some(false),
            _ => None,
        }
    }

    fn set_force(v: Option<bool>) {
        FORCE.store(
            match v {
                Some(true) => 1,
                Some(false) => 0,
                None => -1,
            },
            Ordering::Relaxed,
        );
    }

    fn fresh() -> std::sync::MutexGuard<'static, ()> {
        let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(mut l) = ledger().lock() {
            l.map.clear();
        }
        LIVE_BYTES.store(0, Ordering::Relaxed);
        LIVE_EXPERTS.store(0, Ordering::Relaxed);
        g
    }

    #[test]
    fn alloc_free_are_symmetric() {
        let _g = fresh();
        note_alloc(TAG_WEIGHTS, 1000);
        note_alloc(TAG_EXPERTS, 4000);
        assert_eq!(live_bytes(), 5000);
        assert_eq!(experts_live_bytes(), 4000);
        note_free(TAG_WEIGHTS, 1000);
        note_free(TAG_EXPERTS, 4000);
        assert_eq!(live_bytes(), 0);
        assert_eq!(experts_live_bytes(), 0);
    }

    #[test]
    fn over_free_never_wraps() {
        let _g = fresh();
        note_alloc(TAG_KV_MIRROR, 10);
        note_free(TAG_KV_MIRROR, 99);
        assert_eq!(live_bytes(), 0, "引きすぎても 0 で止まる");
        assert_eq!(experts_live_bytes(), 0);
    }

    #[test]
    fn rows_sort_by_bytes_and_skip_zero() {
        let _g = fresh();
        set_force(Some(true));
        note_alloc(TAG_WEIGHTS, 300);
        note_alloc(TAG_ARENA, 0); // 合計 0 のタグは行に出さない
        note_alloc(TAG_MIX_F32, 500);
        let rows = ledger_rows();
        set_force(None);
        assert_eq!(rows.len(), 2, "0 バイトのタグは落とす: {rows:?}");
        assert_eq!(rows[0].0, TAG_MIX_F32, "大きい順");
        assert_eq!(rows[1].0, TAG_WEIGHTS);
        let lines = table_lines("t", Some((100, 200)), &rows);
        assert!(lines[0].contains("dev used 100 MiB"), "{lines:?}");
        // 800 B は MiB に切り上げて 1 MiB。
        assert!(lines[0].contains("ledger 1 MiB (2 本)"), "{:?}", lines[0]);
        assert!(lines[0].contains("residual"), "{:?}", lines[0]);
        assert!(lines[1].contains(TAG_MIX_F32), "{lines:?}");
        assert!(lines[2].contains(TAG_WEIGHTS), "{lines:?}");
        assert!(lines[3].contains("sum"), "{lines:?}");
        assert!(lines[3].contains("1 MiB"), "{:?}", lines[3]);
    }

    /// 計測 OFF ではタグ別の内訳を作らない (合計だけは常に数える)。
    #[test]
    fn off_keeps_totals_but_no_rows() {
        let _g = fresh();
        set_force(Some(false));
        note_alloc(TAG_WEIGHTS, 100);
        assert!(ledger_rows().is_empty());
        assert_eq!(live_bytes(), 100, "予算用の合計は常時");
        set_force(None);
    }

    /// 表を出すタイミングは「1 本目の後」と「長い文脈の段ごとに 1 回」。
    #[test]
    fn table_prints_at_first_and_each_context_stage_once() {
        assert_eq!(
            print_decision(1, 20, false, false),
            Some(false),
            "1 本目は必ず"
        );
        assert_eq!(
            print_decision(2, 20, false, false),
            None,
            "短い 2 本目は出さない"
        );
        assert_eq!(
            print_decision(3, 3826, false, false),
            Some(false),
            "3.8k で 1 回"
        );
        assert_eq!(
            print_decision(4, 3900, true, false),
            None,
            "同じ段は出さない"
        );
        assert_eq!(
            print_decision(5, 14018, true, false),
            Some(true),
            "14k で 1 回"
        );
        assert_eq!(
            print_decision(7, 3072, true, true),
            None,
            "段 1 も 1 回だけ"
        );
        assert_eq!(
            print_decision(6, 14018, true, true),
            None,
            "2 回目以降は出さない"
        );
        // 14k に一気に飛んでも段 2 だけ 1 回。
        assert_eq!(print_decision(2, 14018, false, false), Some(true));
    }

    /// 表の印刷は計測 OFF では何もしない (パニックしないことも見る)。
    #[test]
    fn print_table_is_a_no_op_when_off() {
        let _g = fresh();
        set_force(Some(false));
        print_table("off", Some((1, 2)));
        request_end(10_000, 4096, Some((1, 2)));
        let _w = peak_window("off");
        note_alloc(TAG_WEIGHTS, 1 << 20);
        set_force(None);
    }

    /// task 248: ピークの窓は「合計が最大になった瞬間」を 1 枚だけ控える。
    #[test]
    fn peak_window_keeps_the_largest_live_total() {
        let _g = fresh();
        set_force(Some(true));
        let w = peak_window("t");
        note_alloc(TAG_WEIGHTS, 100);
        note_alloc(TAG_ARENA, 200);
        note_free(TAG_ARENA, 200);
        note_alloc(TAG_WEIGHTS, 50);
        assert_eq!(peak_test_live(), Some(300), "最大は 100 + 200");
        drop(w);
        // 窓を閉じた後は控えない。
        note_alloc(TAG_WEIGHTS, 10_000);
        assert_eq!(peak_test_live(), None);
        set_force(None);
    }

    #[test]
    fn table_without_device_still_prints_ledger() {
        let rows = vec![(TAG_ARENA, 1usize, 1 << 20)];
        let lines = table_lines("t", None, &rows);
        assert!(lines[0].contains("dev 不明"), "{lines:?}");
        assert!(lines[0].contains("ledger 1 MiB"), "{lines:?}");
    }

    #[test]
    fn card_cap_yields_to_other_residents() {
        let total = 32_110usize << 20;
        let reserve = 1024 << 20;
        // 他が 9 GiB 使っている: 22,000 MiB の要求はカード側で切られる。
        let others = 9 * 1024usize << 20;
        let cap = card_expert_cap(22_000 << 20, total, reserve, others);
        assert_eq!(cap, total - reserve - others);
        assert!(cap < (22_000 << 20), "env 予算より小さい");
        // 他が 3 GiB なら env 予算がそのまま通る。
        let cap2 = card_expert_cap(22_000 << 20, total, reserve, 3 * 1024usize << 20);
        assert_eq!(cap2, 22_000 << 20);
        // env 0 (無制限) でもカード側で必ず有限になる。
        let cap3 = card_expert_cap(0, total, reserve, others);
        assert_eq!(cap3, total - reserve - others);
        // 他が総量を超えても 0 で止まる (アンダーフローしない)。
        assert_eq!(card_expert_cap(0, total, reserve, total * 2), 0);
    }

    #[test]
    fn card_cap_from_free_keeps_the_reserve() {
        let reserve = 1024usize << 20;
        // 空きが余裕ちょうど: これ以上 expert を増やさない。
        assert_eq!(
            card_expert_cap_from_free(0, 10 << 30, reserve, reserve),
            10 << 30
        );
        // 空きが余裕より 2 GiB 多い: 2 GiB だけ増やせる。
        assert_eq!(
            card_expert_cap_from_free(0, 10 << 30, reserve + (2 << 30), reserve),
            (12 << 30)
        );
        // env が小さければ env。
        assert_eq!(
            card_expert_cap_from_free(22 << 30, 20 << 30, 8 << 30, reserve),
            22 << 30
        );
        // 空きが余裕を割っていても 0 で止まる (アンダーフローしない)。
        assert_eq!(card_expert_cap_from_free(0, 10 << 30, 0, reserve), 10 << 30);
    }

    /// task 248: fill on では env を下限として扱い、上限はカードの空きから引く。
    #[test]
    fn card_cap_fill_free_uses_the_whole_card() {
        let reserve = 1024usize << 20;
        let gb = 1usize << 30;
        // チャンクが 21.5 GiB ぶん確保済み (うち 0.5 GiB は空きスロット) で
        // 空きが 1.2 GiB。env 22,000 MiB でも 22.7 GiB まで使える。
        let live = 22 * gb;
        let free = reserve + gb / 8;
        let env = 22_000usize << 20;
        let capped = card_expert_cap_from_free(env, live, free, reserve);
        assert_eq!(capped, env, "off は従来どおり env が上限");
        let filled = card_expert_cap_from_free_with(env, live, free, reserve, true);
        assert_eq!(filled, live + free - reserve, "on は空きの分だけ増える");
        assert!(filled > capped, "fill で増えていない");
        // env が 0 のときは on/off とも同じ (カードの実情)。
        assert_eq!(
            card_expert_cap_from_free_with(0, live, free, reserve, false),
            filled
        );
        // 空きが余裕を割っていても live より下がらない。
        assert_eq!(
            card_expert_cap_from_free_with(env, live, 0, reserve, true),
            live
        );
    }

    /// task 248: `DENNO_EXPERT_FILL_FREE` の真偽表。
    #[test]
    fn fill_free_env_truth_table() {
        assert!(!parse_fill_free(None, false));
        assert!(parse_fill_free(None, true));
        for on in ["1", "on", "true", "yes"] {
            assert!(parse_fill_free(Some(on), false), "{on:?}");
        }
        for off in ["0", "off", "false", "no"] {
            assert!(!parse_fill_free(Some(off), true), "{off:?}");
        }
        assert!(parse_fill_free(Some("なにか"), true), "読めない値は既定");
    }

    #[test]
    fn card_budget_env_parsing() {
        assert!(parse_card_budget(None, true));
        assert!(!parse_card_budget(None, false));
        assert!(parse_card_budget(Some("1"), false));
        assert!(parse_card_budget(Some(" on "), false));
        assert!(!parse_card_budget(Some("0"), true));
        assert!(!parse_card_budget(Some("off"), true));
        assert!(parse_card_budget(Some("なにか"), true), "読めない値は既定");
    }

    #[test]
    fn mib_rounds_up() {
        assert_eq!(mib(0), 0);
        assert_eq!(mib(1), 1);
        assert_eq!(mib(1 << 20), 1);
        assert_eq!(mib((1 << 20) + 1), 2);
    }

    /// task 2222: ピークの 1 枚は**その瞬間のタグ別内訳**を保つ。
    ///
    /// 窓を閉じたときの現在値 (`ledger_rows`) とは別物であること、内訳の合計が
    /// 控えた合計 (`live`) に一致することを縛る。表の整形 (`peak_lines`) が
    /// `p.rows` を使うので、閉じた瞬間に解放済みのタグも表に残る。
    #[test]
    fn peak_snapshot_keeps_the_breakdown_of_the_peak() {
        let _g = fresh();
        set_force(Some(true));
        let w = peak_window("t");
        note_alloc(TAG_WEIGHTS, 100 << 20);
        note_alloc(TAG_ARENA, 200 << 20);
        // ピークを取った後に解放する (現在値は 100 MiB になる)。
        note_free(TAG_ARENA, 200 << 20);
        assert_eq!(live_bytes(), 100 << 20, "現在値は 100 MiB");

        let rows = peak_test_rows().expect("ピークが無い");
        let sum: usize = rows.iter().map(|(_, _, b)| *b).sum();
        assert_eq!(sum, 300 << 20, "控えた内訳の合計がピークの合計と違う");
        assert_eq!(peak_test_live(), Some(300 << 20));
        assert!(
            rows.iter()
                .any(|(t, _, b)| *t == TAG_ARENA && *b == 200 << 20),
            "解放済みのタグがピークの内訳から消えた: {rows:?}"
        );

        // 表の整形は控えた内訳を使う (現在値 100 ではなく 300 が出る)。
        let snap = PEAK.lock().ok().and_then(|g| g.clone());
        let snap = snap.expect("ピークが無い");
        let lines = peak_lines(&snap);
        assert!(lines[0].contains("300 MiB"), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains(TAG_ARENA)),
            "arena 行が表に無い: {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains(TAG_WEIGHTS)),
            "weights 行が表に無い: {lines:?}"
        );
        drop(w);
        assert_eq!(peak_test_live(), None, "窓を閉じたら控えは消える");
        set_force(None);
    }
}
