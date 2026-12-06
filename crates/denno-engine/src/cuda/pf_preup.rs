//! task 4306: `DENNO_PF_EXP_OVERLAP2` — 層 L の expert H2D を、同じ層の
//! ssm / full / mix の GPU 計算と重ねる。
//!
//! task 4411: `DENNO_PF_EXP_BG_DMA` — 同じ前倒しを**専用の背景 DMA ワーカー**
//! (スレッド名 `pf-bgdma`) で行い、窓の広さに関係なく全層で動かす。2 チャンク
//! の 3,826 トークンでは OVERLAP2 の窓 (残り 4 チャンク) を満たさず前倒しが
//! 0 MB になるので、その穴を埋めるための別エンジン。arena は要求ごとに
//! 1 個だけ (BG_DMA が on のときは OVERLAP2 は積まない) なので、常駐 VRAM は
//! 増えない。pinned バウンスは 2 枚 x 16 MiB をこのエンジン専用に持つ。
//!
//! # なぜ要るか (2026-12-05 の台帳)
//!
//! 既定モデル (flash-next-UD-IQ3_XXS) の 3,826 cold prefill は
//! `[q4ledger-pf] experts ... gpu_ms=82.2` に対し `[pf-host] up_wait=739.0 ms`
//! (壁 1,579 ms の 47%)。14k は `gpu_busy=2,667 ms` / `up_wait=1,391 ms`
//! (壁 4,291 ms の 32%)。つまり expert 段は **GPU が遊んで写しを待っている**。
//! 段の中に隠す先が無いので、同じ層の位相 1 (全チャンクの mix / attn / ssm) の
//! GPU 計算の裏へ写しを前倒しする。
//!
//! # 何をするか
//!
//! 層優先 prefill は 1 チャンク目の ffn mix が終わった時点で、そのチャンクの
//! routing が確定している。そこで選ばれた expert (VRAM 常駐を除く) の 3 行列を、
//! 専用の小さな pinned バウンス (2 枚 x 16 MiB = 32 MiB 以下、L3 に載る) 経由で
//! 専用の非ブロッキングストリームからデバイスの **preup arena** へ積む。
//! 残りのチャンクの attention / ssm が走っているあいだに転送が進む。
//!
//! expert 段 ([`crate::cuda::moe_experts_iq_pf_layer_stream_io`]) では、arena に
//! 載っている expert を `PfStreamEntry::dev` として渡す。すると通常のストリーム
//! 経路はそれを「常駐」として飛ばすので、**同じ expert を 2 度上げない**
//! (1 パス)。数値はバイト単位で同じ (同じファイル範囲を写すだけ)。
//!
//! 1 層ぶんの arena は高々 400 MiB 級。MoE が終わったら次の層で上書きする。

use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

use super::{dev_mem_mb, lib, shared_ctx, CUdeviceptr, CUevent, CUstream, DevBuffer, PinMem};

const NON_BLOCKING: u32 = 0x01;
const EV_DISABLE_TIMING: u32 = 0x02;

/// arena の 1 行列あたりの整列 (ストリーミングのステージングと同じ 256 B)。
const ALIGN: usize = 256;

/// バウンス 1 枚の既定 (2 枚で 32 MiB。Ryzen 9800X3D の L3 96 MiB に収める)。
const DEFAULT_BOUNCE_BYTES: usize = 16 << 20;

/// arena の上限 (1 層ぶん)。これを超える選択は先頭から切る。
const DEFAULT_ARENA_MB: usize = 256;

/// arena を確保するとき空き VRAM に残す余白。
const ARENA_RESERVE_MB: usize = 384;

/// `DENNO_PF_EXP_OVERLAP2`: 層 L の expert H2D を位相 1 の GPU 計算と重ねる。
/// **既定 off** (lab で Target を満たしたら on にする)。
pub const OVERLAP2_ENV: &str = "DENNO_PF_EXP_OVERLAP2";

/// [`OVERLAP2_ENV`] の既定 (lab t4306b で 14k cold -5.5%、up_wait -45%、
/// md5 SAME だったので on)。`DENNO_PF_EXP_OVERLAP2=0` で切り戻す。
pub const DEFAULT_OVERLAP2: bool = true;

/// `DENNO_PF_EXP_OVERLAP2_MB`: 1 層ぶんに前倒しする上限 (MiB、0 = 自動)。
pub const OVERLAP2_MB_ENV: &str = "DENNO_PF_EXP_OVERLAP2_MB";

/// `DENNO_PF_EXP_BG_DMA`: 前倒しの写しと非同期 H2D を**専用の背景ワーカー
/// スレッド**で行い、窓の広さ (残りチャンク数) に関係なく全層で動かす
/// (task 4411。**既定 off**、lab で採否を決める)。
///
/// OVERLAP2 との違いは 3 点だけ:
///
/// - 窓の下限 (`early_route_window_ok` = 残り 4 チャンク) を課さない。
///   2 チャンク prefill (3,826 tok) でも前倒しが動く。
/// - 1 層ぶんの上限を [`BG_DMA_MB_ENV`] (既定 16 MiB) にする。狭い窓では
///   256 MiB を積むと隠しきれず、位相 1 のホスト仕事と競合して負ける
///   (REPORT_P4326 の 48 / 96 / 256 MiB の掃引)。
/// - エンジン (arena / バウンス / ストリーム / イベント / ワーカースレッド) を
///   OVERLAP2 と分ける。**同時には積まない** (BG_DMA が on なら OVERLAP2 は
///   0 本を返す) ので、常駐 VRAM と pinned はどちらか一方ぶんしか増えない。
///
/// # 結果: **採らなかった** (lab t4411b / t4411c、`ADOPT: no`)
///
/// 機構は動いた (`[exp-pf-bgdma] layers=48 experts=370 MB=748.4 copy_s=0.09
/// enq_s=0.10 wait_s=0.00`、`wait_s=0` = 位相 1 の間に DMA が終わっている)。
/// しかし 1 層 16 MiB の上限では **その層の上げ量 (~425 MB) の 3.7%** しか
/// 前倒しできず、暖かい対 (on2 / base2) の壁は c2000 -1.2% / c8000 -0.8%
/// で採否の線 (5% / 4%) に届かない。上限を 64 MiB にすると前倒しは
/// 3.2 GB になり `up_MB` は 20,424 -> 17,917 MB と実際に減るが、
/// `up_wait` は 693.6 -> 705.4 ms で変わらない (移した写しが位相 1 の裏に
/// 隠れず、そのまま待ちになる)。c2000 の `up_wait` ~0.95 s は
/// `copy_s` (DDR 22-24 GB/s) とほぼ同じで、スレッドを分けても帯域は増えない。
/// OOM は depth8kaux で 0 件 (base の round 1 に 1 件だけ出て回復)。
pub const BG_DMA_ENV: &str = "DENNO_PF_EXP_BG_DMA";

/// [`BG_DMA_ENV`] の既定 (off。lab の A/B で採否を決める)。
pub const DEFAULT_BG_DMA: bool = false;

/// `DENNO_PF_EXP_BG_DMA_MB`: BG_DMA が 1 層ぶんに前倒しする上限 (MiB、0 = 16)。
pub const BG_DMA_MB_ENV: &str = "DENNO_PF_EXP_BG_DMA_MB";

/// [`BG_DMA_MB_ENV`] の既定 (16 MiB。2 チャンクの窓 9.5-15 ms に
/// 28 GB/s で 0.3-0.6 ms/層 ぶんは余裕で収まる大きさ)。
pub const DEFAULT_BG_DMA_MB: usize = 16;

/// ゲートの解釈 (純関数)。未設定は既定、明示的な偽値だけ切る。
pub fn overlap2_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") => DEFAULT_OVERLAP2,
        Some("0") | Some("off") | Some("false") | Some("no") => false,
        Some(_) => true,
    }
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn overlap2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| overlap2_from_value(std::env::var(OVERLAP2_ENV).ok().as_deref()))
}

/// [`BG_DMA_ENV`] の解釈 (純関数。リテラルの既定を持つ `bool_or` 形)。
pub fn bg_dma_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_BG_DMA)
}

/// BG_DMA が有効か (プロセスで 1 回だけ env を読む)。
pub fn bg_dma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bg_dma_from_value(std::env::var(BG_DMA_ENV).ok().as_deref()))
}

/// 1 層ぶんの上限 (バイト)。0 = 自動 ([`DEFAULT_ARENA_MB`])。
pub fn overlap2_mb_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse::<usize>().unwrap_or(0),
        _ => 0,
    }
}

fn overlap2_budget_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let mb =
        *V.get_or_init(|| overlap2_mb_from_value(std::env::var(OVERLAP2_MB_ENV).ok().as_deref()));
    let mb = if mb == 0 { DEFAULT_ARENA_MB } else { mb };
    mb.saturating_mul(1 << 20)
}

/// [`BG_DMA_MB_ENV`] の解釈 (純関数)。0 / 解析不能は既定。
pub fn bg_dma_mb_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) if !s.is_empty() => match s.parse::<usize>() {
            Ok(0) => DEFAULT_BG_DMA_MB,
            Ok(n) => n.min(DEFAULT_ARENA_MB),
            Err(_) => DEFAULT_BG_DMA_MB,
        },
        _ => DEFAULT_BG_DMA_MB,
    }
}

fn bg_dma_budget_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let mb = *V.get_or_init(|| bg_dma_mb_from_value(std::env::var(BG_DMA_MB_ENV).ok().as_deref()));
    mb.saturating_mul(1 << 20)
}

/// 前倒しのエンジン。arena / バウンス / ストリーム / ワーカーを分ける。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Engine {
    /// task 4306 の既定エンジン (窓の広い層だけ)。
    Overlap2,
    /// task 4411 の背景 DMA エンジン (全層)。
    BgDma,
}

impl Engine {
    fn idx(self) -> usize {
        match self {
            Engine::Overlap2 => 0,
            Engine::BgDma => 1,
        }
    }

    fn thread_name(self) -> &'static str {
        match self {
            Engine::Overlap2 => "pf-preup",
            Engine::BgDma => "pf-bgdma",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Engine::Overlap2 => "[pf-preup]",
            Engine::BgDma => "[exp-pf-bgdma]",
        }
    }

    fn budget(self) -> usize {
        match self {
            Engine::Overlap2 => overlap2_budget_bytes(),
            Engine::BgDma => bg_dma_budget_bytes(),
        }
    }
}

/// 実際に積むエンジンを選ぶ (純関数。BG_DMA が on なら OVERLAP2 は積まない)。
pub(crate) fn preup_engine(overlap2: bool, bg_dma: bool) -> Option<Engine> {
    if bg_dma {
        Some(Engine::BgDma)
    } else if overlap2 {
        Some(Engine::Overlap2)
    } else {
        None
    }
}

/// 1 件ぶんの依頼 (生ポインタで運ぶ)。
struct Item {
    dst: [u64; 3],
    lens: [usize; 3],
    srcs: [usize; 3],
}

/// 1 層ぶんの依頼。
struct Job {
    layer: usize,
    items: Vec<Item>,
}

// SAFETY: `srcs` はリクエストのあいだ有効な mmap の範囲で、計算スレッドは
// `preup_ready` でこの依頼の完了を待ってから層を進める。Drop で必ず join する。
unsafe impl Send for Job {}

/// 上げスレッドの進捗。
struct Prog {
    /// ここまで event を記録した層 (`None` = まだ)。
    recorded: Option<usize>,
    /// 落ちた理由 (あれば計算側も諦める)。
    err: Option<String>,
}

/// 上げスレッドへ渡す生ハンドル (Send は unsafe impl で宣言する)。
struct SendHandles {
    stream: CUstream,
    evs: [CUevent; 2],
    bounce: [*mut c_void; 2],
    layer_ev: CUevent,
}

// SAFETY: これらは GPU 文脈に属する不透明ハンドルで、上げスレッド 1 本だけが使う。
// 計算スレッドはイベントの同期だけを行う (CUDA の API はスレッド安全)。
unsafe impl Send for SendHandles {}

/// 上げスレッド + arena + バウンス。
struct Worker {
    tx: Option<Sender<Job>>,
    join: Option<std::thread::JoinHandle<()>>,
    arena: Option<DevBuffer>,
    arena_bytes: usize,
    stream: CUstream,
    evs: [CUevent; 2],
    #[allow(dead_code)]
    bounce: [Option<PinMem>; 2],
    #[allow(dead_code)]
    bounce_bytes: usize,
    layer_ev: CUevent,
    prog: Arc<(Mutex<Prog>, Condvar)>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        if let Ok(l) = lib() {
            unsafe {
                if let Some(f) = l.event_destroy {
                    for &e in self.evs.iter() {
                        if !e.is_null() {
                            let _ = f(e);
                        }
                    }
                    if !self.layer_ev.is_null() {
                        let _ = f(self.layer_ev);
                    }
                }
                if let Some(f) = l.stream_destroy {
                    if !self.stream.is_null() {
                        let _ = f(self.stream);
                    }
                }
            }
        }
        // arena / bounce は Drop で解放される。
    }
}

impl Worker {
    fn start(engine: Engine) -> Result<Self> {
        let ctx = shared_ctx().ok_or_else(|| anyhow::anyhow!("GPU 文脈が無い"))?;
        let l = lib()?;
        let (Some(create), Some(ec), Some(rec), Some(es)) = (
            l.stream_create,
            l.event_create,
            l.event_record,
            l.event_sync,
        ) else {
            bail!("stream/event の API が無い");
        };
        let htod = l.memcpy_htod_async;
        let mut stream: CUstream = std::ptr::null_mut();
        if unsafe { create(&mut stream, NON_BLOCKING) } != 0 {
            bail!("cuStreamCreate (preup) が失敗");
        }
        let mk = || -> Result<CUevent> {
            let mut ev: CUevent = std::ptr::null_mut();
            if unsafe { ec(&mut ev, EV_DISABLE_TIMING) } != 0 {
                bail!("cuEventCreate (preup) が失敗");
            }
            Ok(ev)
        };
        let evs = [mk()?, mk()?];
        let layer_ev = mk()?;
        let bounce_bytes = DEFAULT_BOUNCE_BYTES;
        let b0 = PinMem::alloc(bounce_bytes)?;
        let b1 = PinMem::alloc(bounce_bytes)?;
        let bptrs = [b0.ptr, b1.ptr];
        let handles = SendHandles {
            stream,
            evs,
            bounce: bptrs,
            layer_ev,
        };
        let prog = Arc::new((
            Mutex::new(Prog {
                recorded: None,
                err: None,
            }),
            Condvar::new(),
        ));
        let (tx, rx) = channel::<Job>();
        let prog2 = Arc::clone(&prog);
        let join = std::thread::Builder::new()
            .name(engine.thread_name().to_string())
            .spawn(move || {
                let _ = ctx.make_current();
                preup_worker(rx, handles, bounce_bytes, prog2, engine, rec, es, htod);
            })
            .ok();
        Ok(Worker {
            tx: Some(tx),
            join,
            arena: None,
            arena_bytes: 0,
            stream,
            evs,
            bounce: [Some(b0), Some(b1)],
            bounce_bytes,
            layer_ev,
            prog,
        })
    }

    /// arena を `need` バイト以上へ育てる (空き VRAM からだけ。expert を追い出さない)。
    ///
    /// task 4411: 確保の粒度は 16 MiB。`need` がそれ未満でも 16 MiB を取る
    /// (BG_DMA の 1 層ぶんは 16 MiB 上限なので、`need` が 15.9 MiB になると
    /// ここで必ず失敗し、前倒しが 1 層も動かなかった = lab t4411a の `不発: arena`)。
    fn ensure_arena(&mut self, need: usize) -> Option<()> {
        if self.arena_bytes >= need {
            return Some(());
        }
        let free_mb = dev_mem_mb().map(|(f, _)| f).unwrap_or(0);
        let room = free_mb.saturating_sub(ARENA_RESERVE_MB) << 20;
        let mut want = arena_alloc_bytes(need, room)?;
        while want >= (16 << 20) {
            if let Ok(ptr) = DevBuffer::raw_alloc(want) {
                crate::mem_audit::note_alloc(crate::mem_audit::TAG_PF_STAGE, want.max(1));
                self.arena = Some(DevBuffer {
                    ptr,
                    bytes: want,
                    owned: true,
                    tag: crate::mem_audit::TAG_PF_STAGE,
                });
                self.arena_bytes = want;
                return Some(());
            }
            want /= 2;
        }
        None
    }

    fn arena_ptr(&self) -> u64 {
        self.arena.as_ref().map(|b| b.ptr()).unwrap_or(0)
    }
}

/// 上げスレッドの本体。1 依頼 = 1 層。
#[allow(clippy::too_many_arguments)]
fn preup_worker(
    rx: Receiver<Job>,
    handles: SendHandles,
    bounce_bytes: usize,
    prog: Arc<(Mutex<Prog>, Condvar)>,
    engine: Engine,
    rec: unsafe extern "C" fn(CUevent, CUstream) -> i32,
    es: unsafe extern "C" fn(CUevent) -> i32,
    htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> i32,
) {
    let SendHandles {
        stream,
        evs,
        bounce,
        layer_ev,
    } = handles;
    let mut used = [false; 2];
    let mut idx = 0usize;
    while let Ok(job) = rx.recv() {
        let mut bad: Option<String> = None;
        // task 4411: ホスト写しと DMA 積みを別々に数える (PCIe / ホストの切り分け)。
        let mut copy_ns = 0u64;
        let mut enq_ns = 0u64;
        'outer: for item in &job.items {
            for m in 0..3 {
                let len = item.lens[m];
                let mut off = 0usize;
                while off < len {
                    let n = (len - off).min(bounce_bytes);
                    let b = idx % 2;
                    if used[b] && unsafe { es(evs[b]) } != 0 {
                        bad = Some("cuEventSynchronize (preup bounce)".to_string());
                        break 'outer;
                    }
                    let t_copy = std::time::Instant::now();
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (item.srcs[m] + off) as *const u8,
                            bounce[b] as *mut u8,
                            n,
                        );
                    }
                    copy_ns = copy_ns.saturating_add(t_copy.elapsed().as_nanos() as u64);
                    let t_enq = std::time::Instant::now();
                    unsafe {
                        if htod(
                            item.dst[m] + off as u64,
                            bounce[b] as *const c_void,
                            n,
                            stream,
                        ) != 0
                        {
                            bad = Some("cuMemcpyHtoDAsync (preup)".to_string());
                            break 'outer;
                        }
                        if rec(evs[b], stream) != 0 {
                            bad = Some("cuEventRecord (preup bounce)".to_string());
                            break 'outer;
                        }
                    }
                    enq_ns = enq_ns.saturating_add(t_enq.elapsed().as_nanos() as u64);
                    used[b] = true;
                    idx += 1;
                    off += n;
                }
            }
        }
        if bad.is_none() {
            unsafe {
                if rec(layer_ev, stream) != 0 {
                    bad = Some("cuEventRecord (preup layer)".to_string());
                }
            }
        }
        COPY_NS[engine.idx()].fetch_add(copy_ns, Ordering::Relaxed);
        ENQ_NS[engine.idx()].fetch_add(enq_ns, Ordering::Relaxed);
        let (m, cv) = &*prog;
        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
        if bad.is_some() && g.err.is_none() {
            g.err = bad;
        }
        g.recorded = Some(job.layer);
        cv.notify_all();
    }
}

struct St {
    worker: Option<Worker>,
    /// 現在 arena に載っている層の expert -> 3 ポインタ。
    map: Vec<Option<[u64; 3]>>,
    map_layer: usize,
    /// まだ `preup_ready` していない層。
    submitted: Option<usize>,
    /// 一度でも失敗したら以後やらない。
    disabled: bool,
}

impl Default for St {
    fn default() -> Self {
        St {
            worker: None,
            map: Vec::new(),
            map_layer: usize::MAX,
            submitted: None,
            disabled: false,
        }
    }
}

thread_local! {
    /// task 4306 のエンジン (窓の広い層)。
    static ST: std::cell::RefCell<St> = std::cell::RefCell::new(St::default());
    /// task 4411 の背景 DMA エンジン (全層)。
    static BG_ST: std::cell::RefCell<St> = std::cell::RefCell::new(St::default());
}

/// エンジンごとの置き場を触る。
fn with_st<T>(engine: Engine, f: impl FnOnce(&mut St) -> T) -> T {
    match engine {
        Engine::Overlap2 => ST.with(|c| f(&mut c.borrow_mut())),
        Engine::BgDma => BG_ST.with(|c| f(&mut c.borrow_mut())),
    }
}

/// (層, 専門家, バイト, 写し ns, 積み ns, 待ち ns) の累計 (エンジン別)。
static N_LAYERS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static N_EXPERTS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static N_BYTES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static COPY_NS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static ENQ_NS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static WAIT_NS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

thread_local! {
    /// このリクエストで前倒しを見送った最初の理由 (診断。1 行だけ出す)。
    static FIRST_WHY: std::cell::RefCell<Option<&'static str>> =
        const { std::cell::RefCell::new(None) };
}

/// 前倒しを見送った理由を控える (最初の 1 つだけ。リクエスト終端で 1 行)。
pub(crate) fn pf_preup_note_skip(why: &'static str) {
    FIRST_WHY.with(|c| {
        let mut s = c.borrow_mut();
        if s.is_none() {
            *s = Some(why);
        }
    });
}

/// この層の expert 群を arena へ前倒しで積む。`items` は expert 昇順。
/// 戻り値は積んだ本数。
///
/// task 4411: 積む先のエンジンは [`preup_engine`] が選ぶ (BG_DMA が on なら
/// そちら。両方 on でも二重には積まない)。
pub(crate) fn pf_preup_submit(layer: usize, ne: usize, items: &[(u16, [&[u8]; 3])]) -> usize {
    match preup_engine(overlap2_on(), bg_dma_on()) {
        Some(engine) => submit_in(engine, layer, ne, items),
        None => 0,
    }
}

/// エンジン `engine` の arena へ 1 層ぶんを積む。
fn submit_in(engine: Engine, layer: usize, ne: usize, items: &[(u16, [&[u8]; 3])]) -> usize {
    // 前の層の依頼が残っていれば先に完了させる (arena の上書き前に)。
    let pending = with_st(engine, |st| st.submitted);
    if let Some(p) = pending {
        ready_in(engine, p);
    }
    let budget = engine.budget();
    with_st(engine, |st| {
        if st.disabled {
            return 0;
        }
        // 少なくとも 1 本は通常経路へ残す (miss_total == 0 で層が落ちるのを防ぐ)。
        let cap_items = items.len().saturating_sub(1);
        if cap_items == 0 {
            return 0;
        }
        // 位相 1 のあいだプールが作業域を借りているので、空き VRAM は少ない。
        // 予算と「空き - 余白」の小さい方に切り、層ごとに先頭から詰める。
        let free_mb = dev_mem_mb().map(|(f, _)| f).unwrap_or(0);
        let room = free_mb.saturating_sub(ARENA_RESERVE_MB) << 20;
        let cap = budget.min(room);
        if cap < (16 << 20) {
            pf_preup_note_skip("vram");
            return 0;
        }
        // 整列込みのバイト数を先に数え、上限で切る。
        let mut total = 0usize;
        let mut take = 0usize;
        for (_, mats) in items.iter().take(cap_items) {
            let one: usize = mats.iter().map(|b| align_up(b.len())).sum();
            if total + one > cap {
                break;
            }
            total += one;
            take += 1;
        }
        if take == 0 {
            pf_preup_note_skip("cap");
            return 0;
        }
        if st.worker.is_none() {
            match Worker::start(engine) {
                Ok(w) => st.worker = Some(w),
                Err(_) => {
                    st.disabled = true;
                    return 0;
                }
            }
        }
        let base = {
            let w = st.worker.as_mut().expect("確保済み");
            match w.ensure_arena(total) {
                // 空き VRAM が足りず小さい arena しか取れないときは、はみ出す
                // 書き込みをしないよう前倒し自体をやめる。
                Some(()) if w.arena_bytes >= total => Some(w.arena_ptr()),
                _ => None,
            }
        };
        let Some(base) = base.filter(|b| *b != 0) else {
            // この層は前倒ししないだけ (次の層でまた試す)。
            pf_preup_note_skip("arena");
            return 0;
        };
        if st.map.len() < ne {
            st.map.resize(ne, None);
        }
        for v in st.map.iter_mut() {
            *v = None;
        }
        st.map_layer = layer;
        let mut off = 0usize;
        let mut job_items = Vec::with_capacity(take);
        for (ei, mats) in items.iter().take(take) {
            let mut dst = [0u64; 3];
            let mut lens = [0usize; 3];
            let mut srcs = [0usize; 3];
            for m in 0..3 {
                let b = mats[m];
                lens[m] = b.len();
                srcs[m] = b.as_ptr() as usize;
                dst[m] = base + off as u64;
                off += align_up(b.len());
            }
            st.map[*ei as usize] = Some(dst);
            job_items.push(Item { dst, lens, srcs });
        }
        let job = Job {
            layer,
            items: job_items,
        };
        let ok = st
            .worker
            .as_ref()
            .and_then(|w| w.tx.as_ref())
            .map(|tx| tx.send(job).is_ok())
            .unwrap_or(false);
        if !ok {
            st.disabled = true;
            return 0;
        }
        st.submitted = Some(layer);
        N_LAYERS[engine.idx()].fetch_add(1, Ordering::Relaxed);
        N_EXPERTS[engine.idx()].fetch_add(take as u64, Ordering::Relaxed);
        N_BYTES[engine.idx()].fetch_add(total as u64, Ordering::Relaxed);
        take
    })
}

/// 層 `layer` の前倒し転送が終わるのを待つ (冪等。両エンジン)。
pub(crate) fn pf_preup_ready(layer: usize) {
    ready_in(Engine::Overlap2, layer);
    ready_in(Engine::BgDma, layer);
}

/// エンジン `engine` の層 `layer` の転送完了を待つ (冪等)。
fn ready_in(engine: Engine, layer: usize) {
    with_st(engine, |st| {
        if st.submitted != Some(layer) {
            return;
        }
        let Some(w) = st.worker.as_ref() else {
            st.submitted = None;
            return;
        };
        let (m, cv) = &*w.prog;
        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if g.recorded == Some(layer) || g.err.is_some() {
                break;
            }
            let dead = w.join.as_ref().map(|j| j.is_finished()).unwrap_or(true);
            if dead {
                g.err = Some("preup スレッドが終わった".to_string());
                break;
            }
            let (g2, _) = cv
                .wait_timeout(g, std::time::Duration::from_millis(200))
                .unwrap_or_else(|e| e.into_inner());
            g = g2;
        }
        let failed = g.err.is_some();
        drop(g);
        if failed {
            st.disabled = true;
            st.submitted = None;
            return;
        }
        // 記録は済んだ。DMA の完了をホストで待つ (位相 1 の間に終わっていれば 0)。
        if let Ok(l) = lib() {
            if let Some(es) = l.event_sync {
                let t = std::time::Instant::now();
                unsafe {
                    let _ = es(w.layer_ev);
                }
                WAIT_NS[engine.idx()].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        st.submitted = None;
    });
}

/// (layer, expert) の arena ポインタ。無ければ `None`。
///
/// BG_DMA が on のときは BG_DMA の arena を先に見る (同じ層を二重に積まない)。
pub(crate) fn pf_preup_lookup(layer: usize, expert: u16) -> Option<[u64; 3]> {
    let order: [Engine; 2] = if bg_dma_on() {
        [Engine::BgDma, Engine::Overlap2]
    } else {
        [Engine::Overlap2, Engine::BgDma]
    };
    for e in order {
        let got = with_st(e, |st| {
            if st.map_layer != layer {
                return None;
            }
            st.map.get(expert as usize).copied().flatten()
        });
        if got.is_some() {
            return got;
        }
    }
    None
}

/// 診断: エンジン別の (層, 専門家, バイト) 累計。テストと実機のログ用。
pub(crate) fn preup_counts(engine: Engine) -> (u64, u64, u64) {
    let i = engine.idx();
    (
        N_LAYERS[i].load(Ordering::Relaxed),
        N_EXPERTS[i].load(Ordering::Relaxed),
        N_BYTES[i].load(Ordering::Relaxed),
    )
}

/// リクエスト終端で呼ぶ (arena とスレッドを返す)。
pub(crate) fn pf_preup_release() {
    let why = FIRST_WHY.with(|c| c.borrow_mut().take());
    let total: u64 = [Engine::Overlap2, Engine::BgDma]
        .iter()
        .map(|e| preup_counts(*e).0)
        .sum();
    if total == 0 {
        if let Some(w) = why {
            eprintln!("[pf-preup] 不発: {w}");
        }
    }
    for engine in [Engine::Overlap2, Engine::BgDma] {
        let i = engine.idx();
        let (n, e, b) = preup_counts(engine);
        if n == 0 {
            continue;
        }
        let copy_s = COPY_NS[i].swap(0, Ordering::Relaxed) as f64 / 1e9;
        let enq_s = ENQ_NS[i].swap(0, Ordering::Relaxed) as f64 / 1e9;
        let wait_s = WAIT_NS[i].swap(0, Ordering::Relaxed) as f64 / 1e9;
        N_LAYERS[i].store(0, Ordering::Relaxed);
        N_EXPERTS[i].store(0, Ordering::Relaxed);
        N_BYTES[i].store(0, Ordering::Relaxed);
        eprintln!(
            "{} layers={n} experts={e} MB={:.1} copy_s={copy_s:.2} enq_s={enq_s:.2} wait_s={wait_s:.2} (位相 1 の裏で前倒しした分)",
            engine.label(),
            b as f64 / 1e6
        );
    }
    ST.with(|cell| *cell.borrow_mut() = St::default());
    BG_ST.with(|cell| *cell.borrow_mut() = St::default());
}

fn align_up(x: usize) -> usize {
    x.div_ceil(ALIGN) * ALIGN
}

/// arena に確保する最初のバイト数 (純関数)。
///
/// 確保の粒度は 16 MiB。`need` がそれ未満でも 16 MiB を取る (BG_DMA の
/// 1 層ぶんは 16 MiB 上限なので、`need` = 15.9 MiB で必ず失敗していた)。
/// 空きが 16 MiB に満たなければ `None` (この層は前倒ししない)。
fn arena_alloc_bytes(need: usize, room: usize) -> Option<usize> {
    if need == 0 || room < (16 << 20) {
        return None;
    }
    Some(need.max(16 << 20).min(room))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_parses_values() {
        assert_eq!(overlap2_from_value(None), DEFAULT_OVERLAP2);
        assert!(
            DEFAULT_OVERLAP2,
            "既定 off に戻っている (lab t4306b で採った)"
        );
        assert!(!overlap2_from_value(Some("0")));
        assert!(!overlap2_from_value(Some("off")));
        assert!(overlap2_from_value(Some("1")));
        assert!(overlap2_from_value(Some("on")));
    }

    #[test]
    fn bg_dma_gate_defaults_off() {
        assert!(!DEFAULT_BG_DMA);
        assert!(!bg_dma_from_value(None));
        assert!(!bg_dma_from_value(Some("")));
        assert!(!bg_dma_from_value(Some("0")));
        assert!(!bg_dma_from_value(Some("off")));
        assert!(bg_dma_from_value(Some("1")));
        assert!(bg_dma_from_value(Some("on")));
        assert_eq!(BG_DMA_ENV, "DENNO_PF_EXP_BG_DMA");
        assert_eq!(BG_DMA_MB_ENV, "DENNO_PF_EXP_BG_DMA_MB");
    }

    #[test]
    fn bg_dma_budget_is_bounded() {
        assert_eq!(bg_dma_mb_from_value(None), DEFAULT_BG_DMA_MB);
        assert_eq!(bg_dma_mb_from_value(Some("")), DEFAULT_BG_DMA_MB);
        assert_eq!(bg_dma_mb_from_value(Some("0")), DEFAULT_BG_DMA_MB);
        assert_eq!(bg_dma_mb_from_value(Some("24")), 24);
        assert_eq!(bg_dma_mb_from_value(Some("x")), DEFAULT_BG_DMA_MB);
        assert_eq!(bg_dma_mb_from_value(Some("99999")), DEFAULT_ARENA_MB);
    }

    #[test]
    fn bg_dma_takes_precedence_over_overlap2() {
        assert_eq!(preup_engine(false, false), None);
        assert_eq!(preup_engine(true, false), Some(Engine::Overlap2));
        assert_eq!(preup_engine(false, true), Some(Engine::BgDma));
        assert_eq!(
            preup_engine(true, true),
            Some(Engine::BgDma),
            "両方 on のときは BG_DMA だけが積む (arena を 2 個持たない)"
        );
    }

    #[test]
    fn engine_labels_and_indices_are_distinct() {
        assert_ne!(Engine::Overlap2.idx(), Engine::BgDma.idx());
        assert_ne!(Engine::Overlap2.label(), Engine::BgDma.label());
        assert_ne!(Engine::Overlap2.thread_name(), Engine::BgDma.thread_name());
        assert_eq!(Engine::BgDma.label(), "[exp-pf-bgdma]");
    }

    #[test]
    fn arena_alloc_floors_at_16_mib() {
        const MIB: usize = 1 << 20;
        // BG_DMA の 15.9 MiB 要求も 16 MiB で取る (lab t4411a の不発の原因)。
        assert_eq!(
            arena_alloc_bytes(15 * MIB + MIB / 2, 100 * MIB),
            Some(16 * MIB)
        );
        assert_eq!(arena_alloc_bytes(1 * MIB, 100 * MIB), Some(16 * MIB));
        assert_eq!(arena_alloc_bytes(32 * MIB, 100 * MIB), Some(32 * MIB));
        // 空きが 16 MiB 未満なら取らない / 要求 0 も取らない。
        assert_eq!(arena_alloc_bytes(4 * MIB, 8 * MIB), None);
        assert_eq!(arena_alloc_bytes(0, 100 * MIB), None);
        // 空きが要求より小さいときは空きに合わせる (呼び出し側が arena_bytes で弾く)。
        assert_eq!(arena_alloc_bytes(64 * MIB, 20 * MIB), Some(20 * MIB));
    }

    #[test]
    fn mb_parse() {
        assert_eq!(overlap2_mb_from_value(None), 0);
        assert_eq!(overlap2_mb_from_value(Some("")), 0);
        assert_eq!(overlap2_mb_from_value(Some("512")), 512);
        assert_eq!(overlap2_mb_from_value(Some("x")), 0);
    }

    #[test]
    fn align_is_256() {
        assert_eq!(align_up(0), 0);
        assert_eq!(align_up(1), 256);
        assert_eq!(align_up(256), 256);
        assert_eq!(align_up(257), 512);
    }
}
