//! task 4306: `DENNO_PF_EXP_OVERLAP2` — 層 L の expert H2D を、同じ層の
//! ssm / full / mix の GPU 計算と重ねる。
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
    fn start() -> Result<Self> {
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
            .name("pf-preup".to_string())
            .spawn(move || {
                let _ = ctx.make_current();
                preup_worker(rx, handles, bounce_bytes, prog2, rec, es, htod);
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
    fn ensure_arena(&mut self, need: usize) -> Option<()> {
        if self.arena_bytes >= need {
            return Some(());
        }
        let free_mb = dev_mem_mb().map(|(f, _)| f).unwrap_or(0);
        let room = free_mb.saturating_sub(ARENA_RESERVE_MB) << 20;
        let mut want = need.min(room);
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
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (item.srcs[m] + off) as *const u8,
                            bounce[b] as *mut u8,
                            n,
                        );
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
    static ST: std::cell::RefCell<St> = std::cell::RefCell::new(St::default());
}

static N_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
thread_local! {
    /// このリクエストで前倒しを見送った最初の理由 (診断。1 行だけ出す)。
    static FIRST_WHY: std::cell::RefCell<Option<&'static str>> =
        const { std::cell::RefCell::new(None) };
}
static N_EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static N_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
pub(crate) fn pf_preup_submit(layer: usize, ne: usize, items: &[(u16, [&[u8]; 3])]) -> usize {
    if !overlap2_on() {
        return 0;
    }
    ST.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.disabled {
            return 0;
        }
        // 前の層の依頼が残っていれば先に完了させる (arena の上書き前に)。
        if let Some(p) = st.submitted {
            drop(st);
            pf_preup_ready(p);
            st = cell.borrow_mut();
            if st.disabled {
                return 0;
            }
        }
        // 少なくとも 1 本は通常経路へ残す (miss_total == 0 で層が落ちるのを防ぐ)。
        let cap_items = items.len().saturating_sub(1);
        if cap_items == 0 {
            return 0;
        }
        let budget = overlap2_budget_bytes();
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
            match Worker::start() {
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
        N_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        N_EXPERTS.fetch_add(take as u64, std::sync::atomic::Ordering::Relaxed);
        N_BYTES.fetch_add(total as u64, std::sync::atomic::Ordering::Relaxed);
        take
    })
}

/// 層 `layer` の前倒し転送が終わるのを待つ (冪等)。
pub(crate) fn pf_preup_ready(layer: usize) {
    ST.with(|cell| {
        let mut st = cell.borrow_mut();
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
                unsafe {
                    let _ = es(w.layer_ev);
                }
            }
        }
        st.submitted = None;
    })
}

/// (layer, expert) の arena ポインタ。無ければ `None`。
pub(crate) fn pf_preup_lookup(layer: usize, expert: u16) -> Option<[u64; 3]> {
    ST.with(|cell| {
        let st = cell.borrow();
        if st.map_layer != layer {
            return None;
        }
        st.map.get(expert as usize).copied().flatten()
    })
}

/// リクエスト終端で呼ぶ (arena とスレッドを返す)。
pub(crate) fn pf_preup_release() {
    let n = N_LAYERS.swap(0, std::sync::atomic::Ordering::Relaxed);
    let why = FIRST_WHY.with(|c| c.borrow_mut().take());
    if n == 0 {
        if let Some(w) = why {
            eprintln!("[pf-preup] 不発: {w}");
        }
    }
    if n > 0 {
        let e = N_EXPERTS.swap(0, std::sync::atomic::Ordering::Relaxed);
        let b = N_BYTES.swap(0, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "[pf-preup] layers={n} experts={e} MB={:.1} (位相 1 の裏で前倒しした分)",
            b as f64 / 1e6
        );
    }
    ST.with(|cell| {
        let mut st = cell.borrow_mut();
        *st = St::default();
    })
}

fn align_up(x: usize) -> usize {
    x.div_ceil(ALIGN) * ALIGN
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
