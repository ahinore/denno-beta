//! task 4385: decode の full attention 12 層の起動列を CUDA Graph で畳む
//! (`DENNO_DEC_FULL_GRAPH`、既定 off)。
//!
//! 背景 (task 4385、P4272 の ssm graph の横展開):
//! `full` 段 (12 層) は 1 層あたり
//!   qkv GEMV (最大 3 本) -> q/k 正規化 + RoPE -> KV ミラー 1 行 (D2D 2 本)
//!   -> attention (2 本) -> 出力ゲート -> 出力投影 GEMV -> D2H 2 本 + 同期
//! を撃つ。このうち **同期を挟まない連続起動** を 2 つの区間に分けて
//! それぞれ 1 発の `cuGraphLaunch` にする:
//!
//! - 区間 PRE  : qkv GEMV (単位ごと) + q/k 正規化 + RoPE
//! - 区間 POST : attention + combine + 出力ゲート + 出力投影
//!
//! 間の KV ミラー追記 (D2D) は区間の外 (Direct) に置く。D2D の宛先は行番号で
//! 決まるので、グラフに入れると毎トークン `cuGraphExecMemcpyNodeSetParams` が
//! 要る (得より損が大きい)。
//!
//! ## 動的な引数の扱い (ssm との違い)
//!
//! ssm (P4272) は 1 トークン = 1 行で、層の起動列の引数が全ポインタ固定だった。
//! full attention は文脈長 `len` と位置 `pos` で次の引数が毎トークン変わる:
//!
//! - q/k 正規化 + RoPE の `cs` (cos/sin 表。pos で変わる)
//! - attention の `t` (= len)・分割数・K/V ミラー行のポインタ
//! - combine の分割数と部分和バッファ
//!
//! そこで区間ごとに「動的な起動の範囲」(`lo..hi`) を持ち、**再生のたびに
//! その範囲のノードだけ `cuGraphExecKernelNodeSetParams` で引数を差し替える**。
//! 引数の配列は呼び出し側が `cuLaunchKernel` に渡すものと同一
//! (`ctx.launch_async` の `args`) なので、値のコピーもサイズの知識も要らない。
//! 差し替えは 1 層あたり 2-3 回で、起動 8 本を消すのと引き換えになる。
//!
//! ## 安全則 (P4272 と同じ)
//!
//! - 取得するシンボルは全部 **任意**。無い/古い driver では静かに Direct。
//! - 捕獲は 2 回目以降 (重みの初回 H2D と scratch の確保を済ませてから)。
//! - 指紋 (重み・scratch・形・分岐) が変わったら捕獲し直す。
//! - 捕獲に失敗したら以後 Direct (半端な再生をしない)。
//! - ノードの並びは捕獲時の記録と突き合わせて検証する。1 つでも食い違えば
//!   その回はグラフを 1 回再生して値を正しくしたうえで、機能ごと止める。
//!
//! 数値: カーネル・引数・発行順は 1 つも変えない (同じ起動をまとめるだけ)。

use super::*;
use crate::cuda::dec_graph::{CUgraph, CUgraphExec};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

/// `DENNO_DEC_FULL_GRAPH`: full attention 層の起動列をグラフに畳む。
pub(crate) const ENV: &str = "DENNO_DEC_FULL_GRAPH";

/// 既定。lab の結果で決める (このタスクでは既定 off から始める)。
pub(crate) const DEFAULT_ON: bool = false;

/// `cuGraphGetNodes` / `cuGraphKernelNodeGetParams` が使うノードハンドル。
pub(crate) type CUgraphNode = *mut c_void;

/// `CUDA_KERNEL_NODE_PARAMS` (v1 の並び)。
///
/// 先頭は `CUfunction func`、続いて grid/block の 3 つずつ、`sharedMemBytes`、
/// `kernelParams`、`extra`。`kernelParams` は `cuLaunchKernel` に渡す配列と
/// 同じ形 (各要素が引数の値へのポインタ)。
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct KernelNodeParams {
    pub func: CUfunction,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shmem: u32,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    /// 予備。driver が新しい版の構造体 (v2) を書いてもはみ出さないようにする。
    /// こちらが読むのは上の v1 の並びだけ。
    pub _pad: [u64; 8],
}

impl KernelNodeParams {
    const fn empty() -> Self {
        Self {
            func: std::ptr::null_mut(),
            grid: [0; 3],
            block: [0; 3],
            shmem: 0,
            kernel_params: std::ptr::null_mut(),
            extra: std::ptr::null_mut(),
            _pad: [0; 8],
        }
    }
}

pub(crate) type FnCuGraphGetNodes =
    unsafe extern "C" fn(CUgraph, *mut CUgraphNode, *mut usize) -> CUresult;
pub(crate) type FnCuGraphKernelNodeGetParams =
    unsafe extern "C" fn(CUgraphNode, *mut KernelNodeParams) -> CUresult;
pub(crate) type FnCuGraphExecKernelNodeSetParams =
    unsafe extern "C" fn(CUgraphExec, CUgraphNode, *const KernelNodeParams) -> CUresult;

/// env の解釈 (純関数)。明示的な真値だけ on。
pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1") | Some("on") | Some("true") | Some("yes") => true,
        Some(_) => false,
        None => DEFAULT_ON,
    }
}

/// ゲートが on か (プロセスで 1 回だけ env を読む)。
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var(ENV).ok().as_deref()))
}

/// このビルド + driver でノード差し替えまで含めて使えるか。
pub(crate) fn graph_available() -> bool {
    let Ok(lib) = lib() else {
        return false;
    };
    dec_graph::graph_available()
        && lib.graph_get_nodes.is_some()
        && lib.graph_kernel_node_get_params.is_some()
        && lib.graph_exec_kernel_node_set_params.is_some()
}

/// ゲート on かつシンボルが揃っているか (プロセスで 1 回だけ)。
pub(crate) fn usable() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| enabled() && graph_available())
}

/// 捕獲した回数 (診断 `[dec-full-graph]`)。
pub(crate) static CAPTURES: AtomicU64 = AtomicU64::new(0);
/// 再生した回数。
pub(crate) static REPLAYS: AtomicU64 = AtomicU64::new(0);
/// 従来の起動へ落ちた回数。
pub(crate) static FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// 引数を差し替えたノードの回数 (1 トークンあたりの SetParams 本数)。
pub(crate) static SETPARAMS: AtomicU64 = AtomicU64::new(0);

/// 1 起動ぶんの署名 (捕獲時の並びを再生時に突き合わせる)。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Sig {
    pub func: usize,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shmem: u32,
}

impl Sig {
    fn of(f: CUfunction, grid: (u32, u32, u32), block: (u32, u32, u32), shmem: u32) -> Self {
        Self {
            func: f as usize,
            grid: [grid.0, grid.1, grid.2],
            block: [block.0, block.1, block.2],
            shmem,
        }
    }
}

/// 1 区間ぶんのグラフと、捕獲したときの指紋・並び。
///
/// `graph` は**生かしたまま持つ**。`cuGraphExecKernelNodeSetParams` に渡す
/// ノードハンドルは「実体化に使ったグラフ」のメモリを指すので、グラフを壊すと
/// ハンドルが無効になり差し替えが CUDA_ERROR_INVALID_VALUE で落ちる (lab t4385a)。
struct Slot {
    exec: dec_graph::GraphExec,
    graph: CUgraph,
    nodes: Vec<CUgraphNode>,
    sig: Vec<Sig>,
    key: Vec<u64>,
    /// 動的な起動の範囲 `lo..hi` (再生のたびに引数を差し替える)。
    dyn_lo: usize,
    dyn_hi: usize,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if self.graph.is_null() {
            return;
        }
        if let Ok(lib) = lib() {
            unsafe {
                if let Some(gd) = lib.graph_destroy {
                    let _ = gd(self.graph);
                }
            }
        }
        self.graph = std::ptr::null_mut();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Action {
    Direct,
    Capture,
    Replay,
}

// 0 = 区間の外 / 1 = 捕獲中 / 2 = 再生中
thread_local! {
    static MODE: Cell<u8> = const { Cell::new(0) };
    static CUR_IDX: Cell<usize> = const { Cell::new(0) };
    static CUR_LO: Cell<usize> = const { Cell::new(0) };
    static CUR_HI: Cell<usize> = const { Cell::new(0) };
    static CUR_SLOT: Cell<usize> = const { Cell::new(0) };
    static CAP_SIG: RefCell<Vec<Sig>> = const { RefCell::new(Vec::new()) };
    static SLOTS: RefCell<Vec<Option<Slot>>> = const { RefCell::new(Vec::new()) };
    static SEEN: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    /// このスレッドではもう捕獲しない (捕獲/再生/検証のどれかに失敗した)。
    static FAILED: Cell<bool> = const { Cell::new(false) };
}

/// 捕獲を 2 回目以降に許す (初回は重みの初回 H2D と scratch の確保がある)。
pub(crate) fn may_capture(seen: u32) -> bool {
    seen >= 1
}

fn bump_seen(idx: usize) -> u32 {
    SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() <= idx {
            s.resize(idx + 1, 0);
        }
        let v = s[idx];
        s[idx] = v.saturating_add(1);
        v
    })
}

fn reset_seen(idx: usize) {
    SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() <= idx {
            s.resize(idx + 1, 0);
        }
        s[idx] = 0;
    });
}

/// スロットの状態 (0 = グラフ無し / 1 = 指紋一致 / 2 = 指紋不一致)。
fn slot_state(idx: usize, key: &[u64]) -> u8 {
    SLOTS.with(|s| {
        let s = s.borrow();
        match s.get(idx) {
            Some(Some(slot)) if slot.key == key => 1,
            Some(Some(_)) => 2,
            _ => 0,
        }
    })
}

fn drop_slot(idx: usize) {
    SLOTS.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() > idx {
            s[idx] = None;
        }
    });
    reset_seen(idx);
}

/// この回に何をするか (純関数)。
pub(crate) fn plan(state: u8, seen: u32) -> Action {
    match state {
        1 => Action::Replay,
        2 => Action::Direct,
        _ => {
            if may_capture(seen) {
                Action::Capture
            } else {
                Action::Direct
            }
        }
    }
}

/// 捕獲/再生に失敗した回を数え、このスレッドではもう試さない。
pub(crate) fn note_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    FAILED.with(|c| c.set(true));
}

pub(crate) fn failed() -> bool {
    FAILED.with(|c| c.get())
}

/// 積算を 0 に戻す。
pub(crate) fn stats_reset() {
    CAPTURES.store(0, Ordering::Relaxed);
    REPLAYS.store(0, Ordering::Relaxed);
    FALLBACKS.store(0, Ordering::Relaxed);
    SETPARAMS.store(0, Ordering::Relaxed);
}

/// 1 行 (`DENNO_DEC_FULL_GRAPH=1` のときだけ。1 回も通らなければ `None`)。
pub(crate) fn stats_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let c = CAPTURES.load(Ordering::Relaxed);
    let r = REPLAYS.load(Ordering::Relaxed);
    let f = FALLBACKS.load(Ordering::Relaxed);
    let s = SETPARAMS.load(Ordering::Relaxed);
    if c == 0 && r == 0 && f == 0 {
        return None;
    }
    Some(format!(
        "[dec-full-graph] captures={c} replays={r} fallbacks={f} setparams={s}"
    ))
}

/// 1 区間ぶんの状態。Drop でモードを必ず戻す (失敗経路で区間を抜けても
/// 次の区間が Direct で走る)。
pub(crate) struct Segment {
    slot: usize,
    action: Action,
    cap: Option<dec_graph::Capture>,
    finished: bool,
}

impl Segment {
    /// 区間に入る。`key` は指紋、`dyn_lo..dyn_hi` は再生時に引数を差し替える
    /// 起動の範囲 (区間内の通し番号)。
    pub(crate) fn begin(slot: usize, key: &[u64], dyn_lo: usize, dyn_hi: usize) -> Self {
        let mut action = Action::Direct;
        // 計測中 (kprof / tline) は捕獲しない (イベント記録が捕獲に混ざる)。
        if usable() && !failed() && !dec_graph::suppressed() && !crate::cuda::dec_profiler_busy() {
            let state = slot_state(slot, key);
            if state == 2 {
                drop_slot(slot);
            }
            action = plan(state, bump_seen(slot));
        }
        if action != Action::Direct {
            CUR_IDX.with(|c| c.set(0));
            CUR_SLOT.with(|c| c.set(slot));
            CUR_LO.with(|c| c.set(dyn_lo));
            CUR_HI.with(|c| c.set(dyn_hi));
            CAP_SIG.with(|c| c.borrow_mut().clear());
            CUR_KEY.with(|c| *c.borrow_mut() = key.to_vec());
            MODE.with(|c| c.set(if action == Action::Capture { 1 } else { 2 }));
        }
        Self {
            slot,
            action,
            cap: None,
            finished: false,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn action(&self) -> Action {
        self.action
    }

    /// 何もしない区間 (ゲート off / 形が合わない回)。
    pub(crate) fn direct() -> Self {
        Self {
            slot: 0,
            action: Action::Direct,
            cap: None,
            finished: false,
        }
    }

    /// 捕獲用のストリームを作って捕獲を始める。失敗したら Direct に切り替える
    /// (この回の起動はそのまま本番のストリームへ流れる)。
    pub(crate) fn start_capture(&mut self) {
        if self.action != Action::Capture {
            return;
        }
        match dec_graph::Capture::begin() {
            Ok(c) => self.cap = Some(c),
            Err(_) => {
                MODE.with(|c| c.set(0));
                self.action = Action::Direct;
                note_fallback();
            }
        }
    }

    /// 区間を閉じる。捕獲なら実体化して 1 回再生し、再生ならグラフを撃つ。
    pub(crate) fn finish(mut self) -> Result<()> {
        self.finished = true;
        MODE.with(|c| c.set(0));
        match self.action {
            Action::Direct => Ok(()),
            Action::Capture => {
                let Some(cap) = self.cap.take() else {
                    return Ok(());
                };
                let sigs = CAP_SIG.with(|c| c.borrow().clone());
                let key = CUR_KEY.with(|c| c.borrow().clone());
                finish_capture(self.slot, &key, &sigs, cap)
            }
            Action::Replay => finish_replay(self.slot),
        }
    }
}

impl Drop for Segment {
    fn drop(&mut self) {
        if !self.finished {
            MODE.with(|c| c.set(0));
        }
    }
}

thread_local! {
    /// 捕獲を始めた区間の指紋 (`finish_capture` でスロットへ入れる)。
    static CUR_KEY: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// 捕獲中に 1 起動ぶんの署名を積む (`ctx.launch_async_on` から呼ばれる)。
pub(crate) fn note_capture_launch(
    f: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shmem: u32,
) {
    // 区間の外では 1 回の Cell 読みだけ (全カーネル起動のホットパスなので、
    // ここで Vec を触らない)。
    if MODE.with(|c| c.get()) != 1 {
        return;
    }
    CAP_SIG.with(|c| c.borrow_mut().push(Sig::of(f, grid, block, shmem)));
}

/// 再生中に 1 起動ぶんを処理する。`true` = 起動を握りつぶした (グラフが同じ
/// 仕事をする)。`Err` = 構造が変わった/引数を差し替えられない (区間を Direct
/// でやり直す必要がある)。
pub(crate) fn replay_launch(
    f: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shmem: u32,
    args: &mut [*mut c_void],
) -> Result<bool> {
    if MODE.with(|c| c.get()) != 2 {
        return Ok(false);
    }
    let idx = CUR_IDX.with(|c| c.get());
    CUR_IDX.with(|c| c.set(idx + 1));
    let slot = CUR_SLOT.with(|c| c.get());
    let sig = Sig::of(f, grid, block, shmem);
    let want = SLOTS.with(|s| {
        let s = s.borrow();
        match s.get(slot) {
            Some(Some(sl)) => Some((sl.sig.get(idx).copied(), sl.dyn_lo, sl.dyn_hi)),
            _ => None,
        }
    });
    let Some((want_sig, lo, hi)) = want else {
        note_fallback();
        bail!("full graph: スロット {} に起動 {} が無い", slot, idx);
    };
    let dynamic = idx >= lo && idx < hi;
    // 動的なノードは grid も SetParams で差し替える (attention の分割数は len で
    // 変わる) ので、カーネルが同じことだけを確かめる。静的なノードは署名全体。
    let same = match want_sig {
        Some(w) if dynamic => w.func == sig.func,
        Some(w) => w == sig,
        None => false,
    };
    if !same {
        note_fallback();
        bail!(
            "full graph: 起動 {} の署名が捕獲時と違う (構造が変わった)",
            idx
        );
    }
    if dynamic {
        let params = KernelNodeParams {
            func: f,
            grid: sig.grid,
            block: sig.block,
            shmem,
            kernel_params: args.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            _pad: [0; 8],
        };
        let lib = lib()?;
        let Some(set) = lib.graph_exec_kernel_node_set_params else {
            note_fallback();
            bail!("full graph: cuGraphExecKernelNodeSetParams が無い");
        };
        let node = SLOTS.with(|s| {
            let s = s.borrow();
            match s.get(slot) {
                Some(Some(sl)) => sl.nodes.get(idx).copied().unwrap_or(std::ptr::null_mut()),
                _ => std::ptr::null_mut(),
            }
        });
        let exec = SLOTS.with(|s| {
            let s = s.borrow();
            match s.get(slot) {
                Some(Some(sl)) => sl.exec.raw(),
                _ => std::ptr::null_mut(),
            }
        });
        if node.is_null() || exec.is_null() {
            note_fallback();
            bail!("full graph: ノード {} のハンドルが無い", idx);
        }
        if let Err(e) = unsafe { check(set(exec, node, &params), "cuGraphExecKernelNodeSetParams") } {
            // 差し替えられない = このスレッドではもう再生しない (以後 Direct)。
            note_fallback();
            return Err(e);
        }
        SETPARAMS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(true)
}

/// 捕獲を閉じて実体化し、ノードの並びを検証してスロットへ入れる。
fn finish_capture(
    slot: usize,
    key: &[u64],
    sigs: &[Sig],
    cap: dec_graph::Capture,
) -> Result<()> {
    let (graph, exec) = match cap.end_with_graph() {
        Ok(v) => v,
        Err(e) => {
            note_fallback();
            return Err(e);
        }
    };
    // ノードの並びを読む。捕獲時の記録と 1 つでも違えば、この回はグラフを
    // 1 回再生して値を正しくしたうえで機能ごと止める (半端な再生をしない)。
    let nodes = match graph_nodes(graph, sigs) {
        Ok(n) => n,
        Err(e) => {
            // グラフは有効なので 1 回だけ再生して値を正しくする。この回は成功と
            // して返し (要求を落とさない)、次回から Direct にする。
            let _ = exec.launch();
            unsafe {
                if let Ok(lib) = lib() {
                    if let Some(gd) = lib.graph_destroy {
                        let _ = gd(graph);
                    }
                }
            }
            note_fallback();
            // FAILED が立つので 1 プロセス 1 回だけ出る。
            eprintln!("[dec-full-graph] 従来経路へ: {e:#}");
            return Ok(());
        }
    };
    // 捕獲は実行しないので、この回ぶんを 1 発再生する。
    exec.launch()?;
    SLOTS.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() <= slot {
            s.resize_with(slot + 1, || None);
        }
        s[slot] = Some(Slot {
            exec,
            graph,
            nodes,
            sig: sigs.to_vec(),
            key: key.to_vec(),
            dyn_lo: CUR_LO.with(|c| c.get()),
            dyn_hi: CUR_HI.with(|c| c.get()),
        });
    });
    CAPTURES.fetch_add(1, Ordering::Relaxed);
    REPLAYS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// グラフのノードを列挙し、捕獲時の署名と突き合わせる。
fn graph_nodes(graph: CUgraph, sigs: &[Sig]) -> Result<Vec<CUgraphNode>> {
    let lib = lib()?;
    let (Some(get_nodes), Some(get_params)) = (
        lib.graph_get_nodes,
        lib.graph_kernel_node_get_params,
    ) else {
        bail!("full graph: ノードを読むシンボルが無い");
    };
    let mut n = 0usize;
    unsafe { check(get_nodes(graph, std::ptr::null_mut(), &mut n), "cuGraphGetNodes")? };
    if n != sigs.len() {
        bail!("full graph: ノード数 {} が記録 {} と違う", n, sigs.len());
    }
    let mut nodes: Vec<CUgraphNode> = vec![std::ptr::null_mut(); n];
    unsafe {
        check(
            get_nodes(graph, nodes.as_mut_ptr(), &mut n),
            "cuGraphGetNodes",
        )?
    };
    nodes.truncate(n);
    for (i, node) in nodes.iter().enumerate() {
        let mut p = KernelNodeParams::empty();
        unsafe { check(get_params(*node, &mut p), "cuGraphKernelNodeGetParams")? };
        let got = Sig {
            func: p.func as usize,
            grid: p.grid,
            block: p.block,
            shmem: p.shmem,
        };
        if got != sigs[i] {
            bail!("full graph: ノード {} の並びが記録と違う", i);
        }
    }
    Ok(nodes)
}

/// 再生: 区間の起動数が捕獲時と一致することを確かめてグラフを 1 発撃つ。
fn finish_replay(slot: usize) -> Result<()> {
    let idx = CUR_IDX.with(|c| c.get());
    let len = SLOTS.with(|s| {
        let s = s.borrow();
        match s.get(slot) {
            Some(Some(sl)) => sl.sig.len(),
            _ => usize::MAX,
        }
    });
    if len == usize::MAX {
        note_fallback();
        bail!("full graph: 再生するスロット {} が無い", slot);
    }
    if idx != len {
        note_fallback();
        bail!("full graph: 起動数 {} が捕獲時 {} と違う", idx, len);
    }
    let ok = SLOTS.with(|s| {
        let s = s.borrow();
        match s.get(slot) {
            Some(Some(sl)) => sl.exec.launch().is_ok(),
            _ => false,
        }
    });
    if !ok {
        note_fallback();
        bail!("full graph: cuGraphLaunch に失敗 (slot={})", slot);
    }
    REPLAYS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear() {
        SLOTS.with(|s| s.borrow_mut().clear());
        SEEN.with(|s| s.borrow_mut().clear());
        FAILED.with(|c| c.set(false));
        MODE.with(|c| c.set(0));
        CAP_SIG.with(|c| c.borrow_mut().clear());
    }

    #[test]
    fn gate_reads_only_explicit_truthy_values() {
        for v in ["1", "on", "ON", " true ", "yes"] {
            assert!(parse_enabled(Some(v)), "{v} を on と読んでいない");
        }
        for v in ["0", "off", "2", "no", "false", ""] {
            assert!(!parse_enabled(Some(v)), "{v} を off と読んでいない");
        }
        assert_eq!(parse_enabled(None), DEFAULT_ON);
    }

    #[test]
    fn default_is_off() {
        assert!(!DEFAULT_ON, "既定が on になっている");
        assert!(!parse_enabled(None), "未設定が既定へ落ちていない");
    }

    #[test]
    fn plan_captures_only_from_the_second_visit() {
        assert_eq!(plan(0, 0), Action::Direct);
        assert_eq!(plan(0, 1), Action::Capture);
        assert_eq!(plan(0, 9), Action::Capture);
        assert_eq!(plan(1, 0), Action::Replay);
        assert_eq!(plan(2, 5), Action::Direct);
    }

    #[test]
    fn may_capture_waits_for_the_second_visit() {
        assert!(!may_capture(0));
        assert!(may_capture(1));
    }

    #[test]
    fn fallback_latches_the_segment_to_direct() {
        clear();
        assert!(!failed());
        note_fallback();
        assert!(failed());
        clear();
        assert!(!failed());
    }

    #[test]
    fn seen_counter_advances_and_resets() {
        clear();
        assert_eq!(bump_seen(2), 0);
        assert_eq!(bump_seen(2), 1);
        reset_seen(2);
        assert_eq!(bump_seen(2), 0);
        clear();
    }

    #[test]
    fn begin_is_direct_without_the_gate() {
        clear();
        for _ in 0..5 {
            let seg = Segment::begin(0, &[1, 2, 3], 0, 1);
            assert_eq!(seg.action(), Action::Direct);
        }
        assert!(SLOTS.with(|s| s.borrow().is_empty()));
        assert_eq!(MODE.with(|c| c.get()), 0);
    }

    #[test]
    fn sig_compares_func_grid_block_shmem() {
        let f = 0x1000usize as CUfunction;
        let a = Sig::of(f, (1, 2, 3), (4, 5, 6), 7);
        let b = Sig::of(f, (1, 2, 3), (4, 5, 6), 7);
        let c = Sig::of(f, (1, 2, 3), (4, 5, 6), 8);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn replay_without_a_slot_is_an_error_not_a_silent_skip() {
        clear();
        MODE.with(|c| c.set(2));
        CUR_SLOT.with(|c| c.set(5));
        CUR_IDX.with(|c| c.set(0));
        let mut args: Vec<*mut c_void> = Vec::new();
        let r = replay_launch(
            0x10 as CUfunction,
            (1, 1, 1),
            (32, 1, 1),
            0,
            &mut args,
        );
        assert!(r.is_err(), "スロットが無いのに成功した");
        assert!(failed());
        clear();
    }
}
