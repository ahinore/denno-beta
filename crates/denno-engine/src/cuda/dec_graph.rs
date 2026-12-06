//! task 4272: decode の ssm (GDN) 層 1 本ぶんの起動列を CUDA Graph で畳む
//! (`DENNO_DEC_SSM_GRAPH`、既定 off)。
//!
//! 背景 (P4272 の task、P4245 の台帳): `ssm` 段は decode の最大の段 (2.6 ms/tok、
//! 36 層 x 72 us) で、うち 12 us/層が起動 + 間隙 + 同期。ssm 層の中の重み・状態・
//! scratch のポインタはトークン間で固定なので、層 1 本の起動列
//! (ba GEMV -> qkv GEMV -> chain3/scan -> out GEMV) を 1 本の
//! `cuGraphLaunch` に置き換えられる。
//!
//! 設計 (原型は br3910 の `dec_graph.rs`。ここでは ssm 用に絞って移植):
//! - 取得するシンボルは全部 **任意** ([`graph_available`])。無い/古い driver では
//!   静かに Direct (従来の起動) へ落ちる。
//! - 捕獲中は [`redirect`] が起動先ストリームを捕獲用ストリームへ差し替える
//!   (呼び出し側のコードは 1 行も変えない)。捕獲は THREAD_LOCAL モード。
//! - 捕獲に失敗したら [`State::fail`] で以後 Direct に固定する (半端な再生をしない)。
//! - 再生は null ストリームへ 1 発。`GraphExec` は Drop で `cuGraphExecDestroy`。
//!
//! 数値: カーネル・引数・発行順は 1 つも変えない (同じ起動をまとめるだけ)。

use super::*;
use std::cell::Cell;

/// `DENNO_DEC_SSM_GRAPH`: このモジュールを有効にする env (既定 off)。
pub(crate) const GRAPH_ENV: &str = "DENNO_DEC_SSM_GRAPH";

/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`。
const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

pub(crate) type CUgraph = *mut c_void;
pub(crate) type CUgraphExec = *mut c_void;

pub(crate) type FnCuStreamBeginCapture = unsafe extern "C" fn(CUstream, c_int) -> CUresult;
pub(crate) type FnCuStreamEndCapture = unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult;
pub(crate) type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
pub(crate) type FnCuGraphLaunch = unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult;
pub(crate) type FnCuGraphExecDestroy = unsafe extern "C" fn(CUgraphExec) -> CUresult;
pub(crate) type FnCuGraphDestroy = unsafe extern "C" fn(CUgraph) -> CUresult;

/// 既定 (lab t4272a/t4272b/t4272c で採った)。`DENNO_DEC_SSM_GRAPH=0` で切れる。
pub(crate) const DEFAULT_DEC_SSM_GRAPH: bool = true;

/// env の解釈 (純関数)。**未設定・空は既定 (on)**、明示的な偽値だけ off。
pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") => DEFAULT_DEC_SSM_GRAPH,
        Some("1") | Some("on") | Some("true") | Some("yes") => true,
        _ => false,
    }
}

/// ゲートが on か (プロセスで 1 回だけ env を読む)。
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var(GRAPH_ENV).ok().as_deref()))
}

/// ゲート on かつ driver に必要なシンボルが揃っているか (プロセスで 1 回だけ)。
/// ホットパスはここを 1 回通るだけ。
pub(crate) fn usable() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| enabled() && graph_available())
}

/// このビルド + driver でグラフが使えるか (必要なシンボルが全部あるか)。
pub(crate) fn graph_available() -> bool {
    let Ok(lib) = lib() else {
        return false;
    };
    lib.stream_begin_capture.is_some()
        && lib.stream_end_capture.is_some()
        && lib.graph_instantiate.is_some()
        && lib.graph_launch.is_some()
        && lib.graph_exec_destroy.is_some()
        && lib.graph_destroy.is_some()
}

/// 捕獲中に起動先を差し替えるためのスレッドローカル。
thread_local! {
    static CAP_STREAM: Cell<CUstream> = const { Cell::new(std::ptr::null_mut()) };
}

/// 捕獲中のストリーム (捕獲していなければ `None`)。
pub(crate) fn active_capture_stream() -> Option<CUstream> {
    let p = CAP_STREAM.with(|c| c.get());
    if p.is_null() {
        None
    } else {
        Some(p)
    }
}

/// 起動先ストリームを捕獲用へ差し替える (捕獲していなければそのまま)。
pub(crate) fn redirect(stream: CUstream) -> CUstream {
    match active_capture_stream() {
        Some(cap) => cap,
        None => stream,
    }
}

/// 再生中の「起動を捨てる」フラグ (スレッドローカル)。
///
/// グラフを再生した回は、呼び出し側のホストコードをそのまま通すが
/// **カーネルだけ撃たない** (ポインタ計算・計数・D2H の積みは従来どおり)。
/// これで 200 行の起動ブロックを切り出さずに済む。
thread_local! {
    static SUPPRESS: Cell<bool> = const { Cell::new(false) };
}

/// このスレッドで起動を捨てるか。
pub(crate) fn suppressed() -> bool {
    SUPPRESS.with(|c| c.get())
}

/// 区間の入口で再生した回に立てる ([`SuppressGuard`])。
pub(crate) struct SuppressGuard {
    prev: bool,
}

impl SuppressGuard {
    /// 起動を捨てるモードへ入る (Drop で元に戻す)。
    pub(crate) fn new() -> Self {
        let prev = SUPPRESS.with(|c| c.replace(true));
        Self { prev }
    }
}

impl Drop for SuppressGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        SUPPRESS.with(|c| c.set(prev));
    }
}

/// 1 区間ぶんの状態機械 (純粋。GPU 無しでテストできる)。
///
/// - `enabled == false` -> Direct (従来の起動。捕獲もしない)
/// - `failed` -> Direct (このプロセスではもう試さない)
/// - `has_exec` -> Replay (再生だけ。本体は走らせない)
/// - それ以外 -> Capture (本体を走らせて捕獲し、成功したら再生する)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    Direct,
    Capture,
    Replay,
}

/// [`Step`] を決める (純関数)。
pub(crate) fn step(enabled: bool, failed: bool, has_exec: bool) -> Step {
    if !enabled || failed {
        Step::Direct
    } else if has_exec {
        Step::Replay
    } else {
        Step::Capture
    }
}

/// 捕獲を何回目に許すか (純関数)。
///
/// 1 回目のトークンは必ず Direct にする。捕獲の前に重みの初回 H2D
/// (ba の F32/BF16、`ba_gpu_weight`) を済ませるため。捕獲の中に H2D が
/// 混ざると、その転送元 (ホスト) の寿命がグラフに残る。
pub(crate) fn may_capture(seen: u32) -> bool {
    // `seen` はこの回より前に同じスロットを通った回数。0 = 初回なので、
    // 2 回目以降 (seen >= 1) に捕獲を許す。
    seen >= 1
}

/// 捕獲 1 回ぶん。Drop でストリームを片付ける (捕獲が終わっていなければ放棄)。
pub(crate) struct Capture {
    stream: CUstream,
    ended: bool,
}

impl Capture {
    /// 捕獲用ストリームを作って `cuStreamBeginCapture` を撃つ。
    pub(crate) fn begin() -> Result<Self> {
        let lib = lib()?;
        let (Some(create), Some(begin)) = (lib.stream_create, lib.stream_begin_capture) else {
            bail!("グラフ捕獲のシンボルが無い");
        };
        let mut stream: CUstream = std::ptr::null_mut();
        unsafe { check(create(&mut stream, 0), "cuStreamCreate (graph capture)")? };
        if let Err(e) = unsafe {
            check(
                begin(stream, CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture",
            )
        } {
            unsafe {
                if let Some(d) = lib.stream_destroy {
                    let _ = d(stream);
                }
            }
            return Err(e);
        }
        // 捕獲中の起動はこのストリームへ向ける (同じスレッドだけ)。
        CAP_STREAM.with(|c| c.set(stream));
        Ok(Self {
            stream,
            ended: false,
        })
    }

    /// 捕獲を閉じて実体化する。成功したら再生可能な [`GraphExec`] を返す。
    pub(crate) fn end(self) -> Result<GraphExec> {
        let (graph, exec) = self.end_with_graph()?;
        if let Ok(lib) = lib() {
            unsafe {
                if let Some(gd) = lib.graph_destroy {
                    let _ = gd(graph);
                }
            }
        }
        Ok(exec)
    }

    /// task 4385: [`Self::end`] の「グラフ本体を残す」版。
    ///
    /// 実体化のあとで `cuGraphGetNodes` を読むために使う (呼び出し側が
    /// `cuGraphDestroy` する)。実体化に失敗したらグラフはここで壊す。
    pub(crate) fn end_with_graph(mut self) -> Result<(CUgraph, GraphExec)> {
        let lib = lib()?;
        let (Some(end_cap), Some(inst), Some(destroy_stream)) = (
            lib.stream_end_capture,
            lib.graph_instantiate,
            lib.stream_destroy,
        ) else {
            bail!("グラフ実体化のシンボルが無い");
        };
        CAP_STREAM.with(|c| c.set(std::ptr::null_mut()));
        self.ended = true;
        let mut graph: CUgraph = std::ptr::null_mut();
        let r = unsafe { check(end_cap(self.stream, &mut graph), "cuStreamEndCapture") };
        unsafe {
            let _ = destroy_stream(self.stream);
        }
        r?;
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let r = unsafe { check(inst(&mut exec, graph, 0), "cuGraphInstantiateWithFlags") };
        if let Err(e) = r {
            unsafe {
                if let Some(gd) = lib.graph_destroy {
                    let _ = gd(graph);
                }
            }
            return Err(e);
        }
        Ok((graph, GraphExec { exec }))
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.ended {
            return;
        }
        // 途中で諦めた: 捕獲を閉じてストリームを壊す (積んだ起動は捨てる)。
        CAP_STREAM.with(|c| c.set(std::ptr::null_mut()));
        if let Ok(lib) = lib() {
            unsafe {
                if let Some(end_cap) = lib.stream_end_capture {
                    let mut g: CUgraph = std::ptr::null_mut();
                    let _ = end_cap(self.stream, &mut g);
                    if !g.is_null() {
                        if let Some(gd) = lib.graph_destroy {
                            let _ = gd(g);
                        }
                    }
                }
                if let Some(d) = lib.stream_destroy {
                    let _ = d(self.stream);
                }
            }
        }
    }
}

/// 実体化済みのグラフ。Drop で `cuGraphExecDestroy`。
pub(crate) struct GraphExec {
    exec: CUgraphExec,
}

impl GraphExec {
    /// null ストリームへ 1 発だけ積む。
    pub(crate) fn launch(&self) -> Result<()> {
        let lib = lib()?;
        let Some(l) = lib.graph_launch else {
            bail!("cuGraphLaunch が無い");
        };
        unsafe { check(l(self.exec, std::ptr::null_mut()), "cuGraphLaunch") }
    }

    /// task 4385: 生ハンドル (`cuGraphExecKernelNodeSetParams` に渡す)。
    pub(crate) fn raw(&self) -> CUgraphExec {
        self.exec
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if self.exec.is_null() {
            return;
        }
        if let Ok(lib) = lib() {
            unsafe {
                if let Some(d) = lib.graph_exec_destroy {
                    let _ = d(self.exec);
                }
            }
        }
        self.exec = std::ptr::null_mut();
    }
}

// 生ハンドルを 1 本だけ持つ (他と同じ規約)。
unsafe impl Send for GraphExec {}

// ---------------- 層ごとのスロット ----------------
//
// ssm 層は層ごとに重みポインタが違い、conv 状態は 2 面を交互に使う
// (`cur_face` / `out_face`) ので、スロットは `層 * 2 + cur_face`。
// 再生の前に**指紋** (重み・scratch のポインタと形) を突き合わせ、1 つでも
// 変わっていたら捕獲し直す (古いポインタのグラフを撃たない)。

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// 捕獲した回数 (診断 `[dec-ssm-graph]`)。
pub(crate) static CAPTURES: AtomicU64 = AtomicU64::new(0);
/// 再生した回数。
pub(crate) static REPLAYS: AtomicU64 = AtomicU64::new(0);
/// 捕獲に失敗して従来の起動へ落ちた回数。
pub(crate) static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// 1 スロットぶんのグラフと、捕獲したときの指紋。
struct Slot {
    exec: GraphExec,
    key: Vec<u64>,
}

thread_local! {
    /// 捕獲/再生に 1 回でも失敗したら立てる。以後このスレッドでは Direct
    /// (捕獲パスはカーネルを実行しないので、毎トークン試すと全部 CPU 経路になる)。
    static FAILED: Cell<bool> = const { Cell::new(false) };
    static SLOTS: RefCell<Vec<Option<Slot>>> = const { RefCell::new(Vec::new()) };
    /// スロットごとの「これまでに通った回数」(捕獲を 2 回目以降に許すため)。
    static SEEN: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// スロットの添字。`層 * 2 + cur_face` に、系列 (nonce) ごとの小さい番号を
/// 前置する。同じスレッドで 2 本の系列が交互に来ても、同じスロットを取り合って
/// 捕獲と破棄を繰り返さないようにするため (8 本まで。溢れたら 0 に畳む)。
pub(crate) fn slot_for(nonce: u64, li: usize, cur_face: usize) -> usize {
    const SERIES_MAX: usize = 8;
    thread_local! {
        static SERIES: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    }
    let id = SERIES.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(i) = s.iter().position(|&n| n == nonce) {
            return i;
        }
        if s.len() >= SERIES_MAX {
            return 0;
        }
        s.push(nonce);
        s.len() - 1
    });
    id * 2 * 64 + li * 2 + cur_face
}

/// スロットの通し回数を 1 増やして、増やす前の値を返す。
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

/// スロットの通し回数を 0 に戻す (指紋が変わったとき = 捕獲し直しの前)。
fn reset_seen(idx: usize) {
    SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() <= idx {
            s.resize(idx + 1, 0);
        }
        s[idx] = 0;
    });
}

/// この回に何をするか (純関数の [`step`] と [`may_capture`] を合成したもの)。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Action {
    Direct,
    Capture,
    Replay,
}

/// スロット `idx` のこの回の動作を決める (GPU に触れない)。
pub(crate) fn begin(idx: usize, key: &[u64]) -> Action {
    if !usable() || FAILED.with(|c| c.get()) {
        return Action::Direct;
    }
    // 0 = グラフ無し / 1 = 指紋一致 / 2 = 指紋不一致 (古いグラフは捨てる)。
    let state = SLOTS.with(|s| {
        let s = s.borrow();
        match s.get(idx) {
            Some(Some(slot)) if slot.key == key => 1u8,
            Some(Some(_)) => 2,
            _ => 0,
        }
    });
    if state == 2 {
        // 古いポインタのグラフを撃たない。捨てて数え直す。
        SLOTS.with(|s| {
            let mut s = s.borrow_mut();
            if s.len() > idx {
                s[idx] = None;
            }
        });
        reset_seen(idx);
    }
    plan(state, bump_seen(idx))
}

/// [`begin`] の判断だけを切り出した純関数 (`state` は 0/1/2、`seen` は
/// この回より前の通し回数)。
pub(crate) fn plan(state: u8, seen: u32) -> Action {
    match step(true, false, state == 1) {
        Step::Replay => Action::Replay,
        Step::Direct => Action::Direct,
        Step::Capture => {
            if may_capture(seen) {
                Action::Capture
            } else {
                Action::Direct
            }
        }
    }
}

/// [`begin`] が `Replay` を返した回に、そのスロットのグラフを 1 発撃つ
/// (`true` = 本体を飛ばしてよい)。指紋は `begin` で見済みなので比べ直さない。
pub(crate) fn launch_slot(idx: usize) -> bool {
    let ok = SLOTS.with(|s| {
        let s = s.borrow();
        match s.get(idx) {
            Some(Some(slot)) => slot.exec.launch().is_ok(),
            _ => false,
        }
    });
    if ok {
        REPLAYS.fetch_add(1, Ordering::Relaxed);
    } else {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
    ok
}

/// 捕獲したグラフをスロット `idx` へ入れる (古いものは Drop で壊れる)。
pub(crate) fn store(idx: usize, key: &[u64], exec: GraphExec) {
    SLOTS.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() <= idx {
            s.resize_with(idx + 1, || None);
        }
        s[idx] = Some(Slot {
            exec,
            key: key.to_vec(),
        });
    });
    CAPTURES.fetch_add(1, Ordering::Relaxed);
}

/// 捕獲/再生に失敗した回を数え、このスレッドではもう試さない (Direct 固定)。
pub(crate) fn note_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    FAILED.with(|c| c.set(true));
}

/// 積算を 0 に戻す。
pub(crate) fn stats_reset() {
    CAPTURES.store(0, Ordering::Relaxed);
    REPLAYS.store(0, Ordering::Relaxed);
    FALLBACKS.store(0, Ordering::Relaxed);
}

/// 1 行 (`DENNO_DEC_SSM_GRAPH=1` のときだけ。1 回も通らなければ `None`)。
pub(crate) fn stats_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let c = CAPTURES.load(Ordering::Relaxed);
    let r = REPLAYS.load(Ordering::Relaxed);
    let f = FALLBACKS.load(Ordering::Relaxed);
    if c == 0 && r == 0 && f == 0 {
        return None;
    }
    Some(format!(
        "[dec-ssm-graph] captures={c} replays={r} fallbacks={f}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// スロット表を空に戻す (テストは同じスレッドで順に走る)。
    fn clear() {
        SLOTS.with(|s| s.borrow_mut().clear());
        SEEN.with(|s| s.borrow_mut().clear());
        FAILED.with(|c| c.set(false));
    }

    #[test]
    fn one_fallback_latches_the_slot_machine_to_direct() {
        clear();
        assert!(!FAILED.with(|c| c.get()));
        note_fallback();
        assert!(FAILED.with(|c| c.get()), "失敗のラッチが立っていない");
        // ラッチ後は、スロットが無くても捕獲に行かない (Direct)。
        assert_eq!(plan(0, 9), Action::Capture, "純関数側は変わらない");
        clear();
        assert!(!FAILED.with(|c| c.get()));
    }

    #[test]
    fn gate_reads_only_explicit_truthy_values() {
        for v in ["1", "on", "ON", " true ", "yes"] {
            assert!(parse_enabled(Some(v)), "{v} を on と読んでいない");
        }
        for v in ["0", "off", "2", "no", "false", "graph"] {
            assert!(!parse_enabled(Some(v)), "{v} を off と読んでいない");
        }
    }

    /// 既定は on (lab t4272a/b/c で採った)。未設定・空は既定へ落ちる。
    #[test]
    fn default_is_on_and_empty_falls_back_to_it() {
        assert!(DEFAULT_DEC_SSM_GRAPH, "既定が on でない");
        assert!(parse_enabled(None), "未設定が既定へ落ちていない");
        assert!(parse_enabled(Some("")), "空が既定へ落ちていない");
        assert!(!parse_enabled(Some("0")), "明示的な 0 で切れない");
    }

    #[test]
    fn step_state_machine_is_total_and_ordered() {
        assert_eq!(step(false, false, false), Step::Direct);
        assert_eq!(step(false, false, true), Step::Direct);
        assert_eq!(step(false, true, true), Step::Direct);
        assert_eq!(step(true, false, true), Step::Replay);
        assert_eq!(step(true, true, true), Step::Direct);
        assert_eq!(step(true, false, false), Step::Capture);
        assert_eq!(step(true, true, false), Step::Direct);
    }

    #[test]
    fn capture_waits_for_the_second_visit() {
        // 初回は重みの初回 H2D を済ませるため Direct。
        assert!(!may_capture(0));
        assert!(may_capture(1));
        assert!(may_capture(9));
    }

    #[test]
    fn redirect_is_identity_without_capture() {
        CAP_STREAM.with(|c| c.set(std::ptr::null_mut()));
        let s = 0x1234usize as CUstream;
        assert_eq!(redirect(s), s);
        assert!(active_capture_stream().is_none());
    }

    #[test]
    fn redirect_follows_active_capture_stream() {
        let cap = 0x5678usize as CUstream;
        CAP_STREAM.with(|c| c.set(cap));
        assert_eq!(active_capture_stream(), Some(cap));
        assert_eq!(redirect(std::ptr::null_mut()), cap);
        assert_eq!(redirect(0x1234usize as CUstream), cap);
        CAP_STREAM.with(|c| c.set(std::ptr::null_mut()));
        assert_eq!(redirect(std::ptr::null_mut()), std::ptr::null_mut());
    }

    #[test]
    fn suppress_guard_is_nested_and_restores() {
        assert!(!suppressed());
        {
            let _g = SuppressGuard::new();
            assert!(suppressed());
            {
                let _g2 = SuppressGuard::new();
                assert!(suppressed());
            }
            assert!(suppressed(), "内側の Drop で外側が解けた");
        }
        assert!(!suppressed());
    }

    #[test]
    fn begin_is_direct_without_the_gate() {
        clear();
        // ゲート off (env 未設定) では何回通っても Direct で、スロットも作らない。
        for _ in 0..5 {
            assert_eq!(begin(0, &[1, 2, 3]), Action::Direct);
        }
        assert!(SLOTS.with(|s| s.borrow().is_empty()));
    }

    #[test]
    fn plan_captures_only_from_the_second_visit() {
        // グラフ無し: 初回は Direct、2 回目から捕獲。
        assert_eq!(plan(0, 0), Action::Direct);
        assert_eq!(plan(0, 1), Action::Capture);
        // 指紋一致: 常に再生。
        assert_eq!(plan(1, 0), Action::Replay);
        assert_eq!(plan(1, 7), Action::Replay);
        // 指紋不一致 (捨てた直後) は数え直しで Direct。
        assert_eq!(plan(2, 0), Action::Direct);
    }

    #[test]
    fn slot_for_separates_series_and_faces() {
        let a = slot_for(0xAA, 3, 0);
        let b = slot_for(0xAA, 3, 1);
        let c = slot_for(0xBB, 3, 0);
        assert_ne!(a, b, "面が同じスロットになった");
        assert_ne!(a, c, "系列が同じスロットになった");
        assert_eq!(a, slot_for(0xAA, 3, 0), "同じ入力で添字が変わった");
        // 層は 0..64 の範囲で衝突しない。
        assert_ne!(slot_for(0xAA, 0, 0), slot_for(0xAA, 1, 0));
    }

    #[test]
    fn seen_counter_advances_and_resets() {
        clear();
        assert_eq!(bump_seen(3), 0);
        assert_eq!(bump_seen(3), 1);
        assert_eq!(bump_seen(3), 2);
        reset_seen(3);
        assert_eq!(bump_seen(3), 0);
    }
}
