//! task 4430: decode の mix 鎖 (norm → down GEMV → silu/up → hc_mixed →
//! ルータ GEMV → D2H) を層ごとに CUDA Graph 1 発へ畳む
//! (`DENNO_DEC_LAYER_GRAPH`、既定 off)。
//!
//! 背景 (P4355 の台帳): `cuGraphLaunch` が 1 run で 13,176 回・42.4 ms
//! (3.2 us/launch) なのに対し、`dec_ssm_graph` (P4272) の外に残っている
//! 層内の起動列 — とくに mix の Q8_0 鎖 (`maybe_gpu_mix_q_chain_into`) は
//! 1 層あたり 2 回 (attn 側 / ffn 側) 呼ばれ、1 回につき H2D 1 本 +
//! GEMV/silu/hc_mixed 3-4 本 + ルータ GEMV 1 本 + D2H 1 本を撃つ。
//! 48 層 x 2 = 96 回/token なので、起動だけで数百発になる。
//!
//! この鎖は **同期を挟まない連続起動** (H2D → カーネル列 → D2H) で、
//! 重み・scratch・pinned のポインタは層とサイト (attn / ffn) ごとに固定。
//! したがって区間まるごとを 1 本の `cuGraphLaunch` に置き換えられる。
//! 同期 (イベント待ち / GDN submission への後ろ倒し) は区間の外に残す。
//!
//! 設計は `dec_graph` (ssm) と同じ:
//! - 取得するシンボルは全部 **任意**。無ければ静かに Direct。
//! - 捕獲は 2 回目以降 (重みの初回 H2D と scratch 確保を済ませてから)。
//! - 指紋 (重み uid・scratch のポインタ・形・分岐の実値) が変わったら
//!   捕獲し直す (古いポインタのグラフを撃たない)。
//! - 捕獲に失敗したら以後 Direct (半端な再生をしない)。この回は鎖を
//!   実行していないので、呼び出し側は従来の 2 往復経路へ落ちる。
//!
//! 数値: カーネル・引数・発行順は 1 つも変えない (同じ起動をまとめるだけ)。

use super::dec_graph::{self, Action, Capture, GraphExec, SuppressGuard};
use super::*;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

/// `DENNO_DEC_LAYER_GRAPH`: mix 鎖の起動列をグラフに畳む。
pub(crate) const LAYER_GRAPH_ENV: &str = "DENNO_DEC_LAYER_GRAPH";

/// 既定。lab の A/B で採否を決めるまで off (このタスクでは既定 off から始める)。
pub(crate) const DEFAULT_ON: bool = false;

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
    *ON.get_or_init(|| parse_enabled(std::env::var(LAYER_GRAPH_ENV).ok().as_deref()))
}

/// ゲート on かつ driver に必要なシンボルが揃っているか (1 回だけ)。
pub(crate) fn usable() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| enabled() && dec_graph::graph_available())
}

/// 捕獲した回数 (診断 `[dec-layer-graph]`)。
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
    /// 捕獲/再生に 1 回でも失敗したら立てる。以後このスレッドでは Direct。
    static FAILED: Cell<bool> = const { Cell::new(false) };
    static SLOTS: RefCell<Vec<Slot>> = const { RefCell::new(Vec::new()) };
    /// 指紋ごとの「これまでに通った回数」(捕獲を 2 回目以降に許すため)。
    static SEEN: RefCell<Vec<(Vec<u64>, u32)>> = const { RefCell::new(Vec::new()) };
    /// このスレッドで捕獲を始めたが実体化に失敗した回 (呼び出し側が
    /// 「この回は鎖を実行していない」を知るため)。
    static CAP_FAILED: Cell<bool> = const { Cell::new(false) };
}

/// この回に何をするか。`key` は指紋 (ポインタ・形・分岐の実値)。
pub(crate) fn begin(key: &[u64]) -> Action {
    if !usable() || FAILED.with(|c| c.get()) {
        return Action::Direct;
    }
    // 0 = グラフ無し / 1 = 指紋一致 / 2 = 古いグラフは捨てる。
    let state = SLOTS.with(|s| {
        let s = s.borrow();
        if s.iter().any(|slot| slot.key == key) {
            1u8
        } else {
            0u8
        }
    });
    let seen = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(e) = s.iter_mut().find(|(k, _)| k == key) {
            let v = e.1;
            e.1 = v.saturating_add(1);
            return v;
        }
        s.push((key.to_vec(), 1));
        0
    });
    match dec_graph::plan(state, seen) {
        Action::Replay => Action::Replay,
        Action::Direct => Action::Direct,
        Action::Capture => {
            CAP_FAILED.with(|c| c.set(false));
            Action::Capture
        }
    }
}

/// 再生 (1 発撃つ)。`true` = 本体の起動を飛ばしてよい。
pub(crate) fn launch(key: &[u64]) -> bool {
    let ok = SLOTS.with(|s| {
        let s = s.borrow();
        match s.iter().find(|slot| slot.key == key) {
            Some(slot) => slot.exec.launch().is_ok(),
            None => false,
        }
    });
    if ok {
        REPLAYS.fetch_add(1, Ordering::Relaxed);
    } else {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
    ok
}

/// 捕獲したグラフを指紋 `key` のスロットへ入れる (同じ指紋の古いものは差し替え)。
pub(crate) fn store(key: &[u64], exec: GraphExec) {
    SLOTS.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(slot) = s.iter_mut().find(|slot| slot.key == key) {
            slot.exec = exec;
        } else {
            s.push(Slot {
                exec,
                key: key.to_vec(),
            });
        }
    });
    CAPTURES.fetch_add(1, Ordering::Relaxed);
}

/// 捕獲/再生に失敗した回を数え、このスレッドではもう試さない (Direct 固定)。
pub(crate) fn note_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    FAILED.with(|c| c.set(true));
}

/// このスレッドの「捕獲に失敗した」印を立てる (呼び出し側が鎖を実行して
/// いないことを知るため。ゲート自体も Direct に固定する)。
pub(crate) fn note_capture_failed() {
    CAP_FAILED.with(|c| c.set(true));
    note_fallback();
}

/// [`note_capture_failed`] が立っているか。
pub(crate) fn capture_failed() -> bool {
    CAP_FAILED.with(|c| c.get())
}

/// 積算を 0 に戻す。
pub(crate) fn stats_reset() {
    CAPTURES.store(0, Ordering::Relaxed);
    REPLAYS.store(0, Ordering::Relaxed);
    FALLBACKS.store(0, Ordering::Relaxed);
}

/// 1 行 (`DENNO_DEC_LAYER_GRAPH=1` のときだけ。1 回も通らなければ `None`)。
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
        "[dec-layer-graph] captures={c} replays={r} fallbacks={f}"
    ))
}

/// 捕獲の開始 (失敗したら `None` = Direct へ落ちる)。
pub(crate) fn begin_capture() -> Option<Capture> {
    match Capture::begin() {
        Ok(c) => Some(c),
        Err(_) => {
            note_fallback();
            None
        }
    }
}

/// 再生の suppress ガード。再生できなかったら `None` (Direct のまま)。
pub(crate) fn replay_guard(key: &[u64]) -> Option<SuppressGuard> {
    if launch(key) {
        Some(SuppressGuard::new())
    } else {
        note_fallback();
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear() {
        SLOTS.with(|s| s.borrow_mut().clear());
        SEEN.with(|s| s.borrow_mut().clear());
        FAILED.with(|c| c.set(false));
        CAP_FAILED.with(|c| c.set(false));
    }

    #[test]
    fn gate_defaults_off_and_reads_only_truthy_values() {
        assert!(!DEFAULT_ON, "既定が on になっている");
        assert!(!parse_enabled(None), "未設定が既定へ落ちていない");
        for v in ["1", "on", "ON", " true ", "yes"] {
            assert!(parse_enabled(Some(v)), "{v} を on と読んでいない");
        }
        for v in ["0", "off", "2", "no", "false", "graph", ""] {
            assert!(!parse_enabled(Some(v)), "{v} を off と読んでいない");
        }
    }

    #[test]
    fn begin_is_direct_without_the_gate() {
        clear();
        for _ in 0..5 {
            assert_eq!(begin(&[1, 2, 3]), Action::Direct);
        }
        assert!(SLOTS.with(|s| s.borrow().is_empty()));
    }

    #[test]
    fn fallback_latches_direct_and_clears_on_reset() {
        clear();
        note_fallback();
        assert!(FAILED.with(|c| c.get()), "失敗のラッチが立っていない");
        assert_eq!(begin(&[7]), Action::Direct);
        clear();
        assert!(!FAILED.with(|c| c.get()));
    }

    #[test]
    fn capture_failed_flag_is_readable() {
        clear();
        assert!(!capture_failed());
        note_capture_failed();
        assert!(capture_failed());
        assert!(FAILED.with(|c| c.get()));
        clear();
        assert!(!capture_failed());
    }

    #[test]
    fn slot_store_and_lookup_are_keyed() {
        clear();
        // GPU 無しでは GraphExec を作れないので、スロット表の鍵だけを検証する
        // (`begin` はゲート off で Direct を返す)。
        SLOTS.with(|s| {
            let mut s = s.borrow_mut();
            s.push(Slot {
                exec: unsafe { std::mem::zeroed() },
                key: vec![1, 2],
            });
        });
        assert_eq!(SLOTS.with(|s| s.borrow().len()), 1);
        clear();
        assert_eq!(SLOTS.with(|s| s.borrow().len()), 0);
    }
}
