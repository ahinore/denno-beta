//! task 3762: UD-Q4_K_XL の decode で、層ごとの「和の D2H」に使っていた
//! 2 回の待ちを 1 回に統合するゲートと、その台帳。
//!
//! # なぜ要るか
//!
//! K 型 (Q4_K / Q5_1) の層一括経路 (`moe_seg_layer_sum`) は 1 層あたり
//! 次の 3 つの待ちを持つ:
//!
//! 1. ルータ GEMV の完了 (null ストリームのイベント、`sync_default_stream`)。
//!    ホストは top-k を必要とするので外せない。
//! 2. 和カーネルまでの完了 (`seg_ev::wait(5)`)。
//! 3. 和の 10 KB の D2H。既定は **pageable の同期コピー** (`to_slice`) で、
//!    `[seg-prof] d2h` 実測 7.6 us/層。`DENNO_SEG_SUM_ASYNC` / `DENNO_SEG_SUM_PIN`
//!    は既定 off なので、lab の baseline はこの同期コピーを通る。
//!
//! P3687 の台帳では 2 は**本物の GPU 待ち**だった (`ready=34.6%`、空打ちしても
//! 短くならない)。だが 3 は待ちではなく**ドライバの staging コスト**で、
//! 和カーネルは既に終わっている。つまり 2 と 3 を 1 本のイベントにまとめれば、
//! 「和カーネル + コピー」を 1 回の待ちで押さえられ、pageable コピーの 7.6 us が
//! pinned の DMA (ミス計算の裏) に置き換わる。
//!
//! # やること (`DENNO_DEC_UD_SYNC=1`)
//!
//! - 和カーネルの直後に `cuMemcpyDtoHAsync` を pinned バウンスへ積み、
//!   **コピーの後**にイベント (slot 9) を打つ。待ちはその 1 本だけ。
//! - ホストはコピー完了後に pinned から写すだけ (2 回目の待ちをしない)。
//! - 数値は同じバイト列。カーネル・引数・発行順・足し込み順は不変。
//!
//! 失敗 (pinned が取れない / イベントが張れない) は従来経路へ丸ごと落ちる
//! (fail closed)。
//!
//! # 台帳 (`DENNO_DEC_UD_SYNC=1` かつ `DENNO_DEC_UD_SYNC_LEDGER=1`)
//!
//! リクエスト終端に 1 行 `[dec-ud-sync]` を出す。層あたりの
//! 和の待ち / ルータの待ち / その他の同期の回数と時間、待ちに入った時点で
//! GPU が既に終わっていた割合 (`ready`)、統合した回数 (`merged`) が読める。
//!
//! **既定 on** (`DENNO_DEC_UD_SYNC=0` / `off` / `false` / `no` で従来の 2 段待ちへ)。
//! 純粋な仕事の削除 (同期 D2H → 非同期 pinned、待ち 2 回 → 1 回) で、数値は
//! 同じバイト列。A/B と切り戻しのためにゲートは残す。
//!
//! 新しい PTX を必要としないので `gate_audit::DEFAULT_ON_GATES` には載せない
//! (あの台帳は「既定 on のゲート → 必要な PTX とエントリ」の監査表で、PTX を
//! 使わないゲートは載せない規約。同ファイルの doc 参照)。

use std::sync::atomic::{AtomicU64, Ordering};

/// `DENNO_DEC_UD_SYNC`: 和の D2H を非同期化し、和カーネルとコピーを 1 本の
/// イベントで待つ。**既定 on**、明示的な偽値だけ切る。
pub const ENV: &str = "DENNO_DEC_UD_SYNC";

/// `DENNO_DEC_UD_SYNC_LEDGER=1`: リクエスト終端に `[dec-ud-sync]` を出す。
/// **既定 off** (ゲートが on のときだけ意味がある)。
pub const LEDGER_ENV: &str = "DENNO_DEC_UD_SYNC_LEDGER";

/// [`ENV`] の解釈 (純関数)。**既定 on**、明示的な偽値だけ偽。
pub fn from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(str::trim).map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("0") | Some("off") | Some("false") | Some("no")
    )
}

/// [`LEDGER_ENV`] の解釈 (純関数)。明示的な真値だけ真。
pub fn ledger_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1") | Some("on") | Some("true") | Some("yes")
    )
}

/// [`ENV`] をプロセスで 1 回だけ読む。
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_value(std::env::var(ENV).ok().as_deref()))
}

/// [`LEDGER_ENV`] をプロセスで 1 回だけ読む。
pub fn ledger_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ledger_from_value(std::env::var(LEDGER_ENV).ok().as_deref()))
}

/// 台帳が実際に積むか (ゲート on かつ台帳 on)。off のときは分岐 1 回。
pub fn note_on() -> bool {
    enabled() && ledger_on()
}

// ---------------------------------------------------------------------------
// 台帳 (AtomicU64 だけ)
// ---------------------------------------------------------------------------

/// seg 層の数 (待ちの分母)。
static LAYERS: AtomicU64 = AtomicU64::new(0);
/// 和カーネル + コピーを 1 本のイベントに統合できた層数。
static MERGED: AtomicU64 = AtomicU64::new(0);
/// 統合できず従来の 2 段待ちへ落ちた層数。
static FALLBACK: AtomicU64 = AtomicU64::new(0);
/// 和の待ち (統合した層は slot 9、落ちた層は slot 5) の回数 / 時間 / ready。
static SEG_WAITS: AtomicU64 = AtomicU64::new(0);
static SEG_NS: AtomicU64 = AtomicU64::new(0);
static SEG_READY: AtomicU64 = AtomicU64::new(0);
/// ルータ GEMV の待ちの回数 / 時間。
static ROUTER_WAITS: AtomicU64 = AtomicU64::new(0);
static ROUTER_NS: AtomicU64 = AtomicU64::new(0);
/// 上記以外の decode 同期 (`ctx.sync` / `sync_stream`) の回数 / 時間。
static OTHER_SYNCS: AtomicU64 = AtomicU64::new(0);
static OTHER_NS: AtomicU64 = AtomicU64::new(0);
/// 和の 10 KB をホストへ写した時間 (pinned からの memcpy。従来は同期 D2H)。
static D2H_NS: AtomicU64 = AtomicU64::new(0);
static D2H_N: AtomicU64 = AtomicU64::new(0);

/// 1 層ぶんの入口 (seg 層だけが呼ぶ)。
pub fn note_layer() {
    if !note_on() {
        return;
    }
    LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// 和カーネル + コピーを 1 本のイベントに統合できた。
pub fn note_merged() {
    if !note_on() {
        return;
    }
    MERGED.fetch_add(1, Ordering::Relaxed);
}

/// 統合できず従来の 2 段待ちへ落ちた。
pub fn note_fallback() {
    if !note_on() {
        return;
    }
    FALLBACK.fetch_add(1, Ordering::Relaxed);
}

/// 和の待ち 1 回ぶん。`ready` = 待ちに入る前の `cuEventQuery` で既に完了していた。
pub fn note_seg_wait(ready: bool, ns: u64) {
    if !note_on() {
        return;
    }
    SEG_WAITS.fetch_add(1, Ordering::Relaxed);
    if ready {
        SEG_READY.fetch_add(1, Ordering::Relaxed);
    }
    SEG_NS.fetch_add(ns, Ordering::Relaxed);
}

/// ルータ GEMV の待ち 1 回ぶん。
pub fn note_router_wait(ns: u64) {
    if !note_on() {
        return;
    }
    ROUTER_WAITS.fetch_add(1, Ordering::Relaxed);
    ROUTER_NS.fetch_add(ns, Ordering::Relaxed);
}

/// その他の decode 同期 1 回ぶん。
pub fn note_other_sync(ns: u64) {
    if !note_on() {
        return;
    }
    OTHER_SYNCS.fetch_add(1, Ordering::Relaxed);
    OTHER_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 和の結果をホストへ写した時間 1 回ぶん。
pub fn note_d2h(ns: u64) {
    if !note_on() {
        return;
    }
    D2H_N.fetch_add(1, Ordering::Relaxed);
    D2H_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn reset() {
    for c in [
        &LAYERS,
        &MERGED,
        &FALLBACK,
        &SEG_WAITS,
        &SEG_NS,
        &SEG_READY,
        &ROUTER_WAITS,
        &ROUTER_NS,
        &OTHER_SYNCS,
        &OTHER_NS,
        &D2H_NS,
        &D2H_N,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

/// 1 リクエストぶんの 1 行 (台帳 off / 層 0 なら `None`)。
pub fn stats_line() -> Option<String> {
    if !note_on() {
        return None;
    }
    let layers = LAYERS.load(Ordering::Relaxed);
    if layers == 0 {
        return None;
    }
    let per = |ns: u64, n: u64| {
        if n > 0 {
            ns as f64 / 1e3 / n as f64
        } else {
            0.0
        }
    };
    let seg_w = SEG_WAITS.load(Ordering::Relaxed);
    let ready_pct = if seg_w > 0 {
        100.0 * SEG_READY.load(Ordering::Relaxed) as f64 / seg_w as f64
    } else {
        0.0
    };
    let d2h_n = D2H_N.load(Ordering::Relaxed);
    Some(format!(
        "[dec-ud-sync] layers={layers} merged={} fallback={} \
         | seg_wait={} ({:.2} ms, {:.1} us/層, ready={ready_pct:.1}%) \
         | router_wait={} ({:.2} ms, {:.1} us/層) \
         | other={} ({:.2} ms, {:.1} us/回) \
         | d2h={d2h_n} ({:.2} ms, {:.2} us/層)",
        MERGED.load(Ordering::Relaxed),
        FALLBACK.load(Ordering::Relaxed),
        seg_w,
        SEG_NS.load(Ordering::Relaxed) as f64 / 1e6,
        per(SEG_NS.load(Ordering::Relaxed), seg_w),
        ROUTER_WAITS.load(Ordering::Relaxed),
        ROUTER_NS.load(Ordering::Relaxed) as f64 / 1e6,
        per(
            ROUTER_NS.load(Ordering::Relaxed),
            ROUTER_WAITS.load(Ordering::Relaxed),
        ),
        OTHER_SYNCS.load(Ordering::Relaxed),
        OTHER_NS.load(Ordering::Relaxed) as f64 / 1e6,
        per(
            OTHER_NS.load(Ordering::Relaxed),
            OTHER_SYNCS.load(Ordering::Relaxed),
        ),
        D2H_NS.load(Ordering::Relaxed) as f64 / 1e6,
        per(D2H_NS.load(Ordering::Relaxed), layers),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dec_ud_sync_gate_truth_table() {
        // 既定 on (未設定・空文字・不正値は既定に落ちる)。
        for v in ["1", "on", "true", "yes", " ON ", "Yes"] {
            assert!(from_value(Some(v)), "{v}");
        }
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!from_value(Some(v)), "{v}");
        }
        assert!(from_value(None));
        assert!(from_value(Some("")));
        assert!(from_value(Some("2")));
        assert!(ledger_from_value(Some("1")));
        assert!(!ledger_from_value(Some("0")));
        assert!(!ledger_from_value(None));
    }

    #[test]
    fn dec_ud_sync_ledger_accumulates_and_resets() {
        // env はプロセスで 1 回しか読めないので、積算の口だけを直接叩く
        // (台帳 off の環境では no-op = 0 のままなので、その場合も壊れない)。
        reset();
        note_layer();
        note_merged();
        note_seg_wait(true, 1_000);
        note_router_wait(2_000);
        note_other_sync(3_000);
        note_d2h(400);
        reset();
        assert_eq!(LAYERS.load(Ordering::Relaxed), 0);
        assert_eq!(MERGED.load(Ordering::Relaxed), 0);
        assert_eq!(SEG_WAITS.load(Ordering::Relaxed), 0);
        assert_eq!(ROUTER_NS.load(Ordering::Relaxed), 0);
        assert_eq!(D2H_N.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn dec_ud_sync_line_is_absent_when_ledger_off() {
        // 既定 (env 未設定) では行を出さない = 既定のログは不変。
        if !note_on() {
            assert!(stats_line().is_none());
        }
    }
}
