//! task 4450: decode の同期・ブロッキングコピーを **呼び出し箇所ごと** に数える台帳
//! (`DENNO_DEC_SYNC_AUDIT=1`、既定 off)。
//!
//! # なぜ要るか
//!
//! `[q4ledger]` の `sync` 列は `ctx.sync()` (= `cuCtxSynchronize`) と
//! `sync_stream()` (= null ストリームのイベント待ち) しか数えない。しかし decode の
//! 1 トークンには、それ以外の待ちが残る:
//!
//! - mix 鎖の `seg_ev::wait(8)` (ffn のルータ logits 待ち。48/token)
//! - 背景の expert 上げ直しストリームの `cuEventSynchronize` (up stream / up ring)
//! - shared expert の重なり drain
//! - `DevBuffer::to_vec` / `copy_from` の同期 `cuMemcpyDtoH` / `cuMemcpyHtoD`
//!   (= ドライバ内で待つ)
//!
//! nsys の「236 cuEventSynchronize/tok」がどこから来るかを、プロセス内のカウンタで
//! サイト別に読めるようにする。値・発行順は 1 つも変えない (計測だけ)。
//!
//! 既定 off では `enabled()` の分岐 1 回で何もしない。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// `DENNO_DEC_SYNC_AUDIT`: 1 でサイト別カウンタを積む。**既定 off**。
/// 名前は一意にする (走査が `ENV` を他ファイルの同名の定数と取り違える)。
pub const DEC_SYNC_AUDIT_ENV: &str = "DENNO_DEC_SYNC_AUDIT";

/// [`ENV`] の解釈 (純関数)。既定 off。
pub fn from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, false)
}

/// [`ENV`] をプロセスで 1 回だけ読む。
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // リテラル既定は `bool_or(.., false)` の形で書く (既定台帳の走査が読む)。
        denno_telemetry::env_parse::bool_or(std::env::var(DEC_SYNC_AUDIT_ENV).ok().as_deref(), false)
    })
}

/// サイトの番号。並びは [`NAMES`] と一致させる。
pub mod site {
    /// mix 鎖の `seg_ev::wait(8)` (ffn のルータ logits 待ち)。
    pub const MIX_CHAIN: usize = 0;
    /// `sync_stream()` の null ストリーム待ち (`seg_ev` slot 7)。
    pub const DEC_SYNC_STREAM: usize = 1;
    /// seg 経路 / その他の `seg_ev::wait` (slot 0/1/5/9 など)。
    pub const SEG_WAIT: usize = 2;
    /// `ctx.sync()` (= `cuCtxSynchronize`、文脈全体の drain)。
    pub const CTX_SYNC: usize = 3;
    /// expert 段の寄与 D2H の完了待ち (`exp_d2h_wait`)。
    pub const EXP_D2H: usize = 4;
    /// 背景の expert 上げ直し (up stream) の同期。
    pub const BG_UP_SYNC: usize = 5;
    /// 背景の expert 上げ直し (up ring) の枠再利用待ち。
    pub const BG_UP_RING: usize = 6;
    /// shared expert の重なり drain。
    pub const SHARED_OVERLAP: usize = 7;
    /// 同期 `cuMemcpyDtoH` (`to_vec` / `to_slice`)。
    pub const SYNC_D2H: usize = 8;
    /// 同期 `cuMemcpyHtoD` (`copy_from` / `copy_from_at`)。
    pub const SYNC_H2D: usize = 9;
    /// 既定ストリームのイベント待ち (`sync_default_stream`。expert / router /
    /// mix の完了待ちで、decode では expert の 46 回/tok が主)。
    pub const DEFAULT_WAIT: usize = 10;
}

/// サイト数。
pub const N_SITES: usize = 11;

/// サイト名 ([`site`] の番号順)。
pub const NAMES: [&str; N_SITES] = [
    "mix_chain",
    "dec_sync_stream",
    "seg_wait",
    "ctx_sync",
    "exp_d2h",
    "bg_up_sync",
    "bg_up_ring",
    "shared_overlap",
    "sync_d2h",
    "sync_h2d",
    "default_wait",
];

static COUNT: [AtomicU64; N_SITES] = [const { AtomicU64::new(0) }; N_SITES];
static NS: [AtomicU64; N_SITES] = [const { AtomicU64::new(0) }; N_SITES];

/// サイト `site` の 1 回ぶんを積む (`ns` は待ち/コピーの実時間)。
#[inline]
pub fn note(site: usize, ns: u64) {
    if !enabled() {
        return;
    }
    if site < N_SITES {
        COUNT[site].fetch_add(1, Ordering::Relaxed);
        NS[site].fetch_add(ns, Ordering::Relaxed);
    }
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn reset() {
    for i in 0..N_SITES {
        COUNT[i].store(0, Ordering::Relaxed);
        NS[i].store(0, Ordering::Relaxed);
    }
}

/// 1 リクエストぶんの 1 行 (ゲート off / 1 回も通らなければ `None`)。
pub fn stats_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let mut any = false;
    let mut parts = Vec::new();
    for i in 0..N_SITES {
        let c = COUNT[i].load(Ordering::Relaxed);
        if c == 0 {
            continue;
        }
        any = true;
        let ns = NS[i].load(Ordering::Relaxed);
        let ms = ns as f64 / 1e6;
        let us = ns as f64 / 1e3 / c as f64;
        parts.push(format!("{}={c} ({ms:.2}ms, {us:.1}us)", NAMES[i]));
    }
    if !any {
        return None;
    }
    Some(format!("[dec-sync-audit] {}", parts.join(" | ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dec_sync_audit_gate_truth_table() {
        for v in ["1", "on", "true", "yes", " ON "] {
            assert!(from_value(Some(v)), "{v}");
        }
        for v in ["0", "off", "false", "no", ""] {
            assert!(!from_value(Some(v)), "{v}");
        }
        assert!(!from_value(None));
    }

    #[test]
    fn dec_sync_audit_note_and_reset_do_not_panic() {
        // env はプロセスで 1 回しか読めない。off の環境では note は no-op、
        // on の環境では積む。どちらでも reset で 0 に戻ることを確かめる。
        note(site::MIX_CHAIN, 1_000);
        note(site::CTX_SYNC, 2_000);
        // 範囲外は無視される。
        note(N_SITES + 3, 5_000);
        reset();
        for i in 0..N_SITES {
            assert_eq!(COUNT[i].load(Ordering::Relaxed), 0, "site {i}");
            assert_eq!(NS[i].load(Ordering::Relaxed), 0, "site {i}");
        }
        assert!(stats_line().is_none());
    }
}
