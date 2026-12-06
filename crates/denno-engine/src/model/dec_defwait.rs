//! task 4480: decode の層ごとの待ちを **1 API 発** に畳むゲート
//! (`DENNO_DEC_DEFWAIT_CUT`、既定 off)。
//!
//! # 何を消すか
//!
//! `REPORT_P4450.md` (t4450c) のサイト別台帳では、decode 1 トークンの待ちのうち
//! 時間で大きいのが 2 つだった:
//!
//! - `default_wait` = `sync_default_stream()` (`cuEventRecord` + `cuEventSynchronize`
//!   の **2 発**): 48/tok (expert 46 + router 2)、29 us/回で 1.39 ms/tok
//! - `ctx_sync` = `cuCtxSynchronize` (文脈全体の drain): 15/tok
//!   (full attn 12 + head 1 + loop 2)、79 us/回で 1.18 ms/tok
//!
//! このゲートは、どちらも **待つ範囲を変えずに** 次のように置き換える:
//!
//! - full attn の `ctx.sync_decode()` → null ストリーム 1 本の
//!   `cuStreamSynchronize`。文脈全体 (背景の expert 上げ直し・shared の side
//!   stream) は待たない。待つのはこのスレッドが null ストリームへ積んだ仕事だけ。
//! - expert 層の `sync_default_or_ctx()` → 同じ `cuStreamSynchronize` 1 発。
//!   イベントの record + wait の 2 発が 1 発になる (イベントの再利用も無くなる)。
//!
//! # 消せないもの (REPORT_P4480 に全部書いた)
//!
//! expert の 46 回は「この層の和 (`dno_dec_exp_sum`) の結果をホストが読む」ための
//! **依存待ちそのもの**。100% ヒットの層でも、和の出力は pinned のホストバッファへ
//! 直接書かれ (`DENNO_DEC_EXP_SUM_ZC`)、直後の残余加算と次層の入力 H2D がホストで
//! 走るので、待たずに先へ進めない。呼び出しを減らすには層の出力をデバイスに
//! 残したまま残余加算と次層の入力までデバイスで閉じる必要があり、このタスクの
//! 範囲外。したがってこのゲートが変えるのは **API の本数と待つ範囲**だけで、
//! 待ちの回数 (48/tok) は変わらない。
//!
//! 既定 off では `enabled()` の分岐 1 回で何もしない。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// `DENNO_DEC_DEFWAIT_CUT`: 1 で層ごとの待ちを `cuStreamSynchronize` 1 発にする。
/// **既定 off**。名前は一意にする (走査が `ENV` を他ファイルの同名の定数と取り違える)。
pub const DEFWAIT_CUT_ENV: &str = "DENNO_DEC_DEFWAIT_CUT";

/// [`DEFWAIT_CUT_ENV`] の解釈 (純関数)。既定 off。
pub fn from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, false)
}

/// [`DEFWAIT_CUT_ENV`] をプロセスで 1 回だけ読む。
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // リテラル既定は `bool_or(.., false)` の形で書く (既定台帳の走査が読む)。
        denno_telemetry::env_parse::bool_or(std::env::var(DEFWAIT_CUT_ENV).ok().as_deref(), false)
    })
}

/// full attn の待ちを `cuStreamSynchronize` に置き換えた回数。
static ATTN_CUTS: AtomicU64 = AtomicU64::new(0);
/// expert 層の待ちを `cuStreamSynchronize` に置き換えた回数。
static EXP_CUTS: AtomicU64 = AtomicU64::new(0);
/// `cuStreamSynchronize` が引けず従来の待ちへ落ちた回数。
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// full attn の 1 回ぶんを積む。
#[inline]
pub fn note_attn() {
    ATTN_CUTS.fetch_add(1, Ordering::Relaxed);
}

/// expert 層の 1 回ぶんを積む。
#[inline]
pub fn note_exp() {
    EXP_CUTS.fetch_add(1, Ordering::Relaxed);
}

/// 従来の待ちへ落ちた 1 回ぶんを積む。
#[inline]
pub fn note_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// 積算を 0 に戻す (リクエスト終端 / テスト)。
pub fn reset() {
    ATTN_CUTS.store(0, Ordering::Relaxed);
    EXP_CUTS.store(0, Ordering::Relaxed);
    FALLBACKS.store(0, Ordering::Relaxed);
}

/// 発火の証拠の 1 行 (ゲート off / 1 回も通らなければ `None`)。
pub fn stats_line() -> Option<String> {
    stats_line_with(enabled())
}

/// [`stats_line`] の本体 (ゲートの真偽を引数で受ける = テストで両側を踏める)。
pub fn stats_line_with(on: bool) -> Option<String> {
    if !on {
        return None;
    }
    let attn = ATTN_CUTS.load(Ordering::Relaxed);
    let exp = EXP_CUTS.load(Ordering::Relaxed);
    let fb = FALLBACKS.load(Ordering::Relaxed);
    if attn == 0 && exp == 0 && fb == 0 {
        return None;
    }
    Some(format!(
        "[dec-defwait] attn_stream={attn} exp_stream={exp} fallback={fb}"
    ))
}

/// 起動 1 行 (lab の COND が env を届けたかを確かめる)。
pub fn boot_line_with(on: bool) -> String {
    format!(
        "[flash] dec-defwait-cut: {} ({DEFWAIT_CUT_ENV})",
        if on { "on" } else { "off" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dec_defwait_gate_truth_table() {
        for v in ["1", "on", "true", "yes", " ON "] {
            assert!(from_value(Some(v)), "{v}");
        }
        for v in ["0", "off", "false", "no", "", "2", "abc"] {
            assert!(!from_value(Some(v)), "{v}");
        }
        assert!(!from_value(None), "未設定は off");
    }

    #[test]
    fn dec_defwait_line_counts_and_resets() {
        reset();
        assert!(stats_line_with(true).is_none(), "0 回なら行を出さない");
        note_attn();
        note_attn();
        note_exp();
        let line = stats_line_with(true).expect("1 回でも通れば行が出る");
        assert!(line.contains("attn_stream=2"), "{line}");
        assert!(line.contains("exp_stream=1"), "{line}");
        assert!(line.contains("fallback=0"), "{line}");
        assert!(
            stats_line_with(false).is_none(),
            "ゲート off は行を出さない"
        );
        reset();
        assert!(stats_line_with(true).is_none(), "reset で 0 に戻る");
    }

    #[test]
    fn dec_defwait_boot_line_names_the_gate() {
        assert!(boot_line_with(true).contains("on"));
        assert!(boot_line_with(false).contains("off"));
        assert!(boot_line_with(false).contains(DEFWAIT_CUT_ENV));
    }
}
