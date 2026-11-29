//! task 3015: 多トークン検証 (`forward_verify_m`) の SSM / HC-mix 射影を
//! **重み 1 回読み**の多列 (m = 2..=4) Q8_0 GEMV にまとめる
//! (`DENNO_CUDA_DEC_MT_MCOL`、**既定 off**)。
//!
//! カーネルは task 2435 の `kernels_mix_mcol.cu` (`dno_mix_gemv_q8_0_mcol`) を
//! そのまま使う。1 ブロックが rows 行 × np 対を持ち、1 対 (64 要素) の重みを
//! **1 回だけ読んで** m 列ぶんの内積に使い回す。1 列ぶんの演算列は
//! `kernels_mix_dn8.cu` と同一 (4 アキュムレータ / 対の昇順 1 本) なので、
//! 列 c の値は「x の列 c を dn8 で撃った値」とビット一致する。
//!
//! どこで撃つか: [`crate::cuda::CudaCtx::moe_gemm_dev`] の入口。多トークン検証の
//! 層優先バッチ (`forward_prefill_batch_core`) は、nt = 2..=4 の射影を
//! `gemv_batch` → `gemm_try` → `moe_gemm_dev` に流すので、SSM の qkv / out と
//! HC-mix の down / up (既定モデルでは Q8_0) がここ 1 か所でまとめて対象になる。
//!
//! ゲート off では [`dec_mt_mcol_pick`] が即 `None` を返し、従来の GEMM 経路は
//! 1 バイトも変わらない。PTX が無い / 形が合わないときも静かに従来経路へ落ちる。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::cuda::{launch_mix_mcol, mix_mcol_kernels, mix_mcol_plan, MixMcolPlan, MIX_MCOL_MAX_M};
use crate::kquant::GgmlType;

/// `DENNO_CUDA_DEC_MT_MCOL` の値の解釈 (純関数)。明示的な真値だけ on。
pub fn dec_mt_mcol_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

#[cfg(test)]
pub(crate) static DEC_MT_MCOL_FORCE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// テスト用: ゲートを強制する (None = env の解釈)。
#[cfg(test)]
pub(crate) fn set_dec_mt_mcol_for_test(v: Option<bool>) {
    DEC_MT_MCOL_FORCE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_CUDA_DEC_MT_MCOL` (**既定 off**)。
pub(crate) fn dec_mt_mcol_on() -> bool {
    #[cfg(test)]
    {
        match DEC_MT_MCOL_FORCE.load(Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        dec_mt_mcol_from_value(std::env::var("DENNO_CUDA_DEC_MT_MCOL").ok().as_deref())
    })
}

/// 呼び出し側 ([`crate::cuda::CudaCtx::moe_gemm_dev`]) の判定 (純関数)。
///
/// `ty` が Q8_0 / `nt` が 2..=4 / `row_bytes == n_in / 32 * 34` / 形が
/// [`mix_mcol_plan`] を通るときだけ `Some((plan, m))`。ゲート off は `None`。
///
/// 数: `Some` を返した回数を [`dec_mt_mcol_tries`] に積む (発火の証拠。
/// 起動の成否は GPU が要るので、決定段の回数を数える)。
pub fn dec_mt_mcol_pick(
    ty: GgmlType,
    nt: usize,
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
) -> Option<(MixMcolPlan, usize)> {
    if !dec_mt_mcol_on() || !matches!(ty, GgmlType::Q8_0) {
        return None;
    }
    if !(2..=MIX_MCOL_MAX_M).contains(&nt) {
        return None;
    }
    if n_in % 32 != 0 || row_bytes != n_in / 32 * 34 {
        return None;
    }
    let plan = mix_mcol_plan(n_in, n_out, nt)?;
    DEC_MT_MCOL_TRIES.fetch_add(1, Ordering::Relaxed);
    Some((plan, nt))
}

/// 多列カーネルが載っているか (PTX の有無。テスト / 診断用)。
pub fn dec_mt_mcol_loaded() -> bool {
    mix_mcol_kernels().is_some()
}

/// mcol を 1 本積み、起動回数を数える。
pub(crate) fn dec_mt_mcol_launch(
    ctx: &crate::cuda::CudaCtx,
    plan: &MixMcolPlan,
    w: crate::cuda::CUdeviceptr,
    x: crate::cuda::CUdeviceptr,
    o: crate::cuda::CUdeviceptr,
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
) -> anyhow::Result<()> {
    launch_mix_mcol(ctx, plan, w, x, o, n_in, n_out, row_bytes)?;
    DEC_MT_MCOL_HITS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// 決定段 ([`dec_mt_mcol_pick`]) が `Some` を返した回数。
static DEC_MT_MCOL_TRIES: AtomicU64 = AtomicU64::new(0);

/// 実際に起動した回数。
static DEC_MT_MCOL_HITS: AtomicU64 = AtomicU64::new(0);

/// 決定段の回数 (テスト / 診断用)。
pub fn dec_mt_mcol_tries() -> u64 {
    DEC_MT_MCOL_TRIES.load(Ordering::Relaxed)
}

/// 起動の回数 (テスト / 診断用)。
pub fn dec_mt_mcol_hits() -> u64 {
    DEC_MT_MCOL_HITS.load(Ordering::Relaxed)
}

/// 集計を 0 に戻す (リクエスト終端)。
pub fn dec_mt_mcol_reset() {
    DEC_MT_MCOL_TRIES.store(0, Ordering::Relaxed);
    DEC_MT_MCOL_HITS.store(0, Ordering::Relaxed);
}

/// `[dec-mt-mcol]` の 1 行 (ゲート on のときだけ = 発火の証拠)。
pub fn dec_mt_mcol_line() -> Option<String> {
    if !dec_mt_mcol_on() {
        return None;
    }
    Some(format!(
        "[dec-mt-mcol] on tries={} hits={} loaded={}",
        dec_mt_mcol_tries(),
        dec_mt_mcol_hits(),
        dec_mt_mcol_loaded()
    ))
}

#[cfg(test)]
mod dec_mt_mcol_tests {
    use super::*;

    fn q8_row_bytes(n_in: usize) -> usize {
        n_in / 32 * 34
    }

    /// task 3015: `DENNO_CUDA_DEC_MT_MCOL` の真理値表。**既定 off**。
    #[test]
    fn task3015_dec_mt_mcol_gate_truth_table() {
        for on in ["1", "on", "true", "yes", " TRUE "] {
            assert!(dec_mt_mcol_from_value(Some(on)), "{on:?} を off と読んだ");
        }
        for off in ["0", "off", "false", "no", "", " x "] {
            assert!(!dec_mt_mcol_from_value(Some(off)), "{off:?} を on と読んだ");
        }
        assert!(!dec_mt_mcol_from_value(None), "既定が on");
        set_dec_mt_mcol_for_test(Some(true));
        assert!(dec_mt_mcol_on());
        set_dec_mt_mcol_for_test(Some(false));
        assert!(!dec_mt_mcol_on());
        set_dec_mt_mcol_for_test(None);
    }

    /// task 3015: 多トークン検証の実形 (SSM qkv / ssm out / mix down / mix up) が
    /// 通り、nt = 1 と 5 は落ちること。決定段の回数も数える (発火の証拠)。
    #[test]
    fn task3015_dec_mt_mcol_pick_real_shapes() {
        let q8 = GgmlType::Q8_0;
        // SSM qkv (e = 2,560 -> conv_dim 16,384) / out (6,144 -> 2,560)
        let shapes = [
            (2560usize, 16384usize),
            (6144, 2560),
            (10240, 320), // mix down
            (320, 10240), // mix up
        ];
        set_dec_mt_mcol_for_test(Some(false));
        for (k, n) in shapes {
            assert!(
                dec_mt_mcol_pick(q8, 3, k, n, q8_row_bytes(k)).is_none(),
                "ゲート off で選ばれた (k={k}, n={n})"
            );
        }
        set_dec_mt_mcol_for_test(Some(true));
        let t0 = dec_mt_mcol_tries();
        for (k, n) in shapes {
            for m in 2..=4usize {
                assert!(
                    dec_mt_mcol_pick(q8, m, k, n, q8_row_bytes(k)).is_some(),
                    "ゲート on で実形が選ばれない (k={k}, n={n}, m={m})"
                );
            }
        }
        assert_eq!(
            dec_mt_mcol_tries() - t0,
            shapes.len() as u64 * 3,
            "決定段の回数が合わない (分岐に到達していない)"
        );
        // 1 列 (通常 decode) と 5 列は受けない。
        assert!(dec_mt_mcol_pick(q8, 1, 2560, 16384, q8_row_bytes(2560)).is_none());
        assert!(dec_mt_mcol_pick(q8, 5, 2560, 16384, q8_row_bytes(2560)).is_none());
        // row_bytes が Q8_0 の式と違う / Q8_0 以外は受けない。
        assert!(dec_mt_mcol_pick(q8, 3, 2560, 16384, q8_row_bytes(2560) + 2).is_none());
        assert!(dec_mt_mcol_pick(GgmlType::Q6K, 3, 2560, 16384, q8_row_bytes(2560)).is_none());
        set_dec_mt_mcol_for_test(None);
    }

    /// task 3015: `[dec-mt-mcol]` はゲート off で出さない (既定で 1 行も増やさない)。
    #[test]
    fn task3015_dec_mt_mcol_line_only_when_on() {
        set_dec_mt_mcol_for_test(Some(false));
        assert!(dec_mt_mcol_line().is_none());
        set_dec_mt_mcol_for_test(Some(true));
        let line = dec_mt_mcol_line().expect("ゲート on で行が出ない");
        assert!(line.starts_with("[dec-mt-mcol] on tries="), "{line}");
        set_dec_mt_mcol_for_test(None);
    }
}
