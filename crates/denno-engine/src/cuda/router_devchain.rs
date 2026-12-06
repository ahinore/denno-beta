//! task 4455: decode の MoE 入口で、ルータの softmax + top-k + 再正規化を
//! **デバイスで** 回す (`DENNO_DEC_MOE_DEVCHAIN`、既定 off)。
//!
//! # なぜ要るか
//!
//! task 4450 の台帳 (`[dec-sync-audit]`) で、定常 decode の host 待ちは
//! `mix_chain 97/tok` + `ctx_sync 15/tok` + `default_wait 48/tok`。うち
//! `mix_chain` は ffn mix の鎖の末尾に載せたルータ GEMV の logits
//! (512 f32 = 2 KB) を待つためのもの。100% VRAM ヒットの層でも、鎖は
//! **512 本の logits を丸ごと D2H** してからホストで softmax と top-k を回す。
//!
//! ここでは鎖の中で `dno_router_softmax_topk` (task 225 の prefill 用カーネル、
//! `kernels/kernels_router225.ptx`) を 1 発撃ち、ホストへは **選んだ k 個の
//! index と重みと rowsum だけ** (k=8 で 68 B) を降ろす。512 f32 の D2H と、
//! ホストの softmax + top-k + 再正規化 (1 層 1〜2 us) が消える。
//!
//! # 数値
//!
//! softmax の和の結合順がホストの「index 昇順の逐次和」と違う (カーネルは
//! レーン内の部分和 → warp 固定木)。丸めだけの差で、選択規則 (値の降順・同値は
//! 小さい index・出力は index 昇順) と再正規化の加算順はホストと同一。
//! 決定論は保つ。既定 off なので、採否は lab の A/B で決める。
//!
//! # fail closed
//!
//! PTX が読めない / 形が合わない (k > 32、ne > 1024) / 控えの層・位置が
//! 一致しない、のどれかなら `None` を返し、呼び出し側は従来のホスト経路へ
//! 落ちる。そのときは `ROUTER_FILLED` も落とすので、古い pinned の logits を
//! 読むことはない (呼び出し側は `gemv_label` で計算し直す)。

use anyhow::Result;
use std::cell::RefCell;
use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{check, lib, Scratch, CUdeviceptr, CudaCtx, DevBuffer, PinMem};

/// `DENNO_DEC_MOE_DEVCHAIN`: 1 で decode のルータ選択をデバイスで回す。
/// **既定 off** (採否は lab の A/B で決める)。
pub const DEC_MOE_DEVCHAIN_ENV: &str = "DENNO_DEC_MOE_DEVCHAIN";

/// [`DEC_MOE_DEVCHAIN_ENV`] の解釈 (純関数)。既定 off。
pub fn devchain_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, false)
}

#[cfg(test)]
thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// テストが env を立てずに on/off を強制する (`None` で env の解釈へ戻る)。
#[cfg(test)]
pub(crate) fn set_for_test(v: Option<bool>) {
    FORCE.with(|c| c.set(v));
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn devchain_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // リテラル既定は `bool_or(.., false)` の形で書く (既定台帳の走査が読む)。
        denno_telemetry::env_parse::bool_or(std::env::var(DEC_MOE_DEVCHAIN_ENV).ok().as_deref(), false)
    })
}

/// カーネルの前提 (`dno_router_softmax_topk` と同じ)。純関数。
///
/// 1 <= k <= 32 / 1 <= ne <= 1024 / k <= ne。
pub fn plan_ok(ne: usize, k: usize) -> bool {
    (1..=32).contains(&k) && (1..=1024).contains(&ne) && k <= ne
}

/// 発火の証拠 (デバイスで選択が確定した回数 / 降ろした logits の代わりに
/// 降ろしたバイト数)。リクエスト終端で 1 行にする。
static HITS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

/// 発火行 (`1 回も通っていなければ None`)。
pub fn devchain_line() -> Option<String> {
    let hits = HITS.load(Ordering::Relaxed);
    if hits == 0 {
        return None;
    }
    let bytes = BYTES.load(Ordering::Relaxed);
    Some(format!(
        "[dec-moe-devchain] hits={hits} d2h_bytes={bytes} (logits 2KB/層 を置き換え)"
    ))
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn devchain_reset() {
    HITS.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
}

/// デバイス側の作業域。sels (u32 x k) | wts (f32 x k) | rowsum (f32 x 1) を
/// **1 本の連続バッファ**に置き、D2H も 1 回で済ませる (1 層あたり 68 B)。
struct DevScratch {
    blob: Option<DevBuffer>,
    hblob: Option<PinMem>,
}

thread_local! {
    static SC: RefCell<DevScratch> = const {
        RefCell::new(DevScratch {
            blob: None,
            hblob: None,
        })
    };
}

/// 鎖が積んだ 1 層ぶんの控え。`take` が消費する。
#[derive(Clone, Copy)]
struct Pending {
    layer: usize,
    ne: usize,
    k: usize,
}

thread_local! {
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
}

/// 鎖の中から呼ぶ: `logits` (デバイス) から softmax + top-k + 再正規化を行い、
/// `k` 個の index / 重み / rowsum だけを pinned へ非同期で降ろす。
///
/// 同期はしない (鎖の末尾の同期がそのまま届ける)。`Ok(false)` は
/// 「デバイスでやらなかった」= 呼び出し側は従来どおり全 logits を D2H する。
pub(crate) fn enqueue(
    ctx: &CudaCtx,
    logits: CUdeviceptr,
    layer: usize,
    ne: usize,
    k: usize,
) -> Result<bool> {
    if !devchain_enabled() || logits == 0 || !plan_ok(ne, k) {
        return Ok(false);
    }
    let Some(fns) = super::gemm::router_dev_fns(ctx) else {
        return Ok(false);
    };
    let l = lib()?;
    let dtoh = l.memcpy_dtoh_async;
    SC.with(|cell| -> Result<bool> {
        let mut s = cell.borrow_mut();
        let DevScratch { blob, hblob } = &mut *s;
        let total = (2 * k + 1) * 4;
        Scratch::ensure(blob, total)?;
        Scratch::ensure_pin(hblob, total)?;
        let dblob = blob.as_ref().expect("ensure 済み");
        let hb = hblob.as_ref().expect("ensure 済み");
        // sels (u32 x k) | wts (f32 x k) | rowsum (f32 x 1)
        let (dsel, dwt, drs) = (
            dblob.ptr(),
            dblob.ptr() + (k * 4) as u64,
            dblob.ptr() + (2 * k * 4) as u64,
        );
        // カーネル: grid = ceil(nt/4) (nt = 1 なので 1) / block = 128。
        // grid は変数で渡す (`kernel_launch_grid_shapes_bound_block_idx_smem_rows`
        // が「cuda.rs の grid はすべて静的解決できない」を固定している)。
        let nt = 1usize;
        let grid = nt.div_ceil(4) as u32;
        let (mut pl, mut ps, mut pwt, mut prs) = (logits, dsel, dwt, drs);
        let (mut nt_c, mut ne_c, mut k_c) = (nt as c_int, ne as c_int, k as c_int);
        let mut args = [
            &mut pl as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut pwt as *mut _ as *mut c_void,
            &mut prs as *mut _ as *mut c_void,
            &mut nt_c as *mut _ as *mut c_void,
            &mut ne_c as *mut _ as *mut c_void,
            &mut k_c as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch_async(fns.kernel, (grid, 1, 1), (128, 1, 1), 0, &mut args)?;
            // sels / wts / rowsum は 1 本の連続バッファなので、D2H は 1 回だけ。
            check(
                dtoh(hb.ptr, dblob.ptr(), total, std::ptr::null_mut()),
                "cuMemcpyDtoHAsync (dec devchain)",
            )?;
        }
        crate::prof::mark_d2h_src(crate::prof::D2H_SRC_LINEAR);
        PENDING.with(|p| {
            *p.borrow_mut() = Some(Pending { layer, ne, k });
        });
        Ok(true)
    })
}

/// 鎖の同期のあとに呼ぶ: この層の選択がデバイスで確定していれば取り出す。
///
/// `None` は「デバイスでやっていない」または「控えがこの層のものでない」。
/// どちらの場合も `ROUTER_FILLED` / `ROUTER_SYNCED` を落とすので、呼び出し側は
/// 従来のホスト経路 (`gemv_label`) で計算し直すこと。
pub fn take(layer: usize, ne: usize, k: usize) -> Option<(Vec<usize>, Vec<f32>, f32)> {
    let p = PENDING.with(|p| p.borrow_mut().take());
    let Some(p) = p else {
        return None;
    };
    // 控えは 1 層ぶん。どのみちこの層で消費し切る。
    super::gemm::router_filled_clear();
    if p.layer != layer || p.ne != ne || p.k != k {
        return None;
    }
    let out = SC.with(|cell| -> Option<(Vec<usize>, Vec<f32>, f32)> {
        let s = cell.borrow();
        let hb = s.hblob.as_ref()?;
        let f = hb.as_slice::<f32>();
        if f.len() < 2 * k + 1 {
            return None;
        }
        // sels は u32 のビット列として同じバッファに置いてある。
        let sel: Vec<usize> = f[..k].iter().map(|&v| v.to_bits() as usize).collect();
        Some((sel, f[k..2 * k].to_vec(), f[2 * k]))
    });
    if out.is_some() {
        HITS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add((k * 8 + 4) as u64, Ordering::Relaxed);
    }
    out
}

/// 控えを落とす (トークンの入口。前のトークンの選択を持ち越さない)。
pub fn token_start() {
    PENDING.with(|p| {
        let _ = p.borrow_mut().take();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dec_moe_devchain_gate_truth_table() {
        for v in ["1", "on", "true", "yes", " ON "] {
            assert!(devchain_from_value(Some(v)), "{v}");
        }
        for v in ["0", "off", "false", "no", ""] {
            assert!(!devchain_from_value(Some(v)), "{v}");
        }
        assert!(!devchain_from_value(None), "未設定は既定 off");
    }

    #[test]
    fn dec_moe_devchain_plan_bounds() {
        assert!(plan_ok(512, 8), "実形 (ne=512, k=8) を受けない");
        assert!(plan_ok(1, 1));
        assert!(!plan_ok(512, 0), "k=0 を受けた");
        assert!(!plan_ok(512, 33), "k>32 を受けた");
        assert!(!plan_ok(1025, 8), "ne>1024 を受けた");
        assert!(!plan_ok(4, 8), "k>ne を受けた");
    }

    #[test]
    fn dec_moe_devchain_take_without_pending_is_none() {
        token_start();
        assert!(take(0, 512, 8).is_none());
    }
}
