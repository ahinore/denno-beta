//! task 1650: デバイス側 greedy argmax (`DENNO_CUDA_DEV_ARGMAX`、既定 off)。
//!
//! decode は 1 トークンごとに語彙ぶんの logits (248,320 x 4 B ~ 1 MB) を D2H して
//! CPU で argmax している。temp == 0 (貪欲) で、繰り返し罰・文法マスク・投機が
//! 無いステップでは、必要なのは **勝った添字 1 個** だけなので、デバイス上で
//! argmax して 4 B だけ戻す。
//!
//! カーネルは `kernels/kernels_dec_argmax.cu` の 2 本:
//!   - `dno_argmax_partial`: 1 ブロック = 連続した `chunk` 要素の最大 (値, 添字)
//!   - `dno_argmax_final`  : ブロック間の木 (1 ブロック、`nblk <= 1024`)
//!
//! 数値契約は **token id の一致**: [`crate::sampler::argmax_first`] と同じ添字を
//! 返す (同点は先頭、NaN は無視、全部 NaN なら 0、-inf だけなら最初の -inf)。
//! 丸め演算は無く、比較と木の形だけなので決定的。
//!
//! PTX は実行時に読む (`DENNO_DEV_ARGMAX_PTX` で差し替え可)。読めなければ
//! `None` を焼き付けて従来経路 (1 MB D2H + CPU argmax) へ落ちる (fail closed)。

use anyhow::{bail, Result};
use std::ffi::c_void;
use std::os::raw::{c_char, c_int};

use super::{check, lib, CUfunction, CUmodule, CudaCtx, DevBuffer, CUDA_SUCCESS};

use crate::cuda::PinMem;

/// ゲートの env 名 (既定 off)。
pub const ENV: &str = "DENNO_CUDA_DEV_ARGMAX";

/// 1 ブロックのスレッド数 (カーネル側の `blockDim.x`)。固定 = 木の形が固定。
pub const ARGMAX_THREADS: usize = 256;

/// grid の上限 (ブロック間の木を 1 ブロックで畳める範囲)。
pub const ARGMAX_MAX_BLOCKS: usize = 256;

/// ゲートの解釈 (純関数)。
pub fn dev_argmax_from_value(v: Option<&str>) -> bool {
    // task 3515: 既定 on (lab t3515a の台帳で head 段 60.0 -> 53.7 ms/128tok、
    // sample 1.9 -> 0.0、decode 中央値 9.8 不変、md5 全 COND SAME、errors 0)。
    // 切り戻しは `DENNO_CUDA_DEV_ARGMAX=0`。未設定は on、typo は off。
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no" | "") => false,
        None => true,
        _ => false,
    }
}

#[cfg(test)]
thread_local! {
    /// テストが env を立てずに on/off を強制する。
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// テストが env を立てずに on/off を強制する (`None` で env の解釈へ戻る)。
#[cfg(test)]
pub(crate) fn set_for_test(v: Option<bool>) {
    FORCE.with(|c| c.set(v));
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn dev_argmax_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dev_argmax_from_value(std::env::var(ENV).ok().as_deref()))
}

/// 起動形 (純関数)。`n == 0` は `None`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArgmaxPlan {
    /// `dno_argmax_partial` の grid / ブロック数
    pub blocks: u32,
    /// 1 ブロックのスレッド数 (固定)
    pub threads: u32,
    /// 1 ブロックが担当する要素数
    pub chunk: u32,
}

/// `n` から起動形を決める。決定的 (n だけで決まる)。
pub fn argmax_plan(n: usize) -> Option<ArgmaxPlan> {
    if n == 0 {
        return None;
    }
    let blocks = ((n + ARGMAX_THREADS - 1) / ARGMAX_THREADS)
        .min(ARGMAX_MAX_BLOCKS)
        .max(1);
    let chunk = (n + blocks - 1) / blocks;
    Some(ArgmaxPlan {
        blocks: blocks as u32,
        threads: ARGMAX_THREADS as u32,
        chunk: chunk as u32,
    })
}

// ---------------------------------------------------------------------------
// カーネルの読み込み (実行時・初回だけ)
// ---------------------------------------------------------------------------

struct ArgmaxKernels {
    #[allow(dead_code)]
    module: CUmodule,
    partial: CUfunction,
    fin: CUfunction,
}

unsafe impl Send for ArgmaxKernels {}

unsafe impl Sync for ArgmaxKernels {}

static KERNELS: std::sync::OnceLock<Option<ArgmaxKernels>> = std::sync::OnceLock::new();

fn ptx_path() -> std::path::PathBuf {
    match std::env::var("DENNO_DEV_ARGMAX_PTX") {
        Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
        _ => std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_dec_argmax.ptx"),
    }
}

fn kernels() -> Option<&'static ArgmaxKernels> {
    KERNELS
        .get_or_init(|| {
            let path = ptx_path();
            let mut image = match std::fs::read(&path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!(
                        "[dev-argmax] PTX が読めない ({}) : {e} → 従来経路",
                        path.display()
                    );
                    return None;
                }
            };
            image.push(0); // cuModuleLoadData は NUL 終端を期待する
            let l = lib().ok()?;
            let mut module: CUmodule = std::ptr::null_mut();
            unsafe {
                if (l.module_load_data)(&mut module, image.as_ptr() as *const c_void) != CUDA_SUCCESS
                {
                    eprintln!("[dev-argmax] cuModuleLoadData 失敗 → 従来経路");
                    return None;
                }
                let mut partial: CUfunction = std::ptr::null_mut();
                let mut fin: CUfunction = std::ptr::null_mut();
                let rc1 = (l.module_get_function)(
                    &mut partial,
                    module,
                    b"dno_argmax_partial\0".as_ptr() as *const c_char,
                );
                let rc2 = (l.module_get_function)(
                    &mut fin,
                    module,
                    b"dno_argmax_final\0".as_ptr() as *const c_char,
                );
                if rc1 != CUDA_SUCCESS || rc2 != CUDA_SUCCESS {
                    eprintln!(
                        "[dev-argmax] PTX に dno_argmax_partial / dno_argmax_final が無い → 従来経路"
                    );
                    return None;
                }
                Some(ArgmaxKernels {
                    module,
                    partial,
                    fin,
                })
            }
        })
        .as_ref()
}

/// デバイス argmax が撃てる状態か (ゲート + CUDA + PTX)。載せる前の判定に使う。
pub fn dev_argmax_ready() -> bool {
    super::cuda_enabled() && kernels().is_some()
}

// ---------------------------------------------------------------------------
// スクラッチ (thread_local・grow-only)
// ---------------------------------------------------------------------------

struct ArgmaxScratch {
    /// ブロックごとの最大値 (`nblk` f32)
    pval: Option<DevBuffer>,
    /// ブロックごとの添字 (`nblk` u32)
    pidx: Option<DevBuffer>,
    /// 勝った添字 1 個 (u32)
    tok: Option<DevBuffer>,
    /// `tok` の pinned 読み出し先 (4 B)
    pin_tok: Option<PinMem>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<ArgmaxScratch> = const {
        std::cell::RefCell::new(ArgmaxScratch {
            pval: None,
            pidx: None,
            tok: None,
            pin_tok: None,
        })
    };
}

fn ensure(cap: &mut Option<DevBuffer>, want: usize) -> Result<()> {
    let cur = cap.as_ref().map(|b| b.bytes()).unwrap_or(0);
    if cur < want {
        *cap = Some(DevBuffer::alloc_tagged(want, crate::mem_audit::TAG_OTHER)?);
    }
    Ok(())
}

/// `dev` の先頭 `n` 要素 (f32) の argmax をデバイスで取る。
///
/// `Ok(None)` は「撃てなかった」(呼び出し側は従来の 1 MB D2H 経路へ)。
pub(crate) fn dev_argmax_f32(ctx: &CudaCtx, dev: &DevBuffer, n: usize) -> Result<Option<u32>> {
    let Some(plan) = argmax_plan(n) else {
        return Ok(None);
    };
    if dev.bytes() < n * 4 {
        bail!(
            "dev_argmax: バッファが短い ({} B < {} B)",
            dev.bytes(),
            n * 4
        );
    }
    let Some(k) = kernels() else {
        return Ok(None);
    };
    let l = lib()?;
    ctx.make_current()?;
    SCRATCH.with(|cell| -> Result<Option<u32>> {
        let mut s = cell.borrow_mut();
        let nb = plan.blocks as usize;
        ensure(&mut s.pval, nb * 4)?;
        ensure(&mut s.pidx, nb * 4)?;
        ensure(&mut s.tok, 4)?;
        if s.pin_tok.as_ref().map(|p| p.bytes).unwrap_or(0) < 4 {
            s.pin_tok = Some(PinMem::alloc(4)?);
        }
        let pval = s.pval.as_ref().expect("ensure 済み").ptr;
        let pidx = s.pidx.as_ref().expect("ensure 済み").ptr;
        let tok = s.tok.as_ref().expect("ensure 済み").ptr;
        let pin = s.pin_tok.as_ref().expect("ensure 済み").ptr;
        unsafe {
            let (mut vp, mut np, mut cp) = (dev.ptr, n as c_int, plan.chunk as c_int);
            let (mut pvp, mut pip) = (pval, pidx);
            let mut args = [
                &mut vp as *mut _ as *mut c_void,
                &mut np as *mut _ as *mut c_void,
                &mut cp as *mut _ as *mut c_void,
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
            ];
            ctx.launch_async(
                k.partial,
                (plan.blocks, 1, 1),
                (plan.threads, 1, 1),
                0,
                &mut args,
            )?;
            let (mut pvp2, mut pip2) = (pval, pidx);
            let mut nblk = plan.blocks as c_int;
            let mut outp = tok;
            let mut args2 = [
                &mut pvp2 as *mut _ as *mut c_void,
                &mut pip2 as *mut _ as *mut c_void,
                &mut nblk as *mut _ as *mut c_void,
                &mut outp as *mut _ as *mut c_void,
            ];
            // ブロック間の木は 1 ブロック (nblk <= 1024 なので 256 スレッドで足りる)。
            ctx.launch_async(k.fin, (1, 1, 1), (plan.threads, 1, 1), 0, &mut args2)?;
            // 4 B だけ戻す (logits の 1 MB は戻さない)。
            check(
                (l.memcpy_dtoh_async)(pin, tok, 4, std::ptr::null_mut()),
                "cuMemcpyDtoHAsync (dev argmax)",
            )?;
        }
        ctx.sync_decode()?;
        let pin = s.pin_tok.as_ref().expect("ensure 済み");
        let got = pin.as_slice::<u32>()[0];
        Ok(Some(got))
    })
}

// ---------------------------------------------------------------------------
// GEMV + デバイス argmax (head の 1 本)
// ---------------------------------------------------------------------------

/// head の GEMV を撃ち、その**デバイス上の出力**をそのまま argmax して 4 B だけ
/// 戻す。`Ok(None)` は「撃てなかった」= 呼び出し側は従来の 1 MB D2H 経路へ。
///
/// カーネル選択と起動形は [`CudaCtx::plan_moe_gemv`] /
/// [`CudaCtx::plan_moe_gemv_v5`] がそのまま決める (v5 / v3 / v2 のどれでも
/// 同じ関数で撃てる)。数値は選ばれたカーネル次第で、ここは D2H の量だけを変える。
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_then_argmax(
    ctx: &CudaCtx,
    ty: crate::kquant::GgmlType,
    dev_w: &DevBuffer,
    x: &[f32],
    n_in: usize,
    n_out: usize,
    mode: super::GemvKernelMode,
    prefer_v5: bool,
) -> Result<Option<u32>> {
    let bs = ty.blck_size();
    if n_in == 0 || n_out == 0 || n_in % bs != 0 {
        bail!("dev_argmax gemv: 形状が不正 (n_in={n_in}, n_out={n_out}, block={bs})");
    }
    if x.len() != n_in {
        bail!(
            "dev_argmax gemv: x の長さ {} が n_in={n_in} と違う",
            x.len()
        );
    }
    let plan_v5 = if prefer_v5 {
        ctx.plan_moe_gemv_v5(ty, n_in, n_out)
    } else {
        None
    };
    let Some(plan) = (match plan_v5 {
        Some(p) => Some(p),
        None => ctx.plan_moe_gemv(ty, n_in, n_out, mode)?,
    }) else {
        return Ok(None);
    };
    if dev_w.bytes() != n_out * plan.rb {
        bail!(
            "dev_argmax gemv: 重みのデバイスバイト数 {} が n_out * row_bytes = {} と違う",
            dev_w.bytes(),
            n_out * plan.rb
        );
    }
    if !dev_argmax_ready() {
        return Ok(None);
    }
    ctx.make_current()?;
    let l = lib()?;
    let res = super::MOE_SCRATCH.with(|cell| -> Result<Option<u32>> {
        let mut s = cell.borrow_mut();
        let s: &mut super::MoeScratch = &mut s;
        super::MoeScratch::ensure_tagged(&mut s.x, n_in * 4, crate::mem_audit::TAG_GEMV)?;
        super::MoeScratch::ensure_tagged(&mut s.o, n_out * 4, crate::mem_audit::TAG_GEMV)?;
        super::MoeScratch::ensure_pin(&mut s.pin_x, n_in * 4)?;
        {
            let px = s.pin_x.as_mut().expect("pin_x は ensure 済み");
            px.as_mut_slice::<f32>()[..n_in].copy_from_slice(x);
        }
        let (xp, ob) = {
            let xb = s.x.as_ref().expect("x は ensure 済み").ptr;
            let ob = s.o.as_ref().expect("o は ensure 済み").ptr;
            (xb, ob)
        };
        unsafe {
            let px = s.pin_x.as_ref().expect("pin_x は ensure 済み").ptr;
            check(
                (l.memcpy_htod_async)(xp, px as *const c_void, n_in * 4, std::ptr::null_mut()),
                "cuMemcpyHtoDAsync (dev argmax gemv)",
            )?;
        }
        unsafe {
            let (mut pw, mut px2, mut po) = (dev_w.ptr, xp, ob);
            let (mut n_in_c, mut n_out_c, mut rb_c) =
                (n_in as c_int, n_out as c_int, plan.rb as c_int);
            let (mut rows_c, mut lanes_c) = (plan.rows_per_block as c_int, plan.lanes as c_int);
            let mut args = [
                &mut pw as *mut _ as *mut c_void,
                &mut px2 as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n_in_c as *mut _ as *mut c_void,
                &mut n_out_c as *mut _ as *mut c_void,
                &mut rb_c as *mut _ as *mut c_void,
                &mut rows_c as *mut _ as *mut c_void,
                &mut lanes_c as *mut _ as *mut c_void,
            ];
            let nargs = if plan.lanes > 1 { 8 } else { 6 };
            ctx.launch_async(
                plan.f,
                (plan.grid, 1, 1),
                (plan.block_dim, 1, 1),
                plan.shmem,
                &mut args[..nargs],
            )?;
        }
        // ここで logits はデバイスの `ob` に載っている。D2H は 4 B だけ。
        let ob_ref = s.o.as_ref().expect("o は ensure 済み");
        dev_argmax_f32(ctx, ob_ref, n_out)
    })?;
    Ok(res)
}

// ---------------------------------------------------------------------------
// CPU ミラー (カーネルと同じ木をそのまま写す。GPU 無しで token 一致を検証する)
// ---------------------------------------------------------------------------

/// カーネルと同じ規則で最大を取る (値, 添字) の比較。
#[inline]
fn better(v: f32, i: u32, bv: f32, bi: u32) -> bool {
    v > bv || (v == bv && i < bi)
}

const NEG_INF: f32 = f32::NEG_INFINITY;
const NO_IDX: u32 = u32::MAX;

/// `kernels_dec_argmax.cu` の 2 段の木をそのまま写した参照実装。
///
/// [`crate::sampler::argmax_first`] と**同じ添字**を返すことをテストで固定する。
#[cfg(test)]
pub(crate) fn argmax_dev_mirror(v: &[f32]) -> u32 {
    let Some(plan) = argmax_plan(v.len()) else {
        return 0;
    };
    let nt = plan.threads as usize;
    let chunk = plan.chunk as usize;
    let mut pval = Vec::with_capacity(plan.blocks as usize);
    let mut pidx = Vec::with_capacity(plan.blocks as usize);
    for b in 0..plan.blocks as usize {
        let lo = b * chunk;
        let hi = (lo + chunk).min(v.len());
        // 1 スレッドぶんの走査 (stride = nt)
        let mut tp: Vec<(f32, u32)> = (0..nt)
            .map(|t| {
                let (mut bv, mut bi) = (NEG_INF, NO_IDX);
                let mut i = lo + t;
                while i < hi {
                    if better(v[i], i as u32, bv, bi) {
                        bv = v[i];
                        bi = i as u32;
                    }
                    i += nt;
                }
                (bv, bi)
            })
            .collect();
        // warp 内の木 (off = 16, 8, 4, 2, 1)
        for w in 0..(nt / 32) {
            let base = w * 32;
            let mut off = 16;
            while off > 0 {
                for l in 0..32 {
                    let (ov, oi) = if l + off < 32 {
                        tp[base + l + off]
                    } else {
                        tp[base + l]
                    };
                    let (bv, bi) = tp[base + l];
                    if better(ov, oi, bv, bi) {
                        tp[base + l] = (ov, oi);
                    }
                }
                off >>= 1;
            }
        }
        // block 内の木 (warp 数 = 8、後ろは番兵)
        let mut arr: Vec<(f32, u32)> = (0..32)
            .map(|w| {
                if w < nt / 32 {
                    tp[w * 32]
                } else {
                    (NEG_INF, NO_IDX)
                }
            })
            .collect();
        let mut off = 16;
        while off > 0 {
            for l in 0..32 {
                let (ov, oi) = if l + off < 32 { arr[l + off] } else { arr[l] };
                let (bv, bi) = arr[l];
                if better(ov, oi, bv, bi) {
                    arr[l] = (ov, oi);
                }
            }
            off >>= 1;
        }
        pval.push(arr[0].0);
        pidx.push(arr[0].1);
    }
    // `dno_argmax_final`: 1 ブロック・nt スレッドで nblk を stride 走査
    let mut tp: Vec<(f32, u32)> = (0..nt)
        .map(|t| {
            let (mut bv, mut bi) = (NEG_INF, NO_IDX);
            let mut i = t;
            while i < plan.blocks as usize {
                if better(pval[i], pidx[i], bv, bi) {
                    bv = pval[i];
                    bi = pidx[i];
                }
                i += nt;
            }
            (bv, bi)
        })
        .collect();
    for w in 0..(nt / 32) {
        let base = w * 32;
        let mut off = 16;
        while off > 0 {
            for l in 0..32 {
                let (ov, oi) = if l + off < 32 {
                    tp[base + l + off]
                } else {
                    tp[base + l]
                };
                let (bv, bi) = tp[base + l];
                if better(ov, oi, bv, bi) {
                    tp[base + l] = (ov, oi);
                }
            }
            off >>= 1;
        }
    }
    let mut arr: Vec<(f32, u32)> = (0..32)
        .map(|w| {
            if w < nt / 32 {
                tp[w * 32]
            } else {
                (NEG_INF, NO_IDX)
            }
        })
        .collect();
    let mut off = 16;
    while off > 0 {
        for l in 0..32 {
            let (ov, oi) = if l + off < 32 { arr[l + off] } else { arr[l] };
            let (bv, bi) = arr[l];
            if better(ov, oi, bv, bi) {
                arr[l] = (ov, oi);
            }
        }
        off >>= 1;
    }
    let (bv, bi) = arr[0];
    // task 3515: CPU の `argmax_first` は最大が -inf のまま (全 -inf / NaN 混在) の
    // ときも 0 を返す (task 3072)。番兵だけでなく値でも弾く。
    if bi == NO_IDX || bv == NEG_INF {
        0
    } else {
        bi
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::argmax_first;

    fn check_same(v: &[f32]) -> u32 {
        let a = argmax_first(v) as u32;
        let b = argmax_dev_mirror(v);
        assert_eq!(a, b, "len={} のとき mirror と argmax_first が違う", v.len());
        b
    }

    /// 同点は先頭。
    #[test]
    fn mirror_ties_take_first_index() {
        assert_eq!(check_same(&[1.0, 2.0, 3.0]), 2);
        assert_eq!(check_same(&[3.0, 3.0, 1.0]), 0);
        assert_eq!(check_same(&[1.0, 3.0, 3.0, 3.0]), 1);
        // ブロック境界をまたぐ同点 (chunk = 970 の外と中)
        let mut v = vec![0.0f32; 3000];
        v[2500] = 7.0;
        v[2600] = 7.0;
        assert_eq!(check_same(&v), 2500);
    }

    /// NaN は無視する (最大値にならない)。
    #[test]
    fn mirror_ignores_nan() {
        assert_eq!(check_same(&[f32::NAN, 1.0, f32::NAN, 1.0]), 1);
        // すべて NaN なら CPU と同じく 0
        assert_eq!(check_same(&[f32::NAN; 5]), 0);
        // NaN と -inf だけ: CPU の `argmax_first` は最大が -inf のままだと
        // 添字 0 を返す (task 3072)。mirror も同じ 0 を返す。
        assert_eq!(
            check_same(&[f32::NAN, f32::NEG_INFINITY, f32::NEG_INFINITY]),
            0
        );
    }

    /// -inf / +inf は比較できる (NaN だけを弾く)。
    #[test]
    fn mirror_handles_infinities() {
        assert_eq!(check_same(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        assert_eq!(
            check_same(&[
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY
            ]),
            1
        );
        assert_eq!(check_same(&[0.0, -0.0]), 0);
    }

    /// 形 (短い / ブロック境界 / 実語彙の 1 割) を振っても一致する。
    #[test]
    fn mirror_matches_argmax_first_across_shapes() {
        for n in [1usize, 2, 255, 256, 257, 1023, 4096, 65536, 24832] {
            let mut v = vec![0.0f32; n];
            for (i, x) in v.iter_mut().enumerate() {
                *x = ((i * 7919) % 1000) as f32 * 1e-3;
            }
            check_same(&v);
            // 末尾だけ最大
            let mut w = vec![0.0f32; n];
            w[n - 1] = 1.0;
            assert_eq!(check_same(&w), (n - 1) as u32);
            // 先頭だけ最大
            let mut u = vec![0.0f32; n];
            u[0] = 1.0;
            assert_eq!(check_same(&u), 0);
        }
    }

    /// ゲートの真理値表 (env と突き合わせる)。
    #[test]
    fn gate_truth_table() {
        assert!(dev_argmax_from_value(Some("1")));
        assert!(dev_argmax_from_value(Some("on")));
        assert!(dev_argmax_from_value(Some("true")));
        assert!(dev_argmax_from_value(Some(" yes ")));
        // task 3515: 既定 on (未設定は on、明示的な偽値と typo は off)。
        assert!(dev_argmax_from_value(None));
        for v in ["0", "off", "false", "no", ""] {
            assert!(!dev_argmax_from_value(Some(v)), "v={v} は off のはず");
        }
        for v in ["2", "dn7"] {
            assert!(!dev_argmax_from_value(Some(v)), "v={v} は typo なので off");
        }
        set_for_test(Some(true));
        assert!(dev_argmax_enabled());
        set_for_test(Some(false));
        assert!(!dev_argmax_enabled());
        set_for_test(None);
    }

    /// 起動形は n だけで決まり、上限を超えない。
    #[test]
    fn plan_is_deterministic_and_bounded() {
        assert_eq!(argmax_plan(0), None);
        let p = argmax_plan(1).unwrap();
        assert_eq!((p.blocks, p.threads, p.chunk), (1, 256, 1));
        let p = argmax_plan(248320).unwrap();
        assert_eq!(p.blocks, 256);
        assert_eq!(p.chunk, 970);
        assert_eq!(argmax_plan(248320), argmax_plan(248320));
        // どの n でも blocks * chunk が n 以上 (取りこぼしが無い)
        for n in [1usize, 255, 256, 257, 1000, 65536, 248320, 1 << 20] {
            let p = argmax_plan(n).unwrap();
            assert!(p.blocks as usize <= ARGMAX_MAX_BLOCKS);
            assert!(
                p.blocks as usize * p.chunk as usize >= n,
                "n={n} で取りこぼす"
            );
            assert!(p.chunk as usize >= 1);
        }
    }

    /// PTX が無い環境では撃てない (fail closed)。
    #[test]
    fn not_ready_without_ptx() {
        // このコンテナには kernels_dec_argmax.ptx が無い (lab で生成する)。
        if !std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels/kernels_dec_argmax.ptx")
            .exists()
            && std::env::var("DENNO_DEV_ARGMAX_PTX").is_err()
        {
            assert!(!dev_argmax_ready(), "PTX が無いのに ready になった");
        }
    }
}
