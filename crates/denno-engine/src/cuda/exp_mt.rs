// task 2670: 多トークン検証 (`forward_verify_m`) の MoE 段を 1 層ぶんまとめて
// 回す器。
//
// 1. **expert の重複除去**: 同じ expert を c (2..=4) 本の活性が共有するとき、
//    新しい多列カーネル (`kernels_exp_mt.cu`) で重みブロックを 1 回だけ読む。
//    1 行ぶんの値は単行カーネル (v2) とビット一致する。
// 2. **shared FFN の多列化**: gate/up/down の Q8_0 GEMV を
//    `dno_mix_gemv_q8_0_mcol` で m 列まとめて撃つ (重み 1 回読み)。
//
// どちらもゲート `DENNO_CUDA_DEC_MT_EXP` (既定 off) の下だけで走り、PTX が
// 無い / 形が合わない / 型が未対応のときは `false` / `None` を返して
// 呼び出し側が従来の経路へ落ちる (fail closed)。

use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::OnceLock;

use anyhow::Result;

use crate::cuda::{shared_ctx, DevBuffer, CUfunction, CUmodule};
use crate::kquant::GgmlType;
use crate::model::qwen4exp::mt_exp::MT_MAX_M;

/// task 3025: `DENNO_CUDA_DEC_MT_EXP` の値の解釈 (純関数。明示的な真値だけ on)。
///
/// 本体は `model::qwen4exp::mt_exp` にあるが、既定 off の台帳 (`gate_audit`) が
/// `src/cuda/*.rs` の解釈関数を見るので、同じ規則をここにも置く。
pub fn dec_mt_exp_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// 新カーネルの引数の数 (wptrs, xbase, obase, seg, rows, nseg, n_in, n_out, row_bytes)。
pub const EXP_MT_NARGS: usize = 9;

/// スロット (型) ごとのカーネル名。`0..4` の順は [`exp_mt_slot`] と一致させる。
pub const EXP_MT_KERNEL_NAMES: [&str; 4] = [
    "dno_exp_gemv_mt_iq2s",
    "dno_exp_gemv_mt_iq3xxs",
    "dno_exp_gemv_mt_iq4xs",
    "dno_exp_gemv_mt_iq4nl",
];

/// 型 -> スロット。多列カーネルを持たない型は `None` (単行経路へ)。
pub fn exp_mt_slot(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::IQ2S => Some(0),
        GgmlType::IQ3Xxs => Some(1),
        GgmlType::IQ4Xs => Some(2),
        GgmlType::IQ4Nl => Some(3),
        _ => None,
    }
}

pub(crate) struct ExpMtKernels {
    #[allow(dead_code)]
    module: CUmodule,
    fns: [CUfunction; 4],
}

unsafe impl Send for ExpMtKernels {}
unsafe impl Sync for ExpMtKernels {}

static EXP_MT_KERNELS: OnceLock<Option<ExpMtKernels>> = OnceLock::new();

fn exp_mt_ptx_path() -> std::path::PathBuf {
    match std::env::var("DENNO_EXP_MT_PTX") {
        Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
        _ => std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_exp_mt.ptx"),
    }
}

/// PTX の `.visible .entry NAME(` の引数の数を数える (ABI の門番)。
///
/// `cuLaunchKernel` はカーネルのパラメータ空間の分だけ読み、余分な引数は
/// 黙って無視する。引数の数が食い違う PTX を読むと値が壊れるので、読む前に
/// 数えて合わなければ従来経路へ落とす (`cuda-kernel-no-gpu` の 2.4)。
pub(crate) fn ptx_entry_params(ptx: &str, name: &str) -> Option<usize> {
    let pat = format!(".visible .entry {name}(");
    let start = ptx.find(&pat)? + pat.len();
    let rest = &ptx[start..];
    let end = rest.find(')')?;
    Some(
        rest[..end]
            .lines()
            .filter(|l| l.trim_start().starts_with(".param"))
            .count(),
    )
}

/// 新カーネル一式 (初回だけ PTX を読む。失敗は `None` を焼き付ける)。
fn exp_mt_kernels() -> Option<&'static ExpMtKernels> {
    EXP_MT_KERNELS
        .get_or_init(|| {
            let path = exp_mt_ptx_path();
            let mut image = match std::fs::read(&path) {
                Ok(b) => b,
                Err(_) => return None,
            };
            let text = String::from_utf8_lossy(&image).to_string();
            for name in EXP_MT_KERNEL_NAMES.iter() {
                if ptx_entry_params(&text, name) != Some(EXP_MT_NARGS) {
                    eprintln!(
                        "[dec-mt-exp] PTX の {name} が {EXP_MT_NARGS} 引数でない → 従来経路。\
                         `bash build_ptx.sh exp_mt` で再生成する"
                    );
                    return None;
                }
            }
            image.push(0);
            let lib = crate::cuda::lib().ok()?;
            unsafe {
                let mut module: CUmodule = std::ptr::null_mut();
                if (lib.module_load_data)(&mut module, image.as_ptr() as *const c_void)
                    != crate::cuda::CUDA_SUCCESS
                {
                    eprintln!("[dec-mt-exp] PTX を読めない → 従来経路");
                    return None;
                }
                let mut fns: [CUfunction; 4] = [std::ptr::null_mut(); 4];
                for (i, name) in EXP_MT_KERNEL_NAMES.iter().enumerate() {
                    let mut cname = name.as_bytes().to_vec();
                    cname.push(0);
                    if (lib.module_get_function)(&mut fns[i], module, cname.as_ptr() as *const _)
                        != crate::cuda::CUDA_SUCCESS
                    {
                        eprintln!("[dec-mt-exp] PTX に {name} が無い → 従来経路");
                        return None;
                    }
                }
                Some(ExpMtKernels { module, fns })
            }
        })
        .as_ref()
}

/// 多列カーネルが載っているか (診断・テスト用)。
pub fn exp_mt_loaded() -> bool {
    exp_mt_kernels().is_some()
}

/// この型を多列カーネルで回せるか (PTX の有無は見ない = 純関数)。
pub fn exp_mt_ty_ok(ty: GgmlType) -> bool {
    exp_mt_slot(ty).is_some()
}

// ---------------------------------------------------------------------------
// 作業域
// ---------------------------------------------------------------------------

pub(crate) struct MtScratch {
    pub(crate) x: Option<DevBuffer>,
    pub(crate) g: Option<DevBuffer>,
    pub(crate) u: Option<DevBuffer>,
    pub(crate) act: Option<DevBuffer>,
    pub(crate) h: Option<DevBuffer>,
    pub(crate) pg: Option<DevBuffer>,
    pub(crate) pu: Option<DevBuffer>,
    pub(crate) pd: Option<DevBuffer>,
    pub(crate) seg_g: Option<DevBuffer>,
    pub(crate) seg_d: Option<DevBuffer>,
    pub(crate) rows_g: Option<DevBuffer>,
    pub(crate) rows_d: Option<DevBuffer>,
    /// shared FFN の多列化で使う `[m][e]` の入力と `[m][sff]` の作業域。
    pub(crate) sx: Option<DevBuffer>,
    pub(crate) sga: Option<DevBuffer>,
    pub(crate) sgu: Option<DevBuffer>,
    pub(crate) sh: Option<DevBuffer>,
}

impl MtScratch {
    pub(crate) const fn new() -> Self {
        Self {
            x: None,
            g: None,
            u: None,
            act: None,
            h: None,
            pg: None,
            pu: None,
            pd: None,
            seg_g: None,
            seg_d: None,
            rows_g: None,
            rows_d: None,
            sx: None,
            sga: None,
            sgu: None,
            sh: None,
        }
    }
}

thread_local! {
    pub(crate) static MT_SCRATCH: std::cell::RefCell<MtScratch> =
        const { std::cell::RefCell::new(MtScratch::new()) };
}

fn ensure(cap: &mut Option<DevBuffer>, want: usize, tag: &'static str) -> Result<()> {
    let cur = cap.as_ref().map(|b| b.bytes()).unwrap_or(0);
    if cur < want.max(1) {
        *cap = Some(DevBuffer::alloc_tagged(want.max(1), tag)?);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// expert の多列 FFN
// ---------------------------------------------------------------------------

/// 1 層ぶんの多トークン expert FFN (gate -> silu*up -> down)。
///
/// - `ty`: (gate, up, down) の量子型。どれも [`exp_mt_slot`] を持つこと。
/// - `ptrs`: 束ごとの (gate, up, down) の VRAM アドレス (束の順)。
/// - `segs`: 束ごとの `(rowbase, c)`。`rowbase` は `rows` の先頭、`c` は本数。
/// - `rows`: 束を連結したトークン番号 (長さ = Σc)。
/// - `xs`: トークンごとの入力 (長さ `m`、各 `n_in`)。
/// - `out`: `Σc * e` 要素。束の順に `(outoff + r)` 行へ書く。
///
/// 値は 1 行ぶんが単行カーネルとビット一致 (重みブロックの前置きを共有するだけ)。
/// `false` = この形では回さない (呼び出し側は従来経路へ)。
#[allow(clippy::too_many_arguments)]
pub fn exp_mt_layer(
    ty: [GgmlType; 3],
    ptrs: &[(u64, u64, u64)],
    segs: &[(usize, usize)],
    rows: &[u32],
    xs: &[&[f32]],
    n_in: usize,
    ff: usize,
    e: usize,
    out: &mut [f32],
) -> Result<bool> {
    let nseg = ptrs.len();
    if nseg == 0 || segs.len() != nseg || xs.is_empty() || xs.len() > MT_MAX_M {
        return Ok(false);
    }
    let total_rows: usize = segs.iter().map(|&(_, c)| c).sum();
    if total_rows == 0 || rows.len() != total_rows || out.len() < total_rows * e {
        return Ok(false);
    }
    if segs.iter().any(|&(_, c)| c < 1 || c > MT_MAX_M) {
        return Ok(false);
    }
    let (Some(sg), Some(su), Some(sd)) = (
        exp_mt_slot(ty[0]),
        exp_mt_slot(ty[1]),
        exp_mt_slot(ty[2]),
    ) else {
        return Ok(false);
    };
    let (Some(rb_g), Some(rb_u), Some(rb_d)) = (
        crate::model::exp_iq::row_bytes(ty[0], n_in),
        crate::model::exp_iq::row_bytes(ty[1], n_in),
        crate::model::exp_iq::row_bytes(ty[2], ff),
    ) else {
        return Ok(false);
    };
    let Some(kernels) = exp_mt_kernels() else {
        return Ok(false);
    };
    let Some(silu) = crate::cuda::exp_iq_kernels_decode().map(|k| k.silu) else {
        return Ok(false);
    };
    let Some(ctx) = shared_ctx() else {
        return Ok(false);
    };
    ctx.make_current()?;

    let m = xs.len();
    let ng = total_rows * ff;
    let nh = total_rows * e;
    // segment 表 (gate/up は x の行 = トークン番号、down は act の行 = 通し番号)。
    let mut seg_g = vec![0u32; nseg * 4];
    let mut seg_d = vec![0u32; nseg * 4];
    let mut outoff = 0usize;
    for (i, &(rowbase, c)) in segs.iter().enumerate() {
        seg_g[i * 4] = 0;
        seg_g[i * 4 + 1] = c as u32;
        seg_g[i * 4 + 2] = rowbase as u32;
        seg_g[i * 4 + 3] = outoff as u32;
        seg_d[i * 4] = 0;
        seg_d[i * 4 + 1] = c as u32;
        seg_d[i * 4 + 2] = outoff as u32;
        seg_d[i * 4 + 3] = outoff as u32;
        outoff += c;
    }
    let rows_d: Vec<u32> = (0..total_rows as u32).collect();
    let mut pg = Vec::with_capacity(nseg);
    let mut pu = Vec::with_capacity(nseg);
    let mut pd = Vec::with_capacity(nseg);
    for p in ptrs {
        pg.push(p.0);
        pu.push(p.1);
        pd.push(p.2);
    }
    let mut packed = vec![0.0f32; m * n_in];
    for (t, x) in xs.iter().enumerate() {
        packed[t * n_in..(t + 1) * n_in].copy_from_slice(&x[..n_in]);
    }

    // prologue (x / ポインタ表 / segment 表 / 行表) を **1 回の H2D** にまとめる。
    // 同期の `cuMemcpyHtoD` は先行カーネルの完了を待つので、6 本に分けると
    // 層あたり 6 回その待ちを払う (task 164 と同じ理由)。
    let bytes_x = m * n_in * 4;
    let bytes_p = nseg * 8 * 3;
    let bytes_sg = seg_g.len() * 4;
    let bytes_sd = seg_d.len() * 4;
    let bytes_rg = rows.len() * 4;
    let bytes_rd = rows_d.len() * 4;
    let total_bytes = bytes_x + bytes_p + bytes_sg + bytes_sd + bytes_rg + bytes_rd;
    let mut staged: Option<u64> = None;
    {
        let ok = (|| -> Result<u64> {
            let (dev, slot) = crate::cuda::dec_stage_slot(total_bytes)?;
            unsafe {
                let sb = std::slice::from_raw_parts_mut(slot, total_bytes);
                crate::cuda::dec_stage_put(
                    sb,
                    0,
                    packed.as_ptr() as *const u8,
                    bytes_x,
                );
                crate::cuda::dec_stage_put(sb, bytes_x, pg.as_ptr() as *const u8, nseg * 8);
                crate::cuda::dec_stage_put(
                    sb,
                    bytes_x + nseg * 8,
                    pu.as_ptr() as *const u8,
                    nseg * 8,
                );
                crate::cuda::dec_stage_put(
                    sb,
                    bytes_x + 2 * nseg * 8,
                    pd.as_ptr() as *const u8,
                    nseg * 8,
                );
                crate::cuda::dec_stage_put(
                    sb,
                    bytes_x + bytes_p,
                    seg_g.as_ptr() as *const u8,
                    bytes_sg,
                );
                crate::cuda::dec_stage_put(
                    sb,
                    bytes_x + bytes_p + bytes_sg,
                    seg_d.as_ptr() as *const u8,
                    bytes_sd,
                );
                crate::cuda::dec_stage_put(
                    sb,
                    bytes_x + bytes_p + bytes_sg + bytes_sd,
                    rows.as_ptr() as *const u8,
                    bytes_rg,
                );
                crate::cuda::dec_stage_put(
                    sb,
                    bytes_x + bytes_p + bytes_sg + bytes_sd + bytes_rg,
                    rows_d.as_ptr() as *const u8,
                    bytes_rd,
                );
            }
            crate::cuda::dec_stage_issue(total_bytes)?;
            Ok(dev)
        })();
        staged = ok.ok();
    }

    MT_SCRATCH.with(|cell| -> Result<()> {
        let mut sc = cell.borrow_mut();
        ensure(&mut sc.x, bytes_x.max(1), crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.g, ng * 4, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.u, ng * 4, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.act, ng * 4, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.h, nh * 4, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.pg, nseg * 8, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.pu, nseg * 8, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.pd, nseg * 8, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.seg_g, bytes_sg.max(1), crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.seg_d, bytes_sd.max(1), crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.rows_g, bytes_rg.max(1), crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.rows_d, bytes_rd.max(1), crate::mem_audit::TAG_GDN_SC)?;

        let (xp, spg, spu, spd, sg_p, sd_p, rg_p, rd_p) = match staged {
            Some(base) => (
                base,
                base + bytes_x as u64,
                base + (bytes_x + nseg * 8) as u64,
                base + (bytes_x + 2 * nseg * 8) as u64,
                base + (bytes_x + bytes_p) as u64,
                base + (bytes_x + bytes_p + bytes_sg) as u64,
                base + (bytes_x + bytes_p + bytes_sg + bytes_sd) as u64,
                base + (bytes_x + bytes_p + bytes_sg + bytes_sd + bytes_rg) as u64,
            ),
            None => {
                // 段取りが取れないときは従来どおり 1 本ずつ (値は同じ)。
                sc.x.as_ref().expect("確保済み").copy_from(&packed)?;
                sc.pg.as_ref().expect("確保済み").copy_from(&pg)?;
                sc.pu.as_ref().expect("確保済み").copy_from(&pu)?;
                sc.pd.as_ref().expect("確保済み").copy_from(&pd)?;
                sc.seg_g.as_ref().expect("確保済み").copy_from(&seg_g)?;
                sc.seg_d.as_ref().expect("確保済み").copy_from(&seg_d)?;
                sc.rows_g.as_ref().expect("確保済み").copy_from(rows)?;
                sc.rows_d.as_ref().expect("確保済み").copy_from(&rows_d)?;
                (
                    sc.x.as_ref().expect("確保済み").ptr,
                    sc.pg.as_ref().expect("確保済み").ptr,
                    sc.pu.as_ref().expect("確保済み").ptr,
                    sc.pd.as_ref().expect("確保済み").ptr,
                    sc.seg_g.as_ref().expect("確保済み").ptr,
                    sc.seg_d.as_ref().expect("確保済み").ptr,
                    sc.rows_g.as_ref().expect("確保済み").ptr,
                    sc.rows_d.as_ref().expect("確保済み").ptr,
                )
            }
        };
        let gp = sc.g.as_ref().expect("確保済み").ptr;
        let up = sc.u.as_ref().expect("確保済み").ptr;
        let ap = sc.act.as_ref().expect("確保済み").ptr;
        let hp = sc.h.as_ref().expect("確保済み").ptr;

        let launch = |f: CUfunction,
                      w: u64,
                      x: u64,
                      o: u64,
                      seg: u64,
                      rows: u64,
                      ni: usize,
                      no: usize,
                      rb: usize|
         -> Result<()> {
            let mut pw = w as *mut c_void;
            let mut px = x as *mut c_void;
            let mut po = o as *mut c_void;
            let mut ps = seg as *mut c_void;
            let mut pr = rows as *mut c_void;
            let (mut ns, mut ni_c, mut no_c, mut rb_c) =
                (nseg as c_int, ni as c_int, no as c_int, rb as c_int);
            let mut args = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
                &mut ni_c as *mut _ as *mut c_void,
                &mut no_c as *mut _ as *mut c_void,
                &mut rb_c as *mut _ as *mut c_void,
            ];
            let grid = (((no + 3) / 4) as u32, nseg as u32, 1);
            unsafe { ctx.launch_async(f, grid, (128, 1, 1), 0, &mut args) }
        };
        // 1. gate / up (同じ segment 表 = 同じ入力)。
        launch(kernels.fns[sg], spg, xp, gp, sg_p, rg_p, n_in, ff, rb_g)?;
        launch(kernels.fns[su], spu, xp, up, sg_p, rg_p, n_in, ff, rb_u)?;
        // 2. act = silu(g) * u
        {
            let (mut pgg, mut puu, mut paa) = (gp, up, ap);
            let mut n = ng as c_int;
            let threads = 256usize;
            let blocks = ng.div_ceil(threads).max(1) as u32;
            let mut args = [
                &mut pgg as *mut _ as *mut c_void,
                &mut puu as *mut _ as *mut c_void,
                &mut paa as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_async(silu, (blocks, 1, 1), (threads as u32, 1, 1), 0, &mut args)?
            };
        }
        // 3. down
        launch(kernels.fns[sd], spd, ap, hp, sd_p, rd_p, ff, e, rb_d)?;
        // 4. 同期 1 回 + D2H。
        crate::cuda::sync_default_or_ctx(ctx, true)?;
        let mut got = vec![0.0f32; nh];
        sc.h.as_ref().expect("確保済み").to_slice(&mut got)?;
        out[..nh].copy_from_slice(&got);
        Ok(())
    })?;
    crate::model::qwen4exp::mt_exp::note_launch();
    Ok(true)
}

// ---------------------------------------------------------------------------
// shared FFN の多列化 (Q8_0 / dno_mix_gemv_q8_0_mcol)
// ---------------------------------------------------------------------------

/// shared expert の gate/up/down を m 列まとめて撃つ。
///
/// 前提: 3 行列とも Q8_0 で、`m` が 2..=4、形が [`crate::cuda::mix_mcol_plan`]
/// を通ること。`out` は `m * e` 要素 (トークン順)。`None` = 従来経路へ。
///
/// 値: 1 列ぶんは `dno_mix_gemv_q8_0_mcol` の契約 (dn8 とビット一致) のまま。
pub fn shared_ffn_mt(
    xs: &[&[f32]],
    e: usize,
    sff: usize,
    gate: crate::cuda::PfLin<'_>,
    up: crate::cuda::PfLin<'_>,
    down: crate::cuda::PfLin<'_>,
    out: &mut [f32],
) -> Option<()> {
    let m = xs.len();
    if !(2..=MT_MAX_M).contains(&m) || out.len() < m * e {
        return None;
    }
    if !matches!(gate.ty, GgmlType::Q8_0)
        || !matches!(up.ty, GgmlType::Q8_0)
        || !matches!(down.ty, GgmlType::Q8_0)
    {
        return None;
    }
    if gate.k != e || gate.n != sff || up.k != e || up.n != sff || down.k != sff || down.n != e {
        return None;
    }
    let rb_g = e / 32 * 34;
    let rb_d = sff / 32 * 34;
    let (plan_g, _) = crate::cuda::mix_mcol_pick(GgmlType::Q8_0, m, e, sff, rb_g)?;
    let (plan_d, _) = crate::cuda::mix_mcol_pick(GgmlType::Q8_0, m, sff, e, rb_d)?;
    crate::cuda::mix_mcol_kernels()?;
    let ctx = shared_ctx()?;
    if ctx.make_current().is_err() {
        return None;
    }
    let (pg, _kg) = crate::cuda::pf_weight(gate, false)?;
    let (pu, _ku) = crate::cuda::pf_weight(up, false)?;
    let (pd, _kd) = crate::cuda::pf_weight(down, false)?;
    let r = MT_SCRATCH.with(|cell| -> Result<()> {
        let mut sc = cell.borrow_mut();
        ensure(&mut sc.sx, m * e * 4, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.sga, m * sff * 4, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.sgu, m * sff * 4, crate::mem_audit::TAG_GDN_SC)?;
        ensure(&mut sc.sh, m * e * 4, crate::mem_audit::TAG_GDN_SC)?;
        {
            let mut packed = vec![0.0f32; m * e];
            for (t, x) in xs.iter().enumerate() {
                packed[t * e..(t + 1) * e].copy_from_slice(&x[..e]);
            }
            sc.sx.as_ref().expect("確保済み").copy_from(&packed)?;
        }
        let xp = sc.sx.as_ref().expect("確保済み").ptr;
        let ga = sc.sga.as_ref().expect("確保済み").ptr;
        let gu = sc.sgu.as_ref().expect("確保済み").ptr;
        let hp = sc.sh.as_ref().expect("確保済み").ptr;
        // gate / up (同じ入力 x を 2 回撃つ)。
        crate::cuda::launch_mix_mcol(ctx, &plan_g, pg, xp, ga, e, sff, rb_g)?;
        crate::cuda::launch_mix_mcol(ctx, &plan_g, pu, xp, gu, e, sff, rb_g)?;
        // act = silu(g) * u (gate の出力域を act に使い回す)。
        {
            let (mut pgg, mut puu, mut paa) = (ga, gu, ga);
            let mut n = (m * sff) as c_int;
            let threads = 256usize;
            let blocks = (m * sff).div_ceil(threads).max(1) as u32;
            let mut args = [
                &mut pgg as *mut _ as *mut c_void,
                &mut puu as *mut _ as *mut c_void,
                &mut paa as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_async(ctx.f_swiglu, (blocks, 1, 1), (threads as u32, 1, 1), 0, &mut args)?
            };
        }
        crate::cuda::launch_mix_mcol(ctx, &plan_d, pd, ga, hp, sff, e, rb_d)?;
        crate::cuda::sync_default_or_ctx(ctx, true)?;
        let mut got = vec![0.0f32; m * e];
        sc.sh.as_ref().expect("確保済み").to_slice(&mut got)?;
        out[..m * e].copy_from_slice(&got);
        Ok(())
    });
    match r {
        Ok(()) => {
            crate::cuda::mix_mcol_note();
            Some(())
        }
        Err(e) => {
            eprintln!("[dec-mt-exp] shared mcol を見送り: {e:#}");
            None
        }
    }
}

/// 診断: `[dec-mt-exp]` の 1 行 (ゲート on かつ stats が立っているときだけ)。
pub fn exp_mt_line() -> Option<String> {
    crate::model::qwen4exp::mt_exp::line()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_mapping() {
        assert_eq!(exp_mt_slot(GgmlType::IQ2S), Some(0));
        assert_eq!(exp_mt_slot(GgmlType::IQ3Xxs), Some(1));
        assert_eq!(exp_mt_slot(GgmlType::IQ4Xs), Some(2));
        assert_eq!(exp_mt_slot(GgmlType::IQ4Nl), Some(3));
        assert_eq!(exp_mt_slot(GgmlType::Q8_0), None);
        assert!(exp_mt_ty_ok(GgmlType::IQ2S));
        assert!(!exp_mt_ty_ok(GgmlType::Q4K));
    }

    #[test]
    fn ptx_entry_params_counts_committed_ptx() {
        // 収録済みの v2 PTX (nvcc の実出力) で数え方を固定する。
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_exp_iq_v2.ptx");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return; // PTX が無い環境ではこのテストは何もしない
        };
        for name in [
            "dno_exp_gemv_iq2s",
            "dno_exp_gemv_iq3xxs",
            "dno_exp_gemv_iq4xs",
            "dno_exp_gemv_iq4nl",
        ] {
            assert_eq!(
                ptx_entry_params(&text, name),
                Some(8),
                "v2 の {name} は 8 引数"
            );
        }
        // 多列カーネルの PTX が収録されていれば 9 引数であること。
        let mt = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_exp_mt.ptx");
        if let Ok(text) = std::fs::read_to_string(&mt) {
            for name in EXP_MT_KERNEL_NAMES.iter() {
                assert_eq!(ptx_entry_params(&text, name), Some(EXP_MT_NARGS), "{name}");
            }
        }
    }

    #[test]
    fn ptx_entry_params_synthetic() {
        let ptx = ".visible .entry k(\n\t.param .u64 a,\n\t.param .u32 b\n)\n{\n}\n";
        assert_eq!(ptx_entry_params(ptx, "k"), Some(2));
        assert_eq!(ptx_entry_params(ptx, "missing"), None);
    }
}
