//! task 860: full attention decode の Q/K 正規化 + RoPE + KV キャッシュ追記を
//! 1 起動で行う融合カーネル (`DENNO_CUDA_FUSED_QKV_POST`・既定 off)。
//!
//! 現行の decode 1 層は
//! 1. `dno_dec_qknorm_rope` (kernels_dec_dev.ptx) で q/gate/k と kv_out
//!    (K 行 + V 行) を作り、
//! 2. ホストが `mirror_append` で K/V の 1 行を D2D 2 本でミラーへ写す。
//!
//! [`launch_qknorm_rope_kv`] はこの 2 段を `dno_dec_qknorm_rope_kv` 1 起動に
//! まとめる。値は 1 段目と**同じ式・同じ丸め** (差分は書き込み先だけ) なので
//! unfused 経路とビット一致し、2 段目の起動 2 本 (D2D) と `mirror_book` の
//! ホスト仕事が消える。
//!
//! ゲートが off・PTX 未収録・形が合わない・ミラーの行が確保できない・起動に
//! 失敗したときは `None`/`Err` を返し、呼び出し側は従来の 2 段へ戻る
//! (fail closed。台帳は起動が通ったときだけ進める)。

use super::*;

/// `DENNO_CUDA_FUSED_QKV_POST`。**既定 off** (lab で A/B してから決める)。
pub const FUSED_QKV_POST_ENV: &str = "DENNO_CUDA_FUSED_QKV_POST";

/// `DENNO_QKV_POST_PTX` (PTX の差し替え。無ければカーネル同梱のもの)。
pub const QKV_POST_PTX_ENV: &str = "DENNO_QKV_POST_PTX";

/// `dno_dec_qknorm_rope_kv` の引数の本数 (ABI 検査)。
///
/// qkv / q_out / gate_out / k_out / kv_out / dst_k_row / dst_v_row / wq / wk /
/// cs (値渡し struct) / heads / kv_heads / dh / n_rot / qg_dim / kv_dim / eps。
pub(crate) const QKV_POST_NARGS: usize = 17;

/// rope の cos/sin 表の上限 (対の本数)。`cs` の値渡し struct は 2 * この本数。
/// 実形の `n_rot` は 64 → 32 対。
pub(crate) const QKV_POST_CS_PAIRS: usize = 64;

/// [`FUSED_QKV_POST_ENV`] の解釈 (純関数)。**既定 off**。
///
/// 明示的な真値 (`1` / `on` / `true` / `yes`) だけ入れる。
pub(crate) fn fused_qkv_post_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(str::trim).map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("1") | Some("on") | Some("true") | Some("yes")
    )
}

#[cfg(test)]
static QKV_POST_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト用: ゲートを強制する (0 = env に戻す)。
#[cfg(test)]
pub(crate) fn fused_qkv_post_set_for_test(v: u8) {
    QKV_POST_FORCE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// `DENNO_CUDA_FUSED_QKV_POST` が有効か (プロセスで 1 回だけ env を読む)。
pub(crate) fn fused_qkv_post_on() -> bool {
    #[cfg(test)]
    {
        match QKV_POST_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| fused_qkv_post_from_value(std::env::var(FUSED_QKV_POST_ENV).ok().as_deref()))
}

/// 形の門番 (純関数・GPU 無しで検証する)。
///
/// q/k の head 数と `dh` が KV の並び (`kv_dim = kv_heads * dh`) と一致し、
/// `cs` が `2 * (n_rot / 2)` 本そろっていること。
pub(crate) fn qkv_post_shape_ok(
    heads: usize,
    kv_heads: usize,
    dh: usize,
    n_rot: usize,
    qg_dim: usize,
    kv_dim: usize,
    cs_len: usize,
) -> bool {
    heads >= 1
        && kv_heads >= 1
        && kv_heads <= heads
        && dh >= 1
        && dh <= 4096
        && n_rot >= 2
        && n_rot <= 2 * QKV_POST_CS_PAIRS
        && n_rot <= dh
        && n_rot % 2 == 0
        && cs_len == 2 * (n_rot / 2)
        && kv_heads.saturating_mul(dh) == kv_dim
        && qg_dim == 2 * heads.saturating_mul(dh)
}

/// 融合カーネルの CPU ミラー (テストと、GPU 無し環境での値の基準)。
///
/// `dno_dec_qknorm_rope_kv` と同じ式・同じ丸めで計算する:
/// - 二乗和は添字昇順の逐次 f32 加算 (カーネルの thread 0 と同じ順)
/// - `inv = 1 / sqrt(ss / dh + eps)`
/// - 正規化は `(x * inv) * w` の左結合
/// - rope は `x0*c - x1*s` / `x0*s + x1*c` の左結合 (CPU `rope_neox_partial` と
///   同じ演算列)
///
/// q は `q_out`、gate は `gate_out`、k は `k_out`、そして KV 行 (k の後ろに v)
/// は `kv_out` へ書く (カーネルがミラーへ書く内容と同じ並び)。
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn cpu_qknorm_rope_kv_mirror(
    qkv: &[f32],
    wq: &[f32],
    wk: &[f32],
    cs: &[f32],
    heads: usize,
    kv_heads: usize,
    dh: usize,
    n_rot: usize,
    qg_dim: usize,
    kv_dim: usize,
    eps: f32,
    q_out: &mut [f32],
    gate_out: &mut [f32],
    k_out: &mut [f32],
    kv_out: &mut [f32],
) {
    let half = n_rot / 2;
    let norm_rope = |seg: &[f32], w: &[f32], out: &mut [f32]| {
        let mut ss = 0.0f32;
        for i in 0..dh {
            ss += seg[i] * seg[i];
        }
        let ss = ss / dh as f32;
        let inv = 1.0f32 / (ss + eps).sqrt();
        let mut sn = vec![0.0f32; dh];
        for i in 0..dh {
            sn[i] = (seg[i] * inv) * w[i];
        }
        for i in 0..dh {
            let v = if i < half {
                let c = cs[2 * i];
                let s = cs[2 * i + 1];
                sn[i] * c - sn[i + half] * s
            } else if i < n_rot {
                let j = i - half;
                let c = cs[2 * j];
                let s = cs[2 * j + 1];
                sn[j] * s + sn[i] * c
            } else {
                sn[i]
            };
            out[i] = v;
        }
    };
    for h in 0..heads {
        let seg = &qkv[h * 2 * dh..h * 2 * dh + dh];
        norm_rope(seg, wq, &mut q_out[h * dh..(h + 1) * dh]);
        gate_out[h * dh..(h + 1) * dh]
            .copy_from_slice(&qkv[h * 2 * dh + dh..h * 2 * dh + 2 * dh]);
    }
    for kh in 0..kv_heads {
        let base = qg_dim + kh * dh;
        norm_rope(&qkv[base..base + dh], wk, &mut k_out[kh * dh..(kh + 1) * dh]);
        kv_out[kh * dh..(kh + 1) * dh].copy_from_slice(&k_out[kh * dh..(kh + 1) * dh]);
        let vbase = qg_dim + kv_dim + kh * dh;
        let voff = kv_dim + kh * dh;
        kv_out[voff..voff + dh].copy_from_slice(&qkv[vbase..vbase + dh]);
    }
}

// ---------------------------------------------------------------------------
// PTX の読み込み
// ---------------------------------------------------------------------------

fn qkv_post_ptx_path() -> std::path::PathBuf {
    match std::env::var(QKV_POST_PTX_ENV) {
        Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
        _ => std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_qkv_post.ptx"),
    }
}

/// `CUfunction` は `*mut c_void`。OnceLock に入れるための Send/Sync ラッパ。
struct QkvPostKernelH(CUfunction);

unsafe impl Send for QkvPostKernelH {}
unsafe impl Sync for QkvPostKernelH {}

static QKV_POST_KERNEL: OnceLock<Option<QkvPostKernelH>> = OnceLock::new();

/// `dno_dec_qknorm_rope_kv` を取得する (初回だけ PTX を読む。失敗は焼き付ける)。
pub(crate) fn qkv_post_kernel() -> Option<CUfunction> {
    QKV_POST_KERNEL
        .get_or_init(|| {
            let path = qkv_post_ptx_path();
            let mut image = std::fs::read(&path).ok()?;
            let text = String::from_utf8_lossy(&image).to_string();
            // 引数を増減したら PTX の再生成が要る (`bash build_ptx.sh qkv_post`)。
            if ptx_entry_params(&text, "dno_dec_qknorm_rope_kv") != Some(QKV_POST_NARGS) {
                return None;
            }
            image.push(0);
            let lib = lib().ok()?;
            unsafe {
                let mut module: CUmodule = std::ptr::null_mut();
                if (lib.module_load_data)(&mut module, image.as_ptr() as *const c_void)
                    != CUDA_SUCCESS
                {
                    return None;
                }
                let mut f: CUfunction = std::ptr::null_mut();
                let r = (lib.module_get_function)(
                    &mut f,
                    module,
                    b"dno_dec_qknorm_rope_kv\0".as_ptr() as *const c_char,
                );
                if r == CUDA_SUCCESS {
                    Some(QkvPostKernelH(f))
                } else {
                    None
                }
            }
        })
        .as_ref()
        .map(|k| k.0)
}

// ---------------------------------------------------------------------------
// 分岐の積算 (`[fused-qkv-post]` の 1 行 = 分岐が発火した証拠)
// ---------------------------------------------------------------------------

static QKV_POST_GPU: AtomicU64 = AtomicU64::new(0);
static QKV_POST_FAIL_RESERVE: AtomicU64 = AtomicU64::new(0);
static QKV_POST_FAIL_SHAPE: AtomicU64 = AtomicU64::new(0);
static QKV_POST_FAIL_LAUNCH: AtomicU64 = AtomicU64::new(0);

fn note_gpu_ran() {
    QKV_POST_GPU.fetch_add(1, Ordering::Relaxed);
}

/// ミラーの行が確保できずに従来 2 段へ戻った回数 (呼び出し側が数える)。
pub(crate) fn note_fused_qkv_post_reserve_fail() {
    QKV_POST_FAIL_RESERVE.fetch_add(1, Ordering::Relaxed);
}

fn note_fail_shape() {
    QKV_POST_FAIL_SHAPE.fetch_add(1, Ordering::Relaxed);
}

fn note_fail_launch() {
    QKV_POST_FAIL_LAUNCH.fetch_add(1, Ordering::Relaxed);
}

/// 失敗の警告はプロセスで 1 行だけ。
fn qkv_post_warn_once(msg: &str) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("CUDA fused qknorm+rope+kv disabled, using unfused path: {msg}");
    }
}

/// 1 リクエストぶんの 1 行 (ゲート on で 1 回も通らなければ `None`)。
pub(crate) fn fused_qkv_post_line() -> Option<String> {
    fused_qkv_post_line_with(
        fused_qkv_post_on(),
        QKV_POST_GPU.load(Ordering::Relaxed),
        QKV_POST_FAIL_RESERVE.load(Ordering::Relaxed),
        QKV_POST_FAIL_SHAPE.load(Ordering::Relaxed),
        QKV_POST_FAIL_LAUNCH.load(Ordering::Relaxed),
    )
}

/// [`fused_qkv_post_line`] の本体 (テストで両側を踏めるように引数で受ける)。
pub(crate) fn fused_qkv_post_line_with(
    on: bool,
    gpu: u64,
    fail_reserve: u64,
    fail_shape: u64,
    fail_launch: u64,
) -> Option<String> {
    if !on || (gpu == 0 && fail_reserve == 0 && fail_shape == 0 && fail_launch == 0) {
        return None;
    }
    Some(format!(
        "[fused-qkv-post] gpu={gpu} fail_reserve={fail_reserve} fail_shape={fail_shape} \
         fail_launch={fail_launch}"
    ))
}

/// 積算を 0 に戻す (リクエスト終端)。
pub(crate) fn fused_qkv_post_reset() {
    QKV_POST_GPU.store(0, Ordering::Relaxed);
    QKV_POST_FAIL_RESERVE.store(0, Ordering::Relaxed);
    QKV_POST_FAIL_SHAPE.store(0, Ordering::Relaxed);
    QKV_POST_FAIL_LAUNCH.store(0, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// 自己診断 (`DENNO_QKV_POST_XCHECK`) — 既定 off
// ---------------------------------------------------------------------------

/// `DENNO_QKV_POST_XCHECK`: 先頭 N 回だけ、同じ入力で旧カーネルを撃って
/// q / k / KV / ミラー行を突き合わせる (数値経路は変えない。診断専用)。
pub const QKV_POST_XCHECK_ENV: &str = "DENNO_QKV_POST_XCHECK";

/// 自己診断を行う回か (0 = off。プロセスで 1 回だけ env を読み、以降は残数)。
pub(crate) fn xcheck_want() -> bool {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var(QKV_POST_XCHECK_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    });
    if limit == 0 {
        return false;
    }
    thread_local! {
        static DONE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    DONE.with(|c| {
        let n = c.get();
        if n >= limit {
            false
        } else {
            c.set(n + 1);
            true
        }
    })
}

// ---------------------------------------------------------------------------
// 起動
// ---------------------------------------------------------------------------

/// 融合カーネルの引数 (デバイスポインタはすべて生の `CUdeviceptr`)。
pub(crate) struct QkvPostArgs<'a> {
    pub qkv: CUdeviceptr,
    pub q_out: CUdeviceptr,
    pub gate_out: CUdeviceptr,
    pub k_out: CUdeviceptr,
    pub kv_out: CUdeviceptr,
    /// KV ミラーの**このトークンの K 行の先頭** (`(len-1) * kv_dim * 4` 済み)。
    pub dst_k_row: CUdeviceptr,
    /// 同じく V 行の先頭。
    pub dst_v_row: CUdeviceptr,
    pub wq: CUdeviceptr,
    pub wk: CUdeviceptr,
    /// cos/sin 表 (`[cos|sin]` の対、`2 * (n_rot/2)` 本)。
    pub cs: &'a [f32],
    pub heads: usize,
    pub kv_heads: usize,
    pub dh: usize,
    pub n_rot: usize,
    pub qg_dim: usize,
    pub kv_dim: usize,
    pub eps: f32,
}

/// Q/K の RMS 正規化 + RoPE + KV 行の追記を 1 起動で行う。
///
/// 成功したら積算を 1 つ数えて `Ok(())`。形が合わない・PTX 未収録・起動失敗は
/// `Err` を返す (呼び出し側は従来の 2 段へ戻す。何も書いていない)。
pub(crate) fn launch_qknorm_rope_kv(ctx: &CudaCtx, a: &QkvPostArgs<'_>) -> Result<()> {
    if !qkv_post_shape_ok(
        a.heads, a.kv_heads, a.dh, a.n_rot, a.qg_dim, a.kv_dim, a.cs.len(),
    ) {
        note_fail_shape();
        bail!("融合 qkv_post の形が合わない");
    }
    let Some(f) = qkv_post_kernel() else {
        note_fail_launch();
        bail!("kernels_qkv_post.ptx の dno_dec_qknorm_rope_kv が無い");
    };
    // cs は 128 要素の値渡し struct (足りない分は 0 で埋める)。
    let mut cs = [0f32; 2 * QKV_POST_CS_PAIRS];
    cs[..a.cs.len()].copy_from_slice(a.cs);
    let (mut p_qkv, mut p_q, mut p_g, mut p_k, mut p_kv) =
        (a.qkv, a.q_out, a.gate_out, a.k_out, a.kv_out);
    let (mut p_dk, mut p_dv) = (a.dst_k_row, a.dst_v_row);
    let (mut p_wq, mut p_wk) = (a.wq, a.wk);
    let mut p_cs = cs;
    let (mut heads_c, mut nkv_c, mut dh_c) = (a.heads as c_int, a.kv_heads as c_int, a.dh as c_int);
    let (mut nrot_c, mut qg_c, mut kvd_c) =
        (a.n_rot as c_int, a.qg_dim as c_int, a.kv_dim as c_int);
    let mut eps_c = a.eps;
    let mut args: Vec<*mut c_void> = vec![
        &mut p_qkv as *mut _ as *mut c_void,
        &mut p_q as *mut _ as *mut c_void,
        &mut p_g as *mut _ as *mut c_void,
        &mut p_k as *mut _ as *mut c_void,
        &mut p_kv as *mut _ as *mut c_void,
        &mut p_dk as *mut _ as *mut c_void,
        &mut p_dv as *mut _ as *mut c_void,
        &mut p_wq as *mut _ as *mut c_void,
        &mut p_wk as *mut _ as *mut c_void,
        &mut p_cs as *mut _ as *mut c_void,
        &mut heads_c as *mut _ as *mut c_void,
        &mut nkv_c as *mut _ as *mut c_void,
        &mut dh_c as *mut _ as *mut c_void,
        &mut nrot_c as *mut _ as *mut c_void,
        &mut qg_c as *mut _ as *mut c_void,
        &mut kvd_c as *mut _ as *mut c_void,
        &mut eps_c as *mut _ as *mut c_void,
    ];
    let r = unsafe {
        ctx.launch_async(
            f,
            ((a.heads + a.kv_heads) as u32, 1, 1),
            (a.dh as u32, 1, 1),
            (2 * a.dh * 4) as u32,
            &mut args,
        )
    };
    match r {
        Ok(()) => {
            note_gpu_ran();
            Ok(())
        }
        Err(e) => {
            note_fail_launch();
            qkv_post_warn_once(&format!("launch failed: {e:#}"));
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_qkv_post_gate_truth_table() {
        assert!(!fused_qkv_post_from_value(None));
        for on in ["1", "on", "true", "yes", " ON ", "True"] {
            assert!(fused_qkv_post_from_value(Some(on)), "on: {on}");
        }
        for off in ["0", "off", "false", "no", "", "2", "dn6"] {
            assert!(!fused_qkv_post_from_value(Some(off)), "off: {off}");
        }
    }

    /// ゲートの実値が env と一致する (分岐が本当に env で入る)。
    #[test]
    fn fused_qkv_post_gate_reads_env() {
        let env_on = fused_qkv_post_from_value(std::env::var(FUSED_QKV_POST_ENV).ok().as_deref());
        fused_qkv_post_set_for_test(0);
        assert_eq!(fused_qkv_post_on(), env_on);
        fused_qkv_post_set_for_test(2);
        assert!(fused_qkv_post_on());
        fused_qkv_post_set_for_test(1);
        assert!(!fused_qkv_post_on());
        fused_qkv_post_set_for_test(0);
    }

    #[test]
    fn qkv_post_shape_gate() {
        // 実形: 24 head / 2 kv head / dh 256 / n_rot 64 / qg 12288 / kv 512。
        assert!(qkv_post_shape_ok(24, 2, 256, 64, 12_288, 512, 64));
        assert!(!qkv_post_shape_ok(24, 2, 256, 64, 12_288, 512, 62)); // cs 不足
        assert!(!qkv_post_shape_ok(24, 3, 256, 64, 12_288, 512, 64)); // kv 不一致
        assert!(!qkv_post_shape_ok(24, 2, 256, 67, 12_288, 512, 67)); // n_rot 奇数
        assert!(!qkv_post_shape_ok(24, 2, 256, 130, 12_288, 512, 130)); // 上限超え
        assert!(!qkv_post_shape_ok(24, 2, 256, 256, 12_288, 512, 256)); // n_rot > dh
        assert!(!qkv_post_shape_ok(24, 2, 256, 64, 12_289, 512, 64)); // qg 不一致
        assert!(!qkv_post_shape_ok(0, 2, 256, 64, 0, 512, 64)); // heads 0
        assert!(!qkv_post_shape_ok(24, 25, 256, 64, 12_288, 512, 64)); // kv > heads
    }

    /// cs / rope の向き: 位置 0 では cos=1, sin=0 なので rope は恒等。
    #[test]
    fn mirror_rope_at_pos0_is_identity() {
        let dh = 8usize;
        let n_rot = 4usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let qg = 2 * heads * dh;
        let kv_dim = kv_heads * dh;
        let qkv: Vec<f32> = (0..qg + 2 * kv_dim).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let wq = vec![1.0f32; dh];
        let wk = vec![1.0f32; dh];
        let mut cs = vec![0.0f32; n_rot];
        for j in 0..n_rot / 2 {
            cs[2 * j] = 1.0;
            cs[2 * j + 1] = 0.0;
        }
        let (mut q, mut g, mut k, mut kv) = (
            vec![0.0f32; heads * dh],
            vec![0.0f32; heads * dh],
            vec![0.0f32; kv_dim],
            vec![0.0f32; 2 * kv_dim],
        );
        cpu_qknorm_rope_kv_mirror(
            &qkv, &wq, &wk, &cs, heads, kv_heads, dh, n_rot, qg, kv_dim, 1e-6, &mut q, &mut g,
            &mut k, &mut kv,
        );
        // rope 恒等なので q は正規化だけ。RMS は dh で割った二乗和。
        for h in 0..heads {
            let base = h * 2 * dh;
            let ss: f32 = (0..dh).map(|i| qkv[base + i] * qkv[base + i]).sum::<f32>() / dh as f32;
            let inv = 1.0 / (ss + 1e-6).sqrt();
            for i in 0..dh {
                let want = qkv[base + i] * inv;
                assert!(
                    (q[h * dh + i] - want).abs() < 1e-6,
                    "q[{h},{i}] = {} want {want}",
                    q[h * dh + i]
                );
            }
            for i in 0..dh {
                assert_eq!(g[h * dh + i], qkv[base + dh + i], "gate[{h},{i}]");
            }
        }
        // KV 行は k (前半) と v (後半) の写し。
        assert_eq!(&kv[..kv_dim], &k[..]);
        assert_eq!(&kv[kv_dim..], &qkv[qg + kv_dim..qg + 2 * kv_dim]);
    }

    /// 融合 (CPU ミラー) と unfused 参照 (CPU の qknorm + rope_neox_partial) が
    /// 絶対 1e-4 + 相対 1e-5 で一致する。KV 行の内容も同じ。
    #[test]
    fn mirror_matches_cpu_reference_within_tolerance() {
        let dh = 256usize;
        let n_rot = 64usize;
        let heads = 24usize;
        let kv_heads = 2usize;
        let qg = 2 * heads * dh;
        let kv_dim = kv_heads * dh;
        let eps = 1e-6f32;
        let theta = 10_000.0f32;
        let pos = 3_964usize;
        let mut qkv: Vec<f32> = (0..qg + 2 * kv_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.013)
            .collect();
        let wq: Vec<f32> = (0..dh).map(|i| 0.5 + ((i % 17) as f32) * 0.03).collect();
        let wk: Vec<f32> = (0..dh).map(|i| 0.7 + ((i % 11) as f32) * 0.02).collect();
        // ホストの cs 表 (カーネルと同じ式・同じ f32 演算)。
        let mut cs = vec![0.0f32; n_rot];
        {
            let posf = pos as f32;
            for j in 0..n_rot / 2 {
                let ang = posf * theta.powf(-2.0 * j as f32 / n_rot as f32);
                cs[2 * j] = ang.cos();
                cs[2 * j + 1] = ang.sin();
            }
        }
        let (mut q, mut g, mut k, mut kv) = (
            vec![0.0f32; heads * dh],
            vec![0.0f32; heads * dh],
            vec![0.0f32; kv_dim],
            vec![0.0f32; 2 * kv_dim],
        );
        cpu_qknorm_rope_kv_mirror(
            &qkv, &wq, &wk, &cs, heads, kv_heads, dh, n_rot, qg, kv_dim, eps, &mut q, &mut g,
            &mut k, &mut kv,
        );
        // unfused 参照: CPU の qknorm → rope_neox_partial。
        let mut qr = vec![0.0f32; heads * dh];
        for h in 0..heads {
            qr[h * dh..(h + 1) * dh].copy_from_slice(&qkv[h * 2 * dh..h * 2 * dh + dh]);
        }
        crate::tensor::qknorm_rows_inplace(&mut qr, 1, heads, dh, &wq, eps);
        crate::model::qwen4exp_attn::rope_neox_partial(&mut qr, heads, dh, n_rot, pos, theta);
        let mut kr = vec![0.0f32; kv_dim];
        for kh in 0..kv_heads {
            kr[kh * dh..(kh + 1) * dh]
                .copy_from_slice(&qkv[qg + kh * dh..qg + (kh + 1) * dh]);
        }
        crate::tensor::qknorm_rows_inplace(&mut kr, 1, kv_heads, dh, &wk, eps);
        crate::model::qwen4exp_attn::rope_neox_partial(&mut kr, kv_heads, dh, n_rot, pos, theta);
        let check = |a: &[f32], b: &[f32], what: &str| {
            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            for (x, y) in a.iter().zip(b.iter()) {
                max_abs = max_abs.max((x - y).abs());
                max_ref = max_ref.max(y.abs());
            }
            assert!(
                max_abs <= 1e-4 + max_ref * 1e-5,
                "{what}: max|diff| = {max_abs} (ref {max_ref})"
            );
        };
        // qkv を参照側で書き換えないよう、元の qkv を保つ (mirror は &[f32])。
        let _ = &mut qkv;
        check(&q, &qr, "q");
        check(&k, &kr, "k");
        check(&kv[..kv_dim], &kr, "KV 行の K");
        check(
            &kv[kv_dim..],
            &qkv[qg + kv_dim..qg + 2 * kv_dim],
            "KV 行の V",
        );
    }

    /// ゲート on で 1 回でも通れば 1 行出る / off なら出ない。
    #[test]
    fn fused_qkv_post_line_only_when_it_ran() {
        assert!(fused_qkv_post_line_with(false, 5, 1, 0, 0).is_none());
        assert!(fused_qkv_post_line_with(true, 0, 0, 0, 0).is_none());
        let line = fused_qkv_post_line_with(true, 5, 1, 2, 3).expect("発火したら出る");
        assert!(line.contains("gpu=5"), "{line}");
        assert!(line.contains("fail_reserve=1"), "{line}");
        assert!(line.contains("fail_shape=2"), "{line}");
        assert!(line.contains("fail_launch=3"), "{line}");
    }

    /// 収録済み `kernels_qkv_post.ptx` の引数が 17 本であることを固定する
    /// (古い PTX を読んで黙って別の行を書くのを防ぐ)。PTX がまだ無いときは省略。
    #[test]
    fn ptx_entry_params_counts_the_committed_qkv_post_ptx() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_qkv_post.ptx");
        let Ok(text) = std::fs::read_to_string(&p) else {
            eprintln!("PTX が無いので省略: {}", p.display());
            return;
        };
        assert_eq!(
            ptx_entry_params(&text, "dno_dec_qknorm_rope_kv"),
            Some(QKV_POST_NARGS),
            "dno_dec_qknorm_rope_kv の引数の数 (ptx パーサの前提)"
        );
    }
    /// GPU 実機 (`#[ignore]`): 融合カーネルと unfused の `dno_dec_qknorm_rope`
    /// (kernels_dec_dev.ptx) を同じ入力で撃ち、q / gate / k / KV 行を比較する。
    /// 差分は書き込み先だけなので **ビット一致**するのが契約。1e-5 で見る。
    ///
    /// 実行: `cargo test --release -p denno-engine --features cuda --lib -- --ignored
    /// gpu_fused_matches_unfused_qknorm_rope`
    #[test]
    #[ignore] // GPU が必要: cargo test --release --features cuda -p denno-engine -- --ignored
    fn gpu_fused_matches_unfused_qknorm_rope() {
        let dh = 256usize;
        let n_rot = 64usize;
        let heads = 24usize;
        let kv_heads = 2usize;
        let qg = 2 * heads * dh;
        let kv_dim = kv_heads * dh;
        let eps = 1e-6f32;
        let theta = 10_000.0f32;
        let pos = 3_964usize;
        let qkv: Vec<f32> = (0..qg + 2 * kv_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.013)
            .collect();
        let wq: Vec<f32> = (0..dh).map(|i| 0.5 + ((i % 17) as f32) * 0.03).collect();
        let wk: Vec<f32> = (0..dh).map(|i| 0.7 + ((i % 11) as f32) * 0.02).collect();
        let mut cs = vec![0.0f32; n_rot];
        {
            let posf = pos as f32;
            for j in 0..n_rot / 2 {
                let ang = posf * theta.powf(-2.0 * j as f32 / n_rot as f32);
                cs[2 * j] = ang.cos();
                cs[2 * j + 1] = ang.sin();
            }
        }
        let Some(ctx) = super::shared_ctx() else {
            eprintln!("CUDA デバイスが無いので省略");
            return;
        };
        ctx.make_current().expect("cuCtxSetCurrent");
        let Ok(lib) = lib() else {
            eprintln!("libcuda が無いので省略");
            return;
        };
        // unfused 参照のモジュール (収録済み kernels_dec_dev.ptx)。
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_dec_dev.ptx");
        let Ok(mut image) = std::fs::read(&p) else {
            eprintln!("kernels_dec_dev.ptx が無いので省略");
            return;
        };
        image.push(0);
        let f_old: CUfunction = unsafe {
            let mut module: CUmodule = std::ptr::null_mut();
            assert_eq!(
                (lib.module_load_data)(&mut module, image.as_ptr() as *const c_void),
                CUDA_SUCCESS,
                "cuModuleLoadData (dec_dev)"
            );
            let mut f: CUfunction = std::ptr::null_mut();
            assert_eq!(
                (lib.module_get_function)(
                    &mut f,
                    module,
                    b"dno_dec_qknorm_rope\0".as_ptr() as *const c_char,
                ),
                CUDA_SUCCESS,
                "dno_dec_qknorm_rope が dec_dev に無い"
            );
            f
        };
        let d_qkv = DevBuffer::from_slice(&qkv).expect("qkv");
        let d_wq = DevBuffer::from_slice(&wq).expect("wq");
        let d_wk = DevBuffer::from_slice(&wk).expect("wk");
        let (nq, ng, nk, nkv) = (heads * dh, heads * dh, kv_dim, 2 * kv_dim);
        // fused 側の出力。
        let (f_q, f_g, f_k, f_kv) = (
            DevBuffer::alloc(nq * 4).expect("q"),
            DevBuffer::alloc(ng * 4).expect("g"),
            DevBuffer::alloc(nk * 4).expect("k"),
            DevBuffer::alloc(nkv * 4).expect("kv"),
        );
        // fused が直接書く KV ミラーの行 (このトークン 1 行ぶん)。
        let (f_mk, f_mv) = (
            DevBuffer::alloc(nkv * 4).expect("mk"),
            DevBuffer::alloc(nkv * 4).expect("mv"),
        );
        // unfused 側の出力。
        let (o_q, o_g, o_k, o_kv) = (
            DevBuffer::alloc(nq * 4).expect("q"),
            DevBuffer::alloc(ng * 4).expect("g"),
            DevBuffer::alloc(nk * 4).expect("k"),
            DevBuffer::alloc(nkv * 4).expect("kv"),
        );
        // 1) unfused (dno_dec_qknorm_rope、15 引数)。
        {
            let mut cs_arr = [0f32; 2 * QKV_POST_CS_PAIRS];
            cs_arr[..cs.len()].copy_from_slice(&cs);
            let (mut p_qkv, mut p_q, mut p_g, mut p_k, mut p_kv) =
                (d_qkv.ptr(), o_q.ptr(), o_g.ptr(), o_k.ptr(), o_kv.ptr());
            let (mut p_wq, mut p_wk) = (d_wq.ptr(), d_wk.ptr());
            let mut p_cs = cs_arr;
            let (mut heads_c, mut nkv_c, mut dh_c) =
                (heads as c_int, kv_heads as c_int, dh as c_int);
            let (mut nrot_c, mut qg_c, mut kvd_c) =
                (n_rot as c_int, qg as c_int, kv_dim as c_int);
            let mut eps_c = eps;
            let mut args: Vec<*mut c_void> = vec![
                &mut p_qkv as *mut _ as *mut c_void,
                &mut p_q as *mut _ as *mut c_void,
                &mut p_g as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_kv as *mut _ as *mut c_void,
                &mut p_wq as *mut _ as *mut c_void,
                &mut p_wk as *mut _ as *mut c_void,
                &mut p_cs as *mut _ as *mut c_void,
                &mut heads_c as *mut _ as *mut c_void,
                &mut nkv_c as *mut _ as *mut c_void,
                &mut dh_c as *mut _ as *mut c_void,
                &mut nrot_c as *mut _ as *mut c_void,
                &mut qg_c as *mut _ as *mut c_void,
                &mut kvd_c as *mut _ as *mut c_void,
                &mut eps_c as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_async(
                    f_old,
                    ((heads + kv_heads) as u32, 1, 1),
                    (dh as u32, 1, 1),
                    (2 * dh * 4) as u32,
                    &mut args,
                )
            }
            .expect("unfused launch");
        }
        // 2) fused (dno_dec_qknorm_rope_kv、17 引数)。
        let a = QkvPostArgs {
            qkv: d_qkv.ptr(),
            q_out: f_q.ptr(),
            gate_out: f_g.ptr(),
            k_out: f_k.ptr(),
            kv_out: f_kv.ptr(),
            // ミラーの行の先頭 = このトークンの行 (テストでは 1 行だけ)。
            dst_k_row: f_mk.ptr(),
            dst_v_row: f_mv.ptr(),
            wq: d_wq.ptr(),
            wk: d_wk.ptr(),
            cs: &cs,
            heads,
            kv_heads,
            dh,
            n_rot,
            qg_dim: qg,
            kv_dim,
            eps,
        };
        launch_qknorm_rope_kv(&ctx, &a).expect("fused launch");
        ctx.sync().expect("sync");
        let read = |b: &DevBuffer, n: usize| b.to_vec::<f32>(n).expect("D2H");
        let (got_q, got_g, got_k, got_kv) =
            (read(&f_q, nq), read(&f_g, ng), read(&f_k, nk), read(&f_kv, nkv));
        let (got_mk, got_mv) = (read(&f_mk, nkv), read(&f_mv, nkv));
        let (ref_q, ref_g, ref_k, ref_kv) =
            (read(&o_q, nq), read(&o_g, ng), read(&o_k, nk), read(&o_kv, nkv));
        let check = |a: &[f32], b: &[f32], what: &str| {
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-5,
                    "{what}[{i}]: fused {x} vs unfused {y} (diff {})",
                    (x - y).abs()
                );
            }
        };
        check(&got_q, &ref_q, "q");
        check(&got_g, &ref_g, "gate");
        check(&got_k, &ref_k, "k");
        check(&got_kv, &ref_kv, "kv_out");
        // ミラーへ直接書いた行は unfused の kv_out と同じ内容。
        check(&got_mk, &ref_kv[..kv_dim], "mirror K 行");
        check(&got_mv, &ref_kv[kv_dim..], "mirror V 行");
    }
}
