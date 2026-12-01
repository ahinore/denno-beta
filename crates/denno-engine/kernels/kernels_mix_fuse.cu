// task 3811: turn2 prefill の hc mix (norm -> down -> lo -> up -> mixed -> inject)
// を **1 起動**に畳むカーネル。小さい nt 専用 (1 ブロック = 1 トークン)。
//
// なぜ: lab t3786b の `[q4ledger-pf]` は mix 段 34.3 ms / 96 呼び出し =
// 357 us/呼び出しで、内訳は launch 2.65 ms (768 発行) + **カーネル完了待ち
// 26.8 ms**。nt=19 では down の grid が 20 ブロック、inject が 1 ブロックで、
// 8 発の依存カーネルがどれも SM を埋めない = レイテンシ律速。
//
// 鎖のどの段も**トークンごとに独立**なので (norm は行ごと、down / lo / up /
// mixed / inject は行ごとの内積)、トークン間の同期は要らない。よって
// 1 ブロック = 1 トークンで全段を回せば、段間の grid 同期なしに 1 発で閉じる。
//
// 数値: 丸め順が鎖と変わる (決定論的)。
//   - norm は `dno_pf_rmsgroup_p` (既定 on の `DENNO_PF_MIX_NORMP`) と同一の
//     縮約木・同一の書き出し式なので **xn はビット一致**。
//   - down / up は「1 レーン = 1 要素、k ブロック昇順 → warp 木」で、既存の
//     k 分割 GEMM (`dno_mix_sk_q8_0`) の「部分和を s 昇順」とは順が違う。
//   - lo / mixed の sigmoid は `__expf` (既存の `dno_pf_mixed_fs` と同じ f32 近似)。
//     lo 側は鎖が `dno_pf_expf` (fp64 でビット一致を再現する版) なので 1-2 ULP 動く。
//     重みの量子化誤差 (Q8_0 で相対 1e-2 台) より 5 桁小さい。
//
// PTX へのコンパイル (lab に PTX=fuse を頼む):
//
//   nvcc -ptx -arch=compute_75 -O3 kernels_mix_fuse.cu -o kernels_mix_fuse.ptx
//
// 起動形 (cuda/mix.rs の pf_mix_fuse):
//   grid = (nt, 1, 1) / block = (512, 1, 1) / 動的 smem = (hc*e + lr) * 4 B
//   (実形 e=2,560 / hc=4 / lr=320 で 42.2 KiB)
#include <cuda_fp16.h>

// 1 ブロックのスレッド数 (cuda/mix.rs の PF_MIX_FUSE_THREADS と一致させる)。
#define FUSE_THREADS 512
// norm は既存カーネル (256 スレッド) と同じ縮約木にするため 256 本だけ使う。
#define FUSE_NORM_THREADS 256
// norm の 1 スレッドあたりの要素数上限 (kernels_pf_elem.cu の PFE_MAX_PER と同じ)。
#define FUSE_NORM_MAX_PER 16

// f16 -> f32 (kernels_mix_sk.cu の dno_sk_f16 と同一。NaN だけ式で作る)。
__device__ __forceinline__ float dno_fuse_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

// 引数 (17 本):
//   res    [nt][hc*e] f32      入力の残差 (pf_upload_res が入れたもの)
//   gamma  [hc][e]    f32      grouped RMS norm の重み
//   wd     [lr][rbd]  Q8_0     down の重み (k = hc*e, n = lr)
//   wu     [hc*e][rbu] Q8_0    up の重み (k = lr, n = hc*e)
//   wi     [hc][hc*e] f32      inject の重み (k = hc*e, n = hc)
//   xn     [nt][hc*e] f32      出力: norm の結果 (鎖と同じバイト列)
//   lo     [nt][lr]   f32      出力: silu 後の中間 (鎖と同じバイト列)
//   gate   [nt][hc*e] f32      出力: up の結果
//   mixed  [nt][e]    f32      出力: 結合後 (鎖と同じ意味)
//   inj    [nt][hc]   f32      出力: inject (1/hc 済み)
extern "C" __global__ void dno_mix_fuse_small(
    const float* __restrict__ res,
    const float* __restrict__ gamma,
    const unsigned char* __restrict__ wd,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ wi,
    float* __restrict__ xn,
    float* __restrict__ lo,
    float* __restrict__ gate,
    float* __restrict__ mixed,
    float* __restrict__ inj,
    int nt, int hc, int e, int lr, int rbd, int rbu, float eps)
{
    extern __shared__ float smem[];
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = FUSE_THREADS >> 5;
    const int kx = hc * e;
    float* s_x = smem;             // [kx]
    float* s_lo = smem + kx;       // [lr]
    const float inv_hc = 1.0f / (float)hc;
    const float* res_t = res + (size_t)t * (size_t)kx;
    float* xn_t = xn + (size_t)t * (size_t)kx;
    float* gate_t = gate + (size_t)t * (size_t)kx;
    float* mixed_t = mixed + (size_t)t * (size_t)e;
    float* inj_t = inj + (size_t)t * (size_t)hc;
    float* lo_t = lo + (size_t)t * (size_t)lr;

    // --- 1. grouped RMS norm (dno_pf_rmsgroup_p と同じ順) ---
    {
        __shared__ float s_part[FUSE_NORM_THREADS >> 5];
        __shared__ float s_inv;
        const int nper = (e + FUSE_NORM_THREADS - 1) / FUSE_NORM_THREADS;
        for (int s = 0; s < hc; ++s) {
            float v[FUSE_NORM_MAX_PER];
            float ss = 0.0f;
            if (tid < FUSE_NORM_THREADS) {
                const float* src = res_t + (size_t)s * (size_t)e;
#pragma unroll
                for (int k = 0; k < FUSE_NORM_MAX_PER; ++k) {
                    const int i = tid + k * FUSE_NORM_THREADS;
                    v[k] = 0.0f;
                    if (k < nper && i < e) {
                        const float x0 = src[i];
                        v[k] = x0;
                        ss = __fadd_rn(ss, __fmul_rn(x0, x0));
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ss = __fadd_rn(ss, __shfl_down_sync(0xffffffffu, ss, off));
                }
                if ((tid & 31) == 0) s_part[tid >> 5] = ss;
            }
            __syncthreads();
            if (tid == 0) {
                float tt = s_part[0];
                for (int w = 1; w < (FUSE_NORM_THREADS >> 5); ++w) tt = __fadd_rn(tt, s_part[w]);
                tt = __fdiv_rn(tt, (float)e);
                s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(tt, eps)));
            }
            __syncthreads();
            if (tid < FUSE_NORM_THREADS) {
                const float inv = s_inv;
                const float* g = gamma + (size_t)s * (size_t)e;
#pragma unroll
                for (int k = 0; k < FUSE_NORM_MAX_PER; ++k) {
                    const int i = tid + k * FUSE_NORM_THREADS;
                    if (k < nper && i < e) {
                        const float o = __fmul_rn(__fmul_rn(v[k], inv), g[i]);
                        s_x[s * e + i] = o;
                        xn_t[s * e + i] = o;
                    }
                }
            }
            __syncthreads();
        }
    }

    // --- 2. down (Q8_0): lo[r] = sum_k wd[r][k] * xn[k] ---
    {
        const int nb = kx >> 5;
        for (int r = warp; r < lr; r += nwarp) {
            const unsigned char* wr = wd + (size_t)r * (size_t)rbd;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const unsigned char* p = wr + (size_t)b * 34u;
                const float d = dno_fuse_f16(p);
                const int qv = (int)(signed char)p[2 + lane];
                acc = __fmaf_rn((float)qv * d, s_x[(b << 5) + lane], acc);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
            }
            if (lane == 0) s_lo[r] = acc;
        }
    }
    __syncthreads();

    // --- 3. lo apply: lo = silu(lo * (1/hc)) ---
    for (int i = tid; i < lr; i += FUSE_THREADS) {
        const float v0 = __fmul_rn(s_lo[i], inv_hc);
        s_lo[i] = __fmul_rn(v0, __fdividef(1.0f, __fadd_rn(1.0f, __expf(-v0))));
    }
    __syncthreads();
    for (int i = tid; i < lr; i += FUSE_THREADS) lo_t[i] = s_lo[i];

    // --- 4. up (Q8_0): gate[r] = sum_k wu[r][k] * lo[k] ---
    {
        const int nb = lr >> 5;
        for (int r = warp; r < kx; r += nwarp) {
            const unsigned char* wr = wu + (size_t)r * (size_t)rbu;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const unsigned char* p = wr + (size_t)b * 34u;
                const float d = dno_fuse_f16(p);
                const int qv = (int)(signed char)p[2 + lane];
                acc = __fmaf_rn((float)qv * d, s_lo[(b << 5) + lane], acc);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
            }
            if (lane == 0) gate_t[r] = acc;
        }
    }
    __syncthreads();

    // --- 5. inject (f32 重み): inj[s] = (sum_k wi[s][k] * xn[k]) * (1/hc) ---
    if (warp < hc) {
        const float* wr = wi + (size_t)warp * (size_t)kx;
        float acc = 0.0f;
        for (int k = lane; k < kx; k += 32) acc = __fmaf_rn(wr[k], s_x[k], acc);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
        }
        if (lane == 0) inj_t[warp] = __fmul_rn(acc, inv_hc);
    }

    // --- 6. mixed: out[d] = (sum_s xn[s][d] * sigmoid(gate[s][d])) * (1/hc) ---
    for (int d = tid; d < e; d += FUSE_THREADS) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const size_t i = (size_t)s * (size_t)e + (size_t)d;
            const float g = gate_t[i];
            const float sig = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g)));
            const float xv = s_x[i];
            acc = (s == 0) ? __fmul_rn(xv, sig) : __fadd_rn(acc, __fmul_rn(xv, sig));
        }
        mixed_t[d] = __fmul_rn(acc, inv_hc);
    }
}
