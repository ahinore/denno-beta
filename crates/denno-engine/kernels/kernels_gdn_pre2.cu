// task 3866: prefill GDN の 3 パス版の**パス 1 だけ**を差し替える版。
//
// PTX へのコンパイル (build_ptx.sh の `gdn_pre2`):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_gdn_pre2.cu -o kernels_gdn_pre2.ptx
//
// なぜ: lab t3816b の nsys で `dno_gdn_c64_pre` は 324 起動 / 118.7 ms /
// 1 起動 366 us。読む量 (qkv f32 = n x conv_dim x 4 B) + 書く量 (qn/kn/vn の
// bf16) は 14k の 1 呼び出しで 176 MB なので、366 us は 480 GB/s にあたる
// (DRAM の到達は 1,683 GB/s)。conv の窓は**トークン方向に逐次**で、素の
// カーネルは 1 反復 = 2 ロード + 4 FMA + 2 ストアのループを C 回回すため、
// ロードが 1 本ずつしか出ない (C は実行時の値なので nvcc が展開できない)。
//
// ここでは**生値だけを 4 トークン先までまとめて読む**。conv の逐次列
// (`wq0 = wq1; wq1 = wq2; wq2 = xq;` と 4 項の和) は元のカーネルと 1 命令も
// 変えないので、**値はビット一致**する (丸めも変わらない)。
//
// 前提 (ホスト側 `gdn_pf_c64_ok` と同じ): dk == dv == 128 / d_conv == 4 /
// conv_dim == 2*nk*dk + nv*dv / chunk は 32 か 64。形が違う / PTX が無いときは
// `dno_gdn_c64_pre` へ fail closed。
//
// 値の行にコメントを付けないこと (kernel_invariants が `#define` の行末までを
// 値として読む)。
#define C64_MAXC 64
#define C64_DK 128
#define C64_DCONV 4
#define C64_CS 3
#define C64_PRE_THREADS 128

#include <cuda_bf16.h>

__device__ __forceinline__ float c64_silu(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ __nv_bfloat16 c64_bf(float x)
{
    return __float2bfloat16_rn(x);
}

extern "C" __global__ void
dno_gdn_pre2(
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ conv_st_in,
    const float* __restrict__ wconv,
    const float* __restrict__ wa,
    const float* __restrict__ wdt,
    __nv_bfloat16* __restrict__ qn,
    __nv_bfloat16* __restrict__ kn,
    __nv_bfloat16* __restrict__ vn,
    float* __restrict__ lam_g,
    float* __restrict__ rlm_g,
    float* __restrict__ b_g,
    float* __restrict__ eg_g,
    float* __restrict__ conv_st_out,
    int n, int nk, int nv, int conv_dim, int chunk, int nchunks, float eps, float q_scale)
{
    extern __shared__ unsigned char smem[];
    const int C = chunk;
    float* sa = (float*)smem;              // [C][128] silu 出力 (q or k or v)
    float* sb = sa + C * C64_DK;           // [C][128] (k 用)
    float* ssc = sb + C * C64_DK;          // [C] q_inv / k_inv
    float* s_eg = ssc + C;                 // [C]
    float* s_b = s_eg + C;                 // [C]
    float* s_lam = s_b + C;                // [C]
    float* s_rlm = s_lam + C;              // [C]

    const int x = blockIdx.x;
    const int ci = blockIdx.y;
    const int t0 = ci * C;
    const int len = (n - t0 < C) ? (n - t0) : C;
    const int kd_total = nk * C64_DK;
    const int r = threadIdx.x;

    if (x < nk) {
        const int kh = x;
        const int chq = kh * C64_DK + r;
        const int chk = kd_total + kh * C64_DK + r;
        float wq[C64_DCONV], wk[C64_DCONV];
#pragma unroll
        for (int j = 0; j < C64_DCONV; ++j) {
            wq[j] = wconv[chq * C64_DCONV + j];
            wk[j] = wconv[chk * C64_DCONV + j];
        }
        // 窓 (直前 3 トークン)。時刻 < 0 は conv 初期状態 (cs = 3)。
        float wq0, wq1, wq2, wk0, wk1, wk2;
        {
            const int tq = t0 - 3;
            for (int j = 0; j < C64_CS; ++j) {
                const int tau = tq + j;
                const float vq = (tau >= 0) ? qkv[(long long)tau * conv_dim + chq]
                                            : conv_st_in[chq * C64_CS + (tau + 3)];
                const float vk = (tau >= 0) ? qkv[(long long)tau * conv_dim + chk]
                                            : conv_st_in[chk * C64_CS + (tau + 3)];
                if (j == 0) { wq0 = vq; wk0 = vk; }
                else if (j == 1) { wq1 = vq; wk1 = vk; }
                else { wq2 = vq; wk2 = vk; }
            }
        }
        // task 3866: 生値を 4 トークン先まで**まとめて読んでから** conv の
        // 逐次列を回す (読む順だけ。演算の順は 1 命令も変えない)。
        int tt = 0;
        for (; tt + 4 <= len; tt += 4) {
            const long long row = (long long)(t0 + tt) * conv_dim;
            const long long d1 = (long long)conv_dim;
            const float xq0 = qkv[row + chq];
            const float xq1 = qkv[row + d1 + chq];
            const float xq2 = qkv[row + 2 * d1 + chq];
            const float xq3 = qkv[row + 3 * d1 + chq];
            const float xk0 = qkv[row + chk];
            const float xk1 = qkv[row + d1 + chk];
            const float xk2 = qkv[row + 2 * d1 + chk];
            const float xk3 = qkv[row + 3 * d1 + chk];
            {
                const float aq = wq[0] * wq0 + wq[1] * wq1 + wq[2] * wq2 + wq[3] * xq0;
                const float ak = wk[0] * wk0 + wk[1] * wk1 + wk[2] * wk2 + wk[3] * xk0;
                wq0 = wq1; wq1 = wq2; wq2 = xq0;
                wk0 = wk1; wk1 = wk2; wk2 = xk0;
                sa[(tt + 0) * C64_DK + r] = c64_silu(aq);
                sb[(tt + 0) * C64_DK + r] = c64_silu(ak);
            }
            {
                const float aq = wq[0] * wq0 + wq[1] * wq1 + wq[2] * wq2 + wq[3] * xq1;
                const float ak = wk[0] * wk0 + wk[1] * wk1 + wk[2] * wk2 + wk[3] * xk1;
                wq0 = wq1; wq1 = wq2; wq2 = xq1;
                wk0 = wk1; wk1 = wk2; wk2 = xk1;
                sa[(tt + 1) * C64_DK + r] = c64_silu(aq);
                sb[(tt + 1) * C64_DK + r] = c64_silu(ak);
            }
            {
                const float aq = wq[0] * wq0 + wq[1] * wq1 + wq[2] * wq2 + wq[3] * xq2;
                const float ak = wk[0] * wk0 + wk[1] * wk1 + wk[2] * wk2 + wk[3] * xk2;
                wq0 = wq1; wq1 = wq2; wq2 = xq2;
                wk0 = wk1; wk1 = wk2; wk2 = xk2;
                sa[(tt + 2) * C64_DK + r] = c64_silu(aq);
                sb[(tt + 2) * C64_DK + r] = c64_silu(ak);
            }
            {
                const float aq = wq[0] * wq0 + wq[1] * wq1 + wq[2] * wq2 + wq[3] * xq3;
                const float ak = wk[0] * wk0 + wk[1] * wk1 + wk[2] * wk2 + wk[3] * xk3;
                wq0 = wq1; wq1 = wq2; wq2 = xq3;
                wk0 = wk1; wk1 = wk2; wk2 = xk3;
                sa[(tt + 3) * C64_DK + r] = c64_silu(aq);
                sb[(tt + 3) * C64_DK + r] = c64_silu(ak);
            }
        }
        for (; tt < C; ++tt) {
            if (tt < len) {
                const long long row = (long long)(t0 + tt) * conv_dim;
                const float xq = qkv[row + chq];
                const float xk = qkv[row + chk];
                const float aq = wq[0] * wq0 + wq[1] * wq1 + wq[2] * wq2 + wq[3] * xq;
                const float ak = wk[0] * wk0 + wk[1] * wk1 + wk[2] * wk2 + wk[3] * xk;
                wq0 = wq1; wq1 = wq2; wq2 = xq;
                wk0 = wk1; wk1 = wk2; wk2 = xk;
                sa[tt * C64_DK + r] = c64_silu(aq);
                sb[tt * C64_DK + r] = c64_silu(ak);
            } else {
                sa[tt * C64_DK + r] = 0.0f;
                sb[tt * C64_DK + r] = 0.0f;
            }
        }
        __syncthreads();
        // L2 正規化 (1 ワープ = 1 トークン、4 ワープで回す)。
        {
            const int warp = r >> 5;
            const int lane = r & 31;
            for (int tt = warp; tt < len; tt += C64_PRE_THREADS / 32) {
                float sq = 0.0f;
                float sk2 = 0.0f;
                for (int c = lane; c < C64_DK; c += 32) {
                    const float qv = sa[tt * C64_DK + c];
                    const float kv = sb[tt * C64_DK + c];
                    sq += qv * qv;
                    sk2 += kv * kv;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    sk2 += __shfl_xor_sync(0xffffffffu, sk2, off);
                }
                if (lane == 0) {
                    ssc[tt] = (1.0f / sqrtf(sq + eps)) * q_scale;
                    s_b[tt] = 1.0f / sqrtf(sk2 + eps);
                }
            }
        }
        __syncthreads();
        const long long base = ((long long)(kh * nchunks + ci) * C) * C64_DK;
        for (int tt = 0; tt < C; ++tt) {
            const long long o = base + (long long)tt * C64_DK + r;
            if (tt < len) {
                qn[o] = c64_bf(sa[tt * C64_DK + r] * ssc[tt]);
                kn[o] = c64_bf(sb[tt * C64_DK + r] * s_b[tt]);
            } else {
                qn[o] = c64_bf(0.0f);
                kn[o] = c64_bf(0.0f);
            }
        }
        // conv 窓の書き戻しは最終チャンクの 1 回だけ。
        if (t0 + len == n) {
            conv_st_out[chq * C64_CS + 0] = wq0;
            conv_st_out[chq * C64_CS + 1] = wq1;
            conv_st_out[chq * C64_CS + 2] = wq2;
            conv_st_out[chk * C64_CS + 0] = wk0;
            conv_st_out[chk * C64_CS + 1] = wk1;
            conv_st_out[chk * C64_CS + 2] = wk2;
        }
        return;
    }

    // ---- v ヘッド (h = x - nk) ----
    const int h = x - nk;
    const int chv = 2 * kd_total + h * C64_DK + r;
    {
        float wv[C64_DCONV];
#pragma unroll
        for (int j = 0; j < C64_DCONV; ++j) wv[j] = wconv[chv * C64_DCONV + j];
        float w0, w1, w2;
        for (int j = 0; j < C64_CS; ++j) {
            const int tau = t0 - 3 + j;
            const float v = (tau >= 0) ? qkv[(long long)tau * conv_dim + chv]
                                       : conv_st_in[chv * C64_CS + (tau + 3)];
            if (j == 0) w0 = v; else if (j == 1) w1 = v; else w2 = v;
        }
        int tv = 0;
        for (; tv + 4 <= len; tv += 4) {
            const long long row = (long long)(t0 + tv) * conv_dim;
            const long long d1 = (long long)conv_dim;
            const float xv0 = qkv[row + chv];
            const float xv1 = qkv[row + d1 + chv];
            const float xv2 = qkv[row + 2 * d1 + chv];
            const float xv3 = qkv[row + 3 * d1 + chv];
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * xv0;
                w0 = w1; w1 = w2; w2 = xv0;
                sa[(tv + 0) * C64_DK + r] = c64_silu(acc);
            }
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * xv1;
                w0 = w1; w1 = w2; w2 = xv1;
                sa[(tv + 1) * C64_DK + r] = c64_silu(acc);
            }
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * xv2;
                w0 = w1; w1 = w2; w2 = xv2;
                sa[(tv + 2) * C64_DK + r] = c64_silu(acc);
            }
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * xv3;
                w0 = w1; w1 = w2; w2 = xv3;
                sa[(tv + 3) * C64_DK + r] = c64_silu(acc);
            }
        }
        for (; tv < C; ++tv) {
            if (tv < len) {
                const float xv = qkv[(long long)(t0 + tv) * conv_dim + chv];
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * xv;
                w0 = w1; w1 = w2; w2 = xv;
                sa[tv * C64_DK + r] = c64_silu(acc);
            } else {
                sa[tv * C64_DK + r] = 0.0f;
            }
        }
        // eg / beta (1 トークン = 1 スレッド。端数は eg=1 / b=0)。
        if (r < C) {
            if (r < len) {
                const long long row = (long long)(t0 + r) * nv + h;
                const float a = alpha[row] + wdt[h];
                const float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));
                s_eg[r] = expf(wa[h] * sp);
                s_b[r] = 1.0f / (1.0f + expf(-beta[row]));
            } else {
                s_eg[r] = 1.0f;
                s_b[r] = 0.0f;
            }
        }
        __syncthreads();
        if (r == 0) {
            float acc = 1.0f;
            for (int t = 0; t < C; ++t) {
                acc *= s_eg[t];
                s_lam[t] = acc;
            }
            acc = 1.0f;
            for (int t = C - 1; t >= 0; --t) {
                s_rlm[t] = acc;
                acc *= s_eg[t];
            }
        }
        __syncthreads();
        const long long vbase = ((long long)(h * nchunks + ci) * C) * C64_DK;
        for (int tt = 0; tt < C; ++tt) {
            const long long o = vbase + (long long)tt * C64_DK + r;
            vn[o] = (tt < len) ? c64_bf(sa[tt * C64_DK + r]) : c64_bf(0.0f);
        }
        if (r < C) {
            const long long o = (long long)h * n + t0 + r;
            lam_g[o] = s_lam[r];
            rlm_g[o] = s_rlm[r];
            b_g[o] = s_b[r];
            // pass2 は減衰の比 Rdec[i][j] = prod_{m=j+1..i} eg_m を **積で**作る
            // (lam_i/lam_j の商は C = 64 で 0/0 になる。eg = 0.1 なら
            //  lam[63] は f32 で 0 に落ちる)。そのために eg も要る。
            eg_g[o] = s_eg[r];
        }
        if (t0 + len == n) {
            conv_st_out[chv * C64_CS + 0] = w0;
            conv_st_out[chv * C64_CS + 1] = w1;
            conv_st_out[chv * C64_CS + 2] = w2;
        }
    }
}

