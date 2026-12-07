// task 4866: パス 1 (`dno_gdn_pre2`) の共有メモリを半分にする版。
//
// PTX へのコンパイル (build_ptx.sh の `gdn_pre2_split`):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_gdn_pre2_split.cu -o kernels_gdn_pre2_split.ptx
//
// なぜ: P4857 の ncu で `dno_gdn_pre2` は動的 smem 66.82 KB/block (66,816 B +
// 1.02 KB driver) のため **1 block/SM** に張り付き、占有率 8.32% (4 warps/SM)、
// Eligible 0.11 だった。原因は q と k を**同じブロック**で処理し、sa[C][128] と
// sb[C][128] の 2 枚 (C = 64 で 32 KB x 2) を同時に持つこと。
//
// ここでは q ヘッドと k ヘッドを**別ブロック**へ割る。どちらの正規化も自分の
// 列だけで閉じる (q_inv は sa、k_inv は sb の二乗和) ので、分けても演算列は
// 1 命令も変わらず**値はビット一致**する。1 ブロックが持つ大きな置き場は
// sa[C][128] の 1 枚だけになり、動的 smem は C = 64 で 33,792 B
// (chunk*128*4 + 4*chunk*4)。48 KB を切るので 2-3 block/SM になる。
//
// grid = (2*nk + nv, nchunks), block = 128 スレッド。
//   x <  nk      : q ヘッド kh = x        (qn と conv_st_out の q 列)
//   x <  2*nk    : k ヘッド kh = x - nk   (kn と conv_st_out の k 列)
//   x >= 2*nk    : v ヘッド h  = x - 2*nk (vn と eg/beta/lam/rlm)
//
// 引数・値は `dno_gdn_pre2` と同一 (置き場所とブロックの割り方だけ)。
// 前提 (ホスト側 `gdn_pf_c64_ok` と同じ): dk == dv == 128 / d_conv == 4 /
// conv_dim == 2*nk*dk + nv*dv / chunk は 32 か 64。形が違う / PTX が無いときは
// `dno_gdn_pre2` か `dno_gdn_c64_pre` へ fail closed。
//
// 値の行にコメントを付けないこと (kernel_invariants が `#define` の行末までを
// 値として読む)。
#define C64_MAXC 64
#define C64_DK 128
#define C64_DCONV 4
#define C64_CS 3
#define C64_PRE_THREADS 128

#include <cuda_bf16.h>

__device__ __forceinline__ float c64_silu_s(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ __nv_bfloat16 c64_bf_s(float x)
{
    return __float2bfloat16_rn(x);
}

extern "C" __global__ void
dno_gdn_pre2_split(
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
    float* sa = (float*)smem;              // [C][128] silu 出力 (q / k / v のどれか 1 枚)
    float* s0 = sa + C * C64_DK;           // [C] q_inv / k_inv、v では s_eg
    float* s1 = s0 + C;                    // [C] v では s_b
    float* s2 = s1 + C;                    // [C] v では s_lam
    float* s3 = s2 + C;                    // [C] v では s_rlm

    const int x = blockIdx.x;
    const int ci = blockIdx.y;
    const int t0 = ci * C;
    const int len = (n - t0 < C) ? (n - t0) : C;
    const int kd_total = nk * C64_DK;
    const int r = threadIdx.x;

    if (x < 2 * nk) {
        // ---- q ヘッド (x < nk) と k ヘッド (nk <= x < 2*nk) ----
        const int is_q = (x < nk);
        const int kh = is_q ? x : (x - nk);
        const int ch = is_q ? (kh * C64_DK + r) : (kd_total + kh * C64_DK + r);
        float w[C64_DCONV];
#pragma unroll
        for (int j = 0; j < C64_DCONV; ++j) w[j] = wconv[ch * C64_DCONV + j];
        // 窓 (直前 3 トークン)。時刻 < 0 は conv 初期状態 (cs = 3)。
        float w0, w1, w2;
        {
            const int tq = t0 - 3;
            for (int j = 0; j < C64_CS; ++j) {
                const int tau = tq + j;
                const float v = (tau >= 0) ? qkv[(long long)tau * conv_dim + ch]
                                           : conv_st_in[ch * C64_CS + (tau + 3)];
                if (j == 0) w0 = v;
                else if (j == 1) w1 = v;
                else w2 = v;
            }
        }
        // 生値を 4 トークン先まで**まとめて読んでから** conv の逐次列を回す
        // (読む順だけ。演算の順は 1 命令も変えない)。
        int tt = 0;
        for (; tt + 4 <= len; tt += 4) {
            const long long row = (long long)(t0 + tt) * conv_dim;
            const long long d1 = (long long)conv_dim;
            const float x0 = qkv[row + ch];
            const float x1 = qkv[row + d1 + ch];
            const float x2 = qkv[row + 2 * d1 + ch];
            const float x3 = qkv[row + 3 * d1 + ch];
            {
                const float a = w[0] * w0 + w[1] * w1 + w[2] * w2 + w[3] * x0;
                w0 = w1; w1 = w2; w2 = x0;
                sa[(tt + 0) * C64_DK + r] = c64_silu_s(a);
            }
            {
                const float a = w[0] * w0 + w[1] * w1 + w[2] * w2 + w[3] * x1;
                w0 = w1; w1 = w2; w2 = x1;
                sa[(tt + 1) * C64_DK + r] = c64_silu_s(a);
            }
            {
                const float a = w[0] * w0 + w[1] * w1 + w[2] * w2 + w[3] * x2;
                w0 = w1; w1 = w2; w2 = x2;
                sa[(tt + 2) * C64_DK + r] = c64_silu_s(a);
            }
            {
                const float a = w[0] * w0 + w[1] * w1 + w[2] * w2 + w[3] * x3;
                w0 = w1; w1 = w2; w2 = x3;
                sa[(tt + 3) * C64_DK + r] = c64_silu_s(a);
            }
        }
        for (; tt < C; ++tt) {
            if (tt < len) {
                const float xv = qkv[(long long)(t0 + tt) * conv_dim + ch];
                const float a = w[0] * w0 + w[1] * w1 + w[2] * w2 + w[3] * xv;
                w0 = w1; w1 = w2; w2 = xv;
                sa[tt * C64_DK + r] = c64_silu_s(a);
            } else {
                sa[tt * C64_DK + r] = 0.0f;
            }
        }
        __syncthreads();
        // L2 正規化 (1 ワープ = 1 トークン、4 ワープで回す)。
        {
            const int warp = r >> 5;
            const int lane = r & 31;
            for (int tq = warp; tq < len; tq += C64_PRE_THREADS / 32) {
                float ss = 0.0f;
                for (int c = lane; c < C64_DK; c += 32) {
                    const float v = sa[tq * C64_DK + c];
                    ss += v * v;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                }
                if (lane == 0) {
                    s0[tq] = (1.0f / sqrtf(ss + eps)) * (is_q ? q_scale : 1.0f);
                }
            }
        }
        __syncthreads();
        __nv_bfloat16* out = is_q ? qn : kn;
        const long long base = ((long long)(kh * nchunks + ci) * C) * C64_DK;
        for (int tq = 0; tq < C; ++tq) {
            const long long o = base + (long long)tq * C64_DK + r;
            if (tq < len) {
                out[o] = c64_bf_s(sa[tq * C64_DK + r] * s0[tq]);
            } else {
                out[o] = c64_bf_s(0.0f);
            }
        }
        // conv 窓の書き戻しは最終チャンクの 1 回だけ。
        if (t0 + len == n) {
            conv_st_out[ch * C64_CS + 0] = w0;
            conv_st_out[ch * C64_CS + 1] = w1;
            conv_st_out[ch * C64_CS + 2] = w2;
        }
        return;
    }

    // ---- v ヘッド (h = x - 2*nk) ----
    float* s_eg = s0;
    float* s_b = s1;
    float* s_lam = s2;
    float* s_rlm = s3;
    const int h = x - 2 * nk;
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
            if (j == 0) w0 = v;
            else if (j == 1) w1 = v;
            else w2 = v;
        }
        int tv = 0;
        for (; tv + 4 <= len; tv += 4) {
            const long long row = (long long)(t0 + tv) * conv_dim;
            const long long d1 = (long long)conv_dim;
            const float x0 = qkv[row + chv];
            const float x1 = qkv[row + d1 + chv];
            const float x2 = qkv[row + 2 * d1 + chv];
            const float x3 = qkv[row + 3 * d1 + chv];
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * x0;
                w0 = w1; w1 = w2; w2 = x0;
                sa[(tv + 0) * C64_DK + r] = c64_silu_s(acc);
            }
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * x1;
                w0 = w1; w1 = w2; w2 = x1;
                sa[(tv + 1) * C64_DK + r] = c64_silu_s(acc);
            }
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * x2;
                w0 = w1; w1 = w2; w2 = x2;
                sa[(tv + 2) * C64_DK + r] = c64_silu_s(acc);
            }
            {
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * x3;
                w0 = w1; w1 = w2; w2 = x3;
                sa[(tv + 3) * C64_DK + r] = c64_silu_s(acc);
            }
        }
        for (; tv < C; ++tv) {
            if (tv < len) {
                const float xv = qkv[(long long)(t0 + tv) * conv_dim + chv];
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * xv;
                w0 = w1; w1 = w2; w2 = xv;
                sa[tv * C64_DK + r] = c64_silu_s(acc);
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
        for (int tv = 0; tv < C; ++tv) {
            const long long o = vbase + (long long)tv * C64_DK + r;
            vn[o] = (tv < len) ? c64_bf_s(sa[tv * C64_DK + r]) : c64_bf_s(0.0f);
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
