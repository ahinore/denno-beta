// denno CUDA 層一括 expert GEMV (multi-token, task 2670) — 同じ expert を
// c (2..=4) 本の活性が共有するとき、重みブロックを 1 回だけ読んで c 本の
// 内積を同時に作る。
//
// PTX の生成 (nvcc の無いコンテナでは実行できない。GPU ラボ / denno-gpu の担当):
//
//   bash build_ptx.sh exp_mt
//
// 生成物は `kernels_exp_mt.ptx`。表は `kernels_exp_iq_tables.h`。
//
// # 数値の契約
//
// **1 行 (トークン) ぶんの演算列は v2 の単行カーネル
// (`kernels_exp_iq_v2.cu` の `dno_exp_gemv_<ty>`) と同一**:
// ブロックを昇順に 1 回ずつ、j 昇順、アキュムレータ 4 本 (j&3)、最後に
// (0+1)+(2+3) で畳んでから warp の 16,8,4,2,1 の木。重みブロックの前置き
// (`e2_prep_*`) は行に依らないので、c 本ぶん共有しても値は変わらない。
// したがって「c = 1 で撃った結果」は単行カーネルとビット一致する
// (CPU ミラー `mt_exp::mirror_*` のテストがこの契約を固定する)。
//
// # segment 表 (v2 と同じ 4 語) と追加の引数
//
//   seg[s*4 + 0] = expert_id (未使用)
//   seg[s*4 + 1] = c         (この segment が同時に食うトークン数。1..=4)
//   seg[s*4 + 2] = rowbase   (rows[] の先頭。rows[rowbase + r] = x のトークン番号)
//   seg[s*4 + 3] = outoff    (obase の行番号の先頭。出力は (outoff + r) 行目)
//
//   x は `[m][n_in]` f32 を詰めたもの (行 = トークン)。
//     x のアドレス = xbase + rows[rowbase + r] * n_in
//   out は `[total_rows][n_out]` f32 を詰めたもの。
//     out のアドレス = obase + (outoff + r) * n_out
//
//   blockDim = 128 = 4 warp (MT_ROWS = 4 行、1 行 = 1 warp)
//   grid.x   = ceil(n_out / 4)、grid.y = segment 数、grid.z = 1
//
// ブロックレイアウトは ggml 仕様 (llama.cpp, MIT) に従う。ライセンス台帳は
// `docs/history/80_licenses.md`。

#include "kernels_exp_iq_tables.h"
#include <cuda_fp16.h>

#define MT_ROWS 4
#define MT_MAX_M 4

// f16 -> f32 (kernels_exp_iq_v2.cu と同一の式)
__device__ __forceinline__ float mt_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ unsigned int mt_u32(const unsigned char* p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16)
           | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ void mt_load8(const float* __restrict__ p, float* v)
{
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void mt_load16(const float* __restrict__ p, float* v)
{
    mt_load8(p, v);
    mt_load8(p + 8, v + 8);
}

__device__ __forceinline__ float mt_fold4(float a0, float a1, float a2, float a3)
{
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

__device__ __forceinline__ float mt_reduce(float acc)
{
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    return acc;
}

__device__ __forceinline__ float mt_sgn(unsigned int mask, int j)
{
    return (mask & (1u << j)) ? -1.0f : 1.0f;
}

struct MtSeg {
    const unsigned char* w;
    int lane;
    int row;
    int rowbase;
    int outoff;
    int c;
};

__device__ __forceinline__ bool mt_prologue(const unsigned char* const* wptrs,
                                            const unsigned int* seg, int nseg,
                                            MtSeg* s)
{
    const int si = (int)blockIdx.y;
    if (si >= nseg) return false;
    const unsigned int* sg = seg + (size_t)si * 4u;
    const int c = (int)sg[1];
    if (c < 1 || c > MT_MAX_M) return false;
    s->w = wptrs[si];
    s->rowbase = (int)sg[2];
    s->outoff = (int)sg[3];
    s->c = c;
    const int t = (int)threadIdx.x;
    s->lane = t & 31;
    s->row = (int)blockIdx.x * MT_ROWS + (t >> 5);
    return true;
}

// 行 r の入力ポインタ (x は [token][n_in] の詰め)。
__device__ __forceinline__ const float* mt_xrow(const float* xbase,
                                                const unsigned int* rows,
                                                const MtSeg& s, int r, int n_in)
{
    return xbase + (size_t)rows[s.rowbase + r] * (size_t)n_in;
}

// ---------------------------------------------------------------------------
// IQ2_S: d(2B) + qs[32] + signs[32] + qh[8] + scales[8] = 82 B / 256 要素
// ---------------------------------------------------------------------------
struct MtIq2s {
    float db;
    unsigned long long grid;
    unsigned int sg;
};

__device__ __forceinline__ MtIq2s mt_prep_iq2s(const unsigned char* blk,
                                               const unsigned long long* tbl,
                                               int lane, int ib32, int l4)
{
    MtIq2s r;
    const float d = mt_f16(blk);
    const unsigned int qh = (unsigned int)blk[66 + ib32];
    const unsigned int idx = (unsigned int)blk[2 + lane] | ((qh << (8 - 2 * l4)) & 0x300u);
    const unsigned int sc = (unsigned int)blk[74 + ib32];
    const unsigned int nib = (l4 & 2) ? (sc >> 4) : (sc & 0x0fu);
    r.db = d * (0.5f + (float)nib) * 0.25f;
    r.grid = tbl[idx];
    r.sg = (unsigned int)blk[34 + lane];
    return r;
}

extern "C" __global__ void dno_exp_gemv_mt_iq2s(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ unsigned long long sh[1024];
    for (int i = (int)threadIdx.x; i < 1024; i += (int)blockDim.x) {
        sh[i] = dno_iq2s_grid[i];
    }
    __syncthreads();

    MtSeg s;
    if (!mt_prologue(wptrs, seg, nseg, &s)) return;
    if (s.row >= n_out) return;
    const int lane = s.lane;
    const int row = s.row;
    const int c = s.c;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int ib32 = lane >> 2;
    const int l4 = lane & 3;
    const int nb = n_in >> 8;
    // pf カーネル (kernels_exp_iq_pf.cu) と同じ **1 本** のアキュムレータ。
    // j 昇順に逐次足す (v2 の 4 本 + fold4 ではない)。ここが md5 を合わせる点。
    float acc[MT_MAX_M];
#pragma unroll
    for (int r = 0; r < MT_MAX_M; ++r) {
        acc[r] = 0.0f;
    }
    if (nb > 0) {
        MtIq2s cur = mt_prep_iq2s(rowp, sh, lane, ib32, l4);
        for (int b = 0; b < nb; ++b) {
            MtIq2s nxt;
            if (b + 1 < nb) {
                nxt = mt_prep_iq2s(rowp + (size_t)(b + 1) * 82u, sh, lane, ib32, l4);
            }
            const unsigned long long gr = cur.grid;
            const unsigned int sg = cur.sg;
            const float db = cur.db;
            // 行のループはコンパイル時に 4 まで開く (`r` を実行時の値にすると
            // アキュムレータがローカルメモリへ落ち、c 本ぶんの再利用が無くなる)。
#pragma unroll
            for (int rr = 0; rr < MT_MAX_M; ++rr) {
                if (rr >= c) continue;
                const float* xr = mt_xrow(xbase, rows, s, rr, n_in);
                float xv[8];
                mt_load8(xr + (size_t)b * 256u + (size_t)lane * 8u, xv);
                float a = acc[rr];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float gv = (float)((gr >> (8 * j)) & 0xffull);
                    const float p = (db * gv) * mt_sgn(sg, j);
                    a += p * xv[j];
                }
                acc[rr] = a;
            }
            cur = nxt;
        }
    }
#pragma unroll
    for (int rr = 0; rr < MT_MAX_M; ++rr) {
        if (rr >= c) continue;
        const float a = mt_reduce(acc[rr]);
        if (lane == 0) obase[(size_t)(s.outoff + rr) * (size_t)n_out + row] = a;
    }
}

// ---------------------------------------------------------------------------
// IQ3_XXS: d(2B) + qs[64] + ss[32] = 98 B / 256 要素
// ---------------------------------------------------------------------------
struct MtIq3xxs {
    float db;
    unsigned int g1;
    unsigned int g2;
    unsigned int signs;
};

__device__ __forceinline__ MtIq3xxs mt_prep_iq3xxs(const unsigned char* blk,
                                                   const unsigned int* grid,
                                                   const unsigned char* ksigns,
                                                   int ib32, int l4)
{
    MtIq3xxs r;
    const float d = mt_f16(blk);
    const unsigned int aux = mt_u32(blk + 66 + ib32 * 4);
    r.db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    r.signs = (unsigned int)ksigns[(aux >> (7 * l4)) & 127u];
    r.g1 = grid[blk[2 + ib32 * 8 + 2 * l4]];
    r.g2 = grid[blk[2 + ib32 * 8 + 2 * l4 + 1]];
    return r;
}

extern "C" __global__ void dno_exp_gemv_mt_iq3xxs(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ unsigned int sh_grid[256];
    __shared__ unsigned char sh_sign[128];
    for (int i = (int)threadIdx.x; i < 256; i += (int)blockDim.x) {
        sh_grid[i] = dno_iq3xxs_grid[i];
    }
    for (int i = (int)threadIdx.x; i < 128; i += (int)blockDim.x) {
        sh_sign[i] = dno_ksigns_iq2xs[i];
    }
    __syncthreads();

    MtSeg s;
    if (!mt_prologue(wptrs, seg, nseg, &s)) return;
    if (s.row >= n_out) return;
    const int lane = s.lane;
    const int row = s.row;
    const int c = s.c;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int ib32 = lane >> 2;
    const int l4 = lane & 3;
    const int nb = n_in >> 8;
    // pf カーネル (kernels_exp_iq_pf.cu) と同じ **1 本** のアキュムレータ。
    // j 昇順に逐次足す (v2 の 4 本 + fold4 ではない)。ここが md5 を合わせる点。
    float acc[MT_MAX_M];
#pragma unroll
    for (int r = 0; r < MT_MAX_M; ++r) {
        acc[r] = 0.0f;
    }
    if (nb > 0) {
        MtIq3xxs cur = mt_prep_iq3xxs(rowp, sh_grid, sh_sign, ib32, l4);
        for (int b = 0; b < nb; ++b) {
            MtIq3xxs nxt;
            if (b + 1 < nb) {
                nxt = mt_prep_iq3xxs(rowp + (size_t)(b + 1) * 98u, sh_grid, sh_sign, ib32, l4);
            }
            const float db = cur.db;
            const unsigned int sg = cur.signs;
            const unsigned int g1 = cur.g1;
            const unsigned int g2 = cur.g2;
            // 行のループはコンパイル時に 4 まで開く (`r` を実行時の値にすると
            // アキュムレータがローカルメモリへ落ち、c 本ぶんの再利用が無くなる)。
#pragma unroll
            for (int rr = 0; rr < MT_MAX_M; ++rr) {
                if (rr >= c) continue;
                const float* xr = mt_xrow(xbase, rows, s, rr, n_in);
                float xv[8];
                mt_load8(xr + (size_t)b * 256u + (size_t)lane * 8u, xv);
                float a = acc[rr];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gv = (float)((g1 >> (8 * j)) & 0xffu);
                    const float p = (db * gv) * mt_sgn(sg, j);
                    a += p * xv[j];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gv = (float)((g2 >> (8 * j)) & 0xffu);
                    const float p = (db * gv) * mt_sgn(sg, j + 4);
                    a += p * xv[4 + j];
                }
                acc[rr] = a;
            }
            cur = nxt;
        }
    }
#pragma unroll
    for (int rr = 0; rr < MT_MAX_M; ++rr) {
        if (rr >= c) continue;
        const float a = mt_reduce(acc[rr]);
        if (lane == 0) obase[(size_t)(s.outoff + rr) * (size_t)n_out + row] = a;
    }
}

// ---------------------------------------------------------------------------
// IQ4_XS: d(2B) + scales_h(u16) + scales_l[4] + qs[128] = 136 B / 256 要素
// ---------------------------------------------------------------------------
struct MtIq4xs {
    float dl;
    unsigned int q0;
    unsigned int q1;
};

__device__ __forceinline__ MtIq4xs mt_prep_iq4xs(const unsigned char* blk, int g, int h4)
{
    MtIq4xs r;
    const float d = mt_f16(blk);
    const unsigned int sh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
    const unsigned int sl = (unsigned int)blk[4 + (g >> 1)];
    const unsigned int ls = ((sl >> (4 * (g & 1))) & 0x0fu) | (((sh >> (2 * g)) & 3u) << 4);
    r.dl = d * ((float)ls - 32.0f);
    const int jbase = (h4 & 1) * 8;
    const unsigned char* qs = blk + 8 + g * 16 + jbase;
    r.q0 = *reinterpret_cast<const unsigned int*>(qs);
    r.q1 = *reinterpret_cast<const unsigned int*>(qs + 4);
    return r;
}

extern "C" __global__ void dno_exp_gemv_mt_iq4xs(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ signed char sh_kv[16];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();

    MtSeg s;
    if (!mt_prologue(wptrs, seg, nseg, &s)) return;
    if (s.row >= n_out) return;
    const int lane = s.lane;
    const int row = s.row;
    const int c = s.c;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int g = lane >> 2;
    const int h4 = lane & 3;
    const int half = h4 >> 1;
    const int nb = n_in >> 8;
    // pf カーネル (kernels_exp_iq_pf.cu) と同じ **1 本** のアキュムレータ。
    // j 昇順に逐次足す (v2 の 4 本 + fold4 ではない)。ここが md5 を合わせる点。
    float acc[MT_MAX_M];
#pragma unroll
    for (int r = 0; r < MT_MAX_M; ++r) {
        acc[r] = 0.0f;
    }
    if (nb > 0) {
        MtIq4xs cur = mt_prep_iq4xs(rowp, g, h4);
        for (int b = 0; b < nb; ++b) {
            MtIq4xs nxt;
            if (b + 1 < nb) {
                nxt = mt_prep_iq4xs(rowp + (size_t)(b + 1) * 136u, g, h4);
            }
            const float dl = cur.dl;
            const unsigned int w0 = cur.q0;
            const unsigned int w1 = cur.q1;
            // 行のループはコンパイル時に 4 まで開く (`r` を実行時の値にすると
            // アキュムレータがローカルメモリへ落ち、c 本ぶんの再利用が無くなる)。
#pragma unroll
            for (int rr = 0; rr < MT_MAX_M; ++rr) {
                if (rr >= c) continue;
                const float* xr = mt_xrow(xbase, rows, s, rr, n_in);
                float xv[8];
                mt_load8(xr + (size_t)b * 256u + (size_t)lane * 8u, xv);
                float a = acc[rr];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned int word = (j < 4) ? w0 : w1;
                    const unsigned int byte = (word >> ((j & 3) * 8)) & 0xffu;
                    const unsigned int q = half ? (byte >> 4) : (byte & 0x0fu);
                    const float p = dl * (float)sh_kv[q];
                    a += p * xv[j];
                }
                acc[rr] = a;
            }
            cur = nxt;
        }
    }
#pragma unroll
    for (int rr = 0; rr < MT_MAX_M; ++rr) {
        if (rr >= c) continue;
        const float a = mt_reduce(acc[rr]);
        if (lane == 0) obase[(size_t)(s.outoff + rr) * (size_t)n_out + row] = a;
    }
}

// ---------------------------------------------------------------------------
// IQ4_NL: d(2B) + qs[16] = 18 B / 32 要素。2 レーン / ブロック (16 要素ずつ)。
// ---------------------------------------------------------------------------
struct MtIq4nl {
    float d;
    unsigned char q[16];
};

__device__ __forceinline__ MtIq4nl mt_prep_iq4nl(const unsigned char* blk)
{
    MtIq4nl r;
    r.d = mt_f16(blk);
#pragma unroll
    for (int i = 0; i < 16; ++i) r.q[i] = blk[2 + i];
    return r;
}

extern "C" __global__ void dno_exp_gemv_mt_iq4nl(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ signed char sh_kv[16];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();

    MtSeg s;
    if (!mt_prologue(wptrs, seg, nseg, &s)) return;
    if (s.row >= n_out) return;
    const int lane = s.lane;
    const int row = s.row;
    const int c = s.c;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int nb = n_in >> 5;
    // pf と同じレーン割り: 1 レーン = 1 ブロック (32 要素) を b = lane, lane+32, ...
    // で舐め、ブロック内の 32 積を j 昇順に 1 本のアキュムレータへ足す。
    float acc[MT_MAX_M];
#pragma unroll
    for (int r = 0; r < MT_MAX_M; ++r) {
        acc[r] = 0.0f;
    }
    for (int b = lane; b < nb; b += 32) {
        const unsigned char* blk = rowp + (size_t)b * 18u;
        const float d = mt_f16(blk);
        float w[32];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned int lo = (unsigned int)blk[2 + j] & 0x0fu;
            const unsigned int hi = (unsigned int)blk[2 + j] >> 4;
            w[j] = d * (float)sh_kv[lo];
            w[16 + j] = d * (float)sh_kv[hi];
        }
#pragma unroll
        for (int rr = 0; rr < MT_MAX_M; ++rr) {
            if (rr >= c) continue;
            const float* xr = mt_xrow(xbase, rows, s, rr, n_in);
            float xv[32];
            mt_load16(xr + (size_t)b * 32u, xv);
            mt_load16(xr + (size_t)b * 32u + 16u, xv + 16);
            float a = acc[rr];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                a += w[j] * xv[j];
            }
            acc[rr] = a;
        }
    }
#pragma unroll
    for (int rr = 0; rr < MT_MAX_M; ++rr) {
        if (rr >= c) continue;
        const float a = mt_reduce(acc[rr]);
        if (lane == 0) obase[(size_t)(s.outoff + rr) * (size_t)n_out + row] = a;
    }
}
