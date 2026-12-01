// denno CUDA decode MoE の融合 (task 3720) — IQ 系 expert の decode 用。
//
// PTX の生成 (nvcc の無いコンテナでは実行できない。GPU ラボ / denno-gpu の担当):
//
//   bash build_ptx.sh moe_fuse
//
// 生成物は `kernels_moe_fuse.ptx`。表は `kernels_exp_iq_tables.h`。
// ゲートは `DENNO_DEC_FUSE_MOE` (0 = off / 1 = gate+up+silu / 2 = それ + down と和)。
//
// # 何を減らすか (P3650 の decode 台帳、短い文脈、ms/token)
//
// 1 層の expert 段は「gate (1 起動) + up (1 起動) + silu (1 起動) + down (1 起動)
// + 和 (1 起動) + 同期 1 回」で、gate+up は task 204 で既に 1 起動に畳んである
// (2*nseg segment を同じ grid に載せる)。残っている固定費は
//   (a) silu の起動 1 本/層と、gate/up の出力を global に書いて silu が読み直す
//       往復 (実形で 2 x 10 x 640 x 4 B = 51 KB の書き + 51 KB の読み/層)、
//   (b) down の出力 h を global に書いて和が読み直す往復と、和の起動 1 本/層。
// この 2 つを消すのがこのファイルの 2 本:
//
//   `dno_moe_fuse_gu_<ty>` : gate と up を **同じ x で同時に** 計算し (warp 0-3 が
//      gate、warp 4-7 が up の同じ行番号)、block 内の shared で 1 回だけ受け渡して
//     `silu(gate) * up` を書く。起動 3 -> 1 本、中間の往復 0。
//   `dno_moe_fuse_dc_<ty>` : down を書いたあと、**その行範囲を最後に書き終えた
//     block** が重み付き和を取って層の出力へ書く (split-K の last-block 縮約)。
//     起動 2 -> 1 本、h の往復は残るが psum への別起動と D2H の待ちが減る。
//
// # 数値の契約
//
// 1 行の積和は `kernels_exp_iq_ld2.cu` の同名カーネルと**同じ式・同じ順**
// (レーン分割 / アキュムレータ 4 本 / e5_fold4 / e5_reduce の 16,8,4,2,1) を
// そのまま写している。silu は `dno_exp_silu_mul` と同じ
// `v / (1.0f + expf(-v))`。和は `dno_dec_exp_sum` と同じ
// 「t 昇順の 1 アキュムレータ + 明示 __fadd_rn/__fmul_rn」。
// したがって **ゲート値 1 でも 2 でも、ミスの無い層の出力は従来経路とビット一致**
// する (md5 SAME が期待値)。1 つでも満たさない形ではホストが従来経路へ落とす。
//
// ブロックレイアウトは ggml 仕様 (llama.cpp, MIT) に従う。ライセンス台帳は
// `docs/history/80_licenses.md`。

#include "kernels_exp_iq_tables.h"
#include <cuda_fp16.h>

// 1 block = MF_ROWS 行 x 2 (gate / up) = 8 warp。
#define MF_ROWS 4
#define MF_WARPS 8

// 8 本の f32 を float4 x 2 本で読む (x の先頭は 32 B 境界。呼び出し側が保証)。
__device__ __forceinline__ void mf_load8(const float* __restrict__ p, float* v)
{
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// 16 本の f32 を float4 x 4 本で読む。
__device__ __forceinline__ void mf_load16(const float* __restrict__ p, float* v)
{
    mf_load8(p, v);
    mf_load8(p + 8, v + 8);
}

// 4 本のアキュムレータを (0+1)+(2+3) で畳む。
__device__ __forceinline__ float mf_fold4(float a0, float a1, float a2, float a3)
{
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

__device__ __forceinline__ float mf_sgn(unsigned int mask, int j)
{
    return (mask & (1u << j)) ? -1.0f : 1.0f;
}

// warp 内の合計 (ld2 と同じ 16,8,4,2,1 の木)。
__device__ __forceinline__ float mf_reduce(float acc)
{
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    return acc;
}

// f16 -> f32 (ld2 と同一の式)
__device__ __forceinline__ float mf_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ unsigned int mf_u32(const unsigned char* p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16)
           | ((unsigned int)p[3] << 24);
}

// segment 表 (4 u32: [1] は必ず 1、[2] = x のオフセット、[3] = 出力のオフセット)。
__device__ __forceinline__ const unsigned int* mf_seg(const unsigned int* seg, int si)
{
    return seg + (size_t)si * 4u;
}

// ---------------------------------------------------------------------------
// IQ2_S: d(2B) + qs[32] + signs[32] + qh[8] + scales[8] = 82 B / 256 要素
// ---------------------------------------------------------------------------
struct MfIq2s {
    float p0, p1, p2;
    unsigned short pack;
    unsigned int sg;
};

__device__ __forceinline__ MfIq2s mf_prep_iq2s(const unsigned char* blk,
                                               const unsigned short* tbl,
                                               int lane, int ib32, int l4)
{
    MfIq2s r;
    const float d = mf_f16(blk);
    const unsigned int qh = (unsigned int)blk[66 + ib32];
    const unsigned int idx = (unsigned int)blk[2 + lane]
                             | ((qh << (8 - 2 * l4)) & 0x300u);
    const unsigned int sc = (unsigned int)blk[74 + ib32];
    const unsigned int nib = (l4 & 2) ? (sc >> 4) : (sc & 0x0fu);
    const float db = d * (0.5f + (float)nib) * 0.25f;
    r.p0 = db * 8.0f;
    r.p1 = db * 25.0f;
    r.p2 = db * 43.0f;
    r.pack = tbl[idx];
    r.sg = (unsigned int)blk[34 + lane];
    return r;
}

__device__ __forceinline__ float mf_dot_iq2s(const unsigned char* __restrict__ rowp,
                                             const float* __restrict__ x,
                                             int lane, int nb, const unsigned short* sh)
{
    const int ib32 = lane >> 2;
    const int l4 = lane & 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        MfIq2s cur = mf_prep_iq2s(rowp, sh, lane, ib32, l4);
        float xa[8];
        mf_load8(x + (size_t)lane * 8u, xa);
        for (int b = 0; b < nb; ++b) {
            MfIq2s nxt;
            float xb[8];
            if (b + 1 < nb) {
                nxt = mf_prep_iq2s(rowp + (size_t)(b + 1) * 82u, sh, lane, ib32, l4);
                mf_load8(x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);
            }
            const unsigned short pk = cur.pack;
            const unsigned int sg = cur.sg;
            const float p0 = cur.p0, p1 = cur.p1, p2 = cur.p2;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned int k = (unsigned int)(pk >> (2 * j)) & 3u;
                const float p = (k == 0u) ? p0 : ((k == 1u) ? p1 : p2);
                const float q = p * mf_sgn(sg, j);
                if ((j & 3) == 0) a0 += q * xa[j];
                else if ((j & 3) == 1) a1 += q * xa[j];
                else if ((j & 3) == 2) a2 += q * xa[j];
                else a3 += q * xa[j];
            }
            cur = nxt;
#pragma unroll
            for (int j = 0; j < 8; ++j) xa[j] = xb[j];
        }
    }
    return mf_reduce(mf_fold4(a0, a1, a2, a3));
}

// ---------------------------------------------------------------------------
// IQ3_XXS: d(2B) + qs[64] + ss[32] = 98 B / 256 要素
// ---------------------------------------------------------------------------
struct MfIq3xxs {
    float db;
    unsigned int g1;
    unsigned int g2;
    unsigned int signs;
};

__device__ __forceinline__ MfIq3xxs mf_prep_iq3xxs(const unsigned char* blk,
                                                   const unsigned int* grid,
                                                   const unsigned char* ksigns,
                                                   int ib32, int l4)
{
    MfIq3xxs r;
    const float d = mf_f16(blk);
    const unsigned int aux = mf_u32(blk + 66 + ib32 * 4);
    r.db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    r.signs = (unsigned int)ksigns[(aux >> (7 * l4)) & 127u];
    r.g1 = grid[blk[2 + ib32 * 8 + 2 * l4]];
    r.g2 = grid[blk[2 + ib32 * 8 + 2 * l4 + 1]];
    return r;
}

__device__ __forceinline__ float mf_dot_iq3xxs(const unsigned char* __restrict__ rowp,
                                               const float* __restrict__ x,
                                               int lane, int nb, const unsigned int* grid,
                                               const unsigned char* ksigns)
{
    const int ib32 = lane >> 2;
    const int l4 = lane & 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        MfIq3xxs cur = mf_prep_iq3xxs(rowp, grid, ksigns, ib32, l4);
        float xa[8];
        mf_load8(x + (size_t)lane * 8u, xa);
        for (int b = 0; b < nb; ++b) {
            MfIq3xxs nxt;
            float xb[8];
            if (b + 1 < nb) {
                nxt = mf_prep_iq3xxs(rowp + (size_t)(b + 1) * 98u, grid, ksigns, ib32, l4);
                mf_load8(x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);
            }
            const float db = cur.db;
            const unsigned int sg = cur.signs;
            const unsigned int g1 = cur.g1;
            const unsigned int g2 = cur.g2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g1 >> (8 * j)) & 0xffu);
                const float p = (db * gv) * mf_sgn(sg, j);
                if ((j & 1) == 0) a0 += p * xa[j];
                else a1 += p * xa[j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g2 >> (8 * j)) & 0xffu);
                const float p = (db * gv) * mf_sgn(sg, j + 4);
                if ((j & 1) == 0) a2 += p * xa[4 + j];
                else a3 += p * xa[4 + j];
            }
            cur = nxt;
#pragma unroll
            for (int j = 0; j < 8; ++j) xa[j] = xb[j];
        }
    }
    return mf_reduce(mf_fold4(a0, a1, a2, a3));
}

// ---------------------------------------------------------------------------
// IQ3_S: d(2B) + qs[64] + qh[8] + signs[32] + scales[4] = 110 B / 256 要素
// ---------------------------------------------------------------------------
struct MfIq3s {
    float db;
    unsigned int g1;
    unsigned int g2;
    unsigned int signs;
};

__device__ __forceinline__ MfIq3s mf_prep_iq3s(const unsigned char* blk,
                                               const unsigned int* tbl,
                                               int g, int l4)
{
    MfIq3s r;
    const float d = mf_f16(blk);
    const unsigned int sc = (unsigned int)blk[106 + (g >> 1)];
    const unsigned int nib = (g & 1) ? (sc >> 4) : (sc & 0x0fu);
    r.db = d * (1.0f + 2.0f * (float)nib);
    const unsigned int qh = (unsigned int)blk[66 + g];
    const unsigned int idx1 = (unsigned int)blk[2 + g * 8 + 2 * l4]
                              | ((qh << (8 - 2 * l4)) & 256u);
    const unsigned int idx2 = (unsigned int)blk[2 + g * 8 + 2 * l4 + 1]
                              | ((qh << (7 - 2 * l4)) & 256u);
    r.signs = (unsigned int)blk[74 + g * 4 + l4];
    r.g1 = tbl[idx1];
    r.g2 = tbl[idx2];
    return r;
}

__device__ __forceinline__ float mf_dot_iq3s(const unsigned char* __restrict__ rowp,
                                             const float* __restrict__ x,
                                             int lane, int nb, const unsigned int* tbl)
{
    const int g = lane >> 2;
    const int l4 = lane & 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        MfIq3s cur = mf_prep_iq3s(rowp, tbl, g, l4);
        float xa[8];
        mf_load8(x + (size_t)lane * 8u, xa);
        for (int b = 0; b < nb; ++b) {
            MfIq3s nxt;
            float xb[8];
            if (b + 1 < nb) {
                nxt = mf_prep_iq3s(rowp + (size_t)(b + 1) * 110u, tbl, g, l4);
                mf_load8(x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);
            }
            const float db = cur.db;
            const unsigned int sg = cur.signs;
            const unsigned int g1 = cur.g1;
            const unsigned int g2 = cur.g2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g1 >> (8 * j)) & 0xffu);
                const float p = (db * gv) * mf_sgn(sg, j);
                if ((j & 1) == 0) a0 += p * xa[j];
                else a1 += p * xa[j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g2 >> (8 * j)) & 0xffu);
                const float p = (db * gv) * mf_sgn(sg, j + 4);
                if ((j & 1) == 0) a2 += p * xa[4 + j];
                else a3 += p * xa[4 + j];
            }
            cur = nxt;
#pragma unroll
            for (int j = 0; j < 8; ++j) xa[j] = xb[j];
        }
    }
    return mf_reduce(mf_fold4(a0, a1, a2, a3));
}

// ---------------------------------------------------------------------------
// IQ4_XS: d(2B) + scales_h(u16) + scales_l[4] + qs[128] = 136 B / 256 要素
// ---------------------------------------------------------------------------
struct MfIq4xs {
    float dl;
    unsigned int q0;
    unsigned int q1;
};

__device__ __forceinline__ MfIq4xs mf_prep_iq4xs(const unsigned char* blk, int g, int h4)
{
    MfIq4xs r;
    const float d = mf_f16(blk);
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

__device__ __forceinline__ float mf_dot_iq4xs(const unsigned char* __restrict__ rowp,
                                              const float* __restrict__ x,
                                              int lane, int nb, const signed char* sh_kv)
{
    const int g = lane >> 2;
    const int h4 = lane & 3;
    const int half = h4 >> 1;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        MfIq4xs cur = mf_prep_iq4xs(rowp, g, h4);
        for (int b = 0; b < nb; ++b) {
            MfIq4xs nxt;
            if (b + 1 < nb) {
                nxt = mf_prep_iq4xs(rowp + (size_t)(b + 1) * 136u, g, h4);
            }
            float xv[8];
            mf_load8(x + (size_t)b * 256u + (size_t)lane * 8u, xv);
            const float dl = cur.dl;
            const unsigned int w0 = cur.q0;
            const unsigned int w1 = cur.q1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned int word = (j < 4) ? w0 : w1;
                const unsigned int byte = (word >> (((j & 3) * 8))) & 0xffu;
                const unsigned int q = half ? (byte >> 4) : (byte & 0x0fu);
                const float p = dl * (float)sh_kv[q];
                if ((j & 3) == 0) a0 += p * xv[j];
                else if ((j & 3) == 1) a1 += p * xv[j];
                else if ((j & 3) == 2) a2 += p * xv[j];
                else a3 += p * xv[j];
            }
            cur = nxt;
        }
    }
    return mf_reduce(mf_fold4(a0, a1, a2, a3));
}

// ---------------------------------------------------------------------------
// IQ4_NL: d(2B) + qs[16] = 18 B / 32 要素。2 レーン / ブロック (16 要素ずつ)。
// ---------------------------------------------------------------------------
struct MfIq4nl {
    float d;
    unsigned char q[16];
};

__device__ __forceinline__ MfIq4nl mf_prep_iq4nl(const unsigned char* blk)
{
    MfIq4nl r;
    r.d = mf_f16(blk);
#pragma unroll
    for (int i = 0; i < 16; ++i) r.q[i] = blk[2 + i];
    return r;
}

__device__ __forceinline__ float mf_dot_iq4nl(const unsigned char* __restrict__ rowp,
                                              const float* __restrict__ x,
                                              int lane, int nb, const signed char* sh_kv)
{
    const int half = lane & 1;
    const int blk0 = lane >> 1;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (blk0 < nb) {
        MfIq4nl cur = mf_prep_iq4nl(rowp + (size_t)blk0 * 18u);
        for (int b = blk0; b < nb; b += 16) {
            MfIq4nl nxt;
            if (b + 16 < nb) {
                nxt = mf_prep_iq4nl(rowp + (size_t)(b + 16) * 18u);
            }
            float xv[16];
            mf_load16(x + (size_t)b * 32u + (size_t)half * 16u, xv);
            const float d = cur.d;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const unsigned int q = half ? ((unsigned int)cur.q[j] >> 4)
                                            : ((unsigned int)cur.q[j] & 0x0fu);
                const float p = d * (float)sh_kv[q];
                if ((j & 3) == 0) a0 += p * xv[j];
                else if ((j & 3) == 1) a1 += p * xv[j];
                else if ((j & 3) == 2) a2 += p * xv[j];
                else a3 += p * xv[j];
            }
            cur = nxt;
        }
    }
    return mf_reduce(mf_fold4(a0, a1, a2, a3));
}

// ---------------------------------------------------------------------------
// Q2_0: d(2B) + qs[16] = 18 B / 64 要素 (2 bit、値は (q-1)*d)。4 レーン / ブロック。
// ---------------------------------------------------------------------------
struct MfQ20 {
    float d;
    unsigned char q[4];
};

__device__ __forceinline__ MfQ20 mf_prep_q20(const unsigned char* blk, int quarter)
{
    MfQ20 r;
    r.d = mf_f16(blk);
    const unsigned char* qb = blk + 2 + quarter * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.q[i] = qb[i];
    return r;
}

__device__ __forceinline__ float mf_dot_q20(const unsigned char* __restrict__ rowp,
                                            const float* __restrict__ x,
                                            int lane, int nb)
{
    const int quarter = lane & 3;
    const int blk0 = lane >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (blk0 < nb) {
        MfQ20 cur = mf_prep_q20(rowp + (size_t)blk0 * 18u, quarter);
        for (int b = blk0; b < nb; b += 8) {
            MfQ20 nxt;
            if (b + 8 < nb) {
                nxt = mf_prep_q20(rowp + (size_t)(b + 8) * 18u, quarter);
            }
            float xv[16];
            mf_load16(x + (size_t)b * 64u + (size_t)quarter * 16u, xv);
            const float d = cur.d;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const unsigned int q =
                    ((unsigned int)cur.q[j >> 2] >> ((j & 3) * 2)) & 3u;
                const float p = (float)((int)q - 1) * d;
                if ((j & 3) == 0) a0 += p * xv[j];
                else if ((j & 3) == 1) a1 += p * xv[j];
                else if ((j & 3) == 2) a2 += p * xv[j];
                else a3 += p * xv[j];
            }
            cur = nxt;
        }
    }
    return mf_reduce(mf_fold4(a0, a1, a2, a3));
}

// ---------------------------------------------------------------------------
// gate + up + silu の融合本体。
//
//   grid = (ceil(n_out / MF_ROWS), nseg)、block = MF_WARPS * 32
//   warp 0..3 = gate の行 (blockIdx.x*MF_ROWS + warp)
//   warp 4..7 = up の同じ行
//   warp 0..3 の lane 0 が gate の行和を shared へ書き、__syncthreads のあと
//   warp 4..7 の lane 0 が `silu(gate) * up` を act[seg[3] + row] へ書く。
//
// どの warp も「1 行 = 1 warp」のまま (warp 数を減らさない。P476 の反省) で、
// 1 warp が持つ未完了ロードも ld2 と同一。
//
// 型ごとに 1 本ずつ書く (マクロで畳むと kernel_invariants の
// `.cu` と `.ptx` の突き合わせが entry を抽出できない)。
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_moe_fuse_gu_iq2s(
    const unsigned char* const* __restrict__ wg,
    const unsigned char* const* __restrict__ wu,
    const float* __restrict__ xbase,
    float* __restrict__ actbase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ unsigned short sh[1024];
    __shared__ float sh_g[MF_ROWS];
    for (int i = (int)threadIdx.x; i < 1024; i += (int)blockDim.x) {
        sh[i] = dno_iq2s_grid2[i];
    }
    __syncthreads();
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool is_up = warp >= (MF_WARPS / 2);
    const int rl = warp & ((MF_WARPS / 2) - 1);
    const int row = (int)blockIdx.x * MF_ROWS + rl;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    float acc = 0.0f;
    if (valid) {
        const unsigned char* rowp =
            (is_up ? wu[si] : wg[si]) + (size_t)row * (size_t)row_bytes;
        acc = mf_dot_iq2s(rowp, x, lane, n_in >> 8, sh);
    }
    if (lane == 0 && valid && !is_up) sh_g[rl] = acc;
    __syncthreads();
    if (lane == 0 && valid && is_up) {
        const float g = sh_g[rl];
        const float s = g / (1.0f + expf(-g));
        actbase[(size_t)sg[3] + (size_t)row] = s * acc;
    }
}

extern "C" __global__ void dno_moe_fuse_gu_iq3xxs(
    const unsigned char* const* __restrict__ wg,
    const unsigned char* const* __restrict__ wu,
    const float* __restrict__ xbase,
    float* __restrict__ actbase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ unsigned int sh_grid[256];
    __shared__ unsigned char sh_sign[128];
    __shared__ float sh_g[MF_ROWS];
    for (int i = (int)threadIdx.x; i < 256; i += (int)blockDim.x) {
        sh_grid[i] = dno_iq3xxs_grid[i];
    }
    for (int i = (int)threadIdx.x; i < 128; i += (int)blockDim.x) {
        sh_sign[i] = dno_ksigns_iq2xs[i];
    }
    __syncthreads();
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool is_up = warp >= (MF_WARPS / 2);
    const int rl = warp & ((MF_WARPS / 2) - 1);
    const int row = (int)blockIdx.x * MF_ROWS + rl;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    float acc = 0.0f;
    if (valid) {
        const unsigned char* rowp =
            (is_up ? wu[si] : wg[si]) + (size_t)row * (size_t)row_bytes;
        acc = mf_dot_iq3xxs(rowp, x, lane, n_in >> 8, sh_grid, sh_sign);
    }
    if (lane == 0 && valid && !is_up) sh_g[rl] = acc;
    __syncthreads();
    if (lane == 0 && valid && is_up) {
        const float g = sh_g[rl];
        const float s = g / (1.0f + expf(-g));
        actbase[(size_t)sg[3] + (size_t)row] = s * acc;
    }
}

extern "C" __global__ void dno_moe_fuse_gu_iq3s(
    const unsigned char* const* __restrict__ wg,
    const unsigned char* const* __restrict__ wu,
    const float* __restrict__ xbase,
    float* __restrict__ actbase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ unsigned int sh[512];
    __shared__ float sh_g[MF_ROWS];
    for (int i = (int)threadIdx.x; i < 512; i += (int)blockDim.x) {
        sh[i] = dno_iq3s_grid32[i];
    }
    __syncthreads();
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool is_up = warp >= (MF_WARPS / 2);
    const int rl = warp & ((MF_WARPS / 2) - 1);
    const int row = (int)blockIdx.x * MF_ROWS + rl;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    float acc = 0.0f;
    if (valid) {
        const unsigned char* rowp =
            (is_up ? wu[si] : wg[si]) + (size_t)row * (size_t)row_bytes;
        acc = mf_dot_iq3s(rowp, x, lane, n_in >> 8, sh);
    }
    if (lane == 0 && valid && !is_up) sh_g[rl] = acc;
    __syncthreads();
    if (lane == 0 && valid && is_up) {
        const float g = sh_g[rl];
        const float s = g / (1.0f + expf(-g));
        actbase[(size_t)sg[3] + (size_t)row] = s * acc;
    }
}

extern "C" __global__ void dno_moe_fuse_gu_iq4xs(
    const unsigned char* const* __restrict__ wg,
    const unsigned char* const* __restrict__ wu,
    const float* __restrict__ xbase,
    float* __restrict__ actbase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ signed char sh_kv[16];
    __shared__ float sh_g[MF_ROWS];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool is_up = warp >= (MF_WARPS / 2);
    const int rl = warp & ((MF_WARPS / 2) - 1);
    const int row = (int)blockIdx.x * MF_ROWS + rl;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    float acc = 0.0f;
    if (valid) {
        const unsigned char* rowp =
            (is_up ? wu[si] : wg[si]) + (size_t)row * (size_t)row_bytes;
        acc = mf_dot_iq4xs(rowp, x, lane, n_in >> 8, sh_kv);
    }
    if (lane == 0 && valid && !is_up) sh_g[rl] = acc;
    __syncthreads();
    if (lane == 0 && valid && is_up) {
        const float g = sh_g[rl];
        const float s = g / (1.0f + expf(-g));
        actbase[(size_t)sg[3] + (size_t)row] = s * acc;
    }
}

extern "C" __global__ void dno_moe_fuse_gu_iq4nl(
    const unsigned char* const* __restrict__ wg,
    const unsigned char* const* __restrict__ wu,
    const float* __restrict__ xbase,
    float* __restrict__ actbase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ signed char sh_kv[16];
    __shared__ float sh_g[MF_ROWS];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool is_up = warp >= (MF_WARPS / 2);
    const int rl = warp & ((MF_WARPS / 2) - 1);
    const int row = (int)blockIdx.x * MF_ROWS + rl;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    float acc = 0.0f;
    if (valid) {
        const unsigned char* rowp =
            (is_up ? wu[si] : wg[si]) + (size_t)row * (size_t)row_bytes;
        acc = mf_dot_iq4nl(rowp, x, lane, n_in >> 5, sh_kv);
    }
    if (lane == 0 && valid && !is_up) sh_g[rl] = acc;
    __syncthreads();
    if (lane == 0 && valid && is_up) {
        const float g = sh_g[rl];
        const float s = g / (1.0f + expf(-g));
        actbase[(size_t)sg[3] + (size_t)row] = s * acc;
    }
}

extern "C" __global__ void dno_moe_fuse_gu_q2_0(
    const unsigned char* const* __restrict__ wg,
    const unsigned char* const* __restrict__ wu,
    const float* __restrict__ xbase,
    float* __restrict__ actbase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ float sh_g[MF_ROWS];
    __syncthreads();
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool is_up = warp >= (MF_WARPS / 2);
    const int rl = warp & ((MF_WARPS / 2) - 1);
    const int row = (int)blockIdx.x * MF_ROWS + rl;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    float acc = 0.0f;
    if (valid) {
        const unsigned char* rowp =
            (is_up ? wu[si] : wg[si]) + (size_t)row * (size_t)row_bytes;
        acc = mf_dot_q20(rowp, x, lane, n_in >> 6);
    }
    if (lane == 0 && valid && !is_up) sh_g[rl] = acc;
    __syncthreads();
    if (lane == 0 && valid && is_up) {
        const float g = sh_g[rl];
        const float s = g / (1.0f + expf(-g));
        actbase[(size_t)sg[3] + (size_t)row] = s * acc;
    }
}

// ---------------------------------------------------------------------------
// down + 重み付き和の融合本体 (split-K の last-block 縮約)。
//
//   grid = (ceil(n_out / MF_ROWS), nseg)、block = MF_ROWS * 32
//   1) 各 block が自分の segment の MF_ROWS 行を計算し h[seg[3] + row] へ書く。
//   2) 全スレッドが __threadfence してから、block の threadIdx.x == 0 が
//      atomicAdd(cnt[blockIdx.x], 1)。戻り値が `base + nseg - 1` の block が
//      「その行範囲を最後に書き終えた block」= 縮約を担当する。
//   3) 縮約は warp の lane 0 が行 (blockIdx.x*MF_ROWS + warp) を t 昇順の
//      1 アキュムレータで足す (dno_dec_exp_sum と同じ演算列)。
//
// cnt は**層をまたいで単調増加**する (ホストが base を積む)。0 に戻さないので
// 余分な memset の起動も要らない。決定的 (足す順は t の昇順で固定)。
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_moe_fuse_dc_iq2s(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes,
    const float* __restrict__ w,
    float* __restrict__ hbuf,
    unsigned long long* __restrict__ cnt,
    unsigned long long base)
{
    __shared__ unsigned short sh[1024];
    for (int i = (int)threadIdx.x; i < 1024; i += (int)blockDim.x) {
        sh[i] = dno_iq2s_grid2[i];
    }
    __syncthreads();
    __shared__ int sh_last;
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = (int)blockIdx.x * MF_ROWS + warp;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    if (valid) {
        const unsigned char* rowp = wptrs[si] + (size_t)row * (size_t)row_bytes;
        const float acc = mf_dot_iq2s(rowp, x, lane, n_in >> 8, sh);
        if (lane == 0) hbuf[(size_t)sg[3] + (size_t)row] = acc;
    }
    if (lane == 0) __threadfence();
    __syncthreads();
    if (t == 0) {
        const unsigned long long old = atomicAdd(&cnt[blockIdx.x], 1ULL);
        sh_last = (old == base + (unsigned long long)nseg - 1ULL) ? 1 : 0;
    }
    __syncthreads();
    if (sh_last == 0) return;
    if (lane != 0) return;
    if (row >= n_out) return;
    float acc = 0.0f;
    for (int s = 0; s < nseg; ++s) {
        const unsigned int* g = mf_seg(seg, s);
        const float hv = hbuf[(size_t)g[3] + (size_t)row];
        acc = __fadd_rn(acc, __fmul_rn(w[s], hv));
    }
    obase[row] = acc;
}

extern "C" __global__ void dno_moe_fuse_dc_iq3xxs(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes,
    const float* __restrict__ w,
    float* __restrict__ hbuf,
    unsigned long long* __restrict__ cnt,
    unsigned long long base)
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
    __shared__ int sh_last;
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = (int)blockIdx.x * MF_ROWS + warp;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    if (valid) {
        const unsigned char* rowp = wptrs[si] + (size_t)row * (size_t)row_bytes;
        const float acc = mf_dot_iq3xxs(rowp, x, lane, n_in >> 8, sh_grid, sh_sign);
        if (lane == 0) hbuf[(size_t)sg[3] + (size_t)row] = acc;
    }
    if (lane == 0) __threadfence();
    __syncthreads();
    if (t == 0) {
        const unsigned long long old = atomicAdd(&cnt[blockIdx.x], 1ULL);
        sh_last = (old == base + (unsigned long long)nseg - 1ULL) ? 1 : 0;
    }
    __syncthreads();
    if (sh_last == 0) return;
    if (lane != 0) return;
    if (row >= n_out) return;
    float acc = 0.0f;
    for (int s = 0; s < nseg; ++s) {
        const unsigned int* g = mf_seg(seg, s);
        const float hv = hbuf[(size_t)g[3] + (size_t)row];
        acc = __fadd_rn(acc, __fmul_rn(w[s], hv));
    }
    obase[row] = acc;
}

extern "C" __global__ void dno_moe_fuse_dc_iq3s(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes,
    const float* __restrict__ w,
    float* __restrict__ hbuf,
    unsigned long long* __restrict__ cnt,
    unsigned long long base)
{
    __shared__ unsigned int sh[512];
    for (int i = (int)threadIdx.x; i < 512; i += (int)blockDim.x) {
        sh[i] = dno_iq3s_grid32[i];
    }
    __syncthreads();
    __shared__ int sh_last;
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = (int)blockIdx.x * MF_ROWS + warp;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    if (valid) {
        const unsigned char* rowp = wptrs[si] + (size_t)row * (size_t)row_bytes;
        const float acc = mf_dot_iq3s(rowp, x, lane, n_in >> 8, sh);
        if (lane == 0) hbuf[(size_t)sg[3] + (size_t)row] = acc;
    }
    if (lane == 0) __threadfence();
    __syncthreads();
    if (t == 0) {
        const unsigned long long old = atomicAdd(&cnt[blockIdx.x], 1ULL);
        sh_last = (old == base + (unsigned long long)nseg - 1ULL) ? 1 : 0;
    }
    __syncthreads();
    if (sh_last == 0) return;
    if (lane != 0) return;
    if (row >= n_out) return;
    float acc = 0.0f;
    for (int s = 0; s < nseg; ++s) {
        const unsigned int* g = mf_seg(seg, s);
        const float hv = hbuf[(size_t)g[3] + (size_t)row];
        acc = __fadd_rn(acc, __fmul_rn(w[s], hv));
    }
    obase[row] = acc;
}

extern "C" __global__ void dno_moe_fuse_dc_iq4xs(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes,
    const float* __restrict__ w,
    float* __restrict__ hbuf,
    unsigned long long* __restrict__ cnt,
    unsigned long long base)
{
    __shared__ signed char sh_kv[16];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();
    __shared__ int sh_last;
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = (int)blockIdx.x * MF_ROWS + warp;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    if (valid) {
        const unsigned char* rowp = wptrs[si] + (size_t)row * (size_t)row_bytes;
        const float acc = mf_dot_iq4xs(rowp, x, lane, n_in >> 8, sh_kv);
        if (lane == 0) hbuf[(size_t)sg[3] + (size_t)row] = acc;
    }
    if (lane == 0) __threadfence();
    __syncthreads();
    if (t == 0) {
        const unsigned long long old = atomicAdd(&cnt[blockIdx.x], 1ULL);
        sh_last = (old == base + (unsigned long long)nseg - 1ULL) ? 1 : 0;
    }
    __syncthreads();
    if (sh_last == 0) return;
    if (lane != 0) return;
    if (row >= n_out) return;
    float acc = 0.0f;
    for (int s = 0; s < nseg; ++s) {
        const unsigned int* g = mf_seg(seg, s);
        const float hv = hbuf[(size_t)g[3] + (size_t)row];
        acc = __fadd_rn(acc, __fmul_rn(w[s], hv));
    }
    obase[row] = acc;
}

extern "C" __global__ void dno_moe_fuse_dc_iq4nl(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes,
    const float* __restrict__ w,
    float* __restrict__ hbuf,
    unsigned long long* __restrict__ cnt,
    unsigned long long base)
{
    __shared__ signed char sh_kv[16];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();
    __shared__ int sh_last;
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = (int)blockIdx.x * MF_ROWS + warp;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    if (valid) {
        const unsigned char* rowp = wptrs[si] + (size_t)row * (size_t)row_bytes;
        const float acc = mf_dot_iq4nl(rowp, x, lane, n_in >> 5, sh_kv);
        if (lane == 0) hbuf[(size_t)sg[3] + (size_t)row] = acc;
    }
    if (lane == 0) __threadfence();
    __syncthreads();
    if (t == 0) {
        const unsigned long long old = atomicAdd(&cnt[blockIdx.x], 1ULL);
        sh_last = (old == base + (unsigned long long)nseg - 1ULL) ? 1 : 0;
    }
    __syncthreads();
    if (sh_last == 0) return;
    if (lane != 0) return;
    if (row >= n_out) return;
    float acc = 0.0f;
    for (int s = 0; s < nseg; ++s) {
        const unsigned int* g = mf_seg(seg, s);
        const float hv = hbuf[(size_t)g[3] + (size_t)row];
        acc = __fadd_rn(acc, __fmul_rn(w[s], hv));
    }
    obase[row] = acc;
}

extern "C" __global__ void dno_moe_fuse_dc_q2_0(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes,
    const float* __restrict__ w,
    float* __restrict__ hbuf,
    unsigned long long* __restrict__ cnt,
    unsigned long long base)
{
    __syncthreads();
    __shared__ int sh_last;
    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = mf_seg(seg, si);
    if ((int)sg[1] != 1) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = (int)blockIdx.x * MF_ROWS + warp;
    const bool valid = row < n_out;
    const float* x = xbase + (size_t)sg[2];
    if (valid) {
        const unsigned char* rowp = wptrs[si] + (size_t)row * (size_t)row_bytes;
        const float acc = mf_dot_q20(rowp, x, lane, n_in >> 6);
        if (lane == 0) hbuf[(size_t)sg[3] + (size_t)row] = acc;
    }
    if (lane == 0) __threadfence();
    __syncthreads();
    if (t == 0) {
        const unsigned long long old = atomicAdd(&cnt[blockIdx.x], 1ULL);
        sh_last = (old == base + (unsigned long long)nseg - 1ULL) ? 1 : 0;
    }
    __syncthreads();
    if (sh_last == 0) return;
    if (lane != 0) return;
    if (row >= n_out) return;
    float acc = 0.0f;
    for (int s = 0; s < nseg; ++s) {
        const unsigned int* g = mf_seg(seg, s);
        const float hv = hbuf[(size_t)g[3] + (size_t)row];
        acc = __fadd_rn(acc, __fmul_rn(w[s], hv));
    }
    obase[row] = acc;
}
