// denno CUDA 層一括 expert GEMV (ld2, task 3645) — IQ 系の decode 用。
//
// PTX の生成 (nvcc の無いコンテナでは実行できない。GPU ラボ / denno-gpu の担当):
//
//   bash build_ptx.sh exp_iq_ld2
//
// 生成物は `kernels_exp_iq_ld2.ptx`。表は `kernels_exp_iq_tables.h`。
// ゲートは `DENNO_DEC_EXP_IQ_LD2` (**既定 off**)。off のときは v2 / v3 のまま。
//
// # 何を変えるか (task 3645。ncu t3615a の読み)
//
// `dno_exp_gemv_iq3xxs` は 0.63 wave / achieved occupancy 61% / DRAM 19.6% /
// compute 30.6% で、**stall の 66.3% が L1TEX の scoreboard 待ち**だった。
// 同時に「global load のセクタ効率が悪い (32 B 中 14.3 B)」「過剰セクタが
// 全体の 49%」と出ていた。原因は v2 の読み方:
//
//   - 1 ブロック = 98 B を、レーンごとに **8 本のバイトロード**で読む
//     (d 2 + aux 4 + qs 2)。98 B を使うのに 1 warp あたり 40-50 セクタを
//     要求していた (理想は 4)。しかも 1 回 1 本ずつしか出ない。
//   - x (活性化) の 2 本の float4 ロードがループの中で **使う直前に** 出る
//     (v2 が先読みするのは次のブロックの「ヘッダ」だけ)。ここが毎反復の
//     依存鎖になり、L1 のレイテンシ (約 30 cycle) がそのまま出る。
//
// この版は 2 つだけ変える:
//
//   1. **ブロックを 1 warp で協調読みする。** ブロック先頭を 4 B に切り下げ、
//      レーン t が 4*t バイト目の u32 を 1 本読む (nw = ceil((bytes+off0)/4) 語、
//      nw 以上のレーンは 0)。1 warp あたり **1 要求 / 4-5 セクタ**になり、
//      バイトの取り出しは `__shfl_sync` + `__funnelshift_r` で行う。
//      ブロック先頭は 4 B 境界に揃っていない (98 B ブロックが続くので
//      off0 は 0/2 を交互に取る) が、off0 は warp で一様なので問題ない。
//   2. **x を 1 ブロック先まで読んでレジスタに置く。** ヘッダの先読みと
//      同じ位置で次の x を出し、計算は今のブロックの x で行う。これで
//      ループ内に「出してすぐ使う」ロードが無くなる。
//
// 格子 (shared の表) / 起動形 / セグメント表 / 積の順 / アキュムレータ 4 本 /
// warp の木は v2 と同一。値も同じ (同じバイトを同じ順に積む) なので
// **出力は v2 とビット一致**する (性能だけのゲート)。
//
// 1 レーン = 1 ブロックの型 (IQ4_NL / Q2_0) は warp 内で 16/8 個の別ブロックを
// 見るので協調読みが効かない。IQ4_XS は 1 ブロック 136 B で 32 レーン 1 巡に
// 収まらない。この 3 本は v2 のまま写してある (名前だけ揃える)。
//
// ブロックレイアウトは ggml 仕様 (llama.cpp, MIT) に従う。ライセンス台帳は
// `docs/history/80_licenses.md`。

#include "kernels_exp_iq_tables.h"
#include <cuda_fp16.h>

#define E5_ROWS 4

// f16 -> f32 (kernels_exp_iq_v2.cu と同一の式。モジュールが別なので写しを持つ)
__device__ __forceinline__ float e5_f16_u(unsigned int h)
{
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ float e5_f16(const unsigned char* b)
{
    return e5_f16_u((unsigned int)b[0] | ((unsigned int)b[1] << 8));
}

// 8 本の f32 を float4 x 2 本で読む (x の先頭は 32 B 境界。呼び出し側が保証)。
__device__ __forceinline__ void e5_load8(const float* __restrict__ p, float* v)
{
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// 16 本の f32 を float4 x 4 本で読む。
__device__ __forceinline__ void e5_load16(const float* __restrict__ p, float* v)
{
    e5_load8(p, v);
    e5_load8(p + 8, v + 8);
}

// 4 本のアキュムレータを (0+1)+(2+3) で畳む。
__device__ __forceinline__ float e5_fold4(float a0, float a1, float a2, float a3)
{
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

__device__ __forceinline__ float e5_sgn(unsigned int mask, int j)
{
    return (mask & (1u << j)) ? -1.0f : 1.0f;
}

struct E5Seg {
    const unsigned char* w;
    const float* x;
    float* out;
};

__device__ __forceinline__ int e5_row_of(int* lane)
{
    const int t = threadIdx.x;
    *lane = t & 31;
    return blockIdx.x * E5_ROWS + (t >> 5);
}

// warp 内の合計 (v1 / v2 と同じ 16,8,4,2,1 の木)。
__device__ __forceinline__ float e5_reduce(float acc)
{
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    return acc;
}

__device__ __forceinline__ bool e5_prologue(const unsigned char* const* wptrs,
                                            const float* xbase, float* obase,
                                            const unsigned int* seg, int nseg,
                                            E5Seg* s, int* lane, int* row)
{
    const int si = (int)blockIdx.y;
    if (si >= nseg) return false;
    const unsigned int* sg = seg + (size_t)si * 4u;
    if ((int)sg[1] != 1) return false;
    s->w = wptrs[si];
    s->x = xbase + (size_t)sg[2];
    s->out = obase + (size_t)sg[3];
    *row = e5_row_of(lane);
    return true;
}

// ---------------------------------------------------------------------------
// task 3645: ブロック 1 個を warp 全体で 1 語 / レーンずつ読む。
//
//   `blk` の先頭を 4 B に切り下げた所から、レーン t が 4*t バイト目の u32 を
//   読む。必要な語数 nw = ceil((bytes + off0) / 4) (off0 = blk & 3)。
//   nw 以上のレーンは 0 を返す — 取り出しで「1 語先」が nw になったとき、
//   その語を 0 として扱えるようにするため (ブロックの外を読まない)。
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned int e5_load_word(const unsigned char* blk,
                                                     int nw, int lane)
{
    if (lane >= nw) return 0u;
    const unsigned int* p = reinterpret_cast<const unsigned int*>(
        reinterpret_cast<unsigned long long>(blk) & ~3ull);
    return __ldg(p + lane);
}

// アライン済み先頭から `off` バイト目の u32 (off は 4 B を跨いでよい)。
// `off` は warp で一様でなくてよい (shfl の src レーンはレーンごとに決まる)。
__device__ __forceinline__ unsigned int e5_at32(unsigned int my, int off)
{
    const int w = off >> 2;
    const unsigned int lo = __shfl_sync(0xffffffffu, my, w);
    const unsigned int hi = __shfl_sync(0xffffffffu, my, (w + 1) & 31);
    return __funnelshift_r(lo, hi, (unsigned int)((off & 3) * 8));
}

// アライン済み先頭から `off` バイト目の 1 バイト (4 B は跨がない)。
__device__ __forceinline__ unsigned int e5_at8(unsigned int my, int off)
{
    const unsigned int lo = __shfl_sync(0xffffffffu, my, off >> 2);
    return (lo >> (8 * (off & 3))) & 0xffu;
}

// ブロック先頭の 4 B アラインメントと語数 (warp で一様)。
__device__ __forceinline__ int e5_off0(const unsigned char* blk)
{
    return (int)(reinterpret_cast<unsigned long long>(blk) & 3ull);
}

__device__ __forceinline__ int e5_nw(int bytes, int off0)
{
    return (bytes + off0 + 3) >> 2;
}

// ---------------------------------------------------------------------------
// IQ2_S: d(2B) + qs[32] + signs[32] + qh[8] + scales[8] = 82 B / 256 要素
//   レーン l = 8 要素。表は 1024 本 (10 bit) を shared に写す。
// ---------------------------------------------------------------------------
struct E5Iq2s {
    float db;
    unsigned long long grid;
    unsigned int sg;
};

__device__ __forceinline__ E5Iq2s e5_prep_iq2s(unsigned int my, int off0,
                                               const unsigned long long* tbl,
                                               int lane, int ib32, int l4)
{
    E5Iq2s r;
    const float d = e5_f16_u(e5_at32(my, off0) & 0xffffu);
    const unsigned int qh = e5_at8(my, off0 + 66 + ib32);
    const unsigned int idx = e5_at8(my, off0 + 2 + lane)
                             | ((qh << (8 - 2 * l4)) & 0x300u);
    const unsigned int sc = e5_at8(my, off0 + 74 + ib32);
    const unsigned int nib = (l4 & 2) ? (sc >> 4) : (sc & 0x0fu);
    r.db = d * (0.5f + (float)nib) * 0.25f;
    r.grid = tbl[idx];
    r.sg = e5_at8(my, off0 + 34 + lane);
    return r;
}

extern "C" __global__ void dno_exp_gemv_iq2s(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ unsigned long long sh[1024];
    for (int i = (int)threadIdx.x; i < 1024; i += (int)blockDim.x) {
        sh[i] = dno_iq2s_grid[i];
    }
    __syncthreads();

    E5Seg s;
    int lane, row;
    if (!e5_prologue(wptrs, xbase, obase, seg, nseg, &s, &lane, &row)) return;
    if (row >= n_out) return;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int ib32 = lane >> 2;
    const int l4 = lane & 3;
    const int nb = n_in >> 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        {
            const int o0 = e5_off0(rowp);
            const unsigned int my = e5_load_word(rowp, e5_nw(82, o0), lane);
            E5Iq2s cur = e5_prep_iq2s(my, o0, sh, lane, ib32, l4);
            float xa[8];
            e5_load8(s.x + (size_t)lane * 8u, xa);
            for (int b = 0; b < nb; ++b) {
                E5Iq2s nxt;
                float xb[8];
                if (b + 1 < nb) {
                    const unsigned char* bn = rowp + (size_t)(b + 1) * 82u;
                    const int o1 = e5_off0(bn);
                    const unsigned int myn = e5_load_word(bn, e5_nw(82, o1), lane);
                    nxt = e5_prep_iq2s(myn, o1, sh, lane, ib32, l4);
                    e5_load8(s.x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);
                }
                const float db = cur.db;
                const unsigned long long gr = cur.grid;
                const unsigned int sg = cur.sg;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float gv = (float)((gr >> (8 * j)) & 0xffull);
                    const float p = (db * gv) * e5_sgn(sg, j);
                    if ((j & 3) == 0) a0 += p * xa[j];
                    else if ((j & 3) == 1) a1 += p * xa[j];
                    else if ((j & 3) == 2) a2 += p * xa[j];
                    else a3 += p * xa[j];
                }
                cur = nxt;
#pragma unroll
                for (int j = 0; j < 8; ++j) xa[j] = xb[j];
            }
        }
    }
    float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));
    if (lane == 0) s.out[row] = acc;
}

// ---------------------------------------------------------------------------
// IQ3_XXS: d(2B) + qs[64] + ss[32] = 98 B / 256 要素 (ss の上位 4 bit がスケール、
//   7 bit x 4 が符号)。レーン l = 8 要素。グリッド 256 本 + ksigns を shared へ。
// ---------------------------------------------------------------------------
struct E5Iq3xxs {
    float db;
    unsigned int g1;
    unsigned int g2;
    unsigned int signs;
};

__device__ __forceinline__ E5Iq3xxs e5_prep_iq3xxs(unsigned int my, int off0,
                                                   const unsigned int* grid,
                                                   const unsigned char* ksigns,
                                                   int ib32, int l4)
{
    E5Iq3xxs r;
    const float d = e5_f16_u(e5_at32(my, off0) & 0xffffu);
    const unsigned int aux = e5_at32(my, off0 + 66 + ib32 * 4);
    r.db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    r.signs = (unsigned int)ksigns[(aux >> (7 * l4)) & 127u];
    const unsigned int q = e5_at32(my, off0 + 2 + ib32 * 8 + 2 * l4);
    r.g1 = grid[q & 0xffu];
    r.g2 = grid[(q >> 8) & 0xffu];
    return r;
}

extern "C" __global__ void dno_exp_gemv_iq3xxs(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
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

    E5Seg s;
    int lane, row;
    if (!e5_prologue(wptrs, xbase, obase, seg, nseg, &s, &lane, &row)) return;
    if (row >= n_out) return;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int ib32 = lane >> 2;
    const int l4 = lane & 3;
    const int nb = n_in >> 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        const int o0 = e5_off0(rowp);
        const unsigned int my = e5_load_word(rowp, e5_nw(98, o0), lane);
        E5Iq3xxs cur = e5_prep_iq3xxs(my, o0, sh_grid, sh_sign, ib32, l4);
        float xa[8];
        e5_load8(s.x + (size_t)lane * 8u, xa);
        for (int b = 0; b < nb; ++b) {
            E5Iq3xxs nxt;
            float xb[8];
            if (b + 1 < nb) {
                const unsigned char* bn = rowp + (size_t)(b + 1) * 98u;
                const int o1 = e5_off0(bn);
                const unsigned int myn = e5_load_word(bn, e5_nw(98, o1), lane);
                nxt = e5_prep_iq3xxs(myn, o1, sh_grid, sh_sign, ib32, l4);
                e5_load8(s.x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);
            }
            const float db = cur.db;
            const unsigned int sg = cur.signs;
            const unsigned int g1 = cur.g1;
            const unsigned int g2 = cur.g2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g1 >> (8 * j)) & 0xffu);
                const float p = (db * gv) * e5_sgn(sg, j);
                if ((j & 1) == 0) a0 += p * xa[j];
                else a1 += p * xa[j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g2 >> (8 * j)) & 0xffu);
                const float p = (db * gv) * e5_sgn(sg, j + 4);
                if ((j & 1) == 0) a2 += p * xa[4 + j];
                else a3 += p * xa[4 + j];
            }
            cur = nxt;
#pragma unroll
            for (int j = 0; j < 8; ++j) xa[j] = xb[j];
        }
    }
    float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));
    if (lane == 0) s.out[row] = acc;
}

// ---------------------------------------------------------------------------
// IQ3_S: d(2B) + qs[64] + qh[8] + signs[32] + scales[4] = 110 B / 256 要素
//   レーン l = 8 要素 (32 要素グループ g = l/4 の 1/4)。グリッド 512 本を shared へ。
// ---------------------------------------------------------------------------
struct E5Iq3s {
    float db;
    unsigned long long g1;
    unsigned long long g2;
    unsigned int signs;
};

__device__ __forceinline__ E5Iq3s e5_prep_iq3s(unsigned int my, int off0,
                                               const unsigned long long* tbl,
                                               int g, int l4)
{
    E5Iq3s r;
    const float d = e5_f16_u(e5_at32(my, off0) & 0xffffu);
    const unsigned int sc = e5_at8(my, off0 + 106 + (g >> 1));
    const unsigned int nib = (g & 1) ? (sc >> 4) : (sc & 0x0fu);
    r.db = d * (1.0f + 2.0f * (float)nib);
    const unsigned int qh = e5_at8(my, off0 + 66 + g);
    const unsigned int q = e5_at32(my, off0 + 2 + g * 8 + 2 * l4);
    const unsigned int idx1 = (q & 0xffu) | ((qh << (8 - 2 * l4)) & 256u);
    const unsigned int idx2 = ((q >> 8) & 0xffu) | ((qh << (7 - 2 * l4)) & 256u);
    r.signs = e5_at8(my, off0 + 74 + g * 4 + l4);
    r.g1 = tbl[idx1];
    r.g2 = tbl[idx2];
    return r;
}

extern "C" __global__ void dno_exp_gemv_iq3s(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ unsigned long long sh[512];
    for (int i = (int)threadIdx.x; i < 512; i += (int)blockDim.x) {
        sh[i] = dno_iq3s_grid[i];
    }
    __syncthreads();

    E5Seg s;
    int lane, row;
    if (!e5_prologue(wptrs, xbase, obase, seg, nseg, &s, &lane, &row)) return;
    if (row >= n_out) return;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int g = lane >> 2;
    const int l4 = lane & 3;
    const int nb = n_in >> 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        const int o0 = e5_off0(rowp);
        const unsigned int my = e5_load_word(rowp, e5_nw(110, o0), lane);
        E5Iq3s cur = e5_prep_iq3s(my, o0, sh, g, l4);
        float xa[8];
        e5_load8(s.x + (size_t)lane * 8u, xa);
        for (int b = 0; b < nb; ++b) {
            E5Iq3s nxt;
            float xb[8];
            if (b + 1 < nb) {
                const unsigned char* bn = rowp + (size_t)(b + 1) * 110u;
                const int o1 = e5_off0(bn);
                const unsigned int myn = e5_load_word(bn, e5_nw(110, o1), lane);
                nxt = e5_prep_iq3s(myn, o1, sh, g, l4);
                e5_load8(s.x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);
            }
            const float db = cur.db;
            const unsigned int sg = cur.signs;
            const unsigned long long g1 = cur.g1;
            const unsigned long long g2 = cur.g2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g1 >> (8 * j)) & 0xffull);
                const float p = (db * gv) * e5_sgn(sg, j);
                if ((j & 1) == 0) a0 += p * xa[j];
                else a1 += p * xa[j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = (float)((g2 >> (8 * j)) & 0xffull);
                const float p = (db * gv) * e5_sgn(sg, j + 4);
                if ((j & 1) == 0) a2 += p * xa[4 + j];
                else a3 += p * xa[4 + j];
            }
            cur = nxt;
#pragma unroll
            for (int j = 0; j < 8; ++j) xa[j] = xb[j];
        }
    }
    float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));
    if (lane == 0) s.out[row] = acc;
}

// ---------------------------------------------------------------------------
// IQ4_XS: d(2B) + scales_h(u16) + scales_l[4] + qs[128] = 136 B / 256 要素
//   レーン l = 8 要素。qs の 8 バイトは 8 B 境界なので uint32 x 2 で読む。
//   task 3645 では触らない (136 B は 32 レーン 1 巡に収まらない)。v2 と同一。
// ---------------------------------------------------------------------------
struct E5Iq4xs {
    float dl;
    unsigned int q0;
    unsigned int q1;
};

__device__ __forceinline__ E5Iq4xs e5_prep_iq4xs(const unsigned char* blk,
                                                 int g, int h4)
{
    E5Iq4xs r;
    const float d = e5_f16(blk);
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

extern "C" __global__ void dno_exp_gemv_iq4xs(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ signed char sh_kv[16];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();

    E5Seg s;
    int lane, row;
    if (!e5_prologue(wptrs, xbase, obase, seg, nseg, &s, &lane, &row)) return;
    if (row >= n_out) return;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int g = lane >> 2;
    const int h4 = lane & 3;
    const int half = h4 >> 1;
    const int nb = n_in >> 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nb > 0) {
        E5Iq4xs cur = e5_prep_iq4xs(rowp, g, h4);
        for (int b = 0; b < nb; ++b) {
            E5Iq4xs nxt;
            if (b + 1 < nb) {
                nxt = e5_prep_iq4xs(rowp + (size_t)(b + 1) * 136u, g, h4);
            }
            float xv[8];
            e5_load8(s.x + (size_t)b * 256u + (size_t)lane * 8u, xv);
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
    float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));
    if (lane == 0) s.out[row] = acc;
}

// ---------------------------------------------------------------------------
// IQ4_NL: d(2B) + qs[16] = 18 B / 32 要素。2 レーン / ブロック (16 要素ずつ)。
//   レーンは (half, block) = (lane & 1, lane >> 1)、ブロックは 16 個ずつ進む。
//   task 3645 では触らない (1 warp が 16 個の別ブロックを見る)。v2 と同一。
// ---------------------------------------------------------------------------
struct E5Iq4nl {
    float d;
    unsigned char q[16];
};

__device__ __forceinline__ E5Iq4nl e5_prep_iq4nl(const unsigned char* blk)
{
    E5Iq4nl r;
    r.d = e5_f16(blk);
#pragma unroll
    for (int i = 0; i < 16; ++i) r.q[i] = blk[2 + i];
    return r;
}

extern "C" __global__ void dno_exp_gemv_iq4nl(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ signed char sh_kv[16];
    for (int i = (int)threadIdx.x; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }
    __syncthreads();

    E5Seg s;
    int lane, row;
    if (!e5_prologue(wptrs, xbase, obase, seg, nseg, &s, &lane, &row)) return;
    if (row >= n_out) return;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int half = lane & 1;
    const int blk0 = lane >> 1;
    const int nb = n_in >> 5;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (blk0 < nb) {
        E5Iq4nl cur = e5_prep_iq4nl(rowp + (size_t)blk0 * 18u);
        for (int b = blk0; b < nb; b += 16) {
            E5Iq4nl nxt;
            if (b + 16 < nb) {
                nxt = e5_prep_iq4nl(rowp + (size_t)(b + 16) * 18u);
            }
            float xv[16];
            e5_load16(s.x + (size_t)b * 32u + (size_t)half * 16u, xv);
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
    float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));
    if (lane == 0) s.out[row] = acc;
}

// ---------------------------------------------------------------------------
// Q2_0: d(2B) + qs[16] = 18 B / 64 要素 (2 bit、値は (q-1)*d)。
//   4 レーン / ブロック (16 要素ずつ)。task 3645 では触らない。v2 と同一。
// ---------------------------------------------------------------------------
struct E5Q20 {
    float d;
    unsigned char q[4];
};

__device__ __forceinline__ E5Q20 e5_prep_q20(const unsigned char* blk, int quarter)
{
    E5Q20 r;
    r.d = e5_f16(blk);
    const unsigned char* qb = blk + 2 + quarter * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.q[i] = qb[i];
    return r;
}

extern "C" __global__ void dno_exp_gemv_q2_0(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    E5Seg s;
    int lane, row;
    if (!e5_prologue(wptrs, xbase, obase, seg, nseg, &s, &lane, &row)) return;
    if (row >= n_out) return;

    const unsigned char* rowp = s.w + (size_t)row * (size_t)row_bytes;
    const int quarter = lane & 3;
    const int blk0 = lane >> 2;
    const int nb = n_in >> 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (blk0 < nb) {
        E5Q20 cur = e5_prep_q20(rowp + (size_t)blk0 * 18u, quarter);
        for (int b = blk0; b < nb; b += 8) {
            E5Q20 nxt;
            if (b + 8 < nb) {
                nxt = e5_prep_q20(rowp + (size_t)(b + 8) * 18u, quarter);
            }
            float xv[16];
            e5_load16(s.x + (size_t)b * 64u + (size_t)quarter * 16u, xv);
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
    float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));
    if (lane == 0) s.out[row] = acc;
}

// ---------------------------------------------------------------------------
// act = silu(g) * u (要素ごと)。v2 と同一 (名前を揃えるためだけに持つ)。
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_exp_silu_mul(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ act,
    int n)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float v = g[i];
    act[i] = (v / (1.0f + expf(-v))) * u[i];
}
