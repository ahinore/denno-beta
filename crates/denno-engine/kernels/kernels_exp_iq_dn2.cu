// denno CUDA decode expert GEMV の down 側 (IQ4_NL) を 2 行 / warp で回す (task 4080)。
//
// PTX の生成 (nvcc の無いコンテナでは実行できない。GPU ラボ / denno-gpu の担当):
//
//   bash build_ptx.sh exp_iq_dn2
//
// 生成物は `kernels_exp_iq_dn2.ptx`。ゲートは `DENNO_DEC_EXP_DN2` (既定 off)。
//
// # なぜ (P1635 / P2485 / P2510 / P3645 の実測から)
//
// decode の expert 段は 2.9 ms/tok で、内訳は gate+up 19.2 us/層 + down 16.1 us/層
// + 和 4.1 us/層 (t3645f)。down は IQ4_NL (k=640, n_out=2560) で、ncu の実測は
//   DRAM 17.6% / L1/TEX 58.7% (最大のパイプ) / waves 1.67 / 占有 64% (regs 56)
// だった。L1 が最大なのは **x (活性化) の読み直し** が重みの 7 倍あるため
// (1 層 65 MB 対 9.2 MB)。既存カーネルは 2 レーン / 32 要素ブロックなので
// k=640 (20 ブロック) では 1 warp が 16 ブロックを見て 2 周目は 8 レーンしか
// 働かず、**レーン利用率 62.5%**。しかも 1 行 = 1 warp なので x を 1 行ごとに
// 読み直す。
//
// この版は 2 点だけ変える:
//
//   (a) 1 行 = 16 レーンではなく **1 warp = 2 行**。同じレーンが同じ x の 4 要素を
//       2 行に使い回す = x の L1 トラフィックが半分。
//   (b) レーン割り当てを **8 レーン / 32 要素ブロック、1 レーン 4 要素** にする。
//       k=640 は 20 ブロック = 4 ブロック x 5 周で割り切れる (利用率 100%)。
//       x は `float4` 1 本 (16 B)、重みは 1 ブロックあたり d(2B) + qs 2 バイト
//       だけ読む (既存は 2 レーンが 18 B ずつ = 36 B 読んでいた)。
//       レジスタは x 4 + アキュムレータ 8 + 重み 6 程度で、既存の 56 から大きく下がる
//       = 占有が上がる (64% -> 100% の見込み)。
//
// # 数値の契約
//
// 1 行の積和は「同じ要素集合の和」だが **足す順が変わる** (4 要素 x 5 周 -> 8 本の
// アキュムレータ -> warp の 10,8,4,2,1 の木)。決定性は保つ (固定順)。丸め順が
// 変わるので md5 は既存経路と一致しない見込み (text の健全性で判定する)。
//
// ブロックレイアウトは ggml 仕様 (llama.cpp, MIT) に従う。ライセンス台帳は
// `docs/history/80_licenses.md`。

#include "kernels_exp_iq_tables.h"
#include <cuda_fp16.h>

#define DN2_ROWS 8      // 1 ブロック = 8 行 (4 warp x 2 行)
#define DN2_WARPS 4
#define DN2_LANES_PER_BLK 8   // 1 ブロック (32 要素) を 8 レーンで分ける
#define DN2_ELEMS 4           // 1 レーン = 4 要素

struct Dn2Seg {
    const unsigned char* w;
    const float* x;
    float* out;
};

__device__ __forceinline__ float dn2_f16(const unsigned char* b)
{
    // kernels_exp_iq_ld2.cu と同一の式 (NaN/inf だけビット再現のため手書き)
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

// 4 本のアキュムレータを (0+1)+(2+3) で畳む (ld2 と同じ形)。
__device__ __forceinline__ float dn2_fold4(float a0, float a1, float a2, float a3)
{
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

// warp 内の合計 (ld2 と同じ 16,8,4,2,1 の木)。
__device__ __forceinline__ float dn2_reduce(float acc)
{
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    return acc;
}

// 1 ブロック (32 要素) の、このレーンの 4 要素ぶんの重み。
//
// IQ4_NL のブロックは d(2B) + qs[16] で、**qs のバイト i が要素 i (下位ニブル) と
// 要素 i+16 (上位ニブル)** を持つ (ggml の dequantize_row_iq4_nl と同じ。2i / 2i+1
// ではない)。レーン g (0..7) は要素 4g..4g+3 を持つので、
//   g <  4: 要素 4g..4g+3  = バイト 4g..4g+3 の下位ニブル
//   g >= 4: 要素 4g..4g+3  = 要素 16+4(g-4).. = バイト 4(g-4)..4(g-4)+3 の上位ニブル
// になる。どちらも同じ 4 バイト (u32) を読み、ニブルの側だけが違う。
struct Dn2W {
    float d;
    unsigned int q;   // qs の 4 バイト (バイト 2 + 4*(g & 3))
};

__device__ __forceinline__ Dn2W dn2_prep(const unsigned char* blk, int g)
{
    Dn2W r;
    r.d = dn2_f16(blk);
    const unsigned char* q = blk + 2 + 4 * (g & 3);
    r.q = (unsigned int)q[0] | ((unsigned int)q[1] << 8) | ((unsigned int)q[2] << 16)
          | ((unsigned int)q[3] << 24);
    return r;
}

// 4 要素ぶんの積和を 4 本のアキュムレータへ (配列を経由しない = レジスタに載る)。
// `hi` は上位ニブル側かどうか (g >= 4)。
__device__ __forceinline__ void dn2_acc4(const Dn2W& w, const float4& xf, const signed char* kv,
                                         bool hi, float& a0, float& a1, float& a2, float& a3)
{
    const float d = w.d;
    const int sh = hi ? 4 : 0;
    a0 += (d * (float)kv[(w.q >> (0 + sh)) & 0x0fu]) * xf.x;
    a1 += (d * (float)kv[(w.q >> (8 + sh)) & 0x0fu]) * xf.y;
    a2 += (d * (float)kv[(w.q >> (16 + sh)) & 0x0fu]) * xf.z;
    a3 += (d * (float)kv[(w.q >> (24 + sh)) & 0x0fu]) * xf.w;
}

extern "C" __global__ void dno_exp_gemv_iq4nl_x2(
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

    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = seg + (size_t)si * 4u;
    if ((int)sg[1] != 1) return;
    const unsigned char* w = wptrs[si];
    const float* x = xbase + (size_t)sg[2];
    float* out = obase + (size_t)sg[3];

    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int rowA = (int)blockIdx.x * DN2_ROWS + 2 * warp;
    const int rowB = rowA + 1;
    if (rowA >= n_out) return;
    const bool two = rowB < n_out;

    const int g = lane & (DN2_LANES_PER_BLK - 1);   // ブロック内の 4 要素区画
    const int bi = lane >> 3;                       // warp が 1 周で見る 4 ブロックの何番目
    const bool hi = g >= 4;                         // 上位ニブル側か (要素 16..31)
    const int nb = n_in >> 5;                       // 32 要素ブロック数
    const int npass = nb >> 2;                      // 4 ブロック / 周 (nb は 4 の倍数)

    const unsigned char* pa = w + (size_t)rowA * (size_t)row_bytes;
    const unsigned char* pb = two ? w + (size_t)rowB * (size_t)row_bytes : pa;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (npass > 0) {
        int blk = bi;
        Dn2W wa = dn2_prep(pa + (size_t)blk * 18u, g);
        Dn2W wb = dn2_prep(pb + (size_t)blk * 18u, g);
        for (int p = 0; p < npass; ++p) {
            Dn2W na, nbw;
            const int nblk = (p + 1 < npass) ? (blk + 4) : blk;
            if (p + 1 < npass) {
                na = dn2_prep(pa + (size_t)nblk * 18u, g);
                nbw = dn2_prep(pb + (size_t)nblk * 18u, g);
            }
            const float4 xf =
                __ldg(reinterpret_cast<const float4*>(x + (size_t)blk * 32u + (size_t)g * 4u));
            dn2_acc4(wa, xf, sh_kv, hi, a0, a1, a2, a3);
            if (two) {
                dn2_acc4(wb, xf, sh_kv, hi, b0, b1, b2, b3);
            }
            blk += 4;
            wa = na;
            wb = nbw;
        }
    }
    const float sa = dn2_reduce(dn2_fold4(a0, a1, a2, a3));
    if (lane == 0) out[rowA] = sa;
    if (two) {
        const float sb = dn2_reduce(dn2_fold4(b0, b1, b2, b3));
        if (lane == 0) out[rowB] = sb;
    }
}

// ---------------------------------------------------------------------------
// task 5141: 1 wave に収める版 (`DENNO_DEC_EXP_IQ4NL_WAVE1`)
// ---------------------------------------------------------------------------
//
// P5082 (lab t5082a) の ncu 実測: 実形 (k=640 / n_out=2,560 / nseg=6) では
//   grid = (320, nseg) x 128 スレッド = 1,920 ブロック = **1.13 wave**。
//   220 ブロックが 2 周目にこぼれ、ほぼ空の 2 周目を丸ごと待つ (tail)。
//   DRAM は 346 GB/s = 19.7% しか出ておらず、sector は 43% 余る
//   (重みの 18 バイトブロックを 8 レーンが 4 バイトずつ読むため)。
//
// この版は 2 点だけ変える (1 行の積和の順は x2 と同一 = 値はビット一致見込み):
//
//   (a) **1 warp = 4 行** (x2 は 2 行)。warp 数が半分になるので、同じ nseg でも
//       grid.x が 320 -> 160、ブロック数が 1,920 -> 960 で **1 wave に収まる**
//       (nseg=8 でも 1,280)。x の float4 は 4 行で使い回すので x の読みも半分。
//   (b) `wave1s` は 16 行ぶんの重み (16 x 360 B = 5,760 B) を shared へ
//       **32 bit の一括コピー**で先読みしてから計算する。global の重み読みが
//       「18 バイトブロックを 8 レーンが 4 バイトずつ (重複あり)」から
//       「線形コピー 1 回」になるので sector の余りが消える (0 追加 VRAM。
//       shared は 5,760 B / ブロック)。
//
// 端数: n_out が 16 の倍数でない形は、はみ出した行を最終行で代用して読み、
// 書き出しを `r < nrow` で切る (範囲外は読まない)。実形 2,560 は 16 の倍数。

#define WV1_ROWS_PER_WARP 4                            // 1 warp = 4 行
#define WV1_WARPS 4                                    // 1 ブロック = 4 warp
#define WV1_ROWS (WV1_ROWS_PER_WARP * WV1_WARPS)       // 1 ブロック = 16 行
#define WV1_THREADS (WV1_WARPS * 32)                   // 128 スレッド

// 1 warp が 4 行 (rowp[0..3]) を回す本体。rowp は global でも shared でもよい
// (wave1 は global、wave1s は shared の先頭を渡す)。
// 1 行の積和は x2 と同一: 4 アキュムレータ -> fold4 -> warp の 16,8,4,2,1 の木。
__device__ __forceinline__ void wv1_warp4(const unsigned char* const* rowp,
                                          const float* __restrict__ x,
                                          const signed char* kv, int g, int bi, bool hi,
                                          int npass, float* out, int r0, int nrow, int lane)
{
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int blk = bi;
    Dn2W wv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        wv[r] = dn2_prep(rowp[r] + (size_t)blk * 18u, g);
    }
    for (int p = 0; p < npass; ++p) {
        Dn2W nv[4];
        const bool more = (p + 1 < npass);
        if (more) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                nv[r] = dn2_prep(rowp[r] + (size_t)(blk + 4) * 18u, g);
            }
        }
        const float4 xf =
            __ldg(reinterpret_cast<const float4*>(x + (size_t)blk * 32u + (size_t)g * 4u));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            dn2_acc4(wv[r], xf, kv, hi, a0[r], a1[r], a2[r], a3[r]);
            wv[r] = nv[r];
        }
        blk += 4;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = dn2_reduce(dn2_fold4(a0[r], a1[r], a2[r], a3[r]));
        if (lane == 0 && r < nrow) {
            out[r0 + r] = s;
        }
    }
}

// (a) 重みは global から (x2 と同じ読み方)。1 ブロック = 16 行。
extern "C" __global__ void dno_exp_gemv_iq4nl_wave1(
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

    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = seg + (size_t)si * 4u;
    if ((int)sg[1] != 1) return;
    const float* x = xbase + (size_t)sg[2];
    float* out = obase + (size_t)sg[3];
    const unsigned char* w = wptrs[si];

    const int lane = (int)threadIdx.x & 31;
    const int r0 = (int)blockIdx.x * WV1_ROWS + (int)(threadIdx.x >> 5) * WV1_ROWS_PER_WARP;
    if (r0 >= n_out) return;
    const int nrow = (n_out - r0 < WV1_ROWS_PER_WARP) ? (n_out - r0) : WV1_ROWS_PER_WARP;
    const int nb = n_in >> 5;
    const int npass = nb >> 2;
    if (npass <= 0) return;

    const unsigned char* rowp[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (r < nrow) ? r : (nrow - 1);
        rowp[r] = w + (size_t)(r0 + rr) * (size_t)row_bytes;
    }
    wv1_warp4(rowp, x, sh_kv, lane & 7, lane >> 3, (lane & 7) >= 4, npass, out, r0, nrow, lane);
}

// (b) 16 行ぶんの重みを shared へ 32 bit 一括コピーで先読みしてから計算する。
//     動的 shared は 16 * row_bytes バイト (k=640 なら 5,760 B)。
extern "C" __global__ void dno_exp_gemv_iq4nl_wave1s(
    const unsigned char* const* __restrict__ wptrs,
    const float* __restrict__ xbase,
    float* __restrict__ obase,
    const unsigned int* __restrict__ seg,
    int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ signed char sh_kv[16];
    extern __shared__ unsigned char sh_w[];
    const int t = (int)threadIdx.x;
    for (int i = t; i < 16; i += (int)blockDim.x) {
        sh_kv[i] = dno_kvalues_iq4nl[i];
    }

    const int si = (int)blockIdx.y;
    if (si >= nseg) return;
    const unsigned int* sg = seg + (size_t)si * 4u;
    if ((int)sg[1] != 1) return;
    const float* x = xbase + (size_t)sg[2];
    float* out = obase + (size_t)sg[3];
    const unsigned char* w = wptrs[si];

    // ブロックで一様な行範囲 (この return はブロック全体で揃う)。
    const int r0b = (int)blockIdx.x * WV1_ROWS;
    if (r0b >= n_out) return;
    const int nrowb = (n_out - r0b < WV1_ROWS) ? (n_out - r0b) : WV1_ROWS;

    // 重みの先読み: 行は連続 (row_bytes 間隔) なので 16 行 = 1 本の連続領域。
    // 16 バイト整列していれば uint4 (16 B) で写す (動的 shared の先頭は 16 B 整列)。
    // 整列しない / 端数がある回だけバイトで写す。どちらも warp は 32 バイト以上の
    // 連続を読むので sector の余りは 0 (x2 の「18 バイトを 8 レーンが 4 バイトずつ」
    // 読みとは違う)。
    const unsigned char* src = w + (size_t)r0b * (size_t)row_bytes;
    const int nbytes = nrowb * row_bytes;
    const unsigned long long al = (unsigned long long)src | (unsigned long long)nbytes;
    if ((al & 15ull) == 0ull) {
        const int nv = nbytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(sh_w);
        for (int i = t; i < nv; i += WV1_THREADS) {
            d4[i] = __ldg(s4 + i);
        }
    } else {
        for (int i = t; i < nbytes; i += WV1_THREADS) {
            sh_w[i] = src[i];
        }
    }
    __syncthreads();

    const int lane = t & 31;
    const int r0 = r0b + (t >> 5) * WV1_ROWS_PER_WARP;
    if (r0 >= n_out) return;
    const int nrow = (n_out - r0 < WV1_ROWS_PER_WARP) ? (n_out - r0) : WV1_ROWS_PER_WARP;
    const int nb = n_in >> 5;
    const int npass = nb >> 2;
    if (npass <= 0) return;

    const unsigned char* rowp[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (r0 + ((r < nrow) ? r : (nrow - 1))) - r0b;
        rowp[r] = sh_w + (size_t)rr * (size_t)row_bytes;
    }
    wv1_warp4(rowp, x, sh_kv, lane & 7, lane >> 3, (lane & 7) >= 4, npass, out, r0, nrow, lane);
}
