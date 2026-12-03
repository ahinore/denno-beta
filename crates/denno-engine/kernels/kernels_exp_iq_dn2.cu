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
