// task 2435: **多列** (m = 2..4) の Q8_0 GEMV。重みを 1 回だけ読む。
//
// なぜ要るか (task 2120 の実測): MTP の検証を decode 常駐鎖で逐次に回すと
// m = 3 で 25.7-27.0 ms/step (m = 1 の約 2.5 倍)。dense の重み 4.48 GB を
// 3 回読んでいるため。1 回の起動で m 本の入力列を同じ重みブロックに掛ければ、
// 重みの DRAM 読みは 1 回で済む。
//
// 形は `kernels_mix_dn8.cu` (1 ブロック = rows * np 個の (行, 対)) と同じで、
// **1 対 (64 要素) の積和を列ごとに繰り返す**点だけを足す。
// したがって 1 列ぶんの値は dn8 と**ビット一致**する (丸め順が同一:
// 4 アキュムレータ / 対の昇順 1 本)。列どうしは独立で決定的。
//
// x は m 行の行優先 (`x[c * n_in + i]`)、out も m 行の行優先 (`out[c * n_out + r]`)。
//
// 前提 (ホストが門番): Q8_0 / n_in % 64 == 0 / row_bytes == n_in / 32 * 34 /
//   1 <= m <= 4 / items = rows * np <= 1024 / block = 32 * ceil(items / 32) <= 640。
//
// PTX (このコンテナには nvcc が無いので lab / denno-gpu 側で作る):
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_mix_mcol.cu -o kernels_mix_mcol.ptx
// まとめて作るなら `kernels/build_ptx.sh mix_mcol`。

#include <cstdint>
#include <cuda_fp16.h>

// ---- Q8_0 の読み方 (kernels_mix_dn8.cu と同じ実装。dn8 の .cu は触らない) ----

__device__ __forceinline__ float dno_mcol_f16_bits(unsigned int h)
{
    // dn8 と同じ: 通常値はハードウェアの cvt、NaN / inf だけ旧式のビット展開。
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ int dno_mcol_i8(unsigned int word, int byte)
{
    return (int)(signed char)((word >> (byte * 8)) & 0xffu);
}

// 68 バイト (Q8_0 の 2 ブロック = 64 要素) を 17 ワードで読む。
__device__ __forceinline__ void dno_mcol_load17(unsigned int* d, const unsigned char* p)
{
    const unsigned int* q = (const unsigned int*)p;
#pragma unroll
    for (int i = 0; i < 17; ++i) d[i] = q[i];
}

// 1 対 (64 要素) と x の内積。演算列は dn8 の `dno_dn8_dot64` と同一。
__device__ __forceinline__ float dno_mcol_dot64(const unsigned int* cur, const float* xv)
{
    const float d0 = dno_mcol_f16_bits(cur[0] & 0xffffu);
    const float d1 = dno_mcol_f16_bits((cur[8] >> 16) & 0xffffu);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = dno_mcol_i8(cur[(2 + j) >> 2], (2 + j) & 3);
        const float y = __fmul_rn((float)q, d0);
        const float t = __fmul_rn(y, xv[j]);
        if ((j & 3) == 0) acc0 = __fadd_rn(acc0, t);
        else if ((j & 3) == 1) acc1 = __fadd_rn(acc1, t);
        else if ((j & 3) == 2) acc2 = __fadd_rn(acc2, t);
        else acc3 = __fadd_rn(acc3, t);
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = dno_mcol_i8(cur[9 + (j >> 2)], j & 3);
        const float y = __fmul_rn((float)q, d1);
        const float t = __fmul_rn(y, xv[32 + j]);
        if ((j & 3) == 0) acc0 = __fadd_rn(acc0, t);
        else if ((j & 3) == 1) acc1 = __fadd_rn(acc1, t);
        else if ((j & 3) == 2) acc2 = __fadd_rn(acc2, t);
        else acc3 = __fadd_rn(acc3, t);
    }
    return __fadd_rn(__fadd_rn(acc0, acc1), __fadd_rn(acc2, acc3));
}

#define DNO_MCOL_MAX_M 4
#define DNO_MCOL_MAX_ITEMS 1024

// grid = ceil(n_out / rows)、block = 32 * ceil(rows * np / 32)、動的 shared なし。
// スレッド tid < items は item = tid を担当し、行 = item / np、対 = item % np。
// 重みの 17 ワードは 1 回だけ読み、m 列ぶんの内積に使い回す。
extern "C" __global__ void dno_mix_gemv_q8_0_mcol(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_in, int n_out, int row_bytes, int rows, int m)
{
    // items <= 1024 / m <= 4 はホストが門番 (静的な shared で足りる)。
    __shared__ float part[DNO_MCOL_MAX_M][DNO_MCOL_MAX_ITEMS];
    if (rows < 1 || m < 1 || m > DNO_MCOL_MAX_M) return;
    const int np = n_in >> 6;
    const int items = np * rows;
    const int tid = (int)threadIdx.x;
    if (tid < items) {
        const int r = tid / np;
        const int pair = tid - r * np;
        const int row = (int)blockIdx.x * rows + r;
        const bool ok = row < n_out;
        unsigned int cur[17];
        if (ok) {
            const unsigned char* rowp = w + (size_t)row * (size_t)row_bytes;
            dno_mcol_load17(cur, rowp + (size_t)pair * 68u);
        }
        const float* xb = x + (size_t)pair * 64u;
        for (int c = 0; c < m; ++c) {
            const float* xc = xb + (size_t)c * (size_t)n_in;
            float xv[64];
#pragma unroll
            for (int i = 0; i < 64; ++i) xv[i] = xc[i];
            part[c][tid] = ok ? dno_mcol_dot64(cur, xv) : 0.0f;
        }
    }
    __syncthreads();
    // 列ごとに対の部分和を昇順 1 本で足す (dn8 と同じ順)。
    if (tid < rows) {
        const int orow = (int)blockIdx.x * rows + tid;
        if (orow < n_out) {
            for (int c = 0; c < m; ++c) {
                const float* p = part[c] + tid * np;
                float s = p[0];
                for (int i = 1; i < np; ++i) s = __fadd_rn(s, p[i]);
                out[(size_t)c * (size_t)n_out + orow] = s;
            }
        }
    }
}
