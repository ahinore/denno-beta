// task 4177: shared expert (Q8_0) の gate+up+silu と down を **1 warp = 1 行**で
// 回す版 (`DENNO_DEC_SH2`)。
//
// なぜ要るか (lab t4177a の ncu、既定モデル decode、`dno_dec_sh_gateup_silu`):
//   grid 80 x 64 threads (rows=8 / lanes=8) で **170 SM に対して 80 ブロック**、
//   waves/SM 0.02、achieved occupancy 4.1%、DRAM 8.9% (157 GB/s)、
//   Duration 22.3 us、過剰セクタ 78%。つまり帯域でも演算でもなく
//   **並列度 (SM と warp の数) が足りない**。1 スレッドは 5 対 (320 要素) の
//   依存した読みを直列に回していた。
//   同じ形の down (`dno_gemv_q8_0_v3`、k=640 → np=10、lanes=2) も 1 スレッド 5 対。
//
// 直し方: 行を warp に割り当て (1 warp = 1 行)、k 方向を 32 レーンで
// **p = lane, lane+32, ... と飛ばして分担**する。np=40 なら 1 レーン 1-2 対で
// 依存鎖が 5 -> 2 になり、warp 数は 160 -> 640 に増える。
// gate と up は同じスレッドが同じ x で取るので x の読みは従来と同じ 1 回。
//
// 数値: 1 対 (2 ブロック = 64 要素) の積和は `kernels_sh_gu.cu` /
// `kernels_moe_v5.cu` と同一 (アキュムレータ 4 本 `j & 3`・ブロック 0 -> 1)。
// 変わるのは「どのレーンがどの対を持つか」と「縮約が 32 レーン」の 2 点だけで、
// 足す順が変わるため既定経路とはビット一致しない (決定性は保つ)。silu は
// 従来と同じ式 `x / (1 + __expf(-x))` を 1 要素ずつ書く。
//
// 前提 (ホストが門番): Q8_0、n_in % 64 == 0、n_in/32 が偶数 (= np が整数)、
// warps * 32 <= 1024。
//
// PTX (このコンテナには nvcc が無いので lab / denno-gpu で作る):
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_sh_gu2.cu -o kernels_sh_gu2.ptx
// まとめて作るなら `bash build_ptx.sh sh_gu2`。
#include <cuda_fp16.h>

__device__ __forceinline__ float dno_sh2_f16_bits(unsigned int h)
{
    // `kernels_sh_gu.cu` と同じ (NaN / inf だけ旧式、他はハードウェア cvt)。
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ int dno_sh2_i8(unsigned int word, int byte)
{
    return (int)(signed char)((word >> (byte * 8)) & 0xffu);
}

// 68 バイト (Q8_0 の 2 ブロック) を 17 ワードで読む。行頭は 4 バイト整列。
__device__ __forceinline__ void dno_sh2_load17(unsigned int* d, const unsigned char* p)
{
    const unsigned int* q = (const unsigned int*)p;
#pragma unroll
    for (int i = 0; i < 17; ++i) d[i] = q[i];
}

// x[n]..x[n+31] をレジスタへ先読み。
__device__ __forceinline__ void dno_sh2_prefetch32(const float* __restrict__ xb, float* xv)
{
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(xb + 4 * i);
        xv[4 * i + 0] = v.x;
        xv[4 * i + 1] = v.y;
        xv[4 * i + 2] = v.z;
        xv[4 * i + 3] = v.w;
    }
}

// 1 対 (64 要素) を積む。acc は 4 本 (`j & 3`)。`kernels_sh_gu.cu` と同じ順。
__device__ __forceinline__ void dno_sh2_accum_pair(
    const unsigned int* cw, const float* __restrict__ xb, float* acc)
{
    const float d0 = dno_sh2_f16_bits(cw[0] & 0xffffu);
    const float d1 = dno_sh2_f16_bits((cw[8] >> 16) & 0xffffu);
    float xv[32];
    dno_sh2_prefetch32(xb, xv);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = dno_sh2_i8(cw[(2 + j) >> 2], (2 + j) & 3);
        const float y = __fmul_rn((float)q, d0);
        acc[j & 3] = __fadd_rn(acc[j & 3], __fmul_rn(y, xv[j]));
    }
    dno_sh2_prefetch32(xb + 32, xv);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = dno_sh2_i8(cw[9 + (j >> 2)], j & 3);
        const float y = __fmul_rn((float)q, d1);
        acc[j & 3] = __fadd_rn(acc[j & 3], __fmul_rn(y, xv[j]));
    }
}

__device__ __forceinline__ float dno_sh2_reduce32(float v)
{
    const unsigned int mask = 0xffffffffu;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v += __shfl_down_sync(mask, v, off);
    }
    return v;
}

// grid = ceil(n_out / warps)、block = warps * 32。1 warp が 1 行 (gate と up)。
extern "C" __global__ void dno_dec_sh_gu2(
    const unsigned char* __restrict__ wg,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ x,
    float* __restrict__ act,
    int n_in, int n_out, int row_bytes, int warps)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps + (threadIdx.x >> 5);
    if (row >= n_out) return;

    const unsigned char* rg = wg + (size_t)row * (size_t)row_bytes;
    const unsigned char* ru = wu + (size_t)row * (size_t)row_bytes;
    const int np = (n_in >> 5) >> 1;   // ブロック対の数

    float ag[4];
    float au[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    // 次の対を今の対の計算より先に発行する (ソフトウェア先読み)。
    int p = lane;
    unsigned int cg[17];
    unsigned int cu[17];
    if (p < np) {
        dno_sh2_load17(cg, rg + (size_t)p * 68u);
        dno_sh2_load17(cu, ru + (size_t)p * 68u);
    }
    while (p < np) {
        unsigned int ng[17];
        unsigned int nu[17];
        const bool more = (p + 32) < np;
        if (more) {
            dno_sh2_load17(ng, rg + (size_t)(p + 32) * 68u);
            dno_sh2_load17(nu, ru + (size_t)(p + 32) * 68u);
        }
        const float* xb = x + (size_t)p * 64u;
        dno_sh2_accum_pair(cg, xb, ag);
        dno_sh2_accum_pair(cu, xb, au);
        if (more) {
#pragma unroll
            for (int i = 0; i < 17; ++i) { cg[i] = ng[i]; cu[i] = nu[i]; }
        }
        p += 32;
    }

    float vg = __fadd_rn(__fadd_rn(ag[0], ag[1]), __fadd_rn(ag[2], ag[3]));
    float vu = __fadd_rn(__fadd_rn(au[0], au[1]), __fadd_rn(au[2], au[3]));
    vg = dno_sh2_reduce32(vg);
    vu = dno_sh2_reduce32(vu);
    if (lane == 0) {
        // `kernels_dec_epi.cu` の `dno_dec_silu_mul` と同じ式。
        const float s = vg / (1.0f + __expf(-vg));
        act[row] = s * vu;
    }
}

// grid = ceil(n_out / warps)、block = warps * 32。1 warp が 1 行 (down)。
extern "C" __global__ void dno_dec_sh_dn2(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_in, int n_out, int row_bytes, int warps)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps + (threadIdx.x >> 5);
    if (row >= n_out) return;

    const unsigned char* rp = w + (size_t)row * (size_t)row_bytes;
    const int np = (n_in >> 5) >> 1;

    float acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.0f;

    int p = lane;
    unsigned int cw[17];
    if (p < np) dno_sh2_load17(cw, rp + (size_t)p * 68u);
    while (p < np) {
        unsigned int nw[17];
        const bool more = (p + 32) < np;
        if (more) dno_sh2_load17(nw, rp + (size_t)(p + 32) * 68u);
        dno_sh2_accum_pair(cw, x + (size_t)p * 64u, acc);
        if (more) {
#pragma unroll
            for (int i = 0; i < 17; ++i) cw[i] = nw[i];
        }
        p += 32;
    }

    float v = __fadd_rn(__fadd_rn(acc[0], acc[1]), __fadd_rn(acc[2], acc[3]));
    v = dno_sh2_reduce32(v);
    if (lane == 0) out[row] = v;
}
