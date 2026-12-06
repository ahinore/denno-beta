// task 3636: hc mix の down GEMM (Q8_0) を **k 方向に分割**する版。
//
// なぜ要るか: 19 トークン (turn2) の hc mix down は `dno_gemm_q8_0_w` で
// grid = (n_out/16, 1) = (20, 1)、1 ブロックが k/32 = 320 個の量子ブロックを
// **順に**回す。lab t3636a の ncu はこの起動を 20 blocks / 0.02 wave /
// achieved occupancy 16.67% / DRAM 0.18% / 1.43 ms と出した (同じ呼び出しの
// up は 640 blocks / 101 us)。SM 170 枚に対して 20 ブロックしか無いので、
// k を nsplit 個に割って grid を (n_out/16, nsplit) にし、部分和を固定順で
// 足す。
//
// 数値: 分割ごとの部分和を **s の昇順** で足す (決定論)。分割しない版とは
// 丸め順が違う (prefill のバッチ行列積はビット一致契約の外)。1 出力あたりの
// 加算回数は同じで、誤差は f32 の丸めのみ。
//
// PTX へのコンパイル:
//
//   nvcc -ptx -arch=compute_75 -O3 kernels_mix_sk.cu -o kernels_mix_sk.ptx
//
// レイアウトは kernels_gemm.cu の `dno_gemm_q8_0_w` と同一:
//   w は [n_out][row_bytes] (Q8_0: 34 B / 32 要素)、x は [nt][n_in]、
//   out は [nt][n_out]。
#include <cuda_fp16.h>

#define SK_ROWS 16
#define SK_NTG_MAX 8

// f16 -> f32 (kernels_gemm.cu の dno_g_f16 と同一。NaN だけ式で作る)。
__device__ __forceinline__ float dno_sk_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

// k 分割版の GEMM。blockIdx.z = 分割番号。
//   part[(s * nt + t) * n_out + row] = sum_{b in [b0, b1)} ...
extern "C" __global__ void dno_mix_sk_q8_0(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ part,
    int nt, int n_in, int n_out, int row_bytes, int nsplit)
{
    extern __shared__ unsigned char smem[];
    float* sW = (float*)smem;

    const int tx = threadIdx.x;
    const int lane = threadIdx.y;
    const int tid = threadIdx.y * SK_ROWS + tx;
    const int row0 = blockIdx.x * SK_ROWS;
    const int nrow = min(SK_ROWS, n_out - row0);
    const int nb = n_in >> 5;
    const int per = (nb + nsplit - 1) / nsplit;
    const int b0 = blockIdx.z * per;
    const int b1 = min(nb, b0 + per);

    const int ntg = (nt + 15) >> 4;
    float acc[SK_NTG_MAX];
#pragma unroll
    for (int i = 0; i < SK_NTG_MAX; ++i) acc[i] = 0.0f;
    const bool active = (tx < nrow);

    for (int b = b0; b < b1; ++b) {
        for (int i = tid; i < SK_ROWS * 32; i += 256) {
            const int r = i >> 5, j = i & 31;
            const unsigned char* blk = (row0 + r < n_out)
                ? w + (size_t)(row0 + r) * row_bytes + (size_t)b * 34u
                : (const unsigned char*)0;
            float d = 0.0f;
            int qv = 0;
            if (blk) {
                d = dno_sk_f16(blk);
                qv = (int)(signed char)blk[2 + j];
            }
            sW[i] = (float)qv * d;
        }
        __syncthreads();
        if (active) {
            const float* wr = sW + tx * 32;
            const int koff = b * 32;
            for (int g = 0; g < ntg; ++g) {
                const int t = lane + g * 16;
                if (t < nt) {
                    const float* xb = x + (size_t)t * n_in + koff;
                    float a = 0.0f;
#pragma unroll
                    for (int j = 0; j < 32; ++j) a = fmaf(wr[j], xb[j], a);
                    acc[g] += a;
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        for (int g = 0; g < ntg; ++g) {
            const int t = lane + g * 16;
            if (t < nt) {
                part[((size_t)blockIdx.z * nt + t) * n_out + row0 + tx] = acc[g];
            }
        }
    }
}

// task 4460: 同じ k 分割 GEMM の**共有メモリを 1 語パディング**した版
// (`DENNO_DEC_MIX_OPT3`、既定 off)。
//
// なぜ要るか: lab t4460a の ncu (`SCENARIO=decode` の sk 起動) は
//   Memory Throughput 87.0% / L1/TEX 92.6% / DRAM 2.1% / Compute 23.9%、
//   「uncoalesced shared accesses 96,337,920 excessive wavefronts
//   (全体の 87%)、Est. Speedup 81.9%」
// と出した。原因は 16 行タイルの段取り `sW[r * 32 + j]` を、計算段の
// 16 スレッドが `wr = sW + tx * 32` で読むこと (同じ j に対して
// アドレスが 128 B ずつ = 全員同じ銀行 → 16-way conflict)。
//
// このカーネルは行の stride を 32 -> 33 にするだけで、載せる値・読む順・
// 積和の順は 1 つも変えない (**値は `dno_mix_sk_q8_0` とビット一致**)。
// 33 語ずらすと 16 スレッドの銀行が tx + j (mod 32) で散る。
extern "C" __global__ void dno_mix_sk_q8_0p(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ part,
    int nt, int n_in, int n_out, int row_bytes, int nsplit)
{
    extern __shared__ unsigned char smem[];
    float* sW = (float*)smem;

    const int tx = threadIdx.x;
    const int lane = threadIdx.y;
    const int tid = threadIdx.y * SK_ROWS + tx;
    const int row0 = blockIdx.x * SK_ROWS;
    const int nrow = min(SK_ROWS, n_out - row0);
    const int nb = n_in >> 5;
    const int per = (nb + nsplit - 1) / nsplit;
    const int b0 = blockIdx.z * per;
    const int b1 = min(nb, b0 + per);

    const int ntg = (nt + 15) >> 4;
    float acc[SK_NTG_MAX];
#pragma unroll
    for (int i = 0; i < SK_NTG_MAX; ++i) acc[i] = 0.0f;
    const bool active = (tx < nrow);

    for (int b = b0; b < b1; ++b) {
        for (int i = tid; i < SK_ROWS * 32; i += 256) {
            const int r = i >> 5, j = i & 31;
            const unsigned char* blk = (row0 + r < n_out)
                ? w + (size_t)(row0 + r) * row_bytes + (size_t)b * 34u
                : (const unsigned char*)0;
            float d = 0.0f;
            int qv = 0;
            if (blk) {
                d = dno_sk_f16(blk);
                qv = (int)(signed char)blk[2 + j];
            }
            sW[r * (32 + 1) + j] = (float)qv * d;
        }
        __syncthreads();
        if (active) {
            const float* wr = sW + tx * (32 + 1);
            const int koff = b * 32;
            for (int g = 0; g < ntg; ++g) {
                const int t = lane + g * 16;
                if (t < nt) {
                    const float* xb = x + (size_t)t * n_in + koff;
                    float a = 0.0f;
#pragma unroll
                    for (int j = 0; j < 32; ++j) a = fmaf(wr[j], xb[j], a);
                    acc[g] += a;
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        for (int g = 0; g < ntg; ++g) {
            const int t = lane + g * 16;
            if (t < nt) {
                part[((size_t)blockIdx.z * nt + t) * n_out + row0 + tx] = acc[g];
            }
        }
    }
}

// 部分和の縮約 (s の昇順・固定順)。1 スレッド = 1 出力。
//   out[t * n_out + r] = sum_s part[(s * nt + t) * n_out + r]
extern "C" __global__ void dno_mix_sk_reduce(
    const float* __restrict__ part,
    float* __restrict__ out,
    int total, int nt, int n_out, int nsplit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = i / n_out;
    const int r = i - t * n_out;
    float a = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        a += part[((size_t)s * nt + t) * n_out + r];
    }
    out[i] = a;
}
