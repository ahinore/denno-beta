// task 3866: prefill GDN の出力 gated RMS norm を**合体読み**にした版。
//
// PTX へのコンパイル (build_ptx.sh の `gdn_norm2`):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_gdn_norm2.cu -o kernels_gdn_norm2.ptx
//
// なぜ別カーネルか (lab t3816b の nsys、depth8k、`dno_gdn_pf_norm128`):
//   324 起動 / 合計 129.6 ms / 1 起動 400 us。読む量は y と z で 2 x n x vd x 4 B、
//   書く量は同じ y で n x vd x 4 B なので、14k (n=2047, vd=6,144) では 1 起動
//   151 MB = **377 GB/s** しか出ていない (DRAM の到達は 1,683 GB/s)。
//
// 旧 `dno_gdn_pf_norm128` は 1 トークン 1 ヘッドを **4 スレッド**で受け持ち、
// 各スレッドが 32 要素を **スカラーで** 読む (`oy[base + lane*32 + i]`)。同じ
// ワープの 4 スレッドは 128 B 離れた所を読むので、1 回のロード命令が 8 個の
// 32 B セクタに散る (有効 4 B / 32 B)。ここは **1 ワープ = 1 組**にして、
// 32 レーンが float4 (16 B) を 1 本ずつ読む = 512 B が連続になる。
//
// 数値: 契約は「決定論」。和の木が変わる (旧: 4 本 x 32 要素の昇順 -> xor 1,2 /
// 新: 32 本 x 4 要素の昇順 -> xor 16,8,4,2,1) ので丸めだけが違う。
// 1 要素ごとの式 (`oy * rms * wnorm * sigmoid(z)`) は旧カーネルと同じ順で書く。
//
// 前提: dv == 128 / ポインタは 16 B 整列 (cudaMalloc の作業域なので満たす)。
// 満たさない / PTX が無いときはホスト側が旧 `dno_gdn_pf_norm128` へ落ちる。
#define NORM2_DV 128
#define NORM2_THREADS 256
#define NORM2_WARPS (NORM2_THREADS / 32)

// float4 のロード (アラインメントは呼び出し側の前提)。
__device__ __forceinline__ float4 norm2_ld4(const float* p)
{
    return *(const float4*)p;
}

extern "C" __global__ void __launch_bounds__(NORM2_THREADS, 4)
dno_gdn_norm2(
    float* __restrict__ oy,           // [n, nv*dv] (o を読み、y を上書き)
    const float* __restrict__ z,      // [n, nv*dv]
    const float* __restrict__ wnorm,  // [dv]
    int n, int nv, float eps)
{
    const int lane = threadIdx.x & 31;
    const int slot = threadIdx.x >> 5;
    const long long rows = (long long)n * nv;
    const long long row = (long long)blockIdx.x * NORM2_WARPS + slot;
    // 端数ブロックでも shfl の参加者を揃える (範囲外は row 0 を計算して書かない)。
    const bool live = row < rows;
    const long long use = live ? row : 0;
    const long long base = use * NORM2_DV;
    const int c = lane * 4;

    const float4 y4 = norm2_ld4(oy + base + c);
    float ss = y4.x * y4.x;
    ss += y4.y * y4.y;
    ss += y4.z * y4.z;
    ss += y4.w * y4.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float rms = 1.0f / sqrtf(ss / (float)NORM2_DV + eps);
    if (!live) {
        return;
    }
    const float4 z4 = norm2_ld4(z + base + c);
    const float4 w4 = norm2_ld4(wnorm + c);
    float4 o4;
    // 旧カーネルと同じ式順 (`oy * rms * wnorm * sigmoid(z)`)。
    o4.x = y4.x * rms * w4.x * (1.0f / (1.0f + expf(-z4.x)));
    o4.y = y4.y * rms * w4.y * (1.0f / (1.0f + expf(-z4.y)));
    o4.z = y4.z * rms * w4.z * (1.0f / (1.0f + expf(-z4.z)));
    o4.w = y4.w * rms * w4.w * (1.0f / (1.0f + expf(-z4.w)));
    *(float4*)(oy + base + c) = o4;
}
