// task 4056: hc mix の down (Q8_0、k = hc_dim = 10240 / n = lr = 320) を
// **k 方向に分割**するテンソルコア GEMM。
//
// なぜ要るか: t4056b の ncu (SCENARIO=depth、3,826 の prefill) で
// `dno_gemm_sn3_q8_0_w` の down 起動は grid 150 (5 x 30) / waves 0.22 /
// achieved occupancy 16.65% / 363 us、同じ発数の up は grid 4,800 (160 x 30) /
// waves 7.06 / occupancy 63% / 184 us だった。1 ブロックが k/32 = 320 個の
// 量子ブロックを `__syncthreads` 付きで順に回す直列鎖で、SM あたり 1 ブロック
// しか無いのでレイテンシが隠れない (n = 320 は 64 行タイルで 5 ブロックしか
// 出ない)。k を nsplit 個に割って grid を (n/64, nt/64, nsplit) にすると
// 1 ブロックの鎖が 1/nsplit になり、SM あたりのブロック数が増えて隠れる。
//
// 数値: 分割ごとの部分和を **s の昇順**で足す (決定論)。分割しない sn3 とは
// 丸め順が違う (prefill のバッチ行列積はビット一致契約の外)。1 出力あたりの
// 加算回数は同じで、誤差は f32 の丸めのみ。
//
// PTX へのコンパイル (build_ptx.sh の `mix_tcsk`、compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_mix_tcsk.cu -o kernels_mix_tcsk.ptx
//
// レイアウトは kernels_gemm_sn3.cu と同一:
//   w は [n_out][row_bytes] の Q8_0 (34 B / 32 要素)、x は [nt][n_in] の f32、
//   part は [nsplit][nt][n_out] の f32。縮約は kernels_mix_sk.cu の
//   `dno_mix_sk_reduce` を使う。
#include <mma.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// タイル (sn3 と同じ。1 ブロック = TCSK_BM トークン x TCSK_BN 出力行、
// k は TCSK_BK ずつ)。値の行にコメントを付けないこと (kernel_invariants が
// `#define` の行末までを値として読む)。
#define TCSK_BM 64
#define TCSK_BN 64
#define TCSK_BK 32
#define TCSK_LD 40
#define TCSK_THREADS 256
#define TCSK_SMEM_BYTES 20480

// ---------------------------------------------------------------------------
// f16 -> f32 (kernels_gemm_sn3.cu の dno_sn3_f16 と同一。IEEE 準拠)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dno_tcsk_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

// 8 個の f32 を bf16 に丸めて 16 B で書く (dst は 16 B 整列)。
__device__ __forceinline__ void dno_tcsk_store8(__nv_bfloat16* dst, const float* v)
{
    unsigned int t[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        __nv_bfloat162 h = __floats2bfloat162_rn(v[2 * u], v[2 * u + 1]);
        t[u] = *reinterpret_cast<unsigned int*>(&h);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(t[0], t[1], t[2], t[3]);
}

// 重みタイル [TCSK_BN][TCSK_BK] を 1 回ぶん読む。
//
// t4056b の ncu は sn3 系の重み読みが「過剰なグローバルセクタ 71%」=
// Q8_0 を 1 バイトずつ読んでいることを示した。ここでは **1 warp = 2 行 x
// 16 レーン**で、16 レーンが 32 バイト (量子ブロック 1 個の qs) を連続に読む
// (1 レーン = 2 要素 = u16)。4 反復で 64 行を覆う。
// 丸めは sn3 と同じ ((float)q * d を bf16 へ RN)。
__device__ __forceinline__ void dno_tcsk_load_w(const unsigned char* __restrict__ w,
                                                int n0, int row_bytes, int k0, int tid,
                                                unsigned int v[4])
{
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;         // warp 内の 2 行
    const int c2 = (lane & 15) << 1;    // 0, 2, ..., 30 (2 要素ずつ)
    const int blk = k0 >> 5;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = warp * 2 + half + i * 16;
        const unsigned char* p = w + (size_t)(n0 + row) * row_bytes + (size_t)blk * 34u;
        const float d = dno_tcsk_f16(p);
        // qs は p + 2 から 32 バイト。c2 は偶数なので u16 で読める (整列は 2 の倍数)。
        const unsigned short qq = *reinterpret_cast<const unsigned short*>(p + 2 + c2);
        const float q0 = (float)(signed char)(qq & 0xffu);
        const float q1 = (float)(signed char)(qq >> 8);
        const __nv_bfloat162 h = __floats2bfloat162_rn(q0 * d, q1 * d);
        v[i] = *reinterpret_cast<const unsigned int*>(&h);
    }
}

// 重みの 1 断片 (bf16 2 個 = 4 バイト) を smem へ書く。dst は 4 バイト整列。
__device__ __forceinline__ void dno_tcsk_store_w(__nv_bfloat16* dst, unsigned int v)
{
    *reinterpret_cast<unsigned int*>(dst) = v;
}

// 入力タイル [TCSK_BM][TCSK_BK] を 1 回ぶん読む (スレッドは 8 要素 x 1)。
// nt を超えるトークンは 0 で埋める (端数タイルの mma を無害にする)。
__device__ __forceinline__ void dno_tcsk_load_x(const float* __restrict__ x,
                                                int m0, int nt, int n_in, int k0, int tid,
                                                float v[8])
{
    const int j = (tid & 3) * 8;
    const int tok = tid >> 2;   // 0..63
    const int mt = m0 + tok;
    if (mt < nt) {
        const float* xp = x + (size_t)mt * n_in + k0 + j;
        const float4* xv = reinterpret_cast<const float4*>(xp);
        float4 a = xv[0];
        float4 b = xv[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = 0.0f;
    }
}

// GEMM 本体 (k 分割版)。blockIdx.z = 分割番号。
extern "C" __global__ void dno_mix_tcsk_q8_0(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ part,
    int nt, int n_in, int n_out, int row_bytes, int nsplit)
{
    // 2 段バッファ。静的 smem (ホストは動的 smem を渡さない)。
    __shared__ __align__(32) __nv_bfloat16 sW[2 * TCSK_BN * TCSK_LD];
    __shared__ __align__(32) __nv_bfloat16 sX[2 * TCSK_BM * TCSK_LD];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp & 1;   // トークン方向 (32 本ずつ)
    const int wn = warp >> 1;  // 行方向 (16 本ずつ)

    const int m0 = blockIdx.y * TCSK_BM;
    const int n0 = blockIdx.x * TCSK_BN;

    // このブロックが回す k の範囲 (32 要素ステップの番号)。
    const int kb = n_in >> 5;
    const int per = (kb + nsplit - 1) / nsplit;
    const int b0 = blockIdx.z * per;
    const int b1 = min(kb, b0 + per);

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        wmma::fill_fragment(acc[i], 0.0f);

    const int jcol = (tid & 3) * 8;
    const int jrow = tid >> 2;
    // 重みの書き込み位置 (1 warp = 2 行 x 16 レーン、4 反復で 64 行)。
    const int wrow0 = warp * 2 + (lane >> 4);
    const int wcol = (lane & 15) << 1;

    // ---- 先頭ステップを流し込む ----
    // (b0 >= b1 は計画の制約 (nsplit <= kb/16) では起きないが、起きても
    //  0 の部分和を書いて縮約を壊さないようにする)
    if (b0 < b1) {
        unsigned int wv[4];
        float xv[8];
        dno_tcsk_load_w(w, n0, row_bytes, b0 << 5, tid, wv);
        dno_tcsk_load_x(x, m0, nt, n_in, b0 << 5, tid, xv);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dno_tcsk_store_w(sW + (wrow0 + i * 16) * TCSK_LD + wcol, wv[i]);
        dno_tcsk_store8(sX + jrow * TCSK_LD + jcol, xv);
    }
    __syncthreads();

    for (int k = b0; k < b1; ++k) {
        const int cur = (k & 1) * (TCSK_BN * TCSK_LD);
        const int nxt = ((k + 1) & 1) * (TCSK_BN * TCSK_LD);
        const int curx = (k & 1) * (TCSK_BM * TCSK_LD);
        const int nxtx = ((k + 1) & 1) * (TCSK_BM * TCSK_LD);
        const bool more = (k + 1) < b1;

        // ---- 次のステップの生データをレジスタへ (この mma と重ねる) ----
        unsigned int wv[4];
        float xv[8];
        if (more) {
            dno_tcsk_load_w(w, n0, row_bytes, (k + 1) << 5, tid, wv);
            dno_tcsk_load_x(x, m0, nt, n_in, (k + 1) << 5, tid, xv);
        }

        // ---- 現ステップの mma (BK=32 = 16 の 2 段) ----
        const __nv_bfloat16* pw = sW + cur;
        const __nv_bfloat16* px = sX + curx;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __nv_bfloat16* p = px + (wm * 32 + i * 16) * TCSK_LD + kk * 16;
                wmma::load_matrix_sync(af[i], p, TCSK_LD);
            }
            {
                const __nv_bfloat16* p = pw + (wn * 16) * TCSK_LD + kk * 16;
                wmma::load_matrix_sync(bf, p, TCSK_LD);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::mma_sync(acc[i], af[i], bf, acc[i]);
        }

        // ---- 次のステップを共有メモリへ (global の到着をここで待つ) ----
        if (more) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dno_tcsk_store_w(sW + nxt + (wrow0 + i * 16) * TCSK_LD + wcol, wv[i]);
            dno_tcsk_store8(sX + nxtx + jrow * TCSK_LD + jcol, xv);
        }
        __syncthreads();
    }

    // ---- 部分和の書き出し (part[z][m][n]) ----
    float* pbase = part + (size_t)blockIdx.z * nt * n_out;
    const int mwarp = m0 + wm * 32;
    const int ncol = n0 + wn * 16;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mrow = mwarp + i * 16;
        if (mrow + 16 <= nt) {
            float* dst = pbase + (size_t)mrow * n_out + ncol;
            wmma::store_matrix_sync(dst, acc[i], n_out, wmma::mem_row_major);
        } else if (mrow < nt) {
            // 端数: 一旦共有メモリへ落として、有効な行だけ写す (sX を作業域に
            // 使う。k ループは終わっているので読み手はいない)。
            float* st = reinterpret_cast<float*>(sX) + warp * 256;
            wmma::store_matrix_sync(st, acc[i], 16, wmma::mem_row_major);
            __syncwarp();
            for (int r = lane; r < nt - mrow; r += 32) {
                const float* src = st + r * 16;
                float* dst = pbase + (size_t)(mrow + r) * n_out + ncol;
#pragma unroll
                for (int c = 0; c < 16; ++c) dst[c] = src[c];
            }
            __syncwarp();
        }
    }
}
