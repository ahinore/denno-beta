// denno CUDA prefill attention v5 (task 3876) — v4 の **1 ブロック 80 クエリ行**版。
//
// PTX へのコンパイル (build_ptx.sh の `attn_pf5`、compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 -fmad=false kernels_attn_pf5.cu -o kernels_attn_pf5.ptx
//
// ---- なぜ v5 が要るか (lab t3876a の nsys、14,018 トークン) -------------------
//  full 段の GPU は 546.2 ms。うち attention 本体 (`dno_attention_prefill4`) が
//  108 発 / 394.5 ms で、残り ~150 ms が qkv / out の GEMM と K/V の bf16 化。
//  v4 の 1 ブロックは 64 クエリ行 x 1 head で、K/V のタイル (32 キー x 256 次元
//  x K/V) を 1 タイル読むたびに 64 行ぶんしか使わない。K/V の読みは
//  **行数に反比例**するので、行数を 64 -> 80 にすると同じ計算に対する K/V の
//  読みが 64/80 = **-20%** になる (1 層 24 head x 219 ブロック -> 176 ブロック)。
//
//  行数を増やす上限は動的 smem (sm_120 は 99 KB) で、q_sm が 1 行 528 B。
//  v4 は q 33.8 + k/v 33.8 + p 5.1 + s 8.2 + 書き出し用 stg 8.2 = 89.6 KB。
//  v5 は (a) 行数を 80 に増やし、(b) 端数の行を書くための stg (8.2 KB) を捨てて
//  att の作業域を BQ の倍数まで確保する (ホスト側) ことで 93.3 KB に収める。
//  スレッドは 320 (10 warp = 5 行タイル x 2 次元半身)。
//
// ---- 数値 ------------------------------------------------------------------
//  行ごとの計算は v4 と 1 命令も変えない (タイル 32 キー、ks 昇順、exp2、m0 は
//  最初のタイルの行最大で固定、1/l は最後に 1 回)。ブロックの行範囲が変わる
//  だけだが、行 i のキー範囲は causal で決まり、余分なタイルは -inf -> p=0 に
//  なるので **値はビット一致**。att の BQ 倍数までの端数行は書くが、後段の
//  gate / 出力 GEMM は M=nt 行しか読まない。
//
// ---- 前提 ----------------------------------------------------------------
//   - q は [n][heads*dh] の f32 (per-head RMSNorm + rope 済み)
//   - kc / vc は [t_total][kv_dim] の **bf16** (v4 と同じミラー)
//   - att は [ceil(n/BQ)*BQ][heads*dh] の f32 (端数行を含む)
//   - dh == 256 固定。1 ブロック = 80 クエリ行 x 1 head、320 スレッド。
//
// 共有メモリ (動的、ホストが A5_SMEM_BYTES を渡す):
//   q_sm 80x264 bf16 = 42,240 B / k_sm 32x264 bf16 = 16,896 B
//   v_sm 32x264 bf16 = 16,896 B / p_sm 80x40 bf16  =  6,400 B
//   s_sm 80x32 f32  = 10,240 B / m0 80 f32 + lst 80 f32 = 640 B
//                                                合計 93,312 B

#include <mma.h>
#include <cuda_bf16.h>

// タイル (値の行にコメントを付けないこと。kernel_invariants が読む)。
#define A5_BQ 80
#define A5_BK 32
#define A5_QD 264
#define A5_PD 40
#define A5_THREADS 320
#define A5_SMEM_BYTES 93312

// exp2f 用の定数 (kernels_attn_pf4.cu の A4_LOG2E と同じ値)。
#define A5_LOG2E 1.4426950408889634f

// 4 個の f32 を bf16 4 個 (8 B) にして書く。
__device__ __forceinline__ void dno_a5_store4(__nv_bfloat16 *dst, const float *v)
{
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    unsigned int t0 = *reinterpret_cast<unsigned int *>(&a);
    unsigned int t1 = *reinterpret_cast<unsigned int *>(&b);
    *reinterpret_cast<uint2 *>(dst) = make_uint2(t0, t1);
}

extern "C" __global__ void dno_attention_prefill5(
    const float *__restrict__ q,          // [n, heads*dh]
    const __nv_bfloat16 *__restrict__ kc, // [t_total, kv_dim] bf16
    const __nv_bfloat16 *__restrict__ vc, // [t_total, kv_dim] bf16
    float *__restrict__ att,              // [BQ 倍数まで確保, heads*dh]
    int heads, int n, int pos0, int kv_dim, int t_total, int group, int dh,
    float scale)
{
    extern __shared__ __align__(32) unsigned char sh_raw[];
    __nv_bfloat16 *q_sm = reinterpret_cast<__nv_bfloat16 *>(sh_raw);
    __nv_bfloat16 *k_sm = q_sm + A5_BQ * A5_QD;
    __nv_bfloat16 *v_sm = k_sm + A5_BK * A5_QD;
    __nv_bfloat16 *p_sm = v_sm + A5_BK * A5_QD;
    float *s_sm = reinterpret_cast<float *>(p_sm + A5_BQ * A5_PD);
    float *m0_sm = s_sm + A5_BQ * A5_BK;
    float *lst_sm = m0_sm + A5_BQ;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // グリッドは (head, クエリブロック)。クエリブロックは重い方から。
    const int h = blockIdx.x;
    const int nb = gridDim.y;
    const int i0 = (nb - 1 - (int)blockIdx.y) * A5_BQ;
    const int qd = heads * dh;
    const int kh_off = (h / group) * dh;
    // このブロックが見る必要のある最大キー (行ごとの causal 界の最大)
    const int jend = min(t_total, pos0 + i0 + A5_BQ);

    // ---- Q の bf16 化 (1 回だけ) ------------------------------------------
    {
        const int r = tid >> 2;             // 0..79
        const int qd0 = (tid & 3) * 64;     // 0, 64, 128, 192
        const int i = i0 + r;
        __nv_bfloat16 *dst = q_sm + r * A5_QD + qd0;
        if (i < n) {
            const float *src = q + (size_t)i * heads * dh + (size_t)h * dh + qd0;
#pragma unroll
            for (int blk = 0; blk < 16; ++blk) {
                const float4 x = *reinterpret_cast<const float4 *>(src + 4 * blk);
                const float v[4] = {x.x, x.y, x.z, x.w};
                dno_a5_store4(dst + 4 * blk, v);
            }
        } else {
#pragma unroll
            for (int u = 0; u < 32; ++u) {
                *reinterpret_cast<uint2 *>(dst + 2 * u) = make_uint2(0u, 0u);
            }
        }
    }
    if (tid < A5_BQ) {
        lst_sm[tid] = 0.0f;
        m0_sm[tid] = 0.0f;
    }
    __syncthreads();

    using namespace nvcuda;

    // PV のアキュムレータ: ワープ w が行 (w>>1)*16 の 16 行 x 次元 (w&1)*128 の
    // 8 タイル (16x16) を持つ。行ごとの再スケールが無いので mma のまま使える。
    const int mt = warp >> 1;
    const int nd = warp & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) wmma::fill_fragment(acc[t], 0.0f);

    for (int j0 = 0; j0 < jend; j0 += A5_BK) {
        // ---- K (bf16) と V (bf16) のタイルを読む --------------------------
        // v5: 320 スレッドのうち 256 本 (32 キー x 8) が読む。v4 と同じ 8 バイト
        // コピー x 8 で、丸めも変換もしない。
        if (tid < A5_BK * 8) {
            const int jl = tid >> 3;             // 0..31 (タイル内のキー)
            const int dd = (tid & 7) * 32;       // 0, 32, ..., 224
            const int j = j0 + jl;
            __nv_bfloat16 *kd = k_sm + jl * A5_QD + dd;
            __nv_bfloat16 *vd = v_sm + jl * A5_QD + dd;
            if (j < t_total) {
                const __nv_bfloat16 *ksrc = kc + (size_t)j * kv_dim + kh_off + dd;
                const __nv_bfloat16 *vsrc = vc + (size_t)j * kv_dim + kh_off + dd;
#pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    *reinterpret_cast<uint2 *>(kd + 4 * blk) =
                        *reinterpret_cast<const uint2 *>(ksrc + 4 * blk);
                    *reinterpret_cast<uint2 *>(vd + 4 * blk) =
                        *reinterpret_cast<const uint2 *>(vsrc + 4 * blk);
                }
            } else {
#pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    *reinterpret_cast<uint2 *>(kd + 4 * blk) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2 *>(vd + 4 * blk) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        // ---- スコア: S = Q @ K^T (bf16 mma, FP32 アキュムレート) ------------
        {
            const int nt = warp & 1;    // 0..1  (16 キータイル)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sp;
            wmma::fill_fragment(sp, 0.0f);
            for (int kk = 0; kk < (dh >> 4); ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                wmma::load_matrix_sync(af, q_sm + (mt * 16) * A5_QD + kk * 16, A5_QD);
                wmma::load_matrix_sync(bf, k_sm + (nt * 16) * A5_QD + kk * 16, A5_QD);
                wmma::mma_sync(sp, af, bf, sp);
            }
            wmma::store_matrix_sync(
                s_sm + (mt * 16) * A5_BK + nt * 16, sp, A5_BK, wmma::mem_row_major);
        }
        __syncthreads();

        // ---- マスク + scale (無効 pair は -inf) -----------------------------
        for (int idx = tid; idx < A5_BQ * A5_BK; idx += A5_THREADS) {
            const int r = idx >> 5;
            const int key = idx & 31;
            const int i = i0 + r;
            const int j = j0 + key;
            float s;
            if (i < n && j < t_total && j <= pos0 + i) {
                s = s_sm[idx] * scale;
            } else {
                s = -INFINITY;
            }
            s_sm[idx] = s;
        }
        __syncthreads();

        // ---- 行最大は最初のタイルで 1 回だけ (以降は m0 を基準にする) -------
        if (j0 == 0) {
            if (tid < A5_BQ) {
                float mx = -INFINITY;
                for (int kk = 0; kk < A5_BK; ++kk) mx = fmaxf(mx, s_sm[tid * A5_BK + kk]);
                // 全滅 (行が範囲外) のときは 0 を基準にする (-inf - 0 → exp 0)。
                m0_sm[tid] = (mx > -INFINITY) ? mx : 0.0f;
            }
            __syncthreads();
        }

        // ---- p = exp2((s - m0) * log2e) を bf16 で書く ----------------------
        for (int idx = tid; idx < A5_BQ * A5_BK; idx += A5_THREADS) {
            const int r = idx >> 5;
            const float p = exp2f((s_sm[idx] - m0_sm[r]) * A5_LOG2E);
            p_sm[r * A5_PD + (idx & 31)] = __float2bfloat16_rn(p);
        }
        __syncthreads();

        // ---- l の更新 (owner = thread r) と PV (bf16 mma) を並べて回す ------
        {
            if (tid < A5_BQ) {
                float l = lst_sm[tid];
                for (int kk = 0; kk < A5_BK; ++kk) {
                    l += __bfloat162float(p_sm[tid * A5_PD + kk]);
                }
                lst_sm[tid] = l;
            }
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
#pragma unroll
            for (int ks = 0; ks < (A5_BK >> 4); ++ks) {
                wmma::load_matrix_sync(af, p_sm + (mt * 16) * A5_PD + ks * 16, A5_PD);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int d0 = nd * 128 + t * 16;
                    wmma::load_matrix_sync(bf, v_sm + (ks * 16) * A5_QD + d0, A5_QD);
                    wmma::mma_sync(acc[t], af, bf, acc[t]);
                }
            }
        }
        __syncthreads();
    }

    // ---- 正規化前の acc を書き出す ---------------------------------------
    // 行数は常に BQ の倍数 (att はホストが BQ 倍数まで確保する) なので、v4 の
    // 端数用の staging (stg) は要らない。
    {
        const int r0 = i0 + mt * 16;
        for (int t = 0; t < 8; ++t) {
            const int d0 = h * dh + nd * 128 + t * 16;
            wmma::store_matrix_sync(
                att + (size_t)r0 * qd + d0, acc[t], qd, wmma::mem_row_major);
        }
    }
    __syncthreads();

    // ---- 1/l を掛ける (1 スレッドが 1 次元を 80 行ぶん) --------------------
    // 行ごとの係数を配列に持つと 80 レジスタを常時生かすことになるので、
    // 1 行ずつ読んで掛ける (acc のフラグメントと同居させる)。
    if (tid < dh) {
        for (int r = 0; r < A5_BQ; ++r) {
            const int i = i0 + r;
            const float l = lst_sm[r];
            const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
            att[(size_t)i * qd + h * dh + tid] *= inv;
        }
    }
}
