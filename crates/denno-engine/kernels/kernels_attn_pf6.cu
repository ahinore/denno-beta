// denno CUDA prefill attention v6 (task 3876) — v4 の K/V タイル読みを**連結**にした版。
//
// PTX へのコンパイル (build_ptx.sh の `attn_pf6`、compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 -fmad=false kernels_attn_pf6.cu -o kernels_attn_pf6.ptx
//
// ---- なぜ v6 が要るか (lab t3876c の ncu、`dno_attention_prefill4` 24x30) -----
//  L2 ヒット 93.2% / DRAM 4.2% / L1/TEX 49.1% / SM 42.5% / 占有 16.6% (1 block/SM)。
//  DRAM は空いているので帯域ではなく **L1 のセクタ効率**が壁。ncu は
//  「全セクタの 71% が過剰 (70,020,096 本)」と出した。原因は K/V タイルの読みで、
//  v4 は 1 スレッドが 32 要素 (64 B) 飛びに 8 バイトを 8 回読むため、1 warp が
//  4 キー行 x 8 チャンクに散り、128 B セクタの 1/4 しか使えていない。
//
//  そこで v6 は **1 warp = 1 キー行**にし、32 lane が 16 B ずつ連結に読む
//  (8 warp x 4 回 = 32 キー)。smem へは同じ値が同じ並びで入るので、数値は v4 と
//  1 ビットも変わらない (丸めもしない)。
//
//  併せて lab t3876b で試した 80 行ブロック (v5, DENNO_PF_ATTN_BQ80) は
//  full 段 544.2 -> 547.0 ms で **効かなかった** (DRAM 4% なので K/V の本数を
//  20% 減らしても壁が動かない)。v6 は行数を v4 の 64 のままにする。
//

#include <mma.h>
#include <cuda_bf16.h>

// タイル (値の行にコメントを付けないこと。kernel_invariants が読む)。
#define A6_BQ 64
#define A6_BK 32
#define A6_QD 264
#define A6_PD 40
#define A6_THREADS 256
#define A6_SMEM_BYTES 89600
#define A6_CONV_THREADS 256

// exp2f 用の定数 (kernels_elem.cu の LOG2E_F と同じ値)。
#define A6_LOG2E 1.4426950408889634f

// 4 個の f32 を bf16 4 個 (8 B) にして書く。
__device__ __forceinline__ void dno_a6_store4(__nv_bfloat16 *dst, const float *v)
{
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    unsigned int t0 = *reinterpret_cast<unsigned int *>(&a);
    unsigned int t1 = *reinterpret_cast<unsigned int *>(&b);
    *reinterpret_cast<uint2 *>(dst) = make_uint2(t0, t1);
}

// f32 の K/V の行 [r0, r0+n) を bf16 へ落とす (丸めは __floats2bfloat162_rn =
// v3 が smem へ書いていたのと同じ)。1 スレッド = 4 要素。
extern "C" __global__ void dno_kv_f32_to_bf16(
    const float *__restrict__ k,   // [t_total, kv_dim]
    const float *__restrict__ v,   // [t_total, kv_dim]
    __nv_bfloat16 *__restrict__ kb,
    __nv_bfloat16 *__restrict__ vb,
    int r0, int n, int kv_dim)
{
    const long long base = (long long)r0 * kv_dim;
    const long long total = (long long)n * kv_dim;
    const long long step = (long long)gridDim.x * blockDim.x * 4;
    for (long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
         i < total;
         i += step) {
        const float4 kx = *reinterpret_cast<const float4 *>(k + base + i);
        const float4 vx = *reinterpret_cast<const float4 *>(v + base + i);
        const float kf[4] = {kx.x, kx.y, kx.z, kx.w};
        const float vf[4] = {vx.x, vx.y, vx.z, vx.w};
        dno_a6_store4(kb + base + i, kf);
        dno_a6_store4(vb + base + i, vf);
    }
}

extern "C" __global__ void dno_attention_prefill6(
    const float *__restrict__ q,          // [n, heads*dh]
    const __nv_bfloat16 *__restrict__ kc, // [t_total, kv_dim] bf16
    const __nv_bfloat16 *__restrict__ vc, // [t_total, kv_dim] bf16
    float *__restrict__ att,              // [n, heads*dh]
    int heads, int n, int pos0, int kv_dim, int t_total, int group, int dh,
    float scale)
{
    extern __shared__ __align__(32) unsigned char sh_raw[];
    __nv_bfloat16 *q_sm = reinterpret_cast<__nv_bfloat16 *>(sh_raw);
    __nv_bfloat16 *k_sm = q_sm + A6_BQ * A6_QD;
    __nv_bfloat16 *v_sm = k_sm + A6_BK * A6_QD;
    __nv_bfloat16 *p_sm = v_sm + A6_BK * A6_QD;
    float *s_sm = reinterpret_cast<float *>(p_sm + A6_BQ * A6_PD);
    float *m0_sm = s_sm + A6_BQ * A6_BK;
    float *lst_sm = m0_sm + A6_BQ;
    float *stg = lst_sm + A6_BQ;   // 8 warp x 256 f32

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // グリッドは (head, クエリブロック)。クエリブロックは重い方から。
    const int h = blockIdx.x;
    const int nb = gridDim.y;
    const int i0 = (nb - 1 - (int)blockIdx.y) * A6_BQ;
    const int qd = heads * dh;
    const int kh_off = (h / group) * dh;
    // このブロックが見る必要のある最大キー (行ごとの causal 界の最大)
    const int jend = min(t_total, pos0 + i0 + A6_BQ);

    // ---- Q の bf16 化 (1 回だけ) ------------------------------------------
    {
        const int r = tid >> 2;             // 0..63
        const int qd0 = (tid & 3) * 64;     // 0, 64, 128, 192
        const int i = i0 + r;
        __nv_bfloat16 *dst = q_sm + r * A6_QD + qd0;
        if (i < n) {
            const float *src = q + (size_t)i * heads * dh + (size_t)h * dh + qd0;
#pragma unroll
            for (int blk = 0; blk < 16; ++blk) {
                const float4 x = *reinterpret_cast<const float4 *>(src + 4 * blk);
                const float v[4] = {x.x, x.y, x.z, x.w};
                dno_a6_store4(dst + 4 * blk, v);
            }
        } else {
#pragma unroll
            for (int u = 0; u < 32; ++u) {
                *reinterpret_cast<uint2 *>(dst + 2 * u) = make_uint2(0u, 0u);
            }
        }
    }
    if (tid < A6_BQ) {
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

    for (int j0 = 0; j0 < jend; j0 += A6_BK) {
        // ---- K (bf16) と V (bf16) のタイルを読む --------------------------
        // v6: 1 warp = 1 キー行 (32 lane x 8 bf16 = 512 B = 1 行) の**連結**読み。
        // v4 は 1 スレッドが 32 要素 (64 B) 飛びに 8 バイトを 8 回読んでいたので、
        // 1 warp が 4 キー行 x 8 チャンクに散り、128 B セクタの 1/4 しか使えて
        // いなかった (lab t3876c の ncu: 全セクタの 71% が過剰、L1/TEX 49%)。
        // ここでは warp が 1 行 512 B を 16 B x 32 lane で読む (セクタ 100%)。
        // 8 warp x 4 回で 32 キーを覆う。値も smem の並びも v4 と同一。
#pragma unroll
        for (int pass = 0; pass < (A6_BK >> 3); ++pass) {
            const int jl = (tid >> 5) + pass * 8;   // 0..31 (タイル内のキー)
            const int dd = (tid & 31) * 8;          // 0, 8, ..., 248 (bf16)
            const int j = j0 + jl;
            __nv_bfloat16 *kd = k_sm + jl * A6_QD + dd;
            __nv_bfloat16 *vd = v_sm + jl * A6_QD + dd;
            if (j < t_total) {
                const __nv_bfloat16 *ksrc = kc + (size_t)j * kv_dim + kh_off + dd;
                const __nv_bfloat16 *vsrc = vc + (size_t)j * kv_dim + kh_off + dd;
                *reinterpret_cast<uint4 *>(kd) = *reinterpret_cast<const uint4 *>(ksrc);
                *reinterpret_cast<uint4 *>(vd) = *reinterpret_cast<const uint4 *>(vsrc);
            } else {
                *reinterpret_cast<uint4 *>(kd) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(vd) = make_uint4(0u, 0u, 0u, 0u);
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
                wmma::load_matrix_sync(af, q_sm + (mt * 16) * A6_QD + kk * 16, A6_QD);
                wmma::load_matrix_sync(bf, k_sm + (nt * 16) * A6_QD + kk * 16, A6_QD);
                wmma::mma_sync(sp, af, bf, sp);
            }
            wmma::store_matrix_sync(
                s_sm + (mt * 16) * A6_BK + nt * 16, sp, A6_BK, wmma::mem_row_major);
        }
        __syncthreads();

        // ---- マスク + scale (無効 pair は -inf) -----------------------------
        for (int idx = tid; idx < A6_BQ * A6_BK; idx += A6_THREADS) {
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
            if (tid < A6_BQ) {
                float mx = -INFINITY;
                for (int kk = 0; kk < A6_BK; ++kk) mx = fmaxf(mx, s_sm[tid * A6_BK + kk]);
                // 全滅 (行が範囲外) のときは 0 を基準にする (-inf - 0 → exp 0)。
                m0_sm[tid] = (mx > -INFINITY) ? mx : 0.0f;
            }
            __syncthreads();
        }

        // ---- p = exp2((s - m0) * log2e) を bf16 で書く ----------------------
        for (int idx = tid; idx < A6_BQ * A6_BK; idx += A6_THREADS) {
            const int r = idx >> 5;
            const float p = exp2f((s_sm[idx] - m0_sm[r]) * A6_LOG2E);
            p_sm[r * A6_PD + (idx & 31)] = __float2bfloat16_rn(p);
        }
        __syncthreads();

        // ---- l の更新 (owner = thread r) と PV (bf16 mma) を並べて回す ------
        {
            if (tid < A6_BQ) {
                float l = lst_sm[tid];
                for (int kk = 0; kk < A6_BK; ++kk) {
                    l += __bfloat162float(p_sm[tid * A6_PD + kk]);
                }
                lst_sm[tid] = l;
            }
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
#pragma unroll
            for (int ks = 0; ks < (A6_BK >> 4); ++ks) {
                wmma::load_matrix_sync(af, p_sm + (mt * 16) * A6_PD + ks * 16, A6_PD);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int d0 = nd * 128 + t * 16;
                    wmma::load_matrix_sync(bf, v_sm + (ks * 16) * A6_QD + d0, A6_QD);
                    wmma::mma_sync(acc[t], af, bf, acc[t]);
                }
            }
        }
        __syncthreads();
    }

    // ---- 正規化前の acc を書き出す ---------------------------------------
    // 1/l を掛けるのは、書いた後にもう 1 パス (行ごとの係数は smem にしか無い)。
    {
        const int r0 = i0 + mt * 16;
        const bool full = (r0 + 16 <= n);
        for (int t = 0; t < 8; ++t) {
            const int d0 = h * dh + nd * 128 + t * 16;
            if (full) {
                wmma::store_matrix_sync(
                    att + (size_t)r0 * qd + d0, acc[t], qd, wmma::mem_row_major);
            } else {
                float *st = stg + warp * 256;
                wmma::store_matrix_sync(st, acc[t], 16, wmma::mem_row_major);
                __syncwarp();
                for (int e = lane; e < 256; e += 32) {
                    const int i = r0 + (e >> 4);
                    if (i < n) {
                        att[(size_t)i * qd + d0 + (e & 15)] = st[e];
                    }
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();

    // ---- 1/l を掛ける (1 スレッドが 1 次元を 64 行ぶん) --------------------
    // 行ごとの係数を配列に持つと 64 レジスタを常時生かすことになるので、
    // 1 行ずつ読んで掛ける (acc のフラグメントと同居させる)。
    for (int r = 0; r < A6_BQ; ++r) {
        const int i = i0 + r;
        if (i < n) {
            const float l = lst_sm[r];
            const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
            att[(size_t)i * qd + h * dh + tid] *= inv;
        }
    }
}
