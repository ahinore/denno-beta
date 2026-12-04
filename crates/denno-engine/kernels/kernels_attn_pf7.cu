// denno CUDA prefill attention v7 (task 4236) — v6 と同じ値の並び (bf16 mma +
// 最初のタイルの行最大を基準にする方式) のまま、**占有**と**共有メモリの衝突**を直した版。
//
// PTX へのコンパイル (build_ptx.sh の `attn_pf7`、compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 -fmad=false kernels_attn_pf7.cu -o kernels_attn_pf7.ptx
//
// ---- なぜ v7 が要るか (lab t3916a の ncu、`dno_attention_prefill6` 24x30) -----
//  占有 16.7% (8 warp/SM、2 warp/scheduler)、レジスタ 136/thread と smem 89.6 KB で
//  1 block/SM。SM 47.8% / L1 49.7% / DRAM 4.9% で、ncu は「latency 律速、占有で
//  83% 改善余地」と「共有メモリの余剰 wavefront 15% (推定 14.8%)」を出した。
//  実行は 4.24 wave で、末尾の半端 wave が最大 20%。
//
//  そこで v7 は:
//   1. **512 スレッド (16 warp)**。1 block/SM のまま warp 数を 2 倍にし、
//      scheduler あたり 4 warp にする。PV のアキュムレータは 1 warp 4 タイル
//      (acc[4]) に減らし、`__launch_bounds__(512, 1)` で 128 レジスタに収める。
//   2. QK^T は 8 タイルを 16 warp で **kk の半分ずつ**受ける (8 段の mma 連鎖)。
//      部分和は s_sm / s2_sm に分けて書き、mask の段で足す。
//   3. s_sm の行ストライドを 32 -> 36 float にして mma の store の bank 衝突を
//      2 行 1 組まで落とす (32 は全行が同じ bank から始まる)。
//   4. mask と exp2 を 1 パスに融合し、行最大 m0 は smem でなく**レジスタ**に持つ
//      (行 r の m0 を書く warp と exp を回す warp が同じ = warp + 16k)。同期は
//      warp 内で足りるので __syncthreads が 1 タイル 6 回 -> 4 回になる。
//   5. l の加算は warp の butterfly 和 (1 warp が 4 行)。v6 は 64 スレッドが
//      32 要素を順に足していた。
//   6. 書き出しは acc を smem (s_sm/s2_sm の領域) に落として 1/l を掛けてから
//      global へ書く。v6 は global へ書いた後で 64 行 x 全次元を読み直して
//      掛け直していた (block あたり 2 x 64 x 256 x 4 B の往復)。
//
//  丸め順は v6 と変わる (QK の kk 分割と l の木和) が、値の作り方
//  (最初のタイルの行最大を基準、causal は j <= pos0 + i、p は bf16) は同じ。
//  ゲート `DENNO_PF_ATTN7` で切り戻せる。

#include <mma.h>
#include <cuda_bf16.h>

// タイル (値の行にコメントを付けないこと。kernel_invariants が読む)。
#define A7_BQ 64
#define A7_BK 32
#define A7_QD 264
#define A7_PD 40
#define A7_SS 36
#define A7_THREADS 512
#define A7_SMEM_BYTES 91392
#define A7_LOG2E 1.4426950408889634f

// 4 個の f32 を bf16 4 個 (8 B) にして書く (v6 と同じ丸め)。
__device__ __forceinline__ void dno_a7_store4(__nv_bfloat16 *dst, const float *v)
{
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    unsigned int t0 = *reinterpret_cast<unsigned int *>(&a);
    unsigned int t1 = *reinterpret_cast<unsigned int *>(&b);
    *reinterpret_cast<uint2 *>(dst) = make_uint2(t0, t1);
}

extern "C" __global__ void __launch_bounds__(A7_THREADS, 1)
dno_attention_prefill7(
    const float *__restrict__ q,          // [n, heads*dh]
    const __nv_bfloat16 *__restrict__ kc, // [t_total, kv_dim] bf16
    const __nv_bfloat16 *__restrict__ vc, // [t_total, kv_dim] bf16
    float *__restrict__ att,              // [n, heads*dh]
    int heads, int n, int pos0, int kv_dim, int t_total, int group, int dh,
    float scale)
{
    extern __shared__ __align__(32) unsigned char sh_raw[];
    __nv_bfloat16 *q_sm = reinterpret_cast<__nv_bfloat16 *>(sh_raw);
    __nv_bfloat16 *k_sm = q_sm + A7_BQ * A7_QD;
    __nv_bfloat16 *v_sm = k_sm + A7_BK * A7_QD;
    float *s_sm = reinterpret_cast<float *>(v_sm + A7_BK * A7_QD);
    float *s2_sm = s_sm + A7_BQ * A7_SS;
    __nv_bfloat16 *p_sm = reinterpret_cast<__nv_bfloat16 *>(s2_sm + A7_BQ * A7_SS);
    float *lst_sm = reinterpret_cast<float *>(p_sm + A7_BQ * A7_PD);
    // 書き出し用の staging。ループの後では s_sm / s2_sm は死んでいるので
    // その領域 (36,864 B) を 16 warp x 256 f32 = 16,384 B で使い回す。
    float *stg = s_sm;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // グリッドは (head, クエリブロック)。クエリブロックは重い方から。
    const int h = blockIdx.x;
    const int nb = gridDim.y;
    const int i0 = (nb - 1 - (int)blockIdx.y) * A7_BQ;
    const int qd = heads * dh;
    const int kh_off = (h / group) * dh;
    // このブロックが見る必要のある最大キー (行ごとの causal 界の最大)
    const int jend = min(t_total, pos0 + i0 + A7_BQ);

    // ---- Q の bf16 化 (1 回だけ)。1 スレッド = 1 行の 32 次元 ----------------
    {
        const int r = tid >> 3;             // 0..63
        const int qd0 = (tid & 7) * 32;     // 0, 32, ..., 224
        const int i = i0 + r;
        __nv_bfloat16 *dst = q_sm + r * A7_QD + qd0;
        if (i < n) {
            const float *src = q + (size_t)i * heads * dh + (size_t)h * dh + qd0;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const float4 x = *reinterpret_cast<const float4 *>(src + 4 * blk);
                const float v[4] = {x.x, x.y, x.z, x.w};
                dno_a7_store4(dst + 4 * blk, v);
            }
        } else {
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                *reinterpret_cast<uint2 *>(dst + 2 * u) = make_uint2(0u, 0u);
            }
        }
    }
    if (tid < A7_BQ) lst_sm[tid] = 0.0f;
    __syncthreads();

    using namespace nvcuda;

    // PV のアキュムレータ: 1 warp が 16 行 (mt) x 4 次元タイル (nd0 + 4t)。
    const int mt = warp >> 2;          // 0..3
    const int nd0 = warp & 3;          // 0..3
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) wmma::fill_fragment(acc[t], 0.0f);

    // QK^T: 8 タイル (4 行 x 2 キー) を 16 warp で kk の半分ずつ。
    const int qk_tile = warp >> 1;     // 0..7
    const int qk_half = warp & 1;      // 0..1
    const int qk_row = qk_tile >> 1;   // 0..3  (16 行タイル)
    const int qk_key = qk_tile & 1;    // 0..1  (16 キータイル)

    // 行 r = warp + 16k (k=0..3) の基準最大。最初のタイルで 1 回だけ決める。
    float m0r[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int j0 = 0; j0 < jend; j0 += A7_BK) {
        // ---- K (bf16) と V (bf16) のタイルを読む --------------------------
        // 1 warp = 1 キー行 (32 lane x 8 bf16 = 512 B)。16 warp x 2 回で 32 キー。
#pragma unroll
        for (int pass = 0; pass < (A7_BK >> 4); ++pass) {
            const int jl = warp + pass * 16;        // 0..31
            const int dd = lane * 8;                // 0, 8, ..., 248 (bf16)
            const int j = j0 + jl;
            __nv_bfloat16 *kd = k_sm + jl * A7_QD + dd;
            __nv_bfloat16 *vd = v_sm + jl * A7_QD + dd;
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
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sp;
            wmma::fill_fragment(sp, 0.0f);
            const int kk0 = qk_half * (dh >> 5);        // dh/32 = 8
            const int kk1 = kk0 + (dh >> 5);
            for (int kk = kk0; kk < kk1; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                wmma::load_matrix_sync(af, q_sm + (qk_row * 16) * A7_QD + kk * 16, A7_QD);
                wmma::load_matrix_sync(bf, k_sm + (qk_key * 16) * A7_QD + kk * 16, A7_QD);
                wmma::mma_sync(sp, af, bf, sp);
            }
            float *dst = (qk_half == 0 ? s_sm : s2_sm)
                       + (qk_row * 16) * A7_SS + qk_key * 16;
            wmma::store_matrix_sync(dst, sp, A7_SS, wmma::mem_row_major);
        }
        __syncthreads();

        // ---- mask + scale (+ 最初のタイルだけ行最大) -----------------------
        // 1 warp は行 warp + 16k (k=0..3) の 32 キーを lane で持つ。
        if (j0 == 0) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = warp + it * 16;
                const int i = i0 + r;
                const int j = j0 + lane;
                const int si = r * A7_SS + lane;
                float s = s_sm[si] + s2_sm[si];
                if (i < n && j < t_total && j <= pos0 + i) {
                    s = s * scale;
                } else {
                    s = -INFINITY;
                }
                s_sm[si] = s;
            }
            __syncwarp();
            // 行最大は同じ warp が持っているので shfl だけで足りる。
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = warp + it * 16;
                float mx = s_sm[r * A7_SS + lane];
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                }
                // 全滅 (行が範囲外) のときは 0 を基準にする (-inf - 0 → exp 0)。
                m0r[it] = (mx > -INFINITY) ? mx : 0.0f;
            }
            __syncwarp();
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = warp + it * 16;
                const int si = r * A7_SS + lane;
                const float p = exp2f((s_sm[si] - m0r[it]) * A7_LOG2E);
                p_sm[r * A7_PD + lane] = __float2bfloat16_rn(p);
            }
        } else {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = warp + it * 16;
                const int i = i0 + r;
                const int j = j0 + lane;
                const int si = r * A7_SS + lane;
                float s = s_sm[si] + s2_sm[si];
                if (i < n && j < t_total && j <= pos0 + i) {
                    s = s * scale;
                } else {
                    s = -INFINITY;
                }
                const float p = exp2f((s - m0r[it]) * A7_LOG2E);
                p_sm[r * A7_PD + lane] = __float2bfloat16_rn(p);
            }
        }
        __syncthreads();

        // ---- l の更新 (warp が 4 行) と PV (bf16 mma) を並べて回す ----------
        {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int r = warp + it * 16;
                float x = __bfloat162float(p_sm[r * A7_PD + lane]);
                for (int off = 16; off > 0; off >>= 1) {
                    x += __shfl_xor_sync(0xffffffffu, x, off);
                }
                if (lane == 0) lst_sm[r] += x;
            }
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
#pragma unroll
            for (int ks = 0; ks < (A7_BK >> 4); ++ks) {
                wmma::load_matrix_sync(af, p_sm + (mt * 16) * A7_PD + ks * 16, A7_PD);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int d0 = (nd0 + 4 * t) * 16;
                    wmma::load_matrix_sync(bf, v_sm + (ks * 16) * A7_QD + d0, A7_QD);
                    wmma::mma_sync(acc[t], af, bf, acc[t]);
                }
            }
        }
        __syncthreads();
    }

    // ---- 1/l を lst_sm に置き換える --------------------------------------
    if (tid < A7_BQ) {
        const float l = lst_sm[tid];
        lst_sm[tid] = (l > 0.0f) ? 1.0f / l : 0.0f;
    }
    __syncthreads();

    // ---- acc を smem に落とし、1/l を掛けて global へ ----------------------
    {
        const int r0 = i0 + mt * 16;
        float *st = stg + warp * 256;
        for (int t = 0; t < 4; ++t) {
            const int d0 = h * dh + (nd0 + 4 * t) * 16;
            wmma::store_matrix_sync(st, acc[t], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int i = r0 + (e >> 4);
                if (i < n) {
                    att[(size_t)i * qd + d0 + (e & 15)] =
                        st[e] * lst_sm[mt * 16 + (e >> 4)];
                }
            }
            __syncwarp();
        }
    }
}
