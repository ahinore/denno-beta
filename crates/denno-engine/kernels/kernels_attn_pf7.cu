// denno CUDA prefill attention v7 (task 4236) — v6 と**同じ値**を出す版で、
// タイル内の同期と共有メモリの往復だけを削ったもの。
//
// PTX へのコンパイル (build_ptx.sh の `attn_pf7`、compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 -fmad=false kernels_attn_pf7.cu -o kernels_attn_pf7.ptx
//
// ---- なぜ v7 が要るか (lab t3916a の ncu、`dno_attention_prefill6` 24x30) -----
//  占有 16.7% (8 warp/SM、2 warp/scheduler)、レジスタ 136/thread、smem 89.6 KB で
//  1 block/SM。SM 47.8% / L1 49.7% / DRAM 4.9% で、ncu は「latency 律速」と
//  「共有メモリの余剰 wavefront 15% (推定 14.8%)」を出した。
//
//  ただし lab t4236a で 512 スレッド (16 warp) 版を実測したところ、14k の
//  `full` 段の gpu_busy が 485.5 -> 506.2 ms (+4.3%) で**負け**だった
//  (1 block/SM のまま warp だけ増やすと、QK を kk で割った分の部分和 smem と
//  バリアの費用が勝つ)。そこで v7 は**スレッド数も値も v6 のまま**にして、
//  タイル内の無駄だけを消す:
//
//   1. mask と exp2 を 1 パスに融合する (v6 は s_sm へ書いて読み直していた)。
//   2. 行最大 m0 を smem でなくレジスタに持つ。行 r の m0 を決める warp と
//      exp を回す warp が同じ (warp + 8k) なので、__syncthreads ではなく
//      __syncwarp で足りる。v6 は最初のタイルで 2 回多くバリアを打っていた。
//   3. 書き出しは acc を smem (s_sm の領域) に落として 1/l を掛けてから
//      global へ書く。v6 は global へ書いた後に 64 行 x 全次元を読み直して
//      掛け直していた (block あたり 2 x 64 x 256 x 4 B の往復)。
//   4. s_sm の行ストライドを 32 -> 36 float にする (32 は全行が同じ bank から
//      始まり、mma の store が 8 行 1 組で衝突する)。
//
//  値は v6 と 1 ビットも変わらない (行最大は fmax なので順序に依らず、l は
//  v6 と同じ順の逐次和、1/l は smem 経由で同じ 1 回の丸め)。ゲート
//  `DENNO_PF_ATTN7` で v6 へ切り戻せる。

#include <mma.h>
#include <cuda_bf16.h>

// タイル (値の行にコメントを付けないこと。kernel_invariants が読む)。
#define A7_BQ 64
#define A7_BK 32
#define A7_QD 264
#define A7_PD 40
#define A7_SS 36
#define A7_THREADS 256
#define A7_SMEM_BYTES 82176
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

extern "C" __global__ void dno_attention_prefill7(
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
    __nv_bfloat16 *p_sm = reinterpret_cast<__nv_bfloat16 *>(s_sm + A7_BQ * A7_SS);
    float *lst_sm = reinterpret_cast<float *>(p_sm + A7_BQ * A7_PD);
    // 書き出し用の staging。ループの後では s_sm は死んでいるので
    // その領域 (9,216 B) を 8 warp x 256 f32 = 8,192 B で使い回す。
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

    // ---- Q の bf16 化 (1 回だけ) ------------------------------------------
    {
        const int r = tid >> 2;             // 0..63
        const int qd0 = (tid & 3) * 64;     // 0, 64, 128, 192
        const int i = i0 + r;
        __nv_bfloat16 *dst = q_sm + r * A7_QD + qd0;
        if (i < n) {
            const float *src = q + (size_t)i * heads * dh + (size_t)h * dh + qd0;
#pragma unroll
            for (int blk = 0; blk < 16; ++blk) {
                const float4 x = *reinterpret_cast<const float4 *>(src + 4 * blk);
                const float v[4] = {x.x, x.y, x.z, x.w};
                dno_a7_store4(dst + 4 * blk, v);
            }
        } else {
#pragma unroll
            for (int u = 0; u < 32; ++u) {
                *reinterpret_cast<uint2 *>(dst + 2 * u) = make_uint2(0u, 0u);
            }
        }
    }
    if (tid < A7_BQ) lst_sm[tid] = 0.0f;
    __syncthreads();

    using namespace nvcuda;

    // PV のアキュムレータ: ワープ w が行 (w>>1)*16 の 16 行 x 次元 (w&1)*128 の
    // 8 タイル (16x16) を持つ。行ごとの再スケールが無いので mma のまま使える。
    const int mt = warp >> 1;
    const int nd = warp & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) wmma::fill_fragment(acc[t], 0.0f);

    // 行 r = warp + 8k (k=0..7) の基準最大。最初のタイルで 1 回だけ決める。
    float m0r[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) m0r[k] = 0.0f;

    for (int j0 = 0; j0 < jend; j0 += A7_BK) {
        // ---- K (bf16) と V (bf16) のタイルを読む --------------------------
        // 1 warp = 1 キー行 (32 lane x 8 bf16 = 512 B)。8 warp x 4 回で 32 キー。
#pragma unroll
        for (int pass = 0; pass < (A7_BK >> 3); ++pass) {
            const int jl = warp + pass * 8;         // 0..31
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
            const int nt = warp & 1;    // 0..1  (16 キータイル)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sp;
            wmma::fill_fragment(sp, 0.0f);
            for (int kk = 0; kk < (dh >> 4); ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                wmma::load_matrix_sync(af, q_sm + (mt * 16) * A7_QD + kk * 16, A7_QD);
                wmma::load_matrix_sync(bf, k_sm + (nt * 16) * A7_QD + kk * 16, A7_QD);
                wmma::mma_sync(sp, af, bf, sp);
            }
            wmma::store_matrix_sync(
                s_sm + (mt * 16) * A7_SS + nt * 16, sp, A7_SS, wmma::mem_row_major);
        }
        __syncthreads();

        // ---- mask + scale + exp2 (行最大は最初のタイルで 1 回だけ) ---------
        // 1 warp は行 warp + 8k (k=0..7) の 32 キーを lane で持つ。行最大を
        // 決める warp と exp を回す warp が同じなので、同期は warp 内で足りる。
        if (j0 == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = warp + k * 8;
                const int i = i0 + r;
                const int j = j0 + lane;
                const int si = r * A7_SS + lane;
                float s = s_sm[si];
                if (i < n && j < t_total && j <= pos0 + i) {
                    s = s * scale;
                } else {
                    s = -INFINITY;
                }
                s_sm[si] = s;
            }
            __syncwarp();
            // 行最大 (32 キー) は同じ warp が持っているので shfl だけで足りる。
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = warp + k * 8;
                float mx = s_sm[r * A7_SS + lane];
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                }
                // 全滅 (行が範囲外) のときは 0 を基準にする (-inf - 0 → exp 0)。
                m0r[k] = (mx > -INFINITY) ? mx : 0.0f;
            }
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = warp + k * 8;
                const int si = r * A7_SS + lane;
                const float p = exp2f((s_sm[si] - m0r[k]) * A7_LOG2E);
                p_sm[r * A7_PD + lane] = __float2bfloat16_rn(p);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = warp + k * 8;
                const int i = i0 + r;
                const int j = j0 + lane;
                float s = s_sm[r * A7_SS + lane];
                if (i < n && j < t_total && j <= pos0 + i) {
                    s = s * scale;
                } else {
                    s = -INFINITY;
                }
                const float p = exp2f((s - m0r[k]) * A7_LOG2E);
                p_sm[r * A7_PD + lane] = __float2bfloat16_rn(p);
            }
        }
        __syncthreads();

        // ---- l の更新 (owner = thread r) と PV (bf16 mma) を並べて回す ------
        {
            if (tid < A7_BQ) {
                float l = lst_sm[tid];
                for (int kk = 0; kk < A7_BK; ++kk) {
                    l += __bfloat162float(p_sm[tid * A7_PD + kk]);
                }
                lst_sm[tid] = l;
            }
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
#pragma unroll
            for (int ks = 0; ks < (A7_BK >> 4); ++ks) {
                wmma::load_matrix_sync(af, p_sm + (mt * 16) * A7_PD + ks * 16, A7_PD);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int d0 = nd * 128 + t * 16;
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
    // v6 は global へ書いた後で 64 行 x 全次元を読み直して掛け直していた。
    {
        const int r0 = i0 + mt * 16;
        float *st = stg + warp * 256;
        for (int t = 0; t < 8; ++t) {
            const int d0 = h * dh + nd * 128 + t * 16;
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
