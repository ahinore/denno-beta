// task 642: decode の full attention (flash decoding) 第 3 版の **bf16 K/V 版**。
//
// PTX へのコンパイル (build_ptx.sh の `attn_dec6`):
//
//   nvcc -ptx -arch=compute_75 -O3 -fmad=false kernels_attn_dec6.cu -o kernels_attn_dec6.ptx
//
// ---- なぜ要るか --------------------------------------------------------------
//  decode の KV ミラーは f32 で持っていて (`q4_attn_mirror_prepare`)、
//  `dno_attn_flashdec_t2` は 1 トークンごとに履歴全体の K/V を f32 で読む。
//  14,018 トークン x 512 次元 x 4 B x 2 (K/V) x 12 層 = 689 MB / トークン。
//  ミラーを bf16 にすると読みがちょうど半分になる。
//
// ---- 第 3 版 (`kernels_attn_dec5.cu`) との違い (これだけ) --------------------
//  - 引数 `kc` / `vc` が `const __nv_bfloat16 *`。
//  - タイルの協調ロードが **8 要素 (16 B) 単位** (uint4 x 1) になる。f32 版は
//    4 要素 (float4) 単位なので、ロード命令の本数も半分になる。
//    グローバルから読んだ bf16 を f32 に直してから smem へ書くので、**smem の
//    レイアウトは第 3 版と同一** (f32)。
//  - それ以外 (分割・部分和・縮約順・acc の更新列・書き出し) は第 3 版と同一。
//    よって **bf16 に丸めた K/V を与えたときの値は第 3 版と 1 ビットも変わらない**
//    (bf16 の値は f32 へ厳密に戻るため)。
//
// ---- 前提 --------------------------------------------------------------------
//  - q は [heads * dh] の f32 (rope 済み)
//  - kc / vc は [t_total, kv_dim] の **bf16** (ホストが f32 のミラーから作る)
//  - dh は 8 の倍数、kv_dim は 8 の倍数 (16 B 整列)。ホストが検査する。
//  - 引数は第 3 版と同じ 12 本。
//
// ---- 同じファイルの補助カーネル ----------------------------------------------
//  `dno_kv_f32_to_bf16_d`: f32 の K/V (行 [r0, r0+n)) を bf16 へ落とす。
//  丸めは `__floats2bfloat162_rn` (= prefill v4 が使っているのと同じ)。
//  `kernels_attn_pf4.cu` の同名カーネルと演算は同じだが、decode 側の PTX を
//  単独で持つために別名で置く (prefill のゲートに依存させない)。

#include <cstdint>
#include <cuda_bf16.h>

#ifndef DNO_FDT_MAXB
// 1 lane が 4 要素ずつ担当するので、1 巡で 128 要素。dh <= DNO_FDT_MAXB * 128。
#define DNO_FDT_MAXB 4
#endif

#define DNO_FDT_LOG2E 1.4426950408889634f

// 4 個の f32 を bf16 4 個 (8 B) にして書く (prefill v4 と同じ丸め)。
__device__ __forceinline__ void dno_dec6_store4(__nv_bfloat16 *dst, const float *v)
{
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    unsigned int t0 = *reinterpret_cast<unsigned int *>(&a);
    unsigned int t1 = *reinterpret_cast<unsigned int *>(&b);
    *reinterpret_cast<uint2 *>(dst) = make_uint2(t0, t1);
}

// f32 の K/V の行 [r0, r0+n) を bf16 へ落とす。1 スレッド = 4 要素。
extern "C" __global__ void dno_kv_f32_to_bf16_d(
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
        dno_dec6_store4(kb + base + i, kf);
        dno_dec6_store4(vb + base + i, vf);
    }
}

// acc を corr 倍してから p * v を足す (第 3 版と同一)。
__device__ __forceinline__ void dno_dec6_acc_scale(float4 *acc, const float *vrow,
                                                   int lane, int dh, float corr,
                                                   float p) {
#pragma unroll
    for (int b = 0; b < DNO_FDT_MAXB; ++b) {
        const int i = b * 128 + lane * 4;
        if (i < dh) {
            const float4 y = *reinterpret_cast<const float4 *>(vrow + i);
            acc[b].x = acc[b].x * corr + p * y.x;
            acc[b].y = acc[b].y * corr + p * y.y;
            acc[b].z = acc[b].z * corr + p * y.z;
            acc[b].w = acc[b].w * corr + p * y.w;
        }
    }
}

// corr = 1 のときの acc 更新 (第 3 版と同一)。
__device__ __forceinline__ void dno_dec6_acc_add(float4 *acc, const float *vrow,
                                                 int lane, int dh, float p) {
#pragma unroll
    for (int b = 0; b < DNO_FDT_MAXB; ++b) {
        const int i = b * 128 + lane * 4;
        if (i < dh) {
            const float4 y = *reinterpret_cast<const float4 *>(vrow + i);
            acc[b].x = acc[b].x + p * y.x;
            acc[b].y = acc[b].y + p * y.y;
            acc[b].z = acc[b].z + p * y.z;
            acc[b].w = acc[b].w + p * y.w;
        }
    }
}

// decode の 1 トークンぶん attention の部分和 (bf16 K/V 版)。
//   q     [heads * dh]      (q head 順、rope 済み)
//   kc/vc [t_total, kv_dim] (kv_dim = n_kv * dh) **bf16**
//   part  [(n_kv, n_split, group), dh + 2] (先頭 2 要素が m, l)
// grid = (n_split, n_kv) / block = (32 * group) / 動的 smem = 2 * tile * dh * 4 B。
extern "C" __global__ void dno_attn_flashdec_t2b(
    const float *__restrict__ q,          // [heads * dh]
    const __nv_bfloat16 *__restrict__ kc, // [t_total, kv_dim] bf16
    const __nv_bfloat16 *__restrict__ vc, // [t_total, kv_dim] bf16
    float *__restrict__ part,             // [(n_kv, n_split, group), dh + 2]
    int kv_dim, int t_total, int group, int dh, float scale, int n_split,
    int tile,
    // 0 = grid (n_split, n_kv) / 1 = grid (n_kv, n_split)。計算は変わらない。
    int khx) {
    // [tile * dh] が K、その次の [tile * dh] が V (f32。bf16 から直して入れる)。
    extern __shared__ float sh[];
    float *sk = sh;
    float *sv = sh + (size_t)tile * (size_t)dh;

    const int kh = khx ? (int)blockIdx.x : (int)blockIdx.y;  // kv head
    const int sp = khx ? (int)blockIdx.y : (int)blockIdx.x;  // t の分割
    const int hh = threadIdx.x >> 5;  // この kv head を共有する q head (warp)
    const int lane = threadIdx.x & 31;
    const int kh_off = kh * dh;
    const int nthreads = (int)blockDim.x;
    const int dh8 = dh >> 3;  // 1 行の 8 要素グループ数 (dh は 8 の倍数)

    // 固定分割: ホストの `q4_fdec_split` と同じ式 (先頭から chunk 個ずつ)。
    const int chunk = (t_total + n_split - 1) / n_split;
    int jlo = sp * chunk;
    int jhi = jlo + chunk;
    if (jhi > t_total) jhi = t_total;
    if (jlo > t_total) jlo = t_total;

    const int h = kh * group + hh;
    const float *qp = q + (size_t)h * dh;

    float4 qv[DNO_FDT_MAXB];
    float4 acc[DNO_FDT_MAXB];
#pragma unroll
    for (int b = 0; b < DNO_FDT_MAXB; ++b) {
        const int i = b * 128 + lane * 4;
        if (i < dh) {
            qv[b] = *reinterpret_cast<const float4 *>(qp + i);
        } else {
            qv[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        acc[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (int base = jlo; base < jhi; base += tile) {
        int n = jhi - base;
        if (n > tile) n = tile;
        // 協調ロード: bf16 を 8 要素 (16 B) ずつ読み、f32 にして smem へ。
        // f は「タイル内の 8 要素グループ番号」で、row = f / dh8, c8 = f % dh8。
        const int nf8 = n * dh8;
        for (int f = threadIdx.x; f < nf8; f += nthreads) {
            const int row = f / dh8;
            const int c8 = f - row * dh8;
            const size_t src = (size_t)(base + row) * (size_t)kv_dim + (size_t)kh_off +
                               (size_t)c8 * 8;
            const uint4 kx = *reinterpret_cast<const uint4 *>(kc + src);
            const uint4 vx = *reinterpret_cast<const uint4 *>(vc + src);
            const __nv_bfloat162 *k2 = reinterpret_cast<const __nv_bfloat162 *>(&kx);
            const __nv_bfloat162 *v2 = reinterpret_cast<const __nv_bfloat162 *>(&vx);
            const float2 ka0 = __bfloat1622float2(k2[0]);
            const float2 ka1 = __bfloat1622float2(k2[1]);
            const float2 ka2 = __bfloat1622float2(k2[2]);
            const float2 ka3 = __bfloat1622float2(k2[3]);
            const float2 va0 = __bfloat1622float2(v2[0]);
            const float2 va1 = __bfloat1622float2(v2[1]);
            const float2 va2 = __bfloat1622float2(v2[2]);
            const float2 va3 = __bfloat1622float2(v2[3]);
            float4 *kd = reinterpret_cast<float4 *>(sk) + (size_t)f * 2;
            float4 *vd = reinterpret_cast<float4 *>(sv) + (size_t)f * 2;
            kd[0] = make_float4(ka0.x, ka0.y, ka1.x, ka1.y);
            kd[1] = make_float4(ka2.x, ka2.y, ka3.x, ka3.y);
            vd[0] = make_float4(va0.x, va0.y, va1.x, va1.y);
            vd[1] = make_float4(va2.x, va2.y, va3.x, va3.y);
        }
        __syncthreads();
        int j = 0;
        // 2 key ずつ: 内積と縮約を 2 本ずつ交互に出して依存鎖を埋める。
        for (; j + 1 < n; j += 2) {
            const float *ka = sk + (size_t)j * (size_t)dh;
            const float *kb = sk + (size_t)(j + 1) * (size_t)dh;
            const float *va = sv + (size_t)j * (size_t)dh;
            const float *vb = sv + (size_t)(j + 1) * (size_t)dh;
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int b = 0; b < DNO_FDT_MAXB; ++b) {
                const int i = b * 128 + lane * 4;
                if (i < dh) {
                    const float4 x0 = *reinterpret_cast<const float4 *>(ka + i);
                    const float4 x1 = *reinterpret_cast<const float4 *>(kb + i);
                    s0 = fmaf(qv[b].x, x0.x, s0);
                    s1 = fmaf(qv[b].x, x1.x, s1);
                    s0 = fmaf(qv[b].y, x0.y, s0);
                    s1 = fmaf(qv[b].y, x1.y, s1);
                    s0 = fmaf(qv[b].z, x0.z, s0);
                    s1 = fmaf(qv[b].z, x1.z, s1);
                    s0 = fmaf(qv[b].w, x0.w, s0);
                    s1 = fmaf(qv[b].w, x1.w, s1);
                }
            }
            s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);

            // --- key j ---
            const float sc0 = s0 * scale;
            if (sc0 > m_run) {
                const float corr = exp2f((m_run - sc0) * DNO_FDT_LOG2E);
                m_run = sc0;
                l_run = l_run * corr + 1.0f;
                dno_dec6_acc_scale(acc, va, lane, dh, corr, 1.0f);
            } else {
                const float p_ = exp2f((sc0 - m_run) * DNO_FDT_LOG2E);
                l_run = l_run + p_;
                dno_dec6_acc_add(acc, va, lane, dh, p_);
            }
            // --- key j+1 ---
            const float sc1 = s1 * scale;
            if (sc1 > m_run) {
                const float corr = exp2f((m_run - sc1) * DNO_FDT_LOG2E);
                m_run = sc1;
                l_run = l_run * corr + 1.0f;
                dno_dec6_acc_scale(acc, vb, lane, dh, corr, 1.0f);
            } else {
                const float p_ = exp2f((sc1 - m_run) * DNO_FDT_LOG2E);
                l_run = l_run + p_;
                dno_dec6_acc_add(acc, vb, lane, dh, p_);
            }
        }
        // 端数 (n が奇数) は第 3 版と同一の 1 key 経路。
        for (; j < n; ++j) {
            const float *krow = sk + (size_t)j * (size_t)dh;
            const float *vrow = sv + (size_t)j * (size_t)dh;
            float s_ = 0.0f;
#pragma unroll
            for (int b = 0; b < DNO_FDT_MAXB; ++b) {
                const int i = b * 128 + lane * 4;
                if (i < dh) {
                    const float4 kb4 = *reinterpret_cast<const float4 *>(krow + i);
                    s_ = fmaf(qv[b].x, kb4.x, s_);
                    s_ = fmaf(qv[b].y, kb4.y, s_);
                    s_ = fmaf(qv[b].z, kb4.z, s_);
                    s_ = fmaf(qv[b].w, kb4.w, s_);
                }
            }
            s_ += __shfl_xor_sync(0xffffffffu, s_, 16);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 8);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 4);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 2);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 1);
            const float sc_ = s_ * scale;
            if (sc_ > m_run) {
                const float corr = exp2f((m_run - sc_) * DNO_FDT_LOG2E);
                m_run = sc_;
                l_run = l_run * corr + 1.0f;
                dno_dec6_acc_scale(acc, vrow, lane, dh, corr, 1.0f);
            } else {
                const float p_ = exp2f((sc_ - m_run) * DNO_FDT_LOG2E);
                l_run = l_run + p_;
                dno_dec6_acc_add(acc, vrow, lane, dh, p_);
            }
        }
        __syncthreads();
    }

    // 部分和 (acc は m_run を基準にした未正規化の和)。空 split は m = -FLT_MAX。
    float *pp = part + ((size_t)(kh * n_split + sp) * group + hh) * (size_t)(dh + 2);
    if (lane == 0) {
        pp[0] = m_run;
        pp[1] = l_run;
    }
#pragma unroll
    for (int b = 0; b < DNO_FDT_MAXB; ++b) {
        const int i = b * 128 + lane * 4;
        if (i < dh) {
            pp[2 + i + 0] = acc[b].x;
            pp[2 + i + 1] = acc[b].y;
            pp[2 + i + 2] = acc[b].z;
            pp[2 + i + 3] = acc[b].w;
        }
    }
}
