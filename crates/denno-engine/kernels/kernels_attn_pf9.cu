// denno CUDA prefill attention v9 (task 4432) — FlashAttention-2 を
// `mma.sync.aligned.m16n8k16` + `ldmatrix` + `cp.async` で直接書いた版。
//
// PTX へのコンパイル (build_ptx.sh の `attn_pf9`、compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 -fmad=false kernels_attn_pf9.cu -o kernels_attn_pf9.ptx
//
// ---- なぜ v9 が要るか ------------------------------------------------------
// v7 (REPORT_P4376) の 14k `full` 段は 407 ms、うち `dno_attention_prefill7` が
// 304 ms (75%)。v7 には次の 4 つの往復が残っている:
//   1. スコア S を smem に落として mask/exp2 のパスで読み直す (64 行 x 32 キー f32)
//   2. P (bf16) を smem に落として PV の ldmatrix で読み直す
//   3. K/V タイルの読みが同期 (cp.async でない) なので読み終わるまで mma が止まる
//   4. grid.x = head なので GQA の 12 head が同じ K/V タイルを 12 回読む
// v9 はこの 4 つを消す:
//   - S はアキュムレータ (f32) のままレジスタで softmax し、**そのまま PV の
//     A フラグメントへ詰め替える** (S の 16 キー x 2 枚が A の m16n8k16 の
//     4 レジスタに一致する)。S と P の smem 往復は 0。
//     (task 4452: QK の命令だけは v7 と同じ wmma.m16n16k16 に戻した。値の
//     契約の項を見ること。S の置き場所はレジスタのまま。)
//   - K/V は `cp.async` で 2 段ずつ先読みし、`cp.async.wait_group` で
//     1 ペア分の遅れを許す。
//   - 1 ブロックが **同じ GQA グループの 2 head** を持ち、K/V タイルを共有する
//     (クエリ行あたりの K/V 読みが 1/3)。
//
// ---- 値の契約 --------------------------------------------------------------
// v7 と同じ値になるように作る:
//   - **QK は v7 と同じ `wmma.m16n16k16`**(task 4452)。直接 `mma.m16n8k16`
//     で回すと f32 の丸めが 1 ULP 違い、それが p の bf16 丸めの境界をまれに
//     跨いで max_abs が 1e-2 まで開いた (lab t4432b)。QK だけ v7 の命令に
//     揃えれば S は 1 ビット一致し、PV と softmax はレジスタのまま残せる。
//   - 行最大 m0 は**先頭 32 キー**の最大で 1 回だけ決め、以後は再スケールしない
//     (v6/v7 の契約)。そのため 16 キーのタイルを 2 枚ずつ組で処理する。
//   - mask (`j <= pos0 + i`)・scale・-INFINITY・1/l は v7 と同じ。
//   - p は bf16 に丸めて PV の A にする (v7 の p_sm と同じ丸め)。
//   - **l は bf16 に丸めた p の和**(task 4452。v7 は p_sm の bf16 を足す。
//     丸めない f32 の和だと l が 2e-3 相対でずれて max_abs が 1e-2 になる)。
//   残る差は l と acc の足す順だけ (f32 の丸め、~1e-6)。
// ゲート `DENNO_PF_ATTN9` (既定 off)。撃てなければ v7 へ落ちる。
//
// ---- 実測 (lab t4452a / t4452b / t4452c、既定モデル IQ3_XXS) -----------------
//   `DENNO_PF_ATTN9_CHECK` (v7 との差、24 行): max_abs 6.3e-6..7.3e-5、
//   nan=0 / inf=0 / bad(>1e-3)=0。num_regs=250 local_bytes=0。
//   14k `full` 段の GPU busy: 406.7->358.4 ms (-11.9%)、407.4->365.3 ms (-10.3%)。
//   14k total gpu_busy は -1.44% / +0.27% で採択条件 (1.5%) に届かず、既定 off の
//   まま (REPORT_P4452.md)。
//
// ---- スレッド配置 ----------------------------------------------------------
// 6 warp (192 スレッド)。ブロック = 2 head x 48 行。
//   warp w: head 内 index gh = w / 3 (0..1)、行タイル mt = w % 3 (行 16mt..+15)
//   warp は 16 行 x 256 次元ぶんの PV アキュムレータ (m16n8 x 32 = 128 f32) を持つ。
//   lane: gid = lane >> 2 (行 0..7 / 8..15)、tq = lane & 3 (列 2tq, 2tq+1)。
//
// ---- smem ------------------------------------------------------------------
//   q: 96 行 x 264 bf16 = 50,688 B  (行ストライド 528 B = 16 B の倍数、
//      8 行で bank が 4 ずつずれるので ldmatrix が衝突しない)
//   k: 2 段 x 16 キー x 264 bf16 = 16,896 B
//   v: 2 段 x 16 キー x 264 bf16 = 16,896 B
//   合計 84,480 B (sm_120 の opt-in 上限 99 KiB = 101,376 B の内側)

#include <math.h>
#include <mma.h>
#include <cuda_bf16.h>

#define A9_BQ 48
#define A9_G 2
#define A9_R 96
#define A9_BK 16
#define A9_QD 264
#define A9_DH 256
#define A9_THREADS 192
#define A9_SMEM_BYTES 84480
#define A9_LOG2E 1.4426950408889634f

// f32 x2 -> bf16x2 (1 回の丸め、lo が下位)。cvt.rn.bf16.f32 は sm_80+。
__device__ __forceinline__ unsigned int dno_a9_bf16x2(float lo, float hi)
{
    unsigned short l;
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(l) : "f"(lo));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(hi));
    return (unsigned int)l | ((unsigned int)h << 16);
}

__device__ __forceinline__ unsigned int dno_a9_saddr(const void *p)
{
    return (unsigned int)__cvta_generic_to_shared(p);
}

// f32 を bf16 に丸めてから f32 に戻す。v7 が p_sm に置く bf16 と同じ値で、
// task 4452 から l の和はこの値で取る (v7 の `l += bf16(p)` と同じ契約)。
__device__ __forceinline__ float dno_a9_bf16r(float x)
{
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return __uint_as_float((unsigned int)h << 16);
}

// 8x8 を 4 枚 (16 行 x 16 要素) 読む。行列 i の 8 行は lane 8i..8i+7 の住所。
// 配列のポインタを渡すと local へ落ちるので、必ず参照で受ける。
__device__ __forceinline__ void dno_a9_ldm4(unsigned int &r0, unsigned int &r1,
                                            unsigned int &r2, unsigned int &r3,
                                            unsigned int a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void dno_a9_ldm4t(unsigned int &r0, unsigned int &r1,
                                             unsigned int &r2, unsigned int &r3,
                                             unsigned int a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

// D = A(16x16, row) * B(16x8, col) + D
__device__ __forceinline__ void dno_a9_mma(float &d0, float &d1, float &d2, float &d3,
                                           unsigned int a0, unsigned int a1,
                                           unsigned int a2, unsigned int a3,
                                           unsigned int b0, unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 16 B のコピー。bytes = 0 のときは 0 埋め (範囲外のキー)。
__device__ __forceinline__ void dno_a9_cp(unsigned int dst, const void *src,
                                          unsigned int bytes)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(dst), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void dno_a9_commit()
{
    asm volatile("cp.async.commit_group;");
}

// 残り N グループまで待つ (即値)。
__device__ __forceinline__ void dno_a9_wait2()
{
    asm volatile("cp.async.wait_group 2;");
}

// 16 キー x 256 次元 (8,192 B) を 192 スレッドで流し込む。
// src は K/V の先頭 (head 端は呼び出し側が足しておく)。
// 512 チャンクを 192 本なので、最後の 128 本は 3 周目を 1 本だけ持つ。
__device__ __forceinline__ void dno_a9_ld_tile(unsigned short *dst,
                                              const unsigned short *src,
                                              int j0, int t_total, int kv_dim,
                                              int tid)
{
#pragma unroll
    for (int rep = 0; rep < 3; ++rep) {
        const int c = tid + rep * A9_THREADS;   // 0..575
        if (c >= 512) break;
        const int row = c >> 5;                 // キー 0..15
        const int off = (c & 31) * 8;           // 次元 0, 8, ..., 248
        const int j = j0 + row;
        const bool ok = (j < t_total);
        const int jj = ok ? j : 0;
        const unsigned short *s = src + (size_t)jj * kv_dim + off;
        dno_a9_cp(dno_a9_saddr(dst + row * A9_QD + off), s, ok ? 16u : 0u);
    }
}

extern "C" __global__ void dno_attention_prefill9(
    const float *__restrict__ q,             // [n, heads*dh]
    const unsigned short *__restrict__ kc,   // [t_total, kv_dim] bf16
    const unsigned short *__restrict__ vc,   // [t_total, kv_dim] bf16
    float *__restrict__ att,                 // [n, heads*dh]
    int heads, int n, int pos0, int kv_dim, int t_total, int group, int dh,
    float scale)
{
    extern __shared__ __align__(32) unsigned char sh_raw[];
    unsigned short *q_sm = reinterpret_cast<unsigned short *>(sh_raw);
    unsigned short *k_sm = q_sm + A9_R * A9_QD;
    unsigned short *v_sm = k_sm + 2 * A9_BK * A9_QD;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tq = lane & 3;

    const int gh = warp / 3;       // 0..1 (ブロック内の head)
    const int mt = warp % 3;       // 行タイル
    const int h0 = (int)blockIdx.x * A9_G;
    const int h = h0 + gh;
    const int nb = (int)gridDim.y;
    const int i0 = (nb - 1 - (int)blockIdx.y) * A9_BQ;
    const int qd = heads * dh;
    // 2 head は同じ GQA グループ (ホストが保証する) なので K/V の head 端は同じ。
    const int kh_off = (h0 / group) * dh;
    const int jend = min(t_total, pos0 + i0 + A9_BQ);

    const unsigned short *ksrc = kc + kh_off;
    const unsigned short *vsrc = vc + kh_off;

    // ---- Q の bf16 化 (96 行 x 256 次元、1 スレッド = 1 行の半分) ----------
    {
        const int r = tid >> 1;                 // 0..95
        const int half = (tid & 1) * 128;       // 0 / 128
        const int i = i0 + (r % A9_BQ);
        const int hh = h0 + (r / A9_BQ);        // 0..47 -> head0, 48..95 -> head1
        unsigned short *dst = q_sm + r * A9_QD + half;
        if (i < n) {
            const float *src = q + (size_t)i * qd + (size_t)hh * dh + half;
#pragma unroll 4
            for (int b = 0; b < 32; ++b) {
                const float4 x = *reinterpret_cast<const float4 *>(src + 4 * b);
                *reinterpret_cast<uint2 *>(dst + 4 * b) = make_uint2(
                    dno_a9_bf16x2(x.x, x.y), dno_a9_bf16x2(x.z, x.w));
            }
        } else {
#pragma unroll 4
            for (int b = 0; b < 32; ++b)
                *reinterpret_cast<uint2 *>(dst + 4 * b) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    if (jend <= 0) return;

    // ---- 先頭ペア (キー 0..31) の流し込み --------------------------------
    // グループは K0, K1, V0, V1 の順 (wait_group の数え方を固定するため)。
    dno_a9_ld_tile(k_sm, ksrc, 0, t_total, kv_dim, tid);
    dno_a9_commit();
    dno_a9_ld_tile(k_sm + A9_BK * A9_QD, ksrc, A9_BK, t_total, kv_dim, tid);
    dno_a9_commit();
    dno_a9_ld_tile(v_sm, vsrc, 0, t_total, kv_dim, tid);
    dno_a9_commit();
    dno_a9_ld_tile(v_sm + A9_BK * A9_QD, vsrc, A9_BK, t_total, kv_dim, tid);
    dno_a9_commit();

    const int row_a = i0 + mt * 16 + gid;
    const int row_b = row_a + 8;
    const int ca = pos0 + row_a;
    const int cb = pos0 + row_b;
    const int npair = (jend + 31) / 32;

    // PV のアキュムレータ (m16n8 x 32 = 次元 8t..8t+7)
    float acc[32][4];
#pragma unroll
    for (int t = 0; t < 32; ++t) {
        acc[t][0] = 0.0f;
        acc[t][1] = 0.0f;
        acc[t][2] = 0.0f;
        acc[t][3] = 0.0f;
    }
    float m0a = 0.0f;
    float m0b = 0.0f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    // ldmatrix の住所はループで変わらない (段と列オフセットだけ足す)。
    const int krow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int dcol = ((lane >> 4) & 1) * 8;
    const unsigned int vb_base = dno_a9_saddr(v_sm + krow * A9_QD + dcol);

    for (int pr = 0; pr < npair; ++pr) {
        const int j0 = pr * 32;
        // K(このペア) は待つ。V(このペア) は QK の後に待つ (読みを QK と重ねる)。
        dno_a9_wait2();
        __syncthreads();

        // ---- S = Q @ K^T (16 キー x 2 枚 = 32 キー) -----------------------
        // task 4452: QK だけ v7 と同じ `wmma.m16n16k16` で回す。v9 の直接
        // `mma.m16n8k16` とは f32 の丸めが 1 ULP 違い、それが p の bf16 丸めの
        // 境界をまれに跨いで max_abs が 1e-2 まで開いた (lab t4432b)。
        // 命令と k の順を v7 に揃えれば S は v7 と 1 ビット一致する。
        float s[2][2][4];   // [半分][キータイル][4]
        {
            using namespace nvcuda;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sp[2];
            wmma::fill_fragment(sp[0], 0.0f);
            wmma::fill_fragment(sp[1], 0.0f);
            const __nv_bfloat16 *qbase = reinterpret_cast<const __nv_bfloat16 *>(q_sm) +
                                         (gh * A9_BQ + mt * 16) * A9_QD;
            const __nv_bfloat16 *kbase = reinterpret_cast<const __nv_bfloat16 *>(k_sm);
#pragma unroll 2
            for (int kk = 0; kk < (A9_DH >> 4); ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                               wmma::row_major>
                    af;
                wmma::load_matrix_sync(af, qbase + kk * 16, A9_QD);
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                                   wmma::col_major>
                        bf;
                    wmma::load_matrix_sync(
                        bf, kbase + hf * (A9_BK * A9_QD) + kk * 16, A9_QD);
                    wmma::mma_sync(sp[hf], af, bf, sp[hf]);
                }
            }
            // m16n16 の f32 アキュムレータは x[0..3] がキー 0-7、x[4..7] が
            // キー 8-15 (m16n8 x 2 と同じ 1 スレッド 4 要素の並び)。
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                for (int kt = 0; kt < 2; ++kt)
#pragma unroll
                    for (int t = 0; t < 4; ++t) s[hf][kt][t] = sp[hf].x[kt * 4 + t];
        }
        __syncthreads();

        // ---- 次のペアの K を流す (K の 2 段はもう空いている) ---------------
        if (pr + 1 < npair) {
            dno_a9_ld_tile(k_sm, ksrc, j0 + 32, t_total, kv_dim, tid);
            dno_a9_ld_tile(k_sm + A9_BK * A9_QD, ksrc, j0 + 32 + A9_BK, t_total,
                           kv_dim, tid);
        }
        dno_a9_commit();
        dno_a9_commit();
        // ここで残っているのは今のペアの V 2 グループ (+ 上の K 2 グループ)。
        dno_a9_wait2();
        __syncthreads();

        // ---- mask + scale + exp2 (行最大は先頭ペアで 1 回だけ) -------------
        float sv[2][2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int ja = j0 + hf * A9_BK + tq * 2;
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int j = ja + kt * 8;
                sv[hf][kt][0] = (row_a < n && j < t_total && j <= ca) ? s[hf][kt][0] * scale : -INFINITY;
                sv[hf][kt][1] = (row_a < n && j + 1 < t_total && j + 1 <= ca) ? s[hf][kt][1] * scale : -INFINITY;
                sv[hf][kt][2] = (row_b < n && j < t_total && j <= cb) ? s[hf][kt][2] * scale : -INFINITY;
                sv[hf][kt][3] = (row_b < n && j + 1 < t_total && j + 1 <= cb) ? s[hf][kt][3] * scale : -INFINITY;
            }
        }
        if (pr == 0) {
            float ma = sv[0][0][0];
            float mb = sv[0][0][2];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    ma = fmaxf(ma, fmaxf(sv[hf][kt][0], sv[hf][kt][1]));
                    mb = fmaxf(mb, fmaxf(sv[hf][kt][2], sv[hf][kt][3]));
                }
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
            m0a = (ma > -INFINITY) ? ma : 0.0f;
            m0b = (mb > -INFINITY) ? mb : 0.0f;
        }
        unsigned int pa[2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float p[2][4];
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                p[kt][0] = exp2f((sv[hf][kt][0] - m0a) * A9_LOG2E);
                p[kt][1] = exp2f((sv[hf][kt][1] - m0a) * A9_LOG2E);
                p[kt][2] = exp2f((sv[hf][kt][2] - m0b) * A9_LOG2E);
                p[kt][3] = exp2f((sv[hf][kt][3] - m0b) * A9_LOG2E);
            }
            // task 4452: l は v7 と同じく bf16 に丸めた p の和で取る (丸めない
            // f32 の p を足すと l が最大 2e-3 相対でずれ、出力の max_abs が
            // 1e-2 まで開く。v7 は p_sm の bf16 を足している)。
            l0 += (dno_a9_bf16r(p[0][0]) + dno_a9_bf16r(p[0][1])) +
                  (dno_a9_bf16r(p[1][0]) + dno_a9_bf16r(p[1][1]));
            l1 += (dno_a9_bf16r(p[0][2]) + dno_a9_bf16r(p[0][3])) +
                  (dno_a9_bf16r(p[1][2]) + dno_a9_bf16r(p[1][3]));
            // S の m16n8 x 2 はそのまま PV の A (m16n8k16) の 4 レジスタになる。
            pa[hf][0] = dno_a9_bf16x2(p[0][0], p[0][1]);
            pa[hf][1] = dno_a9_bf16x2(p[0][2], p[0][3]);
            pa[hf][2] = dno_a9_bf16x2(p[1][0], p[1][1]);
            pa[hf][3] = dno_a9_bf16x2(p[1][2], p[1][3]);
        }

        // ---- O += P @ V (32 キー x 256 次元) ------------------------------
        // acc をレジスタに保つため、dt は**全展開**する (部分展開だと
        // acc[32][4] が local memory へ落ちる。lab t4432a の PTX に 512 B の
        // __local_depot が出ていた)。
#pragma unroll
        for (int dt = 0; dt < (A9_DH >> 4); ++dt) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                unsigned int v0, v1, v2, v3;
                dno_a9_ldm4t(v0, v1, v2, v3,
                             vb_base + hf * (A9_BK * A9_QD * 2) + dt * 32);
                dno_a9_mma(acc[2 * dt][0], acc[2 * dt][1], acc[2 * dt][2],
                           acc[2 * dt][3], pa[hf][0], pa[hf][1], pa[hf][2],
                           pa[hf][3], v0, v1);
                dno_a9_mma(acc[2 * dt + 1][0], acc[2 * dt + 1][1],
                           acc[2 * dt + 1][2], acc[2 * dt + 1][3], pa[hf][0],
                           pa[hf][1], pa[hf][2], pa[hf][3], v2, v3);
            }
        }
        __syncthreads();
        // V の 2 段は空いたので次のペアを流す。
        if (pr + 1 < npair) {
            dno_a9_ld_tile(v_sm, vsrc, j0 + 32, t_total, kv_dim, tid);
            dno_a9_ld_tile(v_sm + A9_BK * A9_QD, vsrc, j0 + 32 + A9_BK, t_total,
                           kv_dim, tid);
        }
        dno_a9_commit();
        dno_a9_commit();
    }

    // ---- l の quad 合計と 1/l ---------------------------------------------
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    float *oa = (row_a < n) ? (att + (size_t)row_a * qd + (size_t)h * dh) : att;
    float *ob = (row_b < n) ? (att + (size_t)row_b * qd + (size_t)h * dh) : att;
#pragma unroll
    for (int t = 0; t < 32; ++t) {
        const int d0 = t * 8 + tq * 2;
        if (row_a < n) {
            oa[d0] = acc[t][0] * inv0;
            oa[d0 + 1] = acc[t][1] * inv0;
        }
        if (row_b < n) {
            ob[d0] = acc[t][2] * inv1;
            ob[d0 + 1] = acc[t][3] * inv1;
        }
    }
}


// ---------------------------------------------------------------------------
// task 5016: v9b — 行タイルを 48 -> 64 行、6 -> 8 warp に広げた版
// (`DENNO_PF_FULL_ATTN_OPT3` のときだけ撃つ。1 行あたりの計算は v9 と同一)。
//
// ncu t5016b (14k, dno_attention_prefill9): 250 reg/thread、Block Limit
// Registers = 1、Achieved Occupancy 12.5% (6 warp)、Tensor 29% / L1 31% /
// L2 hit 96% / DRAM 2% = 遅延律速。8 warp にすると占有が 16.7% へ上がり、
// 同じ行を出すのに要る K/V の再読みも 48/64 = 0.75 倍になる。smem は
// 128 行 x 264 bf16 (q) + 2 段 x 16 キー x 264 bf16 x 2 (k/v) = 101,376 B で
// sm_120 の 1 ブロック上限ちょうど。
//
// 値の契約: (行, head) ごとの計算は v9 と同じコード (行タイル幅と warp の
// 割り当てだけが違う) なので、出力は v9 とビット一致する。ホストの
// `DENNO_PF_FULL_ATTN_OPT3_CHECK=1` が同じ入力で v9 と撃ち比べる。
// ---------------------------------------------------------------------------

#define A9B_BQ 64
#define A9B_G 2
#define A9B_R 128
#define A9B_BK 16
#define A9B_QD 264
#define A9B_DH 256
#define A9B_THREADS 256
// 128 行 x 264 bf16 (q) + 2 段 x 16 キー x 264 bf16 x 2 (k/v) = 101,376 B。
// sm_120 の 1 ブロック上限 (99 KiB) ちょうど。
#define A9B_SMEM_BYTES 101376
#define A9B_LOG2E 1.4426950408889634f

// 16 キー x 256 次元 (8,192 B) を 256 スレッドで流し込む。
// src は K/V の先頭 (head 端は呼び出し側が足しておく)。
// 512 チャンクを 256 本なので、ちょうど 2 周で終わる。
__device__ __forceinline__ void dno_a9b_ld_tile(unsigned short *dst,
                                              const unsigned short *src,
                                              int j0, int t_total, int kv_dim,
                                              int tid)
{
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int c = tid + rep * A9B_THREADS;   // 0..511
        if (c >= 512) break;
        const int row = c >> 5;                 // キー 0..15
        const int off = (c & 31) * 8;           // 次元 0, 8, ..., 248
        const int j = j0 + row;
        const bool ok = (j < t_total);
        const int jj = ok ? j : 0;
        const unsigned short *s = src + (size_t)jj * kv_dim + off;
        dno_a9_cp(dno_a9_saddr(dst + row * A9B_QD + off), s, ok ? 16u : 0u);
    }
}

extern "C" __global__ void dno_attention_prefill9b(
    const float *__restrict__ q,             // [n, heads*dh]
    const unsigned short *__restrict__ kc,   // [t_total, kv_dim] bf16
    const unsigned short *__restrict__ vc,   // [t_total, kv_dim] bf16
    float *__restrict__ att,                 // [n, heads*dh]
    int heads, int n, int pos0, int kv_dim, int t_total, int group, int dh,
    float scale)
{
    extern __shared__ __align__(32) unsigned char sh_raw[];
    unsigned short *q_sm = reinterpret_cast<unsigned short *>(sh_raw);
    unsigned short *k_sm = q_sm + A9B_R * A9B_QD;
    unsigned short *v_sm = k_sm + 2 * A9B_BK * A9B_QD;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tq = lane & 3;

    // 8 warp = 2 head x 4 行タイル (1 warp = 16 行)。
    const int gh = warp / (A9B_BQ / 16);   // 0..1 (ブロック内の head)
    const int mt = warp % (A9B_BQ / 16);   // 行タイル 0..3
    const int h0 = (int)blockIdx.x * A9B_G;
    const int h = h0 + gh;
    const int nb = (int)gridDim.y;
    const int i0 = (nb - 1 - (int)blockIdx.y) * A9B_BQ;
    const int qd = heads * dh;
    // 2 head は同じ GQA グループ (ホストが保証する) なので K/V の head 端は同じ。
    const int kh_off = (h0 / group) * dh;
    const int jend = min(t_total, pos0 + i0 + A9B_BQ);

    const unsigned short *ksrc = kc + kh_off;
    const unsigned short *vsrc = vc + kh_off;

    // ---- Q の bf16 化 (128 行 x 256 次元、1 スレッド = 1 行の半分) ----------
    {
        const int r = tid >> 1;                 // 0..127
        const int half = (tid & 1) * 128;       // 0 / 128
        const int i = i0 + (r % A9B_BQ);
        const int hh = h0 + (r / A9B_BQ);        // 0..63 -> head0, 64..127 -> head1
        unsigned short *dst = q_sm + r * A9B_QD + half;
        if (i < n) {
            const float *src = q + (size_t)i * qd + (size_t)hh * dh + half;
#pragma unroll 4
            for (int b = 0; b < 32; ++b) {
                const float4 x = *reinterpret_cast<const float4 *>(src + 4 * b);
                *reinterpret_cast<uint2 *>(dst + 4 * b) = make_uint2(
                    dno_a9_bf16x2(x.x, x.y), dno_a9_bf16x2(x.z, x.w));
            }
        } else {
#pragma unroll 4
            for (int b = 0; b < 32; ++b)
                *reinterpret_cast<uint2 *>(dst + 4 * b) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    if (jend <= 0) return;

    // ---- 先頭ペア (キー 0..31) の流し込み --------------------------------
    // グループは K0, K1, V0, V1 の順 (wait_group の数え方を固定するため)。
    dno_a9b_ld_tile(k_sm, ksrc, 0, t_total, kv_dim, tid);
    dno_a9_commit();
    dno_a9b_ld_tile(k_sm + A9B_BK * A9B_QD, ksrc, A9B_BK, t_total, kv_dim, tid);
    dno_a9_commit();
    dno_a9b_ld_tile(v_sm, vsrc, 0, t_total, kv_dim, tid);
    dno_a9_commit();
    dno_a9b_ld_tile(v_sm + A9B_BK * A9B_QD, vsrc, A9B_BK, t_total, kv_dim, tid);
    dno_a9_commit();

    const int row_a = i0 + mt * 16 + gid;
    const int row_b = row_a + 8;
    const int ca = pos0 + row_a;
    const int cb = pos0 + row_b;
    const int npair = (jend + 31) / 32;

    // PV のアキュムレータ (m16n8 x 32 = 次元 8t..8t+7)
    float acc[32][4];
#pragma unroll
    for (int t = 0; t < 32; ++t) {
        acc[t][0] = 0.0f;
        acc[t][1] = 0.0f;
        acc[t][2] = 0.0f;
        acc[t][3] = 0.0f;
    }
    float m0a = 0.0f;
    float m0b = 0.0f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    // ldmatrix の住所はループで変わらない (段と列オフセットだけ足す)。
    const int krow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int dcol = ((lane >> 4) & 1) * 8;
    const unsigned int vb_base = dno_a9_saddr(v_sm + krow * A9B_QD + dcol);

    for (int pr = 0; pr < npair; ++pr) {
        const int j0 = pr * 32;
        // K(このペア) は待つ。V(このペア) は QK の後に待つ (読みを QK と重ねる)。
        dno_a9_wait2();
        __syncthreads();

        // ---- S = Q @ K^T (16 キー x 2 枚 = 32 キー) -----------------------
        // task 4452: QK だけ v7 と同じ `wmma.m16n16k16` で回す。v9 の直接
        // `mma.m16n8k16` とは f32 の丸めが 1 ULP 違い、それが p の bf16 丸めの
        // 境界をまれに跨いで max_abs が 1e-2 まで開いた (lab t4432b)。
        // 命令と k の順を v7 に揃えれば S は v7 と 1 ビット一致する。
        float s[2][2][4];   // [半分][キータイル][4]
        {
            using namespace nvcuda;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sp[2];
            wmma::fill_fragment(sp[0], 0.0f);
            wmma::fill_fragment(sp[1], 0.0f);
            const __nv_bfloat16 *qbase = reinterpret_cast<const __nv_bfloat16 *>(q_sm) +
                                         (gh * A9B_BQ + mt * 16) * A9B_QD;
            const __nv_bfloat16 *kbase = reinterpret_cast<const __nv_bfloat16 *>(k_sm);
#pragma unroll 2
            for (int kk = 0; kk < (A9B_DH >> 4); ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                               wmma::row_major>
                    af;
                wmma::load_matrix_sync(af, qbase + kk * 16, A9B_QD);
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                                   wmma::col_major>
                        bf;
                    wmma::load_matrix_sync(
                        bf, kbase + hf * (A9B_BK * A9B_QD) + kk * 16, A9B_QD);
                    wmma::mma_sync(sp[hf], af, bf, sp[hf]);
                }
            }
            // m16n16 の f32 アキュムレータは x[0..3] がキー 0-7、x[4..7] が
            // キー 8-15 (m16n8 x 2 と同じ 1 スレッド 4 要素の並び)。
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                for (int kt = 0; kt < 2; ++kt)
#pragma unroll
                    for (int t = 0; t < 4; ++t) s[hf][kt][t] = sp[hf].x[kt * 4 + t];
        }
        __syncthreads();

        // ---- 次のペアの K を流す (K の 2 段はもう空いている) ---------------
        if (pr + 1 < npair) {
            dno_a9b_ld_tile(k_sm, ksrc, j0 + 32, t_total, kv_dim, tid);
            dno_a9b_ld_tile(k_sm + A9B_BK * A9B_QD, ksrc, j0 + 32 + A9B_BK, t_total,
                           kv_dim, tid);
        }
        dno_a9_commit();
        dno_a9_commit();
        // ここで残っているのは今のペアの V 2 グループ (+ 上の K 2 グループ)。
        dno_a9_wait2();
        __syncthreads();

        // ---- mask + scale + exp2 (行最大は先頭ペアで 1 回だけ) -------------
        float sv[2][2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int ja = j0 + hf * A9B_BK + tq * 2;
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int j = ja + kt * 8;
                sv[hf][kt][0] = (row_a < n && j < t_total && j <= ca) ? s[hf][kt][0] * scale : -INFINITY;
                sv[hf][kt][1] = (row_a < n && j + 1 < t_total && j + 1 <= ca) ? s[hf][kt][1] * scale : -INFINITY;
                sv[hf][kt][2] = (row_b < n && j < t_total && j <= cb) ? s[hf][kt][2] * scale : -INFINITY;
                sv[hf][kt][3] = (row_b < n && j + 1 < t_total && j + 1 <= cb) ? s[hf][kt][3] * scale : -INFINITY;
            }
        }
        if (pr == 0) {
            float ma = sv[0][0][0];
            float mb = sv[0][0][2];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    ma = fmaxf(ma, fmaxf(sv[hf][kt][0], sv[hf][kt][1]));
                    mb = fmaxf(mb, fmaxf(sv[hf][kt][2], sv[hf][kt][3]));
                }
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
            m0a = (ma > -INFINITY) ? ma : 0.0f;
            m0b = (mb > -INFINITY) ? mb : 0.0f;
        }
        unsigned int pa[2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            float p[2][4];
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                p[kt][0] = exp2f((sv[hf][kt][0] - m0a) * A9B_LOG2E);
                p[kt][1] = exp2f((sv[hf][kt][1] - m0a) * A9B_LOG2E);
                p[kt][2] = exp2f((sv[hf][kt][2] - m0b) * A9B_LOG2E);
                p[kt][3] = exp2f((sv[hf][kt][3] - m0b) * A9B_LOG2E);
            }
            // task 4452: l は v7 と同じく bf16 に丸めた p の和で取る (丸めない
            // f32 の p を足すと l が最大 2e-3 相対でずれ、出力の max_abs が
            // 1e-2 まで開く。v7 は p_sm の bf16 を足している)。
            l0 += (dno_a9_bf16r(p[0][0]) + dno_a9_bf16r(p[0][1])) +
                  (dno_a9_bf16r(p[1][0]) + dno_a9_bf16r(p[1][1]));
            l1 += (dno_a9_bf16r(p[0][2]) + dno_a9_bf16r(p[0][3])) +
                  (dno_a9_bf16r(p[1][2]) + dno_a9_bf16r(p[1][3]));
            // S の m16n8 x 2 はそのまま PV の A (m16n8k16) の 4 レジスタになる。
            pa[hf][0] = dno_a9_bf16x2(p[0][0], p[0][1]);
            pa[hf][1] = dno_a9_bf16x2(p[0][2], p[0][3]);
            pa[hf][2] = dno_a9_bf16x2(p[1][0], p[1][1]);
            pa[hf][3] = dno_a9_bf16x2(p[1][2], p[1][3]);
        }

        // ---- O += P @ V (32 キー x 256 次元) ------------------------------
        // acc をレジスタに保つため、dt は**全展開**する (部分展開だと
        // acc[32][4] が local memory へ落ちる。lab t4432a の PTX に 512 B の
        // __local_depot が出ていた)。
#pragma unroll
        for (int dt = 0; dt < (A9B_DH >> 4); ++dt) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                unsigned int v0, v1, v2, v3;
                dno_a9_ldm4t(v0, v1, v2, v3,
                             vb_base + hf * (A9B_BK * A9B_QD * 2) + dt * 32);
                dno_a9_mma(acc[2 * dt][0], acc[2 * dt][1], acc[2 * dt][2],
                           acc[2 * dt][3], pa[hf][0], pa[hf][1], pa[hf][2],
                           pa[hf][3], v0, v1);
                dno_a9_mma(acc[2 * dt + 1][0], acc[2 * dt + 1][1],
                           acc[2 * dt + 1][2], acc[2 * dt + 1][3], pa[hf][0],
                           pa[hf][1], pa[hf][2], pa[hf][3], v2, v3);
            }
        }
        __syncthreads();
        // V の 2 段は空いたので次のペアを流す。
        if (pr + 1 < npair) {
            dno_a9b_ld_tile(v_sm, vsrc, j0 + 32, t_total, kv_dim, tid);
            dno_a9b_ld_tile(v_sm + A9B_BK * A9B_QD, vsrc, j0 + 32 + A9B_BK, t_total,
                           kv_dim, tid);
        }
        dno_a9_commit();
        dno_a9_commit();
    }

    // ---- l の quad 合計と 1/l ---------------------------------------------
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    float *oa = (row_a < n) ? (att + (size_t)row_a * qd + (size_t)h * dh) : att;
    float *ob = (row_b < n) ? (att + (size_t)row_b * qd + (size_t)h * dh) : att;
#pragma unroll
    for (int t = 0; t < 32; ++t) {
        const int d0 = t * 8 + tq * 2;
        if (row_a < n) {
            oa[d0] = acc[t][0] * inv0;
            oa[d0 + 1] = acc[t][1] * inv0;
        }
        if (row_b < n) {
            ob[d0] = acc[t][2] * inv1;
            ob[d0 + 1] = acc[t][3] * inv1;
        }
    }
}
