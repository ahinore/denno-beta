// denno CUDA INT8 tensor core GEMM v3 (task 1612) — prefill の Q8_0 射影を
// `mma.sync.aligned.m16n8k32` (s8 x s8 -> s32) と `cp.async.cg.shared.global` の
// 2 段パイプラインで回す試作カーネル。
//
// PTX へのコンパイル (build_ptx.sh の `gemm_tc3`、この target だけ compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_gemm_tc3.cu -o kernels_gemm_tc3.ptx
//
// int8 の mma.m16n8k32 は sm_80 以降、cp.async も sm_80 以降。PTX は前方互換なので
// 実機 (sm_120) で JIT される。
//
// ---- 数値 (v2 の bf16 経路との違い) --------------------------------------
//  x を **32 要素ブロックごとに int8 へ対称量子化**する (スケールは f32、丸めは
//  round-to-nearest-even、±127 で飽和)。重みは Q8_0 のまま (d は f16 の
//  ブロック別スケール、q は int8)。積和は s32 で取り、ブロックごとに
//  dW * dX を掛けて f32 へ足す (Q8_0 のスケールは 32 要素ごとに違うので、
//  ブロックをまたいで s32 を積むことはできない)。
//
//  したがって値は bf16 経路とも CPU の f32 経路とも一致しない。誤差は
//  「x の int8 量子化」ぶんだけで、重み側は Q8_0 のまま (どちらの経路も同じ)。
//  x の 1 要素あたり相対誤差は amax/127/2 ≒ 0.4% x (amax/rms) 程度。prefill の
//  射影はビット一致契約の外 (2026-10-28 のオペレーター指示) なので許容する。
//
// ---- 形 (ホスト側 `pf_tc3_eligible` が同じ条件を検査する) -----------------
//   - w は [n_out][row_bytes] の Q8_0 (34 B / 32 要素)
//   - x は [nt][n_in] の f32 (行 = トークン)
//   - out は [nt][n_out] の f32 (行 = トークン)
//   - n_in % 256 == 0 (k ステップ = Q8_0 ブロック 8 個 = 272 B。16 B 整列の
//     ベクトルコピーが成立する最小の粒度)
//   - n_out % 64 == 0
//
// ---- ブロック構成 --------------------------------------------------------
//  256 スレッド = 8 warp。1 ブロック = 128 トークン × 64 出力行、k は 256 要素
//  (Q8_0 ブロック 8 個) ずつ。warp はトークン 16 本を持ち、64 行 = 8 個の
//  8 列出力タイルを回す (warp あたり k ブロックごとに 8 mma)。
//
//  共有メモリ (静的、2 段ぶん):
//    sW  2 x 64 x 272 B = 34,816 B   … 重みの生バイト列 (グローバルと同じ並び)
//    sWd 2 x 8 x 64 x 2 B = 2,048 B  … ブロック別スケール (f16) を転置して置く
//  sW を「グローバルと同じ 34 バイト詰め」で持つのは、cp.async が 16 B 整列を
//  要求するため (34 バイトブロックの qs は +2 バイトずれるので、レイアウトを
//  崩すとベクトルコピーが使えない)。qs の読み出しはブロック番号が奇数のとき
//  4 B 整列になるので ld.shared.u32、偶数は ld.shared.u16 x2 で読む。
//
//  x は共有メモリを経由しない: 量子化のスケールが 32 要素 (レーン 4 本) に
//  またがるので、A フラグメントを持つレーンがそのまま f32 を読み、shfl で
//  amax を揃えて int8 に丸める (smem 往復と同期が 1 段減る)。

#include <cuda_fp16.h>

// タイル (1 ブロック = TC3_BM トークン × TC3_BN 出力行、k は TC3_BK ずつ)。
// 値の行にコメントを付けないこと (kernel_invariants が `#define` の行末までを
// 値として読む)。
#define TC3_BM 128
#define TC3_BN 64
#define TC3_BK 256
#define TC3_LD 272
#define TC3_THREADS 256
#define TC3_SMEM_BYTES 36864
#define TC3_SWD_BYTES 2048
#define TC3_BLOCKS 8

// ---------------------------------------------------------------------------
// f16 -> f32 (kernels_gemm_tc2.cu の dno_tc2_f16 と同一。NaN のペイロードだけ
// 手書きの式で残す)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dno_tc3_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

// ---------------------------------------------------------------------------
// cp.async (16 B) と 2 段パイプラインの同期
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dno_tc3_cp16(void* dst, const void* src)
{
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void dno_tc3_cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void dno_tc3_cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 4 B 整列でない位置の 4 バイトを ld.shared.u16 x2 で読む
// (34 バイトブロックの qs は +2 バイト始まりなので、ブロック番号が偶数だと
//  4 B 整列にならない)。
__device__ __forceinline__ unsigned int dno_tc3_ldu32(const unsigned char* p)
{
    const unsigned short* h = reinterpret_cast<const unsigned short*>(p);
    return (unsigned int)h[0] | ((unsigned int)h[1] << 16);
}

// ---------------------------------------------------------------------------
// int8 mma (m16n8k32, A row-major / B col-major, s32 アキュムレート)
//
// フラグメント (PTX ISA の m16n8k32 .s8 の表):
//   A: a0 = (row g,   k 4t..4t+3)   a1 = (row g+8, k 4t..4t+3)
//      a2 = (row g,   k 16+4t..+3)  a3 = (row g+8, k 16+4t..+3)
//   B: b0 = (k 4t..4t+3,  col g)    b1 = (k 16+4t..+3, col g)
//   C/D: c0,c1 = (row g, col 2t, 2t+1)  c2,c3 = (row g+8, col 2t, 2t+1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dno_tc3_mma(unsigned int& c0, unsigned int& c1,
                                            unsigned int& c2, unsigned int& c3,
                                            unsigned int a0, unsigned int a1,
                                            unsigned int a2, unsigned int a3,
                                            unsigned int b0, unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 1 要素を int8 に丸める (round-to-nearest-even、±127 で飽和)。
__device__ __forceinline__ int dno_tc3_q1(float v, float inv)
{
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    return q;
}

// 4 個の f32 を int8 x4 に詰める (要素 0 が最下位バイト)。
__device__ __forceinline__ unsigned int dno_tc3_pack4(float x, float y, float z, float w,
                                                      float inv)
{
    const unsigned int q0 = (unsigned int)dno_tc3_q1(x, inv) & 0xffu;
    const unsigned int q1 = (unsigned int)dno_tc3_q1(y, inv) & 0xffu;
    const unsigned int q2 = (unsigned int)dno_tc3_q1(z, inv) & 0xffu;
    const unsigned int q3 = (unsigned int)dno_tc3_q1(w, inv) & 0xffu;
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// トークン 1 本の k ブロック (32 要素) を int8 へ量子化する。
//   lo = k 4t..4t+3、hi = k 16+4t..+3、dout = ブロックのスケール (amax/127)。
//   amax は同じ groupID のレーン 4 本 (t = 0..3) で shfl して揃える。
//
//   `valid` が偽のトークン (nt の外) は 0 を返す。**呼び出し側は分岐せずに必ず
//   これを呼ぶ**こと: 32 レーン全部が同じ回数 shfl.sync を実行しないと
//   (フルマスクの shfl が揃わないと) warp がその場で止まる。nt が 128 の倍数で
//   ないとき、末尾ブロックの一部の groupID だけが nt を超えるため、分岐で
//   shfl を飛ばすと実際にハングする (lab t1612a)。
__device__ __forceinline__ void dno_tc3_q8(const float* __restrict__ xr, bool valid, int k0,
                                           int t, unsigned int* lo, unsigned int* hi,
                                           float* dout)
{
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        v0 = *reinterpret_cast<const float4*>(xr + k0 + t * 4);
        v1 = *reinterpret_cast<const float4*>(xr + k0 + 16 + t * 4);
    }
    float a = fabsf(v0.x);
    a = fmaxf(a, fabsf(v0.y));
    a = fmaxf(a, fabsf(v0.z));
    a = fmaxf(a, fabsf(v0.w));
    a = fmaxf(a, fabsf(v1.x));
    a = fmaxf(a, fabsf(v1.y));
    a = fmaxf(a, fabsf(v1.z));
    a = fmaxf(a, fabsf(v1.w));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    *dout = (a > 0.0f) ? (a * (1.0f / 127.0f)) : 0.0f;
    *lo = dno_tc3_pack4(v0.x, v0.y, v0.z, v0.w, inv);
    *hi = dno_tc3_pack4(v1.x, v1.y, v1.z, v1.w, inv);
}

// 1 ステップ (TC3_BK 要素 = 272 B) ぶんの重みを smem へ流し込む。
//   wr = 行 (0..63)、wc = 16 B チャンクの担当 (0..3)。17 チャンクを 4 本で回す。
//   スケール (34 B ブロックの先頭 2 B) は sWd へ転置して置く (エピローグで
//   行 2t, 2t+1 の 2 本を 1 回の ld.shared.u32 で読むため)。
__device__ __forceinline__ void dno_tc3_fill(unsigned char* sW, unsigned short* sWd,
                                             const unsigned char* __restrict__ w,
                                             int n0, int row_bytes, int st, int stage,
                                             int wr, int wc, int tid)
{
    const unsigned char* src = w + (size_t)(n0 + wr) * row_bytes + (size_t)st * TC3_LD;
    unsigned char* dst = sW + stage * (TC3_BN * TC3_LD) + wr * TC3_LD;
#pragma unroll
    for (int c = wc; c < 17; c += 4) {
        dno_tc3_cp16(dst + c * 16, src + c * 16);
    }
    unsigned short* sd = sWd + stage * (TC3_BLOCKS * TC3_BN);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * TC3_THREADS;  // 0..511 = 64 行 x 8 ブロック
        const int r = idx >> 3;
        const int b = idx & 7;
        sd[b * TC3_BN + r] = *reinterpret_cast<const unsigned short*>(
            w + (size_t)(n0 + r) * row_bytes + (size_t)st * TC3_LD + b * 34);
    }
}

// GEMM 本体 (Q8_0 専用)。
__device__ __forceinline__ void dno_tc3_body(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    __shared__ __align__(16) unsigned char sW[2 * TC3_BN * TC3_LD];
    __shared__ __align__(16) unsigned short sWd[2 * TC3_BLOCKS * TC3_BN];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * TC3_BN;
    const int m0 = (int)blockIdx.y * TC3_BM;
    const int nstep = (n_in >> 5) / TC3_BLOCKS;

    const int wr = tid >> 2;
    const int wc = tid & 3;

    const int tok0 = m0 + warp * 16 + g;
    const int tok1 = tok0 + 8;

    float facc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) facc[j][i] = 0.0f;

    // ---- 先頭ステップを流し込む ----
    dno_tc3_fill(sW, sWd, w, n0, row_bytes, 0, 0, wr, wc, tid);
    dno_tc3_cp_commit();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        // ---- 次のステップを流し込む (現ステップの計算と重ねる) ----
        if (st + 1 < nstep) {
            dno_tc3_fill(sW, sWd, w, n0, row_bytes, st + 1, (st + 1) & 1, wr, wc, tid);
            dno_tc3_cp_commit();
            dno_tc3_cp_wait<1>();  // 現ステップのグループだけ完了を待つ
        } else {
            dno_tc3_cp_wait<0>();
        }
        __syncthreads();

        const unsigned char* base = sW + cur * (TC3_BN * TC3_LD);
        const unsigned short* db = sWd + cur * (TC3_BLOCKS * TC3_BN);

// b ループはあえて展開しない (c[8][4] を 8 回ぶん生かすとレジスタが溢れる)。
#pragma unroll 1
        for (int b = 0; b < TC3_BLOCKS; ++b) {
            const int k0 = st * TC3_BK + b * 32;
            unsigned int a0, a1, a2, a3;
            float dx0, dx1;
            // 分岐しない (shfl.sync を 32 レーン全部で揃えるため)。
            const size_t t0off = (tok0 < nt) ? (size_t)tok0 * n_in : 0;
            const size_t t1off = (tok1 < nt) ? (size_t)tok1 * n_in : 0;
            dno_tc3_q8(x + t0off, tok0 < nt, k0, t, &a0, &a2, &dx0);
            dno_tc3_q8(x + t1off, tok1 < nt, k0, t, &a1, &a3, &dx1);

            unsigned int c[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned char* wq = base + (j * 8 + g) * TC3_LD + b * 34;
                unsigned int b0, b1;
                if (b & 1) {
                    // 34 * 奇数 + 2 は 4 の倍数 = ld.shared.u32 が使える
                    b0 = *reinterpret_cast<const unsigned int*>(wq + 2 + 4 * t);
                    b1 = *reinterpret_cast<const unsigned int*>(wq + 2 + 16 + 4 * t);
                } else {
                    b0 = dno_tc3_ldu32(wq + 2 + 4 * t);
                    b1 = dno_tc3_ldu32(wq + 2 + 16 + 4 * t);
                }
                c[j][0] = 0u; c[j][1] = 0u; c[j][2] = 0u; c[j][3] = 0u;
                dno_tc3_mma(c[j][0], c[j][1], c[j][2], c[j][3],
                            a0, a1, a2, a3, b0, b1);
            }

            // ---- ブロックのスケール (dW * dX) を掛けて f32 へ ----
            // D の列は「タイル j の 2t, 2t+1」= 出力行 n0 + j*8 + 2t, +1。
            // その 2 行の dW を 1 回の ld.shared.u32 で読む (**j*8 を忘れない**)。
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(
                    db + b * TC3_BN + j * 8 + 2 * t);
                const float2 f2 = __half22float2(h2);
                const float s00 = dx0 * f2.x;
                const float s01 = dx0 * f2.y;
                const float s10 = dx1 * f2.x;
                const float s11 = dx1 * f2.y;
                facc[j][0] = fmaf((float)(int)c[j][0], s00, facc[j][0]);
                facc[j][1] = fmaf((float)(int)c[j][1], s01, facc[j][1]);
                facc[j][2] = fmaf((float)(int)c[j][2], s10, facc[j][2]);
                facc[j][3] = fmaf((float)(int)c[j][3], s11, facc[j][3]);
            }
        }
        __syncthreads();
    }

    // ---- 書き出し (列 = n0 + j*8 + 2t、行 = tok0 / tok1) ----
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
        if (tok0 < nt) {
            float* dst = out + (size_t)tok0 * n_out + col;
            *reinterpret_cast<float2*>(dst) = make_float2(facc[j][0], facc[j][1]);
        }
        if (tok1 < nt) {
            float* dst = out + (size_t)tok1 * n_out + col;
            *reinterpret_cast<float2*>(dst) = make_float2(facc[j][2], facc[j][3]);
        }
    }
}

extern "C" __global__ void dno_gemm_tc3_i8_w(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    dno_tc3_body(w, x, out, nt, n_in, n_out, row_bytes);
}
