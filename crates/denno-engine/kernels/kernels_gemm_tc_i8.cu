// denno CUDA prefill の Q8_0 射影 (ssm の qkv / z / out) を int8 tensor core で
// 回す (task 4271。原型は task 4001 の `kernels_ssm_i8.cu` で、ゲート名と
// エントリ名を汎用化した)。
//
// PTX へのコンパイル (build_ptx.sh の `gemm_tc_i8`、この target だけ compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_gemm_tc_i8.cu -o kernels_gemm_tc_i8.ptx
//
// int8 の mma (`mma.sync.aligned.m16n8k32` s8 x s8 -> s32) と cp.async は
// sm_80 以降。PTX は前方互換なので実機 (sm_120) で JIT される。
//
// # なぜ ssm で int8 か (task 4001)
//
// c8000_cold (14,018 トークン) の ssm 段は gpu_busy 855 ms (全体の 27%) で、
// その最大の単一カーネルが `dno_gemm_tc_q8_0_w` (bf16 wmma、502 ms) である。
// 既定モデルの ssm 投影の重みは **Q8_0** (int8 + f16 スケール) なので、活性も
// 32 要素ブロックごとに int8 へ対称量子化すれば、積和を s32 の int8 mma で取れる
// (sm_120 では int8 mma のピークが bf16 の 2 倍)。
//
// # task 1612 との違い (なぜ今度は勝てる見込みがあるか)
//
// t1612c は `dno_gemm_tc3_i8_w` を full attention の射影 (pf2_gemm) に配線して
// 「有意な高速化なし」だった。理由は 2 つ:
//   (1) ssm の射影 (このタスクの対象) には配線していなかった (ssm は
//       `gguf_gemm_dev_launch` を通り、tc3 はそこに無かった)。
//   (2) tc3 は活性の量子化を**出力タイル (grid.x) ごとにやり直す**。
//       ssm qkv は n_out=10240 で grid.x=160 なので、同じ活性を 160 回
//       量子化し直す (f32 読み + amax の shfl + パック)。P3946 が experts で
//       同じ無駄を「タイルの外へ出す」ことで -15% を取った。
//
// このカーネルは P3946 と同じ方針で、活性の量子化を **層に 1 回** の別カーネル
// (`dno_gemm_tc_i8_quant`) へ出し、GEMM (`dno_gemm_tc_i8_w`) は int8 の活性と
// ブロック別スケールを読むだけにする。GEMM の内側から f32 読み・amax の
// shfl・パックが消え、活性の読みも int8 (f32 の 1/4) になる。
//
// # 数値契約
//
// なし (prefill の射影は 2026-10-28 のオペレーター指示でビット一致契約の外)。
// 量子化の数学は tc3 と 1 命令も変えていない (32 要素の amax、127/amax、
// round-to-nearest-even、±127 飽和、スケール amax/127)。重みは Q8_0 の q と d を
// そのまま使うので重み側は厳密。GEMM の加算順も tc3 と同一 (k 昇順、ブロック
// ごとに dW*dX を f32 へ fma)。したがって出力は tc3 と**ビット一致**する。
//
// # 形 (ホスト側 `pf_q8_i8mma_eligible` が同じ条件を検査する)
//   - w は [n_out][row_bytes] の Q8_0 (34 B / 32 要素)
//   - x は [nt][n_in] の f32 (行 = トークン)、xq は [nt][n_in] の int8、
//     xs は [nt][n_in/32] の f16 (ブロック別スケール)
//     xq の 32 B ブロックの中は素直な k 順ではなく、レーン t が読む
//     「a0 (k 4t..4t+3) → a2 (k 16+4t..+3)」が 8 B で隣り合う順に並べる
//     (uint2 1 本 = レーン 4 本で 32 B。語順の置換は quant が行う)
//   - out は [nt][n_out] の f32
//   - n_in % 256 == 0 (k ステップ = Q8_0 ブロック 8 個 = 272 B。16 B 整列の
//     ベクトルコピーが成立する最小の粒度)
//   - n_out % 64 == 0
//
// # ブロック構成
//   quant: 256 スレッド = 8 warp。1 warp = 1 ブロック (32 要素)。
//   gemm : 256 スレッド = 8 warp。1 ブロック = 128 トークン x 64 出力行、
//          k は 256 要素 (Q8_0 ブロック 8 個) ずつ。重みは cp.async の 2 段
//          パイプライン。ブロック別スケールは smem の sW から sWd へ詰め直す
//          (グローバル 2 B 読みをしない)。

#include <cuda_fp16.h>

// タイル (1 ブロック = GI_BM トークン × GI_BN 出力行、k は GI_BK ずつ)。
// 値の行にコメントを付けないこと (kernel_invariants が `#define` の行末までを
// 値として読む)。
#define GI_BM 128
#define GI_BN 64
#define GI_BK 256
#define GI_LD 272
#define GI_THREADS 256
#define GI_SMEM_BYTES 36864
#define GI_SWD_BYTES 2048
#define GI_BLOCKS 8
// task 4656: 2 ブロック/SM 版 (w3p) の出力行と静的 smem。
#define GI_P_BN 32
#define GI_P_SMEM_BYTES 18432

// ---------------------------------------------------------------------------
// f16 -> f32 (kernels_gemm_tc3.cu の dno_tc3_f16 と同一。NaN のペイロードだけ
// 手書きの式で残す)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dno_gi_f16(const unsigned char* b)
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
__device__ __forceinline__ void dno_gi_cp16(void* dst, const void* src)
{
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void dno_gi_cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void dno_gi_cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 4 B 整列でない位置の 4 バイトを ld.shared.u16 x2 で読む
// (34 バイトブロックの qs は +2 バイト始まりなので、ブロック番号が偶数だと
//  4 B 整列にならない)。
__device__ __forceinline__ unsigned int dno_gi_ldu32(const unsigned char* p)
{
    const unsigned short* h = reinterpret_cast<const unsigned short*>(p);
    return (unsigned int)h[0] | ((unsigned int)h[1] << 16);
}

// ---------------------------------------------------------------------------
// int8 mma (m16n8k32, A row-major / B col-major, s32 アキュムレート)
//
// フラグメント (PTX ISA の m16n8k32 .s8 の表、kernels_gemm_tc3.cu と同一):
//   A: a0 = (row g,   k 4t..4t+3)   a1 = (row g+8, k 4t..4t+3)
//      a2 = (row g,   k 16+4t..+3)  a3 = (row g+8, k 16+4t..+3)
//   B: b0 = (k 4t..4t+3,  col g)    b1 = (k 16+4t..+3, col g)
//   C/D: c0,c1 = (row g, col 2t, 2t+1)  c2,c3 = (row g+8, col 2t, 2t+1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dno_gi_mma(unsigned int& c0, unsigned int& c1,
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

// 1 要素を int8 に丸める (round-to-nearest-even、±127 で飽和)。tc3 と同一。
__device__ __forceinline__ int dno_gi_q1(float v, float inv)
{
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    return q;
}

// ---------------------------------------------------------------------------
// 活性の量子化 (1 warp = 1 ブロック = 32 要素)。tc3 の dno_tc3_q8 と同じ数学を
// タイルの外で 1 回だけ行う。x は f32、xq は int8、xs はブロック別スケール。
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_gemm_tc_i8_quant(
    const float* __restrict__ x,   // [nt][n_in]
    signed char* __restrict__ xq,  // [nt][n_in]
    __half* __restrict__ xs,       // [nt][n_in/32]
    int nt, int n_in)
{
    const int tok = (int)blockIdx.x;
    if (tok >= nt) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kb = (int)blockIdx.y * (GI_THREADS / 32) + warp;  // 32 要素ブロック番号
    const int nblk = n_in >> 5;
    if (kb >= nblk) return;
    const int idx = kb * 32 + lane;
    const float v = x[(size_t)tok * (size_t)n_in + (size_t)idx];
    float a = fabsf(v);
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
    const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    // task 4271: 32 B ブロックの中の語順を、GEMM のレーン t が読む
    // 「a0 (k 4t..4t+3) → a2 (k 16+4t..+3)」が 8 B で隣り合うように並べ替える
    // (レーン 4 本で 32 B = 1 セクタ満杯。ncu t4271b の過剰セクタの主因を消す)。
    const int wi = lane >> 2;
    const int pw = (wi < 4) ? (2 * wi) : (2 * (wi - 4) + 1);
    xq[(size_t)tok * (size_t)n_in + (size_t)kb * 32 + (size_t)pw * 4 + (size_t)(lane & 3)] =
        (signed char)dno_gi_q1(v, inv);
    if (lane == 0) xs[(size_t)tok * (size_t)nblk + (size_t)kb] = __float2half(a * (1.0f / 127.0f));
}

// 1 ステップ (GI_BK 要素 = 272 B) ぶんの重みを smem へ流し込む (tc3 と同一)。
//   wr = 行 (0..63)、wc = 16 B チャンクの担当 (0..3)。17 チャンクを 4 本で回す。
//   同じ 16 B チャンクを 4 レーンが連続に読むので、warp は 1 行 64 B の
//   セクタを満杯で使う (ncu t4271b の「過剰グローバルセクタ」の主因はここでは
//   なく、下の sWd の 2 B 読みと活性の 4 B 読みだった)。
// task 4991: cp.async の 16 B コピーは global 側も 16 B 整列している必要がある。
// 行長 row_bytes = 34 * (n_in / 32) が 16 の倍数でない形 (mix up は k = 320 で
// 340 B) では行の先頭が 4 B 境界にしか乗らないので、その行だけ素の 16 B
// ロード/ストアに落とす (同期コピー。呼び出し側の commit は空グループになる)。
__device__ __forceinline__ void dno_gi_fill(unsigned char* sW,
                                            const unsigned char* __restrict__ w,
                                            int n0, int row_bytes, int st, int stage,
                                            int wr, int wc)
{
    const unsigned char* src = w + (size_t)(n0 + wr) * row_bytes + (size_t)st * GI_LD;
    unsigned char* dst = sW + stage * (GI_BN * GI_LD) + wr * GI_LD;
    if ((((size_t)src) & 15u) == 0) {
#pragma unroll
        for (int c = wc; c < 17; c += 4) {
            dno_gi_cp16(dst + c * 16, src + c * 16);
        }
    } else {
#pragma unroll
        for (int c = wc; c < 17; c += 4) {
            const unsigned char* s = src + c * 16;
            unsigned char* d = dst + c * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                d[i] = s[i];
            }
        }
    }
}

// task 4991: k 端数のステップ (tail_blk 個の 32 要素ブロックだけ) を smem へ
// 流し込む。行の残り (GI_LD - tail_blk * 34 バイト) は 0 で埋める。b ループは
// tail_blk 本しか回さないので埋めた値は読まれないが、sfill が sW 全体を
// なめるので未初期化を残さない。
__device__ __forceinline__ void dno_gi_fill_tail(unsigned char* sW,
                                                 const unsigned char* __restrict__ w,
                                                 int n0, int row_bytes, int st, int stage,
                                                 int tail_blk)
{
    const int tb = tail_blk * 34;
    unsigned char* base = sW + stage * (GI_BN * GI_LD);
    for (int i = (int)threadIdx.x; i < GI_BN * GI_LD; i += GI_THREADS) {
        const int r = i / GI_LD;
        const int off = i - r * GI_LD;
        base[i] = (off < tb)
                      ? w[(size_t)(n0 + r) * (size_t)row_bytes + (size_t)st * GI_LD +
                          (size_t)off]
                      : (unsigned char)0;
    }
}

// ブロック別スケール (34 B ブロックの先頭 2 B) を sW から sWd へ転置して置く。
// task 4271: 以前はグローバルから 2 B ずつ読んでいた。512 本の 2 B 読みは
// 1 本 1 セクタ (32 B) を引き、重みタイル全体 (544 セクタ) と同じだけの L2
// セクタを食っていた (ncu t4271b: 過剰グローバルセクタ 57%)。smem から
// 詰め直せばその分が丸ごと消える。呼ぶ側は cp.async の完了後・使用前に
// __syncthreads を 1 回はさむ。
__device__ __forceinline__ void dno_gi_sfill(const unsigned char* sW, unsigned short* sWd,
                                             int stage, int tid)
{
    const unsigned char* src = sW + stage * (GI_BN * GI_LD);
    unsigned short* sd = sWd + stage * (GI_BLOCKS * GI_BN);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * GI_THREADS;  // 0..511 = 64 行 x 8 ブロック
        const int r = idx >> 3;
        const int b = idx & 7;
        sd[b * GI_BN + r] =
            *reinterpret_cast<const unsigned short*>(src + r * GI_LD + b * 34);
    }
}

// GEMM 本体 (Q8_0 専用)。活性は量子化済み (xq / xs) を読む。
__device__ __forceinline__ void dno_gi_body(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    __shared__ __align__(16) unsigned char sW[2 * GI_BN * GI_LD];
    __shared__ __align__(16) unsigned short sWd[2 * GI_BLOCKS * GI_BN];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * GI_BN;
    const int m0 = (int)blockIdx.y * GI_BM;
    const int nstep = (n_in >> 5) / GI_BLOCKS;
    const int nblk = n_in >> 5;  // 1 行あたりの 32 要素ブロック数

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
    dno_gi_fill(sW, w, n0, row_bytes, 0, 0, wr, wc);
    dno_gi_cp_commit();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        // ---- 次のステップを流し込む (現ステップの計算と重ねる) ----
        if (st + 1 < nstep) {
            dno_gi_fill(sW, w, n0, row_bytes, st + 1, (st + 1) & 1, wr, wc);
            dno_gi_cp_commit();
            dno_gi_cp_wait<1>();  // 現ステップのグループだけ完了を待つ
        } else {
            dno_gi_cp_wait<0>();
        }
        __syncthreads();

        // ---- スケールを sW (smem) から sWd へ詰め直す (グローバル 2 B 読みを
        //      消すための 1 段)。sWd は warp をまたいで読むので sync をはさむ。
        dno_gi_sfill(sW, sWd, cur, tid);
        __syncthreads();

        const unsigned char* base = sW + cur * (GI_BN * GI_LD);
        const unsigned short* db = sWd + cur * (GI_BLOCKS * GI_BN);

// b ループはあえて展開しない (c[8][4] を 8 回ぶん生かすとレジスタが溢れる)。
#pragma unroll 1
        for (int b = 0; b < GI_BLOCKS; ++b) {
            const int k0 = st * GI_BK + b * 32;
            const int kb = k0 >> 5;
            unsigned int a0, a1, a2, a3;
            float dx0, dx1;
            // 活性は量子化済み (int8 + ブロック別スケール)。shfl は無いので
            // トークンが nt の外でも分岐してよい。xq は quant が「レーンの
            // 8 B (a0, a2) が隣り合う」順に並べてあるので uint2 1 本で読める
            // (4 レーンで 32 B = セクタ満杯)。
            if (tok0 < nt) {
                const signed char* p = xq + (size_t)tok0 * (size_t)n_in + (size_t)k0;
                const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                a0 = v.x;
                a2 = v.y;
                dx0 = __half2float(xs[(size_t)tok0 * (size_t)nblk + (size_t)kb]);
            } else {
                a0 = 0u;
                a2 = 0u;
                dx0 = 0.0f;
            }
            if (tok1 < nt) {
                const signed char* p = xq + (size_t)tok1 * (size_t)n_in + (size_t)k0;
                const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                a1 = v.x;
                a3 = v.y;
                dx1 = __half2float(xs[(size_t)tok1 * (size_t)nblk + (size_t)kb]);
            } else {
                a1 = 0u;
                a3 = 0u;
                dx1 = 0.0f;
            }

            unsigned int c[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned char* wq = base + (j * 8 + g) * GI_LD + b * 34;
                unsigned int b0, b1;
                if (b & 1) {
                    // 34 * 奇数 + 2 は 4 の倍数 = ld.shared.u32 が使える
                    b0 = *reinterpret_cast<const unsigned int*>(wq + 2 + 4 * t);
                    b1 = *reinterpret_cast<const unsigned int*>(wq + 2 + 16 + 4 * t);
                } else {
                    b0 = dno_gi_ldu32(wq + 2 + 4 * t);
                    b1 = dno_gi_ldu32(wq + 2 + 16 + 4 * t);
                }
                c[j][0] = 0u; c[j][1] = 0u; c[j][2] = 0u; c[j][3] = 0u;
                dno_gi_mma(c[j][0], c[j][1], c[j][2], c[j][3],
                           a0, a1, a2, a3, b0, b1);
            }

            // ---- ブロックのスケール (dW * dX) を掛けて f32 へ ----
            // D の列は「タイル j の 2t, 2t+1」= 出力行 n0 + j*8 + 2t, +1。
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(
                    db + b * GI_BN + j * 8 + 2 * t);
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

extern "C" __global__ void dno_gemm_tc_i8_w(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    dno_gi_body(w, xq, xs, out, nt, n_in, n_out, row_bytes);
}

// ===========================================================================
// task 4296: 同じ Q8_0 射影の第 3 版。**活性のスケールを 32 要素ブロックから
// 行 (トークン) 単位へ広げ**、GEMM の内側から「ブロックごとの dX 掛け」を消す。
//
// 旧版 (dno_gi_body) は b ループの 1 回ごとに dX (32 要素ブロックのスケール) を
// 読み、c*dx*dW の 4 乗算 + 4 fma を回していた。dX が行で一定なら、内側は
// c*dW の 4 fma だけで済み、dx は最後に 1 回だけ掛ければよい。
//
// さらに w3 は 1 warp = 32 トークン (A 断片 2 本) にして、B 断片の
// ld.shared (b0/b1) と dW の half2 読みを 2 本の mma で共有する
// (w4 は 16 トークンのまま = レジスタを増やさない版)。
//
// 数値: 活性の量子化の粒度が 32 -> n_in になる (重みは Q8_0 のまま厳密)。
// 出力は旧版と一致しない (丸めが変わる)。決定論的で `=0` で旧版へ戻る。
// ゲートは `DENNO_PF_Q8_I8MMA3` (w3、lab t4296b で採用して既定 on) と
// `DENNO_PF_Q8_I8MMA4` (w4、既定 off)。
// ===========================================================================

// 行 (トークン) 単位のスケールで活性を量子化する。1 ブロック = 1 トークン。
// xq の 32 B ブロック内の語順は dno_gemm_tc_i8_quant と同一 (GEMM が読む順)。
extern "C" __global__ void dno_gemm_tc_i8_quant2(
    const float* __restrict__ x,   // [nt][n_in]
    signed char* __restrict__ xq,  // [nt][n_in]
    __half* __restrict__ xs,       // [nt][n_in/32] の先頭だけ使う (行スケール)
    int nt, int n_in)
{
    const int tok = (int)blockIdx.x;
    if (tok >= nt) return;
    const int tid = threadIdx.x;
    const float* row = x + (size_t)tok * (size_t)n_in;

    // 1 パス目: 行の amax
    float a = 0.0f;
    for (int i = tid; i < n_in; i += GI_THREADS) a = fmaxf(a, fabsf(row[i]));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
    __shared__ float sA[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) sA[warp] = a;
    __syncthreads();
    a = fmaxf(fmaxf(fmaxf(sA[0], sA[1]), fmaxf(sA[2], sA[3])),
              fmaxf(fmaxf(sA[4], sA[5]), fmaxf(sA[6], sA[7])));
    const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    const int nblk = n_in >> 5;
    if (tid == 0) xs[(size_t)tok * (size_t)nblk] = __float2half(a * (1.0f / 127.0f));

    // 2 パス目: 量子化 (語順は quant と同じ置換)
    signed char* dst = xq + (size_t)tok * (size_t)n_in;
    for (int i = tid; i < n_in; i += GI_THREADS) {
        const int bb = i >> 5;
        const int li = i & 31;
        const int wi = li >> 2;
        const int pw = (wi < 4) ? (2 * wi) : (2 * (wi - 4) + 1);
        dst[(bb << 5) + (pw << 2) + (li & 3)] = (signed char)dno_gi_q1(row[i], inv);
    }
}

// 第 3 版の本体。TPW = 1 warp が持つトークン数 (16 -> BM 128、32 -> BM 256)。
// 活性のスケールは行で一定 (quant2) なので、b ループの中では読まない。
//
// task 4991: k 方向の分割 (`nsplit` / `kslice`) と k 端数 (`tail_blk`) を足した。
// nsplit = 1 / kslice = 0 のときは従来と 1 命令も変わらない。nsplit > 1 では
// k のステップを nsplit 個に切り、kslice 番目だけを回して `out` に部分和を書く
// (呼び出し側が kslice ごとに別の置き場を渡し、s 昇順で足す)。端数
// (n_in が GI_BK の倍数でない形。mix up は k = 320 で 32 要素ブロックが
// 10 個 = 8 + 2) は最後のスライスだけが 1 ステップとして回す。
template <int TPW>
__device__ __forceinline__ void dno_gi_body2(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes, int nsplit, int kslice)
{
    constexpr int NTOK = TPW / 16;  // A 断片の本数

    __shared__ __align__(16) unsigned char sW[2 * GI_BN * GI_LD];
    __shared__ __align__(16) unsigned short sWd[2 * GI_BLOCKS * GI_BN];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * GI_BN;
    const int m0 = (int)blockIdx.y * (GI_BM * NTOK);
    const int nblk = n_in >> 5;
    const int nstep_all = nblk / GI_BLOCKS;
    // task 4991: k の端数 (n_in が GI_BK の倍数でない形)。
    const int tail_blk = nblk - nstep_all * GI_BLOCKS;
    // task 4991: このブロックが回す k ステップの範囲 [st0, st1)。
    const int per = (nstep_all + nsplit - 1) / nsplit;
    const int st0 = (kslice < nsplit) ? kslice * per : nstep_all;
    const int st1 = min(nstep_all, st0 + per);
    const int tail_here = (tail_blk > 0 && kslice == nsplit - 1) ? 1 : 0;
    // st0 が端数ステップ以降を指すスライス (nsplit が k ステップ数より深い) は
    // 本ステップを持たない。端数は最後のスライスだけが回す。
    const int st0c = (st0 < nstep_all) ? st0 : nstep_all;
    const int nfull = (st0 < nstep_all) ? (st1 - st0) : 0;
    const int nsteps = nfull + tail_here;

    const int wr = tid >> 2;
    const int wc = tid & 3;

    int tok[NTOK][2];
    float dx[NTOK][2];
#pragma unroll
    for (int r = 0; r < NTOK; ++r) {
        tok[r][0] = m0 + warp * TPW + r * 16 + g;
        tok[r][1] = tok[r][0] + 8;
        dx[r][0] = (tok[r][0] < nt) ? __half2float(xs[(size_t)tok[r][0] * (size_t)nblk]) : 0.0f;
        dx[r][1] = (tok[r][1] < nt) ? __half2float(xs[(size_t)tok[r][1] * (size_t)nblk]) : 0.0f;
    }

    float facc[8][NTOK][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int r = 0; r < NTOK; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) facc[j][r][i] = 0.0f;

    // task 4991: このスライスに仕事が無い (nsplit が k ステップ数より深い) ときは
    // 先読みをしない。しないと st0 が行の外を指し、cp.async の commit と wait の
    // 対応も崩れる (facc は 0 のままなので epilogue は 0 を書く)。
    if (nsteps > 0) {
        if (st0c == nstep_all) {
            // task 4991: 端数ステップだけのスライス (同期コピー)。
            dno_gi_fill_tail(sW, w, n0, row_bytes, st0c, st0c & 1, tail_blk);
        } else {
            dno_gi_fill(sW, w, n0, row_bytes, st0c, st0c & 1, wr, wc);
        }
        dno_gi_cp_commit();
    }

    for (int i = 0; i < nsteps; ++i) {
        const int st = st0c + i;
        const int cur = st & 1;
        if (i + 1 < nsteps) {
            const int nxt = st + 1;
            if (nxt == nstep_all) {
                dno_gi_fill_tail(sW, w, n0, row_bytes, nxt, nxt & 1, tail_blk);
            } else {
                dno_gi_fill(sW, w, n0, row_bytes, nxt, nxt & 1, wr, wc);
            }
            dno_gi_cp_commit();
            dno_gi_cp_wait<1>();
        } else {
            dno_gi_cp_wait<0>();
        }
        __syncthreads();

        dno_gi_sfill(sW, sWd, cur, tid);
        __syncthreads();

        const unsigned char* base = sW + cur * (GI_BN * GI_LD);
        const unsigned short* db = sWd + cur * (GI_BLOCKS * GI_BN);
        // task 4991: 端数ステップは tail_blk 本だけ回す (残りは 0 埋めで、
        // 積むと 0 になるが、そもそも読まない)。
        const int nb = (st == nstep_all) ? tail_blk : GI_BLOCKS;

#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const int k0 = st * GI_BK + b * 32;
            unsigned int a[NTOK][4];
#pragma unroll
            for (int r = 0; r < NTOK; ++r) {
                if (tok[r][0] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    a[r][0] = v.x;
                    a[r][2] = v.y;
                } else {
                    a[r][0] = 0u;
                    a[r][2] = 0u;
                }
                if (tok[r][1] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    a[r][1] = v.x;
                    a[r][3] = v.y;
                } else {
                    a[r][1] = 0u;
                    a[r][3] = 0u;
                }
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned char* wq = base + (j * 8 + g) * GI_LD + b * 34;
                unsigned int b0, b1;
                if (b & 1) {
                    b0 = *reinterpret_cast<const unsigned int*>(wq + 2 + 4 * t);
                    b1 = *reinterpret_cast<const unsigned int*>(wq + 2 + 16 + 4 * t);
                } else {
                    b0 = dno_gi_ldu32(wq + 2 + 4 * t);
                    b1 = dno_gi_ldu32(wq + 2 + 16 + 4 * t);
                }
                // dW (32 要素ブロックのスケール) は A 断片で共通なので 1 回だけ読む
                const __half2 h2 = *reinterpret_cast<const __half2*>(
                    db + b * GI_BN + j * 8 + 2 * t);
                const float2 f2 = __half22float2(h2);
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                    dno_gi_mma(c0, c1, c2, c3, a[r][0], a[r][1], a[r][2], a[r][3],
                               b0, b1);
                    facc[j][r][0] = fmaf((float)(int)c0, f2.x, facc[j][r][0]);
                    facc[j][r][1] = fmaf((float)(int)c1, f2.y, facc[j][r][1]);
                    facc[j][r][2] = fmaf((float)(int)c2, f2.x, facc[j][r][2]);
                    facc[j][r][3] = fmaf((float)(int)c3, f2.y, facc[j][r][3]);
                }
            }
        }
        __syncthreads();
    }

    // ---- 書き出し (行スケールをここで 1 回だけ掛ける) ----
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
#pragma unroll
        for (int r = 0; r < NTOK; ++r) {
            if (tok[r][0] < nt) {
                float* dst = out + (size_t)tok[r][0] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][0] * dx[r][0], facc[j][r][1] * dx[r][0]);
            }
            if (tok[r][1] < nt) {
                float* dst = out + (size_t)tok[r][1] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][2] * dx[r][1], facc[j][r][3] * dx[r][1]);
            }
        }
    }
}

// w3: 1 warp = 32 トークン (1 ブロック = 256 トークン)。重みの読みが半分になる。
extern "C" __global__ void dno_gemm_tc_i8_w3(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    dno_gi_body2<32>(w, xq, xs, out, nt, n_in, n_out, row_bytes, 1, 0);
}

// task 4991: w3 の k 分割 + k 端数版。grid.z = nsplit で k を切り、部分和を
// out + z * nt * n_out に書く (呼び出し側が s 昇順で足す)。nsplit = 1 のときは
// w3 と同じ置き場 (out そのもの) に書く。k 端数 (n_in % 256 != 0、32 の倍数)
// は最後のスライスが 1 ステップとして回す。
extern "C" __global__ void dno_gemm_tc_i8_w3k(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes, int nsplit)
{
    // 部分和の置き場は [z][nt][n_out] (呼び出し側が s 昇順で足す)。
    float* o = out + (size_t)blockIdx.z * (size_t)nt * (size_t)n_out;
    dno_gi_body2<32>(w, xq, xs, o, nt, n_in, n_out, row_bytes, nsplit,
                     (int)blockIdx.z);
}

// w4: 1 warp = 16 トークン (1 ブロック = 128 トークン)。レジスタは旧版と同じ。
extern "C" __global__ void dno_gemm_tc_i8_w4(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    dno_gi_body2<16>(w, xq, xs, out, nt, n_in, n_out, row_bytes, 1, 0);
}

// ---------------------------------------------------------------------------
// task 4611: w3 (`dno_gi_body2<32>`) の最適化版 (`DENNO_PF_I8W3_OPT`)。
//
// ncu t4611a (sm_120、ssm qkv の形) の読み:
//   - 164 regs / 36.9 KB smem で 1 block/SM = 8 warp (占有 16.7%)
//   - warp stall: wait 28% / barrier 27.5% / mio_throttle 19.5% /
//     long_scoreboard 8% / math_pipe 8%
//   - tensor pipe 26%、issue slots 35.7% (レイテンシ律速)
// 対策は 2 つ。どちらも数値の流れ (k 昇順・b 昇順・c*dW*dX の f32 fma) を
// 1 命令も変えないので、出力は w3 と**ビット一致**する。
//   (1) ブロック別スケールの詰め直し (sWd) を、その 16 B チャンクを cp.async で
//       運んだスレッド自身が行い、重みの流し込みも barrier の後ろへ移す。
//       これでステップあたりの `__syncthreads` が 3 -> 1 になる。
//       34 B ブロックの d (先頭 2 B) は必ず 16 B チャンク 0,2,4,...,14 の中に
//       入る。チャンク c は wc = c&3 のスレッドが運ぶので、wc=0 が偶数 b、
//       wc=2 が奇数 b を受け持つ (自分の cp.async group は wait 済み)。
//       次のステップの流し込み先は (st+1)&1 = (st-1)&1 で、barrier を越えた
//       時点で前ステップの compute は全ワープで終わっているので上書きしてよい。
//   (2) 活性 (A 断片) のグローバル読みを 1 個先の b まで先読みする。b ループは
//       `#pragma unroll 1` のままなので、先読みした 8 レジスタ分だけ
//       long_scoreboard (グローバル読みのレイテンシ) が隠れる。
// ---------------------------------------------------------------------------
template <int TPW>
__device__ __forceinline__ void dno_gi_body2o(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    constexpr int NTOK = TPW / 16;  // A 断片の本数

    __shared__ __align__(16) unsigned char sW[2 * GI_BN * GI_LD];
    __shared__ __align__(16) unsigned short sWd[2 * GI_BLOCKS * GI_BN];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * GI_BN;
    const int m0 = (int)blockIdx.y * (GI_BM * NTOK);
    const int nstep = (n_in >> 5) / GI_BLOCKS;
    const int nblk = n_in >> 5;

    const int wr = tid >> 2;
    const int wc = tid & 3;

    int tok[NTOK][2];
    float dx[NTOK][2];
#pragma unroll
    for (int r = 0; r < NTOK; ++r) {
        tok[r][0] = m0 + warp * TPW + r * 16 + g;
        tok[r][1] = tok[r][0] + 8;
        dx[r][0] = (tok[r][0] < nt) ? __half2float(xs[(size_t)tok[r][0] * (size_t)nblk]) : 0.0f;
        dx[r][1] = (tok[r][1] < nt) ? __half2float(xs[(size_t)tok[r][1] * (size_t)nblk]) : 0.0f;
    }

    float facc[8][NTOK][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int r = 0; r < NTOK; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) facc[j][r][i] = 0.0f;

    dno_gi_fill(sW, w, n0, row_bytes, 0, 0, wr, wc);
    dno_gi_cp_commit();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        // 現在のステップの cp.async group を待つ (in-flight は常に 1 本)。
        dno_gi_cp_wait<0>();

        // (1) 自分のチャンクが運んだ d を sWd へ詰め直す (barrier の前に置く)。
        {
            const unsigned char* sr = sW + cur * (GI_BN * GI_LD) + wr * GI_LD;
            unsigned short* sd = sWd + cur * (GI_BLOCKS * GI_BN) + wr;
            if (wc == 0) {
#pragma unroll
                for (int b = 0; b < GI_BLOCKS; b += 2)
                    sd[b * GI_BN] = *reinterpret_cast<const unsigned short*>(sr + b * 34);
            } else if (wc == 2) {
#pragma unroll
                for (int b = 1; b < GI_BLOCKS; b += 2)
                    sd[b * GI_BN] = *reinterpret_cast<const unsigned short*>(sr + b * 34);
            }
        }
        __syncthreads();

        // 次のステップの重みを流し込む。書き先は (st+1)&1 = (st-1)&1 で、
        // 全ワープがこの barrier を越えている = 前ステップの compute は終わって
        // いるので、上書きしてよい (これでステップの barrier が 1 回で済む)。
        if (st + 1 < nstep) {
            dno_gi_fill(sW, w, n0, row_bytes, st + 1, (st + 1) & 1, wr, wc);
            dno_gi_cp_commit();
        }

        const unsigned char* base = sW + cur * (GI_BN * GI_LD);
        const unsigned short* db = sWd + cur * (GI_BLOCKS * GI_BN);

        // (2) b=0 の A 断片を先に読む。
        unsigned int an[NTOK][4];
        {
            const int k0 = st * GI_BK;
#pragma unroll
            for (int r = 0; r < NTOK; ++r) {
                if (tok[r][0] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    an[r][0] = v.x;
                    an[r][2] = v.y;
                } else {
                    an[r][0] = 0u;
                    an[r][2] = 0u;
                }
                if (tok[r][1] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    an[r][1] = v.x;
                    an[r][3] = v.y;
                } else {
                    an[r][1] = 0u;
                    an[r][3] = 0u;
                }
            }
        }

#pragma unroll 1
        for (int b = 0; b < GI_BLOCKS; ++b) {
            unsigned int a[NTOK][4];
#pragma unroll
            for (int r = 0; r < NTOK; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) a[r][i] = an[r][i];
            // 次の b の A 断片を先に発行する (レイテンシを 1 反復ぶん隠す)。
            if (b + 1 < GI_BLOCKS) {
                const int k0n = st * GI_BK + (b + 1) * 32;
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    if (tok[r][0] < nt) {
                        const signed char* p =
                            xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0n;
                        const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                        an[r][0] = v.x;
                        an[r][2] = v.y;
                    } else {
                        an[r][0] = 0u;
                        an[r][2] = 0u;
                    }
                    if (tok[r][1] < nt) {
                        const signed char* p =
                            xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0n;
                        const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                        an[r][1] = v.x;
                        an[r][3] = v.y;
                    } else {
                        an[r][1] = 0u;
                        an[r][3] = 0u;
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned char* wq = base + (j * 8 + g) * GI_LD + b * 34;
                unsigned int b0, b1;
                if (b & 1) {
                    b0 = *reinterpret_cast<const unsigned int*>(wq + 2 + 4 * t);
                    b1 = *reinterpret_cast<const unsigned int*>(wq + 2 + 16 + 4 * t);
                } else {
                    b0 = dno_gi_ldu32(wq + 2 + 4 * t);
                    b1 = dno_gi_ldu32(wq + 2 + 16 + 4 * t);
                }
                const __half2 h2 = *reinterpret_cast<const __half2*>(
                    db + b * GI_BN + j * 8 + 2 * t);
                const float2 f2 = __half22float2(h2);
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                    dno_gi_mma(c0, c1, c2, c3, a[r][0], a[r][1], a[r][2], a[r][3],
                               b0, b1);
                    facc[j][r][0] = fmaf((float)(int)c0, f2.x, facc[j][r][0]);
                    facc[j][r][1] = fmaf((float)(int)c1, f2.y, facc[j][r][1]);
                    facc[j][r][2] = fmaf((float)(int)c2, f2.x, facc[j][r][2]);
                    facc[j][r][3] = fmaf((float)(int)c3, f2.y, facc[j][r][3]);
                }
            }
        }
    }

    // ---- 書き出し (行スケールをここで 1 回だけ掛ける) ----
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
#pragma unroll
        for (int r = 0; r < NTOK; ++r) {
            if (tok[r][0] < nt) {
                float* dst = out + (size_t)tok[r][0] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][0] * dx[r][0], facc[j][r][1] * dx[r][0]);
            }
            if (tok[r][1] < nt) {
                float* dst = out + (size_t)tok[r][1] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][2] * dx[r][1], facc[j][r][3] * dx[r][1]);
            }
        }
    }
}

// task 4611: w3 の最適化版 (barrier 半減 + A 断片の先読み)。数値は w3 とビット一致。
// `DENNO_PF_I8W3_OPT=1` で選ばれる (既定 off)。
extern "C" __global__ void dno_gemm_tc_i8_w3o(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    dno_gi_body2o<32>(w, xq, xs, out, nt, n_in, n_out, row_bytes);
}

// ---------------------------------------------------------------------------
// task 4656: 占有を 2 ブロック/SM (33.3%) へ上げる版 (`DENNO_PF_I8W3_OPT2`、
// 既定 off、`dno_gemm_tc_i8_w3p`)。
//
// ncu t4611a の読み: w3 は 164 regs / 36.86 KB smem で 1 block/SM (占有 16.7%)、
// barrier stall 27.5% は「他ブロックが barrier 待ちを埋められない」ことの
// 帰結。w3o は barrier を 1/3 にしたが占有は 16.7% のまま。
//
// ここでは 1 ブロックの出力行を 64 -> 32 にして、smem とアキュムレータを
// 半分にする (どちらも 2 ブロック/SM の条件を満たす):
//   - sW 2 x 32 x 272 = 17,408 B、sWd 2 x 8 x 32 = 512 B -> 18,432 B (<= 32 KB)
//   - facc は [4][NTOK][4] = 32 本 (w3o は 64 本)
//   - __launch_bounds__(256, 2) で 128 regs/thread 以下を強制
// 数値の流れ (k 昇順 -> b 昇順 -> c*dW*dX の f32 fma) は w3o と 1 命令も
// 変えない。タイルの切り方だけが違うので、出力は w3 と**ビット一致**する。
// 重みの流し込みは 1 行 8 スレッド (wc = 0..7、チャンク c = wc, wc+8, wc+16)。
// ---------------------------------------------------------------------------
template <int NB>
__device__ __forceinline__ void dno_gi_fill_p(unsigned char* sW,
                                              const unsigned char* __restrict__ w,
                                              int n0, int row_bytes, int st, int stage,
                                              int wr, int wc)
{
    const unsigned char* src = w + (size_t)(n0 + wr) * row_bytes + (size_t)st * GI_LD;
    unsigned char* dst = sW + stage * (NB * GI_LD) + wr * GI_LD;
#pragma unroll
    for (int c = wc; c < 17; c += 8) {
        dno_gi_cp16(dst + c * 16, src + c * 16);
    }
}

template <int TPW, int NB>
__device__ __forceinline__ void dno_gi_body2p(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    constexpr int NTOK = TPW / 16;  // A 断片の本数
    constexpr int NJ = NB / 8;      // j (8 出力行) の本数

    __shared__ __align__(16) unsigned char sW[2 * NB * GI_LD];
    __shared__ __align__(16) unsigned short sWd[2 * GI_BLOCKS * NB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * NB;
    const int m0 = (int)blockIdx.y * (GI_BM * NTOK);
    const int nstep = (n_in >> 5) / GI_BLOCKS;
    const int nblk = n_in >> 5;

    const int wr = tid >> 3;  // 行 (0..NB-1)
    const int wc = tid & 7;   // 16 B チャンクの担当 (0..7)

    int tok[NTOK][2];
    float dx[NTOK][2];
#pragma unroll
    for (int r = 0; r < NTOK; ++r) {
        tok[r][0] = m0 + warp * TPW + r * 16 + g;
        tok[r][1] = tok[r][0] + 8;
        dx[r][0] = (tok[r][0] < nt) ? __half2float(xs[(size_t)tok[r][0] * (size_t)nblk]) : 0.0f;
        dx[r][1] = (tok[r][1] < nt) ? __half2float(xs[(size_t)tok[r][1] * (size_t)nblk]) : 0.0f;
    }

    float facc[NJ][NTOK][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int r = 0; r < NTOK; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) facc[j][r][i] = 0.0f;

    dno_gi_fill_p<NB>(sW, w, n0, row_bytes, 0, 0, wr, wc);
    dno_gi_cp_commit();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        dno_gi_cp_wait<0>();

        // (1) 自分の行の d を sWd へ詰め直す (barrier の前)。
        if (wc == 0) {
            const unsigned char* sr = sW + cur * (NB * GI_LD) + wr * GI_LD;
            unsigned short* sd = sWd + cur * (GI_BLOCKS * NB) + wr;
#pragma unroll
            for (int b = 0; b < GI_BLOCKS; ++b)
                sd[b * NB] = *reinterpret_cast<const unsigned short*>(sr + b * 34);
        }
        __syncthreads();

        // 次のステップの重みを流し込む (書き先は前ステップの stage)。
        if (st + 1 < nstep) {
            dno_gi_fill_p<NB>(sW, w, n0, row_bytes, st + 1, (st + 1) & 1, wr, wc);
            dno_gi_cp_commit();
        }

        const unsigned char* base = sW + cur * (NB * GI_LD);
        const unsigned short* db = sWd + cur * (GI_BLOCKS * NB);

        // (2) b=0 の A 断片を先に読む。
        unsigned int an[NTOK][4];
        {
            const int k0 = st * GI_BK;
#pragma unroll
            for (int r = 0; r < NTOK; ++r) {
                if (tok[r][0] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    an[r][0] = v.x;
                    an[r][2] = v.y;
                } else {
                    an[r][0] = 0u;
                    an[r][2] = 0u;
                }
                if (tok[r][1] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    an[r][1] = v.x;
                    an[r][3] = v.y;
                } else {
                    an[r][1] = 0u;
                    an[r][3] = 0u;
                }
            }
        }

#pragma unroll 1
        for (int b = 0; b < GI_BLOCKS; ++b) {
            unsigned int a[NTOK][4];
#pragma unroll
            for (int r = 0; r < NTOK; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) a[r][i] = an[r][i];
            if (b + 1 < GI_BLOCKS) {
                const int k0n = st * GI_BK + (b + 1) * 32;
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    if (tok[r][0] < nt) {
                        const signed char* p =
                            xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0n;
                        const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                        an[r][0] = v.x;
                        an[r][2] = v.y;
                    } else {
                        an[r][0] = 0u;
                        an[r][2] = 0u;
                    }
                    if (tok[r][1] < nt) {
                        const signed char* p =
                            xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0n;
                        const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                        an[r][1] = v.x;
                        an[r][3] = v.y;
                    } else {
                        an[r][1] = 0u;
                        an[r][3] = 0u;
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const unsigned char* wq = base + (j * 8 + g) * GI_LD + b * 34;
                unsigned int b0, b1;
                if (b & 1) {
                    b0 = *reinterpret_cast<const unsigned int*>(wq + 2 + 4 * t);
                    b1 = *reinterpret_cast<const unsigned int*>(wq + 2 + 16 + 4 * t);
                } else {
                    b0 = dno_gi_ldu32(wq + 2 + 4 * t);
                    b1 = dno_gi_ldu32(wq + 2 + 16 + 4 * t);
                }
                const __half2 h2 = *reinterpret_cast<const __half2*>(
                    db + b * NB + j * 8 + 2 * t);
                const float2 f2 = __half22float2(h2);
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                    dno_gi_mma(c0, c1, c2, c3, a[r][0], a[r][1], a[r][2], a[r][3],
                               b0, b1);
                    facc[j][r][0] = fmaf((float)(int)c0, f2.x, facc[j][r][0]);
                    facc[j][r][1] = fmaf((float)(int)c1, f2.y, facc[j][r][1]);
                    facc[j][r][2] = fmaf((float)(int)c2, f2.x, facc[j][r][2]);
                    facc[j][r][3] = fmaf((float)(int)c3, f2.y, facc[j][r][3]);
                }
            }
        }
    }

    // ---- 書き出し (行スケールをここで 1 回だけ掛ける) ----
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int col = n0 + j * 8 + 2 * t;
#pragma unroll
        for (int r = 0; r < NTOK; ++r) {
            if (tok[r][0] < nt) {
                float* dst = out + (size_t)tok[r][0] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][0] * dx[r][0], facc[j][r][1] * dx[r][0]);
            }
            if (tok[r][1] < nt) {
                float* dst = out + (size_t)tok[r][1] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][2] * dx[r][1], facc[j][r][3] * dx[r][1]);
            }
        }
    }
}

// task 4656: 2 ブロック/SM 版 (出力行 32 / ブロック、18,432 B smem、32 本の
// アキュムレータ)。数値は w3 とビット一致。`DENNO_PF_I8W3_OPT2=1` で選ばれる。
extern "C" __global__ void __launch_bounds__(256, 2) dno_gemm_tc_i8_w3p(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    dno_gi_body2p<32, GI_P_BN>(w, xq, xs, out, nt, n_in, n_out, row_bytes);
}

// ===========================================================================
// task 4321: P4296 の行スケール版 (`dno_gemm_tc_i8_w3`) に、P4301 の
// **重みの 4 B/8 B 整列詰め替え**を重ねた版 (`DENNO_PF_Q8_I8MMA5`)。
//
// P4291 / P4296 の ncu が「過剰 smem wavefront 24-27%」を出した原因は、Q8_0 の
// 1 ブロックが 34 B で qs の先頭が `34*b + 2` にあり、b が偶数だと 4 B 整列で
// ないこと (`ld.shared.u16` x2)。P4301 は重みを global で 1 回だけ詰め替えて
// 8 B 整列の `ld.shared.v2.b32` 1 本で B 断片を読む形にし、旧 `w` カーネルで
// -11.2% (ビット一致) を出した。ただし P4301 は P4296 (行スケール = w3) より
// 前に枝分かれしたので、w3 はまだ 2 mod 4 の smem 読みをしている。
//
// ここでは w3 の本体 (`dno_gi_body2`) の**数値の流れを 1 命令も変えず**に、
// 重みの置き場所だけを詰め替え版へ差し替える:
//   - qs: `[row][kb][32 B]`。32 B の中はレーン t が読む 2 語
//     (k 4t..4t+3 / k 16+4t..+3) を 8 B で隣り合う順に置く (活性の xq と同じ語順)。
//   - d : `[kb][row]` の f16 に転置 (GEMM は smem へ 4 B 単位で写すだけ)。
//   - smem の行ストライド 288 B (8 x 32 B + 32 B 詰め物)。8 B 読みでは半 warp
//     16 レーンが 128 B を覆い、`288*g mod 128 = 32*g` なので衝突しない。
//   - ブロック別スケールの詰め直し (`dno_gi_sfill`) が消え、ステップあたりの
//     `__syncthreads` が 3 -> 2 になる (P4301 と同じ)。
//
// 数値: 積算順 (k 昇順 -> 32 要素ブロック昇順 -> dW*dX の f32 fma) も量子化の
// 数学も w3 と同一。したがって w3 と**ビット一致**する (lab の md5 で確認)。
// ゲート `DENNO_PF_Q8_I8MMA5` を `=0` にすると w3 へ戻る。
//
// エントリ名を `_w6` / `_pack5` にしたのは、P4301 (`_w5` / `_pack`、別枝) と
// 名前がぶつからないようにするため。
// ===========================================================================

// 1 行の smem ストライド (8 ブロック x 32 B + 32 B の詰め物)。値の行に
// コメントを付けないこと (kernel_invariants が行末までを値として読む)。
#define GI5_ROW 288
#define GI5_SMEM 36864
#define GI5_SWD 1024
#define GI5_PACK_ROWS 64

// 2 B 整列の位置から 4 B を読む (34 B ブロックの qs は偶数ブロックで 2 mod 4)。
// 整列していれば 1 本、2 mod 4 なら 4 B 下を 2 本読んで funnel shift する
// (奇数ブロックは整列なので、行末を越えて読むことはない)。
__device__ __forceinline__ unsigned int dno_g5_ld4(const unsigned char* p)
{
    if ((((unsigned long long)p) & 3ull) == 0ull) {
        return *reinterpret_cast<const unsigned int*>(p);
    }
    const unsigned int* a = reinterpret_cast<const unsigned int*>(p - 2);
    return __funnelshift_r(a[0], a[1], 16);
}

// 重みを詰め替える。1 ブロック = 1 k ステップ (8 ブロック) x 64 行。
//   qs: 8 B 単位 (64 行 x 8 ブロック x 4 単位 = 2048) を 256 スレッドで 8 回
//   d : f16 512 個を 256 スレッドで 2 回
extern "C" __global__ void dno_gemm_tc_i8_pack5(
    const unsigned char* __restrict__ w,  // [n_out][row_bytes] の Q8_0
    signed char* __restrict__ qs,         // [n_out][nblk][32]
    __half* __restrict__ dp,              // [nblk][n_out]
    int n_out, int n_in, int row_bytes)
{
    const int tid = threadIdx.x;
    const int nblk = n_in >> 5;
    const int st = (int)blockIdx.x;
    const int n0 = (int)blockIdx.y * GI5_PACK_ROWS;
    const int kb0 = st * 8;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int u = tid + i * 256;
        const int r = u >> 5;        // 行 (0..63)
        const int rest = u & 31;     // b*4 + t
        const int b = rest >> 2;
        const int t = rest & 3;
        const int row = n0 + r;
        const int kb = kb0 + b;
        if (row >= n_out || kb >= nblk) continue;
        const unsigned char* src = w + (size_t)row * (size_t)row_bytes + (size_t)kb * 34;
        unsigned int* dst = reinterpret_cast<unsigned int*>(
            qs + ((size_t)row * (size_t)nblk + (size_t)kb) * 32 + 8 * t);
        dst[0] = dno_g5_ld4(src + 2 + 4 * t);
        dst[1] = dno_g5_ld4(src + 2 + 16 + 4 * t);
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;  // b*64 + r
        const int b = idx >> 6;
        const int r = idx & 63;
        const int row = n0 + r;
        const int kb = kb0 + b;
        if (row >= n_out || kb >= nblk) continue;
        const unsigned short h = *reinterpret_cast<const unsigned short*>(
            w + (size_t)row * (size_t)row_bytes + (size_t)kb * 34);
        dp[(size_t)kb * (size_t)n_out + (size_t)row] = __ushort_as_half(h);
    }
}

// 1 ステップぶんの qs (64 行 x 256 B) を smem へ流し込む (cp.async 16 B)。
//   wr = 行 (0..63)、wc = 16 B チャンクの担当 (0..3)。16 チャンクを 4 本で回す。
__device__ __forceinline__ void dno_gi5_fill(unsigned char* sQ,
                                             const signed char* __restrict__ qs,
                                             int n0, int nblk, int st, int stage,
                                             int wr, int wc)
{
    const int row = n0 + wr;
    const int kb0 = st * 8;
    const signed char* src = qs + ((size_t)row * (size_t)nblk + (size_t)kb0) * 32;
    unsigned char* dst = sQ + stage * (GI5_PACK_ROWS * GI5_ROW) + wr * GI5_ROW;
#pragma unroll
    for (int c = wc; c < 16; c += 4) {
        const int b = c >> 1;
        dno_gi_cp16(dst + b * 32 + (c & 1) * 16, src + b * 32 + (c & 1) * 16);
    }
}

// ブロック別スケールを [kb][row] のグローバルから sWd へ写す (4 B 単位)。
// 256 スレッドで 512 個の f16 = 1 スレッド 2 個。
__device__ __forceinline__ void dno_gi5_dfill(unsigned short* sWd,
                                              const __half* __restrict__ dp,
                                              int n0, int n_out, int st, int stage,
                                              int tid)
{
    const int b = tid >> 5;             // 0..7
    const int r2 = (tid & 31) * 2;      // 0..62 (偶数)
    const int kb = st * 8 + b;
    const unsigned int v = *reinterpret_cast<const unsigned int*>(
        dp + (size_t)kb * (size_t)n_out + (size_t)n0 + (size_t)r2);
    *reinterpret_cast<unsigned int*>(sWd + stage * (8 * 64) + b * 64 + r2) = v;
}

// 第 5 版の本体。TPW = 1 warp が持つトークン数 (32 -> BM 256 = w3 と同じ)。
// 数値の流れは `dno_gi_body2` と同一で、重みの読みだけが詰め替え版。
template <int TPW>
__device__ __forceinline__ void dno_gi5_body(
    const signed char* __restrict__ qs,
    const __half* __restrict__ dp,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out)
{
    constexpr int NTOK = TPW / 16;  // A 断片の本数

    __shared__ __align__(16) unsigned char sQ[GI5_SMEM];
    __shared__ __align__(16) unsigned short sWd[GI5_SWD];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * GI_BN;
    const int m0 = (int)blockIdx.y * (GI_BM * NTOK);
    const int nblk = n_in >> 5;
    const int nstep = nblk / GI_BLOCKS;

    const int wr = tid >> 2;
    const int wc = tid & 3;

    int tok[NTOK][2];
    float dx[NTOK][2];
#pragma unroll
    for (int r = 0; r < NTOK; ++r) {
        tok[r][0] = m0 + warp * TPW + r * 16 + g;
        tok[r][1] = tok[r][0] + 8;
        dx[r][0] = (tok[r][0] < nt) ? __half2float(xs[(size_t)tok[r][0] * (size_t)nblk]) : 0.0f;
        dx[r][1] = (tok[r][1] < nt) ? __half2float(xs[(size_t)tok[r][1] * (size_t)nblk]) : 0.0f;
    }

    float facc[8][NTOK][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int r = 0; r < NTOK; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) facc[j][r][i] = 0.0f;

    // ---- 先頭ステップを流し込む (重みは cp.async、スケールは 4 B 読み) ----
    dno_gi5_fill(sQ, qs, n0, nblk, 0, 0, wr, wc);
    dno_gi_cp_commit();
    dno_gi5_dfill(sWd, dp, n0, n_out, 0, 0, tid);

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        if (st + 1 < nstep) {
            dno_gi5_fill(sQ, qs, n0, nblk, st + 1, (st + 1) & 1, wr, wc);
            dno_gi_cp_commit();
            dno_gi_cp_wait<1>();
        } else {
            dno_gi_cp_wait<0>();
        }
        __syncthreads();

        const unsigned char* base = sQ + cur * (GI5_PACK_ROWS * GI5_ROW);
        const unsigned short* db = sWd + cur * (8 * 64);

#pragma unroll 1
        for (int b = 0; b < GI_BLOCKS; ++b) {
            const int k0 = st * GI_BK + b * 32;
            unsigned int a[NTOK][4];
#pragma unroll
            for (int r = 0; r < NTOK; ++r) {
                if (tok[r][0] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    a[r][0] = v.x;
                    a[r][2] = v.y;
                } else {
                    a[r][0] = 0u;
                    a[r][2] = 0u;
                }
                if (tok[r][1] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    a[r][1] = v.x;
                    a[r][3] = v.y;
                } else {
                    a[r][1] = 0u;
                    a[r][3] = 0u;
                }
            }

            unsigned int c[8][NTOK][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // 8 B 整列 (b0 = k 4t..4t+3、b1 = k 16+4t..+3 が隣り合う)。
                const uint2 v = *reinterpret_cast<const uint2*>(
                    base + (j * 8 + g) * GI5_ROW + b * 32 + 8 * t);
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    c[j][r][0] = 0u; c[j][r][1] = 0u;
                    c[j][r][2] = 0u; c[j][r][3] = 0u;
                    dno_gi_mma(c[j][r][0], c[j][r][1], c[j][r][2], c[j][r][3],
                               a[r][0], a[r][1], a[r][2], a[r][3], v.x, v.y);
                }
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(
                    db + b * GI_BN + j * 8 + 2 * t);
                const float2 f2 = __half22float2(h2);
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    facc[j][r][0] = fmaf((float)(int)c[j][r][0], f2.x, facc[j][r][0]);
                    facc[j][r][1] = fmaf((float)(int)c[j][r][1], f2.y, facc[j][r][1]);
                    facc[j][r][2] = fmaf((float)(int)c[j][r][2], f2.x, facc[j][r][2]);
                    facc[j][r][3] = fmaf((float)(int)c[j][r][3], f2.y, facc[j][r][3]);
                }
            }
        }

        // ---- 次のステップのスケールを写す (誰もまだ読まない段へ) ----
        if (st + 1 < nstep) {
            dno_gi5_dfill(sWd, dp, n0, n_out, st + 1, (st + 1) & 1, tid);
        }
        __syncthreads();
    }

    // ---- 書き出し (行スケールをここで 1 回だけ掛ける) ----
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
#pragma unroll
        for (int r = 0; r < NTOK; ++r) {
            if (tok[r][0] < nt) {
                float* dst = out + (size_t)tok[r][0] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][0] * dx[r][0], facc[j][r][1] * dx[r][0]);
            }
            if (tok[r][1] < nt) {
                float* dst = out + (size_t)tok[r][1] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][2] * dx[r][1], facc[j][r][3] * dx[r][1]);
            }
        }
    }
}

// w6: 詰め替え済みの重み (qs, dp) を行スケール版 (w3 と同じ 1 warp = 32 トークン)
// で読む。起動形 (grid / 256 スレッド) は w3 と同じ。
extern "C" __global__ void dno_gemm_tc_i8_w6(
    const signed char* __restrict__ qs,
    const __half* __restrict__ dp,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out)
{
    dno_gi5_body<32>(qs, dp, xq, xs, out, nt, n_in, n_out);
}

// ===========================================================================
// task 4902: shared expert 用の small-tile int8 GEMM (`DENNO_PF_SHARED_I8_OPT`、
// `dno_gemm_tc_i8_w3s`)。
//
// shared expert の射影は gate/up が (N=640, K=2560)、down が (N=2560, K=640)。
// 既存の行スケール版 (w3o / w3p) は k ステップを Q8_0 ブロック 8 個 = 256 要素に
// 固定しているので K=640 (= 2.5 x 256) が割り切れない。ここでは 1 ステップを
// ブロック 4 個 = 128 要素に固定し、K=640 (5 ステップ) と K=2560 (20 ステップ) の
// 両方が割り切れるようにする。タイルは 128 トークン x 64 出力行 (1 warp = 16
// トークン)。
//
// 数値: 積算順は w3o と同一 (k 昇順 -> 32 要素ブロック昇順 -> c*dW の f32 fma、
// 最後に dX を 1 回)。タイルの切り方だけが違うので w3o とは丸めが変わる
// (prefill の射影はビット一致契約の外)。
//
// smem: sW 2 x 64 x 136 = 17,408 B + sWd 2 x 4 x 64 x 2 = 1,024 B = 18,432 B。
// `__launch_bounds__(256, 2)` で 2 ブロック/SM (33.3%) を狙う。
// ===========================================================================
#define GI_S_BN 64
#define GI_S_NBLK 4
#define GI_S_LD 136
#define GI_S_SMEM_BYTES 18432

// cp.async の 8 B 版 (136 B = 8 x 16 B + 8 B。16 B で読むと行末を越えるため)。
__device__ __forceinline__ void dno_gi_cp8(void* dst, const void* src)
{
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
}

// 1 ステップ (GI_S_NBLK x 32 = 128 要素 = 136 B) の重みを smem へ流し込む。
// 1 行 4 スレッド (wc = 0..3)。136 B = 17 x 8 B。
//
// 16 B の cp.async は使えない: ステップのバイト長 136 は 16 の倍数ではないので
// 奇数ステップの src が 8 剰余になり、cp.async の 16 B 整列要件に反する
// (lab t4902b で CUDA error 716 = misaligned address になった)。8 B は 136 も
// 行バイト数 (2720 / 680) も割り切るので、全チャンクを 8 B で運ぶ。
__device__ __forceinline__ void dno_gi_fill_s(unsigned char* sW,
                                              const unsigned char* __restrict__ w,
                                              int n0, int row_bytes, int st, int stage,
                                              int wr, int wc)
{
    const unsigned char* src = w + (size_t)(n0 + wr) * row_bytes + (size_t)st * GI_S_LD;
    unsigned char* dst = sW + stage * (GI_S_BN * GI_S_LD) + wr * GI_S_LD;
#pragma unroll
    for (int c = wc; c < 17; c += 4) {
        dno_gi_cp8(dst + c * 8, src + c * 8);
    }
}

template <int TPW>
__device__ __forceinline__ void dno_gi_body3(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    constexpr int NTOK = TPW / 16;  // A 断片の本数
    constexpr int NB = GI_S_BN;
    constexpr int NBLK = GI_S_NBLK;
    constexpr int LD = GI_S_LD;

    __shared__ __align__(16) unsigned char sW[2 * NB * LD];
    __shared__ __align__(16) unsigned short sWd[2 * NBLK * NB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * NB;
    const int m0 = (int)blockIdx.y * (GI_BM * NTOK);
    const int nstep = (n_in >> 5) / NBLK;
    const int nblk = n_in >> 5;

    const int wr = tid >> 2;  // 行 (0..63)
    const int wc = tid & 3;   // 8 B チャンクの担当 (0..3)

    int tok[NTOK][2];
    float dx[NTOK][2];
#pragma unroll
    for (int r = 0; r < NTOK; ++r) {
        tok[r][0] = m0 + warp * TPW + r * 16 + g;
        tok[r][1] = tok[r][0] + 8;
        dx[r][0] = (tok[r][0] < nt) ? __half2float(xs[(size_t)tok[r][0] * (size_t)nblk]) : 0.0f;
        dx[r][1] = (tok[r][1] < nt) ? __half2float(xs[(size_t)tok[r][1] * (size_t)nblk]) : 0.0f;
    }

    float facc[8][NTOK][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int r = 0; r < NTOK; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) facc[j][r][i] = 0.0f;

    dno_gi_fill_s(sW, w, n0, row_bytes, 0, 0, wr, wc);
    dno_gi_cp_commit();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        // 現在のステップの cp.async group を待つ (in-flight は常に 1 本)。
        dno_gi_cp_wait<0>();

        // 自分の 16 B チャンクが運んだ d を sWd へ詰め直す。ブロック b の d は
        // バイト位置 34*b で、チャンク 2*b (wc = 2*b) の中に入る (b < 4)。
        {
            const unsigned char* sr = sW + cur * (NB * LD) + wr * LD;
            unsigned short* sd = sWd + cur * (NBLK * NB) + wr;
            // ブロック b の d はチャンク 2*b の中 (wc = (2*b) & 3)。NBLK=4 なので
            // wc=0 が b=0,2、wc=2 が b=1,3 を運んでいる。
            if (wc == 0) {
                sd[0 * NB] = *reinterpret_cast<const unsigned short*>(sr + 0 * 34);
                sd[2 * NB] = *reinterpret_cast<const unsigned short*>(sr + 2 * 34);
            } else if (wc == 2) {
                sd[1 * NB] = *reinterpret_cast<const unsigned short*>(sr + 1 * 34);
                sd[3 * NB] = *reinterpret_cast<const unsigned short*>(sr + 3 * 34);
            }
        }
        __syncthreads();

        // 次のステップの重みを流し込む (前ステップの compute は barrier の向こう)。
        if (st + 1 < nstep) {
            dno_gi_fill_s(sW, w, n0, row_bytes, st + 1, (st + 1) & 1, wr, wc);
            dno_gi_cp_commit();
        }

        const unsigned char* base = sW + cur * (NB * LD);
        const unsigned short* db = sWd + cur * (NBLK * NB);

        // b=0 の A 断片を先に読む。
        unsigned int an[NTOK][4];
        {
            const int k0 = st * (NBLK * 32);
#pragma unroll
            for (int r = 0; r < NTOK; ++r) {
                if (tok[r][0] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    an[r][0] = v.x;
                    an[r][2] = v.y;
                } else {
                    an[r][0] = 0u;
                    an[r][2] = 0u;
                }
                if (tok[r][1] < nt) {
                    const signed char* p =
                        xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0;
                    const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                    an[r][1] = v.x;
                    an[r][3] = v.y;
                } else {
                    an[r][1] = 0u;
                    an[r][3] = 0u;
                }
            }
        }

#pragma unroll 1
        for (int b = 0; b < NBLK; ++b) {
            unsigned int a[NTOK][4];
#pragma unroll
            for (int r = 0; r < NTOK; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) a[r][i] = an[r][i];
            if (b + 1 < NBLK) {
                const int k0n = st * (NBLK * 32) + (b + 1) * 32;
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    if (tok[r][0] < nt) {
                        const signed char* p =
                            xq + (size_t)tok[r][0] * (size_t)n_in + (size_t)k0n;
                        const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                        an[r][0] = v.x;
                        an[r][2] = v.y;
                    } else {
                        an[r][0] = 0u;
                        an[r][2] = 0u;
                    }
                    if (tok[r][1] < nt) {
                        const signed char* p =
                            xq + (size_t)tok[r][1] * (size_t)n_in + (size_t)k0n;
                        const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);
                        an[r][1] = v.x;
                        an[r][3] = v.y;
                    } else {
                        an[r][1] = 0u;
                        an[r][3] = 0u;
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned char* wq = base + (j * 8 + g) * LD + b * 34;
                unsigned int b0, b1;
                if (b & 1) {
                    b0 = *reinterpret_cast<const unsigned int*>(wq + 2 + 4 * t);
                    b1 = *reinterpret_cast<const unsigned int*>(wq + 2 + 16 + 4 * t);
                } else {
                    b0 = dno_gi_ldu32(wq + 2 + 4 * t);
                    b1 = dno_gi_ldu32(wq + 2 + 16 + 4 * t);
                }
                const __half2 h2 = *reinterpret_cast<const __half2*>(
                    db + b * NB + j * 8 + 2 * t);
                const float2 f2 = __half22float2(h2);
#pragma unroll
                for (int r = 0; r < NTOK; ++r) {
                    unsigned int c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                    dno_gi_mma(c0, c1, c2, c3, a[r][0], a[r][1], a[r][2], a[r][3],
                               b0, b1);
                    facc[j][r][0] = fmaf((float)(int)c0, f2.x, facc[j][r][0]);
                    facc[j][r][1] = fmaf((float)(int)c1, f2.y, facc[j][r][1]);
                    facc[j][r][2] = fmaf((float)(int)c2, f2.x, facc[j][r][2]);
                    facc[j][r][3] = fmaf((float)(int)c3, f2.y, facc[j][r][3]);
                }
            }
        }
    }

    // ---- 書き出し (行スケールをここで 1 回だけ掛ける) ----
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
#pragma unroll
        for (int r = 0; r < NTOK; ++r) {
            if (tok[r][0] < nt) {
                float* dst = out + (size_t)tok[r][0] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][0] * dx[r][0], facc[j][r][1] * dx[r][0]);
            }
            if (tok[r][1] < nt) {
                float* dst = out + (size_t)tok[r][1] * n_out + col;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(facc[j][r][2] * dx[r][1], facc[j][r][3] * dx[r][1]);
            }
        }
    }
}

// shared expert 用 (128 トークン x 64 行、k ステップ 128 要素)。
extern "C" __global__ void __launch_bounds__(256, 2) dno_gemm_tc_i8_w3s(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ xq,
    const __half* __restrict__ xs,
    float* __restrict__ out,
    int nt, int n_in, int n_out, int row_bytes)
{
    dno_gi_body3<16>(w, xq, xs, out, nt, n_in, n_out, row_bytes);
}
