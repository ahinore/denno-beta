// denno CUDA prefill の expert GEMM の第 4 版 (task 4261)。
//
// 元は task 4106 の `kernels_exp_iq_tc8q2.cu`。tc8q2 は smem の bank 衝突を
// 消し、gu の epilogue を 32 列ブロックで閉じた版 (出力は tc8q とビット一致)。
// この版は **gu (IQ2_S) の重み読みだけ** を変える。
//
// # ncu 実測 (t4261ncu、int-auto 7bd97774、depth、sm_120)
//
//   dno_exp_tc8q2_gu_iq2s 572.3 us: 占有 31.1% (register 121 で 2 ブロック/SM)、
//     SM 32.9%、L1/TEX 30.8%、DRAM 4.0%、Waves 3.76。
//     ストールの内訳は **lg_throttle 69.9 cycle/命令 = 全体の 64.9%**
//     (L1 の LG 命令キューが詰まる)。過剰セクタ 78%
//     (グローバル読みの 32 B あたり有効 16.0 B、書き 4.4 B)。
//   dno_exp_tc8q2_dn_iq4nl 145.7 us、dno_exp_tc8q2_quant 25.3 us。
//
// # 変えたこと (数値は不変)
//
// gu の IQ2_S (82 B) と IQ3_XXS (98 B) の経路で、重みの量子化ブロックを
// **cp.async で smem へ先読み**してから smem 上でデコードする。tc8q2 は
// デコードのたびに 1 バイト単位のグローバル読み (d / qh / sc / qs / sg) を
// 4 レーン x 8 k ステップぶん発行していて、LG 命令キューが詰まっていた。
// 生バイトを 4 B ずつ (整列に丸めて) cp.async で積み、デコードは smem から
// 読む。cp.async は 1 スーパーブロック (256 要素 = 8 k ステップ) 先を読むので
// グローバル待ちは計算で隠れる。mma の断片・積の順・量子化の集合と丸めは
// tc8q2 と同一 = 出力はビット一致する (lab の md5 で確かめる)。
//
// smem: sRG/sRU 2 段 x 64 行 x 88 B x 2 本 = 22,528 B を足す
// (tc8q2 の 8.7 KB と合わせて 31.2 KB/ブロック。2 ブロック/SM は保てる)。
// デバイス側の確保は無い (smem だけ) = VRAM 中立。
//
// PTX (build_ptx.sh の `exp_iq_tc8q3`、compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_exp_iq_tc8q3.cu -o kernels_exp_iq_tc8q3.ptx

#include <cuda_fp16.h>
#include "kernels_exp_iq_tables.h"

// タイル。値の行にコメントを付けないこと (kernel_invariants が `#define` の
// 行末までを値として読む)。
#define T8Q2_BM 128
#define T8Q2_BN 64
#define T8Q2_LD 32
#define T8Q2_THREADS 256
// task 4416: BM=256 / 512 スレッドの gu 版 (`DENNO_PF_EXP_BM256`)。
// 1 ブロック = 256 トークン (16 warp x 16 行) で、重みのデコードは
// 前半 256 スレッド = gate、後半 256 スレッド = up の 1 枚ずつ。
#define T8Q2_BM2 256
#define T8Q2_THREADS2 512

// ---------------------------------------------------------------------------
// f16 -> f32 (kernels_exp_iq_tc.cu の dno_tcq_f16 と同一。NaN だけ手書き)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float t8q2_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ unsigned int t8q2_u32(const unsigned char* p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16)
           | ((unsigned int)p[3] << 24);
}

// ---------------------------------------------------------------------------
// int8 の表 (tc8q 版と同一)
// ---------------------------------------------------------------------------
__device__ const signed char t8q2_iq3xxs_i8[16] = {
    0, 8, 0, 25, 0, 41, 0, 57, 0, 74, 0, 90, 0, 107, 0, 127,
};
__device__ const signed char t8q2_iq2s_i8[16] = {
    0, 0, 24, 0, 0, 0, 74, 0, 0, 0, 127, 0, 0, 0, 0, 0,
};

__device__ __forceinline__ void t8q2_pack8(const int* v, unsigned int* lo, unsigned int* hi)
{
    *lo = ((unsigned int)v[0] & 0xffu) | (((unsigned int)v[1] & 0xffu) << 8)
          | (((unsigned int)v[2] & 0xffu) << 16) | (((unsigned int)v[3] & 0xffu) << 24);
    *hi = ((unsigned int)v[4] & 0xffu) | (((unsigned int)v[5] & 0xffu) << 8)
          | (((unsigned int)v[6] & 0xffu) << 16) | (((unsigned int)v[7] & 0xffu) << 24);
}

struct T8Q2W {
    unsigned int lo;
    unsigned int hi;
    float s;
};

// IQ3_XXS: 98 B / 256 要素。
__device__ __forceinline__ void t8q2_w8_iq3xxs(const unsigned char* rowp, int k0, int j, T8Q2W* o)
{
    const int sb = k0 >> 8;
    const int sub = (k0 >> 5) & 7;
    const unsigned char* blk = rowp + (size_t)sb * 98u;
    const float d = t8q2_f16(blk);
    const unsigned int aux = t8q2_u32(blk + 66 + sub * 4);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned int signs = (unsigned int)__ldg(&dno_ksigns_iq2xs[(aux >> (7 * j)) & 127u]);
    const unsigned int g1 = __ldg(&dno_iq3xxs_grid[blk[2 + sub * 8 + 2 * j]]);
    const unsigned int g2 = __ldg(&dno_iq3xxs_grid[blk[2 + sub * 8 + 2 * j + 1]]);
    int v[8];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = (int)t8q2_iq3xxs_i8[((g1 >> (8 * u)) & 0xffu) >> 2];
        v[u] = (signs & (1u << u)) ? -q : q;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = (int)t8q2_iq3xxs_i8[((g2 >> (8 * u)) & 0xffu) >> 2];
        v[4 + u] = (signs & (1u << (u + 4))) ? -q : q;
    }
    t8q2_pack8(v, &o->lo, &o->hi);
    o->s = db * (62.0f / 127.0f);
}

// IQ2_S: 82 B / 256 要素。
__device__ __forceinline__ void t8q2_w8_iq2s(const unsigned char* rowp, int k0, int j, T8Q2W* o)
{
    const int sb = k0 >> 8;
    const int sub = (k0 >> 5) & 7;
    const unsigned char* blk = rowp + (size_t)sb * 82u;
    const float d = t8q2_f16(blk);
    const unsigned int sc = (unsigned int)blk[74 + sub];
    const float db0 = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    const float smax = fmaxf(db0, db1);
    const float dbj = (j & 2) ? db1 : db0;
    const float mul = (smax > 0.0f) ? (dbj / smax) * (127.0f / 43.0f) : 0.0f;
    const unsigned int qh = (unsigned int)blk[66 + sub];
    const unsigned int idx = (unsigned int)blk[2 + sub * 4 + j] | ((qh << (8 - 2 * j)) & 0x300u);
    const unsigned int sg = (unsigned int)blk[34 + sub * 4 + j];
    const unsigned long long grid = __ldg(&dno_iq2s_grid[idx]);
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float gv = (float)((grid >> (8 * u)) & 0xffull);
        const int q = __float2int_rn(gv * mul);
        v[u] = (sg & (1u << u)) ? -q : q;
    }
    t8q2_pack8(v, &o->lo, &o->hi);
    o->s = smax * (43.0f / 127.0f);
}

// IQ4_NL: 18 B / 32 要素。**厳密**。
__device__ __forceinline__ void t8q2_w8_iq4nl(const unsigned char* rowp, int k0, int j, T8Q2W* o)
{
    const int s = k0 >> 5;
    const unsigned char* blk = rowp + (size_t)s * 18u;
    const float d = t8q2_f16(blk);
    const int half = j >> 1;
    const int b0 = (j & 1) * 8;
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const unsigned int byte = (unsigned int)blk[2 + b0 + u];
        const unsigned int q = half ? (byte >> 4) : (byte & 0x0fu);
        v[u] = (int)dno_kvalues_iq4nl[q];
    }
    t8q2_pack8(v, &o->lo, &o->hi);
    o->s = d;
}

// Q2_0: 18 B / 64 要素。**厳密**。
__device__ __forceinline__ void t8q2_w8_q2_0(const unsigned char* rowp, int k0, int j, T8Q2W* o)
{
    const int b = k0 >> 6;
    const unsigned char* blk = rowp + (size_t)b * 18u;
    const float d = t8q2_f16(blk);
    const int ofs = (k0 & 63) + j * 8;
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int p = ofs + u;
        const unsigned int q = ((unsigned int)blk[2 + (p >> 2)] >> ((p & 3) * 2)) & 3u;
        v[u] = (int)q - 1;
    }
    t8q2_pack8(v, &o->lo, &o->hi);
    o->s = d;
}

template <int TY>
__device__ __forceinline__ void t8q2_w8(const unsigned char* rowp, int k0, int j, T8Q2W* o)
{
    if (TY == 0) t8q2_w8_iq2s(rowp, k0, j, o);
    else if (TY == 1) t8q2_w8_iq3xxs(rowp, k0, j, o);
    else if (TY == 4) t8q2_w8_iq4nl(rowp, k0, j, o);
    else t8q2_w8_q2_0(rowp, k0, j, o);
}

// ---------------------------------------------------------------------------
// int8 mma (m16n8k32, A row-major / B col-major, s32 アキュムレート)。
// ---------------------------------------------------------------------------
__device__ __forceinline__ void t8q2_mma(unsigned int& c0, unsigned int& c1, unsigned int& c2,
                                         unsigned int& c3, unsigned int a0, unsigned int a1,
                                         unsigned int a2, unsigned int a3, unsigned int b0,
                                         unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 1 要素を int8 に丸める (round-to-nearest-even、±127 で飽和)。
__device__ __forceinline__ int t8q2_q1(float v, float inv)
{
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    return q;
}

__device__ __forceinline__ unsigned int t8q2_pack4(float x, float y, float z, float w, float inv)
{
    const unsigned int q0 = (unsigned int)t8q2_q1(x, inv) & 0xffu;
    const unsigned int q1 = (unsigned int)t8q2_q1(y, inv) & 0xffu;
    const unsigned int q2 = (unsigned int)t8q2_q1(z, inv) & 0xffu;
    const unsigned int q3 = (unsigned int)t8q2_q1(w, inv) & 0xffu;
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

struct T8Q2Seg {
    int m;
    int ro;
};

__device__ __forceinline__ bool t8q2_seg(const unsigned int* __restrict__ seg, int nseg, int m0,
                                         T8Q2Seg* s)
{
    const int si = (int)blockIdx.z;
    if (si >= nseg) return false;
    const unsigned int* sg = seg + (size_t)si * 4u;
    s->m = (int)sg[0];
    s->ro = (int)sg[1];
    return s->m > 0 && m0 < s->m;
}

// ---------------------------------------------------------------------------
// smem の重みタイル 1 行 (32 B) の中のバイト位置。
//
// 行 r の 8 ワードのうち、前半 4 ワード (0..15 B) と後半 4 ワード (16..31 B) を
// (r >> 2) & 1 で入れ替える。8 行 (r = 0..7) の B 断片読み
// (4t と 16+4t の 4 ワード) が 32 バンクを 1 回ずつ覆うので、読みが
// 1 wavefront になる (ncu の過剰 smem wavefront 37% を消す)。
// 4 ワードの連続は保つ (mma の断片は 4 ワード連続)。
// ---------------------------------------------------------------------------
__device__ __forceinline__ int t8q2_swz(int row, int off)
{
    return row * T8Q2_LD + (off ^ (((row >> 2) & 1) << 4));
}

// 重みタイル 1 枚 (T8Q2_BN 行 x 32 要素) を smem へ。スレッドは 1 行 8 要素。
__device__ __forceinline__ void t8q2_store_w(unsigned char* sW, __half* sS, int stage,
                                             const T8Q2W* t, int wr, int wc)
{
    unsigned char* dst = sW + stage * (T8Q2_BN * T8Q2_LD) + t8q2_swz(wr, wc * 8);
    const unsigned long long v = (unsigned long long)t->lo | ((unsigned long long)t->hi << 32);
    *reinterpret_cast<unsigned long long*>(dst) = v;
    if (wc == 0) sS[stage * T8Q2_BN + wr] = __float2half(t->s);
}

// ---------------------------------------------------------------------------
// task 4261: cp.async で生の量子化ブロックを smem へ先読みする (gu の IQ2_S)。
//
// 1 行 = 82 B / 256 要素のブロック。行の先頭は 4 B 整列でないことがある
// (82 は 4 の倍数でない) ので、4 B 整列へ丸めた位置から `al + 82` バイトを
// 4 B ずつ積む。smem の行頭は 88 B 固定で、ブロックのバイト off は
// smem[al + off] にある。丸めで最大 3 バイト余分に読むが、同じ行の次の
// ブロック (最後の行なら次のテンソル) の範囲内に収まる。
// ---------------------------------------------------------------------------
#define T8Q2_RAW_LD 88
#define T8Q2_RAW_BYTES 82
#define T8Q2_RAW_LD3 104
#define T8Q2_RAW_BYTES3 98

__device__ __forceinline__ void t8q2_cp4(void* dst, const void* src)
{
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void t8q2_cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void t8q2_cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 1 スーパーブロック (256 要素) の 82 B ブロックを、64 行 x 2 本 (gate/up)
// ぶん smem へ積む。256 スレッドで 128 行を 2 本ずつ分担する。
template <int TY>
__device__ __forceinline__ void t8q2_stage_w(unsigned char* sg, unsigned char* su,
                                             const unsigned char* wg, const unsigned char* wu,
                                             int n0, int row_bytes, int sb, int stage, int tid)
{
    constexpr int RB = (TY == 0) ? T8Q2_RAW_BYTES : T8Q2_RAW_BYTES3;  // 1 ブロックのバイト数
    constexpr int LD = (TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3;        // smem の行長
    const int rc = tid >> 1; // 0..127 (0..63 = gate, 64..127 = up)
    const int half = tid & 1;
    const int mat = rc >> 6;
    const int r = rc & 63;
    const unsigned char* rowbase = (mat ? wu : wg) + (size_t)(n0 + r) * (size_t)row_bytes;
    const unsigned char* src0 = rowbase + (size_t)sb * (size_t)RB;
    const unsigned int al = (unsigned int)((unsigned long long)(size_t)src0 & 3ull);
    const unsigned char* src = src0 - al;
    unsigned char* dst = (mat ? su : sg) + (size_t)stage * (64u * (unsigned int)LD)
                         + (size_t)r * (unsigned int)LD;
    const int nw = (int)((al + (unsigned int)RB + 3u) >> 2);
    for (int w = half; w < nw; w += 2) t8q2_cp4(dst + 4 * w, src + 4 * w);
}

// task 4416: 512 スレッド版の生ブロック積み。128 行 (gate 64 + up 64) を
// 4 分割 (half = tid & 3) で分担する。中身は t8q2_stage_w と同一。
template <int TY>
__device__ __forceinline__ void t8q2_stage_w4(unsigned char* sg, unsigned char* su,
                                              const unsigned char* wg, const unsigned char* wu,
                                              int n0, int row_bytes, int sb, int stage, int tid)
{
    constexpr int RB = (TY == 0) ? T8Q2_RAW_BYTES : T8Q2_RAW_BYTES3;  // 1 ブロックのバイト数
    constexpr int LD = (TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3;        // smem の行長
    const int rc = tid >> 2; // 0..127 (0..63 = gate, 64..127 = up)
    const int half = tid & 3;
    const int mat = rc >> 6;
    const int r = rc & 63;
    const unsigned char* rowbase = (mat ? wu : wg) + (size_t)(n0 + r) * (size_t)row_bytes;
    const unsigned char* src0 = rowbase + (size_t)sb * (size_t)RB;
    const unsigned int al = (unsigned int)((unsigned long long)(size_t)src0 & 3ull);
    const unsigned char* src = src0 - al;
    unsigned char* dst = (mat ? su : sg) + (size_t)stage * (64u * (unsigned int)LD)
                         + (size_t)r * (unsigned int)LD;
    const int nw = (int)((al + (unsigned int)RB + 3u) >> 2);
    for (int w = half; w < nw; w += 4) t8q2_cp4(dst + 4 * w, src + 4 * w);
}

// smem 上の 82 B ブロックから IQ2_S の 8 値をデコードする (中身は
// t8q2_w8_iq2s と同一。blk を smem から読み、sub を直接受ける)。
__device__ __forceinline__ void t8q2_w8_iq2s_s(const unsigned char* blk, int sub, int j,
                                               T8Q2W* o)
{
    const float d = t8q2_f16(blk);
    const unsigned int sc = (unsigned int)blk[74 + sub];
    const float db0 = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    const float smax = fmaxf(db0, db1);
    const float dbj = (j & 2) ? db1 : db0;
    const float mul = (smax > 0.0f) ? (dbj / smax) * (127.0f / 43.0f) : 0.0f;
    const unsigned int qh = (unsigned int)blk[66 + sub];
    const unsigned int idx = (unsigned int)blk[2 + sub * 4 + j] | ((qh << (8 - 2 * j)) & 0x300u);
    const unsigned int sg = (unsigned int)blk[34 + sub * 4 + j];
    const unsigned long long grid = __ldg(&dno_iq2s_grid[idx]);
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float gv = (float)((grid >> (8 * u)) & 0xffull);
        const int q = __float2int_rn(gv * mul);
        v[u] = (sg & (1u << u)) ? -q : q;
    }
    t8q2_pack8(v, &o->lo, &o->hi);
    o->s = smax * (43.0f / 127.0f);
}

// smem 上の 98 B ブロックから IQ3_XXS の 8 値をデコードする (中身は
// t8q2_w8_iq3xxs と同一。blk を smem から読み、sub を直接受ける)。
__device__ __forceinline__ void t8q2_w8_iq3xxs_s(const unsigned char* blk, int sub, int j,
                                                 T8Q2W* o)
{
    const float d = t8q2_f16(blk);
    const unsigned int aux = t8q2_u32(blk + 66 + sub * 4);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned int signs = (unsigned int)__ldg(&dno_ksigns_iq2xs[(aux >> (7 * j)) & 127u]);
    const unsigned int g1 = __ldg(&dno_iq3xxs_grid[blk[2 + sub * 8 + 2 * j]]);
    const unsigned int g2 = __ldg(&dno_iq3xxs_grid[blk[2 + sub * 8 + 2 * j + 1]]);
    int v[8];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = (int)t8q2_iq3xxs_i8[((g1 >> (8 * u)) & 0xffu) >> 2];
        v[u] = (signs & (1u << u)) ? -q : q;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = (int)t8q2_iq3xxs_i8[((g2 >> (8 * u)) & 0xffu) >> 2];
        v[4 + u] = (signs & (1u << (u + 4))) ? -q : q;
    }
    t8q2_pack8(v, &o->lo, &o->hi);
    o->s = db * (62.0f / 127.0f);
}

// task 4661: IQ2_S の dequant を整数の固定小数点で行う (`DENNO_PF_EXP_GU_OPT`)。
//
// ncu (t4362b、`gu_iq2s` 14k、520.96 us) で最も忙しいパイプは FP64 56.5%
// (f64 演算は無いので実体は変換命令)、次が ALU 26%。デコードは 8 値あたり
// 8 回の `__float2int_rn` を撃っていたので、`mul` を 2^20 の固定小数点へ
// 1 回だけ丸め、8 値は整数の積 + シフトで丸める。値の集合と f32 スケール
// (`o->s`) は変えず、丸めだけが変わる (tie の扱いが half-up になる)。
__device__ __forceinline__ void t8q2_w8_iq2s_s_opt(const unsigned char* blk, int sub, int j,
                                                   T8Q2W* o)
{
    const float d = t8q2_f16(blk);
    const unsigned int sc = (unsigned int)blk[74 + sub];
    const float db0 = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    const float smax = fmaxf(db0, db1);
    const float dbj = (j & 2) ? db1 : db0;
    const float mul = (smax > 0.0f) ? (dbj / smax) * (127.0f / 43.0f) : 0.0f;
    // mul <= 127/43、gv <= 255 なので gv * mfix < 2^31 に収まる。
    const int mfix = __float2int_rn(mul * 1048576.0f);
    const unsigned int qh = (unsigned int)blk[66 + sub];
    const unsigned int idx = (unsigned int)blk[2 + sub * 4 + j] | ((qh << (8 - 2 * j)) & 0x300u);
    const unsigned int sg = (unsigned int)blk[34 + sub * 4 + j];
    const unsigned long long grid = __ldg(&dno_iq2s_grid[idx]);
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int gv = (int)((grid >> (8 * u)) & 0xffull);
        const int q = (gv * mfix + 524288) >> 20;
        v[u] = (sg & (1u << u)) ? -q : q;
    }
    t8q2_pack8(v, &o->lo, &o->hi);
    o->s = smax * (43.0f / 127.0f);
}

// smem 版のデコードを型で選ぶ。
template <int TY, bool IOPT = false>
__device__ __forceinline__ void t8q2_w8_s(const unsigned char* blk, int sub, int j, T8Q2W* o)
{
    if (TY == 0) {
        if (IOPT) t8q2_w8_iq2s_s_opt(blk, sub, j, o);
        else t8q2_w8_iq2s_s(blk, sub, j, o);
    }
    else t8q2_w8_iq3xxs_s(blk, sub, j, o);
}

// ---------------------------------------------------------------------------
// 活性の量子化 (グループの行を 1 回だけ int8 + f32 スケールへ)。
//   xq[r][k] = round(x[rows[r]][k] * 127/amax(r, k/32))、xs[r][k/32] = amax/127
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_exp_tc8q3_quant(
    const float* __restrict__ x, signed char* __restrict__ xq, float* __restrict__ xs,
    const unsigned int* __restrict__ rows, int nrows, int n_in)
{
    const int nb = n_in >> 5;
    const long long total = (long long)nrows * (long long)nb;
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total) return;
    const int r = (int)(idx / nb);
    const int b = (int)(idx - (long long)r * nb);
    const float* src = x + (size_t)rows[r] * (size_t)n_in + (size_t)b * 32u;
    float4 v[8];
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = *reinterpret_cast<const float4*>(src + i * 4);
        a = fmaxf(a, fabsf(v[i].x));
        a = fmaxf(a, fabsf(v[i].y));
        a = fmaxf(a, fabsf(v[i].z));
        a = fmaxf(a, fabsf(v[i].w));
    }
    const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    xs[(size_t)r * (size_t)nb + (size_t)b] = (a > 0.0f) ? (a * (1.0f / 127.0f)) : 0.0f;
    unsigned int* dst = reinterpret_cast<unsigned int*>(xq + (size_t)r * (size_t)n_in
                                                        + (size_t)b * 32u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 t = v[i];
        dst[i] = t8q2_pack4(t.x, t.y, t.z, t.w, inv);
    }
}

// ---------------------------------------------------------------------------
// task 4416: gu の epilogue (silu(g) * u を 32 列ブロックごとに int8 + f32
// スケールへ)。v3 と BM=256 版で 1 行も変えないために関数へ出した。
//   act8[(ro+t)*n_out + ncol]、act_s[(ro+t)*(n_out/32) + ncol/32]
// ---------------------------------------------------------------------------
__device__ __forceinline__ void t8q2_epilogue_gu(
    const float ag[8][4], const float au[8][4], int n0, int n_out, int nb_out,
    signed char* __restrict__ act8, float* __restrict__ act_s, int rb, int tok0, int tok1, bool v0,
    bool v1, int t)
{
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        float p[4][4];
#pragma unroll
        for (int j = 4 * b; j < 4 * b + 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gv = ag[j][i];
                p[j - 4 * b][i] = (gv / (1.0f + expf(-gv))) * au[j][i];
            }
        }
        float m0 = 0.0f;
        float m1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            m0 = fmaxf(m0, fabsf(p[j][0]));
            m0 = fmaxf(m0, fabsf(p[j][1]));
            m1 = fmaxf(m1, fabsf(p[j][2]));
            m1 = fmaxf(m1, fabsf(p[j][3]));
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        const float inv0 = (m0 > 0.0f) ? (127.0f / m0) : 0.0f;
        const float inv1 = (m1 > 0.0f) ? (127.0f / m1) : 0.0f;
        const int sblk = (n0 >> 5) + b;
        if (t == 0) {
            if (v0) act_s[(size_t)(rb + tok0) * (size_t)nb_out + (size_t)sblk] =
                (m0 > 0.0f) ? (m0 * (1.0f / 127.0f)) : 0.0f;
            if (v1) act_s[(size_t)(rb + tok1) * (size_t)nb_out + (size_t)sblk] =
                (m1 > 0.0f) ? (m1 * (1.0f / 127.0f)) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + (4 * b + j) * 8 + 2 * t;
            const unsigned int q0 = (unsigned int)t8q2_q1(p[j][0], inv0) & 0xffu
                                    | (((unsigned int)t8q2_q1(p[j][1], inv0) & 0xffu) << 8);
            const unsigned int q1 = (unsigned int)t8q2_q1(p[j][2], inv1) & 0xffu
                                    | (((unsigned int)t8q2_q1(p[j][3], inv1) & 0xffu) << 8);
            if (v0) {
                signed char* o = act8 + (size_t)(rb + tok0) * (size_t)n_out + (size_t)col;
                *reinterpret_cast<unsigned short*>(o) = (unsigned short)q0;
            }
            if (v1) {
                signed char* o = act8 + (size_t)(rb + tok1) * (size_t)n_out + (size_t)col;
                *reinterpret_cast<unsigned short*>(o) = (unsigned short)q1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// gate + up + silu 積。act8[(ro+t)*n_out + ncol] と act_s[(ro+t)*(n_out/32) + ncol/32]
// ---------------------------------------------------------------------------
template <int TY>
__device__ __forceinline__ void t8q2_body_gu_glob(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    __shared__ __align__(16) unsigned char sWG[2 * T8Q2_BN * T8Q2_LD];
    __shared__ __align__(16) unsigned char sWU[2 * T8Q2_BN * T8Q2_LD];
    __shared__ __align__(16) __half sSG[2 * T8Q2_BN];
    __shared__ __align__(16) __half sSU[2 * T8Q2_BN];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * T8Q2_BN;
    const int m0 = (int)blockIdx.y * T8Q2_BM;
    T8Q2Seg s;
    if (!t8q2_seg(seg, nseg, m0, &s)) return;
    const unsigned char* wg = reinterpret_cast<const unsigned char*>(wgtab[blockIdx.z]);
    const unsigned char* wu = reinterpret_cast<const unsigned char*>(wutab[blockIdx.z]);

    const int nstep = n_in >> 5;
    const int wr = tid >> 2;
    const int wc = tid & 3;
    const int nbs = n_in >> 5;
    const int nb_out = n_out >> 5;

    const int tok0 = m0 + warp * 16 + g;
    const int tok1 = tok0 + 8;
    const bool v0 = tok0 < s.m;
    const bool v1 = tok1 < s.m;
    // 量子化済みの活性は**グループ先頭からの行番号**で引く (xq は行あたり
    // n_in バイト、xs は行あたり nbs 個)。置き場はグループの行数ぶんしか
    // 取らないので、絶対行番号から `ro_base` を引く。
    const int rb = s.ro - ro_base;
    const size_t xr0 = v0 ? (size_t)(rb + tok0) : 0u;
    const size_t xr1 = v1 ? (size_t)(rb + tok1) : 0u;
    const size_t xo0 = xr0 * (size_t)n_in;
    const size_t xo1 = xr1 * (size_t)n_in;
    const size_t so0 = xr0 * (size_t)nbs;
    const size_t so1 = xr1 * (size_t)nbs;

    float ag[8][4];
    float au[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ag[j][i] = 0.0f;
            au[j][i] = 0.0f;
        }
    }

    {
        T8Q2W a, b;
        t8q2_w8<TY>(wg + (size_t)(n0 + wr) * (size_t)row_bytes, 0, wc, &a);
        t8q2_w8<TY>(wu + (size_t)(n0 + wr) * (size_t)row_bytes, 0, wc, &b);
        t8q2_store_w(sWG, sSG, 0, &a, wr, wc);
        t8q2_store_w(sWU, sSU, 0, &b, wr, wc);
    }
    __syncthreads();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        const int nxt = (st + 1) & 1;
        const bool more = (st + 1) < nstep;
        T8Q2W a, b;
        if (more) {
            t8q2_w8<TY>(wg + (size_t)(n0 + wr) * (size_t)row_bytes, (st + 1) << 5, wc, &a);
            t8q2_w8<TY>(wu + (size_t)(n0 + wr) * (size_t)row_bytes, (st + 1) << 5, wc, &b);
        }

        const int k0 = st << 5;
        // 量子化済みの活性をそのまま A 断片として読む (a0 = k 4t..4t+3、a2 = 16+4t..)。
        const unsigned int a0 = v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 4 * t)
                                   : 0u;
        const unsigned int a2 =
            v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 16 + 4 * t) : 0u;
        const unsigned int a1 = v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 4 * t)
                                   : 0u;
        const unsigned int a3 =
            v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 16 + 4 * t) : 0u;
        const float dx0 = v0 ? xs[so0 + (size_t)st] : 0.0f;
        const float dx1 = v1 ? xs[so1 + (size_t)st] : 0.0f;

        const unsigned char* bg = sWG + cur * (T8Q2_BN * T8Q2_LD);
        const unsigned char* bu = sWU + cur * (T8Q2_BN * T8Q2_LD);
        const __half* sg = sSG + cur * T8Q2_BN;
        const __half* su = sSU + cur * T8Q2_BN;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = j * 8 + g;
            const unsigned int gb0 = *reinterpret_cast<const unsigned int*>(bg + t8q2_swz(row, 4 * t));
            const unsigned int gb1 =
                *reinterpret_cast<const unsigned int*>(bg + t8q2_swz(row, 16 + 4 * t));
            const unsigned int ub0 = *reinterpret_cast<const unsigned int*>(bu + t8q2_swz(row, 4 * t));
            const unsigned int ub1 =
                *reinterpret_cast<const unsigned int*>(bu + t8q2_swz(row, 16 + 4 * t));
            unsigned int cg[4] = {0u, 0u, 0u, 0u};
            unsigned int cu[4] = {0u, 0u, 0u, 0u};
            t8q2_mma(cg[0], cg[1], cg[2], cg[3], a0, a1, a2, a3, gb0, gb1);
            t8q2_mma(cu[0], cu[1], cu[2], cu[3], a0, a1, a2, a3, ub0, ub1);
            const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(sg + j * 8 + 2 * t));
            const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(su + j * 8 + 2 * t));
            ag[j][0] = fmaf((float)(int)cg[0], dx0 * fg.x, ag[j][0]);
            ag[j][1] = fmaf((float)(int)cg[1], dx0 * fg.y, ag[j][1]);
            ag[j][2] = fmaf((float)(int)cg[2], dx1 * fg.x, ag[j][2]);
            ag[j][3] = fmaf((float)(int)cg[3], dx1 * fg.y, ag[j][3]);
            au[j][0] = fmaf((float)(int)cu[0], dx0 * fu.x, au[j][0]);
            au[j][1] = fmaf((float)(int)cu[1], dx0 * fu.y, au[j][1]);
            au[j][2] = fmaf((float)(int)cu[2], dx1 * fu.x, au[j][2]);
            au[j][3] = fmaf((float)(int)cu[3], dx1 * fu.y, au[j][3]);
        }
        if (more) {
            t8q2_store_w(sWG, sSG, nxt, &a, wr, wc);
            t8q2_store_w(sWU, sSU, nxt, &b, wr, wc);
        }
        __syncthreads();
    }

    // silu(g) * u を 32 列ブロックごとに int8 + f32 スケールへ落とす。
    // 32 列 = j 4 個 x 8 列。同じ g の 4 レーン (t = 0..3) が 8 列ずつ持つ。
    // p は 32 列ブロックぶんだけ持つ (8 j 分を同時に生かさない = register 削減)。
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        float p[4][4];
#pragma unroll
        for (int j = 4 * b; j < 4 * b + 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gv = ag[j][i];
                p[j - 4 * b][i] = (gv / (1.0f + expf(-gv))) * au[j][i];
            }
        }
        float m0 = 0.0f;
        float m1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            m0 = fmaxf(m0, fabsf(p[j][0]));
            m0 = fmaxf(m0, fabsf(p[j][1]));
            m1 = fmaxf(m1, fabsf(p[j][2]));
            m1 = fmaxf(m1, fabsf(p[j][3]));
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        const float inv0 = (m0 > 0.0f) ? (127.0f / m0) : 0.0f;
        const float inv1 = (m1 > 0.0f) ? (127.0f / m1) : 0.0f;
        const int sblk = (n0 >> 5) + b;
        if (t == 0) {
            if (v0) act_s[(size_t)(rb + tok0) * (size_t)nb_out + (size_t)sblk] =
                (m0 > 0.0f) ? (m0 * (1.0f / 127.0f)) : 0.0f;
            if (v1) act_s[(size_t)(rb + tok1) * (size_t)nb_out + (size_t)sblk] =
                (m1 > 0.0f) ? (m1 * (1.0f / 127.0f)) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + (4 * b + j) * 8 + 2 * t;
            const unsigned int q0 = (unsigned int)t8q2_q1(p[j][0], inv0) & 0xffu
                                    | (((unsigned int)t8q2_q1(p[j][1], inv0) & 0xffu) << 8);
            const unsigned int q1 = (unsigned int)t8q2_q1(p[j][2], inv1) & 0xffu
                                    | (((unsigned int)t8q2_q1(p[j][3], inv1) & 0xffu) << 8);
            if (v0) {
                signed char* o = act8 + (size_t)(rb + tok0) * (size_t)n_out + (size_t)col;
                *reinterpret_cast<unsigned short*>(o) = (unsigned short)q0;
            }
            if (v1) {
                signed char* o = act8 + (size_t)(rb + tok1) * (size_t)n_out + (size_t)col;
                *reinterpret_cast<unsigned short*>(o) = (unsigned short)q1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// task 4261: gu の IQ2_S 専用。重みの生ブロックを cp.async で smem へ先読みし、
// デコードを smem から行う。中身 (mma の断片・積の順・量子化の集合と丸め・
// epilogue) は t8q2_body_gu_glob<0> と同一で、重みの読み口だけが違う。
// ---------------------------------------------------------------------------
template <int TY, bool BYTOK, bool IOPT = false>
__device__ __forceinline__ void t8q2_body_gu_v3(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    __shared__ __align__(16) unsigned char sWG[2 * T8Q2_BN * T8Q2_LD];
    __shared__ __align__(16) unsigned char sWU[2 * T8Q2_BN * T8Q2_LD];
    __shared__ __align__(16) __half sSG[2 * T8Q2_BN];
    __shared__ __align__(16) __half sSU[2 * T8Q2_BN];
    __shared__ __align__(16) unsigned char sRG[2 * 64 * ((TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3)];
    __shared__ __align__(16) unsigned char sRU[2 * 64 * ((TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3)];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * T8Q2_BN;
    const int m0 = (int)blockIdx.y * T8Q2_BM;
    T8Q2Seg s;
    if (!t8q2_seg(seg, nseg, m0, &s)) return;
    const unsigned char* wg = reinterpret_cast<const unsigned char*>(wgtab[blockIdx.z]);
    const unsigned char* wu = reinterpret_cast<const unsigned char*>(wutab[blockIdx.z]);

    const int nstep = n_in >> 5;
    const int nsup = n_in >> 8;
    constexpr int RB = (TY == 0) ? T8Q2_RAW_BYTES : T8Q2_RAW_BYTES3;
    constexpr int LD = (TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3;
    const int wr = tid >> 2;
    const int wc = tid & 3;
    const int nbs = n_in >> 5;
    const int nb_out = n_out >> 5;

    const int tok0 = m0 + warp * 16 + g;
    const int tok1 = tok0 + 8;
    const bool v0 = tok0 < s.m;
    const bool v1 = tok1 < s.m;
    const int rb = s.ro - ro_base;
    // task 4451: BYTOK のときは `xq` を**トークン番号**で引く (同じトークンの
    // 量子化を expert ごとに繰り返さない)。`rows` はグループの行表 (絶対行) で、
    // 中身はトークン番号。非 BYTOK は従来どおりグループ局所の行番号。
    const size_t xr0 = v0 ? (BYTOK ? (size_t)rows[s.ro + tok0] : (size_t)(rb + tok0)) : 0u;
    const size_t xr1 = v1 ? (BYTOK ? (size_t)rows[s.ro + tok1] : (size_t)(rb + tok1)) : 0u;
    const size_t xo0 = xr0 * (size_t)n_in;
    const size_t xo1 = xr1 * (size_t)n_in;
    const size_t so0 = xr0 * (size_t)nbs;
    const size_t so1 = xr1 * (size_t)nbs;

    float ag[8][4];
    float au[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ag[j][i] = 0.0f;
            au[j][i] = 0.0f;
        }
    }

    // このスレッドの行 (n0 + wr) の、スーパーブロック sb の生ブロックが smem の
    // どこにあるか (4 B 丸めのずれ al を足した位置)。
    const size_t row_off = (size_t)wr * (size_t)LD;
    // スーパーブロック 0 を積む。
    t8q2_stage_w<TY>(sRG, sRU, wg, wu, n0, row_bytes, 0, 0, tid);
    t8q2_cp_commit();
    t8q2_cp_wait<0>();
    __syncthreads();

    // タイル 0 (スーパーブロック 0 の sub 0) を int8 へ。int8 の段は
    // タイル番号の偶奇 (tile 0 = 段 0)。
    {
        const unsigned int alg =
            (unsigned int)((unsigned long long)(size_t)(wg + (size_t)(n0 + wr) * (size_t)row_bytes) &
                           3ull);
        const unsigned int alu =
            (unsigned int)((unsigned long long)(size_t)(wu + (size_t)(n0 + wr) * (size_t)row_bytes) &
                           3ull);
        T8Q2W a, b;
        t8q2_w8_s<TY, IOPT>(sRG + row_off + alg, 0, wc, &a);
        t8q2_w8_s<TY, IOPT>(sRU + row_off + alu, 0, wc, &b);
        t8q2_store_w(sWG, sSG, 0, &a, wr, wc);
        t8q2_store_w(sWU, sSU, 0, &b, wr, wc);
    }
    __syncthreads();

    for (int sb = 0; sb < nsup; ++sb) {
        // 次のスーパーブロックを積む (計算の裏で転送する)。
        if (sb + 1 < nsup) {
            t8q2_stage_w<TY>(sRG, sRU, wg, wu, n0, row_bytes, sb + 1, (sb + 1) & 1, tid);
            t8q2_cp_commit();
        }
        const int stage = sb & 1;
        const unsigned int alg = (unsigned int)((unsigned long long)(size_t)(
                                                    wg + (size_t)(n0 + wr) * (size_t)row_bytes
                                                    + (size_t)sb * (size_t)RB) &
                                                3ull);
        const unsigned int alu = (unsigned int)((unsigned long long)(size_t)(
                                                    wu + (size_t)(n0 + wr) * (size_t)row_bytes
                                                    + (size_t)sb * (size_t)RB) &
                                                3ull);
        const unsigned char* rg = sRG + (size_t)stage * (64u * LD) + row_off + alg;
        const unsigned char* ru = sRU + (size_t)stage * (64u * LD) + row_off + alu;

        for (int sub = 0; sub < 8; ++sub) {
            const int st = sb * 8 + sub;
            const int cur = st & 1;
            const int nxt = (st + 1) & 1;
            const bool more = (sub + 1) < 8; // スーパーブロックをまたぐ先読みはしない
            T8Q2W a, b;
            if (more) {
                t8q2_w8_s<TY, IOPT>(rg, sub + 1, wc, &a);
                t8q2_w8_s<TY, IOPT>(ru, sub + 1, wc, &b);
            }

            const int k0 = st << 5;
            const unsigned int a0 =
                v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 4 * t) : 0u;
            const unsigned int a2 =
                v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 16 + 4 * t) : 0u;
            const unsigned int a1 =
                v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 4 * t) : 0u;
            const unsigned int a3 =
                v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 16 + 4 * t) : 0u;
            const float dx0 = v0 ? xs[so0 + (size_t)st] : 0.0f;
            const float dx1 = v1 ? xs[so1 + (size_t)st] : 0.0f;

            const unsigned char* bg = sWG + cur * (T8Q2_BN * T8Q2_LD);
            const unsigned char* bu = sWU + cur * (T8Q2_BN * T8Q2_LD);
            const __half* sg2 = sSG + cur * T8Q2_BN;
            const __half* su2 = sSU + cur * T8Q2_BN;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = j * 8 + g;
                const unsigned int gb0 =
                    *reinterpret_cast<const unsigned int*>(bg + t8q2_swz(row, 4 * t));
                const unsigned int gb1 =
                    *reinterpret_cast<const unsigned int*>(bg + t8q2_swz(row, 16 + 4 * t));
                const unsigned int ub0 =
                    *reinterpret_cast<const unsigned int*>(bu + t8q2_swz(row, 4 * t));
                const unsigned int ub1 =
                    *reinterpret_cast<const unsigned int*>(bu + t8q2_swz(row, 16 + 4 * t));
                unsigned int cg[4] = {0u, 0u, 0u, 0u};
                unsigned int cu[4] = {0u, 0u, 0u, 0u};
                t8q2_mma(cg[0], cg[1], cg[2], cg[3], a0, a1, a2, a3, gb0, gb1);
                t8q2_mma(cu[0], cu[1], cu[2], cu[3], a0, a1, a2, a3, ub0, ub1);
                const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(sg2 + j * 8 + 2 * t));
                const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(su2 + j * 8 + 2 * t));
                ag[j][0] = fmaf((float)(int)cg[0], dx0 * fg.x, ag[j][0]);
                ag[j][1] = fmaf((float)(int)cg[1], dx0 * fg.y, ag[j][1]);
                ag[j][2] = fmaf((float)(int)cg[2], dx1 * fg.x, ag[j][2]);
                ag[j][3] = fmaf((float)(int)cg[3], dx1 * fg.y, ag[j][3]);
                au[j][0] = fmaf((float)(int)cu[0], dx0 * fu.x, au[j][0]);
                au[j][1] = fmaf((float)(int)cu[1], dx0 * fu.y, au[j][1]);
                au[j][2] = fmaf((float)(int)cu[2], dx1 * fu.x, au[j][2]);
                au[j][3] = fmaf((float)(int)cu[3], dx1 * fu.y, au[j][3]);
            }
            if (more) {
                t8q2_store_w(sWG, sSG, nxt, &a, wr, wc);
                t8q2_store_w(sWU, sSU, nxt, &b, wr, wc);
            }
            __syncthreads();
        }

        // 次のスーパーブロックのタイル先頭を先に int8 へ落としておく
        // (次の内側ループの sub 0 が読む段 = 0)。
        if (sb + 1 < nsup) {
            t8q2_cp_wait<0>();
            __syncthreads();
            const int nsb = sb + 1;
            const unsigned int alg2 = (unsigned int)((unsigned long long)(size_t)(
                                                         wg + (size_t)(n0 + wr) * (size_t)row_bytes
                                                         + (size_t)nsb * (size_t)RB) &
                                                     3ull);
            const unsigned int alu2 = (unsigned int)((unsigned long long)(size_t)(
                                                         wu + (size_t)(n0 + wr) * (size_t)row_bytes
                                                         + (size_t)nsb * (size_t)RB) &
                                                     3ull);
            const int nstage = nsb & 1;
            const unsigned char* rg2 =
                sRG + (size_t)nstage * (64u * LD) + row_off + alg2;
            const unsigned char* ru2 =
                sRU + (size_t)nstage * (64u * LD) + row_off + alu2;
            T8Q2W a, b;
            t8q2_w8_s<TY, IOPT>(rg2, 0, wc, &a);
            t8q2_w8_s<TY, IOPT>(ru2, 0, wc, &b);
            t8q2_store_w(sWG, sSG, ((nsb * 8) & 1), &a, wr, wc);
            t8q2_store_w(sWU, sSU, ((nsb * 8) & 1), &b, wr, wc);
            __syncthreads();
        }
    }

    // silu(g) * u を 32 列ブロックごとに int8 + f32 スケールへ落とす
    // (t8q2_body_gu_glob と同一)。
    t8q2_epilogue_gu(ag, au, n0, n_out, nb_out, act8, act_s, rb, tok0, tok1, v0, v1, t);
}

// ---------------------------------------------------------------------------
// task 4416: gu を BM=256 / 512 スレッドで回す版 (`DENNO_PF_EXP_BM256`)。
//
// v3 は 1 ブロック = 128 トークン (8 warp x 16 行) で、重みタイルのデコードを
// 1 スレッドが gate と up の 2 枚ぶん行っていた。14k では expert あたり
// ~700 行あるので、同じ重みが 5-6 回デコードされる (P4371)。
// この版は 1 ブロック = 256 トークン (16 warp x 16 行) にして、デコードは
// 前半 256 スレッド = gate、後半 256 スレッド = up の 1 枚ずつに分ける。
// 重み 1 枚あたりのデコード回数が半減し、1 スレッドあたりのデコードも半分に
// なる。mma の断片・積の順・量子化の集合と丸め・epilogue は v3 と同一 =
// 出力はビット一致する。smem は v3 と同じ大きさ (2 段 x 64 行) で足りる。
// device 側の確保は無い (VRAM 中立)。
// ---------------------------------------------------------------------------
template <int TY, bool BYTOK>
__device__ __forceinline__ void t8q2_body_gu_v3m2(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    __shared__ __align__(16) unsigned char sWG[2 * T8Q2_BN * T8Q2_LD];
    __shared__ __align__(16) unsigned char sWU[2 * T8Q2_BN * T8Q2_LD];
    __shared__ __align__(16) __half sSG[2 * T8Q2_BN];
    __shared__ __align__(16) __half sSU[2 * T8Q2_BN];
    __shared__ __align__(16) unsigned char sRG[2 * 64 * ((TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3)];
    __shared__ __align__(16) unsigned char sRU[2 * 64 * ((TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3)];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * T8Q2_BN;
    const int m0 = (int)blockIdx.y * T8Q2_BM2;
    T8Q2Seg s;
    if (!t8q2_seg(seg, nseg, m0, &s)) return;
    const unsigned char* wg = reinterpret_cast<const unsigned char*>(wgtab[blockIdx.z]);
    const unsigned char* wu = reinterpret_cast<const unsigned char*>(wutab[blockIdx.z]);

    const int nstep = n_in >> 5;
    const int nsup = n_in >> 8;
    constexpr int RB = (TY == 0) ? T8Q2_RAW_BYTES : T8Q2_RAW_BYTES3;
    constexpr int LD = (TY == 0) ? T8Q2_RAW_LD : T8Q2_RAW_LD3;
    // 重みのデコードは 1 スレッド 1 枚: 前半 256 = gate、後半 256 = up。
    const int mi = tid >> 8;
    const int lt = tid & 255;
    const int wr = lt >> 2;
    const int wc = lt & 3;
    const unsigned char* wmat = mi ? wu : wg;
    const unsigned char* smat = mi ? sRU : sRG;
    unsigned char* sWt = mi ? sWU : sWG;
    __half* sSt = mi ? sSU : sSG;
    const size_t row_off = (size_t)wr * (size_t)LD;
    const unsigned char* wrow = wmat + (size_t)(n0 + wr) * (size_t)row_bytes;
    const int nbs = n_in >> 5;
    const int nb_out = n_out >> 5;

    const int tok0 = m0 + warp * 16 + g;
    const int tok1 = tok0 + 8;
    const bool v0 = tok0 < s.m;
    const bool v1 = tok1 < s.m;
    const int rb = s.ro - ro_base;
    // task 4451: BYTOK のときは `xq` を**トークン番号**で引く (同じトークンの
    // 量子化を expert ごとに繰り返さない)。`rows` はグループの行表 (絶対行) で、
    // 中身はトークン番号。非 BYTOK は従来どおりグループ局所の行番号。
    const size_t xr0 = v0 ? (BYTOK ? (size_t)rows[s.ro + tok0] : (size_t)(rb + tok0)) : 0u;
    const size_t xr1 = v1 ? (BYTOK ? (size_t)rows[s.ro + tok1] : (size_t)(rb + tok1)) : 0u;
    const size_t xo0 = xr0 * (size_t)n_in;
    const size_t xo1 = xr1 * (size_t)n_in;
    const size_t so0 = xr0 * (size_t)nbs;
    const size_t so1 = xr1 * (size_t)nbs;

    float ag[8][4];
    float au[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ag[j][i] = 0.0f;
            au[j][i] = 0.0f;
        }
    }

    // スーパーブロック 0 を積む。
    t8q2_stage_w4<TY>(sRG, sRU, wg, wu, n0, row_bytes, 0, 0, tid);
    t8q2_cp_commit();
    t8q2_cp_wait<0>();
    __syncthreads();

    // タイル 0 (スーパーブロック 0 の sub 0) を int8 へ。
    {
        const unsigned int al0 =
            (unsigned int)((unsigned long long)(size_t)wrow & 3ull);
        T8Q2W a;
        t8q2_w8_s<TY>(smat + row_off + al0, 0, wc, &a);
        t8q2_store_w(sWt, sSt, 0, &a, wr, wc);
    }
    __syncthreads();

    for (int sb = 0; sb < nsup; ++sb) {
        // 次のスーパーブロックを積む (計算の裏で転送する)。
        if (sb + 1 < nsup) {
            t8q2_stage_w4<TY>(sRG, sRU, wg, wu, n0, row_bytes, sb + 1, (sb + 1) & 1, tid);
            t8q2_cp_commit();
        }
        const int stage = sb & 1;
        const unsigned int al =
            (unsigned int)((unsigned long long)(size_t)(wrow + (size_t)sb * (size_t)RB) & 3ull);
        const unsigned char* r = smat + (size_t)stage * (64u * LD) + row_off + al;

        for (int sub = 0; sub < 8; ++sub) {
            const int st = sb * 8 + sub;
            const int cur = st & 1;
            const int nxt = (st + 1) & 1;
            const bool more = (sub + 1) < 8; // スーパーブロックをまたぐ先読みはしない
            T8Q2W a;
            if (more) t8q2_w8_s<TY>(r, sub + 1, wc, &a);

            const int k0 = st << 5;
            const unsigned int a0 =
                v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 4 * t) : 0u;
            const unsigned int a2 =
                v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 16 + 4 * t) : 0u;
            const unsigned int a1 =
                v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 4 * t) : 0u;
            const unsigned int a3 =
                v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 16 + 4 * t) : 0u;
            const float dx0 = v0 ? xs[so0 + (size_t)st] : 0.0f;
            const float dx1 = v1 ? xs[so1 + (size_t)st] : 0.0f;

            const unsigned char* bg = sWG + cur * (T8Q2_BN * T8Q2_LD);
            const unsigned char* bu = sWU + cur * (T8Q2_BN * T8Q2_LD);
            const __half* sg2 = sSG + cur * T8Q2_BN;
            const __half* su2 = sSU + cur * T8Q2_BN;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = j * 8 + g;
                const unsigned int gb0 =
                    *reinterpret_cast<const unsigned int*>(bg + t8q2_swz(row, 4 * t));
                const unsigned int gb1 =
                    *reinterpret_cast<const unsigned int*>(bg + t8q2_swz(row, 16 + 4 * t));
                const unsigned int ub0 =
                    *reinterpret_cast<const unsigned int*>(bu + t8q2_swz(row, 4 * t));
                const unsigned int ub1 =
                    *reinterpret_cast<const unsigned int*>(bu + t8q2_swz(row, 16 + 4 * t));
                unsigned int cg[4] = {0u, 0u, 0u, 0u};
                unsigned int cu[4] = {0u, 0u, 0u, 0u};
                t8q2_mma(cg[0], cg[1], cg[2], cg[3], a0, a1, a2, a3, gb0, gb1);
                t8q2_mma(cu[0], cu[1], cu[2], cu[3], a0, a1, a2, a3, ub0, ub1);
                const float2 fg = __half22float2(*reinterpret_cast<const __half2*>(sg2 + j * 8 + 2 * t));
                const float2 fu = __half22float2(*reinterpret_cast<const __half2*>(su2 + j * 8 + 2 * t));
                ag[j][0] = fmaf((float)(int)cg[0], dx0 * fg.x, ag[j][0]);
                ag[j][1] = fmaf((float)(int)cg[1], dx0 * fg.y, ag[j][1]);
                ag[j][2] = fmaf((float)(int)cg[2], dx1 * fg.x, ag[j][2]);
                ag[j][3] = fmaf((float)(int)cg[3], dx1 * fg.y, ag[j][3]);
                au[j][0] = fmaf((float)(int)cu[0], dx0 * fu.x, au[j][0]);
                au[j][1] = fmaf((float)(int)cu[1], dx0 * fu.y, au[j][1]);
                au[j][2] = fmaf((float)(int)cu[2], dx1 * fu.x, au[j][2]);
                au[j][3] = fmaf((float)(int)cu[3], dx1 * fu.y, au[j][3]);
            }
            if (more) t8q2_store_w(sWt, sSt, nxt, &a, wr, wc);
            __syncthreads();
        }

        // 次のスーパーブロックのタイル先頭を先に int8 へ落としておく。
        if (sb + 1 < nsup) {
            t8q2_cp_wait<0>();
            __syncthreads();
            const int nsb = sb + 1;
            const unsigned int al2 = (unsigned int)((unsigned long long)(size_t)(
                                                        wrow + (size_t)nsb * (size_t)RB) &
                                                    3ull);
            const unsigned char* r2 = smat + (size_t)(nsb & 1) * (64u * LD) + row_off + al2;
            T8Q2W a;
            t8q2_w8_s<TY>(r2, 0, wc, &a);
            t8q2_store_w(sWt, sSt, ((nsb * 8) & 1), &a, wr, wc);
            __syncthreads();
        }
    }

    t8q2_epilogue_gu(ag, au, n0, n_out, nb_out, act8, act_s, rb, tok0, tok1, v0, v1, t);
}

// ---------------------------------------------------------------------------
// down: out[(ro+t)*n_out + ncol] = W_down(ncol..) · act8[(ro+t)]
// ---------------------------------------------------------------------------
template <int TY>
__device__ __forceinline__ void t8q2_body_dn(
    const unsigned long long* __restrict__ wdtab, const signed char* __restrict__ xq,
    const float* __restrict__ xs, float* __restrict__ out, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes,
    int ro_base)
{
    __shared__ __align__(16) unsigned char sW[2 * T8Q2_BN * T8Q2_LD];
    __shared__ __align__(16) __half sS[2 * T8Q2_BN];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * T8Q2_BN;
    const int m0 = (int)blockIdx.y * T8Q2_BM;
    T8Q2Seg s;
    if (!t8q2_seg(seg, nseg, m0, &s)) return;
    const unsigned char* wd = reinterpret_cast<const unsigned char*>(wdtab[blockIdx.z]);

    const int nstep = n_in >> 5;
    const int wr = tid >> 2;
    const int wc = tid & 3;
    const int nbs = n_in >> 5;

    const int tok0 = m0 + warp * 16 + g;
    const int tok1 = tok0 + 8;
    const bool v0 = tok0 < s.m;
    const bool v1 = tok1 < s.m;
    const int rb = s.ro - ro_base;
    const size_t xr0 = v0 ? (size_t)(rb + tok0) : 0u;
    const size_t xr1 = v1 ? (size_t)(rb + tok1) : 0u;
    const size_t xo0 = xr0 * (size_t)n_in;
    const size_t xo1 = xr1 * (size_t)n_in;
    const size_t so0 = xr0 * (size_t)nbs;
    const size_t so1 = xr1 * (size_t)nbs;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;

    {
        T8Q2W a;
        t8q2_w8<TY>(wd + (size_t)(n0 + wr) * (size_t)row_bytes, 0, wc, &a);
        t8q2_store_w(sW, sS, 0, &a, wr, wc);
    }
    __syncthreads();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        const int nxt = (st + 1) & 1;
        const bool more = (st + 1) < nstep;
        T8Q2W a;
        if (more) t8q2_w8<TY>(wd + (size_t)(n0 + wr) * (size_t)row_bytes, (st + 1) << 5, wc, &a);

        const int k0 = st << 5;
        const unsigned int a0 = v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 4 * t)
                                   : 0u;
        const unsigned int a2 =
            v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 16 + 4 * t) : 0u;
        const unsigned int a1 = v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 4 * t)
                                   : 0u;
        const unsigned int a3 =
            v1 ? *reinterpret_cast<const unsigned int*>(xq + xo1 + k0 + 16 + 4 * t) : 0u;
        const float dx0 = v0 ? xs[so0 + (size_t)st] : 0.0f;
        const float dx1 = v1 ? xs[so1 + (size_t)st] : 0.0f;

        const unsigned char* base = sW + cur * (T8Q2_BN * T8Q2_LD);
        const __half* sd = sS + cur * T8Q2_BN;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = j * 8 + g;
            const unsigned int b0 = *reinterpret_cast<const unsigned int*>(base + t8q2_swz(row, 4 * t));
            const unsigned int b1 =
                *reinterpret_cast<const unsigned int*>(base + t8q2_swz(row, 16 + 4 * t));
            unsigned int c[4] = {0u, 0u, 0u, 0u};
            t8q2_mma(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(sd + j * 8 + 2 * t));
            acc[j][0] = fmaf((float)(int)c[0], dx0 * f.x, acc[j][0]);
            acc[j][1] = fmaf((float)(int)c[1], dx0 * f.y, acc[j][1]);
            acc[j][2] = fmaf((float)(int)c[2], dx1 * f.x, acc[j][2]);
            acc[j][3] = fmaf((float)(int)c[3], dx1 * f.y, acc[j][3]);
        }
        if (more) t8q2_store_w(sW, sS, nxt, &a, wr, wc);
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
        if (v0) {
            float* o = out + (size_t)(s.ro + tok0) * (size_t)n_out + (size_t)col;
            o[0] = acc[j][0];
            o[1] = acc[j][1];
        }
        if (v1) {
            float* o = out + (size_t)(s.ro + tok1) * (size_t)n_out + (size_t)col;
            o[0] = acc[j][2];
            o[1] = acc[j][3];
        }
    }
}

// ---------------------------------------------------------------------------
// エントリ。gu の IQ2_S / IQ3_XXS が cp.async 版 (v3)。
// down と quant は tc8q2 と同一 (dn は v3 にしても速くならない、task 4281)。
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 2)
dno_exp_tc8q3_gu_iq2s(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3<0, false>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out, row_bytes,
                    ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 2)
dno_exp_tc8q3_gu_iq3xxs(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3<1, false>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out, row_bytes,
                         ro_base);
}

// task 4416: BM=256 / 512 スレッドの gu (`DENNO_PF_EXP_BM256`、既定 off)。
// 引数は BM=128 版と同一 (ABI も同じ 13 本) なので、ホストは grid.y と
// blockDim.x だけを変えて起動する。**カーネルと起動形は必ず対で選ぶ**
// (BM=128 の形で起動すると 256 行タイルの半分しか計算されず出力が壊れる。
// lab t4416c の c2000_cold が `!!!!` になった)。
//
// lab の結果 (t4416f、3,826、nsys): tc8q3 の合計は +6.6% で**遅い**。
// 1 ブロック/SM になり、k ステップごとの `__syncthreads()` の待ちを隠す
// 2 本目のブロックが消えるため (推定)。既定 off のまま。
extern "C" __global__ void __launch_bounds__(T8Q2_THREADS2, 1)
dno_exp_tc8q3_gu_iq2s_bm256(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3m2<0, false>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out,
                         row_bytes, ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS2, 1)
dno_exp_tc8q3_gu_iq3xxs_bm256(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3m2<1, false>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out,
                         row_bytes, ro_base);
}

// ---------------------------------------------------------------------------
// task 4451: `DENNO_PF_EXP_GLUE_OPT` の gu。引数は上の 4 本と同一 (13 本) で、
// **xq をトークン番号で引く**点だけが違う (BYTOK=true)。
//
// 従来は行を (トークン, expert) で gather してから量子化していたので、同じ
// トークンの行が expert の数だけ量子化されていた (14k の [exp-pf-stream]
// rows=6,728,640 対 ntok=14,018 x 48 層 = 673,344 行 = **約 10 倍**)。BYTOK 版は
// ホストがトークン単位で 1 回だけ量子化した `xq` を `rows` (行 → トークン番号)
// で引く。量子化の集合と丸めは 1 行 1 回で同じなので**値はビット一致**する。
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 2)
dno_exp_tc8q3_gu_iq2s_tok(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3<0, true>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out,
                             row_bytes, ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 2)
dno_exp_tc8q3_gu_iq3xxs_tok(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3<1, true>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out,
                             row_bytes, ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS2, 1)
dno_exp_tc8q3_gu_iq2s_bm256_tok(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3m2<0, true>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out,
                               row_bytes, ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS2, 1)
dno_exp_tc8q3_gu_iq3xxs_bm256_tok(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3m2<1, true>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in, n_out,
                               row_bytes, ro_base);
}

// ---------------------------------------------------------------------------
// task 4661: `DENNO_PF_EXP_GU_OPT` の gu。v3 (BM=128 / 256 スレッド /
// 非 BYTOK) と起動形は同じで、IQ2_S のデコードだけ整数の固定小数点になる
// (IQ3_XXS は元から表引きで変換を使わないので v3 と同一のコード)。
// 出力は丸めだけが変わる (md5 は変わりうる)。
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 2)
dno_exp_tc8q3_gu_iq2s_opt(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3<0, false, true>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in,
                                    n_out, row_bytes, ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 2)
dno_exp_tc8q3_gu_iq3xxs_opt(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3<1, false, true>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in,
                                    n_out, row_bytes, ro_base);
}

// ---------------------------------------------------------------------------
// task 4831: `DENNO_PF_EXPMOE_PREP_OPT` の gu。task 4451 の BYTOK 版 (`_tok`) に
// task 4661 の整数 dequant (IOPT) を足しただけ = BYTOK + 整数 dequant。
//
// 融合 (トークン単位の 1 回だけの量子化) を on にすると、gu は BYTOK 版へ
// 切り替わる。4451 の BYTOK 版は v3 のデコード (FP64 パイプの変換命令) を
// そのまま使うので、4661 の整数 dequant を失って IQ2_S が 1 割強遅くなる
// (lab t4831a: iq2s 394.6 -> 504.7 us/呼び出し、iq3xxs 352.1 -> 378.1)。
// ここでは両方を同時に使う。IQ3_XXS は元から表引きなので IOPT の差は無く、
// このエントリは IQ2_S のためだけに在る (ホストは slot 0 だけこれを使う)。
// 起動形 (BM=128 / 256 スレッド / 13 引数) は `_tok` と同一。
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 2)
dno_exp_tc8q3_gu_iq2s_tok_opt(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const signed char* __restrict__ xq, const float* __restrict__ xs,
    signed char* __restrict__ act8, float* __restrict__ act_s,
    const unsigned int* __restrict__ seg, const unsigned int* __restrict__ rows, int nseg,
    int n_in, int n_out, int row_bytes, int ro_base)
{
    t8q2_body_gu_v3<0, true, true>(wgtab, wutab, xq, xs, act8, act_s, seg, rows, nseg, n_in,
                                   n_out, row_bytes, ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 3)
dno_exp_tc8q3_dn_iq4nl(
    const unsigned long long* __restrict__ wdtab, const signed char* __restrict__ xq,
    const float* __restrict__ xs, float* __restrict__ out, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes,
    int ro_base)
{
    t8q2_body_dn<4>(wdtab, xq, xs, out, seg, rows, nseg, n_in, n_out, row_bytes, ro_base);
}

extern "C" __global__ void __launch_bounds__(T8Q2_THREADS, 3)
dno_exp_tc8q3_dn_q2_0(
    const unsigned long long* __restrict__ wdtab, const signed char* __restrict__ xq,
    const float* __restrict__ xs, float* __restrict__ out, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes,
    int ro_base)
{
    t8q2_body_dn<5>(wdtab, xq, xs, out, seg, rows, nseg, n_in, n_out, row_bytes, ro_base);
}
