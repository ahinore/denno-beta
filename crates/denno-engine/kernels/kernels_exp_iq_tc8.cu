// denno CUDA prefill の expert GEMM を int8 の tensor core
// (`mma.sync.aligned.m16n8k32` s8 x s8 -> s32) で回す (task 3861)。
//
// PTX へのコンパイル (build_ptx.sh の `exp_iq_tc8`、この target だけ compute_90):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_exp_iq_tc8.cu -o kernels_exp_iq_tc8.ptx
//
// int8 の mma は sm_80 以降。PTX は前方互換なので実機 (sm_120) で JIT される。
//
// # なぜ int8 か (task 3861 の実測)
//
// c8000_cold (14,018 トークン) の experts 段は gpu_busy 1,376 ms で、内訳は
// `dno_exp_tc_gu_*` / `dno_exp_tc_dn_*` (bf16 wmma) が支配している。重みは 1 パス
// 46.5 GB しかないので DRAM 帯域 (1.7 TB/s) では 30 ms にしかならない。時間は
// **重みのデコード (dequant)** が使っている: 現行カーネルは m タイル (64 行) ごとに
// 重みタイルを丸ごとデコードし直すので、1 expert 545 行では 9 回デコードされる。
//
// このカーネルは (1) タイルを 128 トークンに広げてデコードの重複を半分にし、
// (2) デコードの出力を bf16 ではなく **int8** にする。IQ2_S / IQ3_XXS の格子値は
// 整数 (IQ2_S {8,25,43} / IQ3_XXS {4,12,20,28,36,44,52,62}) なので、
// w = d * scale_nib * grid * sign は「int8 の表引き + 符号」で作れる。IQ4_NL は
// 表が元から int8 (-127..127)、Q2_0 は (q-1) なので **どちらも厳密**。
//
// # 数値契約
//
// なし (prefill の射影は 2026-10-28 のオペレーター指示でビット一致契約の外)。
// 重みは 32 要素ブロックごとに int8 へ量子化し (IQ3_XXS / IQ2_S は 0.4% の丸め)、
// 活性も 32 要素ブロックごとに int8 へ対称量子化する (±127、round-to-nearest-even)。
// 積和は s32 で取り、ブロックごとに dW * dX を掛けて f32 へ足す (32 要素ごとに
// スケールが違うので s32 をブロックをまたいで積むことはできない)。
//
// IQ2_S は **16 要素ごと**にスケール nibble が変わる (scales の下位/上位)。
// 32 要素の mma 1 回に対しては、その 32 要素の 2 つの nibble の大きい方を基準に
// 取り、小さい側の値を比で割り付ける (絶対誤差は大きい方のスケールで抑えられる
// ので、32 要素の内積に対して相対 0.6% 程度)。
//
// # segment 表 (const unsigned int* seg、1 segment = 4 語) — tc 版と同じ
//
//   seg[s*4 + 0] = m / seg[s*4 + 1] = row_off / 2,3 = 予約
//   `rows[i]` は行 i のトークン番号。down は act が詰まっているので rows[i] = i。
//
// # 起動形 (ホスト側 `pf_launch_group_tc` が同じ条件を検査する)
//
//   grid = (n_out / T8_BN, ceil(max_m / T8_BM), nseg)、block = 256
//   n_out % 64 == 0。gate/up は k = n_in が 256 の倍数 (IQ の 256 要素ブロック)、
//   down は IQ4_NL が 32 の倍数、Q2_0 が 64 の倍数。
//
// 共有メモリ (静的): 重み int8 は 1 枚 2 x 64 x 32 B = 4 KiB、スケールは
// 2 x 64 x 2 B = 256 B。gate/up で 2 枚 + 2 枚 = 8.5 KiB。活性は smem を使わない
// (量子化のスケールが 32 要素 = レーン 4 本にまたがるので、A 断片を持つレーンが
// f32 を読み、shfl で amax を揃えて int8 にする)。

#include <cuda_fp16.h>
#include "kernels_exp_iq_tables.h"

// タイル。値の行にコメントを付けないこと (kernel_invariants が `#define` の
// 行末までを値として読む)。
#define T8_BM 128
#define T8_BN 64
#define T8_LD 32
#define T8_THREADS 256

// 型番号 (ホストの `exp_pf::slot` と同じ。この 4 型だけを扱う)
//   0 = IQ2_S / 1 = IQ3_XXS / 4 = IQ4_NL / 5 = Q2_0

// ---------------------------------------------------------------------------
// f16 -> f32 (kernels_exp_iq_tc.cu の dno_tcq_f16 と同一。NaN だけ手書き)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float t8_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ unsigned int t8_u32(const unsigned char* p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16)
           | ((unsigned int)p[3] << 24);
}

// ---------------------------------------------------------------------------
// int8 の表。IQ3_XXS の格子値は 8 種 (4,12,20,28,36,44,52,62)、IQ2_S は 3 種
// (8,25,43)。どちらも gv>>2 が 1..15 の異なる値になるので 16 要素の表で引ける。
// 値は round(gv * 127 / max_gv)。
//   IQ3_XXS: 4->8 12->25 20->41 28->57 36->74 44->90 52->107 62->127
//   IQ2_S  : 8->24 25->74 43->127
// ---------------------------------------------------------------------------
__device__ const signed char t8_iq3xxs_i8[16] = {
    0, 8, 0, 25, 0, 41, 0, 57, 0, 74, 0, 90, 0, 107, 0, 127,
};
__device__ const signed char t8_iq2s_i8[16] = {
    0, 0, 24, 0, 0, 0, 74, 0, 0, 0, 127, 0, 0, 0, 0, 0,
};

// 8 個の int (-127..127) を 2 語に詰める。
__device__ __forceinline__ void t8_pack8(const int* v, unsigned int* lo, unsigned int* hi)
{
    *lo = ((unsigned int)v[0] & 0xffu) | (((unsigned int)v[1] & 0xffu) << 8)
          | (((unsigned int)v[2] & 0xffu) << 16) | (((unsigned int)v[3] & 0xffu) << 24);
    *hi = ((unsigned int)v[4] & 0xffu) | (((unsigned int)v[5] & 0xffu) << 8)
          | (((unsigned int)v[6] & 0xffu) << 16) | (((unsigned int)v[7] & 0xffu) << 24);
}

// デコード結果 (8 要素ぶんの int8 と、その 32 要素ブロックのスケール)
struct T8W {
    unsigned int lo;
    unsigned int hi;
    float s;
};

// IQ3_XXS: 98 B / 256 要素。32 要素ごとに 1 つの nibble スケールと 4 つの符号表。
__device__ __forceinline__ void t8_w8_iq3xxs(const unsigned char* rowp, int k0, int j, T8W* o)
{
    const int sb = k0 >> 8;
    const int sub = (k0 >> 5) & 7;
    const unsigned char* blk = rowp + (size_t)sb * 98u;
    const float d = t8_f16(blk);
    const unsigned int aux = t8_u32(blk + 66 + sub * 4);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned int signs = (unsigned int)__ldg(&dno_ksigns_iq2xs[(aux >> (7 * j)) & 127u]);
    const unsigned int g1 = __ldg(&dno_iq3xxs_grid[blk[2 + sub * 8 + 2 * j]]);
    const unsigned int g2 = __ldg(&dno_iq3xxs_grid[blk[2 + sub * 8 + 2 * j + 1]]);
    int v[8];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = (int)t8_iq3xxs_i8[((g1 >> (8 * u)) & 0xffu) >> 2];
        v[u] = (signs & (1u << u)) ? -q : q;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = (int)t8_iq3xxs_i8[((g2 >> (8 * u)) & 0xffu) >> 2];
        v[4 + u] = (signs & (1u << (u + 4))) ? -q : q;
    }
    t8_pack8(v, &o->lo, &o->hi);
    o->s = db * (62.0f / 127.0f);
}

// IQ2_S: 82 B / 256 要素。32 要素ブロックの scales 1 バイトが **16 要素ずつ**の
// nibble 2 つ。32 要素の mma には大きい方の nibble を基準に取り、小さい側の
// 値を比で割り付ける。
__device__ __forceinline__ void t8_w8_iq2s(const unsigned char* rowp, int k0, int j, T8W* o)
{
    const int sb = k0 >> 8;
    const int sub = (k0 >> 5) & 7;
    const unsigned char* blk = rowp + (size_t)sb * 82u;
    const float d = t8_f16(blk);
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
    t8_pack8(v, &o->lo, &o->hi);
    o->s = smax * (43.0f / 127.0f);
}

// IQ4_NL: 18 B / 32 要素。値は元から int8 の表 (-127..127)。**厳密**。
__device__ __forceinline__ void t8_w8_iq4nl(const unsigned char* rowp, int k0, int j, T8W* o)
{
    const int s = k0 >> 5;
    const unsigned char* blk = rowp + (size_t)s * 18u;
    const float d = t8_f16(blk);
    const int half = j >> 1;
    const int b0 = (j & 1) * 8;
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const unsigned int byte = (unsigned int)blk[2 + b0 + u];
        const unsigned int q = half ? (byte >> 4) : (byte & 0x0fu);
        v[u] = (int)dno_kvalues_iq4nl[q];
    }
    t8_pack8(v, &o->lo, &o->hi);
    o->s = d;
}

// Q2_0: 18 B / 64 要素。値は (q - 1) * d なので int8 は q - 1。**厳密**。
__device__ __forceinline__ void t8_w8_q2_0(const unsigned char* rowp, int k0, int j, T8W* o)
{
    const int b = k0 >> 6;
    const unsigned char* blk = rowp + (size_t)b * 18u;
    const float d = t8_f16(blk);
    const int ofs = (k0 & 63) + j * 8;
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int p = ofs + u;
        const unsigned int q = ((unsigned int)blk[2 + (p >> 2)] >> ((p & 3) * 2)) & 3u;
        v[u] = (int)q - 1;
    }
    t8_pack8(v, &o->lo, &o->hi);
    o->s = d;
}

template <int TY>
__device__ __forceinline__ void t8_w8(const unsigned char* rowp, int k0, int j, T8W* o)
{
    if (TY == 0) t8_w8_iq2s(rowp, k0, j, o);
    else if (TY == 1) t8_w8_iq3xxs(rowp, k0, j, o);
    else if (TY == 4) t8_w8_iq4nl(rowp, k0, j, o);
    else t8_w8_q2_0(rowp, k0, j, o);
}

// ---------------------------------------------------------------------------
// int8 mma (m16n8k32, A row-major / B col-major, s32 アキュムレート)。
// フラグメント (PTX ISA の m16n8k32 .s8 の表、kernels_gemm_tc3.cu と同一):
//   A: a0 = (row g, k 4t..4t+3)  a1 = (row g+8, k 4t..4t+3)
//      a2 = (row g, k 16+4t..+3) a3 = (row g+8, k 16+4t..+3)
//   B: b0 = (k 4t..4t+3, col g)  b1 = (k 16+4t..+3, col g)
//   C/D: c0,c1 = (row g, col 2t, 2t+1)  c2,c3 = (row g+8, col 2t, 2t+1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void t8_mma(unsigned int& c0, unsigned int& c1, unsigned int& c2,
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
__device__ __forceinline__ int t8_q1(float v, float inv)
{
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    return q;
}

__device__ __forceinline__ unsigned int t8_pack4(float x, float y, float z, float w, float inv)
{
    const unsigned int q0 = (unsigned int)t8_q1(x, inv) & 0xffu;
    const unsigned int q1 = (unsigned int)t8_q1(y, inv) & 0xffu;
    const unsigned int q2 = (unsigned int)t8_q1(z, inv) & 0xffu;
    const unsigned int q3 = (unsigned int)t8_q1(w, inv) & 0xffu;
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// トークン 1 本の 32 要素 (k0..k0+31) を int8 へ量子化する。
// `valid` が偽なら 0 を返す。**呼び出し側は分岐せずに必ず呼ぶ**こと
// (shfl.sync を 32 レーン全部で揃えるため。tc3 の lab t1612a と同じ理由)。
__device__ __forceinline__ void t8_q8(const float* __restrict__ xr, bool valid, int k0, int t,
                                      unsigned int* lo, unsigned int* hi, float* dout)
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
    *lo = t8_pack4(v0.x, v0.y, v0.z, v0.w, inv);
    *hi = t8_pack4(v1.x, v1.y, v1.z, v1.w, inv);
}

struct T8Seg {
    int m;
    int ro;
};

__device__ __forceinline__ bool t8_seg(const unsigned int* __restrict__ seg, int nseg, int m0,
                                       T8Seg* s)
{
    const int si = (int)blockIdx.z;
    if (si >= nseg) return false;
    const unsigned int* sg = seg + (size_t)si * 4u;
    s->m = (int)sg[0];
    s->ro = (int)sg[1];
    return s->m > 0 && m0 < s->m;
}

// 重みタイル 1 枚 (T8_BN 行 x 32 要素) を smem へ。スレッドは 1 行 8 要素。
__device__ __forceinline__ void t8_store_w(unsigned char* sW, __half* sS, int stage, const T8W* t,
                                           int wr, int wc)
{
    unsigned char* dst = sW + stage * (T8_BN * T8_LD) + wr * T8_LD + wc * 8;
    *reinterpret_cast<unsigned int*>(dst) = t->lo;
    *reinterpret_cast<unsigned int*>(dst + 4) = t->hi;
    if (wc == 0) sS[stage * T8_BN + wr] = __float2half(t->s);
}

// ---------------------------------------------------------------------------
// gate + up + silu 積。act[(ro+t)*n_out + ncol] = silu(gate) * up
// ---------------------------------------------------------------------------
template <int TY>
__device__ __forceinline__ void t8_body_gu(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const float* __restrict__ x, float* __restrict__ act, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ __align__(16) unsigned char sWG[2 * T8_BN * T8_LD];
    __shared__ __align__(16) unsigned char sWU[2 * T8_BN * T8_LD];
    __shared__ __align__(16) __half sSG[2 * T8_BN];
    __shared__ __align__(16) __half sSU[2 * T8_BN];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * T8_BN;
    const int m0 = (int)blockIdx.y * T8_BM;
    T8Seg s;
    if (!t8_seg(seg, nseg, m0, &s)) return;
    const unsigned char* wg = reinterpret_cast<const unsigned char*>(wgtab[blockIdx.z]);
    const unsigned char* wu = reinterpret_cast<const unsigned char*>(wutab[blockIdx.z]);

    const int nstep = n_in >> 5;
    const int wr = tid >> 2;
    const int wc = tid & 3;

    const int tok0 = m0 + warp * 16 + g;
    const int tok1 = tok0 + 8;
    const bool v0 = tok0 < s.m;
    const bool v1 = tok1 < s.m;
    const size_t xo0 = v0 ? (size_t)rows[(size_t)s.ro + (size_t)tok0] * (size_t)n_in : 0u;
    const size_t xo1 = v1 ? (size_t)rows[(size_t)s.ro + (size_t)tok1] * (size_t)n_in : 0u;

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
        T8W a, b;
        t8_w8<TY>(wg + (size_t)(n0 + wr) * (size_t)row_bytes, 0, wc, &a);
        t8_w8<TY>(wu + (size_t)(n0 + wr) * (size_t)row_bytes, 0, wc, &b);
        t8_store_w(sWG, sSG, 0, &a, wr, wc);
        t8_store_w(sWU, sSU, 0, &b, wr, wc);
    }
    __syncthreads();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        const int nxt = (st + 1) & 1;
        const bool more = (st + 1) < nstep;
        T8W a, b;
        if (more) {
            t8_w8<TY>(wg + (size_t)(n0 + wr) * (size_t)row_bytes, (st + 1) << 5, wc, &a);
            t8_w8<TY>(wu + (size_t)(n0 + wr) * (size_t)row_bytes, (st + 1) << 5, wc, &b);
        }

        const int k0 = st << 5;
        unsigned int a0, a1, a2, a3;
        float dx0, dx1;
        t8_q8(x + xo0, v0, k0, t, &a0, &a2, &dx0);
        t8_q8(x + xo1, v1, k0, t, &a1, &a3, &dx1);

        const unsigned char* bg = sWG + cur * (T8_BN * T8_LD);
        const unsigned char* bu = sWU + cur * (T8_BN * T8_LD);
        const __half* sg = sSG + cur * T8_BN;
        const __half* su = sSU + cur * T8_BN;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = j * 8 + g;
            const unsigned int gb0 =
                *reinterpret_cast<const unsigned int*>(bg + row * T8_LD + 4 * t);
            const unsigned int gb1 =
                *reinterpret_cast<const unsigned int*>(bg + row * T8_LD + 16 + 4 * t);
            const unsigned int ub0 =
                *reinterpret_cast<const unsigned int*>(bu + row * T8_LD + 4 * t);
            const unsigned int ub1 =
                *reinterpret_cast<const unsigned int*>(bu + row * T8_LD + 16 + 4 * t);
            unsigned int cg[4] = {0u, 0u, 0u, 0u};
            unsigned int cu[4] = {0u, 0u, 0u, 0u};
            t8_mma(cg[0], cg[1], cg[2], cg[3], a0, a1, a2, a3, gb0, gb1);
            t8_mma(cu[0], cu[1], cu[2], cu[3], a0, a1, a2, a3, ub0, ub1);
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
            t8_store_w(sWG, sSG, nxt, &a, wr, wc);
            t8_store_w(sWU, sSU, nxt, &b, wr, wc);
        }
        __syncthreads();
    }

    // 書き出し: 行 = ro + tok0 / tok1、列 = n0 + j*8 + 2t, +1
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
        if (v0) {
            float* o = act + (size_t)(s.ro + tok0) * (size_t)n_out + (size_t)col;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float gv = ag[j][i];
                o[i] = (gv / (1.0f + expf(-gv))) * au[j][i];
            }
        }
        if (v1) {
            float* o = act + (size_t)(s.ro + tok1) * (size_t)n_out + (size_t)col;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float gv = ag[j][2 + i];
                o[i] = (gv / (1.0f + expf(-gv))) * au[j][2 + i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// down: out[(ro+t)*n_out + ncol] = W_down(ncol..) · act[(ro+t)]
// ---------------------------------------------------------------------------
template <int TY>
__device__ __forceinline__ void t8_body_dn(
    const unsigned long long* __restrict__ wdtab, const float* __restrict__ x,
    float* __restrict__ out, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes)
{
    __shared__ __align__(16) unsigned char sW[2 * T8_BN * T8_LD];
    __shared__ __align__(16) __half sS[2 * T8_BN];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n0 = (int)blockIdx.x * T8_BN;
    const int m0 = (int)blockIdx.y * T8_BM;
    T8Seg s;
    if (!t8_seg(seg, nseg, m0, &s)) return;
    const unsigned char* wd = reinterpret_cast<const unsigned char*>(wdtab[blockIdx.z]);

    const int nstep = n_in >> 5;
    const int wr = tid >> 2;
    const int wc = tid & 3;

    const int tok0 = m0 + warp * 16 + g;
    const int tok1 = tok0 + 8;
    const bool v0 = tok0 < s.m;
    const bool v1 = tok1 < s.m;
    const size_t xo0 = v0 ? (size_t)rows[(size_t)s.ro + (size_t)tok0] * (size_t)n_in : 0u;
    const size_t xo1 = v1 ? (size_t)rows[(size_t)s.ro + (size_t)tok1] * (size_t)n_in : 0u;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;

    {
        T8W a;
        t8_w8<TY>(wd + (size_t)(n0 + wr) * (size_t)row_bytes, 0, wc, &a);
        t8_store_w(sW, sS, 0, &a, wr, wc);
    }
    __syncthreads();

    for (int st = 0; st < nstep; ++st) {
        const int cur = st & 1;
        const int nxt = (st + 1) & 1;
        const bool more = (st + 1) < nstep;
        T8W a;
        if (more) t8_w8<TY>(wd + (size_t)(n0 + wr) * (size_t)row_bytes, (st + 1) << 5, wc, &a);

        const int k0 = st << 5;
        unsigned int a0, a1, a2, a3;
        float dx0, dx1;
        t8_q8(x + xo0, v0, k0, t, &a0, &a2, &dx0);
        t8_q8(x + xo1, v1, k0, t, &a1, &a3, &dx1);

        const unsigned char* base = sW + cur * (T8_BN * T8_LD);
        const __half* sd = sS + cur * T8_BN;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = j * 8 + g;
            const unsigned int b0 =
                *reinterpret_cast<const unsigned int*>(base + row * T8_LD + 4 * t);
            const unsigned int b1 =
                *reinterpret_cast<const unsigned int*>(base + row * T8_LD + 16 + 4 * t);
            unsigned int c[4] = {0u, 0u, 0u, 0u};
            t8_mma(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(sd + j * 8 + 2 * t));
            acc[j][0] = fmaf((float)(int)c[0], dx0 * f.x, acc[j][0]);
            acc[j][1] = fmaf((float)(int)c[1], dx0 * f.y, acc[j][1]);
            acc[j][2] = fmaf((float)(int)c[2], dx1 * f.x, acc[j][2]);
            acc[j][3] = fmaf((float)(int)c[3], dx1 * f.y, acc[j][3]);
        }
        if (more) t8_store_w(sW, sS, nxt, &a, wr, wc);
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

extern "C" __global__ void dno_exp_tc8_gu_iq2s(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const float* __restrict__ x, float* __restrict__ act, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes)
{
    t8_body_gu<0>(wgtab, wutab, x, act, seg, rows, nseg, n_in, n_out, row_bytes);
}

extern "C" __global__ void dno_exp_tc8_gu_iq3xxs(
    const unsigned long long* __restrict__ wgtab, const unsigned long long* __restrict__ wutab,
    const float* __restrict__ x, float* __restrict__ act, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes)
{
    t8_body_gu<1>(wgtab, wutab, x, act, seg, rows, nseg, n_in, n_out, row_bytes);
}

extern "C" __global__ void dno_exp_tc8_dn_iq4nl(
    const unsigned long long* __restrict__ wdtab, const float* __restrict__ x,
    float* __restrict__ out, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes)
{
    t8_body_dn<4>(wdtab, x, out, seg, rows, nseg, n_in, n_out, row_bytes);
}

extern "C" __global__ void dno_exp_tc8_dn_q2_0(
    const unsigned long long* __restrict__ wdtab, const float* __restrict__ x,
    float* __restrict__ out, const unsigned int* __restrict__ seg,
    const unsigned int* __restrict__ rows, int nseg, int n_in, int n_out, int row_bytes)
{
    t8_body_dn<5>(wdtab, x, out, seg, rows, nseg, n_in, n_out, row_bytes);
}
