// task 4722: prefill の hc mix の末尾 (mixed / inject / inject の 1/hc) を
// **2 起動**に畳むカーネル。既定 off の `DENNO_PF_MIX_NON_GEMM_FUSE` で撃つ。
//
// なぜ (REPORT_P4597 の 14k prefill の ncu 内訳 / lab t4722b の nsys 実測):
//   `dno_pf_mixed_fs` 73.2 ms と `dno_mix_inj2_bf16` 59.8 ms が 864 呼び出しで
//   残っていた。どちらも **xn [nt][hc][e] を先頭から読む**。xn は norm が書いた
//   1 本で、2 回読むと DRAM の読みが 1 本ぶん (実形 nt=584 / hc=4 / e=2,560 で
//   23.9 MB/呼び出し) 丸ごと無駄になる。
//
//   ただし **1 ブロック = 1 トークンにすると inject の並列度が落ちる**
//   (t4722b: 864 呼び出しで 165.5 ms = 従来の 133.8 ms より +24%)。inject は
//   k = 10,240 を 256 スレッドで舐めるので 1 トークン 1 ブロックでは
//   SM あたり 3.4 ブロックしか出ず、レイテンシ律速 (69.2 us で 70.6 MB =
//   1.0 TB/s だが、うち DRAM は 23.9 MB だけ) になる。mixed 側は
//   grid = (e/256, nt) = 5,840 ブロックで並列度が足りている。
//
//   そこで **mixed の grid をそのまま使い**、そのブロックが持つ列 (d) の
//   s = 0..hc-1 を inject の部分和にも使う。inject の k は e 列 x hc 行なので、
//   c ブロック目の部分和は k の 1/hc ずつを覆い、最後に c 方向を小さな
//   reduce で足せばよい (部分和は nt*hc*10 個 = 93 KB、`lo` の置き場を借りる)。
//
//   1 呼び出しの DRAM 読み: 従来 mixed_fs 53.8 + inj2 23.9 (wi は L2) = 77.7 MB
//   -> 融合 53.8 MB (-31%)。exp の並列度は mixed_fs と同じ。
//
// 何をするか:
//   dno_pf_mix_nongemm_fuse : grid = (ceil(e/256), nt) / block = 256。
//     1 スレッド = 1 列 d。s を昇順に hc 回まわして
//       - mixed の 1 出力 (s = 0 は代入、s >= 1 は __fadd_rn)
//       - inject の部分和 (hc 本、__fmaf_rn)
//     を作り、inject は warp 木 -> 8 warp の順で縮約して part[c][t][hc] へ。
//   dno_pf_mix_nongemm_red : grid = ceil(nt*hc/256) / block = 256。
//     part[c][t][j] を c 昇順に足し、1/hc を掛けて inj[t][j] へ (inj_scale も畳む)。
//
// 数値: **mixed は従来の `dno_pf_mixed_fs` とビット一致**(式も s の順も同じ)。
//   inject は k を c ブロックに割るので和の順が変わる (決定論的)。
//   1/hc は `dno_pf_inj` と同じ __fmul_rn。ホスト側は形が合わない / PTX が
//   無いとき従来の 2 段へ落ちる。
//
// 前提 (ホストの `pf_mix_nongemm_ok` が同じ条件を検査する):
//   - 1 <= hc <= MXF_MAX_HC、kx = hc * e、wi は [hc][kx] の BF16 row-major
//   - xn / gate は f32、mixed / inj / part は f32
//   - part は ceil(e/MXF_THREADS) * nt * hc 個 (ホストは `lo` の置き場を借りる)
//
// 起動形は上のとおり。smem は静的 (8 * MXF_MAX_HC floats = 256 B)。
//
// PTX へのコンパイル (lab に PTX=mix_nongemm を頼む):
//
//   nvcc -ptx -arch=compute_75 -O3 -fmad=false kernels_mix_nongemm.cu -o kernels_mix_nongemm.ptx
#include <cstdint>
#include <cuda_fp16.h>

// 1 ブロックのスレッド数 (cuda/mix.rs の PF_MIX_NONGEMM_THREADS と一致)。
#define MXF_THREADS 256
// inject の出力数 (= hc) の上限 (dno_mix_inj2_bf16 の MXI2_MAX_N と同じ 8)。
#define MXF_MAX_HC 8
// 1 ブロックの warp 数 (縮約の中間)。
#define MXF_WARPS (MXF_THREADS / 32)

// BF16 -> f32 (上位 16 bit の複製。dno_mix_inj2_bf16 と同一)。
__device__ __forceinline__ float mixf_bf16_to_f32(unsigned short b)
{
    return __uint_as_float((unsigned int)b << 16);
}

// 第 1 段: mixed + inject の部分和 (1 スレッド = 1 列)。
extern "C" __global__ void __launch_bounds__(MXF_THREADS, 2)
dno_pf_mix_nongemm_fuse(
    const float *__restrict__ xn,          // [nt][hc][e]
    const float *__restrict__ gate,        // [nt][hc][e]
    float *__restrict__ mixed,             // [nt][e]
    const unsigned short *__restrict__ wi, // [hc][kx] BF16
    float *__restrict__ part,              // [nc][nt][hc]
    int nt,
    int kx,
    int e,
    int hc,
    float inv_hc)
{
    __shared__ float s_red[MXF_WARPS][MXF_MAX_HC];

    const int tid = (int)threadIdx.x;
    const int c = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = c * MXF_THREADS + tid;
    if (d >= e || t >= nt) return;

    const float *xr = xn + (size_t)t * (size_t)kx;
    const float *gr = gate + (size_t)t * (size_t)kx;

    float acc = 0.0f;
    float ip[MXF_MAX_HC];
#pragma unroll
    for (int j = 0; j < MXF_MAX_HC; ++j) {
        ip[j] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < MXF_MAX_HC; ++s) {
        if (s < hc) {
            const size_t i = (size_t)s * (size_t)e + (size_t)d;
            const float xv = xr[i];
            const float gv = gr[i];
            const float sig = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-gv)));
            const float mv = __fmul_rn(xv, sig);
            acc = (s == 0) ? mv : __fadd_rn(acc, mv);
#pragma unroll
            for (int j = 0; j < MXF_MAX_HC; ++j) {
                if (j < hc) {
                    ip[j] = __fmaf_rn(
                        mixf_bf16_to_f32(wi[(size_t)j * (size_t)kx + i]), xv, ip[j]);
                }
            }
        }
    }
    mixed[(size_t)t * (size_t)e + (size_t)d] = __fmul_rn(acc, inv_hc);

    // inject の部分和: warp 木 (5 段) -> warp の 8 本を番号順。
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int j = 0; j < MXF_MAX_HC; ++j) {
            if (j < hc) {
                ip[j] = __fadd_rn(ip[j], __shfl_down_sync(0xffffffffu, ip[j], off));
            }
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < MXF_MAX_HC; ++j) {
            if (j < hc) s_red[warp][j] = ip[j];
        }
    }
    __syncthreads();
    if (tid < hc) {
        float t0 = s_red[0][tid];
#pragma unroll
        for (int w = 1; w < MXF_WARPS; ++w) {
            t0 = __fadd_rn(t0, s_red[w][tid]);
        }
        part[((size_t)c * (size_t)nt + (size_t)t) * (size_t)hc + (size_t)tid] = t0;
    }
}

// 第 2 段: part[c][t][j] を c 昇順に足し、1/hc を掛けて inj へ。
extern "C" __global__ void __launch_bounds__(MXF_THREADS, 4)
dno_pf_mix_nongemm_red(
    const float *__restrict__ part, // [nc][nt][hc]
    float *__restrict__ inj,        // [nt][hc]
    int nc,
    int total, // nt * hc
    float inv_hc)
{
    const int i = (int)blockIdx.x * MXF_THREADS + (int)threadIdx.x;
    if (i >= total) return;
    float acc = 0.0f;
    for (int c = 0; c < nc; ++c) {
        const float v = part[(size_t)c * (size_t)total + (size_t)i];
        acc = (c == 0) ? v : __fadd_rn(acc, v);
    }
    inj[i] = __fmul_rn(acc, inv_hc);
}


// ===========================================================================
// task 4996: prefill hc mix の up (Q8_0) + mixed + inject 部分和を 1 起動に畳む
// (`DENNO_PF_MIX_ELEM_OPT`、既定 off)。
// ===========================================================================
//
// なぜ (lab t4996a の nsys、14k prefill):
//   `dno_gemm_tc_i8_w3` (up) 87.7 ms と `dno_pf_mix_nongemm_fuse` (mixed+inject)
//   77.9 ms が 864 呼び出しで残っていた。up は gate [nt][hc][e] を書き、mixed は
//   その gate を丸ごと読み直す。gate は **mixed しか読まない**ので、up の
//   エピローグで sigmoid と xn の積まで済ませれば [nt][hc][e] の書き + 読み
//   (実形 nt=779 / hc=4 / e=2,560 で 31.9 MB x 2 / 呼び出し) が丸ごと消える。
//
// **lab の結果 (t4996b / t4996c): 既定 off のまま**。融合版は 1 呼び出し
//   670 us で、置き換える 2 段 (up 101 + mixed+inject 90 = 191 us) の 3.5 倍遅い。
//   up の MAC (2.55 GMAC/呼び出し) を int8 テンソルコアで回す既存カーネルに対し、
//   dp4a のこの形は同じ仕事を 6.6 倍遅くしか消化できない (smem を 41 KB -> 13.6 KB
//   に減らしても 663 -> 670 us で不変 = 占有ではなく dp4a の絶対性能)。
//   gate の往復 (31.9 MB x 2) を消す価値より、MAC を TC に任せる価値の方が大きい。
//
// 何をするか (`dno_pf_mix_upmixed_q8`):
//   1 ブロック = (d の 8 列) x (トークン 32 個) / block = 256 (8 warp)。
//   1 warp = 1 トークン。レーン = (s, d) の 32 本 (lane = s*8 + d_local)。
//     - 重み (hc x 8 行 = Q8_0 340 B/行、計 10.4 KB) を smem へ。1 スレッド = 1 行
//       (16 bit 読み -> 32 bit 詰め。34 B ブロックの scale は別配列へ)。
//       smem を 13.6 KB に抑えるのが肝 (41 KB だと 2 ブロック/SM しか載らず、
//       lab t4996b で 663 us/呼び出し = 従来の 2 段の 3.5 倍だった)。
//     - トークンごとに lo 行 (320 f32) を **行スケール**で int8 へ量子化
//       (`dno_gemm_tc_i8_quant2` と同じ amax/127、RNE、±127 飽和、復元スケールは
//       同じ f16 丸め)。量子化した行は warp 専用の smem に置く (同期は __syncwarp)。
//     - 内積は `__dp4a` (Q8_0 の 32 要素ブロック = 8 語)。k ブロックごとに活性の
//       語 8 個をレジスタへ載せてから重みと突き合わせる。
//     - sigmoid は mixed と同じ `__fdividef(1, 1+__expf(-g))`、積は xn との
//       `__fmul_rn`。hc 方向の和は同じ d を持つ 4 レーンの xor 8 / 16 の木
//       (決定的。`dno_pf_mixed_fs` の s 昇順とは丸め順だけが違う)。
//     - inject の部分和 (wi は BF16、k = hc*e) も同じスレッドで作り、warp 全体
//       (s と d の両方) を木で縮約する (`dno_pf_mix_nongemm_fuse` と同じ k 分割。
//       c = blockIdx.x)。
//   第 2 段は既存の `dno_pf_mix_nongemm_red` をそのまま使う (nc = e/8)。
//
// 数値: gate を経由しないので `dno_gemm_tc_i8_w3` の和の順とは違う
//   (int8 量子化の規則は quant2 と同じ)。決定論的。ホストは形が合わない /
//   PTX が無いとき従来の 2 段へ落ちる。
//
// 前提 (ホストの `pf_mix_elem_ok` が同じ条件を検査する):
//   - n_in (= lr) = 320、hc = 4、row_bytes = 340、e % 8 == 0
//   - lo は silu 済みの f32 [nt][320]、xn は f32 [nt][4][e]
//   - wi は [hc][hc*e] の BF16 row-major
//   - part は (e/8) * nt * hc 個 (ホストは `gate` の置き場を借りる)

#define MXU_THREADS 256
#define MXU_WARPS (MXU_THREADS / 32)
#define MXU_BN 8       // 1 ブロックが持つ d 列 (= 1 warp の d 本)
#define MXU_TT 32      // 1 ブロックが持つトークン数
#define MXU_HC 4       // hc (ホストの門番と一致)
#define MXU_NIN 320    // up の k
#define MXU_NB (MXU_NIN / 32)
#define MXU_ROW (MXU_NIN / 32 * 34)
// 1 行の smem ストライド。320 B のままだとレーン間のバンクが 80 語 (= 0 mod 32)
// ずれて 32-way conflict になるので +4 B して 81 語 (gcd(81,32)=1) にする。
#define MXU_QSTRIDE (MXU_NIN + 4)

__device__ __forceinline__ float mxu_f16(unsigned int h)
{
    return __half2float(__ushort_as_half((unsigned short)h));
}

__device__ __forceinline__ float mxu_bf16(unsigned int b)
{
    return __uint_as_float(b << 16);
}

// dno_gemm_tc_i8_quant2 の dno_gi_q1 と同じ (RNE、±127 飽和)。
__device__ __forceinline__ int mxu_q1(float v, float inv)
{
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    return q;
}

extern "C" __global__ void __launch_bounds__(MXU_THREADS, 4)
dno_pf_mix_upmixed_q8(
    const float *__restrict__ lo,          // [nt][MXU_NIN] (silu 済み)
    const unsigned char *__restrict__ w,   // [hc*e][MXU_NIN] Q8_0
    const float *__restrict__ xn,          // [nt][hc][e]
    const unsigned short *__restrict__ wi, // [hc][hc*e] BF16
    float *__restrict__ mixed,             // [nt][e]
    float *__restrict__ part,              // [nc][nt][hc]
    int nt, int e, float inv_hc)
{
    __shared__ __align__(4) signed char sQ[MXU_HC * MXU_BN * MXU_QSTRIDE];
    __shared__ unsigned short sD[MXU_HC * MXU_BN * MXU_NB];
    __shared__ __align__(4) signed char sX[MXU_WARPS][MXU_NIN + 4];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl = lane >> 3;          // s (0..3)
    const int dl = lane & 7;           // d の位置 (0..7)
    const int d0 = (int)blockIdx.x * MXU_BN;

    // 1) 重み hc*8 行を smem へ (1 スレッド = 1 行、16 bit で詰め直す)。
    if (tid < MXU_HC * MXU_BN) {
        const int s_i = tid >> 3;
        const unsigned char *src =
            w + (size_t)(s_i * e + d0 + (tid & 7)) * (size_t)MXU_ROW;
        const unsigned short *p = (const unsigned short *)src;
        signed char *dstq = sQ + tid * MXU_QSTRIDE;
        unsigned int *dq = (unsigned int *)dstq;
        unsigned short *dsc = sD + tid * MXU_NB;
#pragma unroll
        for (int b = 0; b < MXU_NB; ++b) {
            dsc[b] = p[b * 17];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dq[b * 8 + j] = (unsigned int)p[b * 17 + 1 + 2 * j] |
                                ((unsigned int)p[b * 17 + 2 + 2 * j] << 16);
            }
        }
    }
    __syncthreads();

    const int kx = MXU_HC * e;
    const signed char *wrow = sQ + lane * MXU_QSTRIDE;
    const unsigned short *wd = sD + lane * MXU_NB;
    const int d = d0 + dl;
    const int t0 = (int)blockIdx.y * MXU_TT;
    const int t1 = min(nt, t0 + MXU_TT);
    for (int t = t0 + warp; t < t1; t += MXU_WARPS) {
        // 2) lo 行を行スケールで int8 へ (warp 専用 smem、同期は __syncwarp)。
        const float *lr = lo + (size_t)t * MXU_NIN;
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < MXU_NB; ++i) a = fmaxf(a, fabsf(lr[lane + 32 * i]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
        const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
        // 復元スケールは quant2 と同じ f16 (a * (1/127)) を経由する。
        const float xsc = __half2float(__float2half(a * (1.0f / 127.0f)));
        signed char *xw = sX[warp];
#pragma unroll
        for (int i = 0; i < MXU_NB; ++i) {
            xw[lane + 32 * i] = (signed char)mxu_q1(lr[lane + 32 * i], inv);
        }
        __syncwarp();

        // 3) 内積 (k ブロックごとに活性の語 8 個をレジスタへ)。
        float accs = 0.0f;
#pragma unroll 1
        for (int b = 0; b < MXU_NB; ++b) {
            const unsigned int *qx = (const unsigned int *)(xw + 32 * b);
            const unsigned int *qw = (const unsigned int *)(wrow + 32 * b);
            unsigned int xq8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) xq8[j] = qx[j];
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = __dp4a((int)qw[j], (int)xq8[j], dot);
            }
            accs = __fadd_rn(
                accs,
                __fmul_rn((float)dot, __fmul_rn(mxu_f16((unsigned int)wd[b]), xsc)));
        }

        // 4) sigmoid -> xn との積 -> hc 方向の和 (xor 8 / 16 の木) -> mixed。
        const float sig = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-accs)));
        const float xv = xn[(size_t)t * (size_t)kx + (size_t)sl * (size_t)e + (size_t)d];
        float mv = __fmul_rn(xv, sig);
        mv = __fadd_rn(mv, __shfl_xor_sync(0xffffffffu, mv, 8));
        mv = __fadd_rn(mv, __shfl_xor_sync(0xffffffffu, mv, 16));
        if (sl == 0) {
            mixed[(size_t)t * (size_t)e + (size_t)d] = __fmul_rn(mv, inv_hc);
        }

        // 5) inject の部分和 (wi は BF16、k = hc*e)。s と d の両方を縮約する。
        float ip[MXU_HC];
#pragma unroll
        for (int j = 0; j < MXU_HC; ++j) ip[j] = 0.0f;
#pragma unroll
        for (int j = 0; j < MXU_HC; ++j) {
            ip[j] = __fmul_rn(
                mxu_bf16((unsigned int)wi[(size_t)j * (size_t)kx + (size_t)sl * (size_t)e +
                                          (size_t)d]),
                xv);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int j = 0; j < MXU_HC; ++j) {
                ip[j] = __fadd_rn(ip[j], __shfl_xor_sync(0xffffffffu, ip[j], off));
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < MXU_HC; ++j) {
                part[((size_t)blockIdx.x * (size_t)nt + (size_t)t) * MXU_HC + (size_t)j] = ip[j];
            }
        }
    }
}
