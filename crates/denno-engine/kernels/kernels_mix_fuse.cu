// task 3811: turn2 prefill の hc mix (norm -> down -> lo -> up -> mixed -> inject)
// を **2 起動**に畳むカーネル。小さい nt 専用。
//
// なぜ: lab t3786b の `[q4ledger-pf]` は mix 段 29.7 ms / 96 呼び出し = 310 us/呼び出し
// (gpu 21.7 ms = 226 us/呼び出し、exposed 8.1 ms)。鎖は 1 呼び出し 8 発行で、
// 段間の完了待ちと起動が壁の 1/3 を占める。
//
// 鎖のどの段も**トークンごとに独立** (norm は行ごと、down / lo / up / mixed /
// inject は行ごとの内積)。段の境目だけカーネル境界で待つ 2 起動にする:
//
//   dno_mix_fuse_down: norm + down + lo (+ inject)   grid = (nt, PA)
//   dno_mix_fuse_up  : up + mixed                    grid = (PB, nt/TT)
//
// トークンの束ね方 (lab t3811a/b/c の実測から):
//   - 1 ブロック 1 トークンだと SM を nt 枚しか使えず、重み 7 MB/トークンの読みが
//     レイテンシ律速になる (t3811a: 1.33 ms/呼び出し = 鎖の 6 倍遅い)。
//   - 行を PA=8 に割ると 152 ブロックで 1 SM あたり 435 KB まで下がる (t3811c:
//     2 起動で 247 us/呼び出し、mix 段 29.5 -> 29.1 ms)。
//   - up は入力 (lo) が lr=320 と小さいので、**16 トークンぶんを共有メモリに
//     載せて重みを 1 回で使い回せる** (20 KiB)。重みの読みが 1/16 になる。
//     down の入力 (xn = hc*e) は 1 トークンで 40 KiB あり、同じ手が使えない。
//   - inject も xn が要るので down 側のブロック (PA の 0 番) が s_x から撃つ。
//
// 数値: 丸め順が鎖と変わる (決定論的)。
//   - norm は `dno_pf_rmsgroup_p` (既定 on の `DENNO_PF_MIX_NORMP`) と同一の
//     縮約木・同一の書き出し式なので **xn はビット一致**。
//   - down / up の内積は 4 本のアキュムレータ (b, b+1, b+2, b+3) に分けて足す。
//   - lo / mixed の sigmoid は `__expf` (既存の `dno_pf_mixed_fs` と同じ f32 近似)。
//
// PTX へのコンパイル (lab に PTX=mix_fuse を頼む):
//
//   nvcc -ptx -arch=compute_75 -O3 -fmad=false kernels_mix_fuse.cu -o kernels_mix_fuse.ptx
//
// 起動形 (cuda/mix.rs の pf_mix_fuse):
//   down: grid = (nt, PA) / block = (1024, 1, 1) / 動的 smem = hc*e*4 B (40.0 KiB)
//   up  : grid = (PB, ceil(nt/TT)) / block = (1024, 1, 1) /
//         動的 smem = (TT*lr + TT*hc*ceil(e/PB)) * 4 B (実形 30 KiB)
#include <cuda_fp16.h>

// 1 ブロックのスレッド数 (cuda/mix.rs の PF_MIX_FUSE_THREADS と一致させる)。
#define FUSE_THREADS 1024
// norm は既存カーネル (256 スレッド) と同じ縮約木にするため 256 本だけ使う。
#define FUSE_NORM_THREADS 256
// norm の 1 スレッドあたりの要素数上限 (kernels_pf_elem.cu の PFE_MAX_PER と同じ)。
#define FUSE_NORM_MAX_PER 16
// up の 1 ブロックが同時に持つトークン数 (cuda/mix.rs の PF_MIX_FUSE_TOK_TILE)。
#define FUSE_TOK_TILE 16
// 1 レーンが 1 行で持つ量子ブロック数の上限 (lr <= 32*16 = 512)。
#define FUSE_MAX_NB 16

// f16 -> f32。NaN / inf の特別扱い (kernels_mix_sk.cu の dno_sk_f16) は落とす:
// ここで読むのは重みのスケール (実モデルでは有限) だけで、分岐を残すと
// コンパイラがロードをまとめられず、L2 レイテンシがそのまま積み上がる
// (lab t3811b: 435 KB/ブロックが 125 us = 3.5 GB/s)。
__device__ __forceinline__ float dno_fuse_f16(const unsigned char* b)
{
    const unsigned int h = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
    return __half2float(__ushort_as_half((unsigned short)h));
}

// Q8_0 の 1 行 (k = nb*32) と xs (k 要素) の内積。1 レーン = 1 要素。
//
// 4 本のアキュムレータで 4 ブロックを同時に走らせる: 1 ブロックずつ直列に
// 撃つと L2 のレイテンシ (約 250 cycle) がそのまま積み上がる (lab t3811a で
// 1.33 ms/呼び出し)。4 ブロックぶんのロード (スケール 4 + 量子 4 + 共有 4) を
// **先に全部出してから** 4 本の FMA を撃つ (ロードが独立に並ぶ)。
// 和の順は b, b+1, b+2, b+3 の 4 本 → 最後に (a0+a1)+(a2+a3) (決定論)。
__device__ __forceinline__ float dno_fuse_dot_q8(
    const unsigned char* __restrict__ wr, const float* __restrict__ xs, int nb, int lane)
{
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int nb4 = nb & ~3;
    for (int b = 0; b < nb4; b += 4) {
        const unsigned char* p = wr + (size_t)b * 34u;
        const unsigned short h0 = *(const unsigned short*)(p);
        const unsigned short h1 = *(const unsigned short*)(p + 34);
        const unsigned short h2 = *(const unsigned short*)(p + 68);
        const unsigned short h3 = *(const unsigned short*)(p + 102);
        const int q0 = (int)(signed char)p[2 + lane];
        const int q1 = (int)(signed char)p[36 + lane];
        const int q2 = (int)(signed char)p[70 + lane];
        const int q3 = (int)(signed char)p[104 + lane];
        const float x0 = xs[((b + 0) << 5) + lane];
        const float x1 = xs[((b + 1) << 5) + lane];
        const float x2 = xs[((b + 2) << 5) + lane];
        const float x3 = xs[((b + 3) << 5) + lane];
        a0 = __fmaf_rn((float)q0 * __half2float(__ushort_as_half(h0)), x0, a0);
        a1 = __fmaf_rn((float)q1 * __half2float(__ushort_as_half(h1)), x1, a1);
        a2 = __fmaf_rn((float)q2 * __half2float(__ushort_as_half(h2)), x2, a2);
        a3 = __fmaf_rn((float)q3 * __half2float(__ushort_as_half(h3)), x3, a3);
    }
    for (int b = nb4; b < nb; ++b) {
        const unsigned char* p = wr + (size_t)b * 34u;
        a0 = __fmaf_rn((float)(int)(signed char)p[2 + lane] * dno_fuse_f16(p),
                       xs[(b << 5) + lane], a0);
    }
    float acc = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
    }
    return acc;
}

// ---------------------------------------------------------------------------
// 第 1 段: grouped RMS norm + down (Q8_0) + lo (silu) + inject
// ---------------------------------------------------------------------------
// 引数 (14 本): res [nt][hc*e] / gamma [hc][e] / wd [lr][rbd] Q8_0 /
//               wi (inject の重み) / xn [nt][hc*e] (p == 0 のブロックだけ書く) /
//               lo [nt][lr] / part [PA][nt][hc] (inject の部分和) /
//               nt, hc, e, lr, rbd, wi_bf16, eps
//
// `wi` は wi_bf16 = 0 なら f32、1 なら BF16 (鎖が `DENNO_PF_INJ_F32_BF16` で
// f32 を BF16 に丸めたものと同じバイト列)。BF16 は上位 16 bit の複製で戻す。
extern "C" __global__ void dno_mix_fuse_down(
    const float* __restrict__ res,
    const float* __restrict__ gamma,
    const unsigned char* __restrict__ wd,
    const float* __restrict__ wi,
    float* __restrict__ xn,
    float* __restrict__ lo,
    float* __restrict__ part,
    int nt, int hc, int e, int lr, int rbd, int wi_bf16, float eps)
{
    extern __shared__ float smem[];
    const int t = blockIdx.x;
    const int p = blockIdx.y;
    if (t >= nt) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = FUSE_THREADS >> 5;
    const int kx = hc * e;
    float* s_x = smem;  // [kx]
    const float inv_hc = 1.0f / (float)hc;
    const float* res_t = res + (size_t)t * (size_t)kx;
    float* xn_t = xn + (size_t)t * (size_t)kx;
    float* lo_t = lo + (size_t)t * (size_t)lr;

    // --- 1. grouped RMS norm (dno_pf_rmsgroup_p と同じ順) ---
    {
        __shared__ float s_part[FUSE_NORM_THREADS >> 5];
        __shared__ float s_inv;
        const int nper = (e + FUSE_NORM_THREADS - 1) / FUSE_NORM_THREADS;
        for (int s = 0; s < hc; ++s) {
            float v[FUSE_NORM_MAX_PER];
            float ss = 0.0f;
            if (tid < FUSE_NORM_THREADS) {
                const float* src = res_t + (size_t)s * (size_t)e;
#pragma unroll
                for (int k = 0; k < FUSE_NORM_MAX_PER; ++k) {
                    const int i = tid + k * FUSE_NORM_THREADS;
                    v[k] = 0.0f;
                    if (k < nper && i < e) {
                        const float x0 = src[i];
                        v[k] = x0;
                        ss = __fadd_rn(ss, __fmul_rn(x0, x0));
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ss = __fadd_rn(ss, __shfl_down_sync(0xffffffffu, ss, off));
                }
                if ((tid & 31) == 0) s_part[tid >> 5] = ss;
            }
            __syncthreads();
            if (tid == 0) {
                float tt = s_part[0];
                for (int w = 1; w < (FUSE_NORM_THREADS >> 5); ++w) tt = __fadd_rn(tt, s_part[w]);
                tt = __fdiv_rn(tt, (float)e);
                s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(tt, eps)));
            }
            __syncthreads();
            if (tid < FUSE_NORM_THREADS) {
                const float inv = s_inv;
                const float* g = gamma + (size_t)s * (size_t)e;
#pragma unroll
                for (int k = 0; k < FUSE_NORM_MAX_PER; ++k) {
                    const int i = tid + k * FUSE_NORM_THREADS;
                    if (k < nper && i < e) {
                        const float o = __fmul_rn(__fmul_rn(v[k], inv), g[i]);
                        s_x[s * e + i] = o;
                        if (p == 0) xn_t[s * e + i] = o;
                    }
                }
            }
            __syncthreads();
        }
    }

    // --- 2. down (Q8_0) の担当行 + 3. lo (silu) ---
    // 行は p 番目のスライス (ceil(lr/PA) 行ずつ)。1 ワープ = 1 行。
    const int nb = kx >> 5;
    const int per = (lr + gridDim.y - 1) / gridDim.y;
    const int r0 = p * per;
    const int r1 = min(lr, r0 + per);
    for (int r = r0 + warp; r < r1; r += nwarp) {
        const float acc = dno_fuse_dot_q8(wd + (size_t)r * (size_t)rbd, s_x, nb, lane);
        if (lane == 0) {
            const float v0 = __fmul_rn(acc, inv_hc);
            lo_t[r] = __fmul_rn(v0, __fdividef(1.0f, __fadd_rn(1.0f, __expf(-v0))));
        }
    }

    // --- 6. inject の部分和: inj[s] = (sum_k wi[s][k] * xn[k]) * (1/hc) ---
    // 1 ブロックで全部やると wi (1 トークン 160 KiB) の読みが p==0 の臨界路に
    // 乗る (lab t3811f: down が 135 us)。k を PA に割って部分和を書き、
    // 縮約は up 段の p==0 ブロックが p 昇順で足す (決定論)。
    if (warp < hc) {
        const int ks = kx / gridDim.y;
        const int k0 = p * ks;
        const int k1 = (p + 1 == gridDim.y) ? kx : k0 + ks;
        const unsigned char* wb =
            (const unsigned char*)wi + (size_t)warp * (size_t)kx * (size_t)(wi_bf16 ? 2 : 4);
        const float* wr = wi + (size_t)warp * (size_t)kx;
        float acc = 0.0f;
        if (wi_bf16) {
            const unsigned short* wh = (const unsigned short*)wb;
            for (int k = k0 + lane; k < k1; k += 32) {
                const float wv = __uint_as_float((unsigned int)wh[k] << 16);
                acc = __fmaf_rn(wv, s_x[k], acc);
            }
        } else {
            for (int k = k0 + lane; k < k1; k += 32) acc = __fmaf_rn(wr[k], s_x[k], acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
        }
        if (lane == 0) part[(size_t)(p * nt + t) * (size_t)hc + warp] = acc;
    }
}

// ---------------------------------------------------------------------------
// 第 2 段: up (Q8_0) + mixed
// ---------------------------------------------------------------------------
// 引数 (13 本): wu [hc*e][rbu] Q8_0 / xn [nt][hc*e] / lo [nt][lr] /
//               gate [nt][hc*e] / mixed [nt][e] / part [PA][nt][hc] / inj [nt][hc] /
//               nt, hc, e, lr, rbu, tok_tile, npart (down 段の PA)
//
// 1 ブロック = d のスライス (ceil(e/PB) 個) × トークン TT 個。
// 重み (1 行 340 B) を 1 回読んで **TT トークンぶん使い回す**。入力 lo は
// TT*lr 個 (実形 16x320 = 20 KiB) なので共有メモリに載る。
extern "C" __global__ void dno_mix_fuse_up(
    const unsigned char* __restrict__ wu,
    const float* __restrict__ xn,
    const float* __restrict__ lo,
    float* __restrict__ gate,
    float* __restrict__ mixed,
    const float* __restrict__ part,
    float* __restrict__ inj,
    int nt, int hc, int e, int lr, int rbu, int tok_tile, int npart)
{
    extern __shared__ float smem[];
    const int p = blockIdx.x;
    const int t0 = blockIdx.y * tok_tile;
    const int tn = min(tok_tile, nt - t0);
    if (tn <= 0) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = FUSE_THREADS >> 5;
    const int kx = hc * e;
    const float inv_hc = 1.0f / (float)hc;
    const int per = (e + gridDim.x - 1) / gridDim.x;  // このブロックの d 数
    const int d0 = p * per;
    const int nd = min(e, d0 + per) - d0;
    if (nd <= 0) return;
    float* s_lo = smem;                 // [tok_tile][lr]
    float* s_gate = smem + tok_tile * lr;  // [tok_tile][hc][per]

    // lo を共有メモリへ (トークンごとに lr 個)。
    for (int i = tid; i < tn * lr; i += FUSE_THREADS) {
        const int tl = i / lr;
        const int k = i - tl * lr;
        s_lo[i] = lo[(size_t)(t0 + tl) * (size_t)lr + k];
    }
    __syncthreads();

    // --- 4. up: gate[s*e + d] = sum_k wu[s*e+d][k] * lo[k] ---
    // 1 ワープ = 1 行。行の重みをレジスタに置いてからトークンを回す。
    const int nbu = lr >> 5;
    for (int s = 0; s < hc; ++s) {
        for (int j = warp; j < nd; j += nwarp) {
            const int r = s * e + d0 + j;
            const unsigned char* wr = wu + (size_t)r * (size_t)rbu;
            float wv[FUSE_MAX_NB];
#pragma unroll
            for (int b = 0; b < FUSE_MAX_NB; ++b) {
                if (b < nbu) {
                    const unsigned char* q = wr + (size_t)b * 34u;
                    wv[b] = (float)(int)(signed char)q[2 + lane] * dno_fuse_f16(q);
                } else {
                    wv[b] = 0.0f;
                }
            }
            for (int tl = 0; tl < tn; ++tl) {
                const float* xl = s_lo + tl * lr;
                // 添字をコンパイル時に固定する (実行時の添字で wv[] を引くと
                // レジスタに置けずローカルメモリへ落ちる。lab t3811f で 77 us)。
                float acc = 0.0f;
#pragma unroll
                for (int b = 0; b < FUSE_MAX_NB; ++b) {
                    if (b < nbu) acc = __fmaf_rn(wv[b], xl[(b << 5) + lane], acc);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
                }
                if (lane == 0) {
                    s_gate[(tl * hc + s) * per + j] = acc;
                    gate[(size_t)(t0 + tl) * (size_t)kx + (size_t)r] = acc;
                }
            }
        }
    }
    __syncthreads();

    // --- 6. inject の縮約: down 段が書いた部分和 (p 昇順) を足して 1/hc を掛ける ---
    // p == 0 のブロックがこのトークン束のぶんだけ行う (PA*hc*tn 個の読み)。
    if (p == 0 && tid < tn * hc) {
        const int tl = tid / hc;
        const int s = tid - tl * hc;
        const int t = t0 + tl;
        float acc = 0.0f;
        for (int q = 0; q < npart; ++q) {
            acc = __fadd_rn(acc, part[(size_t)(q * nt + t) * (size_t)hc + s]);
        }
        inj[(size_t)t * (size_t)hc + s] = __fmul_rn(acc, inv_hc);
    }

    // --- 5. mixed: out[d] = (sum_s xn[s][d] * sigmoid(gate[s][d])) * (1/hc) ---
    for (int i = tid; i < tn * nd; i += FUSE_THREADS) {
        const int tl = i / nd;
        const int j = i - tl * nd;
        const int d = d0 + j;
        const float* xt = xn + (size_t)(t0 + tl) * (size_t)kx;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float g = s_gate[(tl * hc + s) * per + j];
            const float sig = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g)));
            const float xv = xt[(size_t)s * (size_t)e + (size_t)d];
            acc = (s == 0) ? __fmul_rn(xv, sig) : __fadd_rn(acc, __fmul_rn(xv, sig));
        }
        mixed[(size_t)(t0 + tl) * (size_t)e + (size_t)d] = __fmul_rn(acc, inv_hc);
    }
}
