// task 3811/3836: turn2 prefill の hc mix (norm -> down -> lo -> up -> mixed -> inject)
// を **3 起動**に畳むカーネル。小さい nt 専用。
//
// なぜ: lab t3786b の `[q4ledger-pf]` は mix 段 29.7 ms / 96 呼び出し = 310 us/呼び出し
// (gpu 21.7 ms = 226 us/呼び出し、exposed 8.1 ms)。鎖は 1 呼び出し 8 発行で、
// 段間の完了待ちと起動が壁の 1/3 を占める。
//
// 鎖のどの段も**トークンごとに独立** (norm は行ごと、down / lo / up / mixed /
// inject は行ごとの内積)。段の境目だけカーネル境界で待つ 3 起動にする:
//
//   dno_mix_fuse_norm: grouped RMS norm (dno_pf_rmsgroup_p と同一)  grid = (nt*hc)
//   dno_mix_fuse_down: down + lo (+ inject)   grid = (行スライス, ceil(nt/tt))
//   dno_mix_fuse_up  : up + mixed             grid = (PB, nt/TT)
//
// トークンの束ね方 (lab t3811a/b/c の実測から):
//   - 1 ブロック 1 トークンだと SM を nt 枚しか使えず、重み 7 MB/トークンの読みが
//     レイテンシ律速になる (t3811a: 1.33 ms/呼び出し = 鎖の 6 倍遅い)。
//   - down は 1 トークンあたり 8 ブロックに割ると 152 ブロックで 1 SM あたり
//     435 KB まで下がる (t3811c)。ただし重みは**トークンごとに読み直す**。
//   - task 3836: down も **1 ブロックが tt トークンをまとめて持ち**、xn を k タイル
//     (`ktile` 要素) に切って共有メモリへ載せる。重みは 1 ブロック 1 回の読みで
//     tt トークンぶん使い回せる。norm を down のブロックに持たせると行スライス数
//     (46 本) だけ二乗和をやり直すことになり、1 呼び出し 195 us まで悪化した
//     (lab t3836a)。norm は独立の 1 起動に戻し、down は xn を読むだけにする。
//   - up は入力 (lo) が lr=320 と小さいので 16 トークンを共有メモリに載せる。
//
// 数値: 丸め順が鎖と変わる (決定論的)。
//   - norm は `dno_pf_rmsgroup_p` (既定 on の `DENNO_PF_MIX_NORMP`) の**写し**なので
//     xn はビット一致。
//   - down / up の内積はブロック昇順の 1 本のアキュムレータ (k タイルをまたぐと
//     タイル和を順に足す)。
//   - lo / mixed の sigmoid は `__expf` (既存の `dno_pf_mixed_fs` と同じ f32 近似)。
//
// PTX へのコンパイル (lab に PTX=mix_fuse を頼む):
//
//   nvcc -ptx -arch=compute_75 -O3 -fmad=false kernels_mix_fuse.cu -o kernels_mix_fuse.ptx
//
// 起動形 (cuda/mix.rs の pf_mix_fuse):
//   norm: grid = (nt*hc, 1, 1) / block = (256, 1, 1) / smem 0
//   down: grid = (pa, ceil(nt/down_tt)) / block = (512, 1, 1) /
//         動的 smem = down_tt * ktile * 4 B (tt=8, ktile=512 で 16 KiB)
//   up  : grid = (PB, ceil(nt/TT)) / block = (1024, 1, 1) /
//         動的 smem = (TT*lr + TT*hc*ceil(e/PB)) * 4 B (実形 30 KiB)
#include <cuda_fp16.h>

// up 段の 1 ブロックのスレッド数 (cuda/mix.rs の PF_MIX_FUSE_THREADS と一致)。
#define FUSE_THREADS 1024
// down 段の 1 ブロックのスレッド数 (cuda/mix.rs の PF_MIX_FUSE_DOWN_THREADS)。
// dacc / iacc / wv で 16 本ずつレジスタ配列を持つので 1024 では 64 reg/thread を
// 超えて起動できなくなる (推定)。512 なら余裕がある。
#define FUSE_DOWN_THREADS 512
// down 段が 1 ブロックで同時に持つトークン数の上限 (cuda/mix.rs の
// PF_MIX_FUSE_TOK_MAX)。
#define FUSE_TOK_MAX 16
// norm のスレッド数 (kernels_pf_elem.cu の PFE_THREADS と同じ。縮約木を揃える)。
#define FUSE_NORM_THREADS 256
// norm の 1 スレッドあたりの要素数上限 (PFE_MAX_PER と同じ)。
#define FUSE_NORM_MAX_PER 16
// up の 1 ブロックが同時に持つトークン数 (cuda/mix.rs の PF_MIX_FUSE_TOK_TILE)。
#define FUSE_TOK_TILE 16
// 1 レーンが 1 行で持つ量子ブロック数の上限 (lr <= 32*16 = 512 / ktile <= 512)。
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

// warp 内の和 (dno_pf_rmsgroup_p と同じ木)。
__device__ __forceinline__ float dno_fuse_wsum(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

// ---------------------------------------------------------------------------
// 第 0 段: grouped RMS norm (kernels_pf_elem.cu の dno_pf_rmsgroup_p の写し)
// ---------------------------------------------------------------------------
// 引数 (7 本): x [rows][e] / gamma [hc][e] / out [rows][e] / rows, e, hc, eps
// 1 ブロック = 1 行 (t*hc + s)。二乗和は「各スレッドが自分の列を添字昇順 →
// warp 木 → warp の 8 本を番号順」で、値も書き出し式も dno_pf_rmsgroup_p と
// 完全に同じ (xn がビット一致する)。中身を変えるときは向こうも直すこと。
extern "C" __global__ void dno_mix_fuse_norm(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    int rows, int e, int hc, float eps)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int nt = (int)blockDim.x;
    const int tid = (int)threadIdx.x;
    const float* src = x + (size_t)row * (size_t)e;
    float* dst = out + (size_t)row * (size_t)e;
    const float* g = gamma + (size_t)(row % hc) * (size_t)e;

    const int nper = (e + nt - 1) / nt;
    float v[FUSE_NORM_MAX_PER];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < FUSE_NORM_MAX_PER; ++k) {
        const int i = tid + k * nt;
        v[k] = 0.0f;
        if (k < nper && i < e) {
            const float x0 = src[i];
            v[k] = x0;
            ss = __fadd_rn(ss, __fmul_rn(x0, x0));
        }
    }
    ss = dno_fuse_wsum(ss);
    __shared__ float s_part[32];
    const int nwarp = (nt + 31) >> 5;
    if ((tid & 31) == 0) s_part[tid >> 5] = ss;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float t = s_part[0];
        for (int w = 1; w < nwarp; ++w) t = __fadd_rn(t, s_part[w]);
        t = __fdiv_rn(t, (float)e);
        s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(t, eps)));
    }
    __syncthreads();
    const float inv = s_inv;
#pragma unroll
    for (int k = 0; k < FUSE_NORM_MAX_PER; ++k) {
        const int i = tid + k * nt;
        if (k < nper && i < e) {
            dst[i] = __fmul_rn(__fmul_rn(v[k], inv), g[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 第 1 段: down (Q8_0) + lo (silu) + inject
// ---------------------------------------------------------------------------
// 引数 (14 本): xn [nt][hc*e] / wd [lr][rbd] Q8_0 / wi (inject の重み) /
//               lo [nt][lr] / part [npart][nt][hc] (inject の部分和) /
//               nt, hc, e, lr, rbd, wi_bf16, tt, ktile, npart
//
// `wi` は wi_bf16 = 0 なら f32、1 なら BF16 (鎖が `DENNO_PF_INJ_F32_BF16` で
// f32 を BF16 に丸めたものと同じバイト列)。BF16 は上位 16 bit の複製で戻す。
//
// 1 ブロック = 行スライス (per = ceil(lr/pa) 行、per <= FUSE_DOWN_THREADS/32) ×
// tt トークン。k は ktile 要素ずつ共有メモリに載せ、重み (1 行 1 ブロック
// 34 B) を tt トークンで使い回す。
extern "C" __global__ void dno_mix_fuse_down(
    const float* __restrict__ xn,
    const unsigned char* __restrict__ wd,
    const float* __restrict__ wi,
    float* __restrict__ lo,
    float* __restrict__ part,
    int nt, int hc, int e, int lr, int rbd, int wi_bf16,
    int tt, int ktile, int npart)
{
    extern __shared__ float smem[];
    const int p = blockIdx.x;
    const int t0 = blockIdx.y * tt;
    const int tn = min(tt, nt - t0);
    if (tn <= 0) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kx = hc * e;
    const float inv_hc = 1.0f / (float)hc;
    const int per = (lr + gridDim.x - 1) / gridDim.x;
    const int r0 = p * per;
    const int r1 = min(lr, r0 + per);
    const int nrow = r1 - r0;
    float* s_x = smem;  // [tt][ktile]

    float dacc[FUSE_TOK_MAX];
    float iacc[FUSE_TOK_MAX];
#pragma unroll
    for (int tl = 0; tl < FUSE_TOK_MAX; ++tl) {
        dacc[tl] = 0.0f;
        iacc[tl] = 0.0f;
    }
    // inject は k を npart に割る (鎖と同じ部分和を p 昇順で足せる形)。
    const int isk = (npart > 0) ? (kx / npart) : 0;
    const int ik0 = (p < npart) ? p * isk : 0;
    const int ik1 = (p < npart) ? ((p + 1 == npart) ? kx : ik0 + isk) : 0;
    const bool inj_on = (p < npart) && (warp < hc);

    for (int b0 = 0; b0 < kx; b0 += ktile) {
        const int kn = min(ktile, kx - b0);
        // xn の k タイルを共有メモリへ (tt トークンぶん)。
        for (int i = tid; i < tn * kn; i += FUSE_DOWN_THREADS) {
            const int tl = i / kn;
            const int kk = b0 + (i - tl * kn);
            s_x[i] = xn[(size_t)(t0 + tl) * (size_t)kx + (size_t)kk];
        }
        __syncthreads();
        if (warp < nrow) {
            const int r = r0 + warp;
            const unsigned char* wr = wd + (size_t)r * (size_t)rbd;
            const int nb0 = b0 >> 5;
            const int nbt = kn >> 5;
            float wv[FUSE_MAX_NB];
#pragma unroll
            for (int b = 0; b < FUSE_MAX_NB; ++b) {
                if (b < nbt) {
                    const unsigned char* q = wr + (size_t)(nb0 + b) * 34u;
                    wv[b] = (float)(int)(signed char)q[2 + lane] * dno_fuse_f16(q);
                } else {
                    wv[b] = 0.0f;
                }
            }
#pragma unroll
            for (int tl = 0; tl < FUSE_TOK_MAX; ++tl) {
                if (tl < tn) {
                    const float* xt = s_x + tl * kn;
                    float acc = 0.0f;
#pragma unroll
                    for (int b = 0; b < FUSE_MAX_NB; ++b) {
                        if (b < nbt) acc = __fmaf_rn(wv[b], xt[(b << 5) + lane], acc);
                    }
                    acc = dno_fuse_wsum(acc);
                    if (lane == 0) dacc[tl] = __fadd_rn(dacc[tl], acc);
                }
            }
        }
        if (inj_on) {
            const int a = max(b0, ik0);
            const int bnd = min(b0 + kn, ik1);
            if (a < bnd) {
                const unsigned char* wb = (const unsigned char*)wi
                    + (size_t)warp * (size_t)kx * (size_t)(wi_bf16 ? 2 : 4);
                const float* wf = wi + (size_t)warp * (size_t)kx;
#pragma unroll
                for (int tl = 0; tl < FUSE_TOK_MAX; ++tl) {
                    if (tl < tn) {
                        const float* xt = s_x + tl * kn;
                        float acc = 0.0f;
                        if (wi_bf16) {
                            const unsigned short* wh = (const unsigned short*)wb;
                            for (int k = a + lane; k < bnd; k += 32) {
                                const float wv2 = __uint_as_float((unsigned int)wh[k] << 16);
                                acc = __fmaf_rn(wv2, xt[k - b0], acc);
                            }
                        } else {
                            for (int k = a + lane; k < bnd; k += 32) {
                                acc = __fmaf_rn(wf[k], xt[k - b0], acc);
                            }
                        }
                        acc = dno_fuse_wsum(acc);
                        if (lane == 0) iacc[tl] = __fadd_rn(iacc[tl], acc);
                    }
                }
            }
        }
        __syncthreads();
    }

    // --- lo (silu) と inject の部分和を書き出す ---
    if (lane == 0) {
        if (warp < nrow) {
            const int r = r0 + warp;
#pragma unroll
            for (int tl = 0; tl < FUSE_TOK_MAX; ++tl) {
                if (tl < tn) {
                    const float v0 = __fmul_rn(dacc[tl], inv_hc);
                    lo[(size_t)(t0 + tl) * (size_t)lr + (size_t)r] =
                        __fmul_rn(v0, __fdividef(1.0f, __fadd_rn(1.0f, __expf(-v0))));
                }
            }
        }
        if (inj_on) {
#pragma unroll
            for (int tl = 0; tl < FUSE_TOK_MAX; ++tl) {
                if (tl < tn) {
                    part[(size_t)(p * nt + t0 + tl) * (size_t)hc + (size_t)warp] = iacc[tl];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 第 2 段: up (Q8_0) + mixed
// ---------------------------------------------------------------------------
// 引数 (13 本): wu [hc*e][rbu] Q8_0 / xn [nt][hc*e] / lo [nt][lr] /
//               gate [nt][hc*e] / mixed [nt][e] / part [npart][nt][hc] / inj [nt][hc] /
//               nt, hc, e, lr, rbu, tok_tile, npart (down 段の inject の分割数)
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
    // p == 0 のブロックがこのトークン束のぶんだけ行う (npart*hc*tn 個の読み)。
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
