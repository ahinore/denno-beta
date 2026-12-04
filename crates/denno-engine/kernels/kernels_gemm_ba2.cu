// task 4211: prefill の F32 射影 (beta/alpha と router の logits) を回す
// `dno_gemm_f32_ba` の後継。行タイルを 128 に広げて**入力 x の読み直しを
// 減らし**、k を float4 で読み、次のタイルをレジスタへ先読みする。
//
// PTX へのコンパイル (build_ptx.sh の `gemm_ba2`):
//
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_gemm_ba2.cu \
//        -o kernels_gemm_ba2.ptx
//
// なぜ作り直すか (lab t4211a の ncu と t4211c/t4211e の nsys):
//   - 旧 `dno_gemm_f32_ba` は 48 行 x 64 トークン x 256 スレッド。n = 48 では
//     grid.y = 1 で 1 ブロック、短いプロンプト (nt = 19..33) では 1 SM しか
//     使わず 1 呼び 160 us (ncu: grid (1,11,1)、SM 4.6 % / DRAM 2.0 %)。
//   - 大きい nt (1,024 トークン、n = 512) の呼びは 1.48 ms で、**DRAM 律速**。
//     48 行タイルだと x を n/48 = 11 回読み直す (10.5 MB x 11 = 116 MB/呼び)。
//     実測 1.48 ms で 2.3 GB を動かしており、実効 1.55 TB/s (このホストの
//     DRAM は 1.685 TB/s) と一致する。
//
// このカーネル:
//   - 1 ブロック = 128 行 x 32 トークン、512 スレッド。
//     スレッド = 4 行 x 2 トークン = 8 アキュムレータ。
//     x の読み直しは n/128 回 (512 行なら 4 回) で済む。
//     重みは nt/32 回読むが 5.2 MB で L2 (96 MB) に載る。
//   - k は 32 要素のタイル。1 回の k 刻みで共有メモリ 10 本の 16 B 読みに
//     対して 64 FMA (旧: 7 本 / 12 FMA)。
//   - 次のタイルは**先にレジスタへ読む** (2 重バッファ)。t4211b の単純な版は
//     タイルごとに global 読み -> 共有メモリ書き -> バリアで止まり、1 呼び
//     75-100 us の大半がこの待ちだった。
//   - 共有メモリは [行][k] の行優先、ストライド 36 float (= 9 x 16 B、9 は奇数)
//     で 16 B 読みのバンク衝突を 2-way 以下にする。トークンは tx + j*16 の
//     飛び置き。n を超える行のスレッドは計算を飛ばす (短い n で損をしない)。
//   - 数値は**旧カーネルとビット一致**: 出力 1 要素 1 アキュムレータに
//     k 昇順の `__fmaf_rn` を積む (float4 の x, y, z, w の順 = k 昇順)。
//     ブロック / スレッドの割り当てが変わるだけで、積和の順序は変えない。
//
// 起動: grid = (ceil(nt/32), ceil(n/128), 1) / block = (512, 1, 1) / smem 46 KB。
#define BA2_ROWS 128           // 1 ブロックの行数
#define BA2_TOKS 32            // 1 ブロックのトークン数
#define BA2_KTILE 32           // k のタイル (float4 x 8)
#define BA2_STRIDE (BA2_KTILE + 4)  // 行のストライド (float)。36 = 9 x 16 B
#define BA2_THREADS 512
#define BA2_TX 16              // トークン群 (1 スレッド 2 トークン)
#define BA2_RPT 4              // 1 スレッドの行数 (128 = 32 群 x 4)
#define BA2_TPT 2              // 1 スレッドのトークン数 (32 = 16 群 x 2)
#define BA2_WVPT (BA2_ROWS * BA2_KTILE / 4 / BA2_THREADS)  // 2 個の float4
#define BA2_XVPT 1             // 1 個 (先頭 256 スレッドが分担)

// 次の重みタイルをレジスタへ読む。`vec4` は k が 4 の倍数のときだけ真。
__device__ __forceinline__ void ba2_fetch_w(float4 r[BA2_WVPT], const float* __restrict__ w,
                                            int row0, int n, int k, int k0, int tid, bool vec4)
{
    const int ldf4 = BA2_KTILE / 4;   // 1 行 = 8 個の float4
#pragma unroll
    for (int j = 0; j < BA2_WVPT; ++j) {
        const int id = tid + j * BA2_THREADS;
        const int rr = id / ldf4;
        const int kq = (id - rr * ldf4) * 4;
        const int gr = row0 + rr;
        const int gk = k0 + kq;
        if (gr >= n) {
            // n の外の行は共有メモリへ置かない (計算するスレッドも居ない)。
            r[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            continue;
        }
        if (vec4 && gk + 3 < k) {
            r[j] = *reinterpret_cast<const float4*>(&w[(size_t)gr * k + gk]);
        } else {
            float t[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int g = gk + q;
                t[q] = (g < k) ? w[(size_t)gr * k + g] : 0.0f;
            }
            r[j] = make_float4(t[0], t[1], t[2], t[3]);
        }
    }
}

// 次の入力タイルをレジスタへ読む (BA2_TOKS x KTILE = 256 個の float4 を
// 先頭 256 スレッドで分担する)。
__device__ __forceinline__ void ba2_fetch_x(float4 r[BA2_XVPT], const float* __restrict__ x,
                                            int tok0, int nt, int k, int k0, int tid, bool vec4)
{
    const int ldf4 = BA2_KTILE / 4;
    const int nf4 = BA2_TOKS * ldf4;   // 256
    if (tid >= nf4) {
        r[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const int rr = tid / ldf4;
    const int kq = (tid - rr * ldf4) * 4;
    const int gt = tok0 + rr;
    const int gk = k0 + kq;
    if (vec4 && gt < nt && gk + 3 < k) {
        r[0] = *reinterpret_cast<const float4*>(&x[(size_t)gt * k + gk]);
    } else {
        float t[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int g = gk + q;
            t[q] = (gt < nt && g < k) ? x[(size_t)gt * k + g] : 0.0f;
        }
        r[0] = make_float4(t[0], t[1], t[2], t[3]);
    }
}

// レジスタのタイルを共有メモリへ置く (行優先、ストライド BA2_STRIDE)。
__device__ __forceinline__ void ba2_store_w(float* s, const float4 r[BA2_WVPT], int tid,
                                            int row0, int n)
{
    const int ldf4 = BA2_KTILE / 4;
#pragma unroll
    for (int j = 0; j < BA2_WVPT; ++j) {
        const int id = tid + j * BA2_THREADS;
        const int rr = id / ldf4;
        if (row0 + rr >= n) {
            continue;
        }
        const int kq = (id - rr * ldf4) * 4;
        *reinterpret_cast<float4*>(&s[rr * BA2_STRIDE + kq]) = r[j];
    }
}

__device__ __forceinline__ void ba2_store_x(float* s, const float4 r[BA2_XVPT], int tid)
{
    const int ldf4 = BA2_KTILE / 4;
    const int nf4 = BA2_TOKS * ldf4;
    if (tid >= nf4) {
        return;
    }
    const int rr = tid / ldf4;
    const int kq = (tid - rr * ldf4) * 4;
    *reinterpret_cast<float4*>(&s[rr * BA2_STRIDE + kq]) = r[0];
}

extern "C" __global__ void __launch_bounds__(BA2_THREADS)
dno_gemm_f32_ba2(
    const float* __restrict__ w,   // [n, k] 行優先
    const float* __restrict__ x,   // [nt, k] 行優先
    float* __restrict__ y,         // [nt, n] 行優先
    int nt,
    int k,
    int n)
{
    __shared__ float ws[2][BA2_ROWS * BA2_STRIDE];
    __shared__ float xs[2][BA2_TOKS * BA2_STRIDE];

    const int tid = threadIdx.x;
    const int tx = tid & (BA2_TX - 1);   // トークン群 (2 トークン)
    const int ty = tid / BA2_TX;         // 行群 (4 行)
    const int row0 = blockIdx.y * BA2_ROWS;
    const int tok0 = blockIdx.x * BA2_TOKS;
    const int my_row0 = row0 + ty * BA2_RPT;
    // 担当 4 行がすべて n の外なら計算しない (短い n で損をしない)。
    const bool active = my_row0 < n;

    float acc[BA2_RPT][BA2_TPT];
#pragma unroll
    for (int i = 0; i < BA2_RPT; ++i) {
#pragma unroll
        for (int j = 0; j < BA2_TPT; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    // k が 4 の倍数でないときは float4 の経路を使わない (端はスカラー)。
    const bool vec4 = ((k & 3) == 0);

    float4 wr[BA2_WVPT];
    float4 xr[BA2_XVPT];
    ba2_fetch_w(wr, w, row0, n, k, 0, tid, vec4);
    ba2_fetch_x(xr, x, tok0, nt, k, 0, tid, vec4);
    ba2_store_w(ws[0], wr, tid, row0, n);
    ba2_store_x(xs[0], xr, tid);
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < k; k0 += BA2_KTILE) {
        // 次のタイルの global 読みを**計算の前に**発行する (2 重バッファ)。
        const int nk0 = k0 + BA2_KTILE;
        const bool has_next = nk0 < k;
        if (has_next) {
            ba2_fetch_w(wr, w, row0, n, k, nk0, tid, vec4);
            ba2_fetch_x(xr, x, tok0, nt, k, nk0, tid, vec4);
        }
        if (active) {
            const float* wb = ws[buf];
            const float* xb = xs[buf];
            // 8 アキュムレータ x 32 kk。重みは同じ ty のスレッドで共通
            // (broadcast)、入力は 16 レーンで別の行 (16 B 群が 2-way まで)。
#pragma unroll
            for (int kk = 0; kk < BA2_KTILE; kk += 4) {
                float4 wv[BA2_RPT];
                float4 xv[BA2_TPT];
#pragma unroll
                for (int i = 0; i < BA2_RPT; ++i) {
                    wv[i] = *reinterpret_cast<const float4*>(
                        &wb[(ty * BA2_RPT + i) * BA2_STRIDE + kk]);
                }
#pragma unroll
                for (int j = 0; j < BA2_TPT; ++j) {
                    xv[j] = *reinterpret_cast<const float4*>(
                        &xb[(tx + j * BA2_TX) * BA2_STRIDE + kk]);
                }
#pragma unroll
                for (int i = 0; i < BA2_RPT; ++i) {
#pragma unroll
                    for (int j = 0; j < BA2_TPT; ++j) {
                        acc[i][j] = __fmaf_rn(wv[i].x, xv[j].x, acc[i][j]);
                        acc[i][j] = __fmaf_rn(wv[i].y, xv[j].y, acc[i][j]);
                        acc[i][j] = __fmaf_rn(wv[i].z, xv[j].z, acc[i][j]);
                        acc[i][j] = __fmaf_rn(wv[i].w, xv[j].w, acc[i][j]);
                    }
                }
            }
        }
        // 全員が buf を読み終わるまで待ってから、もう一方のバッファへ置く。
        __syncthreads();
        if (has_next) {
            ba2_store_w(ws[buf ^ 1], wr, tid, row0, n);
            ba2_store_x(xs[buf ^ 1], xr, tid);
        }
        __syncthreads();
        buf ^= 1;
    }

    if (!active) {
        return;
    }
#pragma unroll
    for (int i = 0; i < BA2_RPT; ++i) {
        const int r = my_row0 + i;
        if (r >= n) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < BA2_TPT; ++j) {
            const int t = tok0 + tx + j * BA2_TX;
            if (t < nt) {
                y[(size_t)t * n + r] = acc[i][j];
            }
        }
    }
}
