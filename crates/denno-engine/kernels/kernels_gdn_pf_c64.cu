// task 657: prefill の GDN スキャンを **チャンク 64 の 3 パス** に割り、
// チャンク内の行列積を BF16 の mma (FP32 アキュムレート) で回す版。
//
// PTX へのコンパイル (build_ptx.sh の `gdn_pf_c64`):
//
//   nvcc -ptx -arch=compute_90 -O3 kernels_gdn_pf_c64.cu \
//        -o kernels_gdn_pf_c64.ptx
//
// なぜ別カーネルか (lab t407a / REPORT_P407 の内訳):
//   既定モデルの 14k cold は `[gdn-pf-kprof]` の scan が 708.1 ms / 14,018 tok、
//   GPU busy 4,144 ms の 17%。wy5 は 1 ブロック = (1 ヘッド, v 列 1/4) が
//   **チャンクを逐次に** 回すので、チャンク 8 トークンあたり 8 本のバリアと
//   32 スレッドだけの前進代入が律速で、実効 4 TFLOPS しか出ていない。
//
//   このカーネルはチャンクを **C = 64** に広げ、次の 3 パスに割る:
//     1. `dno_gdn_c64_pre`  (トークンタイル x ヘッド並列)
//        conv1d + SiLU、L2 正規化、減衰 eg と beta。q/k は k-head ごとに 1 回だけ
//        計算する (wy5 は v 列 4 ブロックが同じ conv を 4 回やっていた)。
//        出力はチャンク優先の bf16: qn/kn [nk][nchunks][C][128]、vn [nv][...] と
//        lam/rlm/b (f32, [nv][n])。
//     2. `dno_gdn_c64_wy`   (チャンク並列。ここが mma)
//        K K^T / Q K^T を mma で出し、M = I + diag(b) A の前進代入で
//        (W', U) = M^-1 [diag(b) diag(lam) K, diag(b) V] を解く。16 行ブロックの
//        消去だけ mma、ブロック内の 16x16 はスレッド 1 本 = 1 列の直列。
//        G (下三角 + 対角) も bf16 で書く。
//     3. `dno_gdn_c64_scan` (ヘッド x v 列 1/4 並列、チャンクを逐次)
//        D = U - W' S0、o = lam (Q S0) + G D、S1 = lam_last S0 + K^T diag(rl) D。
//        状態は **FP32** のまま (mma の入力にだけ bf16 へ落とす)。
//
// 数値: 契約は「決定論」(docs/ARCHITECTURE 8.2)。丸めは wy5 と違う
//   (bf16 の mma + チャンク 64 の和の木)。ゲートはホスト側の
//   `DENNO_PF_GDN_C64` / `DENNO_PF_GDN_C32` (どちらも既定 off)。
//
// **未検証 (task 657 の lab t657c 時点)**: この版は GPU で text が壊れた
//   (c64/c32 とも BROKEN)。t657b で 1 つ (減衰の比の商 → 0/0) を直したが、
//   t657c も BROKEN のままで、その原因として **pass 3 が U を voff 抜きで
//   読んでいた** (v 列の 1/4 のブロックが全部 0..31 列を読む) を直した。
//   この修正はまだ lab で測っていない。既定 off のまま、lab で text を
//   確認するまで on にしないこと。
//
// 前提 (ホスト側 `gdn_pf_c64_ok` が同じ条件を検査する):
//   - head_k_dim == head_v_dim == C64_DK (128) / d_conv == 4 / dv == 128
//   - conv_dim == 2*nk*dk + nv*dv / n >= 1 / C は 32 か 64
//   形が違う / PTX が無いときは wy5 -> wy4 -> v3 へ fail closed。
//
// 値の行にコメントを付けないこと (kernel_invariants が `#define` の行末までを
// 値として読む)。
#define C64_MAXC 64
#define C64_DK 128
#define C64_DV 32
#define C64_VBLOCKS 4
#define C64_DCONV 4
#define C64_CS 3
#define C64_PRE_THREADS 128
#define C64_WY_THREADS 256
// task 5107: パス 2 の**ワイドブロック版** (`DENNO_PF_GDN_OPT5`)。1 ブロックの
// 動的 smem が 101,120 B なので 1 block/SM に固定され、ワープ数がそのまま
// 占有になる (ncu t5107b: 理論 16.7% / 実測 16.66%、grid 1440 = 8.47 waves、
// DRAM 10.7% / L2 9.1% = 完全にレイテンシ律速)。スレッドを 256 -> 512 に
// 増やして 16 ワープ/SM にし、遅延を隠す。値は 1 ビットも変えない
// (列 0..255 は tid < 256 の側だけが受け持つ)。
#define C64_WY5_THREADS 512
#define C64_SCAN_THREADS 256
// パス 2 の動的共有メモリ。ホストの c64_wy_smem_bytes と一致。
#define C64_WY_SMEM_C64 99072
// task 4441: sK / sQ の行 stride を +8 した版の動的共有メモリ
// (ホストの c64_wy_smem_bytes_opt4 と一致)。
#define C64_WY_SMEM_C64_OPT4 101120
// パス 3 の動的共有メモリ。ホストの c64_scan_smem_bytes と一致。
#define C64_SCAN_SMEM_C64 98816
// task 3541: パス 3 のパディング版の動的共有メモリ (ホストの
// c64_scan_smem_bytes_pad と一致)。先頭次元を bf16 +8 / f32 +4 広げた分。
#define C64_SCAN_SMEM_C64_PAD 99840
// task 3611: 2 block/SM 版 (ホストの c64_scan_smem_bytes_lite と一致)。
// K/Q/W/G を共有メモリへ写さず global から mma に読む (56 KB 減)。
#define C64_SCAN_SMEM_C64_LITE 42496

#include <mma.h>
#include <cuda_bf16.h>

// ---------------------------------------------------------------------------
// 小物
// ---------------------------------------------------------------------------
__device__ __forceinline__ float c64_silu(float x)
{
    return x / (1.0f + expf(-x));
}

// f32 -> bf16 (mma のオペランドと同じ丸め)。
__device__ __forceinline__ __nv_bfloat16 c64_bf(float x)
{
    return __float2bfloat16_rn(x);
}

// ---------------------------------------------------------------------------
// パス 1: conv + silu + L2 正規化 (+ 減衰 / beta)。トークンタイル並列。
//
// grid = (nk + nv, nchunks), block = 128 スレッド。
//   blockIdx.x <  nk : k-head の q と k (列 r = threadIdx.x)
//   blockIdx.x >= nk : v-head h = blockIdx.x - nk の v と eg/beta/lam/rlm
// 動的 smem = 2*C*128*4 + 4*C*4 (ホストの c64_pre_smem_bytes と一致)。
// ---------------------------------------------------------------------------
// __launch_bounds__ は付けない (kernel_invariants の kernel_spans が
// `__launch_bounds__` を名前として拾い、キャストの帰属が切れる)。
extern "C" __global__ void
dno_gdn_c64_pre(
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ conv_st_in,
    const float* __restrict__ wconv,
    const float* __restrict__ wa,
    const float* __restrict__ wdt,
    __nv_bfloat16* __restrict__ qn,
    __nv_bfloat16* __restrict__ kn,
    __nv_bfloat16* __restrict__ vn,
    float* __restrict__ lam_g,
    float* __restrict__ rlm_g,
    float* __restrict__ b_g,
    float* __restrict__ eg_g,
    float* __restrict__ conv_st_out,
    int n, int nk, int nv, int conv_dim, int chunk, int nchunks, float eps, float q_scale)
{
    extern __shared__ unsigned char smem[];
    const int C = chunk;
    float* sa = (float*)smem;              // [C][128] silu 出力 (q or k or v)
    float* sb = sa + C * C64_DK;           // [C][128] (k 用)
    float* ssc = sb + C * C64_DK;          // [C] q_inv / k_inv
    float* s_eg = ssc + C;                 // [C]
    float* s_b = s_eg + C;                 // [C]
    float* s_lam = s_b + C;                // [C]
    float* s_rlm = s_lam + C;              // [C]

    const int x = blockIdx.x;
    const int ci = blockIdx.y;
    const int t0 = ci * C;
    const int len = (n - t0 < C) ? (n - t0) : C;
    const int kd_total = nk * C64_DK;
    const int r = threadIdx.x;

    if (x < nk) {
        const int kh = x;
        const int chq = kh * C64_DK + r;
        const int chk = kd_total + kh * C64_DK + r;
        float wq[C64_DCONV], wk[C64_DCONV];
#pragma unroll
        for (int j = 0; j < C64_DCONV; ++j) {
            wq[j] = wconv[chq * C64_DCONV + j];
            wk[j] = wconv[chk * C64_DCONV + j];
        }
        // 窓 (直前 3 トークン)。時刻 < 0 は conv 初期状態 (cs = 3)。
        float wq0, wq1, wq2, wk0, wk1, wk2;
        {
            const int tq = t0 - 3;
            for (int j = 0; j < C64_CS; ++j) {
                const int tau = tq + j;
                const float vq = (tau >= 0) ? qkv[(long long)tau * conv_dim + chq]
                                            : conv_st_in[chq * C64_CS + (tau + 3)];
                const float vk = (tau >= 0) ? qkv[(long long)tau * conv_dim + chk]
                                            : conv_st_in[chk * C64_CS + (tau + 3)];
                if (j == 0) { wq0 = vq; wk0 = vk; }
                else if (j == 1) { wq1 = vq; wk1 = vk; }
                else { wq2 = vq; wk2 = vk; }
            }
        }
        for (int tt = 0; tt < C; ++tt) {
            if (tt < len) {
                const long long row = (long long)(t0 + tt) * conv_dim;
                const float xq = qkv[row + chq];
                const float xk = qkv[row + chk];
                const float aq = wq[0] * wq0 + wq[1] * wq1 + wq[2] * wq2 + wq[3] * xq;
                const float ak = wk[0] * wk0 + wk[1] * wk1 + wk[2] * wk2 + wk[3] * xk;
                wq0 = wq1; wq1 = wq2; wq2 = xq;
                wk0 = wk1; wk1 = wk2; wk2 = xk;
                sa[tt * C64_DK + r] = c64_silu(aq);
                sb[tt * C64_DK + r] = c64_silu(ak);
            } else {
                sa[tt * C64_DK + r] = 0.0f;
                sb[tt * C64_DK + r] = 0.0f;
            }
        }
        __syncthreads();
        // L2 正規化 (1 ワープ = 1 トークン、4 ワープで回す)。
        {
            const int warp = r >> 5;
            const int lane = r & 31;
            for (int tt = warp; tt < len; tt += C64_PRE_THREADS / 32) {
                float sq = 0.0f;
                float sk2 = 0.0f;
                for (int c = lane; c < C64_DK; c += 32) {
                    const float qv = sa[tt * C64_DK + c];
                    const float kv = sb[tt * C64_DK + c];
                    sq += qv * qv;
                    sk2 += kv * kv;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    sk2 += __shfl_xor_sync(0xffffffffu, sk2, off);
                }
                if (lane == 0) {
                    ssc[tt] = (1.0f / sqrtf(sq + eps)) * q_scale;
                    s_b[tt] = 1.0f / sqrtf(sk2 + eps);
                }
            }
        }
        __syncthreads();
        const long long base = ((long long)(kh * nchunks + ci) * C) * C64_DK;
        for (int tt = 0; tt < C; ++tt) {
            const long long o = base + (long long)tt * C64_DK + r;
            if (tt < len) {
                qn[o] = c64_bf(sa[tt * C64_DK + r] * ssc[tt]);
                kn[o] = c64_bf(sb[tt * C64_DK + r] * s_b[tt]);
            } else {
                qn[o] = c64_bf(0.0f);
                kn[o] = c64_bf(0.0f);
            }
        }
        // conv 窓の書き戻しは最終チャンクの 1 回だけ。
        if (t0 + len == n) {
            conv_st_out[chq * C64_CS + 0] = wq0;
            conv_st_out[chq * C64_CS + 1] = wq1;
            conv_st_out[chq * C64_CS + 2] = wq2;
            conv_st_out[chk * C64_CS + 0] = wk0;
            conv_st_out[chk * C64_CS + 1] = wk1;
            conv_st_out[chk * C64_CS + 2] = wk2;
        }
        return;
    }

    // ---- v ヘッド (h = x - nk) ----
    const int h = x - nk;
    const int chv = 2 * kd_total + h * C64_DK + r;
    {
        float wv[C64_DCONV];
#pragma unroll
        for (int j = 0; j < C64_DCONV; ++j) wv[j] = wconv[chv * C64_DCONV + j];
        float w0, w1, w2;
        for (int j = 0; j < C64_CS; ++j) {
            const int tau = t0 - 3 + j;
            const float v = (tau >= 0) ? qkv[(long long)tau * conv_dim + chv]
                                       : conv_st_in[chv * C64_CS + (tau + 3)];
            if (j == 0) w0 = v; else if (j == 1) w1 = v; else w2 = v;
        }
        for (int tt = 0; tt < C; ++tt) {
            if (tt < len) {
                const float xv = qkv[(long long)(t0 + tt) * conv_dim + chv];
                const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * xv;
                w0 = w1; w1 = w2; w2 = xv;
                sa[tt * C64_DK + r] = c64_silu(acc);
            } else {
                sa[tt * C64_DK + r] = 0.0f;
            }
        }
        // eg / beta (1 トークン = 1 スレッド。端数は eg=1 / b=0)。
        if (r < C) {
            if (r < len) {
                const long long row = (long long)(t0 + r) * nv + h;
                const float a = alpha[row] + wdt[h];
                const float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));
                s_eg[r] = expf(wa[h] * sp);
                s_b[r] = 1.0f / (1.0f + expf(-beta[row]));
            } else {
                s_eg[r] = 1.0f;
                s_b[r] = 0.0f;
            }
        }
        __syncthreads();
        if (r == 0) {
            float acc = 1.0f;
            for (int t = 0; t < C; ++t) {
                acc *= s_eg[t];
                s_lam[t] = acc;
            }
            acc = 1.0f;
            for (int t = C - 1; t >= 0; --t) {
                s_rlm[t] = acc;
                acc *= s_eg[t];
            }
        }
        __syncthreads();
        const long long vbase = ((long long)(h * nchunks + ci) * C) * C64_DK;
        for (int tt = 0; tt < C; ++tt) {
            const long long o = vbase + (long long)tt * C64_DK + r;
            vn[o] = (tt < len) ? c64_bf(sa[tt * C64_DK + r]) : c64_bf(0.0f);
        }
        if (r < C) {
            const long long o = (long long)h * n + t0 + r;
            lam_g[o] = s_lam[r];
            rlm_g[o] = s_rlm[r];
            b_g[o] = s_b[r];
            // pass2 は減衰の比 Rdec[i][j] = prod_{m=j+1..i} eg_m を **積で**作る
            // (lam_i/lam_j の商は C = 64 で 0/0 になる。eg = 0.1 なら
            //  lam[63] は f32 で 0 に落ちる)。そのために eg も要る。
            eg_g[o] = s_eg[r];
        }
        if (t0 + len == n) {
            conv_st_out[chv * C64_CS + 0] = w0;
            conv_st_out[chv * C64_CS + 1] = w1;
            conv_st_out[chv * C64_CS + 2] = w2;
        }
    }
}

// ---------------------------------------------------------------------------
// パス 2: チャンク内の WY 形式 (W', U) と G。チャンク並列。
//
// grid = (nv, nchunks), block = 256 スレッド (8 ワープ)。
// 共有メモリの並びはホストの `c64_wy_smem_bytes` と一致させること
// (`C64_WY_SMEM_C64` = 99,072 B)。
//
// task 4441: Rdec の行 stride を**テンプレート引数**にした。旧は `sRdec[i * C + j]`
// (C = 64 float = 256 B = 64 バンク分) で、1 ワープ 32 スレッドが同じ行に
// 落ちて **32-way のバンク衝突**になっていた (lab t4387b の ncu:
// `dno_gdn_c64_wy` の shared 余剰ウェーブフロント 33.2M / 58.2M = 57%)。
// `dno_gdn_c64_wy_opt4` は stride を 65 (= C + 1) にして行ごとにバンクを
// 1 本ずらす (バンク = (i + j) % 32 で 32 スレッドが全部別バンク)。
// **値は 1 ビットも変えない** (置き場所だけ)。sRdec は sXb の先頭を
// 使い回すので、65 * 64 * 4 = 16,640 B <= sXb の 32,768 B で
// 動的 smem は 99,072 B のまま (2 block/SM にはならない。下の注記)。
// ---------------------------------------------------------------------------
#define C64_WY_RDEC_STRIDE 64
#define C64_WY_RDEC_STRIDE_OPT4 65
// task 4441: mma のオペランド (sK / sQ) の行 stride。旧は C64_DK = 128 bf16 =
// 256 B = 64 バンク分で、16 行のタイルを読む mma の load_matrix_sync が
// 行ごとに同じバンクへ落ちる (scan の sST / sDT と同じ形。task 3541 が
// lite 版で +8 して 32-way -> 4-way にしたのと同じ手)。
#define C64_WY_LDK_OPT4 136

template <int RDEC_STRIDE, int LDK, int THREADS>
__device__ __forceinline__ void c64_wy_body(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ vn,
    const float* __restrict__ lam_g,
    const float* __restrict__ b_g,
    const float* __restrict__ eg_g,
    __nv_bfloat16* __restrict__ wout,
    __nv_bfloat16* __restrict__ uout,
    __nv_bfloat16* __restrict__ gout,
    int n, int nk, int nv, int chunk, int nchunks,
    unsigned char* smem)
{
    using namespace nvcuda;
    const int C = chunk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    // 置き場は C = C64_MAXC の寸法で固定 (C = 32 でも同じ大きさを確保する。
    // 行の stride だけが C)。合計は LDK = 128 で 99,072 B、LDK = 136 で
    // 101,120 B (どちらも 1 ブロックの上限 101,376 B の内側)。
    //   sAd は最初 G の dot、次に A (係数込み) を持つ。sQ は G の後で sXf に
    //   使い回す (solve は Q を使わない)。
    __nv_bfloat16* sK = (__nv_bfloat16*)smem;                  // C64_MAXC*LDK
    __nv_bfloat16* sQ = sK + C64_MAXC * LDK;                   // C64_MAXC*LDK
    float* sAd = (float*)(sQ + C64_MAXC * LDK);                // C64_MAXC^2
    __nv_bfloat16* sAb = (__nv_bfloat16*)(sAd + C64_MAXC * C64_MAXC);
    __nv_bfloat16* sGb = sAb + C64_MAXC * C64_MAXC;
    __nv_bfloat16* sXb = sGb + C64_MAXC * C64_MAXC;            // C64_MAXC*256
    float* sXf = (float*)sQ;                                   // 16*256 (sQ を使い回す)
    // sRdec は C64_MAXC^2 の f32 で、solve が sXb を書き始める前だけ使う
    // (同じ領域を使い回す)。Rdec[i][j] = prod_{m=j+1..i} eg_m (j<i、対角は 1)。
    float* sRdec = (float*)sXb;
    float* sLam = (float*)(sXb + C64_MAXC * 256);              // C64_MAXC
    float* sB = sLam + C64_MAXC;
    float* sEg = sB + C64_MAXC;                                // C64_MAXC

    const int h = blockIdx.x;
    const int ci = blockIdx.y;
    const int kh = h % nk;
    const int t0 = ci * C;

    // ---- 読み込み ----
    {
        const long long qbase = ((long long)(kh * nchunks + ci) * C) * C64_DK;
        for (int e = tid; e < C * C64_DK; e += THREADS) {
            const int row = e / C64_DK;
            const int c = e - row * C64_DK;
            sK[row * LDK + c] = kn[qbase + e];
            sQ[row * LDK + c] = qn[qbase + e];
        }
        for (int e = tid; e < C; e += THREADS) {
            sLam[e] = lam_g[(long long)h * n + t0 + e];
            sB[e] = b_g[(long long)h * n + t0 + e];
            sEg[e] = eg_g[(long long)h * n + t0 + e];
        }
    }
    __syncthreads();
    // ---- 減衰の比 Rdec (1 スレッド = 1 行の積) ----
    if (tid < C) {
        float r = 1.0f;
        sRdec[tid * RDEC_STRIDE + tid] = 1.0f;
        for (int j = tid - 1; j >= 0; --j) {
            r *= sEg[j + 1];
            sRdec[tid * RDEC_STRIDE + j] = r;
        }
    }
    __syncthreads();

    // ---- G = Q K^T (mma)。dot は sAd に置き、係数を掛けて sGb へ ----
    {
        const int mt = C / 16;
        for (int tile = warp; tile < mt * mt; tile += THREADS / 32) {
            const int mi = tile / mt;
            const int ni = tile - mi * mt;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int kk = 0; kk < C64_DK / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                wmma::load_matrix_sync(af, sQ + (mi * 16) * LDK + kk * 16, LDK);
                wmma::load_matrix_sync(bf, sK + (ni * 16) * LDK + kk * 16, LDK);
                wmma::mma_sync(acc, af, bf, acc);
            }
            wmma::store_matrix_sync(sAd + (mi * 16) * C + ni * 16, acc, C, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int e = tid; e < C * C; e += THREADS) {
        const int i = e / C;
        const int j = e - i * C;
        sGb[e] = (j <= i) ? c64_bf(sAd[e] * sRdec[i * RDEC_STRIDE + j]) : c64_bf(0.0f);
    }
    __syncthreads();

    // ---- A = K K^T (mma)。dot を sAd に上書きし、係数を掛けて sAd / sAb へ ----
    {
        const int mt = C / 16;
        for (int tile = warp; tile < mt * mt; tile += THREADS / 32) {
            const int mi = tile / mt;
            const int ni = tile - mi * mt;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int kk = 0; kk < C64_DK / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                wmma::load_matrix_sync(af, sK + (mi * 16) * LDK + kk * 16, LDK);
                wmma::load_matrix_sync(bf, sK + (ni * 16) * LDK + kk * 16, LDK);
                wmma::mma_sync(acc, af, bf, acc);
            }
            wmma::store_matrix_sync(sAd + (mi * 16) * C + ni * 16, acc, C, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int e = tid; e < C * C; e += THREADS) {
        const int i = e / C;
        const int j = e - i * C;
        if (j < i) {
            const float a = sAd[e] * sRdec[i * RDEC_STRIDE + j] * sB[i];
            sAd[e] = a;
            sAb[e] = c64_bf(-a); // 前進代入で acc から引くので符号を反転
        } else {
            sAd[e] = 0.0f;
            sAb[e] = c64_bf(0.0f);
        }
    }
    __syncthreads();

    // ---- X = [W' | U] を 16 行ブロックの前進代入で解く ----
    // RHS = [b_i lam_i K_i | b_i V_i]。列 c (0..255) はスレッド 1 本。
    {
        const long long vbase = ((long long)(h * nchunks + ci) * C) * C64_DK;
        const int mb = C / 16;
        for (int bi = 0; bi < mb; ++bi) {
            const int m0 = bi * 16;
            // 今の 16 行の RHS (f32)。
            // task 5107: ワイドブロック (512 スレッド) では列は 256 本しか無い。
            if (tid < 2 * C64_DK) {
                const int c = tid;
                for (int i = 0; i < 16; ++i) {
                    const int row = m0 + i;
                    float v;
                    if (c < C64_DK) {
                        v = sB[row] * sLam[row] * __bfloat162float(sK[row * LDK + c]);
                    } else {
                        v = sB[row]
                            * __bfloat162float(vn[vbase + (long long)row * C64_DK + (c - C64_DK)]);
                    }
                    sXf[i * 256 + c] = v;
                }
            }
            __syncthreads();
            // 既に解けた行 (0..m0) を引く: acc = sXf - A[m0..][0..m0] X[0..m0]
            // (sAb は符号反転済みなので acc += sAb @ X)。
            if (bi > 0) {
                for (int tile = warp; tile < 256 / 16; tile += THREADS / 32) {
                    const int ncol = tile * 16;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                    wmma::load_matrix_sync(acc, sXf + ncol, 256, wmma::mem_row_major);
                    for (int kk = 0; kk < bi; ++kk) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
                        wmma::load_matrix_sync(af, sAb + m0 * C + kk * 16, C);
                        wmma::load_matrix_sync(bf, sXb + (kk * 16) * 256 + ncol, 256);
                        wmma::mma_sync(acc, af, bf, acc);
                    }
                    wmma::store_matrix_sync(sXf + ncol, acc, 256, wmma::mem_row_major);
                }
                __syncthreads();
            }
            // ブロック内 (16x16 下三角) はスレッド 1 本 = 1 列の直列。
            // task 5107: ワイドブロック (512 スレッド) では列は 256 本しか無い。
            if (tid < 2 * C64_DK) {
                const int c = tid;
                for (int i = 0; i < 16; ++i) {
                    float acc = sXf[i * 256 + c];
                    for (int j = 0; j < i; ++j) {
                        acc -= sAd[(m0 + i) * C + (m0 + j)] * sXf[j * 256 + c];
                    }
                    sXf[i * 256 + c] = acc;
                }
            }
            __syncthreads();
            // 解けた 16 行を bf16 に落として次の mma の入力にする。
            // task 5107: ワイドブロック (512 スレッド) では列は 256 本しか無い。
            if (tid < 2 * C64_DK) {
                const int c = tid;
                for (int i = 0; i < 16; ++i) {
                    sXb[(long long)(m0 + i) * 256 + c] = c64_bf(sXf[i * 256 + c]);
                }
            }
            __syncthreads();
        }
    }

    // ---- 書き出し ----
    {
        const long long obase = ((long long)(h * nchunks + ci) * C) * C64_DK;
        for (int e = tid; e < C * C64_DK; e += THREADS) {
            const int row = e / C64_DK;
            const int c = e - row * C64_DK;
            wout[obase + e] = sXb[(long long)row * 256 + c];
            uout[obase + e] = sXb[(long long)row * 256 + C64_DK + c];
        }
        const long long gbase = ((long long)(h * nchunks + ci) * C) * C;
        for (int e = tid; e < C * C; e += THREADS) {
            gout[gbase + e] = sGb[e];
        }
    }
}

// task 4441: 旧版 (Rdec の行 stride = C = 64。値も置き場も今までどおり)。
extern "C" __global__ void
dno_gdn_c64_wy(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ vn,
    const float* __restrict__ lam_g,
    const float* __restrict__ b_g,
    const float* __restrict__ eg_g,
    __nv_bfloat16* __restrict__ wout,
    __nv_bfloat16* __restrict__ uout,
    __nv_bfloat16* __restrict__ gout,
    int n, int nk, int nv, int chunk, int nchunks)
{
    extern __shared__ unsigned char smem[];
    c64_wy_body<C64_WY_RDEC_STRIDE, C64_DK, C64_WY_THREADS>(
        qn, kn, vn, lam_g, b_g, eg_g, wout, uout, gout, n, nk, nv, chunk, nchunks, smem);
}

// task 4441: Rdec の行 stride を 65 にした版 (`DENNO_PF_GDN_OPT4`、既定 off)。
// 値は上の版とビット一致 (置き場所だけ)。動的 smem も同じ 99,072 B。
extern "C" __global__ void
dno_gdn_c64_wy_opt4(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ vn,
    const float* __restrict__ lam_g,
    const float* __restrict__ b_g,
    const float* __restrict__ eg_g,
    __nv_bfloat16* __restrict__ wout,
    __nv_bfloat16* __restrict__ uout,
    __nv_bfloat16* __restrict__ gout,
    int n, int nk, int nv, int chunk, int nchunks)
{
    extern __shared__ unsigned char smem[];
    c64_wy_body<C64_WY_RDEC_STRIDE_OPT4, C64_WY_LDK_OPT4, C64_WY_THREADS>(
        qn, kn, vn, lam_g, b_g, eg_g, wout, uout, gout, n, nk, nv, chunk, nchunks, smem);
}

// task 5107: パス 2 の**ワイドブロック版** (`DENNO_PF_GDN_OPT5`)。
//
// ncu t5107b (`dno_gdn_c64_wy_opt4`、depth8k、1,913 tok のチャンク) の実測:
//   - 動的 smem 101.12 KB = 1 block/SM 固定、理論占有 16.67% / 実測 16.66%
//     (8 ワープ/SM)、grid 1,440 = 8.47 waves
//   - DRAM 10.7% / L2 9.1% / Compute 48.5% / L1 52.1% = どの資源も詰まっていない
//     (「latency issues」)。共有メモリの余剰ウェーブフロント 33%。
// smem を減らして 2 block/SM にするには置き場を作り直すことになり、値の
// 丸め位置を触る危険が大きい。代わりに 1 ブロックの**ワープ数**を 8 -> 16 に
// 増やして (スレッド 512) レイテンシを隠す。smem の必要量は同じ 101,120 B。
// 値は opt4 と 1 ビットも変えない (列 0..255 は tid < 256 の側だけが受ける)。
extern "C" __global__ void
dno_gdn_c64_wy_opt5(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ vn,
    const float* __restrict__ lam_g,
    const float* __restrict__ b_g,
    const float* __restrict__ eg_g,
    __nv_bfloat16* __restrict__ wout,
    __nv_bfloat16* __restrict__ uout,
    __nv_bfloat16* __restrict__ gout,
    int n, int nk, int nv, int chunk, int nchunks)
{
    extern __shared__ unsigned char smem[];
    c64_wy_body<C64_WY_RDEC_STRIDE_OPT4, C64_WY_LDK_OPT4, C64_WY5_THREADS>(
        qn, kn, vn, lam_g, b_g, eg_g, wout, uout, gout, n, nk, nv, chunk, nchunks, smem);
}

// ---------------------------------------------------------------------------
// パス 3: チャンクを逐次に回す状態更新と出力。
//
// grid = (nv, C64_VBLOCKS), block = 256 スレッド (8 ワープ)。
// 状態 S は [128][32] の FP32 (共有メモリ)。mma の入力にだけ bf16 の
// 転置コピー sST (=[32][128]) を使う。
//
// task 3541: 共有メモリの**先頭次元をパディングする版**
// (`dno_gdn_c64_scan_pad`、ゲート `DENNO_PF_GDN_C64_PAD`、既定 off)。
// lab t3541b の ncu (`dno_gdn_c64_scan`、depth、3,826 tok) の実測:
//   - shared の余剰ウェーブフロント 107,274,240 / 132,043,968 (81%、Est. 46.7%)
//   - 占有 16.7% (動的 smem 98.8 KB で 1 block/SM)、64 レジスタ
//   - 部分ウェーブ 22 block (192 block / 170 SM = 1.13 wave、Est. 50%)
//   - Compute 17.9% / L1-TEX 66.9% / DRAM 5.8% (レイテンシ律速)
// 余剰の主因は**転置の書き込み** (`sST[c*128+r]` / `sDT[c*C+row]`) で、
// 32 スレッドが同じバンクに落ちる (bf16 の 128 要素 = 256 B = 64 バンク分)。
// 先頭次元を bf16 で +8 広げると 32-way -> 4-way になる (wmma の ldm は
// 16 バイト倍数でなければならないので最小の刻み)。
// **値は 1 ビットも変えない** (置き場所だけ)。
// 共有メモリの並びはホストの `c64_scan_smem_bytes` (無パディング、
// `C64_SCAN_SMEM_C64` = 98,816 B) と `c64_scan_smem_bytes_pad` (sST / sDT だけ
// パディング、`C64_SCAN_SMEM_C64_PAD` = 99,840 B) に一致させること。
// 実機の opt-in 上限は 99 KiB (101,376 B) なので、全部を広げた 108,032 B は
// 撃てない (lab t3541c)。
// ---------------------------------------------------------------------------
template <bool PAD>
__device__ __forceinline__ void c64_scan_body(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ wout,
    const __nv_bfloat16* __restrict__ uout,
    const __nv_bfloat16* __restrict__ gout,
    const float* __restrict__ lam_g,
    const float* __restrict__ rlm_g,
    const float* __restrict__ ssm_in,
    float* __restrict__ o_out,
    float* __restrict__ ssm_out,
    int n, int nk, int nv, int chunk, int nchunks,
    unsigned char* smem)
{
    using namespace nvcuda;
    const int C = chunk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    // 先頭次元 (PAD のときだけ広げる)。
    // 動的 smem の上限が 99 KiB (101,376 B) しかないので、**転置して書く 2 本
    // (sST / sDT) だけ**を広げる (+512 +512 = 99,840 B)。sK/sQ/sW/sG/sTmpO/sDhat/sS は
    // 従来どおり詰める (上限に収めるため。広げた版は 108,032 B で撃てない)。
    const int LDK = C64_DK;                              // sK/sQ/sW (詰める)
    const int LDS2 = PAD ? (C64_DK + 8) : C64_DK;        // sST だけ +8
    const int LDC = PAD ? (C64_MAXC + 8) : C64_MAXC;     // sDT だけ +8
    const int LDV = C64_DV;                              // f32 は詰める
    const int LDVB = C64_DV;                             // sDhat は詰める
    // 置き場は C = C64_MAXC の寸法で固定。
    //   sQ は **lam_i を掛けた Q** を持つ (o = lam (Q S0) + G D の 2 本の mma を
    //   1 つのアキュムレータに積むため)。sTmpO は W' S0 と o の両方に使い回す。
    __nv_bfloat16* sK = (__nv_bfloat16*)smem;                  // C64_MAXC*C64_DK
    __nv_bfloat16* sQ = sK + C64_MAXC * C64_DK;                // C64_MAXC*C64_DK
    __nv_bfloat16* sW = sQ + C64_MAXC * C64_DK;                // C64_MAXC*C64_DK
    __nv_bfloat16* sG = sW + C64_MAXC * C64_DK;                // C64_MAXC*C64_MAXC
    float* sTmpO = (float*)(sG + C64_MAXC * C64_MAXC);         // C64_MAXC*C64_DV
    __nv_bfloat16* sST = (__nv_bfloat16*)(sTmpO + C64_MAXC * C64_DV); // C64_DV*LDS2
    __nv_bfloat16* sDT = sST + C64_DV * LDS2;                  // C64_DV*LDC
    __nv_bfloat16* sDhat = sDT + C64_DV * LDC;                 // C64_MAXC*C64_DV
    float* sLam = (float*)(sDhat + C64_MAXC * C64_DV);         // C64_MAXC
    float* sRlm = sLam + C64_MAXC;                             // C64_MAXC
    float* sS = sRlm + C64_MAXC;                               // C64_DK*LDV (状態、FP32)

    const int h = blockIdx.x;
    const int vb = blockIdx.y;
    const int voff = vb * C64_DV;
    const int kh = h % nk;
    const int vd = nv * C64_DK;

    // ---- 状態を共有メモリへ ----
    for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
        const int r = e / C64_DV;
        const int c = e - r * C64_DV;
        sS[r * LDV + c] =
            ssm_in[(long long)h * C64_DK * C64_DK + (long long)r * C64_DK + voff + c];
    }
    __syncthreads();

    for (int ci = 0; ci < nchunks; ++ci) {
        const int t0 = ci * C;
        const int len = (n - t0 < C) ? (n - t0) : C;
        const long long qbase = ((long long)(kh * nchunks + ci) * C) * C64_DK;
        const long long obase = ((long long)(h * nchunks + ci) * C) * C64_DK;
        const long long gbase = ((long long)(h * nchunks + ci) * C) * C;
        const long long lbase = (long long)h * n + t0;
        if (tid < C) {
            sLam[tid] = lam_g[lbase + tid];
            sRlm[tid] = rlm_g[lbase + tid];
        }
        __syncthreads();
        // ---- 読み込み (Q は lam を掛けて bf16 へ) と状態の bf16 転置コピー ----
        for (int e = tid; e < C * C64_DK; e += C64_SCAN_THREADS) {
            const int row = e / C64_DK;
            const int col = e - row * C64_DK;
            sK[row * LDK + col] = kn[qbase + e];
            sQ[row * LDK + col] = c64_bf(sLam[row] * __bfloat162float(qn[qbase + e]));
            sW[row * LDK + col] = wout[obase + e];
        }
        for (int e = tid; e < C * C; e += C64_SCAN_THREADS) {
            const int row = e / C;
            const int col = e - row * C;
            sG[row * C + col] = gout[gbase + e];
        }
        for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
            const int r = e / C64_DV;
            const int c = e - r * C64_DV;
            sST[c * LDS2 + r] = c64_bf(sS[r * LDV + c]);
        }
        __syncthreads();

        // ---- acc = W' S0 -> sTmpO ----
        {
            const int mt = C / 16;
            const int nt = C64_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C64_DK / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(af, sW + (mi * 16) * LDK + kk * 16, LDK);
                    wmma::load_matrix_sync(bf, sST + (ni * 16) * LDS2 + kk * 16, LDS2);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        // ---- D = U - W' S0 (U は global から) -> sDT (転置 bf16) / sDhat ----
        for (int e = tid; e < C * C64_DV; e += C64_SCAN_THREADS) {
            const int row = e / C64_DV;
            const int c = e - row * C64_DV;
            // U は dv = 128 列。このブロックは [voff, voff+32) の列を持つ。
            const float d =
                __bfloat162float(uout[obase + (long long)row * C64_DK + voff + c]) -
                sTmpO[row * LDV + c];
            sDT[c * LDC + row] = c64_bf(d);
            sDhat[row * LDVB + c] = c64_bf(sRlm[row] * d);
        }
        __syncthreads();

        // ---- o = (lam Q) S0 + G D を 1 つのアキュムレータに積む -> sTmpO ----
        {
            const int mt = C / 16;
            const int nt = C64_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C64_DK / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(af, sQ + (mi * 16) * LDK + kk * 16, LDK);
                    wmma::load_matrix_sync(bf, sST + (ni * 16) * LDS2 + kk * 16, LDS2);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                for (int kk = 0; kk < C / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(af, sG + (mi * 16) * C + kk * 16, C);
                    wmma::load_matrix_sync(bf, sDT + (ni * 16) * LDC + kk * 16, LDC);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int e = tid; e < len * C64_DV; e += C64_SCAN_THREADS) {
            const int row = e / C64_DV;
            const int c = e - row * C64_DV;
            o_out[(long long)(t0 + row) * vd + h * C64_DK + voff + c] = sTmpO[row * LDV + c];
        }
        __syncthreads();

        // ---- S1 = lam_last S0 + K^T diag(rl) D ----
        // S0 を先に lam_last 倍し、アキュムレータを sS から読んで書き戻す。
        for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
            const int r = e / C64_DV;
            const int c = e - r * C64_DV;
            sS[r * LDV + c] *= sLam[C - 1];
        }
        __syncthreads();
        {
            const int mt = C64_DK / 16;
            const int nt = C64_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::load_matrix_sync(acc, sS + (mi * 16) * LDV + ni * 16, LDV,
                                       wmma::mem_row_major);
                for (int kk = 0; kk < C / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
                    wmma::load_matrix_sync(af, sK + (kk * 16) * LDK + mi * 16, LDK);
                    wmma::load_matrix_sync(bf, sDhat + (kk * 16) * LDVB + ni * 16, LDVB);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sS + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    // ---- 状態の書き戻し ----
    for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
        const int r = e / C64_DV;
        const int c = e - r * C64_DV;
        ssm_out[(long long)h * C64_DK * C64_DK + (long long)r * C64_DK + voff + c] =
            sS[r * LDV + c];
    }
}

// 無パディング (従来と 1 バイトも同じ置き場所)。
extern "C" __global__ void
dno_gdn_c64_scan(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ wout,
    const __nv_bfloat16* __restrict__ uout,
    const __nv_bfloat16* __restrict__ gout,
    const float* __restrict__ lam_g,
    const float* __restrict__ rlm_g,
    const float* __restrict__ ssm_in,
    float* __restrict__ o_out,
    float* __restrict__ ssm_out,
    int n, int nk, int nv, int chunk, int nchunks)
{
    extern __shared__ unsigned char smem[];
    c64_scan_body<false>(qn, kn, wout, uout, gout, lam_g, rlm_g, ssm_in, o_out, ssm_out, n, nk,
                         nv, chunk, nchunks, smem);
}

// task 3541: 先頭次元をパディングした版 (バンク衝突 32-way -> 4-way)。
extern "C" __global__ void
dno_gdn_c64_scan_pad(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ wout,
    const __nv_bfloat16* __restrict__ uout,
    const __nv_bfloat16* __restrict__ gout,
    const float* __restrict__ lam_g,
    const float* __restrict__ rlm_g,
    const float* __restrict__ ssm_in,
    float* __restrict__ o_out,
    float* __restrict__ ssm_out,
    int n, int nk, int nv, int chunk, int nchunks)
{
    extern __shared__ unsigned char smem[];
    c64_scan_body<true>(qn, kn, wout, uout, gout, lam_g, rlm_g, ssm_in, o_out, ssm_out, n, nk,
                        nv, chunk, nchunks, smem);
}

// ---------------------------------------------------------------------------
// task 3611: 2 block/SM 版のパス 3 (`dno_gdn_c64_scan_lite`)。
//
// なぜ: lab t3541b の ncu で scan は「動的 smem 98.8 KB で 1 block/SM、占有
// 16.7%、レイテンシ律速」だった。ブロック数は nv * 4 = 192 で SM 170 枚に
// 対して 1.13 ウェーブなので、**22 ブロックが 2 ウェーブ目に落ちる** (ncu の
// 部分ウェーブ 22 block / Est. 50%)。壁時計はほぼ 2 ブロック分で、1 ウェーブで
// 収まれば -30% 前後が見込める。そのため 1 ブロックの smem を半分以下
// (99,840 -> 42,496 B) にして 2 block/SM を成立させる。
//
// 減らし方: K / Q / W' / G は **チャンクごとに 1 回写して mma で 2 回読む**
// だけの配列だったので、共有メモリをやめて global から直接 mma に読む
// (`wmma::load_matrix_sync` は global ポインタを受ける。ld は共有メモリ版と
// 同じ C64_DK / C なので、断片の値は 1 ビットも変わらない)。
//   sK/sQ/sW (各 64*128 bf16 = 16 KB) + sG (64*64 bf16 = 8 KB) = 56 KB を削る。
// 残すのは転置して書く sST / sDT (パディング +8 は P3541 のまま)、sDhat、
// sTmpO、状態 sS (FP32)。
//
// 値の差は **o の 1 項だけ**: 共有メモリ版は `bf16(lam_i * Q_i)` を作ってから
// mma に掛けるが、ここでは `lam_i * (Q S0)_i` を FP32 で掛ける (丸めが 1 段
// 減る方向)。D / Dhat / S (層をまたぐ状態) は共有メモリ版とビット一致。
//
// 共有メモリの並びはホストの `c64_scan_smem_bytes_lite` (`C64_SCAN_SMEM_C64_LITE`
// = 42,496 B) と一致させること。
//   sST [32][136] bf16 8,704 / sDT [32][72] bf16 4,608 / sDhat [64][32] bf16 4,096
//   sTmpO [64][32] f32 8,192 / sLam 256 / sRlm 256 / sS [128][32] f32 16,384
// ---------------------------------------------------------------------------
__device__ __forceinline__ void c64_scan_lite_body(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ wout,
    const __nv_bfloat16* __restrict__ uout,
    const __nv_bfloat16* __restrict__ gout,
    const float* __restrict__ lam_g,
    const float* __restrict__ rlm_g,
    const float* __restrict__ ssm_in,
    float* __restrict__ o_out,
    float* __restrict__ ssm_out,
    int n, int nk, int nv, int chunk, int nchunks,
    unsigned char* smem)
{
    using namespace nvcuda;
    const int C = chunk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int LDS2 = C64_DK + 8;
    const int LDC = C64_MAXC + 8;
    const int LDV = C64_DV;

    __nv_bfloat16* sST = (__nv_bfloat16*)smem;                  // C64_DV*LDS2
    __nv_bfloat16* sDT = sST + C64_DV * LDS2;                   // C64_DV*LDC
    __nv_bfloat16* sDhat = sDT + C64_DV * LDC;                  // C64_MAXC*C64_DV
    float* sTmpO = (float*)(sDhat + C64_MAXC * C64_DV);         // C64_MAXC*C64_DV
    float* sLam = sTmpO + C64_MAXC * C64_DV;                    // C64_MAXC
    float* sRlm = sLam + C64_MAXC;                              // C64_MAXC
    float* sS = sRlm + C64_MAXC;                                // C64_DK*LDV (状態、FP32)

    const int h = blockIdx.x;
    const int vb = blockIdx.y;
    const int voff = vb * C64_DV;
    const int kh = h % nk;
    const int vd = nv * C64_DK;

    // ---- 状態を共有メモリへ ----
    for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
        const int r = e / C64_DV;
        const int c = e - r * C64_DV;
        sS[r * LDV + c] =
            ssm_in[(long long)h * C64_DK * C64_DK + (long long)r * C64_DK + voff + c];
    }
    __syncthreads();

    for (int ci = 0; ci < nchunks; ++ci) {
        const int t0 = ci * C;
        const int len = (n - t0 < C) ? (n - t0) : C;
        const long long qbase = ((long long)(kh * nchunks + ci) * C) * C64_DK;
        const long long obase = ((long long)(h * nchunks + ci) * C) * C64_DK;
        const long long gbase = ((long long)(h * nchunks + ci) * C) * C;
        const long long lbase = (long long)h * n + t0;
        if (tid < C) {
            sLam[tid] = lam_g[lbase + tid];
            sRlm[tid] = rlm_g[lbase + tid];
        }
        __syncthreads();
        // ---- 状態の bf16 転置コピー (K/Q/W/G は global から直に読む) ----
        for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
            const int r = e / C64_DV;
            const int c = e - r * C64_DV;
            sST[c * LDS2 + r] = c64_bf(sS[r * LDV + c]);
        }
        __syncthreads();

        // ---- acc = W' S0 -> sTmpO (A は global の wout) ----
        {
            const int mt = C / 16;
            const int nt = C64_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C64_DK / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(
                        af, wout + obase + (long long)(mi * 16) * C64_DK + kk * 16, C64_DK);
                    wmma::load_matrix_sync(bf, sST + (ni * 16) * LDS2 + kk * 16, LDS2);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        // ---- D = U - W' S0 -> sDT (転置 bf16) / sDhat ----
        for (int e = tid; e < C * C64_DV; e += C64_SCAN_THREADS) {
            const int row = e / C64_DV;
            const int c = e - row * C64_DV;
            const float d =
                __bfloat162float(uout[obase + (long long)row * C64_DK + voff + c]) -
                sTmpO[row * LDV + c];
            sDT[c * LDC + row] = c64_bf(d);
            sDhat[row * LDV + c] = c64_bf(sRlm[row] * d);
        }
        __syncthreads();

        // ---- o の第 1 項: (Q S0) を sTmpO へ (Q は global、lam は書くときに掛ける) ----
        {
            const int mt = C / 16;
            const int nt = C64_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C64_DK / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(
                        af, qn + qbase + (long long)(mi * 16) * C64_DK + kk * 16, C64_DK);
                    wmma::load_matrix_sync(bf, sST + (ni * 16) * LDS2 + kk * 16, LDS2);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int e = tid; e < len * C64_DV; e += C64_SCAN_THREADS) {
            const int row = e / C64_DV;
            const int c = e - row * C64_DV;
            o_out[(long long)(t0 + row) * vd + h * C64_DK + voff + c] =
                sLam[row] * sTmpO[row * LDV + c];
        }
        __syncthreads();
        // ---- o の第 2 項: G D を sTmpO へ (A は global の gout) ----
        {
            const int mt = C / 16;
            const int nt = C64_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(
                        af, gout + gbase + (long long)(mi * 16) * C + kk * 16, C);
                    wmma::load_matrix_sync(bf, sDT + (ni * 16) * LDC + kk * 16, LDC);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        // 同じスレッドが同じ要素を書いて読み直す (スレッド間の依存は無い)。
        for (int e = tid; e < len * C64_DV; e += C64_SCAN_THREADS) {
            const int row = e / C64_DV;
            const int c = e - row * C64_DV;
            const long long idx = (long long)(t0 + row) * vd + h * C64_DK + voff + c;
            o_out[idx] += sTmpO[row * LDV + c];
        }
        __syncthreads();

        // ---- S1 = lam_last S0 + K^T diag(rl) D (K は global の kn) ----
        for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
            const int r = e / C64_DV;
            const int c = e - r * C64_DV;
            sS[r * LDV + c] *= sLam[C - 1];
        }
        __syncthreads();
        {
            const int mt = C64_DK / 16;
            const int nt = C64_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::load_matrix_sync(acc, sS + (mi * 16) * LDV + ni * 16, LDV,
                                       wmma::mem_row_major);
                for (int kk = 0; kk < C / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
                    wmma::load_matrix_sync(
                        af, kn + qbase + (long long)(kk * 16) * C64_DK + mi * 16, C64_DK);
                    wmma::load_matrix_sync(bf, sDhat + (kk * 16) * LDV + ni * 16, LDV);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sS + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    // ---- 状態の書き戻し ----
    for (int e = tid; e < C64_DK * C64_DV; e += C64_SCAN_THREADS) {
        const int r = e / C64_DV;
        const int c = e - r * C64_DV;
        ssm_out[(long long)h * C64_DK * C64_DK + (long long)r * C64_DK + voff + c] =
            sS[r * LDV + c];
    }
}

// task 3611: 2 block/SM 版の entry (引数は無パディング版と同じ 15 本)。
extern "C" __global__ void
dno_gdn_c64_scan_lite(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ wout,
    const __nv_bfloat16* __restrict__ uout,
    const __nv_bfloat16* __restrict__ gout,
    const float* __restrict__ lam_g,
    const float* __restrict__ rlm_g,
    const float* __restrict__ ssm_in,
    float* __restrict__ o_out,
    float* __restrict__ ssm_out,
    int n, int nk, int nv, int chunk, int nchunks)
{
    extern __shared__ unsigned char smem[];
    c64_scan_lite_body(qn, kn, wout, uout, gout, lam_g, rlm_g, ssm_in, o_out, ssm_out, n, nk,
                       nv, chunk, nchunks, smem);
}

// ---------------------------------------------------------------------------
// task 4387: パス 3 の **v 列 1/8 版** (`dno_gdn_c64_scan_opt3`、既定 off)。
//
// なぜ: lab t4387b の ncu (`dno_gdn_c64_scan_lite`、depth、3,826 tok) は
//   - grid 192 = 0.56 ウェーブ (「grid is too small to fill the device」)
//   - 達成占有 19.1% / SM busy 13.3% / Compute 25.7% / DRAM 10.4%
//   - shared の余剰ウェーブフロント 15,482,880 / 29,559,360 (52%)
//   - global の余剰セクタ 20,664,000 / 46,741,440 (44%)
// を出した。ブロック数は nv x 4 で決まり、nv = 48 なので 192 本しか無い。
// そこで v 列を 32 から 16 に割って **nv x 8 = 384 ブロック**に増やし、
// 動的 smem を 42,496 -> 25,600 B に減らして 2-3 block/SM を成立させる。
//
// 値は scan_lite と **ビット一致**する。列の分割が変わるだけで、各出力要素の
// 積和の順 (k 昇順・同じ mma) は変えていない。加えて 2 つ:
//   - o を 1 回だけ書く。旧は lam*(Q S0) を global へ書き、別の mma で出した
//     G D を `o_out[idx] +=` で読み直して足していた (global の往復 2 回)。
//     ここでは (Q S0) を sTmpO2 に残し、lam*sTmpO2 + sTmpO を 1 回で書く。
//     丸めは旧と同じ 2 回 (積 -> 和)。`a*b+c` のままにすると nvcc が fma に
//     融合して 1 ulp ずれるので `__fmul_rn` / `__fadd_rn` で書く
//     (lab t4387d で c8000_cold の md5 が base と違った原因)。
//   - 状態の lam_last 倍を S1 のアキュムレータで行う。旧は sS を 1 往復
//     (16 KB の読み書き) してから mma に読んでいた。f32 で掛けてから積む
//     ので同じ値。
// バリアは 1 チャンクあたり 11 -> 8 に減る。
//
// 共有メモリの並びはホストの `c64_scan_smem_bytes_opt3` (`C64_SCAN_SMEM_C64_OPT3`
// = 25,600 B) と一致させること。
//   sST [16][136] bf16 4,352 / sDT [16][72] bf16 2,304 / sDhat [64][16] bf16 2,048
//   sTmpO [64][16] f32 4,096 / sTmpO2 [64][16] f32 4,096 / lam/rlm 512
//   sS [128][16] f32 8,192
// ---------------------------------------------------------------------------
#define C64_OPT3_DV 16
#define C64_SCAN_SMEM_C64_OPT3 25600
#define C64_SCAN_OPT3_THREADS 256

__device__ __forceinline__ void c64_scan_opt3_body(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ wout,
    const __nv_bfloat16* __restrict__ uout,
    const __nv_bfloat16* __restrict__ gout,
    const float* __restrict__ lam_g,
    const float* __restrict__ rlm_g,
    const float* __restrict__ ssm_in,
    float* __restrict__ o_out,
    float* __restrict__ ssm_out,
    int n, int nk, int nv, int chunk, int nchunks,
    unsigned char* smem)
{
    using namespace nvcuda;
    const int C = chunk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int LDS2 = C64_DK + 8;
    const int LDC = C64_MAXC + 8;
    const int LDV = C64_OPT3_DV;

    __nv_bfloat16* sST = (__nv_bfloat16*)smem;                  // C64_OPT3_DV*LDS2
    __nv_bfloat16* sDT = sST + C64_OPT3_DV * LDS2;              // C64_OPT3_DV*LDC
    __nv_bfloat16* sDhat = sDT + C64_OPT3_DV * LDC;             // C64_MAXC*C64_OPT3_DV
    float* sTmpO = (float*)(sDhat + C64_MAXC * C64_OPT3_DV);    // C64_MAXC*C64_OPT3_DV
    float* sTmpO2 = sTmpO + C64_MAXC * C64_OPT3_DV;             // C64_MAXC*C64_OPT3_DV
    float* sLam = sTmpO2 + C64_MAXC * C64_OPT3_DV;              // C64_MAXC
    float* sRlm = sLam + C64_MAXC;                              // C64_MAXC
    float* sS = sRlm + C64_MAXC;                                // C64_DK*LDV

    const int h = blockIdx.x;
    const int vb = blockIdx.y;
    const int voff = vb * C64_OPT3_DV;
    const int kh = h % nk;
    const int vd = nv * C64_DK;

    // ---- 状態を共有メモリへ ----
    for (int e = tid; e < C64_DK * C64_OPT3_DV; e += C64_SCAN_OPT3_THREADS) {
        const int r = e / C64_OPT3_DV;
        const int c = e - r * C64_OPT3_DV;
        sS[r * LDV + c] =
            ssm_in[(long long)h * C64_DK * C64_DK + (long long)r * C64_DK + voff + c];
    }
    __syncthreads();

    for (int ci = 0; ci < nchunks; ++ci) {
        const int t0 = ci * C;
        const int len = (n - t0 < C) ? (n - t0) : C;
        const long long qbase = ((long long)(kh * nchunks + ci) * C) * C64_DK;
        const long long obase = ((long long)(h * nchunks + ci) * C) * C64_DK;
        const long long gbase = ((long long)(h * nchunks + ci) * C) * C;
        const long long lbase = (long long)h * n + t0;
        if (tid < C) {
            sLam[tid] = lam_g[lbase + tid];
            sRlm[tid] = rlm_g[lbase + tid];
        }
        __syncthreads();
        // ---- 状態の bf16 転置コピー (K/Q/W'/G は global から直に読む) ----
        for (int e = tid; e < C64_DK * C64_OPT3_DV; e += C64_SCAN_OPT3_THREADS) {
            const int r = e / C64_OPT3_DV;
            const int c = e - r * C64_OPT3_DV;
            sST[c * LDS2 + r] = c64_bf(sS[r * LDV + c]);
        }
        __syncthreads();

        // ---- acc = W' S0 -> sTmpO ----
        {
            const int mt = C / 16;
            const int nt = C64_OPT3_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_OPT3_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C64_DK / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(
                        af, wout + obase + (long long)(mi * 16) * C64_DK + kk * 16, C64_DK);
                    wmma::load_matrix_sync(bf, sST + (ni * 16) * LDS2 + kk * 16, LDS2);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        // ---- D = U - W' S0 -> sDT (転置 bf16) / sDhat ----
        for (int e = tid; e < C * C64_OPT3_DV; e += C64_SCAN_OPT3_THREADS) {
            const int row = e / C64_OPT3_DV;
            const int c = e - row * C64_OPT3_DV;
            const float d =
                __bfloat162float(uout[obase + (long long)row * C64_DK + voff + c]) -
                sTmpO[row * LDV + c];
            sDT[c * LDC + row] = c64_bf(d);
            sDhat[row * LDV + c] = c64_bf(sRlm[row] * d);
        }
        __syncthreads();

        // ---- (lam Q) S0 -> sTmpO2 ----
        {
            const int mt = C / 16;
            const int nt = C64_OPT3_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_OPT3_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C64_DK / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(
                        af, qn + qbase + (long long)(mi * 16) * C64_DK + kk * 16, C64_DK);
                    wmma::load_matrix_sync(bf, sST + (ni * 16) * LDS2 + kk * 16, LDS2);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO2 + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        // ---- G D -> sTmpO ----
        {
            const int mt = C / 16;
            const int nt = C64_OPT3_DV / 16;
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_OPT3_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                for (int kk = 0; kk < C / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(
                        af, gout + gbase + (long long)(mi * 16) * C + kk * 16, C);
                    wmma::load_matrix_sync(bf, sDT + (ni * 16) * LDC + kk * 16, LDC);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sTmpO + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
        // ---- o = lam (Q S0) + G D を 1 回で書く ----
        for (int e = tid; e < len * C64_OPT3_DV; e += C64_SCAN_OPT3_THREADS) {
            const int row = e / C64_OPT3_DV;
            const int c = e - row * C64_OPT3_DV;
            // 明示の 2 演算にする (nvcc が `a*b+c` を fma に融合すると、旧の
            // 「global へ書いてから +=」と丸めが変わり 1 ulp ずれる。lab t4387d で
            // c8000_cold の md5 が base と違った原因がこれ)。
            o_out[(long long)(t0 + row) * vd + h * C64_DK + voff + c] =
                __fadd_rn(__fmul_rn(sLam[row], sTmpO2[row * LDV + c]),
                          sTmpO[row * LDV + c]);
        }

        // ---- S1 = lam_last S0 + K^T diag(rl) D (K は global の kn) ----
        // 旧の「sS を lam_last 倍して 1 往復」はアキュムレータで行う (同じ f32)。
        {
            const int mt = C64_DK / 16;
            const int nt = C64_OPT3_DV / 16;
            const float ls = sLam[C - 1];
            for (int tile = warp; tile < mt * nt; tile += C64_SCAN_OPT3_THREADS / 32) {
                const int mi = tile / nt;
                const int ni = tile - mi * nt;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::load_matrix_sync(acc, sS + (mi * 16) * LDV + ni * 16, LDV,
                                       wmma::mem_row_major);
#pragma unroll
                for (int q = 0; q < acc.num_elements; ++q) acc.x[q] *= ls;
                for (int kk = 0; kk < C / 16; ++kk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
                    wmma::load_matrix_sync(
                        af, kn + qbase + (long long)(kk * 16) * C64_DK + mi * 16, C64_DK);
                    wmma::load_matrix_sync(bf, sDhat + (kk * 16) * LDV + ni * 16, LDV);
                    wmma::mma_sync(acc, af, bf, acc);
                }
                wmma::store_matrix_sync(sS + (mi * 16) * LDV + ni * 16, acc, LDV,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    // ---- 状態の書き戻し ----
    for (int e = tid; e < C64_DK * C64_OPT3_DV; e += C64_SCAN_OPT3_THREADS) {
        const int r = e / C64_OPT3_DV;
        const int c = e - r * C64_OPT3_DV;
        ssm_out[(long long)h * C64_DK * C64_DK + (long long)r * C64_DK + voff + c] =
            sS[r * LDV + c];
    }
}

// task 4387: v 列 1/8 版の entry (引数は scan_lite と同じ 15 本)。
extern "C" __global__ void
dno_gdn_c64_scan_opt3(
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const __nv_bfloat16* __restrict__ wout,
    const __nv_bfloat16* __restrict__ uout,
    const __nv_bfloat16* __restrict__ gout,
    const float* __restrict__ lam_g,
    const float* __restrict__ rlm_g,
    const float* __restrict__ ssm_in,
    float* __restrict__ o_out,
    float* __restrict__ ssm_out,
    int n, int nk, int nv, int chunk, int nchunks)
{
    extern __shared__ unsigned char smem[];
    c64_scan_opt3_body(qn, kn, wout, uout, gout, lam_g, rlm_g, ssm_in, o_out, ssm_out, n, nk,
                       nv, chunk, nchunks, smem);
}

