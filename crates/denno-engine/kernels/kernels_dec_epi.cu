// denno CUDA decode epilogue kernels (task 187)
//
// PTX:
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_dec_epi.cu -o kernels_dec_epi.ptx
// まとめて作るなら `kernels/build_ptx.sh dec_epi`。
//
// 数値契約: **ホストの足し込みと同じ順序・同じ丸め**。
//   ホストは選択 expert を index 昇順に
//     out[j] += w_t * h_t[j]
//   と積み、最後に shared の寄与 `out[j] += sh[j] * sgw` を足す。ここでは
//   `acc += w[t] * h[t*e+j]` を t の昇順に 1 本のアキュムレータで回し、
//   最後に `acc += sgw * sh[j]` を足す。-fmad=false なので積と和は別の丸め
//   (ホストの `pe * hh[j]` + `+=` と同じ 2 演算)。
//   したがって **ミスした expert が無い層では従来のホスト足し込みとビット一致**
//   する (ミスがある層だけ「ヒットを先に全部足してからミスを足す」順序になる)。
//
// ブロックレイアウトは ggml 仕様 (llama.cpp, MIT) に従う。ライセンス台帳は
// `docs/history/80_licenses.md`。

// ---------------------------------------------------------------------------
// 1. expert の寄与 + shared の足し込み (1 スレッド = 1 出力要素)
//
//   h   : [nseg][e] ヒットした expert の寄与 (選択順)
//   w   : [nseg]    再正規化後の重み (選択順)
//   sh  : [e]       shared expert の出力 (has_sh = 0 なら読まない)
//   out : [e]
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_dec_exp_sum(
    const float* __restrict__ h,
    const float* __restrict__ w,
    const float* __restrict__ sh,
    float sgw,
    float* __restrict__ out,
    int e, int nseg, int has_sh)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= e) return;
    float acc = 0.0f;
    for (int t = 0; t < nseg; ++t) {
        acc += w[t] * h[(size_t)t * (size_t)e + (size_t)j];
    }
    if (has_sh != 0) {
        acc += sgw * sh[j];
    }
    out[j] = acc;
}

// ---------------------------------------------------------------------------
// 1b. 同じ和を **4 本の独立したアキュムレータ**で回す版 (task 4080)
//
//   `dno_dec_exp_sum` は 1 本のアキュムレータなので `h[t*e+j]` の 10 本のロードが
//   直列につながる (t 昇順の `acc +=` が依存鎖)。e=2,560 / blockDim 256 で
//   **10 ブロックしか出ない** (170 SM の 6%) ため、1 回の DRAM 往復 (L2 ヒット
//   でも ~200 ns) x 10 がそのままカーネル時間になっていた (実測 4.1 us/層)。
//   ここでは t を 4 本に割って **ロードを独立に出す** (a0: t=0,4,8 / a1: t=1,5,9 /
//   a2: t=2,6 / a3: t=3,7)。足す順が変わるので既存版とはビット一致しない
//   (決定性は保つ)。shared の寄与は最後に 1 回だけ足す (既存と同じ)。
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_dec_exp_sum4(
    const float* __restrict__ h,
    const float* __restrict__ w,
    const float* __restrict__ sh,
    float sgw,
    float* __restrict__ out,
    int e, int nseg, int has_sh)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= e) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int t = 0;
    for (; t + 4 <= nseg; t += 4) {
        a0 += w[t] * h[(size_t)(t + 0) * (size_t)e + (size_t)j];
        a1 += w[t + 1] * h[(size_t)(t + 1) * (size_t)e + (size_t)j];
        a2 += w[t + 2] * h[(size_t)(t + 2) * (size_t)e + (size_t)j];
        a3 += w[t + 3] * h[(size_t)(t + 3) * (size_t)e + (size_t)j];
    }
    for (; t < nseg; ++t) {
        a0 += w[t] * h[(size_t)t * (size_t)e + (size_t)j];
    }
    float acc = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
    if (has_sh != 0) {
        acc += sgw * sh[j];
    }
    out[j] = acc;
}

// ---------------------------------------------------------------------------
// 2. shared expert の silu(gate) * up (デバイス側で閉じるため)
//
//   act[i] = silu(g[i]) * u[i],  silu(x) = x / (1 + exp(-x))
// ---------------------------------------------------------------------------
extern "C" __global__ void dno_dec_silu_mul(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ act,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    const float s = x / (1.0f + __expf(-x));
    act[i] = s * u[i];
}
