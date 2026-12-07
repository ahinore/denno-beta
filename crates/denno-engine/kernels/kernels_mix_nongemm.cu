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
