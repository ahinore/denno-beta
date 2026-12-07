// task 172: prefill の full attention 後処理 (per-head RMSNorm + partial NeoX rope /
// 出力ゲート) をデバイスで回すためのカーネル。
//
// どちらも qwen4exp (Flash-Next) の実形 (heads 24 / kv_heads 2 / dh 256 / n_rot 64)
// を前提にしない汎用形で書く (dh は blockDim、heads は grid.y)。
//
// 数値: CPU 参照 (tensor::qknorm_rows_inplace + qwen4exp_attn::rope_neox_partial /
// AttnLayer::gate_mul) と同じ式・同じ順。積和は __fmul_rn / __fadd_rn / __fsub_rn
// で分離し -fmad=false で作る (build_ptx.sh の pf2 target)。
// expf だけは CUDA の libm を使うので、CPU の glibc expf と 1 ULP だけずれうる
// (prefill の射影はビット一致契約の外。decode はこのカーネルを通らない)。

// 1 head ぶんの RMSNorm + partial NeoX rope。
//
// grid  = (nt, heads)   : blockIdx.x = トークン, blockIdx.y = head
// block = (cols, 1, 1)  : cols = head_dim (<= 1024)
// shmem = cols * 4 B
//
// x は行-major だが行ストライドと head のストライドが違う (q は [q|gate] 融合で
// x_stride = 2*heads*dh / hstride = 2*dh、k は x_stride = kv_heads*dh /
// hstride = dh) ので、両方を引数で受ける。
// cs は pos ごとの表 [nt][n_rot] で、前半 half が cos、後半 half が sin
// (ホストが CPU と同一式で作る)。
extern "C" __global__ void dno_pf2_qknorm_rope(
    const float *__restrict__ x,
    int x_stride,
    int hstride,
    const float *__restrict__ w,
    const float *__restrict__ cs,
    float *__restrict__ out,
    int out_stride,
    int cols,
    int n_rot,
    float eps) {
    extern __shared__ float sh[];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= cols) {
        return;
    }
    const float *row = x + (size_t)t * (size_t)x_stride + (size_t)h * (size_t)hstride;
    // 1) 2 乗和は thread 0 が i 昇順の逐次で取る (CPU の sum と同一の列)
    __shared__ float s_inv;
    if (d == 0) {
        float ss = 0.0f;
        for (int i = 0; i < cols; ++i) {
            ss = __fadd_rn(ss, __fmul_rn(row[i], row[i]));
        }
        ss = __fdiv_rn(ss, (float)cols);
        s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, eps)));
    }
    __syncthreads();
    // 2) normed = (x * inv) * w  (左結合 = CPU の *v * inv * w[i])
    sh[d] = __fmul_rn(__fmul_rn(row[d], s_inv), w[d]);
    __syncthreads();
    // 3) partial NeoX rope: 対 (j, j + half) を 1 スレッドが回す
    const int half = n_rot / 2;
    if (d < half) {
        const float *csp = cs + (size_t)t * (size_t)n_rot;
        const float c = csp[d];
        const float s = csp[half + d];
        const float x0 = sh[d];
        const float x1 = sh[d + half];
        sh[d] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
        sh[d + half] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
    }
    __syncthreads();
    // 4) 出力 (head は out_stride の中で cols 間隔)
    out[(size_t)t * (size_t)out_stride + (size_t)h * (size_t)cols + d] = sh[d];
}

// 出力ゲート: att[t][h][i] *= sigmoid(qg[t][h][dh + i])
// qg は [q|gate] 融合 (head ごとに 2*dh) の生の投影出力。
//
// grid = (nt, heads), block = (dh, 1, 1)
extern "C" __global__ void dno_pf2_gate_mul(
    float *__restrict__ att,
    const float *__restrict__ qg,
    int heads,
    int dh) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    if (i >= dh) {
        return;
    }
    float *av = att + ((size_t)t * (size_t)heads + (size_t)h) * (size_t)dh + (size_t)i;
    const float g = qg[((size_t)t * (size_t)heads + (size_t)h) * (size_t)(2 * dh) + (size_t)dh +
                       (size_t)i];
    const float e = expf(-g);
    *av = __fmul_rn(*av, __fdiv_rn(1.0f, __fadd_rn(1.0f, e)));
}

// ---------------------------------------------------------------------------
// task 4836: 2 乗和をブロック並列の木にした qknorm+rope (`DENNO_PF_FULL_PREP_FUSE`)
// ---------------------------------------------------------------------------
//
// 元の `dno_pf2_qknorm_rope` は 2 乗和を **thread 0 の逐次ループ**で取る。
// 1 スレッドが 256 個の float を順に読むので、block の critical path が
// L1 レイテンシ x cols になる (実測 14k の q で 1 起動 ~280 us)。ここでは
// 1 スレッド 1 要素を 2 乗し、warp 内 -> warp 間の固定木で足す。
// **丸めの木だけが違う** (CPU の逐次和とは相対 ~1e-7 で一致)。
//
// `out16` が非 0 のとき、同じパスで bf16 の KV 作業域にも書く (k 用)。
// 丸めは `dno_kv_f32_to_bf16` の `__floats2bfloat162_rn` と同じ RNE で、
// 手で書くのは pf2 の PTX を compute_75 のまま作るため (bf16 組み込みは
// sm_80 以降が要る)。
__device__ __forceinline__ unsigned short dno_pf2_bf16_rne(float v)
{
    unsigned int u = __float_as_uint(v);
    const unsigned int lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (unsigned short)(u >> 16);
}

// grid = (nt, heads) / block = (cols を 32 の倍数へ丸めた数, 1, 1)
// shmem = cols * 4 B
extern "C" __global__ void dno_pf2_qknorm_rope_par(
    const float *__restrict__ x,
    int x_stride,
    int hstride,
    const float *__restrict__ w,
    const float *__restrict__ cs,
    float *__restrict__ out,
    int out_stride,
    int cols,
    int n_rot,
    float eps,
    unsigned short *__restrict__ out16) {
    extern __shared__ float sh[];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const bool live = d < cols;
    const float *row = x + (size_t)t * (size_t)x_stride + (size_t)h * (size_t)hstride;
    // 1) 2 乗和: 1 スレッド 1 要素 -> warp 内の木 -> warp 間の木
    float sq = live ? __fmul_rn(row[d], row[d]) : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
        sq = __fadd_rn(sq, __shfl_down_sync(0xffffffffu, sq, off));
    }
    __shared__ float wsum[32];
    const int lane = d & 31;
    const int wid = d >> 5;
    if (lane == 0) {
        wsum[wid] = sq;
    }
    __syncthreads();
    __shared__ float s_inv;
    const int nw = (int)((blockDim.x + 31u) >> 5);
    if (wid == 0) {
        float v = (lane < nw) ? wsum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            const float ss = __fdiv_rn(v, (float)cols);
            s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, eps)));
        }
    }
    __syncthreads();
    if (!live) {
        return;
    }
    // 2) normed = (x * inv) * w  (左結合 = CPU の *v * inv * w[i])
    sh[d] = __fmul_rn(__fmul_rn(row[d], s_inv), w[d]);
    __syncthreads();
    // 3) partial NeoX rope: 対 (j, j + half) を 1 スレッドが回す
    const int half = n_rot / 2;
    if (d < half) {
        const float *csp = cs + (size_t)t * (size_t)n_rot;
        const float c = csp[d];
        const float s = csp[half + d];
        const float x0 = sh[d];
        const float x1 = sh[d + half];
        sh[d] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
        sh[d + half] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
    }
    __syncthreads();
    // 4) 出力 (head は out_stride の中で cols 間隔)
    const size_t o = (size_t)t * (size_t)out_stride + (size_t)h * (size_t)cols + d;
    out[o] = sh[d];
    if (out16 != 0) {
        out16[o] = dno_pf2_bf16_rne(sh[d]);
    }
}

// 融合バッファから列範囲 [off, off + n) を詰めて写し、同時に bf16 へも落とす
// (v 用)。dst16 が非 0 のときだけ書く。
//   dst[t][i] = src[t][ld + off + i] / dst16[t][i] = bf16(dst[t][i])
// 1 ブロック = 1 行 (n <= 1024)、block = (n, 1, 1)。
extern "C" __global__ void dno_pf2_gather16(
    const float *__restrict__ src,
    float *__restrict__ dst,
    unsigned short *__restrict__ dst16,
    int rows,
    int ld,
    int off,
    int n) {
    const int t = blockIdx.x;
    const int i = threadIdx.x;
    if (t >= rows || i >= n) {
        return;
    }
    const size_t o = (size_t)t * (size_t)n + (size_t)i;
    const float v = src[(size_t)t * (size_t)ld + (size_t)off + (size_t)i];
    dst[o] = v;
    if (dst16 != 0) {
        dst16[o] = dno_pf2_bf16_rne(v);
    }
}
