// denno CUDA device-side greedy argmax (task 1650)
//
// PTX:
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_dec_argmax.cu -o kernels_dec_argmax.ptx
// まとめて作るなら `kernels/build_ptx.sh dec_argmax`。
//
// 目的: decode の 1 トークンごとに 248,320 x 4 B (~1 MB) の logits を D2H して
// CPU で argmax していたのを、デバイス上で argmax して **4 B (token id) だけ**
// 返す。ゲート `DENNO_CUDA_DEV_ARGMAX` (既定 off) のときだけ使う。
//
// 数値契約 (token id の一致): CPU の貪欲サンプラ
// (`sampler::argmax_first`) と **同じ添字**を返す。
//   - 最大値に一致する **最初の添字** (同点は先頭)
//   - NaN は無視する (`x > best` が偽なので最大値にならない)
//   - すべて NaN のときは CPU と同じく 0
//   - -inf だけのときは「最初の -inf の添字」(CPU の「最大値に一致する最初の
//     添字」と同じ)
// これを (値, 添字) の半順序 `v > bv || (v == bv && i < bi)` で実現する。
// 初期値は `bv = -inf, bi = 0xffffffff` なので、-inf の要素も「最初の 1 個」が
// 選ばれ、NaN は 1 度も選ばれない。この規則は結合的 (値の最大 + 同値なら添字
// 最小) なので、2 段の木 (block 内 → block 間) で同じ結果になる。
//
// 決定性: 起動形 (grid / block / chunk) は n だけで決まり、木の形も固定。
// 同じ n・同じ入力なら常に同じ添字を返す (丸め演算は無いので値の比較だけ)。

// ブロック内の 1 スレッドぶんの走査 (stride = blockDim.x)。
// `chunk` はこのブロックが担当する要素数 (先頭は blockIdx.x * chunk)。
extern "C" __global__ void dno_argmax_partial(
    const float* __restrict__ v,
    int n,
    int chunk,
    float* __restrict__ pval,
    unsigned int* __restrict__ pidx)
{
    __shared__ float s_val[32];
    __shared__ unsigned int s_idx[32];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int b = blockIdx.x;
    const int lo = b * chunk;
    int hi = lo + chunk;
    if (hi > n) hi = n;

    float bv = __int_as_float(0xff800000u); // -inf
    unsigned int bi = 0xffffffffu;
    for (int i = lo + tid; i < hi; i += nt) {
        const float x = v[i];
        if (x > bv || (x == bv && (unsigned int)i < bi)) {
            bv = x;
            bi = (unsigned int)i;
        }
    }
    // warp 内の木 (off = 16, 8, 4, 2, 1 の順で固定)
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const unsigned int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int nwarp = nt / 32;
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = bv;
        s_idx[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid < 32) {
        // warp 数より後ろのレーンは番兵 (-inf / 最大添字)。
        if (tid < nwarp) {
            bv = s_val[tid];
            bi = s_idx[tid];
        } else {
            bv = __int_as_float(0xff800000u);
            bi = 0xffffffffu;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const unsigned int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (tid == 0) {
            pval[b] = bv;
            pidx[b] = bi;
        }
    }
}

// block 間の木 (1 ブロック・nblk <= 1024 の前提)。
extern "C" __global__ void dno_argmax_final(
    const float* __restrict__ pval,
    const unsigned int* __restrict__ pidx,
    int nblk,
    unsigned int* __restrict__ out)
{
    __shared__ float s_val[32];
    __shared__ unsigned int s_idx[32];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    float bv = __int_as_float(0xff800000u);
    unsigned int bi = 0xffffffffu;
    for (int i = tid; i < nblk; i += nt) {
        const float x = pval[i];
        const unsigned int xi = pidx[i];
        if (x > bv || (x == bv && xi < bi)) {
            bv = x;
            bi = xi;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const unsigned int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int nwarp = nt / 32;
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = bv;
        s_idx[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid < 32) {
        if (tid < nwarp) {
            bv = s_val[tid];
            bi = s_idx[tid];
        } else {
            bv = __int_as_float(0xff800000u);
            bi = 0xffffffffu;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const unsigned int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (tid == 0) {
            // 番兵のまま (= 有効な最大値が無い) なら CPU と同じく 0。
            // task 3515: CPU の `argmax_first` は最大値が -inf のまま (-inf だけ /
            // NaN 混在で -inf が最大) のときも添字 0 を返す (task 3072)。値でも弾く。
            const bool no_max = (bi == 0xffffffffu) || (bv == __int_as_float(0xff800000u));
            out[0] = no_max ? 0u : bi;
        }
    }
}
