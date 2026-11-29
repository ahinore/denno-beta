// task 3040: decode GDN の **qkv GEMV (dn8) と beta/alpha の F32 matvec を
// 1 起動に融合**した版 (`DENNO_CUDA_GDN_DEC_V2`、既定 off)。
//
// なぜ要るか (lab t3040a の nsys、既定モデル flash-next-UD-IQ3_XXS、decode):
//   GDN 1 層 = qkv dn8 31.0 us + out ~10 us + scan 9.3 us + ba 4.45 us。
//   ba (`dno_matvec_f32_r` grid=96 / 256 スレッド) は 983 KB を 4.45 us で読む
//   だけで、ncu は DRAM 12.75% / 0.1 waves と出す **純粋なレイテンシ**の起動。
//   qkv 側は同じ DRAM を 1.44 TB/s (公称の約 80%) で流しているので、ba の
//   バイトを同じ起動の帯域に混ぜると 983 KB / 1.44 TB/s = 0.68 us で済み、
//   起動 1 本 (4.45 us) が消える。
//
// この版は `dno_mix_gemv_q8_0_dn8` (kernels_mix_dn8.cu) の本体を 1 命令も
// 変えずに写し、grid の先頭 `nba` ブロックだけを beta/alpha の F32 行に割る。
// 内積は `dno_matvec_f32_r` (kernels_elem.cu) と **同一の分割と木**:
//   1 行 = 1 ブロック / 有効 256 スレッド / d = tid, tid+256, ... を昇順に
//   `__fadd_rn(s, __fmul_rn(x, w))` / warp 内 `__shfl_down_sync` 16,8,4,2,1 /
//   warp 合計は warp id 昇順。
// したがって beta/alpha の値は既定経路とビット一致する (qkv 側も dn8 のまま)。
//
// 前提 (ホスト側 `gdn_dec_v2_launch` が門番):
//   qkv 単位が 1 本 / ba 単位が 1 本 (F32) / dn8 の計画が立つ /
//   block = max(dn8 の block, 256) <= 512 / shmem = dn8 の shmem + 32 B。
//
// PTX (このコンテナには nvcc が無いので lab / denno-gpu 側で作る):
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_gdn_dec_v2.cu -o kernels_gdn_dec_v2.ptx
// まとめて作るなら `kernels/build_ptx.sh gdn_dec_v2`。
// 引数は 11 本 (dn8 の 7 本 + wba, oba, nba, kba)。

#include <cstdint>
#include <cuda_fp16.h>

// ---- Q8_0 の読み方 (kernels_mix_dn8.cu の写し。dn8 の .cu は触らない) -------

// f16 → f32 (kernels_mix_dn8.cu の dno_dn8_f16_bits と同一実装)。
__device__ __forceinline__ float dno_v2_f16_bits(unsigned int h)
{
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

// 4 バイトワード 1 本から 1 バイト (符号付き 8 bit) を取り出す。
__device__ __forceinline__ int dno_v2_i8(unsigned int word, int byte)
{
    return (int)(signed char)((word >> (byte * 8)) & 0xffu);
}

// 68 バイト (Q8_0 の 2 ブロック = 64 要素) を 17 ワードで読む。
__device__ __forceinline__ void dno_v2_load17(unsigned int* d, const unsigned char* p)
{
    const unsigned int* q = (const unsigned int*)p;
#pragma unroll
    for (int i = 0; i < 17; ++i) d[i] = q[i];
}

// x[0]..x[63] とレジスタの 17 ワードの内積 (dn8 の `dno_dn8_dot64` と同一)。
__device__ __forceinline__ float dno_v2_dot64(const unsigned int* cur, const float* xv)
{
    const float d0 = dno_v2_f16_bits(cur[0] & 0xffffu);
    const float d1 = dno_v2_f16_bits((cur[8] >> 16) & 0xffffu);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = dno_v2_i8(cur[(2 + j) >> 2], (2 + j) & 3);
        const float y = __fmul_rn((float)q, d0);
        const float t = __fmul_rn(y, xv[j]);
        if ((j & 3) == 0) acc0 = __fadd_rn(acc0, t);
        else if ((j & 3) == 1) acc1 = __fadd_rn(acc1, t);
        else if ((j & 3) == 2) acc2 = __fadd_rn(acc2, t);
        else acc3 = __fadd_rn(acc3, t);
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = dno_v2_i8(cur[9 + (j >> 2)], j & 3);
        const float y = __fmul_rn((float)q, d1);
        const float t = __fmul_rn(y, xv[32 + j]);
        if ((j & 3) == 0) acc0 = __fadd_rn(acc0, t);
        else if ((j & 3) == 1) acc1 = __fadd_rn(acc1, t);
        else if ((j & 3) == 2) acc2 = __fadd_rn(acc2, t);
        else acc3 = __fadd_rn(acc3, t);
    }
    return __fadd_rn(__fadd_rn(acc0, acc1), __fadd_rn(acc2, acc3));
}

// grid = nba + ceil(n_out / rows)、block = max(32 * ceil(rows * np / 32), 256)、
// shmem = (np * 65 + items) * 4 + 32 (末尾 8 float は ba の warp 合計)。
// 先頭 nba ブロック = beta/alpha の 1 行ずつ (dno_matvec_f32_r と同一の木)、
// 残り = dn8 の (行, 対) 詰め。
extern "C" __global__ void dno_gdn_dec_v2(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_in, int n_out, int row_bytes, int rows,
    const float* __restrict__ wba,
    float* __restrict__ oba,
    int nba, int kba)
{
    extern __shared__ float smem[];
    const int np = n_in >> 6;
    const int items = np * rows;
    const int tid = (int)threadIdx.x;
    float* xs = smem;              // np * 65
    float* part = smem + np * 65;  // items 本の部分和
    float* sb = part + items;      // 8 本 (ba の warp 合計)

    // ---- 先頭 nba ブロック: beta/alpha の F32 行 (1 行 = 1 ブロック) ----------
    if ((int)blockIdx.x < nba) {
        const int row = (int)blockIdx.x;
        float s = 0.0f;
        if (tid < 256) {
            const float* rowp = wba + (size_t)row * (size_t)kba;
            for (int d = tid; d < kba; d += 256) {
                s = __fadd_rn(s, __fmul_rn(x[d], rowp[d]));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, o));
            }
            if ((tid & 31) == 0) sb[tid >> 5] = s;
        }
        __syncthreads();
        if (tid == 0) {
            float t = sb[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) t = __fadd_rn(t, sb[i]);
            oba[row] = t;
        }
        return;
    }

    // ---- 残り: dn8 (kernels_mix_dn8.cu の本体と同一) -------------------------
    const int bx = (int)blockIdx.x - nba;
    if (rows < 1) return;
    // 1) x を shared へ 1 回だけ (対 p は xs[p * 65 .. p * 65 + 63])。
    for (int i = tid; i < n_in; i += (int)blockDim.x) {
        xs[(i >> 6) * 65 + (i & 63)] = x[i];
    }
    __syncthreads();
    // 2) (行, 対) を 1 レーンで埋める。
    if (tid < items) {
        const int r = tid / np;
        const int pair = tid - r * np;
        const int row = bx * rows + r;
        float xv[64];
        const float* xb = xs + pair * 65;
#pragma unroll
        for (int i = 0; i < 64; ++i) xv[i] = xb[i];
        float v = 0.0f;
        if (row < n_out) {
            const unsigned char* rowp = w + (size_t)row * (size_t)row_bytes;
            unsigned int cur[17];
            dno_v2_load17(cur, rowp + (size_t)pair * 68u);
            v = dno_v2_dot64(cur, xv);
        }
        part[tid] = v;
    }
    __syncthreads();
    // 3) 行ごとに対の部分和を昇順 1 本で足す。
    if (tid < rows) {
        const int orow = bx * rows + tid;
        if (orow < n_out) {
            const float* p = part + tid * np;
            float s = p[0];
            for (int i = 1; i < np; ++i) s = __fadd_rn(s, p[i]);
            out[orow] = s;
        }
    }
}
