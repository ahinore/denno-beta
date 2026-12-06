// task 4425: dn7 (`kernels_mix_dn7.cu`) の**協調ロード版**。ssm の out 投影と
// full 層の wo 投影 (Q8_0、k=6144 / n=2560、1 層 16.7 MB) を対象にする。
//
// なぜ要るか (REPORT_P4355 の ncu t4355b):
//   `dno_mix_gemv_q8_0_dn7` は 14.0 us/層で DRAM 1.01-1.19 TB/s (ピークの 57.7%)、
//   さらに **global load sector の 71% が無駄**だった。原因は 4 レーン分割の読み方:
//   Q8_0 の 1 ブロックは 34 バイト (2B f16 スケール + 32B i8 qs) なので、各レーンが
//   34 バイト刻みの中の 16 バイトを **2 バイトロード x 8 本**で読む。warp の 1 命令が
//   544 バイトの範囲に散らばり、使うのは 64 バイトだけ = セクタの 71% が無駄。
//   (dn8 = 1 レーン版は 17 ワードを 4 バイトで読むが、スレッド数が 1/4 になって
//   P4355 で +17.2% 負けた。)
//
// このカーネルは**読み方だけ**を変える:
//   1) ブロックの全スレッドが重み 1 行 (row_bytes = np*68 バイト) を 4 バイトずつ
//      協調ロードして shared へ置く。1 命令 = warp 32 レーン x 4 バイト = 128 バイト
//      連続 = **完全 coalesced (無駄セクタ 0)**。
//   2) そのあと各レーンは shared から自分の 16 バイトを読む (shared は 2 バイト
//      境界でもセクタの無駄が出ない)。
//   3) 積和・縮約・部分和の足し方は dn7 と**同一** (16 要素を 4 アキュムレータ、
//      xor 1/2 -> shfl_down 16/8/4 -> warp ごとの部分和を昇順)。
//      => 値は dn7 とビット一致する (丸め順を変えない)。
//
// VRAM は 0 追加 (既存の Q8_0 重みをそのまま読み、shared は 1 ブロック
// row_bytes + 1 KB だけ)。
//
// 前提 (ホストが門番): Q8_0 / n_in % 64 == 0 / np = n_in/64 が 8 の倍数
//   (1 行 per_row = np*4 スレッドが 32 の倍数) / per_row*rows <= 1024 /
//   row_bytes % 4 == 0 (4 バイト読みのため) / rows <= 8 / warp 数 <= 32。
// 満たさなければ dn7 へ落ちる。
//
// PTX (このコンテナには nvcc が無いので lab / denno-gpu 側で作る):
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_mix_dn7c.cu -o kernels_mix_dn7c.ptx
// まとめて作るなら `bash kernels/build_ptx.sh mix_dn7c`。

#include <cstdint>
#include <cuda_fp16.h>

// ---- Q8_0 の読み方 (kernels_mix_dn7.cu と同じ実装。dn7 の .cu は触らない) ----

// f16 -> f32 (dn7 の `dno_dn7_f16_bits` と同一) -------------------------------
__device__ __forceinline__ float dno_dn7c_f16_bits(unsigned int h)
{
    if ((h & 0x7c00u) == 0x7c00u) {
        const unsigned int sign = (h & 0x8000u) << 16;
        return __int_as_float(sign | 0x7f800000u | ((h & 0x3ffu) << 13));
    }
    return __half2float(__ushort_as_half((unsigned short)h));
}

// このレーンの 16 要素 (u16 x 8 = 32 バイト) と x の 16 要素の内積。
// 演算列は dn7 の `dno_dn7_dot16` と同一 (1 積和 1 丸め、アキュムレータ 4 本)。
__device__ __forceinline__ float dno_dn7c_dot16(
    const unsigned short* q, const float* xv, float d)
{
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const unsigned int w0 = (unsigned int)q[i];
        const unsigned int w1 = (unsigned int)q[i + 1];
        const float x0 = xv[2 * i + 0];
        const float x1 = xv[2 * i + 1];
        const float x2 = xv[2 * i + 2];
        const float x3 = xv[2 * i + 3];
        a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn((float)(signed char)(w0 & 0xffu), d), x0));
        a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn((float)(signed char)((w0 >> 8) & 0xffu), d), x1));
        a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn((float)(signed char)(w1 & 0xffu), d), x2));
        a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn((float)(signed char)((w1 >> 8) & 0xffu), d), x3));
    }
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

// grid = ceil(n_out / rows)、block = rows * (np * 4)、
// shmem = rows * row_bytes (重みの行の staging)。
// (r, pair, sub) のスレッドは対 pair の 16*sub 要素目から 16 要素を担当する。
extern "C" __global__ void dno_gemv_q8_0_dn7c(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_in, int n_out, int row_bytes, int rows)
{
    if (rows < 1) return;
    const int np = n_in >> 6;      // 対 (= 64 要素) の数
    const int per_row = np * 4;    // 1 行あたりのスレッド数 (32 の倍数が前提)
    const int warps = per_row >> 5;
    const int tid = (int)threadIdx.x;
    const int r = tid / per_row;
    const int within = tid - r * per_row;
    const int pair = within >> 2;
    const int sub = within & 3;
    const int row = (int)blockIdx.x * rows + r;
    // shared は 4 バイト語で持つ (キャストを作らない: smem の 4 バイトキャストは
    // 整列の静的検査の対象になるため、最初から語の配列として宣言する)。
    extern __shared__ unsigned int smem[];  // rows * (row_bytes / 4) 語
    __shared__ float part[8][32];           // rows <= 8 / warps <= 32

    // 1) 重みの 1 行を 4 バイトずつ協調ロードして shared へ。
    //    warp 1 命令 = 32 レーン x 4 バイト = 128 バイト連続 (無駄セクタ 0)。
    if (row < n_out) {
        const unsigned int* src =
            (const unsigned int*)(w + (size_t)row * (size_t)row_bytes);
        unsigned int* dst = smem + (size_t)r * (size_t)(row_bytes >> 2);
        const int nw = row_bytes >> 2;
        for (int c = within; c < nw; c += per_row) dst[c] = src[c];
    }

    // 2) x は 16 要素 (float4 x 4)。pair*64 + 16*sub は 64 バイト境界なので整列する。
    //    (staging のロードと重ねるため syncthreads の前に置く)
    float xv[16];
    if (pair < np) {
        const float* xb = x + (size_t)pair * 64u + (size_t)(16 * sub);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = *reinterpret_cast<const float4*>(xb + 4 * i);
            xv[4 * i + 0] = v.x;
            xv[4 * i + 1] = v.y;
            xv[4 * i + 2] = v.z;
            xv[4 * i + 3] = v.w;
        }
    }
    __syncthreads();

    float v = 0.0f;
    if (row < n_out && pair < np) {
        const unsigned char* p = (const unsigned char*)smem +
            (size_t)r * (size_t)row_bytes + (size_t)pair * 68u;
        // スケール: レーン 0,1 は d0 (byte 0)、レーン 2,3 は d1 (byte 34)。
        const int soff = (sub < 2) ? 0 : 34;
        const unsigned int sb = (unsigned int)(*(const unsigned short*)(p + soff));
        const float d = dno_dn7c_f16_bits(sb);
        // 16 要素の qs の開始バイト: 0 -> 2 / 1 -> 18 / 2 -> 36 / 3 -> 52。
        const int qoff = 2 + 16 * sub + ((sub >= 2) ? 2 : 0);
        const unsigned short* q = (const unsigned short*)(p + qoff);
        v = dno_dn7c_dot16(q, xv, d);
    }
    // 1 対 = 4 レーンの縮約 (dn7 と同一: xor 1 -> 2 で 4 本が同じ値になる)。
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    // warp 内の 8 グループを 16 -> 8 -> 4 で畳む (レーン 0 が 8 本の和を持つ)。
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 4));
    const int wid = within >> 5;
    if ((tid & 31) == 0) part[r][wid] = v;
    __syncthreads();
    if (tid < rows) {
        const int orow = (int)blockIdx.x * rows + tid;
        if (orow < n_out) {
            float s = part[tid][0];
            for (int i = 1; i < warps; ++i) s = __fadd_rn(s, part[tid][i]);
            out[orow] = s;
        }
    }
}
