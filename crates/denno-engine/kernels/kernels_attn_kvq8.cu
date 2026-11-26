// task 945: decode の full attention を **Q8_0 の KV ミラー** から読む原型。
//
// 背景: decode full attention の K/V ミラーは f32 で持っており、14k 文脈の
// 実形 (kv_dim=512 / full attention 12 層) で約 704 MiB を占める。Q8_0
// (32 値 = f16 スケール 2 B + i8 x 32 = 34 B) にすると 1 行が 544 B になり、
// 同じ行数で 26.6 % になる。
//
// 分割・縮約順・1 key あたりの演算列は `kernels_attn_dec2.cu` の
// `dno_attn_flashdec_t` と **1 命令も変えない** (変わるのは K/V の読み方だけ)。
// よって K/V を逆量子化した f32 を渡したときの出力は同じ値になる。
//
// 設計 (第 2 版との差分だけ):
//   - K/V はグローバルに Q8_0 で置く (行 = kv_dim/32 ブロック x 34 B)。
//   - 協調ロードで shared のタイルへ **逆量子化しながら** 詰める (f32 の
//     shared タイルは第 2 版と同じ = 2 * tile * dh * 4 B)。4 要素 (float4) は
//     必ず同じ 32 値ブロックに入る (要素番号が 4 の倍数、ブロック境界が 32)。
//   - 逆量子化は `x = (f32)q * (f32)d`。d は f16 をビット展開したもの
//     (ホストの `kv_q8::dequant_row` と同じ式)。
//
// 前提 (ホスト側の門 `kv_q8::shape_ok` / `fdt_shape_ok` が保証する):
//   dh は 4 の倍数かつ dh <= DNO_KVQ8_MAXB*128、kv_dim は 32 の倍数、
//   kv_dim = n_kv * dh、smem <= 48 KiB。
//
// 再生成: bash build_ptx.sh attn_kvq8 (PTX は nvcc を持つ側で作る)

#include <stddef.h>
#include <cuda_fp16.h>

#ifndef DNO_KVQ8_MAXB
// 1 lane が 4 要素ずつ担当するので、1 巡で 128 要素。dh <= DNO_KVQ8_MAXB * 128。
#define DNO_KVQ8_MAXB 4
#endif

#define DNO_KVQ8_LOG2E 1.4426950408889634f
#define DNO_KVQ8_BLK 32
#define DNO_KVQ8_BLOCK_BYTES 34

// f16 (LE 2 バイト) -> f32。kernels_exp_iq_v3.cu の task 640 と同じ展開
// (0 / 非正規化数 / inf / NaN を含む全 65536 パターンで __half2float と一致)。
__device__ __forceinline__ float dno_kvq8_f16(const unsigned char *p) {
    const unsigned int h = (unsigned int)p[0] | ((unsigned int)p[1] << 8);
    const unsigned int sign = (h & 0x8000u) << 16;
    const unsigned int ex = (h >> 10) & 0x1fu;
    const unsigned int man = h & 0x3ffu;
    unsigned int bits;
    if (ex == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -14;
            unsigned int m = man;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | ((unsigned int)(e + 127) << 23) | (m << 13);
        }
    } else if (ex == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((ex + 112u) << 23) | (man << 13);
    }
    return __int_as_float(bits);
}

// ブロックの先頭 2 バイト (f16 スケール) と i8 x 4 を f32 x 4 にする。
// `inb` は要素番号のブロック内位置 (0, 4, ..., 28 のいずれか)。
__device__ __forceinline__ float4 dno_kvq8_block4(const unsigned char *p, int inb) {
    const float d = dno_kvq8_f16(p);
    float4 r;
    r.x = d * (float)(signed char)p[2 + inb + 0];
    r.y = d * (float)(signed char)p[2 + inb + 1];
    r.z = d * (float)(signed char)p[2 + inb + 2];
    r.w = d * (float)(signed char)p[2 + inb + 3];
    return r;
}

// decode の 1 トークンぶん attention の部分和 (Q8_0 の KV 版)。
//   q     [heads * dh]          (q head 順、rope 済み)
//   kc/vc [t_total, row_bytes]  (Q8_0・row_bytes = kv_dim/32*34)
//   part  [(n_kv, n_split, group), dh + 2] (先頭 2 要素が m, l)
// grid = (n_split, n_kv) / block = (32 * group) / 動的 smem = 2 * tile * dh * 4 B。
extern "C" __global__ void dno_attn_kvq8_decode(
    const float *__restrict__ q,           // [heads * dh]
    const unsigned char *__restrict__ kc,  // [t_total, row_bytes] Q8_0
    const unsigned char *__restrict__ vc,  // [t_total, row_bytes] Q8_0
    float *__restrict__ part,              // [(n_kv, n_split, group), dh + 2]
    int kv_dim, int t_total, int group, int dh, float scale, int n_split,
    int tile) {
    // [tile * dh] が K、その次の [tile * dh] が V。
    extern __shared__ float sh[];
    float *sk = sh;
    float *sv = sh + (size_t)tile * (size_t)dh;

    const int kh = blockIdx.y;        // kv head
    const int sp = blockIdx.x;        // t の分割
    const int hh = threadIdx.x >> 5;  // この kv head を共有する q head (warp)
    const int lane = threadIdx.x & 31;
    const int kh_off = kh * dh;       // 行内の先頭要素 (32 の倍数)
    const int nthreads = (int)blockDim.x;
    const int dh4 = dh >> 2;                  // 1 行の float4 数 (dh は 4 の倍数)
    const int row_bytes = (kv_dim >> 5) * DNO_KVQ8_BLOCK_BYTES;

    // 固定分割: ホストの `q4_fdec_split` と同じ式 (先頭から chunk 個ずつ)。
    const int chunk = (t_total + n_split - 1) / n_split;
    int jlo = sp * chunk;
    int jhi = jlo + chunk;
    if (jhi > t_total) jhi = t_total;
    if (jlo > t_total) jlo = t_total;

    const int h = kh * group + hh;
    const float *qp = q + (size_t)h * dh;

    // q はレジスタへ 1 回だけ。dh < 128 のときは余った lane を 0 で埋める
    // (0 を掛けるだけなので dot の値は変わらない)。
    float4 qv[DNO_KVQ8_MAXB];
    float4 acc[DNO_KVQ8_MAXB];
#pragma unroll
    for (int b = 0; b < DNO_KVQ8_MAXB; ++b) {
        const int i = b * 128 + lane * 4;
        if (i < dh) {
            qv[b] = *reinterpret_cast<const float4 *>(qp + i);
        } else {
            qv[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        acc[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // online softmax の状態 (warp 内で全 lane が同じ値を持つ)。
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (int base = jlo; base < jhi; base += tile) {
        int n = jhi - base;
        if (n > tile) n = tile;
        // 協調ロード: このタイルの n 行 x dh を float4 で詰める。
        // f は「タイル内の float4 番号」で、row = f / dh4, col4 = f % dh4。
        const int nf4 = n * dh4;
        for (int f = threadIdx.x; f < nf4; f += nthreads) {
            const int row = f / dh4;
            const int c4 = f - row * dh4;
            const int e = kh_off + c4 * 4;  // 行内の要素番号 (4 の倍数)
            const int blk = e >> 5;
            const int inb = e & 31;         // 0, 4, ..., 28 (4 要素が収まる)
            const size_t off = (size_t)(base + row) * (size_t)row_bytes +
                               (size_t)blk * (size_t)DNO_KVQ8_BLOCK_BYTES;
            const float4 kk = dno_kvq8_block4(kc + off, inb);
            const float4 vv = dno_kvq8_block4(vc + off, inb);
            *(reinterpret_cast<float4 *>(sk) + (size_t)f) = kk;
            *(reinterpret_cast<float4 *>(sv) + (size_t)f) = vv;
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float *krow = sk + (size_t)j * (size_t)dh;
            const float *vrow = sv + (size_t)j * (size_t)dh;
            float s_ = 0.0f;
#pragma unroll
            for (int b = 0; b < DNO_KVQ8_MAXB; ++b) {
                const int i = b * 128 + lane * 4;
                if (i < dh) {
                    const float4 kb = *reinterpret_cast<const float4 *>(krow + i);
                    s_ = fmaf(qv[b].x, kb.x, s_);
                    s_ = fmaf(qv[b].y, kb.y, s_);
                    s_ = fmaf(qv[b].z, kb.z, s_);
                    s_ = fmaf(qv[b].w, kb.w, s_);
                }
            }
            // lane 内和を xor 縮約 (全 lane がビット同一の値を受け取る)。
            s_ += __shfl_xor_sync(0xffffffffu, s_, 16);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 8);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 4);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 2);
            s_ += __shfl_xor_sync(0xffffffffu, s_, 1);
            const float sc_ = s_ * scale;
            // warp 内で一様な分岐 (sc も m_run も warp で同じ値)。
            float corr_;
            float p_;
            if (sc_ > m_run) {
                corr_ = exp2f((m_run - sc_) * DNO_KVQ8_LOG2E);
                m_run = sc_;
                p_ = 1.0f;  // exp2f(0) と厳密に同じ
            } else {
                corr_ = 1.0f;
                p_ = exp2f((sc_ - m_run) * DNO_KVQ8_LOG2E);
            }
            l_run = l_run * corr_ + p_;
#pragma unroll
            for (int b = 0; b < DNO_KVQ8_MAXB; ++b) {
                const int i = b * 128 + lane * 4;
                if (i < dh) {
                    const float4 vb = *reinterpret_cast<const float4 *>(vrow + i);
                    acc[b].x = acc[b].x * corr_ + p_ * vb.x;
                    acc[b].y = acc[b].y * corr_ + p_ * vb.y;
                    acc[b].z = acc[b].z * corr_ + p_ * vb.z;
                    acc[b].w = acc[b].w * corr_ + p_ * vb.w;
                }
            }
        }
        __syncthreads();
    }

    // 部分和 (acc は m_run を基準にした未正規化の和)。空 split は m = -FLT_MAX。
    float *pp = part + ((size_t)(kh * n_split + sp) * group + hh) * (size_t)(dh + 2);
    if (lane == 0) {
        pp[0] = m_run;
        pp[1] = l_run;
    }
#pragma unroll
    for (int b = 0; b < DNO_KVQ8_MAXB; ++b) {
        const int i = b * 128 + lane * 4;
        if (i < dh) {
            pp[2 + i + 0] = acc[b].x;
            pp[2 + i + 1] = acc[b].y;
            pp[2 + i + 2] = acc[b].z;
            pp[2 + i + 3] = acc[b].w;
        }
    }
}

// 1 行 (kv_dim 値) を f32 から Q8_0 へ量子化する (device 側)。
//
// decode のデバイス連鎖は今トークンの K/V 行をデバイスにしか持たない (ホストの
// キャッシュは len-1 行まで) ので、最後の 1 行だけはデバイスで量子化する必要が
// ある。ホスト側の `kv_q8::pack_row` と **同じバイト列** を作る:
//   - 32 値ごとの maxabs (fmaxf は丸め無しなので順序に依らない)
//   - d = maxabs / 127 を f16 に丸めた値 (round-to-nearest-even) を scale に使い、
//     量子化も同じ d で割る
//   - q = roundf(x / d) を ±127 にクランプ (roundf は 0 から遠い側へ =
//     Rust の f32::round と同じ)
//   - 1 ブロック = 2 B の f16 + i8 x 32 = 34 B
//
// grid = ceil(nblk / warps_per_block) / block = warps_per_block * 32。
extern "C" __global__ void dno_kvq8_pack_row(
    const float *__restrict__ krow,    // [kv_dim] f32
    const float *__restrict__ vrow,    // [kv_dim] f32
    unsigned char *__restrict__ kdst,  // [kv_dim/32 * 34] Q8_0
    unsigned char *__restrict__ vdst,  // 同上
    int kv_dim) {
    const int nblk = kv_dim >> 5;
    const int warps = (int)(blockDim.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    for (int b = (int)(blockIdx.x * warps + (threadIdx.x >> 5)); b < nblk;
         b += (int)(gridDim.x * warps)) {
        const int e = b * DNO_KVQ8_BLK + lane;
        const float xk = krow[e];
        const float xv = vrow[e];
        float mk = fabsf(xk);
        float mv = fabsf(xv);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, off));
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        }
        const float dk = (mk > 0.0f) ? mk / 127.0f : 0.0f;
        const float dv = (mv > 0.0f) ? mv / 127.0f : 0.0f;
        const __half hk = __float2half_rn(dk);
        const __half hv = __float2half_rn(dv);
        const float fk = __half2float(hk);
        const float fv = __half2float(hv);
        const float ik = (fk > 0.0f) ? 1.0f / fk : 0.0f;
        const float iv = (fv > 0.0f) ? 1.0f / fv : 0.0f;
        const unsigned char qk =
            (unsigned char)(signed char)fminf(fmaxf(roundf(xk * ik), -127.0f), 127.0f);
        const unsigned char qv =
            (unsigned char)(signed char)fminf(fmaxf(roundf(xv * iv), -127.0f), 127.0f);
        const size_t o = (size_t)b * (size_t)DNO_KVQ8_BLOCK_BYTES;
        kdst[o + 2 + lane] = qk;
        vdst[o + 2 + lane] = qv;
        if (lane == 0) {
            const unsigned short bk = __half_as_ushort(hk);
            const unsigned short bv = __half_as_ushort(hv);
            kdst[o + 0] = (unsigned char)(bk & 0xffu);
            kdst[o + 1] = (unsigned char)(bk >> 8);
            vdst[o + 0] = (unsigned char)(bv & 0xffu);
            vdst[o + 1] = (unsigned char)(bv >> 8);
        }
    }
}
