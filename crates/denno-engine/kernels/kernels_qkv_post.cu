// task 860: full attention decode の Q/K 正規化 + RoPE + KV キャッシュ追記の融合。
//
// 背景: 現行は 1 層あたり
//   (1) `dno_dec_qknorm_rope` (kernels_dec_dev.ptx) を撃って q/gate/k と
//       kv_out (k 行 + v 行) を作り、
//   (2) ホストが `mirror_append` で K/V の 1 行を D2D 2 本でミラーへ写す。
// この 2 段目は起動 2 本 (D2D) と `mirror_book` のホスト仕事 (~0.5 us/層) を
// 食う。K/V の値は (1) で確定しているので、(1) のカーネルから直接ミラーの
// 行へ書けば 2 段目が消える (D2D 2 本 → 0 本、起動 1 本削減)。
//
// 数値: `dno_dec_qknorm_rope` と**同じ式・同じ丸め**。差分は書き込み先だけ
// (q_out / gate_out / k_out / kv_out に加えて、K 行を dst_k_row、V 行を
// dst_v_row へも書く)。したがって unfused 経路とビット一致する。
// - RMS の二乗和は thread 0 が `i = 0..dh-1` の逐次順 (qknorm_rows_inplace と
//   同じ順)。
// - rope の cos/sin はホストが作った表をそのまま受け取る (デバイスの
//   powf/cosf/sinf は glibc とビット一致しないため)。
// - -fmad=false で作る (build_ptx.sh の qkv_post)。

#include <cstdint>

// ---- q/k の head 単位 RMS 正規化 + 部分 rope + KV 行の直書き ----------------
//
// 1 block = 1 head。blockIdx.x < heads は q (qkv の [h*2*dh, h*2*dh+dh))、
// それ以降は k (qkv の [qg_dim + kh*dh, ...))。
// q の gate (qkv の [h*2*dh+dh, ...)) は正規化せず gate_out へ素通しする。
//
// dst_k_row / dst_v_row は KV ミラーの**このトークンの行の先頭** (ホストが
// `(len - 1) * kv_dim * 4` を足したポインタを渡す)。ミラーは K と V が別の
// バッファなので、どちらも `kh * dh + i` に書く (kv_out の
// [K | V] 並びとは違う)。
//
// cs はホストが作った cos/sin の表 (`cs.v[2*j] = cos`, `cs.v[2*j+1] = sin`、
// j = 0..n_rot/2-1)。値渡しの struct にしてある: ポインタ引数だと 1 ステップ
// ごとの H2D が要る (既存 `DnoRopeCs` と同じ形・同じ上限 128 対)。
struct DnoRopeCsKv {
    float v[128];
};

extern "C" __global__ void dno_dec_qknorm_rope_kv(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ k_out,
    float* __restrict__ kv_out,
    float* __restrict__ dst_k_row,
    float* __restrict__ dst_v_row,
    const float* __restrict__ wq,
    const float* __restrict__ wk,
    DnoRopeCsKv cs,
    int heads,
    int kv_heads,
    int dh,
    int n_rot,
    int qg_dim,
    int kv_dim,
    float eps) {
    extern __shared__ float sh[];
    float* sn = sh + dh;
    const int bx = blockIdx.x;
    const bool is_q = bx < heads;
    const int kh = bx - heads;
    const float* seg;
    const float* w;
    float* out;
    if (is_q) {
        seg = qkv + (size_t)bx * (size_t)(2 * dh);
        w = wq;
        out = q_out + (size_t)bx * (size_t)dh;
    } else {
        seg = qkv + (size_t)qg_dim + (size_t)kh * (size_t)dh;
        w = wk;
        out = k_out + (size_t)kh * (size_t)dh;
    }
    for (int i = threadIdx.x; i < dh; i += blockDim.x) sh[i] = seg[i];
    __syncthreads();
    // 二乗和は thread 0 が逐次 (CPU と同じ順)。
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        float ss = 0.0f;
        for (int i = 0; i < dh; ++i) ss = __fadd_rn(ss, __fmul_rn(sh[i], sh[i]));
        ss = __fdiv_rn(ss, (float)dh);
        s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, eps)));
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        sn[i] = __fmul_rn(__fmul_rn(sh[i], inv), w[i]);
    }
    __syncthreads();
    const int half = n_rot >> 1;
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        float v = sn[i];
        if (i < half) {
            const float c = cs.v[2 * i];
            const float s = cs.v[2 * i + 1];
            v = __fsub_rn(__fmul_rn(sn[i], c), __fmul_rn(sn[i + half], s));
        } else if (i < n_rot) {
            const int j = i - half;
            const float c = cs.v[2 * j];
            const float s = cs.v[2 * j + 1];
            v = __fadd_rn(__fmul_rn(sn[j], s), __fmul_rn(sn[i], c));
        }
        out[i] = v;
        if (!is_q) {
            const size_t o = (size_t)kh * (size_t)dh + (size_t)i;
            kv_out[o] = v;
            // KV キャッシュ (ミラー) のこのトークンの行へ直接書く。
            dst_k_row[o] = v;
        }
    }
    if (is_q) {
        for (int i = threadIdx.x; i < dh; i += blockDim.x) {
            gate_out[(size_t)bx * (size_t)dh + i] = seg[dh + i];
        }
    } else {
        const float* vsrc =
            qkv + (size_t)qg_dim + (size_t)kv_dim + (size_t)kh * (size_t)dh;
        const size_t voff = (size_t)kv_dim + (size_t)kh * (size_t)dh;
        float* vdst = kv_out + voff;
        // V のミラー行は K とは別バッファなので、行内の位置は K と同じ
        // `kh * dh + i` (voff は kv_out の [K | V] 並び用)。
        for (int i = threadIdx.x; i < dh; i += blockDim.x) {
            const float v = vsrc[i];
            vdst[i] = v;
            dst_v_row[(size_t)kh * (size_t)dh + (size_t)i] = v;
        }
    }
}
