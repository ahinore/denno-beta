// task 3510: decode の GDN 連鎖 (conv + scan + gated norm) を 1 起動で回し、
// **列 (dv) を nsplit 個のブロックへ割って** 48 本だったグリッドを nv*nsplit に増やす版。
//
// なぜ要るか (lab t3505b の `[dec-kprof-avg] gdn`、既定モデル flash-next-UD-IQ3_XXS、
// 1 層 1 トークン): 段 wall 82.4 us / kern 65-68 us の内訳は
//   qkv GEMV (dn8) 34.7 / out GEMV (dn7) 14.0 / scan sig3 11.7 / ba matvec 7.1。
// scan は ncu (t2140a) で **grid (48,1,1) = 170 SM の 0.28 wave**、DRAM 14.9%、
// no-eligible 84.7%、shared の余分 wavefront 67.8% (4.2-way conflict) だった。
// 48 ブロックしか無いので SM が 122 個遊び、1 SM あたりの shared 帯域が
// ボトルネックになる。P592 は「同じ 48 ブロックでレーンを増やす」方向が負けたことを
// 示している (barrier の参加 warp だけが増える) ので、この版は **ブロックを増やす**。
//
// ブロックを増やすと gated RMS norm (1 ヘッド 128 列の二乗和) がブロックを跨ぐ。
// ここは原子加算で足し込むと **足す順が実行ごとに変わって非決定的**になるので、
// 部分和は `part[h*nsplit+sub]` に**スロットを分けて書き**、最後に着いたブロック
// (atomicAdd した整数が nsplit-1 を返したブロック) が **sub 昇順**に足して
// スケールを決め、そのブロックが全 dv 列の正規化と y の書き込みをまとめて行う。
// 整数カウンタは最後のブロックが 0 に戻す (トークンはストリーム順で直列なので安全)。
// **待ち合わせ (spin) はしない**ので、ブロックが常駐しなくてもデッドロックしない。
//
// 値: 加算順は第 3 版と同一ではない (q/k の二乗和はブロック内の木、norm の和は
// 部分和の sub 昇順)。速度優先のタスク指示 (2026-11-03) に従い、md5 は変わりうる。
// 決定性は保つ (順序は固定)。1 列 4 レーン・状態 S の持ち方・delta ルールの
// 演算列は第 3 版の写し。
//
// 前提 (ホスト側 `gdn_chain3_plan` が門番): n == 1 (decode) / dk == dv == 128 /
//   d_conv == 4 / cs == 3 / dv % nsplit == 0 / nsplit in {1,2,4} /
//   block = 4*(dv/nsplit) in [128, 512]。
//
// PTX (このコンテナには nvcc が無いので lab / denno-gpu 側で作る):
//   nvcc -ptx -arch=compute_75 -fmad=false -O3 kernels_gdn_chain3.cu -o kernels_gdn_chain3.ptx
// まとめて作るなら `kernels/build_ptx.sh gdn_chain3`。
// 引数は 26 本 (scan3 の 23 本 + nsplit, part, cnt)。

#define DNO_C3_NS 32  // 1 レーンが持つ状態の行数 (dk / 4)

// 同じ列の 4 レーン (幅 4) の合計。lane 0 の値だけが使われる。
__device__ __forceinline__ float dno_c3_quad_sum(float v)
{
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 1, 4));
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 2, 4));
    return v;
}

extern "C" __global__ void __launch_bounds__(512, 1) dno_gdn_chain_v3(
    const float* __restrict__ qkv,   // [1, conv_dim]
    const float* __restrict__ z,     // [1, value_dim]
    const float* __restrict__ beta,  // [1, nv]
    const float* __restrict__ alpha, // [1, nv]
    const float* __restrict__ conv_st_in,  // [conv_dim, cs]
    const float* __restrict__ ssm_in,      // [nv, dk, dv]
    const float* __restrict__ wconv, // [conv_dim, d_conv]
    const float* __restrict__ wa,    // [nv] (負値)
    const float* __restrict__ wdt,   // [nv]
    const float* __restrict__ wnorm, // [dv]
    float* __restrict__ y_out,       // [1, value_dim]
    float* __restrict__ conv_st_out, // [conv_dim, cs]
    float* __restrict__ ssm_out,     // [nv, dk, dv]
    int n, int nk, int nv, int dk, int dv, int conv_dim, int d_conv, int cs,
    float eps, float q_scale, int nsplit,
    float* __restrict__ part,  // [nv, nsplit]
    int* __restrict__ cnt)     // [nv] (0 で初期化済み)
{
    (void)n;         // ホストが n == 1 を保証する
    (void)conv_dim;  // 添字は qch/kch/vch で直接組む
    const int h = blockIdx.x / nsplit;      // v-head
    const int sub = blockIdx.x - h * nsplit; // このブロックが持つ列の区間
    const int cpb = dv / nsplit;            // 1 ブロックの列数
    const int kh = h % nk;
    const int kd_total = nk * dk;
    const int vd = nv * dv;
    const int t = (int)threadIdx.x;         // 0 .. 4*cpb-1
    const int cl = t >> 2;                  // ブロック内の列
    const int lane = t & 3;                 // 0..3 (同じ列の 4 レーン)
    const int c = sub * cpb + cl;           // 全体の列
    const int nw = (int)(blockDim.x >> 5);  // ブロックの warp 数

    extern __shared__ float sh[];
    // layout: q_sh[4][dk+1] | k_sh[4][dk+1] | o_sh[cpb] | sc[5] | sums[2*nw]
    // q/k は **レーンごとに複製**して stride を dk+1 にする。bank は
    // (lane*(dk+1) + r) mod 32 = (lane + r) mod 32 なので quad の 4 レーンが
    // 必ず別 bank に当たる (第 3 版の 4.2-way conflict を消す。P2140 §2 と同じ)。
    const int qstride = dk + 1;
    float* q_sh = sh;
    float* k_sh = sh + 4 * qstride;
    float* o_sh = sh + 8 * qstride;
    float* sc = o_sh + cpb;
    float* sq_w = sc + 5;

    // ---- 状態 S を先頭で全読み (in == out の in-place を許す) ---------------
    float S[DNO_C3_NS];
#pragma unroll
    for (int i = 0; i < DNO_C3_NS; ++i) {
        const int r = lane * DNO_C3_NS + i;
        S[i] = ssm_in[((long long)h * dk + r) * dv + c];
    }

    // ---- 1. causal depthwise conv + SiLU -----------------------------------
    // q/k は **ヘッドの全 dk チャネル**が要る (delta ルールが q[r]/k[r] を
    // 全 r で読む) ので、各ブロックは m = 0..nsplit-1 の全列を回る。v と状態の
    // 書き戻しは自分の区間 (m == sub) だけ。4 レーンは同じ列を重複して計算し、
    // 自分の複製へ書く (重複はごく小さい)。
    float vreg = 0.0f;
    for (int m = 0; m < nsplit; ++m) {
        const int cc = cl + m * cpb;
        const int qch = kh * dk + cc;
        const int kch = kd_total + kh * dk + cc;
        const int vch = 2 * kd_total + h * dv + cc;
        const float xq = qkv[qch];
        const float xk = qkv[kch];
        float wq[4], wk[4], inq[3], ink[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wq[j] = wconv[qch * d_conv + j];
            wk[j] = wconv[kch * d_conv + j];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            inq[j] = conv_st_in[qch * cs + j];
            ink[j] = conv_st_in[kch * cs + j];
        }
        const float accq =
            wq[0] * inq[0] + wq[1] * inq[1] + wq[2] * inq[2] + wq[3] * xq;
        const float acck =
            wk[0] * ink[0] + wk[1] * ink[1] + wk[2] * ink[2] + wk[3] * xk;
        q_sh[lane * qstride + cc] = accq / (1.0f + expf(-accq));
        k_sh[lane * qstride + cc] = acck / (1.0f + expf(-acck));
        if (m == sub) {
            const float xv = qkv[vch];
            float wv[4], inv[3];
#pragma unroll
            for (int j = 0; j < 4; ++j) wv[j] = wconv[vch * d_conv + j];
#pragma unroll
            for (int j = 0; j < 3; ++j) inv[j] = conv_st_in[vch * cs + j];
            const float accv =
                wv[0] * inv[0] + wv[1] * inv[1] + wv[2] * inv[2] + wv[3] * xv;
            vreg = accv / (1.0f + expf(-accv));
            if (lane == 0) {
                conv_st_out[qch * cs + 0] = inq[1];
                conv_st_out[qch * cs + 1] = inq[2];
                conv_st_out[qch * cs + 2] = xq;
                conv_st_out[kch * cs + 0] = ink[1];
                conv_st_out[kch * cs + 1] = ink[2];
                conv_st_out[kch * cs + 2] = xk;
                conv_st_out[vch * cs + 0] = inv[1];
                conv_st_out[vch * cs + 1] = inv[2];
                conv_st_out[vch * cs + 2] = xv;
            }
        }
    }
    __syncthreads();

    // ---- 2. q/k の L2 スケール (ブロック内の木) + decay/beta ---------------
    // 第 3 版は 1 スレッドの逐次和だった。ここはブロックの dk スレッドで
    // 分担し、warp 木 -> warp id 昇順の木で畳む (順序は固定 = 決定的)。
    float sq = 0.0f, sk = 0.0f;
    if (t < dk) {
        const float a = q_sh[t];
        const float b2 = k_sh[t];
        sq = __fmul_rn(a, a);
        sk = __fmul_rn(b2, b2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq = __fadd_rn(sq, __shfl_down_sync(0xffffffffu, sq, off));
        sk = __fadd_rn(sk, __shfl_down_sync(0xffffffffu, sk, off));
    }
    if ((t & 31) == 0) {
        sq_w[t >> 5] = sq;
        sq_w[nw + (t >> 5)] = sk;
    }
    __syncthreads();
    if (t == 0) {
        float a = sq_w[0], b2 = sq_w[nw];
        for (int i = 1; i < nw; ++i) {
            a = __fadd_rn(a, sq_w[i]);
            b2 = __fadd_rn(b2, sq_w[nw + i]);
        }
        sc[0] = 1.0f / sqrtf(a + eps);
        sc[1] = 1.0f / sqrtf(b2 + eps);
        const float al = alpha[h] + wdt[h];
        const float sp = (al > 20.0f) ? al : logf(1.0f + expf(al));
        sc[2] = expf(wa[h] * sp);
        const float bt = beta[h];
        sc[3] = 1.0f / (1.0f + expf(-bt));
    }
    __syncthreads();

    // ---- 3. デルタルール (列ごとに完結・4 レーンで分担) --------------------
    const float qs = __fmul_rn(sc[0], q_scale);
    const float ks = sc[1];
    const float eg = sc[2];
    const float bs = sc[3];
    const float* kq = k_sh + lane * qstride;
    const float* qq = q_sh + lane * qstride;
    float p = 0.0f; // Σ_r k[r] * S[r][c] のレーン分担
#pragma unroll
    for (int i = 0; i < DNO_C3_NS; ++i) {
        const int r = lane * DNO_C3_NS + i;
        S[i] = __fmul_rn(S[i], eg); // S ← S * exp(g)
        p = __fadd_rn(p, __fmul_rn(__fmul_rn(kq[r], ks), S[i]));
    }
    p = dno_c3_quad_sum(p);
    float dlt = 0.0f;
    if (lane == 0) {
        dlt = __fmul_rn(bs, __fsub_rn(vreg, p)); // d[c] = beta * (v[c] - sk[c])
    }
    dlt = __shfl_sync(0xffffffffu, dlt, 0, 4);
    float o = 0.0f; // Σ_r q[r] * S[r][c] のレーン分担
#pragma unroll
    for (int i = 0; i < DNO_C3_NS; ++i) {
        const int r = lane * DNO_C3_NS + i;
        S[i] = __fadd_rn(S[i], __fmul_rn(__fmul_rn(kq[r], ks), dlt));
        o = __fadd_rn(o, __fmul_rn(__fmul_rn(qq[r], qs), S[i]));
    }
    o = dno_c3_quad_sum(o);

    // ---- 4. o を書く (正規化前) + このブロックの二乗和 ----------------------
    if (lane == 0) {
        const long long zo = (long long)h * dv + c;
        y_out[zo] = o;
        o_sh[cl] = o;
    }
    __syncthreads();
    float p2 = 0.0f;
    if (t < cpb) {
        const float v2 = o_sh[t];
        p2 = __fmul_rn(v2, v2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        p2 = __fadd_rn(p2, __shfl_down_sync(0xffffffffu, p2, off));
    }
    if ((t & 31) == 0) sq_w[t >> 5] = p2;
    __syncthreads();
    if (t == 0) {
        float a = sq_w[0];
        for (int i = 1; i < nw; ++i) a = __fadd_rn(a, sq_w[i]);
        part[h * nsplit + sub] = a;
    }
    __threadfence();

    // ---- 5. 最後に着いたブロックが全列を正規化する -------------------------
    __shared__ int is_last;
    if (t == 0) {
        is_last = (atomicAdd(&cnt[h], 1) == nsplit - 1) ? 1 : 0;
    }
    __syncthreads();
    if (is_last) {
        __threadfence();
        if (t == 0) {
            float s = 0.0f;
            for (int i = 0; i < nsplit; ++i) {
                s = __fadd_rn(s, part[h * nsplit + i]);
            }
            sc[4] = 1.0f / sqrtf(s / (float)dv + eps);
            cnt[h] = 0; // 次のトークンのために戻す (ストリーム順で直列)
        }
        __syncthreads();
        const float scl = sc[4];
        for (int cc = t; cc < dv; cc += (int)blockDim.x) {
            const long long zo = (long long)h * dv + cc;
            // 他ブロックが書いた y を L1 の古い線から読まないように L2 から取る。
            const float ov = __ldcg(y_out + zo);
            const float zv = z[zo];
            y_out[zo] = ov * scl * wnorm[cc] * (1.0f / (1.0f + expf(-zv)));
        }
    }

    // ---- 6. 状態の書き戻し -------------------------------------------------
#pragma unroll
    for (int i = 0; i < DNO_C3_NS; ++i) {
        const int r = lane * DNO_C3_NS + i;
        ssm_out[((long long)h * dk + r) * dv + c] = S[i];
    }
}
