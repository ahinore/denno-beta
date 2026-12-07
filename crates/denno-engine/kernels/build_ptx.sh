#!/usr/bin/env bash
# denno の CUDA カーネル (.cu) を PTX に落とす。
#
# このコンテナには nvcc / ptxas が無いので、**実行は denno-gpu 側**で行う
# (PTX の再生成はメインセッション / オペレーターの担当)。
#
# 使い方 (このリポジトリは .sh を 100644 で持つので `bash` で呼ぶ):
#   bash build_ptx.sh              # kernels_moe_v3 だけ (既定)
#   bash build_ptx.sh moe_v3       # 同上
#   bash build_ptx.sh moe_v3 moe   # 指定したものだけ
#   bash build_ptx.sh all          # 全部 (bit-exact 経路も作り直す。差分を見てから commit)
#   bash build_ptx.sh --list       # 対象の一覧
#
# -fmad はカーネルごとに違う。**bit-exact 契約のカーネルは -fmad=false が必須**
# (FMA 融合が入ると CPU の逐次加算とビット一致しなくなる)。kernels_gemm*.cu は
# 契約外 (prefill のバッチ GEMM) なので既定の FMA ありでコンパイルする。
# kernels_moe_v3.cu は v2 と意図的にビット不一致 (4 レーン分割) だが、dequant の
# 演算列を v2 と揃えるため -fmad=false で作る。
#
# アーキは既存の PTX と同じ compute_75 (JIT で実機の arch に落ちる)。
# 変えたいときは DENNO_PTX_ARCH=compute_120 など。
#
# 終了コード: 0 = 生成した / 2 = 引数が不正 / 127 = nvcc が無い。
set -euo pipefail
cd "$(dirname "$0")"

ARCH="${DENNO_PTX_ARCH:-compute_75}"
targets_all=(
    gdn_chain3
    attn_dec7
    dec_argmax
    mix_mcol
    moe_fuse
    int8
    elem
    gdn
    gdn_pf
    moe
    moe_batch
    moe_v2
    gemm
    gemm_grouped
    moe_v3
    moe_v4
    moe_fp16
    exp_iq
    exp_iq_v2
    exp_iq_pf
    exp_mt
    pf
    attn_dec
    gemm_tc
    gemm_tc2
    gemm_tc3
    gemm_tc_i8
    dec_dev
    pf2
    pf3
    gemm_sn
    gemm_sn2
    gemm_sn3
    attn_pf2
    attn_pf3
    moe_v5
    mix_dev
    gdn_scan2
    dec_epi
    mix_pf
    gdn_pf2
    mix_inj
    mix_split
    mix_inj2
    moe_v5_q5k
    mix_dev2
    mix_up
    mix_down
    mix_upmix
    steer
    gemm_ba2
    gemm_ba225
    router225
    gdn_pf3
    gdn_pf_wy
    gdn_pf_wy4
    exp_iq_tc
    exp_iq_tc8
    exp_iq_tc8q
    exp_iq_tc8q2
    exp_iq_tc8q3
    exp_iq_v3
    exp_iq_lut
    mix_dev3
    seg_k
    exp_k_pf
    exp_k_tc
    exp_iq_ld2
    mix_inj3
    exp_iq_dn2
    mix_upmix_q8
    mix_dn5
    mix_dn6
    gdn_pf_wy5
    gdn_pf_wy6
    gdn_pf_wy6p
    gdn_pf_wy7
    gdn_pf_wy7q
    mix_dn7
    mix_up4
    attn_dec2
    pf_elem
    attn_dec4
    pf_ple
    attn_pf4
    mix_dn8
    attn_dec5
    sh_gu
    gdn_scan3
    qkv_post
    attn_dec6
    attn_kvq8
    gdn_dec_v2
    gdn_pf_c64
    mix_sk
    mix_fuse
    gdn_norm2
    gdn_pre2
    attn_pf5
    attn_pf6
    attn_pf7
    attn_pf9
    mix_tcsk
    sh_gu2
    mix_dn7c
    mix_nongemm
    gdn_pre2_split
)

# 名前 -> "ソース|fmad[|arch]" (fmad: nofmad = -fmad=false / fmad = 既定。
# arch を書いたときはその target だけ $ARCH を上書きする)。未知は 1。
spec() {
    case "$1" in
        # task 2435: MTP 検証の m 列 (2..4) Q8_0 GEMV。1 列ぶんの演算列は dn8 と
        # 同一 (4 アキュムレータ / 対の昇順 1 本) なので -fmad=false。
        mix_mcol)     echo "kernels_mix_mcol.cu|nofmad" ;;
        int8)         echo "kernels_int8.cu|nofmad" ;;
        # task 1650: デバイス側 greedy argmax (logits の 1 MB D2H を 4 B にする)。
        # 比較と木だけで丸め演算が無いので -fmad=false (値の比較のみ)。
        dec_argmax)   echo "kernels_dec_argmax.cu|nofmad" ;;
        elem)         echo "kernels_elem.cu|nofmad" ;;
        gdn)          echo "gdn.cu|nofmad" ;;
        moe)          echo "kernels_moe.cu|nofmad" ;;
        moe_batch)    echo "kernels_moe_batch.cu|nofmad" ;;
        moe_v2)       echo "kernels_moe_v2.cu|nofmad" ;;
        moe_v3)       echo "kernels_moe_v3.cu|nofmad" ;;
        # task 177: v3 のレーン数を可変にした版 (decode GDN の GEMV 用)。
        # データの読み方と dequant の演算列は v3 と同一なので -fmad=false。
        moe_v4)       echo "kernels_moe_v4.cu|nofmad" ;;
        moe_fp16)     echo "kernels_moe_fp16.cu|nofmad" ;;
        # task 144: IQ 系 (IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q2_0) の
        # expert GEMV。数値契約は CPU とビット一致ではない (1 行を 32 レーンで
        # 分割して足す) ので FMA を許可する。
        exp_iq)       echo "kernels_exp_iq.cu|fmad" ;;
        # task 190: IQ expert GEMV の v2 (v5 の手法: ベクタロード / 次ブロックの
        # 先読み / アキュムレータ 4 本 / 表を shared へ)。数値契約は v1 と同じ
        # (CPU とビット一致しない。v1 とも合計順が違う) なので FMA を許可する。
        exp_iq_v2)    echo "kernels_exp_iq_v2.cu|fmad" ;;
        # task 148: prefill の m 行 expert GEMV。decode と同じくビット一致契約では
        # ない (1 行を 32 レーンで分割) ので FMA を許可する。
        exp_iq_pf)    echo "kernels_exp_iq_pf.cu|fmad" ;;
        # task 3025: 多トークン expert の重複除去。1 行の演算列は exp_iq_pf と
        # 同一 (1 本のアキュムレータ + j 昇順) なので **同じく fmad** で作る。
        exp_mt)       echo "kernels_exp_mt.cu|fmad" ;;
        # task 250: prefill の expert グループを tensor core (bf16 mma) で回す
        # grouped GEMM。gate/up は 2 枚同時にデコードして silu 積まで書く。
        # 数値契約は無し (bf16 に丸める) ので FMA 可。bf16 の mma は compute_80
        # 以降なので、この target だけ arch を上げる (gemm_tc2 と同じ compute_90)。
        exp_iq_tc)    echo "kernels_exp_iq_tc.cu|fmad|compute_90" ;;
        # task 3861: 同じ grouped expert GEMM の **int8 tensor core** 版
        # (mma.m16n8k32 s8、128 トークン x 64 行)。int8 の mma は sm_80 以降
        # なので arch は exp_iq_tc と同じ compute_90。
        exp_iq_tc8)   echo "kernels_exp_iq_tc8.cu|fmad|compute_90" ;;
        # task 3946: tc8 版から活性の量子化を出力タイルのブロックの外へ出した版。
        # 量子化の数学は tc8 と同じ (出力はビット一致) なので FMA 可。
        exp_iq_tc8q)  echo "kernels_exp_iq_tc8q.cu|fmad|compute_90" ;;
        # task 4106: tc8q 版の smem の bank 衝突を消し (行の 16 B 入れ替え)、
        # gu の epilogue を 32 列ブロックで閉じた版。mma の断片・積の順・
        # 量子化は tc8q と同一なので出力はビット一致。register 上限の違う
        # gu を 2 組持つ (ホストが DENNO_PF_TC8Q2 の値で選ぶ)。
        exp_iq_tc8q2) echo "kernels_exp_iq_tc8q2.cu|fmad|compute_90" ;;
        # task 4261: tc8q2 の gu (IQ2_S) だけ、重みの生ブロックを cp.async で
        # smem へ先読みしてから smem 上でデコードする版。mma の断片・積の順・
        # 量子化は tc8q2 と同一なので出力はビット一致。
        exp_iq_tc8q3) echo "kernels_exp_iq_tc8q3.cu|fmad|compute_90" ;;
        # task 416: 同じ形の **K 系** (Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0) 版。
        # 数値契約は無し (bf16 に丸める) ので FMA 可。bf16 の mma なので
        # compute_90 (IQ 版と同じ)。
        exp_k_tc)     echo "kernels_exp_k_tc.cu|fmad|compute_90" ;;
        # task 278: K 系 (Q4_K / Q5_K / Q5_1 / Q8_0) の層一括 expert GEMV を
        # 1 行 = 1 warp で回す版。数値契約は CPU とビット一致しない (丸め順が
        # 変わる) ので FMA を許可する。決定的ではある (木の形が固定)。
        seg_k)        echo "kernels_seg_k.cu|fmad" ;;
        # task 309: K 系 (Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0) の prefill m 行
        # expert GEMV。数値契約は無い (1 行を 32 レーンで分割) ので FMA を許可する。
        exp_k_pf)     echo "kernels_exp_k_pf.cu|fmad" ;;
        # task 275: IQ2_S / IQ3_S のグリッド表を詰めた版 (IQ2_S は 2 bit x 8、
        # IQ3_S は下位 32 bit だけ)。表の値も積の順も v2 と同じなので FMA を許可する。
        exp_iq_v3)    echo "kernels_exp_iq_v3.cu|fmad" ;;
        # task 940: IQ3_XXS / IQ3_S の LUT 版。ksigns をレジスタ + shuffle に、
        # IQ3_S の格子を 4 bit 詰めの u16 にする。表の値も積の順も v2 / v3 と
        # 同じ (出力はビット一致) ので FMA を許可する。
        exp_iq_lut)   echo "kernels_exp_iq_lut.cu|fmad" ;;
        # task 3645: IQ2_S / IQ3_XXS / IQ3_S の decode GEMV を、ブロック 1 個を
        # warp 全体で 1 語 / レーンずつ協調読みする版 (次の x も 1 ブロック先読み)。
        # 表の値も積の順も v2 と同じ (出力はビット一致) ので FMA を許可する。
        exp_iq_ld2)   echo "kernels_exp_iq_ld2.cu|fmad" ;;
        # task 4080: IQ4_NL の down を 2 行 / warp で回す版 (8 レーン / 32 要素
        # ブロック、1 レーン 4 要素)。積和は 4 アキュムレータ + warp の木で、
        # 足す順が既存と変わる (ビット一致はしない)。FMA を許可する。
        exp_iq_dn2)   echo "kernels_exp_iq_dn2.cu|fmad" ;;
        # task 3720: decode MoE の融合 (gate+up+silu を 1 発 / down+重み付き和 を
        # 1 発)。1 行の積和と和の順は exp_iq_ld2 と dec_epi の写しなので、
        # **ld2 と同じく FMA を許可する** (同じ式から同じ融合が選ばれるように)。
        moe_fuse)     echo "kernels_moe_fuse.cu|fmad" ;;
        # task 275: decode の hc mix で、down の epilogue に inject の内積を足した版。
        # 正規化・down・inject はどれも 1 演算 1 丸め (明示 __*_rn) なので -fmad=false。
        mix_dev3)     echo "kernels_mix_dev3.cu|nofmad" ;;
        # task 327: decode の hc mix の down + inject を 1 起動にしつつ、inject を
        # 追加ブロック (grid = n + hc) で回す版。演算は mix_dev3 と同じ (明示 __*_rn)。
        mix_inj3)     echo "kernels_mix_inj3.cu|nofmad" ;;
        # task 154: prefill の hc mix / combine の要素カーネル。CPU 参照と 1 演算
        # 1 丸めを合わせるため -fmad=false で作る (明示 __*_rn のみ)。
        pf)           echo "kernels_pf.cu|nofmad" ;;
        # task 160: decode の flash decoding (split-K・GQA まとめ読み)。
        # attention の緩和枠 (P17g) なので FMA は許可しない: 既存の attention
        # カーネル (elem) と同じ -fmad=false で丸めを揃え、A/B の差を
        # 「どこを読むか」だけにする。
        attn_dec)     echo "kernels_attn_dec.cu|nofmad" ;;
        # task 448: decode の flash decoding 第 2 版 (K/V を shared のタイルへ
        # 協調ロードし、1 key の演算列は v1 と同一)。値も v1 と同じにしたいので
        # -fmad=false (v1 と同じ丸め)。
        attn_dec2)    echo "kernels_attn_dec2.cu|nofmad" ;;
        # task 457: prefill hc mix の要素カーネル第 2 版 (norm の二乗和を block で
        # 分担 / mixed の sigmoid を __expf に)。norm は 1 演算 1 丸めのまま縮約の
        # 木だけ変える。mixed は exp が f32 近似になる (2 ULP 程度) ので -fmad は
        # 既定 (明示 intrinsic は融合されない)。
        pf_elem)      echo "kernels_pf_elem.cu|fmad" ;;
        # task 460: combine (部分和の縮約) と出力ゲートを 1 起動にまとめた版。
        # 縮約順もゲートの演算列も既存と同一にしたいので -fmad=false。
        attn_dec4)    echo "kernels_attn_dec4.cu|nofmad" ;;
        # task 520: flash decoding 第 3 版 (2 key 同時)。第 2 版と 1 key あたりの
        # 演算列が同一で、値はビット一致 (-fmad=false が必須。乗算の省略が
        # 「1.0 を掛ける」と厳密に同じ値になるのは FMA 融合が無いときだけ)。
        attn_dec5)    echo "kernels_attn_dec5.cu|nofmad" ;;
        # task 945: decode full attention の KV を Q8_0 で読む原型。
        # 値は「K/V を Q8_0 に量子化した f32」で計算する (演算列は attn_dec2 の
        # dno_attn_flashdec_t と同一) ので -fmad=false を揃える。
        attn_kvq8)    echo "kernels_attn_kvq8.cu|nofmad" ;;
        # task 461: prefill の PLE 注入 (gate / conv+silu) をデバイスで回す 2 本。
        # 1 演算 1 丸め (明示 __*_rn) なので -fmad=false。
        pf_ple)       echo "kernels_pf_ple.cu|nofmad" ;;
        gemm)         echo "kernels_gemm.cu|fmad" ;;
        gemm_grouped) echo "kernels_gemm_grouped.cu|fmad" ;;
        # task 169: prefill の射影を BF16 の tensor core (wmma) で回す。
        # bf16 の mma は compute_80 以降にしか無いので、この target だけ arch を
        # 上げる (PTX は前方互換なので sm_120 で JIT される)。数値契約は無し
        # (prefill の射影はビット一致契約の外)。
        gemm_tc)      echo "kernels_gemm_tc.cu|fmad|compute_90" ;;
        # task 179: decode の full attention 1 層をデバイスで閉じる (q/k 正規化 +
        # rope + gate 取り出し + 出力ゲート)。CPU と 1 演算 1 丸めを合わせるため
        # -fmad=false (明示 __*_rn のみ)。
        dec_dev)      echo "kernels_dec_dev.cu|nofmad" ;;
        # task 173: prefill の GDN スキャン (状態レジスタ常駐 + 4 レーン分割)。
        # 丸めは要素ごとに既存カーネルと同一にしたいので -fmad=false。
        # bf16 を使う予定は無いが、gemm_tc と同じ arch に揃えておく
        # (compute_75 でも動くが、lab の JIT 差を作らない)。
        gdn_pf)       echo "kernels_gdn_pf.cu|nofmad|compute_90" ;;
        # task 172: prefill の full attention 後処理 (per-head RMSNorm + partial
        # NeoX rope / 出力ゲート)。CPU 参照と 1 演算 1 丸めを合わせるため
        # -fmad=false で作る (明示 __*_rn のみ。expf だけは CUDA の libm)。
        pf2)          echo "kernels_pf2.cu|nofmad" ;;
        # task 187: decode の expert 寄与 + shared の足し込み / silu*up。
        # ホストの足し込みと 1 演算 1 丸めを合わせる (-fmad=false。明示演算のみ)。
        dec_epi)      echo "kernels_dec_epi.cu|nofmad" ;;
        # task 176: 同じ wmma 経路の第 2 版 (出力行 128・2 段プリフェッチ・
        # smem の行ストライド 40・Q4_K / Q5_K も扱う)。arch は gemm_tc と同じ理由で
        # compute_90。数値契約は無し (prefill の射影はビット一致契約の外)。
        gemm_tc2)     echo "kernels_gemm_tc2.cu|fmad|compute_90" ;;
        # task 1612: prefill の Q8_0 射影を int8 の mma.m16n8k32 + cp.async 2 段で
        # 回す試作 (`DENNO_CUDA_MMA_I8` は既定 off)。int8 の mma と cp.async は
        # sm_80 以降なので arch は gemm_tc2 と同じ compute_90。
        gemm_tc3)     echo "kernels_gemm_tc3.cu|fmad|compute_90" ;;
        # task 4271: prefill の Q8_0 射影 (ssm の qkv/z/out) を int8 mma で回す
        # (活性の量子化をタイルの外へ出した版)。int8 mma と cp.async は sm_80 以降
        # なので arch は gemm_tc3 と同じ compute_90。
        gemm_tc_i8)   echo "kernels_gemm_tc_i8.cu|fmad|compute_90" ;;
        # task 181: prefill の N が小さい射影 (shared expert 640 / out 2560) 用の
        # BN=64 タイル。tc2 と同じ bf16 wmma なので arch も同じ compute_90。
        # 数値契約は無し (prefill の射影はビット一致契約の外)。
        gemm_sn)      echo "kernels_gemm_sn.cu|fmad|compute_90" ;;
        # task 183: 同じ BN=64 タイルで 1 ブロック 64 トークンにした版
        # (shared expert の 40 ブロック → 80 ブロック)。数値は sn と同じ
        # (k 昇順のアキュムレート) で、タイルの切り方だけが違う。
        gemm_sn2)     echo "kernels_gemm_sn2.cu|fmad|compute_90" ;;
        # task 222: sn2 のタイルのまま重みの型を Q5_K / BF16 まで広げた版。
        # shared expert の Q5_K (12 本) と hc mix の BF16 (down / up) を
        # テンソルコアに載せる。bf16 の mma が要るので arch は compute_90。
        # 数値契約は無し (prefill の射影 / mix はビット一致契約の外)。
        gemm_sn3)     echo "kernels_gemm_sn3.cu|fmad|compute_90" ;;
        # task 183: 融合 qkv 1 本の GEMM の後処理 (出力ゲートと行の gather)。
        # CPU 参照と 1 演算 1 丸めを合わせるため -fmad=false (明示 __*_rn のみ)。
        pf3)          echo "kernels_pf3.cu|nofmad" ;;
        # task 222: prefill attention v2 (スコアを bf16 の wmma、PV を 4 行 x 16 次元
        # のレジスタタイル)。bf16 の mma が要るので arch は compute_90。
        # 丸めは要素ごとに読めるように -fmad=false (PV は明示 fmaf)。
        attn_pf2)     echo "kernels_attn_pf2.cu|nofmad|compute_90" ;;
        # task 230: prefill attention v3 (PV も bf16 の wmma、head 優先のグリッドで
        # K/V を L2 に乗せる、行最大は最初のタイルで 1 回)。bf16 の mma が要るので
        # arch は compute_90。丸めは要素ごとに読めるように -fmad=false。
        attn_pf3)     echo "kernels_attn_pf3.cu|nofmad|compute_90" ;;
        # task 465: prefill attention v4 (v3 のクエリタイルを 128 行へ広げ、K/V の
        # 読みを 1 回で 2 倍の行に使う)。演算・丸め順は v3 と同一なので
        # -fmad=false も v3 と同じ。
        attn_pf4)     echo "kernels_attn_pf4.cu|nofmad|compute_90" ;;
        # task 3876: prefill attention v5 (v4 のクエリタイルを 80 行へ広げ、K/V の
        # 読みを 64/80 = -20% にする)。演算・丸め順は v4 と同一なので -fmad=false。
        attn_pf5)     echo "kernels_attn_pf5.cu|nofmad|compute_90" ;;
        # task 3876: prefill attention v6 (v4 の K/V タイル読みを 1 warp = 1 キー行の
        # 連結読みにする)。値も丸め順も v4 と同一なので -fmad=false。
        attn_pf6)     echo "kernels_attn_pf6.cu|nofmad|compute_90" ;;
        # task 4236: prefill attention v7 (v6 を 512 スレッド = 16 warp にし、
        # s_sm の行ストライドを 36 float に、mask と exp2 を融合する)。bf16 の
        # mma が要るので arch は compute_90、丸めは読めるように -fmad=false。
        attn_pf7)     echo "kernels_attn_pf7.cu|nofmad|compute_90" ;;
        # task 4432: prefill attention v9 (直接 mma.sync.m16n8k16 + ldmatrix +
        # cp.async の FA2、GQA の 2 head で K/V を共有)。bf16 の mma が要るので
        # arch は compute_90、丸めは読めるように -fmad=false。
        attn_pf9)     echo "kernels_attn_pf9.cu|nofmad|compute_90" ;;
        # task 184: decode の GEMV をベクタロード + 複数アキュムレータ +
        # 次ブロック先読みで回す第 5 版 (Q8_0 / Q4_K)。dequant の演算列は
        # v3 / v4 と同じにするため -fmad=false。
        moe_v5)       echo "kernels_moe_v5.cu|nofmad" ;;
        # task 184: decode の hc mix の grouped RMS 正規化と inject の内積
        # (ツリー縮約)。1 演算 1 丸めを保つため -fmad=false。
        mix_dev)      echo "kernels_mix_dev.cu|nofmad" ;;
        # task 184: decode の GDN スキャン第 2 版 (4 レーン + 列レジスタ)。
        # 既存 dno_gdn_scan_sig と 1 演算 1 丸めを揃えるため -fmad=false。
        gdn_scan2)    echo "kernels_gdn_scan2.cu|nofmad" ;;
        # task 592: decode の GDN スキャン第 3 版 (1 列 4 -> 8 レーン、1024 スレッド)。
        # 1 演算 1 丸めは第 2 版と同一で、skv / o の縮約の木だけが変わる。
        # 丸めを揃えるため -fmad=false。
        gdn_scan3)    echo "kernels_gdn_scan3.cu|nofmad" ;;
        gdn_chain3)   echo "kernels_gdn_chain3.cu|nofmad" ;;
        # task 3040: decode GDN の qkv GEMV (dn8) と beta/alpha の F32 matvec を
        # 1 起動に融合した版。どちらも -fmad=false の演算列をそのまま写している。
        gdn_dec_v2)   echo "kernels_gdn_dec_v2.cu|nofmad" ;;
        # task 186: prefill の hc mix (down / up) を BF16 重みのまま回す GEMM。
        # 出力 1 要素 1 アキュムレータ・k 昇順の __fmaf_rn で、既存の
        # dno_gemm_bf16_mt とビット一致 (値は丸め順まで同一)。FMA は明示
        # intrinsic なので -fmad は既定 (gemm 系と同じ) でよい。
        mix_pf)       echo "kernels_mix_pf.cu|fmad" ;;
        # task 186: prefill GDN スキャン v2 (ヘッドあたり 2 ブロック・barrier 1 回)。
        # 値は gdn_pf とビット一致させたいので -fmad=false (式を変えないこと)。
        # arch は gdn_pf と同じ compute_90 に揃える (JIT 差を作らない)。
        # task 186 (3/n): -fmad を許可する版も lab t186b で測ったが、scan_pf は
        # 1295 -> 1277 ms (-1.4%) だけで wall は動かなかった。このカーネルは
        # 命令数ではなく SM あたりの仕事量で決まるので、丸めを変える価値が無い。
        # **nofmad に戻す** (scan128 とビット一致を保つ)。
        gdn_pf2)      echo "kernels_gdn_pf2.cu|nofmad|compute_90" ;;
        # task 189: prefill の mix inject (n = hc <= 8) を 1 スレッド 1 出力で
        # 回す GEMV。出力 1 要素 1 アキュムレータ・k 昇順の明示 __fmaf_rn なので
        # -fmad=false で作る (既存 dno_gemm_bf16_mt と丸め順まで同一)。
        mix_inj)      echo "kernels_mix_inj.cu|nofmad" ;;
        # task 195: prefill の mix down / up を n 方向に細かく割る GEMM
        # (1 ブロック 32 行 x 32 トークン・8 アキュムレータ)。出力 1 要素
        # 1 アキュムレータ・k 昇順の明示 __fmaf_rn なので既存カーネルと
        # ビット一致する (タイルの切り方だけが違う) → 既定の FMA でよい。
        mix_split)    echo "kernels_mix_split.cu|fmad" ;;
        # task 195: prefill の mix inject を k 方向にレーン分割する GEMV。
        # 丸め順が変わる (ビット一致ではない) ので、明示 __fmaf_rn のまま
        # -fmad=false で作る (演算列を読めるようにする)。
        mix_inj2)     echo "kernels_mix_inj2.cu|nofmad" ;;
        # task 192: v5 の Q5_K (ベクタロード / 4 アキュムレータ / 先読み)。
        # dequant の演算列は v4 と同じにするため -fmad=false。
        moe_v5_q5k)   echo "kernels_moe_v5_q5k.cu|nofmad" ;;
        # task 192: decode の hc mix の norm と inject を 1 本に畳む (hc 方向を
        # 1 ブロックへ)。現行 2 本と 1 演算 1 丸め・同じ縮約木を保つので -fmad=false。
        mix_dev2)     echo "kernels_mix_dev2.cu|nofmad" ;;
        # task 192: decode の mix up (BF16) を 1 warp = 1 行で回す版。
        # 1 演算 1 丸め (明示 __*_rn) なので -fmad=false。
        mix_up)       echo "kernels_mix_up.cu|nofmad" ;;
        # task 216: decode の mix down (BF16 + silu) を uint4 読みで回す版。
        # 1 演算 1 丸め (明示 __*_rn) なので -fmad=false
        # (silu の epilogue も dno_expf のまま = dno_matvec_bf16_r_silu と同一)。
        mix_down)     echo "kernels_mix_down.cu|nofmad" ;;
        # task 216: decode の mix の up と hc_mixed を 1 本に畳む版。
        # 2 本版と同じ鎖・同じ木・同じ式なので -fmad=false。
        mix_upmix)    echo "kernels_mix_upmix.cu|nofmad" ;;
        # task 382: mix の silu + up (Q8_0) + hc_mixed を 1 本に畳む。丸め順が
        # v5 + hc_mixed と違う (レーン 0..4 の逐次加算) ので -fmad=false。
        mix_upmix_q8) echo "kernels_mix_upmix_q8.cu|nofmad" ;;
        # task 418: mix の down (Q8_0) を 1 ブロック 1 行・1 レーン 1 対で読む版。
        # v5 と同じ「1 演算 1 丸め」で合計順だけ違う (warp の逐次加算) ので -fmad=false。
        mix_dn5)      echo "kernels_mix_dn5.cu|nofmad" ;;
        # task 422: dn5 を「1 ブロック rows 行」に一般化した版 (mix の down と
        # GDN の qkv/out の両方で撃つ)。積和と縮約の順は dn5 と同じ。
        mix_dn6)      echo "kernels_mix_dn6.cu|nofmad" ;;
        # task 431: mix down の 1 対 = 4 レーン版 (丸め順が変わるので nofmad)。
        mix_dn7)      echo "kernels_mix_dn7.cu|nofmad" ;;
        # task 576: shared expert の gate+up+silu 融合 (Q8_0)。1 行の積和は v5 と
        # 同一の演算列 (アキュムレータ 4 本 / ブロック 0 -> 1 / shfl 1,2,4) なので
        # bit-exact 契約を守るため -fmad=false。
        sh_gu)        echo "kernels_sh_gu.cu|nofmad" ;;
        # task 4177: shared expert を 1 warp = 1 行で回す版 (gate/up と down)。
        # 1 対の積和は sh_gu と同一で、縮約が 32 レーンになる (足す順が変わる) ので
        # -fmad=false (明示 __*_rn のみ)。
        sh_gu2)       echo "kernels_sh_gu2.cu|nofmad" ;;
        # task 496: dn6 のレーン詰め版 (1 ブロック = rows*np 個の (行, 対))。
        # 1 対の積和は dn6 と同一なので -fmad=false (丸め契約を揃える)。
        mix_dn8)      echo "kernels_mix_dn8.cu|nofmad" ;;
        # task 437: mix up (silu + up + hc_mixed) の 1 対 = 4 レーン版。
        # 4 レーンの逐次加算で丸め順が変わるので nofmad。
        mix_up4)      echo "kernels_mix_up4.cu|nofmad" ;;
        # task 640: step 2 (f16 -> f32) の速度 A/B 用。同じ .cu を旧実装
        # (-DDNO_F16_LEGACY=1) で作り、ホストの `DENNO_*_PTX` で差し替えて測る。
        # `all` と `--list` には出さない (targets_all の末尾を検査する
        # kernel_invariants の配線テストがあるため。名前を直接指定して作る)。
        exp_iq_v3_legacy) echo "kernels_exp_iq_v3.cu|nofmad_legacy" ;;
        mix_dn7_legacy)   echo "kernels_mix_dn7.cu|nofmad_legacy" ;;
        mix_up4_legacy)   echo "kernels_mix_up4.cu|nofmad_legacy" ;;
        # task 225: prefill の ssm beta/alpha 射影 (F32 重み 2,560 x 48) を
        # 48 行 x 64 トークンのタイルで回す GEMM。出力 1 要素 1 アキュムレータ・
        # k 昇順の明示 __fmaf_rn なので -fmad=false (演算列を読めるようにする)。
        # task 4211: 旧 gemm_ba225 のタイル (48 x 64) を 32 x 32 に縮めて
        # ブロック数を増やし、共有メモリの読みを 16 B にまとめた版。積和は
        # 1 要素 1 アキュムレータ・k 昇順の明示 __fmaf_rn (旧とビット一致)。
        gemm_ba2)     echo "kernels_gemm_ba2.cu|nofmad" ;;
        gemm_ba225)   echo "kernels_gemm_ba225.cu|nofmad" ;;
        # task 225: prefill の router softmax + top-k を 1 ワープ = 1 トークンで
        # 回す。選択規則と再正規化の加算順はホストと同一 (和の木だけ違う) なので
        # -fmad=false (明示演算のみ)。
        router225)    echo "kernels_router225.cu|nofmad" ;;
        # task 225: prefill GDN スキャン v3 (1 ヘッド 4 ブロック x 8 レーン)。
        # 丸めは要素ごとに v2 と同一にしたいので -fmad=false。arch も v2 と
        # 同じ compute_90 に揃える (JIT 差を作らない)。
        gdn_pf3)      echo "kernels_gdn_pf3.cu|nofmad|compute_90" ;;
        # task 228: prefill GDN スキャンの WY (UT) 形式チャンク版。
        # チャンク内の演算を CPU 参照 (gdn/wy.rs) と同じ順で書いてあるので
        # -fmad=false (1 演算 1 丸め)。arch は v2/v3 と同じ compute_90。
        gdn_pf_wy)   echo "kernels_gdn_pf_wy.cu|nofmad|compute_90" ;;
        # task 311: 同じ WY を v 列で 4 分割した版 (192 ブロック)。
        # 数値は wy32 と同じ順序なので -fmad=false / compute_90 も同じ。
        gdn_pf_wy4)  echo "kernels_gdn_pf_wy4.cu|nofmad|compute_90" ;;
        # task 397: 従属連鎖を短くした wy4 (**丸めは wy4 と違う** = A/G と P/QP の
        # 和の木を変えた)。1 演算 1 丸めのままなので -fmad=false / compute_90。
        gdn_pf_wy5)  echo "kernels_gdn_pf_wy5.cu|nofmad|compute_90" ;;
        # task 407: wy5 の 1 ブロック 256 -> 512 スレッド版 (値は wy5 と同一)。
        gdn_pf_wy6)  echo "kernels_gdn_pf_wy6.cu|nofmad|compute_90" ;;
        # task 407: wy6 に加えて P/QP の r 方向を 2 レーンで割った版
        # (**丸めだけ wy6 と違う**)。1 演算 1 丸めのまま -fmad=false。
        gdn_pf_wy6p) echo "kernels_gdn_pf_wy6p.cu|nofmad|compute_90" ;;
        # task 407: wy5 のバリアを 2 本減らした版 (値は wy5 と同一)。
        gdn_pf_wy7)  echo "kernels_gdn_pf_wy7.cu|nofmad|compute_90" ;;
        # task 407: wy7 + P/QP の S 読み直し削減 (**丸めだけ wy7 と違う**)。
        gdn_pf_wy7q) echo "kernels_gdn_pf_wy7q.cu|nofmad|compute_90" ;;
        # task 657: チャンク 64 / 32 の 3 パス版。BF16 の mma なので arch は
        # compute_90、数値契約は「決定論」だけ (nofmad は不要 = fmad 可)。
        gdn_pf_c64)   echo "kernels_gdn_pf_c64.cu|fmad|compute_90" ;;
        # task 3636: 小さい nt の hc mix down (Q8_0) を k 分割する GEMM。
        # 数値契約は無し (prefill のバッチ行列積)。部分和を s 昇順で足すので
        # 決定論的。fmaf を明示しているので fmad で作る (kernels_gemm と同じ)。
        mix_sk)       echo "kernels_mix_sk.cu|fmad" ;;
        # task 4056: hc mix の down (Q8_0) を k 分割するテンソルコア版
        # (sn3 と同じ 64x64 タイル)。数値契約は無し (prefill のバッチ行列積)。
        # 部分和を s 昇順で足すので決定論的。bf16 の mma なので arch は compute_90。
        mix_tcsk)     echo "kernels_mix_tcsk.cu|fmad|compute_90" ;;
        # task 3811: turn2 prefill の hc mix (norm / down / lo / up / mixed /
        # inject) を 1 ブロック = 1 トークンで 1 起動に畳む版。1 演算 1 丸めを
        # 読めるように -fmad=false (積和は明示 __fmaf_rn)。
        mix_fuse)     echo "kernels_mix_fuse.cu|nofmad" ;;
        # task 3866: prefill GDN の出力 gated RMS norm を 1 ワープ = 1 組
        # (float4 の連続読み) にした版。丸めの木だけが違う (決定論)。fmaf は
        # 使わず 1 要素の式順を旧カーネルと同じにしているので fmad で作る。
        gdn_norm2)    echo "kernels_gdn_norm2.cu|fmad|compute_90" ;;
        # task 3866: パス 1 の生値 4 トークン先読み版。conv の演算順は変えない
        # (値はビット一致) ので fmad のままでよい。
        gdn_pre2)     echo "kernels_gdn_pre2.cu|fmad|compute_90" ;;
        # task 4866: パス 1 の q と k を別ブロックへ割り、1 ブロックの動的
        # smem を 66.8 KB -> 33.8 KB にする版 (2-3 block/SM)。演算列は pre2 と
        # 同一で値はビット一致するので fmad のままでよい。
        gdn_pre2_split) echo "kernels_gdn_pre2_split.cu|fmad|compute_90" ;;
        # task 218: 残差の平均の記録 (加算) とステアリング (引き算 / 射影)。
        # 加算は要素ごとに t 昇順、適用は h - alpha*v / h - alpha*(h.vhat)*vhat で、
        # ホスト側の実装と同じ演算列にするため -fmad=false (明示 __*_rn のみ)。
        steer)        echo "kernels_steer.cu|nofmad" ;;
        # task 856: hyper-connection の combine (残差加算) と grouped RMS 正規化を
        # 1 起動にまとめた版。combine は `hc_combine_inplace_masked` と同じ
        # `add(mul(...))`、正規化は `dno_mix_norm` と同じ固定木なので、演算列を
        # 読めるように -fmad=false。
        # task 860: full attention decode の Q/K 正規化 + RoPE + KV 行追記を
        # 1 起動にまとめた版 (`dno_dec_qknorm_rope_kv`)。既存の
        # `dno_dec_qknorm_rope` と同じ式・同じ丸めなので -fmad=false。
        qkv_post)     echo "kernels_qkv_post.cu|nofmad" ;;
        # task 1602: decode の KV ミラーを bf16 で持ち、flash decoding 第 3 版の
        # K/V だけ bf16 で読む版 (`dno_attn_flashdec_t2b`) と、f32 -> bf16 の
        # 変換 (`dno_kv_f32_to_bf16_d`)。演算列は第 3 版と同一なので -fmad=false。
        attn_dec6)    echo "kernels_attn_dec6.cu|nofmad|compute_90" ;;
        # task 4705: decode full attention (bf16 flashdec) の hot loop から
        # `i < dh` が必ず偽になる b = 2, 3 を落とした版。既定モデルは dh = 256
        # なので DNO_FDT_MAXB = 2 で全要素を覆える。.cu は dec6 と同一で、
        # プリプロセッサ定義だけを変える (演算列・縮約順・part の行 dh + 2 は不変)。
        attn_dec7)    echo "kernels_attn_dec6.cu|nofmad_maxb2|compute_90" ;;
        # task 4425: dn7 の協調ロード版 (重み 1 行を 4 バイトで coalesced に
        # shared へ置いてから 4 レーンで読む)。積和と縮約は dn7 と同一なので
        # 値はビット一致 (-fmad=false で 1 積和 1 丸めを保つ)。
        mix_dn7c)     echo "kernels_mix_dn7c.cu|nofmad" ;;
        # task 4722: prefill hc mix の末尾 3 段 (mixed / inject / inject の 1/hc) を
        # 1 起動に畳む (xn の読みを 1 回にする)。従来の 3 起動とビット一致を狙って
        # 1 積和 1 丸めで書いてあるので -fmad=false。
        mix_nongemm)  echo "kernels_mix_nongemm.cu|nofmad" ;;
        *)            return 1 ;;
    esac
}

require() {
    spec "$1" >/dev/null || { echo "unknown target: $1 (--list を見る)" >&2; exit 2; }
}

compile() {
    local name="$1" spec_str src mode arch
    require "$name"
    spec_str=$(spec "$name")
    # "src|mode[|arch]" を分解する (arch 省略時は $ARCH)。
    IFS='|' read -r src mode arch <<<"$spec_str"
    [ -n "${arch:-}" ] || arch="$ARCH"
    [ -f "$src" ] || { echo "missing source: $src" >&2; exit 2; }
    case "$mode" in
        nofmad) set -- -ptx -arch="$arch" -fmad=false -O3 "$src" -o "kernels_$name.ptx" ;;
        # task 640: f16 -> f32 の旧実装 (手書きのビット展開) で作る A/B 用。
        nofmad_legacy) set -- -ptx -arch="$arch" -fmad=false -O3 -DDNO_F16_LEGACY=1 "$src" -o "kernels_$name.ptx" ;;
        # task 4705: DNO_FDT_MAXB を 2 に固定する (dh <= 256 のモデル専用)。
        nofmad_maxb2) set -- -ptx -arch="$arch" -fmad=false -O3 -DDNO_FDT_MAXB=2 "$src" -o "kernels_$name.ptx" ;;
        fmad)   set -- -ptx -arch="$arch" -O3 "$src" -o "kernels_$name.ptx" ;;
    esac
    echo "+ nvcc $*"
    nvcc "$@"
}

case "${1:-}" in
    --list) printf '%s\n' "${targets_all[@]}"; exit 0 ;;
esac
[ "$#" -gt 0 ] || set -- moe_v3

# 引数は nvcc の有無より先に検証する (タイポを「nvcc が無い」と誤報しない)
for arg in "$@"; do
    [ "$arg" = all ] || require "$arg"
done

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc が無い (このコンテナでは生成できない。denno-gpu 側で実行する)" >&2
    exit 127
fi

if [ "$1" = all ]; then
    set -- "${targets_all[@]}"
fi
for arg in "$@"; do
    compile "$arg"
done
