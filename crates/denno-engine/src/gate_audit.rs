//! task 213: 既定 on のゲートが必要とする PTX の台帳と、起動時の監査。
//!
//! 背景 (REPORT_P204): `DENNO_MIX_DEC_FOLD` と `DENNO_MIX_DEC_UPW` は既定 on なのに
//! その PTX (`kernels_mix_dev2.ptx` / `kernels_mix_up.ptx`) が int-auto に入っておらず、
//! decode は**静かに**従来経路 (mix 5 起動/call) を走っていた。台帳の起動数でしか
//! 気づけなかった。同じ形の事故 (既定 on のゲート + 欠けた PTX + 無言のフォールバック)
//! を起動時に 1 行で見えるようにする。
//!
//! - [`DEFAULT_ON_GATES`] が「既定 on のゲート → 必要な PTX とエントリ」の唯一の台帳。
//! - [`audit_lines`] を serve の起動時に呼ぶ。PTX が無い / エントリが無いゲートは
//!   1 行の WARN になる (起動は止めない。フォールバック自体は従来どおり動く)。
//! - `tests/kernel_invariants.rs` が同じ台帳をテキストとして読み、PTX とエントリの
//!   実在を検査する (cuda feature 無しでも走る)。
//!
//! 台帳の各行は**既定で on のゲート**だけを持つ。既定 off のゲート (例:
//! `DENNO_MIX_DEC_UPW` (legacy。task 213 の lab で採否 no)、`DENNO_PF_MIX_INJ`) は、
//! 明示的に on にしたときだけ PTX が要るのでここには入れない。`on` は実際の
//! ゲート関数を指すので、既定を変えたのに台帳を直し忘れると `--lib` の監査テストが落ちる。
//!
//! task 221 で `DENNO_MIX_DEC_FOLD` と `DENNO_DEC_MIX_UPW` が既定 on になったので
//! 2 行足した。`DENNO_DEC_EXPGU` も既定 on だが、使うのは `DENNO_EXPERT_BATCH` と
//! 同じ `kernels_moe_batch.ptx` (同じ 4 エントリ) なので行を分けない — ファイルが
//! 欠ければ EXPERT_BATCH の行が WARN を出す。
//!
//! task 3110 で、既定 off のうち **on にしたとき PTX を読む** ゲートの台帳
//! [`OPT_IN_PTX_GATES`] を足した。既定 off のゲートは起動時監査の対象外だったので、
//! `DENNO_CUDA_*=1` にしても PTX が無ければ静かに従来経路へ落ちていた。
//! [`opt_in_audit_lines`] は on のゲートがある回だけ summary を出す
//! (全部 off なら 0 行 = 既定の起動ログは不変)。
//!
//! task 3637 で `DENNO_PF_WORK_SLIM_UD` が既定 on になった。これは**PTX を
//! 読まない**ゲート (層優先 prefill の作業域レイアウトと、二重取りしていた
//! expert 追い出しの停止だけ) なので [`DEFAULT_ON_GATES`] には載せない
//! (載せるには PTX ファイル名が要る)。既定 on であることは
//! `model::pf_pool::DEFAULT_PF_WORK_SLIM` と kernel_invariants が固定する。
//!
//! task 3711 で `DENNO_PF_MISS_CPU2` が既定 on になった (小さい m の IQ 系 GEMV を
//! 専用カーネルへ。値は `gemm_iq_z` とビット一致)。これも **PTX を読まない**
//! (CPU のカーネル選択だけ) ので [`DEFAULT_ON_GATES`] には載せない。既定 on は
//! `model::pf_m1::cpu2_on` と kernel_invariants が固定する。
//!
//! task 4500 で `DENNO_DEC_MIX_HOST_OPT` が既定 on になった (mix の待ちの API を
//! 2 発減らす。値はビット一致)。これも PTX を読まない (ホストの API 呼び出しだけ)
//! ので [`DEFAULT_ON_GATES`] には載せず、`cuda::dec_mix_host_opt_on` と
//! `tests/kernel_wiring/task4500_*.rs` が既定 on を固定する。
//!
//! task 4906 で `DENNO_PF_HOST_PREP_OPT` が既定 on になった (層優先 prefill の
//! 1 チャンク目の router top-k を層で 1 回だけ解き、page cache 速度なら前倒しを
//! 降りる。値はビット一致)。これも PTX を読まない (ホストの制御フローだけ) ので
//! [`DEFAULT_ON_GATES`] には載せず、`model::exp_pf::host_prep_opt` と
//! `tests/kernel_wiring/task4906_*.rs` が既定 on を固定する。lab t4906b の実測は
//! `model::exp_pf::HOST_PREP_OPT_ENV` の doc にある (`pf_er` -29%、壁は不変)。

// task 3584: 環境変数名の全登録簿。`gate_audit` の一部として再公開する。
pub use crate::env_gates::{INTERNAL_ENV_GATES, KNOWN_ENV_DEFAULTS, KNOWN_ENV_GATES};

/// 1 行 = ゲート 1 本が必要とする PTX。
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct GatePtx {
    /// ゲートの env 名 (人が読むためと、WARN の識別子)。
    pub env: &'static str,
    /// `kernels/` 配下の PTX ファイル名。
    pub ptx: &'static str,
    /// PTX に必ず居るエントリ名 (ローダが `module_get_function` で引く名前)。
    pub entries: &'static [&'static str],
    /// `kernels/` の代わりに PTX を差し替える env (`DENNO_*_PTX`)。空なら無し。
    pub path_env: &'static str,
    /// 実際のゲート関数 (既定 on のもの)。
    pub on: fn() -> bool,
}

/// 既定 on のゲートと、そのゲートが使う PTX の台帳。
///
/// 並びは decode → prefill → GDN → その他の順。同じ PTX を複数のゲートが使う
/// ことがある (`kernels_dec_epi.ptx` は和と shared の 2 本)。
///
/// cuda feature 無しではゲート関数が存在しないので、台帳ごと `cfg` で外す
/// (`audit_lines` は空を返す)。台帳のテキストは kernel_invariants が読むので、
/// feature の有無によらずリポジトリには残る。
#[cfg(feature = "cuda")]
pub const DEFAULT_ON_GATES: &[GatePtx] = &[
    // task 4611 / 4656: w3 の最適化版 (`dno_gemm_tc_i8_w3o`)。ブロック別
    // スケールの詰め直しを cp.async の運び手に任せ、流し込みを barrier の
    // 後ろへ移して __syncthreads を 3 -> 1 にし、活性の A 断片を 1 個先の b
    // まで先読みする。数値は w3 とビット一致。lab t4656b で 14k の
    // ssm+full busy が -5.5% / -4.9% (2 対) だったので既定 on。
    // `DENNO_PF_I8W3_OPT=0` で w3 へ戻る。
    // task 4902: shared expert (gate/up K=2560、down K=640) 用の small-tile
    // int8 GEMM (`dno_gemm_tc_i8_w3s`)。k ステップ 128 要素 / 128 トークン x
    // 64 行。活性は行スケール版 (quant2) を共有する。lab t4902d で採択
    // (sn3 98.33 -> w3s 50.45 + quant2 +10.91 = 61.36 ms)。
    GatePtx {
        env: "DENNO_PF_SHARED_I8_OPT",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3s"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_shared_i8_opt_on,
    },
    GatePtx {
        env: "DENNO_PF_I8W3_OPT",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3o"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_i8w3_opt_on,
    },
    // task 4991: hc mix の down (k = 10,240) と up (k = 320) を k 分割 + k 端数
    // 対応の int8 テンソルコア GEMM (`dno_gemm_tc_i8_w3k`) で撃つ。活性の置き場は
    // down が `PF_DEV.gate`、up が `PF_DEV.mixed` から借りるので常駐は 0 MiB。
    // lab t4991a / t4991b (depth8kaux) の 14k で mix busy -13..-28%、
    // 合計 gpu_busy -47 / -147 ms (-2.4 / -6.6%)、expert busy と VRAM 台帳は
    // 横ばいだったので既定 on。`DENNO_PF_MIX_I8ZERO2=0` で従来へ戻る。
    GatePtx {
        env: "DENNO_PF_MIX_I8ZERO2",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3k"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_mix_i8zero2_on,
    },
    // task 4292: prefill の gu (IQ2_S / IQ3_XXS) の重みを cp.async で smem へ
    // 1 スーパーブロック先読みしてから smem 上でデコードする版
    // (`kernels_exp_iq_tc8q3.cu`、task 4261 の gu-only 版を lab t4292 で採択)。
    // PTX が無い / エントリが 5 本でない回は tc8q2 へ落ちる (値は同じ)。
    // `DENNO_PF_TC8Q_V3=0` で切り戻し。
    GatePtx {
        env: "DENNO_PF_TC8Q_V3",
        ptx: "kernels_exp_iq_tc8q3.ptx",
        entries: &[
            "dno_exp_tc8q3_quant",
            "dno_exp_tc8q3_gu_iq2s",
            "dno_exp_tc8q3_gu_iq3xxs",
            "dno_exp_tc8q3_dn_iq4nl",
            "dno_exp_tc8q3_dn_q2_0",
        ],
        path_env: "DENNO_EXP_TC8Q3_PTX",
        on: crate::model::exp_pf::tc8q_v3_on,
    },
    // task 4705: decode full attention の bf16 flashdec を `DNO_FDT_MAXB = 2` で
    // 作り直した PTX (`kernels_attn_dec7.ptx`) に差し替える (dh <= 256 の回だけ。
    // 演算列・縮約順・part の行は同一なので値はビット一致)。lab t4705c で
    // full 段が 14k -1.4% / 3.8k -1.3% / 短い文脈 -1.3% (GPU 側は 14k -3.3%)。
    // `DENNO_DEC_FULL_ATTN_OPT=0` で dec6 へ戻る。
    GatePtx {
        env: "DENNO_DEC_FULL_ATTN_OPT",
        ptx: "kernels_attn_dec7.ptx",
        entries: &["dno_attn_flashdec_t2b", "dno_kv_f32_to_bf16_d"],
        path_env: "DENNO_DEC_FA_DEC7_PTX",
        on: crate::cuda::dec_full_attn_opt_on,
    },
    // task 4661: prefill expert の gu (IQ2_S) のデコードを整数の固定小数点へ
    // 置き換える版 (`dno_exp_tc8q3_gu_*_opt`)。丸めだけが変わる。lab t4661a で
    // 採択 (3,826 の gpu_busy -5〜-6%)。`DENNO_PF_EXP_GU_OPT=0` で切り戻し。
    // PTX に `_opt` が無い回は v3 の gu で回る (値は v3 と同じ丸め)。
    GatePtx {
        env: "DENNO_PF_EXP_GU_OPT",
        ptx: "kernels_exp_iq_tc8q3.ptx",
        entries: &["dno_exp_tc8q3_gu_iq2s_opt", "dno_exp_tc8q3_gu_iq3xxs_opt"],
        path_env: "DENNO_EXP_TC8Q3_PTX",
        on: crate::model::exp_pf::pf_exp_gu_opt_on,
    },
    // task 4831: prefill expert の非 GEMM 準備 (gather + Q8 量子化) を
    // **トークン単位の 1 パス**へ畳む (`DENNO_PF_EXPMOE_PREP_OPT`)。層の活性を
    // ntok 行だけ量子化し、gu は行表でトークン番号を引く BYTOK 版
    // (`_tok` / IQ2_S は `_tok_opt` = 整数 dequant 込み) で回す。lab t4831c で
    // 14k の experts 段 gpu busy -5.2%、total gpu_busy -1.9%、3,826 は
    // -3.8/-5.3%。`DENNO_PF_EXPMOE_PREP_OPT=0` で切り戻し。
    GatePtx {
        env: "DENNO_PF_EXPMOE_PREP_OPT",
        ptx: "kernels_exp_iq_tc8q3.ptx",
        entries: &[
            "dno_exp_tc8q3_quant",
            "dno_exp_tc8q3_gu_iq2s_tok_opt",
            "dno_exp_tc8q3_gu_iq2s_tok",
            "dno_exp_tc8q3_gu_iq3xxs_tok",
        ],
        path_env: "DENNO_EXP_TC8Q3_PTX",
        on: crate::model::exp_pf::expmoe_prep_opt_on,
    },
    // task 4265: ルータ (`ffn_gate_inp`) の F32 重みを読み込み時に Q8_0 へ量子化する
    // (VRAM 常駐 240 -> 64 MiB・decode は mix の鎖に dn6 を載せ、prefill は既存の
    // 量子 GEMM)。lab t4265c で採否 yes。`DENNO_DEC_ROUTER_Q8=0` で切り戻し。
    GatePtx {
        env: "DENNO_DEC_ROUTER_Q8",
        ptx: "kernels_mix_dn6.ptx",
        entries: &["dno_mix_gemv_q8_0_dn6"],
        path_env: "DENNO_MIX_DN6_PTX",
        on: || crate::model::linear_gguf::router_q8_enabled(),
    },
    GatePtx {
        env: "DENNO_PF_ATTN_KVBF16",
        ptx: "kernels_attn_pf4.ptx",
        entries: &["dno_attention_prefill4", "dno_kv_f32_to_bf16"],
        path_env: "DENNO_PF_ATTN4_PTX",
        on: || crate::cuda::pf_attn_kvbf16_on(),
    },
    // task 3876: prefill attention v6 (K/V タイルの連結読み)。v4 の上に重ねる
    // ので、v4 の PTX が読めていることが前提 (読めなければ v3 へ落ちる)。
    GatePtx {
        env: "DENNO_PF_ATTN_KVCOAL",
        ptx: "kernels_attn_pf6.ptx",
        entries: &["dno_attention_prefill6"],
        path_env: "DENNO_PF_ATTN6_PTX",
        on: crate::cuda::pf_attn_kvcoal_on,
    },
    // task 4236: prefill attention v7 (mask と exp2 の融合、行最大をレジスタ、
    // smem 経由の 1/l 掛け)。値は v6 と 1 ビット一致。v6 の上に重ねるので、
    // v4 の PTX が読めていることが前提 (読めなければ v6 -> v4 へ落ちる)。
    GatePtx {
        env: "DENNO_PF_ATTN7",
        ptx: "kernels_attn_pf7.ptx",
        entries: &["dno_attention_prefill7"],
        path_env: "DENNO_PF_ATTN7_PTX",
        on: crate::cuda::pf_attn_pf7_on,
    },
    // task 4432 / task 4476: prefill attention v9 (直接 mma.sync.m16n8k16 +
    // ldmatrix + cp.async の FA2、GQA の 2 head で K/V を共有)。task 4476 の
    // lab t4476b / t4476c で 14k `full` busy が -11.7% / -12.2% だったので
    // 既定 on。PTX が無ければ v7 -> v6 -> v4 へ静かに落ちる。`=0` で切り戻す。
    GatePtx {
        env: "DENNO_PF_ATTN9",
        ptx: "kernels_attn_pf9.ptx",
        entries: &["dno_attention_prefill9"],
        path_env: "DENNO_PF_ATTN9_PTX",
        on: crate::cuda::pf_attn_pf9_on,
    },
    // task 5016: prefill attention の 64 行タイル版 (`dno_attention_prefill9b`。
    // v9 と同じ `kernels_attn_pf9.ptx` の中の別エントリ)。v9 の行タイル 48 行 /
    // 6 warp を 64 行 / 8 warp に広げただけで、1 行あたりの計算は v9 と同一
    // (出力はビット一致。lab t5016d の `DENNO_PF_FULL_ATTN_OPT3_CHECK` 108 発が
    // すべて max_abs=0 / bits_equal=true)。ncu t5016b の 12.5% 占有
    // (250 reg, 1 ブロック/SM) を 16.7% へ上げ、K/V の再読みも 0.75 倍にする。
    // lab t5016d/e の 14k total gpu_busy が 1937-2041 -> 1872-1897 ms なので
    // **既定 on**。切り戻しは `DENNO_PF_FULL_ATTN_OPT3=0` (v9 へ落ちる)。
    GatePtx {
        env: "DENNO_PF_FULL_ATTN_OPT3",
        ptx: "kernels_attn_pf9.ptx",
        entries: &["dno_attention_prefill9b"],
        path_env: "DENNO_PF_ATTN9_PTX",
        on: crate::cuda::pf_full_attn_opt3_on,
    },
    // task 4211: prefill の F32 射影 (beta/alpha と router の logits) の
    // 128 行 x 32 トークン版。PTX が無い / エントリが無いと従来の 48 x 64 タイルへ
    // (値はどちらもビット一致)。
    GatePtx {
        env: "DENNO_PF_BA2",
        ptx: "kernels_gemm_ba2.ptx",
        entries: &["dno_gemm_f32_ba2"],
        path_env: "DENNO_PF_BA2_PTX",
        on: crate::cuda::pf_ba2_on,
    },
    // task 4836: full 層の前処理 (Q/K の RMSNorm+RoPE と KV の bf16 書き) を
    // 融合版で回す (`dno_pf2_qknorm_rope_par` / `dno_pf2_gather16`)。2 乗和が
    // ブロック並列の木になり (丸めの木だけが変わる)、bf16 への書きは変換
    // カーネルと同じ RNE なので K/V の bf16 はビット一致。lab t4836b の
    // ABBA で 14k `full` busy 351.1/351.5 -> 330.8/330.9 ms (-5.8%)、14k total
    // gpu_busy -0.6% (4 COND すべて同方向)、3,826 `full` busy -12%、decode 不変、
    // VRAM 増加 0。`=0` で切り戻す。PTX が無ければ従来経路 (値は逐次和)。
    GatePtx {
        env: "DENNO_PF_FULL_PREP_FUSE",
        ptx: "kernels_pf2.ptx",
        entries: &["dno_pf2_qknorm_rope_par", "dno_pf2_gather16"],
        path_env: "DENNO_PF2_PTX",
        on: crate::cuda::pf_full_prep_fuse_on,
    },
    GatePtx {
        env: "DENNO_FULL_DEC_DEV",
        ptx: "kernels_dec_dev.ptx",
        entries: &["dno_dec_qknorm_rope", "dno_dec_gate_mul"],
        path_env: "DENNO_DEC_DEV_PTX",
        on: || crate::cuda::dec_full_dev::on(),
    },
    GatePtx {
        env: "DENNO_MIX_DEC_DEV",
        ptx: "kernels_mix_dev.ptx",
        entries: &["dno_mix_norm", "dno_mix_inj"],
        path_env: "DENNO_MIX_DEV_PTX",
        on: crate::cuda::mix_dec_dev_enabled,
    },
    GatePtx {
        env: "DENNO_MIX_DEC_FOLD",
        ptx: "kernels_mix_dev2.ptx",
        entries: &["dno_mix_norm_inj"],
        path_env: "DENNO_MIX_FOLD_PTX",
        on: crate::cuda::mix_dec_fold_on,
    },
    GatePtx {
        env: "DENNO_DEC_MIX_UPW",
        ptx: "kernels_mix_up.ptx",
        entries: &["dno_mix_up_bf16"],
        path_env: "DENNO_MIX_UP_PTX",
        on: crate::cuda::dec_mix_upw_on,
    },
    // task 2510: inject を down の**追加ブロック**で回す版 (既定 on、task 327)。
    // ホストは PTX が読めない / 引数が 10 本でない / entry が無いと epilogue 版へ
    // 静かに落ちる (値はビット一致なので気づけない)。台帳に載せて起動時に WARN を出す。
    GatePtx {
        env: "DENNO_DEC_MIX_INJSEP",
        ptx: "kernels_mix_inj3.ptx",
        entries: &["dno_mix_down_bf16_inj3"],
        path_env: "DENNO_MIX_INJ3_PTX",
        on: crate::cuda::mix_injsep_on,
    },
    GatePtx {
        env: "DENNO_GDN_BA_GPU",
        ptx: "kernels_elem.ptx",
        entries: &["dno_matvec_bf16_r", "dno_matvec_f32_r"],
        path_env: "",
        on: crate::cuda::gdn_ba_gpu_on,
    },
    GatePtx {
        env: "DENNO_ATTN_FLASHDEC",
        ptx: "kernels_attn_dec.ptx",
        entries: &["dno_attn_flashdec", "dno_attn_flashdec_combine"],
        path_env: "DENNO_ATTN_FLASHDEC_PTX",
        on: crate::cuda::attn_flashdec_enabled,
    },
    // task 3630: 長文脈 (>= 8192 key) の decode で bf16 の flashdec を 3 波
    // (n_split 255、block 510) に割る。bf16 の PTX (kernels_attn_dec6.ptx) が
    // 無い / 引数が 7 本でない回は f32 の第 3 版へ静かに落ちるので台帳に載せる。
    GatePtx {
        env: "DENNO_DEC_FA_LONG",
        ptx: "kernels_attn_dec6.ptx",
        entries: &["dno_attn_flashdec_t2b"],
        path_env: "DENNO_KV_BF16_PTX",
        on: crate::cuda::dec_fa_long_on,
    },
    GatePtx {
        env: "DENNO_GDN_DEC_GEMV",
        ptx: "kernels_moe_v4.ptx",
        entries: &["dno_gemv_q8_0_v4", "dno_gemv_q4k_v4"],
        path_env: "DENNO_GEMV_V4_PTX",
        on: crate::cuda::gdn_dec_gemv_v4_on,
    },
    GatePtx {
        env: "DENNO_GDN_DEC_GEMV",
        ptx: "kernels_moe_v5.ptx",
        entries: &["dno_gemv_q8_0_v5", "dno_gemv_q4k_v5"],
        path_env: "DENNO_GEMV_V5_PTX",
        on: crate::cuda::gdn_dec_gemv_v5_on,
    },
    GatePtx {
        env: "DENNO_GDN_DEC_GEMV_Q5K",
        ptx: "kernels_moe_v5_q5k.ptx",
        entries: &["dno_gemv_q5k_v5"],
        path_env: "DENNO_GEMV_V5_Q5K_PTX",
        on: crate::cuda::gdn_dec_gemv_q5k_on,
    },
    GatePtx {
        env: "DENNO_EXPERT_BATCH",
        ptx: "kernels_moe_batch.ptx",
        entries: &[
            "dno_moe_gemv_seg_q8_0",
            "dno_moe_gemv_seg_q5_1",
            "dno_moe_gemv_seg_q4k",
            "dno_moe_gemv_seg_q5k",
        ],
        path_env: "DENNO_MOE_BATCH_PTX",
        on: crate::model::expert_batch::batch_enabled,
    },
    // task 278: K 型の層を 1 待ちで閉じる経路 (既定 on)。高速版 GEMV の PTX が
    // 欠けると旧 `kernels_moe_batch.ptx` へ静かに落ちる (遅い) ので台帳に載せる。
    GatePtx {
        env: "DENNO_SEG_LAYER",
        ptx: "kernels_seg_k.ptx",
        entries: &[
            "dno_seg_gemv_k_q8_0",
            "dno_seg_gemv_k_q5_1",
            "dno_seg_gemv_k_q4k",
            "dno_seg_gemv_k_q5k",
        ],
        path_env: "DENNO_SEG_K_PTX",
        on: crate::model::expert_batch::seg_layer_enabled,
    },
    // task 282: 量子型 mix の fused chain (down → silu → up → hc_mixed を 1 同期) と、
    // その GEMV (1 行 1 ブロック / 1 warp 8 行)。どちらも既定 on で、PTX が
    // 欠けると静かに旧 GEMV・旧ホスト経路へ落ちる (遅い) ので台帳に載せる。
    GatePtx {
        env: "DENNO_MIX_QCHAIN",
        ptx: "kernels_mix_dev.ptx",
        entries: &["dno_mix_lo_silu"],
        path_env: "DENNO_MIX_DEV_PTX",
        on: crate::model::qwen4exp::mix_qchain_gate_on,
    },
    GatePtx {
        // task 286: mix の GEMV の既定は **v5 形** (`dno_gemv_q8_0_v5`、
        // GDN の decode GEMV と同じカーネル)。PTX が欠けると静かに task 282 の
        // (Blk, R8) へ落ちて遅いので、既定が使うファイルを台帳に載せる。
        // `DENNO_MIX_QK=blk` (task 282 の形) は kernels_seg_k.ptx で、そちらは
        // 上の DENNO_SEG_LAYER の項目が見ている。
        env: "DENNO_MIX_QK",
        ptx: "kernels_moe_v5.ptx",
        entries: &["dno_gemv_q8_0_v5"],
        path_env: "DENNO_GEMV_V5_PTX",
        on: crate::cuda::mix_qk_gate_on,
    },
    // task 418: mix の down の既定は **dn5** (1 ブロック 1 行、lab t418b で採否)。
    // PTX が欠けると `mix_dn5_warps` の門番で v5 へ静かに落ちる (遅い) ので台帳に
    // 載せる。up 側は v5 (`kernels_moe_v5.ptx`) のままなので、上の行と 2 本立て。
    GatePtx {
        env: "DENNO_MIX_QK",
        ptx: "kernels_mix_dn5.ptx",
        entries: &["dno_mix_gemv_q8_0_dn5"],
        path_env: "DENNO_MIX_DN5_PTX",
        on: crate::cuda::mix_qk_gate_on,
    },
    // task 504: 1 対 = 4 レーンの dn7 が **既定**になった (mix の down、GDN の out、
    // head)。PTX が欠けると mix は dn6、out は dn8、head は dn6 へ静かに落ちる
    // (遅い) ので台帳に載せる。
    GatePtx {
        env: "DENNO_MIX_QK",
        ptx: "kernels_mix_dn7.ptx",
        entries: &["dno_mix_gemv_q8_0_dn7"],
        path_env: "DENNO_MIX_DN7_PTX",
        on: crate::cuda::dn7_gate_on,
    },
    // task 496: GDN の qkv/out の既定は **dn8** (レーン詰め + x を shared、
    // lab t496c で採否 yes。ssm -4.2%)。PTX が欠けると `gdn_dn8_plan` の門番で
    // dn6 へ静かに落ちるので台帳に載せる。
    GatePtx {
        env: "DENNO_GDN_DEC_GEMV",
        ptx: "kernels_mix_dn8.ptx",
        entries: &["dno_mix_gemv_q8_0_dn8"],
        path_env: "DENNO_MIX_DN8_PTX",
        on: crate::cuda::gdn_dec_gemv_dn8_on,
    },
    // task 422: mix の down の既定は **dn6** (1 ブロック 2 行 / 1 レーン 1 対、
    // lab t422b で採否)。dn5 の一般化で、PTX が欠けると `mix_dn6_plan` の門番で
    // v5 へ静かに落ちる (遅い) ので台帳に載せる。GDN 側 (`DENNO_GDN_DEC_GEMV=dn6`)
    // は lab で悪化したので既定 off。
    GatePtx {
        env: "DENNO_MIX_QK",
        ptx: "kernels_mix_dn6.ptx",
        entries: &["dno_mix_gemv_q8_0_dn6"],
        path_env: "DENNO_MIX_DN6_PTX",
        on: crate::cuda::mix_dn6_gate_on,
    },
    // task 382: mix の silu + up (Q8_0) + hc_mixed を 1 本に畳む版 (既定 on、
    // lab t382b で採否 yes)。PTX が欠けると静かに従来の 3 本経路へ落ちる (遅い) ので
    // 台帳に載せる。`DENNO_MIX_UPQ8=check` は比較モードで、これも融合版の PTX を使う。
    GatePtx {
        env: "DENNO_MIX_UPQ8",
        ptx: "kernels_mix_upmix_q8.ptx",
        entries: &["dno_mix_upmix_q8_0"],
        path_env: "DENNO_MIX_UPQ8_PTX",
        on: crate::cuda::mix_upq8_gate_on,
    },
    // task 437: 同じ env で選ぶ 1 対 = 4 レーンの up (既定 = u4f、lab t437b/t437d で
    // mix 段 -6.6〜-7.6%)。PTX が欠けると従来の融合版へ静かに落ちる (遅い) ので
    // こちらも台帳に載せる。
    GatePtx {
        env: "DENNO_MIX_UPQ8",
        ptx: "kernels_mix_up4.ptx",
        entries: &[
            "dno_mix_upmix_q8_up4",
            "dno_mix_upmix_q8_up4f",
            "dno_mix_upmix_q8_up4w",
            "dno_mix_upmix_q8_up4x",
        ],
        path_env: "DENNO_MIX_UP4_PTX",
        on: crate::cuda::mix_up4_gate_on,
    },
    GatePtx {
        env: "DENNO_DEC_EXP_SUMDEV",
        ptx: "kernels_dec_epi.ptx",
        entries: &["dno_dec_exp_sum"],
        path_env: "DENNO_DEC_EPI_PTX",
        on: crate::model::qwen4exp::dec_exp_sumdev_enabled,
    },
    // task 4312: expert の重み付き和に shared expert の down 出力 (デバイス) を
    // 同じ 1 発で足す (task 4300 の経路 + 係数 GEMV を GPU の裏へ + down の
    // 完了だけを待つ)。lab t4312a で採択。`DENNO_DEC_EXP_COMB_DEV=0` で切り戻し。
    GatePtx {
        env: "DENNO_DEC_EXP_COMB_DEV",
        ptx: "kernels_dec_epi.ptx",
        entries: &["dno_dec_exp_sum"],
        path_env: "DENNO_DEC_EPI_PTX",
        on: crate::model::exp_iq::exp_comb_dev_enabled,
    },
    GatePtx {
        env: "DENNO_DEC_SHARED_DEV",
        ptx: "kernels_dec_epi.ptx",
        entries: &["dno_dec_silu_mul"],
        path_env: "DENNO_DEC_EPI_PTX",
        on: crate::model::qwen4exp::dec_shared_dev_enabled,
    },
    // task 2465: shared expert の gate + up + silu*mul を 1 発に畳む版 (task 576、
    // 既定 on)。PTX が欠けると**静かに** gate/up の 2 発 + silu の 3 発経路へ落ち、
    // shared 段の起動が 96 -> 192 本/token に戻る (lab t576c: 0.46 -> 0.58 ms/token)。
    // `[sh-gu] ptx=none` の 1 行しか手掛かりが無いので台帳に載せる。
    GatePtx {
        env: "DENNO_DEC_SH_GU",
        ptx: "kernels_sh_gu.ptx",
        entries: &["dno_dec_sh_gateup_silu"],
        path_env: "DENNO_SH_GU_PTX",
        on: crate::cuda::sh_gu_on,
    },
    // task 4177: shared expert (Q8_0) を 1 warp = 1 行で回す版 (既定 on = gate/up だけ。
    // `DENNO_DEC_SH2=2` で down も、`=0` で切り戻し)。ncu で grid 80 x 64 =
    // 170 SM に 80 ブロック (waves/SM 0.02、occupancy 4.1%) だったので、行を warp に
    // 割り当てて k を 32 レーンで分担させた。nsys (t4177d): 17.11 -> 5.90 us/call。
    // PTX が欠けると静かに `dno_dec_sh_gateup_silu` (旧形) へ落ちる。
    GatePtx {
        env: "DENNO_DEC_SH2",
        ptx: "kernels_sh_gu2.ptx",
        entries: &["dno_dec_sh_gu2", "dno_dec_sh_dn2"],
        path_env: "DENNO_SH_GU2_PTX",
        on: crate::cuda::sh2_on,
    },
    // task 3610: 共有 expert の層ごとの束 (既定 on)。使う PTX は
    // `DENNO_DEC_SH_GU` の融合 1 発と v5 GEMV で、束が on でも融合の PTX が
    // 欠ければ従来の 2 発 + silu に落ちる (遅い)。同じ WARN が出るよう台帳に載せる。
    GatePtx {
        env: "DENNO_DEC_SH_PREBIND",
        ptx: "kernels_sh_gu.ptx",
        entries: &["dno_dec_sh_gateup_silu"],
        path_env: "DENNO_SH_GU_PTX",
        on: crate::cuda::sh_prebind_on,
    },
    // task 3720 / 3800: decode MoE の融合 (gate+up+silu を 1 起動)。既定 on に
    // した (lab t3800a/t3800b: experts 段の層内 GPU 時間 44.6 -> 43.6 us、silu の
    // 起動 3.2 -> 0.4 us、short decode -0.6%、md5 SAME)。PTX が欠けると
    // 静かに従来の 5 起動経路へ戻る (遅い) ので台帳に載せる。段 2 (down+和) は
    // 既定 off のまま `DENNO_DEC_FUSE_MOE=2` で選ぶ。
    GatePtx {
        env: "DENNO_DEC_FUSE_MOE",
        ptx: "kernels_moe_fuse.ptx",
        entries: &[
            "dno_moe_fuse_gu_iq2s",
            "dno_moe_fuse_gu_iq3xxs",
            "dno_moe_fuse_gu_iq3s",
            "dno_moe_fuse_gu_iq4xs",
            "dno_moe_fuse_gu_iq4nl",
            "dno_moe_fuse_gu_q2_0",
        ],
        path_env: "DENNO_DEC_FUSE_MOE_PTX",
        on: crate::model::exp_iq::fuse_moe_on,
    },
    GatePtx {
        env: "DENNO_GDN_SCAN2",
        ptx: "kernels_gdn_scan2.ptx",
        entries: &["dno_gdn_scan_sig2"],
        path_env: "DENNO_GDN_SCAN2_PTX",
        on: crate::cuda::gdn_scan2_on,
    },
    // task 592: 同じ scan の第 3 版 (逐次和の定数展開。値は第 2 版とビット一致) を
    // 既定 on にした (lab t592c: ssm 段 -2.8%)。第 3 版を先に選ぶので、PTX が
    // 欠けると静かに第 2 版へ落ちる (遅い) = 台帳に載せる。
    GatePtx {
        env: "DENNO_GDN_SCAN3",
        ptx: "kernels_gdn_scan3.ptx",
        entries: &["dno_gdn_scan_sig3"],
        path_env: "DENNO_GDN_SCAN3_PTX",
        on: crate::cuda::gdn_scan3_on,
    },
    // task 3510: conv + scan + gated norm を 1 起動にまとめ、列を nsplit ブロックへ
    // 割った連鎖カーネル。既定 on にした (lab t3510a: ssm 段 -1.0〜-1.8%)。
    // PTX が無い / 引数が 26 本でないと静かに scan3 へ落ちる (遅い) ので台帳に載せる。
    GatePtx {
        env: "DENNO_DEC_GDN_V3",
        ptx: "kernels_gdn_chain3.ptx",
        entries: &["dno_gdn_chain_v3"],
        path_env: "DENNO_GDN_CHAIN3_PTX",
        on: crate::cuda::gdn_chain3_on,
    },
    // task 3510: ba (beta/alpha の F32 matvec) を qkv GEMV (dn8) の起動へ融合した
    // 版 (task 3040)。lab t3510a で ssm 段 -3.2〜-3.8% を 2 ラウンド再現したので
    // 既定 on にした。PTX が無い / 引数が 11 本でないと静かに 2 起動へ落ちる。
    GatePtx {
        env: "DENNO_CUDA_GDN_DEC_V2",
        ptx: "kernels_gdn_dec_v2.ptx",
        entries: &["dno_gdn_dec_v2"],
        path_env: "DENNO_GDN_DEC_V2_PTX",
        on: crate::cuda::gdn_dec_v2_on,
    },
    GatePtx {
        env: "DENNO_GDN_PF_FAST",
        ptx: "kernels_gdn_pf.ptx",
        entries: &["dno_gdn_pf_scan128"],
        path_env: "DENNO_GDN_PF_PTX",
        on: crate::cuda::gdn_pf_fast_on,
    },
    GatePtx {
        env: "DENNO_PF_SCAN_FAST",
        ptx: "kernels_gdn_pf2.ptx",
        entries: &["dno_gdn_pf_scan64", "dno_gdn_pf_norm128"],
        path_env: "DENNO_GDN_PF2_PTX",
        on: crate::cuda::gdn_pf2_on,
    },
    // task 3536: GDN prefill の 3 パス (C=64) スキャン。task 3506 で text を直し、
    // task 3536 で「暖かい対」の wall 勝ち (-3.6% / -3.5%) を確認して既定 on。
    GatePtx {
        env: "DENNO_PF_GDN_C64",
        ptx: "kernels_gdn_pf_c64.ptx",
        entries: &["dno_gdn_c64_pre", "dno_gdn_c64_wy", "dno_gdn_c64_scan"],
        path_env: "DENNO_PF_GDN_C64_PTX",
        on: crate::cuda::gdn_pf_c64_on,
    },
    // task 3541: パス 3 の先頭次元パディング (同じ PTX の別 entry)。既定 on。
    GatePtx {
        env: "DENNO_PF_GDN_C64_PAD",
        ptx: "kernels_gdn_pf_c64.ptx",
        entries: &["dno_gdn_c64_scan_pad"],
        path_env: "DENNO_PF_GDN_C64_PTX",
        on: crate::cuda::gdn_pf_c64_pad_on,
    },
    // task 3611: パス 3 の 2 block/SM 版 (同じ PTX の別 entry)。既定 on。
    GatePtx {
        env: "DENNO_PF_GDN_C64_SMEM2",
        ptx: "kernels_gdn_pf_c64.ptx",
        entries: &["dno_gdn_c64_scan_lite"],
        path_env: "DENNO_PF_GDN_C64_PTX",
        on: crate::cuda::gdn_pf_c64_smem2_on,
    },
    // task 3866: パス 1 の生値 4 トークン先読み (値はビット一致)。既定 on。
    GatePtx {
        env: "DENNO_PF_GDN_C64_PRE2",
        ptx: "kernels_gdn_pre2.ptx",
        entries: &["dno_gdn_pre2"],
        path_env: "DENNO_PF_GDN_C64_PRE2_PTX",
        on: crate::cuda::gdn::gdn_pre2_on,
    },
    // task 4866: GDN prefill のパス 1 で q ヘッドと k ヘッドを別ブロックへ割り、
    // 1 ブロックの動的 smem を 66.8 KB -> 33.8 KB にする。P4857 の ncu で
    // `dno_gdn_pre2` は 1 block/SM・占有率 8.32% だった。値は pre2 とビット一致。
    // task 4866 の lab t4866a で 14k c64_pre が -34% (47.6/47.7 -> 31.4 ms)
    // だったので既定 on。`=0` で切り戻す。
    GatePtx {
        env: "DENNO_PF_GDN_PRE2_SPLIT",
        ptx: "kernels_gdn_pre2_split.ptx",
        entries: &["dno_gdn_pre2_split"],
        path_env: "DENNO_PF_GDN_PRE2_SPLIT_PTX",
        on: crate::cuda::gdn::gdn_pre2_split_on,
    },
    // task 3866: 出力 gated RMS norm の合体読み版。既定 on。
    GatePtx {
        env: "DENNO_PF_GDN_NORM2",
        ptx: "kernels_gdn_norm2.ptx",
        entries: &["dno_gdn_norm2"],
        path_env: "DENNO_PF_GDN_NORM2_PTX",
        on: crate::cuda::gdn::gdn_norm2_on,
    },
    // task 4441 / task 4476: GDN prefill のパス 2 (wy) を Rdec の行 stride 65 版
    // で撃ち、パス 3 も v 列 1/8 版 (`dno_gdn_c64_scan_opt3`) にする。値は
    // ビット一致 (置き場所と列の分割だけ)。task 4476 の lab t4476b / t4476c で
    // 14k `ssm` busy が -4.7% / -5.3% だったので既定 on。`=0` で切り戻す。
    GatePtx {
        env: "DENNO_PF_GDN_OPT4",
        ptx: "kernels_gdn_pf_c64.ptx",
        entries: &["dno_gdn_c64_wy_opt4", "dno_gdn_c64_scan_opt3"],
        path_env: "DENNO_PF_GDN_C64_PTX",
        on: crate::cuda::gdn_pf_c64_opt4_on,
    },
    // task 5107: GDN prefill のパス 2 (wy) を 512 スレッドのワイドブロック版
    // (`dno_gdn_c64_wy_opt5`、smem は opt4 と同じ 101,120 B) で撃つ。値は opt4 と
    // ビット一致。lab t5107c / t5107d の 14k で `ssm` busy が -16.2 / -17.7 ms
    // (-3.3% / -3.5%) だったので既定 on。`=0` で opt4 へ切り戻す。
    GatePtx {
        env: "DENNO_PF_GDN_OPT5",
        ptx: "kernels_gdn_pf_c64.ptx",
        entries: &["dno_gdn_c64_wy_opt5"],
        path_env: "DENNO_PF_GDN_C64_PTX",
        on: crate::cuda::gdn_pf_c64_opt5_on,
    },
    // 3636: 小さい nt (turn2 の 19 トークン) の hc mix down (Q8_0) を k 分割し、
    // 部分和を s 昇順で足す (決定論)。既定 on (lab t3636b)。
    GatePtx {
        env: "DENNO_PF_SMALL_SPLITK",
        ptx: "kernels_mix_sk.ptx",
        entries: &["dno_mix_sk_q8_0", "dno_mix_sk_reduce"],
        path_env: "DENNO_MIX_SK_PTX",
        on: || crate::cuda::pf_small_splitk_on(),
    },
    // 3666: 小さい nt の一般の Q8_0 射影 (ssm qkv/z/out、shared expert) を同じ
    // k 分割カーネルで回す (既定 off。lab t3666c の採否で決める)。
    GatePtx {
        env: "DENNO_PF_SMALL_SPLITK2",
        ptx: "kernels_mix_sk.ptx",
        entries: &["dno_mix_sk_q8_0", "dno_mix_sk_reduce"],
        path_env: "DENNO_MIX_SK_PTX",
        on: || crate::cuda::pf_small_splitk2_on(),
    },
    // 4056: hc mix の down (Q8_0) の k 分割テンソルコア GEMM は lab t4056e で
    // 採択され、`DEFAULT_ON_GATES` へ移した (ここには残さない)。
    GatePtx {
        env: "DENNO_PF_FULL_DEV",
        ptx: "kernels_pf2.ptx",
        entries: &["dno_pf2_qknorm_rope", "dno_pf2_gate_mul"],
        path_env: "DENNO_PF2_PTX",
        on: crate::model::qwen4exp::pf_full_dev_on,
    },
    // task 3571: 短い prefill チャンク (8..64 トークン) も常駐連鎖 / full 層の
    // デバイス連鎖に載せる。mix は kernels_pf.ptx、attn は kernels_pf2.ptx を使う
    // (どちらも上の行が既に監査する)。ここは attn 側 (pf2) を代表として載せる。
    GatePtx {
        env: "DENNO_PF_SMALL_DEV",
        ptx: "kernels_pf2.ptx",
        entries: &["dno_pf2_qknorm_rope", "dno_pf2_gate_mul"],
        path_env: "DENNO_PF2_PTX",
        on: crate::model::qwen4exp::pf_small_dev_on,
    },
    GatePtx {
        env: "DENNO_PF_FULL_FUSED",
        ptx: "kernels_pf3.ptx",
        entries: &["dno_pf3_gate_mul", "dno_pf3_gather"],
        path_env: "DENNO_PF3_PTX",
        on: crate::model::qwen4exp::pf_full_fused_on,
    },
    GatePtx {
        env: "DENNO_PF_TC_GEMM",
        ptx: "kernels_gemm_tc.ptx",
        entries: &["dno_gemm_tc_q8_0_w"],
        path_env: "DENNO_PF_TC_PTX",
        on: crate::cuda::pf_tc_gemm_on,
    },
    GatePtx {
        env: "DENNO_PF_TC_GEMM2",
        ptx: "kernels_gemm_tc2.ptx",
        entries: &[
            "dno_gemm_tc2_q8_0_w",
            "dno_gemm_tc2_q4k_w",
            "dno_gemm_tc2_q5k_w",
        ],
        path_env: "DENNO_PF_TC2_PTX",
        on: crate::cuda::pf_tc2_gemm_on,
    },
    GatePtx {
        env: "DENNO_PF_TC_SMALLN",
        ptx: "kernels_gemm_sn.ptx",
        entries: &["dno_gemm_sn_q8_0_w", "dno_gemm_sn_q4k_w"],
        path_env: "DENNO_PF_SN_PTX",
        on: crate::cuda::pf_tc_smalln_on,
    },
    GatePtx {
        env: "DENNO_PF_TC_SHARED2",
        ptx: "kernels_gemm_sn2.ptx",
        entries: &["dno_gemm_sn2_q8_0_w", "dno_gemm_sn2_q4k_w"],
        path_env: "DENNO_PF_SN2_PTX",
        on: crate::cuda::pf_tc_shared2_on,
    },
    GatePtx {
        env: "DENNO_PF_TC_SHARED3",
        ptx: "kernels_gemm_sn3.ptx",
        entries: &[
            "dno_gemm_sn3_q8_0_w",
            "dno_gemm_sn3_q4k_w",
            "dno_gemm_sn3_q5k_w",
            "dno_gemm_sn3_bf16_w",
        ],
        path_env: "DENNO_PF_SN3_PTX",
        on: crate::cuda::pf_tc_shared3_on,
    },
    GatePtx {
        env: "DENNO_PF_MIX_TC",
        ptx: "kernels_gemm_sn3.ptx",
        entries: &["dno_gemm_sn3_bf16_w"],
        path_env: "DENNO_PF_SN3_PTX",
        on: crate::cuda::pf_mix_tc_on,
    },
    GatePtx {
        env: "DENNO_PF_ATTN_TC",
        ptx: "kernels_attn_pf2.ptx",
        entries: &["dno_attention_prefill2"],
        path_env: "DENNO_PF_ATTN2_PTX",
        on: crate::cuda::pf_attn_tc_on,
    },
    GatePtx {
        env: "DENNO_PF_MIX_SPLIT",
        ptx: "kernels_mix_split.ptx",
        entries: &["dno_mix_split_gemm"],
        path_env: "DENNO_MIX_SPLIT_PTX",
        on: crate::cuda::mix_split_on,
    },
    GatePtx {
        env: "DENNO_PF_MIX_INJ2",
        ptx: "kernels_mix_inj2.ptx",
        entries: &["dno_mix_inj2_bf16"],
        path_env: "DENNO_MIX_INJ2_PTX",
        on: crate::cuda::mix_inj2_on,
    },
    // 3502: decode の KV ミラーを bf16 だけにする (prefill は f32 だけ) と
    // 波数基準の分割。PTX は 1602 と同じ dec6。
    GatePtx {
        env: "DENNO_DEC_KV_BF16_ONLY",
        ptx: "kernels_attn_dec6.ptx",
        entries: &["dno_attn_flashdec_t2b", "dno_kv_f32_to_bf16_d"],
        path_env: "DENNO_KV_BF16_PTX",
        on: crate::cuda::dec_kv_bf16_only_on,
    },
    // task 3917: 短い文脈でも bf16 の flash decoding (attn_dec6 の PTX を使う)。
    // lab t3917c/e/g の 3 run・40 サンプルで full 段 0.985 -> 0.888 ms/tok。
    GatePtx {
        env: "DENNO_DEC_FA_SHORT",
        ptx: "kernels_attn_dec6.ptx",
        entries: &["dno_attn_flashdec_t2b", "dno_kv_f32_to_bf16_d"],
        path_env: "DENNO_KV_BF16_PTX",
        on: crate::cuda::fa_short_on,
    },
    // task 3515 (br1650 の task 1650 を移植): decode の貪欲 head をデバイスで
    // argmax して 4 B だけ戻す (1 MB の logits D2H を消す)。PTX が無ければ
    // 従来の logits 経路へ fail closed。
    GatePtx {
        env: "DENNO_CUDA_DEV_ARGMAX",
        ptx: "kernels_dec_argmax.ptx",
        entries: &["dno_argmax_partial", "dno_argmax_final"],
        path_env: "DENNO_DEV_ARGMAX_PTX",
        on: crate::cuda::dev_argmax_enabled,
    },
    // task 3612: ステージング確保の再試行 (既定 on)。PTX 自体はストリーミング
    // 経路のものを使うが、**この 2 本が欠けるとストリーミングが黙って CPU 経路へ
    // 落ちる**ので、既定 on のゲートとして起動時に監査する (欠落を WARN に出す)。
    GatePtx {
        env: "DENNO_PF_STAGE_WAIT",
        ptx: "kernels_exp_iq_pf.ptx",
        entries: &[
            "dno_exp_pf_iq2s",
            "dno_exp_pf_iq3xxs",
            "dno_exp_pf_iq3s",
            "dno_exp_pf_iq4xs",
            "dno_exp_pf_iq4nl",
            "dno_exp_pf_q2_0",
        ],
        path_env: "DENNO_EXP_PF_PTX",
        on: crate::model::exp_pf::stage_wait_on,
    },
    GatePtx {
        env: "DENNO_PF_STAGE_WAIT",
        ptx: "kernels_exp_k_pf.ptx",
        entries: &[
            "dno_exp_k_pf_q4k",
            "dno_exp_k_pf_q5k",
            "dno_exp_k_pf_q6k",
            "dno_exp_k_pf_q5_1",
            "dno_exp_k_pf_q8_0",
        ],
        path_env: "DENNO_EXP_K_PF_PTX",
        on: crate::model::exp_pf::stage_wait_on,
    },
    // 3645: IQ 系 expert GEMV の x 1 ブロック先読み。無いと v2/v3 へ。
    GatePtx {
        env: "DENNO_DEC_EXP_IQ_LD2",
        ptx: "kernels_exp_iq_ld2.ptx",
        entries: &[
            "dno_exp_gemv_iq2s",
            "dno_exp_gemv_iq3xxs",
            "dno_exp_gemv_iq3s",
            "dno_exp_gemv_iq4xs",
            "dno_exp_gemv_iq4nl",
            "dno_exp_gemv_q2_0",
            "dno_exp_silu_mul",
        ],
        path_env: "DENNO_EXP_IQ_LD2_PTX",
        on: crate::cuda::iq_ld2_on,
    },
    // task 4080: IQ4_NL の down を 2 行 / warp (8 レーン / 32 要素ブロック) で回す。
    // lab t4080b で down 16.7 -> 13.6 us/層 (-18%)、experts 段 -6.9%、text 健全。
    // PTX が無い / エントリが無いときは既存の down カーネルで回す (値は元から
    // ビット一致しないので性能だけのゲート)。
    GatePtx {
        env: "DENNO_DEC_EXP_DN2",
        ptx: "kernels_exp_iq_dn2.ptx",
        entries: &["dno_exp_gemv_iq4nl_x2"],
        path_env: "DENNO_EXP_IQ_DN2_PTX",
        on: crate::model::exp_iq::exp_dn2_enabled,
    },
    // task 5141: IQ4_NL の down を 1 warp = 4 行 / 1 ブロック 16 行にして grid を
    // 1 wave に収める版 (既定 on。lab t5141b: 同じ nseg のカーネル時間 -13〜-17%、
    // 短い decode 9.0 -> 8.8 ms/tok、md5 は off と同一)。`=0` で x2 に戻る。
    // 段 2 (`=2`) の `_wave1s` は sector を減らすが ncu で wave1 より遅い (17.2 -> 19.9 us)。
    GatePtx {
        env: "DENNO_DEC_EXP_IQ4NL_WAVE1",
        ptx: "kernels_exp_iq_dn2.ptx",
        entries: &["dno_exp_gemv_iq4nl_wave1", "dno_exp_gemv_iq4nl_wave1s"],
        path_env: "DENNO_EXP_IQ_DN2_PTX",
        on: crate::model::exp_iq::exp_dn2_wave1_on,
    },
    // task 3836: 小さい nt の hc mix を 3 起動 (norm / down / up) に畳む。既定 on。
    // PTX が無い / エントリが 3 本でない回は従来の鎖へ静かに落ちる (値は同じ) ので
    // 台帳に載せて起動時に WARN を出す。
    GatePtx {
        env: "DENNO_PF_MIX_FUSE",
        ptx: "kernels_mix_fuse.ptx",
        entries: &["dno_mix_fuse_norm", "dno_mix_fuse_down", "dno_mix_fuse_up"],
        path_env: "",
        on: crate::cuda::pf_mix_fuse_on,
    },
    // task 3861: prefill の expert グループを int8 の tensor core で回す
    // (`kernels_exp_iq_tc8.cu`)。既定 on (lab t3861a: c8000_cold の experts
    // gpu_busy -15.7%)。PTX が無い / エントリが 4 本でない回は bf16 版へ落ちる。
    GatePtx {
        env: "DENNO_PF_IQ3_TC_FUSE",
        ptx: "kernels_exp_iq_tc8.ptx",
        entries: &[
            "dno_exp_tc8_gu_iq2s",
            "dno_exp_tc8_gu_iq3xxs",
            "dno_exp_tc8_dn_iq4nl",
            "dno_exp_tc8_dn_q2_0",
        ],
        path_env: "DENNO_EXP_TC8_PTX",
        on: crate::model::exp_pf::tc8_fuse_on,
    },
    // task 3946: tc8 版の活性の量子化を出力タイルのブロックの外へ出した版。
    // 既定 on (lab t3946e: 14k cold の experts gpu_busy -14.4% / -15.3%、
    // gpu_busy 合計 -5.3% / -7.1%)。PTX が無い / エントリが 5 本でない回は
    // tc8 版へ落ちる (値は同じ)。
    GatePtx {
        env: "DENNO_PF_TC8_AQ",
        ptx: "kernels_exp_iq_tc8q.ptx",
        entries: &[
            "dno_exp_tc8q_quant",
            "dno_exp_tc8q_gu_iq2s",
            "dno_exp_tc8q_gu_iq3xxs",
            "dno_exp_tc8q_dn_iq4nl",
            "dno_exp_tc8q_dn_q2_0",
        ],
        path_env: "DENNO_EXP_TC8Q_PTX",
        on: crate::model::exp_pf::tc8_aq_on,
    },
    // task 4056: hc mix の down (Q8_0) を k 分割し、重みを連続読みするテンソル
    // コア GEMM (up も同じカーネルを nsplit = 1 で使う)。縮約は
    // kernels_mix_sk.ptx の `dno_mix_sk_reduce` をそのまま使う (上の行が監査する)。
    // 既定 on (lab t4056e: mix 段 busy 466.8 -> 378.4 ms、-19.0%)。
    GatePtx {
        env: "DENNO_PF_MIX_TCSK",
        ptx: "kernels_mix_tcsk.ptx",
        entries: &["dno_mix_tcsk_q8_0"],
        path_env: "DENNO_MIX_TCSK_PTX",
        on: || crate::cuda::pf_mix_tcsk_on(),
    },
    // task 4131: hc combine をトークン単位 + float4 で回し、sigmoid を
    // 1 ブロック hc 回に減らす (`kernels_pf.cu` の `dno_pf_combine_v2`)。
    // 既定 on (lab t4131b: 14k の `other` 段 gpu busy 185 -> 105 ms = -43%)。
    // PTX は v1 と同じ `kernels_pf.ptx`。エントリが無ければ v1 のまま撃つ。
    GatePtx {
        env: "DENNO_PF_COMBINE2",
        ptx: "kernels_pf.ptx",
        entries: &["dno_pf_combine_v2"],
        path_env: "DENNO_PF_COMBINE2_PTX",
        on: crate::cuda::pf_combine2_on,
    },
    // task 4106 / task 4221: tc8q 版の smem の bank 衝突を消した第 2 版
    // (`kernels_exp_iq_tc8q2.cu`)。既定 on (lab t4221a/b: 14k cold の experts
    // gpu_busy -4.9% / -4.6%、gpu_busy 合計 -1.8% / -1.7%)。PTX が無い /
    // エントリが 7 本でない回は tc8q 版へ落ちる (値は同じ)。
    GatePtx {
        env: "DENNO_PF_TC8Q2",
        ptx: "kernels_exp_iq_tc8q2.ptx",
        entries: &[
            "dno_exp_tc8q2_quant",
            "dno_exp_tc8q2_gu_iq2s",
            "dno_exp_tc8q2_gu_iq3xxs",
            "dno_exp_tc8q2_gu_iq2s_o3",
            "dno_exp_tc8q2_gu_iq3xxs_o3",
            "dno_exp_tc8q2_dn_iq4nl",
            "dno_exp_tc8q2_dn_q2_0",
        ],
        path_env: "DENNO_EXP_TC8Q2_PTX",
        on: crate::model::exp_pf::tc8q2_on,
    },
    // task 4271 / 4286: prefill の Q8_0 射影 (ssm の qkv / z / out) を int8 mma で
    // 回す (活性の量子化をタイルの外へ出した版)。task 4286 で既定 on へ移した
    // (`DENNO_PF_Q8_I8MMA=0` で切り戻し)。PTX が無いと従来の GEMM へ。
    // lab t4271d (14k): total gpu_busy 2,716.2 -> 2,630.9 ms (-3.14%)、
    // ssm 段 817.9 -> 737.2 ms (-9.9%)、Q8_0 射影カーネル全体 783.9 -> 673.5 ms。
    GatePtx {
        env: "DENNO_PF_Q8_I8MMA",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant", "dno_gemm_tc_i8_w"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_q8_i8mma_on,
    },
    // task 4296: 行スケール版 (quant2 + w3)。活性の量子化の粒度を 32 要素
    // ブロックから行へ広げ、GEMM の内側から dX の乗算を消した版。
    // lab t4296b (14k): ssm 段 725.6 -> 542.9 ms (-25.2%)、total gpu_busy
    // 2,578.2 -> 2,405.1 ms (-6.7%)、3,826 の ssm 198.1 -> 150.6 ms (-24.0%)。
    // 他の段は不変 (full 475.4 / experts 907 / mix 378)。既定 on (`=0` で戻る)。
    GatePtx {
        env: "DENNO_PF_Q8_I8MMA3",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_q8_i8mma3_on,
    },
    // task 4316: full 層の Q8_0 射影 (融合 qkv / out) を ssm と同じ行スケール
    // int8 GEMM で回す。ssm の Q8_I8MMA3 と同じ PTX を使う。既定 on
    // (`DENNO_PF_FULL_I8MMA=0` で従来の tc2 / v1 へ戻る)。
    GatePtx {
        env: "DENNO_PF_FULL_I8MMA",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_full_i8mma_on,
    },
    // task 4697 / 4745: MoE prefill の accum + hc combine の融合。depth8k の
    // 静かな 2 組で 14k の `other` busy が -34.9 / -35.7 ms、total gpu_busy が
    // -130.1 ms (14k はビット一致 md5 37078bf1)。既定 on (`=0` で戻る)。
    GatePtx {
        env: "DENNO_PF_EXP_HC_FUSE",
        ptx: "kernels_pf.ptx",
        entries: &["dno_pf_accum_hc"],
        path_env: "DENNO_PF_PTX",
        on: crate::cuda::pf_exp_hc_fuse_on,
    },
    // task 4722: prefill hc mix の末尾 3 段 (mixed / inject / inject の 1/hc) を
    // 2 起動に畳む。lab t4722c (nsys) で 864 呼び出しの
    // mixed_fs 73.5 + inj2 59.7 + inj 0.7 = 133.8 ms ->
    // fuse 81.6 + red 1.3 = 82.8 ms (-51.0 ms / -38%)、14k の mix busy
    // 502.6 -> 385.2 ms だったので**既定 on** (`DENNO_PF_MIX_NON_GEMM_FUSE=0`
    // で従来の 2 段へ戻る)。PTX が無い / 形が合わない回は従来へ落ちる。
    // task 4806 (int-auto への再上陸): lab t4806c の depth8kaux A/B/B/A で
    // 14k の mix busy 382.7 -> 340.6 ms (-42.1)、total gpu_busy 2143.3 ->
    // 2100.4 ms (-2.0%)、launches -670。t4806b では -55.4 ms。stage / decode の
    // 1% 超の退行なし、VRAM 増 0。
    GatePtx {
        env: "DENNO_PF_MIX_NON_GEMM_FUSE",
        ptx: "kernels_mix_nongemm.ptx",
        entries: &["dno_pf_mix_nongemm_fuse", "dno_pf_mix_nongemm_red"],
        path_env: "DENNO_MIX_NONGEMM_PTX",
        on: crate::cuda::pf_mix_nongemm_on,
    },
];

// ---------------------------------------------------------------------------
// task 3110: 既定 off のうち PTX を必要とする opt-in ゲートの台帳
// ---------------------------------------------------------------------------
//
// `DEFAULT_ON_GATES` は既定 on のゲートだけを持つ。既定 off のゲートは、
// 明示的に on にしたときにだけ PTX が要るので起動時監査の対象外だった。
// そのため `DENNO_CUDA_*=1` にしたのに PTX が無い / エントリが無い場合、
// 呼び出し側が静かに従来経路へ落ちても起動ログには何も出ない。
//
// ここには「on にしたとき PTX を読む」opt-in ゲートだけを載せる。on の
// ゲートが 1 本も無ければ監査行は出さない (既定の起動ログは 1 行のまま)。
//
// 載せない opt-in ゲート (PTX を読まない):
//   - `DENNO_CUDA_KV_Q8_KEEP_F32` (KV_Q8 の値スイッチ)
//   - `DENNO_CUDA_GDN_POOL` (状態の連結レイアウトだけ)
//   - `DENNO_CUDA_L2_PERSIST` / `DENNO_CUDA_PDL` (ドライバ API)
//   - `DENNO_CUDA_PF_CHUNK_AUTO` (チャンク形の選択だけ)
//   - `DENNO_CUDA_DEC_MT_ATTN` (既定 on の pf 系 PTX を使う。欠落は
//     `pf2_warn` が既に出す)
//   - `DENNO_CUDA_FAST_INIT` (起動時の構築を 1 回にするだけ)
#[cfg(feature = "cuda")]
pub const OPT_IN_PTX_GATES: &[GatePtx] = &[
    // task 4996: prefill hc mix の up (Q8_0) + mixed + inject 部分和を 1 起動に
    // 畳む (`dno_pf_mix_upmixed_q8`、kernels_mix_nongemm.ptx)。**既定 off のまま**。
    // lab t4996b/t4996c で 1 呼び出し 670 us = 置き換える 2 段 (191 us) の 3.5 倍
    // 遅かった (up の MAC は int8 TC の方が dp4a より 6.6 倍速い)。
    GatePtx {
        env: "DENNO_PF_MIX_ELEM_OPT",
        ptx: "kernels_mix_nongemm.ptx",
        entries: &["dno_pf_mix_upmixed_q8"],
        path_env: "DENNO_MIX_NONGEMM_PTX",
        on: crate::cuda::pf_mix_elem_opt_on,
    },
    // task 4387: GDN prefill のパス 3 を v 列 1/8 版 (`dno_gdn_c64_scan_opt3`、
    // 384 ブロック / smem 25.6 KB) で撃つ。既定 off。
    GatePtx {
        env: "DENNO_PF_GDN_OPT3",
        ptx: "kernels_gdn_pf_c64.ptx",
        entries: &["dno_gdn_c64_scan_opt3"],
        path_env: "DENNO_PF_GDN_C64_PTX",
        on: crate::cuda::gdn_pf_c64_opt3_on,
    },
    // 1602: decode の KV ミラーを bf16 で持つ。PTX が無いと f32 の第 3 版へ。
    GatePtx {
        env: "DENNO_CUDA_KV_BF16",
        ptx: "kernels_attn_dec6.ptx",
        entries: &["dno_attn_flashdec_t2b", "dno_kv_f32_to_bf16_d"],
        path_env: "DENNO_KV_BF16_PTX",
        on: crate::cuda::kv_bf16_on,
    },
    // 2470: decode の KV を Q8_0 で持つ。PTX が無いと f32 の attention へ。
    GatePtx {
        env: "DENNO_CUDA_KV_Q8",
        ptx: "kernels_attn_kvq8.ptx",
        entries: &["dno_attn_kvq8_decode", "dno_kvq8_pack_row"],
        path_env: "DENNO_CUDA_KV_Q8_PTX",
        on: crate::cuda::kv_q8::gate_on,
    },
    // 860: qk-norm + rope + KV 行追記の融合。PTX が無いと従来の 2 段へ。
    GatePtx {
        env: "DENNO_CUDA_FUSED_QKV_POST",
        ptx: "kernels_qkv_post.ptx",
        entries: &["dno_dec_qknorm_rope_kv"],
        path_env: "DENNO_QKV_POST_PTX",
        on: crate::cuda::qkv_post::fused_qkv_post_on,
    },
    // int8 mma の prefill GEMM。PTX が無いと従来の GEMM へ。
    GatePtx {
        env: "DENNO_CUDA_MMA_I8",
        ptx: "kernels_gemm_tc3.ptx",
        entries: &["dno_gemm_tc3_i8_w"],
        path_env: "DENNO_CUDA_MMA_I8_PTX",
        on: crate::cuda::mma_i8_on,
    },
    // 940: IQ3_XXS / IQ3_S の decode GEMV を LUT 版で回す。無いと v2/v3 へ。
    GatePtx {
        env: "DENNO_CUDA_IQ3_LUT_OPT",
        ptx: "kernels_exp_iq_lut.ptx",
        entries: &["dno_exp_gemv_iq3xxs_lut", "dno_exp_gemv_iq3s_lut"],
        path_env: "DENNO_EXP_IQ_LUT_PTX",
        on: crate::model::exp_iq::iq_lut_enabled,
    },
    // 3015: 多トークン検証の Q8_0 多列 GEMV。無いと従来の GEMM へ。
    GatePtx {
        env: "DENNO_CUDA_DEC_MT_MCOL",
        ptx: "kernels_mix_mcol.ptx",
        entries: &["dno_mix_gemv_q8_0_mcol"],
        path_env: "DENNO_MIX_MCOL_PTX",
        on: crate::cuda::dec_mt_mcol_on,
    },
    // 3025: 多トークン検証の MoE 段。無いと単行経路へ。
    GatePtx {
        env: "DENNO_CUDA_DEC_MT_EXP",
        ptx: "kernels_exp_mt.ptx",
        entries: &[
            "dno_exp_gemv_mt_iq2s",
            "dno_exp_gemv_mt_iq3xxs",
            "dno_exp_gemv_mt_iq4xs",
            "dno_exp_gemv_mt_iq4nl",
        ],
        path_env: "DENNO_EXP_MT_PTX",
        on: dec_mt_exp_on,
    },
    // task 3946: tc8 版の活性の量子化を出力タイルのブロックの外へ出した版。
    // 既定 off。PTX が無い / エントリが 5 本でない回は tc8 版へ落ちる。
    // task 3946 (3/n) で既定 on になったので [`DEFAULT_ON_GATES`] へ移した。
    // task 4106: tc8q 版の smem の bank 衝突を消した第 2 版は task 4221 で
    // 既定 on になったので [`DEFAULT_ON_GATES`] へ移した (ここには残さない)。
    // task 4296: 行スケール版 (quant2 + w3/w4)。w3 は既定 on になったので
    // [`DEFAULT_ON_GATES`] へ移した。ここには w4 (BM 128、既定 off) だけ残す。
    GatePtx {
        env: "DENNO_PF_Q8_I8MMA4",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w4"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_q8_i8mma4_on,
    },
    // task 4656: w3o の占有を上げる版 (`dno_gemm_tc_i8_w3p`)。1 ブロックの
    // 出力行を 64 -> 32 にして smem 18,432 B / アキュムレータ 32 本 /
    // `__launch_bounds__(256, 2)` とし、2 ブロック/SM (33.3%) を狙う。
    // 数値は w3 とビット一致。既定 off。
    GatePtx {
        env: "DENNO_PF_I8W3_OPT2",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3p"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_i8w3_opt2_on,
    },
    // task 4946: hc mix の down (Q8_0, k = 10,240) を ssm と同じ行スケール int8
    // テンソルコア GEMM で撃つ。PTX は ssm / full と共通 (`quant2` + `w3`)、
    // 量子化した活性の置き場は既存の作業域から借りるので常駐は 0 MiB。
    // 既定 off (採否は lab で決める)。
    GatePtx {
        env: "DENNO_PF_MIX_I8BUNDLE",
        ptx: "kernels_gemm_tc_i8.ptx",
        entries: &["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3"],
        path_env: "DENNO_PF_Q8_I8MMA_PTX",
        on: crate::cuda::pf_mix_i8bundle_on,
    },
];

/// `DENNO_CUDA_DEC_MT_EXP` の実行時ゲート (既定 off)。
///
/// `cuda::exp_mt` は値の解釈関数だけを公開しているので、ここで env を読む。
/// 監査は起動時に 1 回だけ呼ぶ (ホットパスではない)。
#[cfg(feature = "cuda")]
fn dec_mt_exp_on() -> bool {
    crate::cuda::exp_mt::dec_mt_exp_from_value(
        std::env::var("DENNO_CUDA_DEC_MT_EXP").ok().as_deref(),
    )
}

// ---------------------------------------------------------------------------
// task 2155: 既定 off の実験ゲートの台帳
// ---------------------------------------------------------------------------
//
// 既定 off のゲートは `DEFAULT_ON_GATES` に載らない (PTX が無くても既定の挙動は
// 変わらない)。その代わり「未設定なら必ず off」を 1 箇所に固定する。台帳は
// (env 名, 解釈関数) の組で、[`default_off_gate_probe`] が `None` (未設定) を
// 与えて実際に呼ぶ (env は読まないので、テスト実行時の環境に左右されない)。
//
// kernel_invariants はこの台帳のテキストと、ソース中の `DENNO_CUDA_*` /
// `DENNO_MTP_*` の集合を突き合わせる。新しい実験ゲートを足して台帳へ入れ忘れると
// 落ちる (= 既定 off の監査対象から静かに外れることがない)。

/// 既定 off の実験ゲート 1 本。
#[cfg(feature = "cuda")]
pub struct OffGate {
    /// ゲートの env 名。
    pub env: &'static str,
    /// 値の解釈関数。`None` は未設定。
    pub parse: fn(Option<&str>) -> bool,
}

/// 既定 off の実験ゲートの台帳 (`DENNO_CUDA_*` / `DENNO_MTP_*`)。
///
/// 並びは decode → prefill → その他の順。ここに載るゲートは
/// [`default_off_gate_probe`] が未設定で false を返すことを実行時に確かめる。
#[cfg(feature = "cuda")]
pub const DEFAULT_OFF_GATES: &[OffGate] = &[
    // task 4420: decode 中に触れた expert を prefill の追い出しから守る
    // (VRAM は増やさない。lab の A/B で採否を決める)。
    OffGate {
        env: "DENNO_DEC_EXP_HIT2",
        parse: crate::model::expert_vram::dec_exp_hit2_from_value,
    },
    // task 4430: decode の mix 鎖 (H2D → down/up GEMV → hc_mixed → ルータ
    // GEMV → D2H) を層ごとに CUDA Graph 1 発へ畳む (VRAM 0 追加。既定 off)。
    OffGate {
        env: "DENNO_DEC_LAYER_GRAPH",
        parse: crate::cuda::dec_layer_graph::parse_enabled,
    },
    // task 4475: defer した mix 鎖の drain 待ち (`seg_ev::wait(8)`) を省く。
    // 鎖は null ストリームなので順序で守られ、defer はホストに何も書いていない
    // (値・発行順は不変。同期の本数だけが減る。既定 off)。
    OffGate {
        env: "DENNO_DEC_MIX_NOSYNC2",
        parse: crate::cuda::mix_nosync2_from_value,
    },
    // task 4460: k 分割 GEMM (`dno_mix_sk_q8_0`) の共有メモリ行 stride を
    // 32 -> 33 にして 16-way の銀行衝突を消す (`dno_mix_sk_q8_0p`。値はビット一致)。
    // ncu t4460a は shared の excessive wavefront 87% / Est. Speedup 81.9% と
    // 出した。既定 off (採否は lab の A/B で決める)。
    OffGate {
        env: "DENNO_DEC_MIX_OPT3",
        parse: crate::cuda::dec_mix_opt3_from_value,
    },
    // task 4455: decode のルータ softmax + top-k をデバイスで回し、ホストへは
    // k 個の index / 重み / rowsum だけ降ろす (値は丸め順だけが変わる。既定 off)。
    OffGate {
        env: "DENNO_DEC_MOE_DEVCHAIN",
        parse: crate::cuda::router_devchain::devchain_from_value,
    },
    // task 4450: decode の層間の待ち (mix → ssm / full / moe) を文脈全体の drain
    // から null ストリームのイベント 1 本へ狭める (値・発行順は不変。既定 off)。
    OffGate {
        env: "DENNO_DEC_NOSYNC_MIX",
        parse: crate::cuda::dec_nosync_mix_from_value,
    },
    // task 4480: decode の層ごとの待ち (full attn 12 + expert 46) を
    // `cuStreamSynchronize` 1 発に畳む (待つ範囲と値は不変。既定 off)。
    OffGate {
        env: "DENNO_DEC_DEFWAIT_CUT",
        parse: crate::model::dec_defwait::from_value,
    },
    // task 4080: decode の expert 和を 4 アキュムレータ版で回す (足す順が変わる)。
    OffGate {
        env: "DENNO_DEC_EXP_SUM4",
        parse: crate::model::exp_iq::exp_sum4_from_value,
    },
    // task 4425: ssm の out / full の wo 投影を、重み 1 行を 4 バイトで協調ロード
    // してから 4 レーンで読む版 (dn7c) で撃つ (VRAM 0 追加、値は dn7 とビット一致)。
    OffGate {
        env: "DENNO_DEC_OUT_COAL",
        parse: crate::cuda::dec_out_coal_from_value,
    },
    OffGate {
        env: "DENNO_CUDA_KV_BF16",
        parse: crate::cuda::parse_kv_bf16,
    },
    // task 2470: decode full attention の KV を Q8_0 で持つ原型 (f32 の 26.6 %)。
    OffGate {
        env: "DENNO_CUDA_KV_Q8",
        parse: crate::cuda::kv_q8::parse_gate,
    },
    OffGate {
        env: "DENNO_CUDA_KV_Q8_KEEP_F32",
        parse: crate::cuda::kv_q8::parse_gate,
    },
    OffGate {
        env: "DENNO_CUDA_FUSED_QKV_POST",
        parse: crate::cuda::fused_qkv_post_from_value,
    },
    OffGate {
        env: "DENNO_CUDA_MMA_I8",
        parse: crate::cuda::mma_i8_from_value,
    },
    // task 4271 の prefill Q8_0 int8 射影は task 4286 で既定 on になったので
    // [`DEFAULT_ON_GATES`] へ移した (ここには残さない)。
    OffGate {
        env: "DENNO_CUDA_IQ3_LUT_OPT",
        parse: crate::model::exp_iq::iq_lut_from_value,
    },
    OffGate {
        env: "DENNO_CUDA_GDN_POOL",
        parse: crate::cuda::parse_gdn_pool,
    },
    OffGate {
        env: "DENNO_CUDA_L2_PERSIST",
        parse: crate::cuda::l2::parse_enabled,
    },
    OffGate {
        env: "DENNO_CUDA_PDL",
        parse: crate::cuda::pdl::parse_enabled,
    },
    // task 2490: prefill の形 (チャンク / タイル) の自動選択を expert 経路に
    // 合わせる (dev MoE が落ちるモデルではタイルを上げない)。
    OffGate {
        env: "DENNO_CUDA_PF_CHUNK_AUTO",
        parse: crate::model::exp_pf::chunk_auto_from_value,
    },
    // task 3015: 多トークン検証 (`forward_verify_m`) の SSM / HC-mix 射影を
    // 重み 1 回読みの多列 (m = 2..=4) Q8_0 GEMV で回す (task 2435 のカーネルを
    // SSM 側にも配線し、ゲートを 1 本にまとめた)。
    OffGate {
        env: "DENNO_CUDA_DEC_MT_MCOL",
        parse: crate::cuda::dec_mt_mcol_from_value,
    },
    // task 3020: 多トークン検証 (`forward_verify_m`、m = 2..=4) の full attention
    // 層を、pf のデバイス連鎖 (qkv 射影 + qk-norm + rope + KV 追記 + 因果
    // multi-query attention + 出力射影) で閉じる。既定 off。
    OffGate {
        env: "DENNO_CUDA_DEC_MT_ATTN",
        parse: crate::cuda::dec_mt_attn_from_value,
    },
    // task 3025: 多トークン検証の MoE 段を多列 expert カーネルで回す
    // (1 行の演算列は pf と同一)。既定 off。
    OffGate {
        env: "DENNO_CUDA_DEC_MT_EXP",
        parse: crate::cuda::exp_mt::dec_mt_exp_from_value,
    },
    // task 3876: prefill attention v5 (1 ブロック 80 行で K/V の読みを -20%)。
    // 既定 off (lab の A/B で採否を決める)。PTX が無ければ v4 へ落ちる。
    OffGate {
        env: "DENNO_PF_ATTN_BQ80",
        parse: crate::cuda::pf_attn_bq80_from_value,
    },
    // task 4387: GDN prefill のパス 3 を v 列 1/8 版 (`dno_gdn_c64_scan_opt3`) で
    // 撃つ。lab t4387b の ncu で scan_lite が「grid 192 = 0.56 ウェーブ /
    // 達成占有 19% / shared の余剰ウェーブフロント 52%」だったため、v 列を
    // 16 に割って 384 ブロック・smem 25.6 KB にする。値は scan_lite と
    // ビット一致 (列の分割だけ)。既定 off。採否は lab の A/B で決める。
    OffGate {
        env: "DENNO_PF_GDN_OPT3",
        parse: crate::cuda::gdn_pf_c64_opt3_from_value,
    },
    // task 3941 の `DENNO_PF_UP_RING` は **既定 on** にした (lab t3941a /
    // t3941b)。PTX を読まないゲートなので `DEFAULT_ON_GATES` には載せない
    // (task 3637 / 3711 と同じ扱い)。既定 on は `model::exp_pf::DEFAULT_UP_RING`
    // と kernel_invariants の `t3941_up_ring_is_depth_driven_and_bounded` が固定する。
    // task 3917: full 層の qkv / 出力投影を dn8 (mix と同じ PTX) で撃つ。
    // 既定 off (lab t3917g: qkv は短い文脈で GPU -5 % / wall 同じ、wo は +13 % で負け)。
    OffGate {
        env: "DENNO_DEC_FA_DN8",
        parse: crate::cuda::fa_dn8_gate_from_value,
    },
    // task 4211: ba2 の大きい nt の呼びの形を出す診断。**値を変えない**。
    OffGate {
        env: "DENNO_PF_BA_LOG",
        parse: crate::cuda::pf_ba_log_from_value,
    },
    // task 4206: 従来 SIMT 量子 GEMM (`dno_gemm_q8_0_w` 等) に落ちた呼び出しの
    // `(site, nt, k, n)` をラボのログへ出す診断。**値を変えない** (既定 off)。
    OffGate {
        env: "DENNO_PF_GEMM_LOG",
        parse: crate::cuda::pf_gemm_log_from_value,
    },
    // task 3946: tc8 版の活性の量子化を出力タイルのブロックの外へ出す
    // (`kernels_exp_iq_tc8q.cu`)。task 3946 (3/n) で既定 on になったので
    // [`DEFAULT_ON_GATES`] へ移した (ここには残さない)。
    // task 4106: tc8q 版の smem の bank 衝突を消した第 2 版
    // (`kernels_exp_iq_tc8q2.cu`) は task 4221 で既定 on になったので
    // [`DEFAULT_ON_GATES`] へ移した (ここには残さない)。
    // task 4296: Q8_0 射影の行スケール版のうち BM 128 の w4。lab t4296b で
    // w3 (BM 256) に負けたので既定 off のまま残す。
    OffGate {
        env: "DENNO_PF_Q8_I8MMA4",
        parse: crate::cuda::pf_q8_i8mma4_from_value,
    },
    // task 4396: w3 の重みを 4 B/8 B 整列へ詰め替えて読む版 (pack5 + w6)。
    // task 4321 は既定 on だったが、192 MiB の常駐 LRU が depth8kaux の
    // layer 36 で cuMemAlloc を枯らした。1 本ぶんのスクラッチを prefill の
    // 終わりに捨てる形に直したが、lab t4396c の 14k total gpu_busy は -0.3%
    // (条件 -1.2%) なので既定 off のまま (`DENNO_PF_Q8_I8MMA5=1` で on)。
    OffGate {
        env: "DENNO_PF_Q8_I8MMA5",
        parse: crate::cuda::pf_q8_i8mma5_from_value,
    },
    // task 4656: 2 ブロック/SM 版 (`dno_gemm_tc_i8_w3p`)。数値は w3 と
    // ビット一致。lab の A/B 待ちで既定 off。
    OffGate {
        env: "DENNO_PF_I8W3_OPT2",
        parse: crate::cuda::pf_i8w3_opt2_from_value,
    },
    // task 4946: hc mix の down を ssm と同じ int8 テンソルコア GEMM で撃つ。
    // 量子化した活性の置き場は既存の prefill 作業域から借りるので常駐 0 MiB。
    // 採否は lab の A/B で決める (既定 off)。
    OffGate {
        env: "DENNO_PF_MIX_I8BUNDLE",
        parse: crate::cuda::pf_mix_i8bundle_from_value,
    },
    // task 4996: prefill hc mix の up + mixed + inject 部分和の融合。lab で
    // 3.5 倍遅かったので既定 off のまま (opt-in 台帳と対)。
    OffGate {
        env: "DENNO_PF_MIX_ELEM_OPT",
        parse: crate::cuda::pf_mix_elem_from_value,
    },
    // task 4411: expert の前倒し転送 (写し + 非同期 H2D) を専用の背景ワーカー
    // スレッドで行い、窓の広さに関係なく全層で動かす。**既定 off**。
    // `DENNO_PF_EXP_BG_DMA_MB` は 1 層ぶんの上限 (MiB) で、真偽ゲートではない。
    OffGate {
        env: "DENNO_PF_EXP_BG_DMA",
        parse: crate::cuda::bg_dma_from_value,
    },
    // task 4416: prefill expert の gu (IQ2_S / IQ3_XXS) を BM=256 / 512 スレッドで
    // 回し、重みタイルのデコードを半分にする版 (`kernels_exp_iq_tc8q3.cu` の
    // `dno_exp_tc8q3_gu_*_bm256`)。**既定 off** (lab の A/B 待ち)。
    OffGate {
        env: "DENNO_PF_EXP_BM256",
        parse: crate::model::exp_pf::pf_exp_bm256_from_value,
    },
    // task 4446: `exp-pf-stream` のホスト写しを 1 MiB のブロックに割り、非 WC の
    // リングへは `read(2)` で書く版。**既定 off** (lab の A/B 待ち)。
    // `DENNO_PF_EXP_COPYMT_THREADS` は本数 (0 = 共有プール) で真偽ゲートではない。
    OffGate {
        env: "DENNO_PF_EXP_COPYMT",
        parse: crate::model::exp_pf::exp_copymt_from_value,
    },
    // task 5096: 非 pread (page cache / mmap) の上げ依頼も上げスレッドへ
    // 振り分け、分割 DMA の輪の予算をワーカー数で割る版。**既定 off**
    // (lab の ABBA 待ち)。`0` で切り戻す。
    OffGate {
        env: "DENNO_PF_EXP_COPY_OPT2",
        parse: crate::model::exp_pf::exp_copy_opt2_from_value,
    },
    // task 4451: prefill の expert 糊 (gather した行の int8 量子化) を
    // **トークン単位の 1 回**へ畳む版。BYTOK 版の gu が `rows` でトークン番号を
    // 引く。量子化の集合と丸めは同じなので値はビット一致。**既定 off** (lab の A/B 待ち)。
    OffGate {
        env: "DENNO_PF_EXP_GLUE_OPT",
        parse: crate::model::exp_pf::exp_glue_opt_from_value,
    },
];

/// 台帳の各ゲートに未設定 (`None`) を与えた結果。すべて false であること。
#[cfg(feature = "cuda")]
pub fn default_off_gate_probe() -> Vec<(&'static str, bool)> {
    DEFAULT_OFF_GATES
        .iter()
        .map(|g| (g.env, (g.parse)(None)))
        .collect()
}

/// cuda feature 無しではゲート関数が無いので、空を返す。
#[cfg(not(feature = "cuda"))]
pub fn default_off_gate_probe() -> Vec<(&'static str, bool)> {
    Vec::new()
}

/// `DENNO_CUDA_*` 名前空間にあるが実験ゲートではない既定 on の切り替え。
///
/// `DENNO_CUDA_GEMM` は CUDA オフロード自体の入切 (`0` だけが off)。既定 off の
/// 台帳には入れないが、kernel_invariants の「全 `DENNO_CUDA_*` が分類済み」の
/// 検査のためにここへ明示する。
pub const DEFAULT_ON_CUDA_SWITCHES: &[&str] = &[
    "DENNO_CUDA_GEMM",
    "DENNO_CUDA_GDN_DEC_V2",
    // task 4272: ssm 層 1 本ぶんの起動列 (ba GEMV -> qkv GEMV -> chain3/scan ->
    // out GEMV) を CUDA Graph 1 発に畳む。PTX を読まない (同じ起動をまとめる
    // だけ) ので DEFAULT_ON_GATES には載せない。既定 on は
    // `cuda::dec_graph::DEFAULT_DEC_SSM_GRAPH` と --lib が固定する。
    // task 3515: 起動時の二重構築を除く (PTX を読まないので DEFAULT_ON_GATES には
    // 載せない)。
    "DENNO_CUDA_FAST_INIT",
    "DENNO_DEC_SSM_GRAPH",
];

/// 真偽ではなく値を持つ env (台帳の分類用。既定 off の判定対象外)。
pub const VALUE_ENVS: &[&str] = &[
    "DENNO_CUDA_DEVICE",
    "DENNO_CUDA_GEMM_MIN_M",
    "DENNO_CUDA_MAX_M",
    "DENNO_CUDA_L2_PERSIST_MB",
    "DENNO_CUDA_MMA_I8_PTX",
    "DENNO_CUDA_KV_Q8_MB",
    "DENNO_CUDA_KV_Q8_PTX",
    "DENNO_DEC_KV_BF16_WAVES",
    "DENNO_DEC_KV_BF16_CHUNK",
    "DENNO_MTP_PATH",
    "DENNO_MTP_STATS",
    "DENNO_MTP_KV_MAX_POS",
    "DENNO_MTP_KV_MB",
];

/// `kernels/` の場所 (ビルド時の manifest から)。`DENNO_*_PTX` の差し替えも見る。
#[cfg(feature = "cuda")]
fn ptx_path(g: &GatePtx) -> std::path::PathBuf {
    if !g.path_env.is_empty() {
        if let Ok(p) = std::env::var(g.path_env) {
            if !p.is_empty() {
                return std::path::PathBuf::from(p);
            }
        }
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join(g.ptx)
}

/// PTX のテキストにエントリが居るか。PTX は `.visible .entry <name>(` の形。
///
/// task 2052: 素の部分一致だと `dno_mix_norm` が `dno_mix_norm_inj` に一致して
/// しまう (接頭辞)。名前の直後が識別子文字 (`[A-Za-z0-9_$]`) なら別のエントリ
/// なので不一致にする。空の名前は常に不一致 (`.entry ` が任意の行に当たるため)。
pub fn ptx_has_entry(text: &str, name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let pat = format!(".entry {name}");
    text.match_indices(&pat)
        .any(|(at, _)| match text[at + pat.len()..].chars().next() {
            None => true,
            Some(c) => !(c.is_ascii_alphanumeric() || c == '_' || c == '$'),
        })
}

/// 1 本のゲートを検査する。`Some(1 行の WARN)` = 問題あり、`None` = ok。
#[cfg(feature = "cuda")]
fn check_gate(g: &GatePtx) -> Option<String> {
    let path = ptx_path(g);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            let msg = format!(
                "[gates] WARN {} は既定 on だが {} が読めない ({e}) → その機能は静かに従来経路へ落ちる",
                g.env,
                path.display()
            );
            return Some(msg);
        }
    };
    let text = String::from_utf8_lossy(&bytes);
    for name in g.entries {
        if !ptx_has_entry(&text, name) {
            return Some(format!(
                "[gates] WARN {} は既定 on だが {} に {} が無い → その機能は静かに従来経路へ落ちる",
                g.env,
                path.display(),
                name
            ));
        }
    }
    None
}

/// 台帳 1 枚を監査する。summary 1 行 + 問題のあるゲートごとに 1 行。
///
/// `skip_empty` が true のとき、on のゲートが 1 本も無ければ空を返す
/// (opt-in の台帳は既定で空のまま = 起動ログを増やさない)。
#[cfg(feature = "cuda")]
fn audit_table(table: &[GatePtx], label: &str, skip_empty: bool) -> Vec<String> {
    let mut on = 0usize;
    let mut warn = Vec::new();
    for g in table {
        if !(g.on)() {
            continue;
        }
        on += 1;
        if let Some(line) = check_gate(g) {
            warn.push(line);
        }
    }
    if skip_empty && on == 0 {
        return Vec::new();
    }
    let mut lines = Vec::with_capacity(1 + warn.len());
    lines.push(format!(
        "[gates] {label} の PTX 監査: {on} 本のゲートを確認 / 欠落 {} 本",
        warn.len()
    ));
    lines.extend(warn);
    lines
}

/// 起動時に出す行。1 行目の summary + 問題のあるゲートごとに 1 行。
///
/// 起動は止めない (PTX が無ければ従来経路で動く。黙って落ちるのをやめるのが目的)。
#[cfg(feature = "cuda")]
pub fn audit_lines() -> Vec<String> {
    audit_table(DEFAULT_ON_GATES, "既定 on", false)
}

/// 明示的に on にした opt-in ゲートの監査行 (task 3110)。
///
/// 既定 off のゲートは 1 本も on でなければ空を返す。on のゲートがある回だけ
/// `[gates] 既定 off の PTX 監査: N 本のゲートを確認 / 欠落 M 本` を出す。
#[cfg(feature = "cuda")]
pub fn opt_in_audit_lines() -> Vec<String> {
    audit_table(OPT_IN_PTX_GATES, "既定 off", true)
}

/// cuda feature 無しでは GPUkernel が無いので監査もしない。
#[cfg(not(feature = "cuda"))]
pub fn audit_lines() -> Vec<String> {
    Vec::new()
}

/// cuda feature 無しでは opt-in の台帳も無い。
#[cfg(not(feature = "cuda"))]
pub fn opt_in_audit_lines() -> Vec<String> {
    Vec::new()
}

#[cfg(feature = "cuda")]
#[cfg(test)]
mod tests {
    use super::*;

    /// 台帳が空でないこと (空にしたら監査が無意味になる)。
    #[test]
    fn table_is_not_empty() {
        assert!(
            DEFAULT_ON_GATES.len() >= 20,
            "台帳が {}",
            DEFAULT_ON_GATES.len()
        );
    }

    /// task 2465: shared expert の融合 (既定 on) が台帳に載っていること。
    ///
    /// 台帳から消すと、`kernels_sh_gu.ptx` が欠けた木で **WARN が出ない**まま
    /// shared 段が 3 発経路 (96 -> 192 起動/token) に戻る。ここで 1 行に固定する。
    #[test]
    fn shared_expert_fusion_is_listed() {
        let rows: Vec<&GatePtx> = DEFAULT_ON_GATES
            .iter()
            .filter(|g| g.env == "DENNO_DEC_SH_GU")
            .collect();
        assert_eq!(rows.len(), 1, "DENNO_DEC_SH_GU の行が台帳に無い/重複");
        let g = rows[0];
        assert_eq!(g.ptx, "kernels_sh_gu.ptx");
        assert_eq!(g.entries, &["dno_dec_sh_gateup_silu"]);
        assert_eq!(g.path_env, "DENNO_SH_GU_PTX");
        assert!((g.on)(), "DENNO_DEC_SH_GU が既定 on でない");
        // 起動ログの WARN が出ないこと (PTX が実在し、エントリ名も一致する)。
        let warn = check_gate(g);
        assert!(warn.is_none(), "{warn:?}");
    }

    /// task 4312: expert の和への shared 合成 (既定 on) が台帳に載っていること。
    ///
    /// 台帳から消すと、`kernels_dec_epi.ptx` が欠けた木で WARN が出ないまま
    /// 合成が外れ、層あたりの同期が 2 回に戻る (値は同じ)。
    #[test]
    fn exp_comb_dev_is_listed() {
        let rows: Vec<&GatePtx> = DEFAULT_ON_GATES
            .iter()
            .filter(|g| g.env == "DENNO_DEC_EXP_COMB_DEV")
            .collect();
        assert_eq!(rows.len(), 1, "DENNO_DEC_EXP_COMB_DEV の行が台帳に無い/重複");
        let g = rows[0];
        assert_eq!(g.ptx, "kernels_dec_epi.ptx");
        assert_eq!(g.entries, &["dno_dec_exp_sum"]);
        assert_eq!(g.path_env, "DENNO_DEC_EPI_PTX");
        assert!((g.on)(), "DENNO_DEC_EXP_COMB_DEV が既定 on でない");
        let warn = check_gate(g);
        assert!(warn.is_none(), "{warn:?}");
    }

    /// task 3610: 共有 expert の束 (既定 on) が台帳に載っていること。
    ///
    /// 台帳から消すと、`kernels_sh_gu.ptx` が欠けた木で WARN が出ないまま
    /// 融合が外れ、shared 段の起動が 96 -> 192 本/token に戻る。
    #[test]
    fn shared_expert_prebind_is_listed() {
        let rows: Vec<&GatePtx> = DEFAULT_ON_GATES
            .iter()
            .filter(|g| g.env == "DENNO_DEC_SH_PREBIND")
            .collect();
        assert_eq!(rows.len(), 1, "DENNO_DEC_SH_PREBIND の行が台帳に無い/重複");
        let g = rows[0];
        assert_eq!(g.ptx, "kernels_sh_gu.ptx");
        assert_eq!(g.entries, &["dno_dec_sh_gateup_silu"]);
        assert!((g.on)(), "DENNO_DEC_SH_PREBIND が既定 on でない");
        assert!(check_gate(g).is_none(), "{:?}", check_gate(g));
    }

    /// task 3800: decode MoE の融合 (既定 on) が台帳に載っていること。
    ///
    /// 台帳から消すと、`kernels_moe_fuse.ptx` が欠けた木で WARN が出ないまま
    /// experts 段が従来の 5 起動経路 (遅い) に戻る。ここで 1 行に固定する。
    #[test]
    fn dec_fuse_moe_is_listed() {
        let rows: Vec<&GatePtx> = DEFAULT_ON_GATES
            .iter()
            .filter(|g| g.env == "DENNO_DEC_FUSE_MOE")
            .collect();
        assert_eq!(rows.len(), 1, "DENNO_DEC_FUSE_MOE の行が台帳に無い/重複");
        let g = rows[0];
        assert_eq!(g.ptx, "kernels_moe_fuse.ptx");
        assert!(g.entries.iter().all(|e| e.starts_with("dno_moe_fuse_gu_")));
        assert_eq!(g.path_env, "DENNO_DEC_FUSE_MOE_PTX");
        assert!((g.on)(), "DENNO_DEC_FUSE_MOE が既定 on でない");
        assert!(check_gate(g).is_none(), "{:?}", check_gate(g));
        // 既定 off の台帳とは交差しない。
        assert!(!DEFAULT_OFF_GATES
            .iter()
            .any(|o| o.env == "DENNO_DEC_FUSE_MOE"));
    }

    /// すべてのゲート関数が「未設定 = 既定 on」を返すこと。
    ///
    /// 既定を off に変えたのに台帳から消し忘れる / 台帳に既定 off のゲートを
    /// 入れる、の両方を落とす。テストは `DENNO_*` を触らないので OnceLock は
    /// 未設定の env を読む。
    #[test]
    fn every_listed_gate_is_on_by_default() {
        for g in DEFAULT_ON_GATES {
            assert!((g.on)(), "{} が既定 on でない (台帳が古い)", g.env);
        }
    }

    /// 同じ env は同じ PTX の組を指す (v4/v5 のように複数 PTX は許す)。
    #[test]
    fn entries_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for g in DEFAULT_ON_GATES {
            assert!(
                seen.insert((g.env, g.ptx, g.entries.join(","))),
                "{} / {} が重複",
                g.env,
                g.ptx
            );
        }
    }

    /// 台帳の PTX はツリーに実在し、必要なエントリを持つ (cuda 無しでも読める)。
    #[test]
    fn listed_ptx_exist_with_entries() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        for g in DEFAULT_ON_GATES {
            // 差し替え env はテストでは使わない (既定のファイルを見る)。
            let path = dir.join(g.ptx);
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{} が読めない: {e}", path.display()));
            for name in g.entries {
                assert!(
                    ptx_has_entry(&text, name),
                    "{} に {} が無い (台帳と PTX が食い違う)",
                    g.ptx,
                    name
                );
            }
        }
    }

    /// このツリーでは既定 on のゲート全部に PTX が揃っている = WARN 0 本。
    /// summary 行の書式もここで固定する (serve の起動ログがこの 1 行を出す)。
    #[test]
    fn audit_reports_zero_missing_in_this_tree() {
        let lines = audit_lines();
        assert_eq!(lines.len(), 1, "想定外の WARN: {lines:?}");
        assert!(
            lines[0].starts_with("[gates] 既定 on の PTX 監査: "),
            "summary の接頭辞が変わった: {}",
            lines[0]
        );
        assert!(
            lines[0].ends_with(" / 欠落 0 本"),
            "summary の末尾が変わった: {}",
            lines[0]
        );
    }

    /// PTX が無いゲートは 1 行の WARN になる (発火の確認。既定 on の監査と同じ道)。
    #[test]
    fn missing_ptx_becomes_one_warn_line() {
        let g = GatePtx {
            env: "DENNO_TEST_MISSING_PTX",
            ptx: "no_such_kernels_file.ptx",
            entries: &["dno_test"],
            path_env: "",
            on: || true,
        };
        let line = check_gate(&g).expect("WARN にならない (静かに落ちる)");
        assert!(
            line.starts_with("[gates] WARN DENNO_TEST_MISSING_PTX"),
            "{line}"
        );
        assert!(line.contains("no_such_kernels_file.ptx"), "{line}");
        assert!(line.contains("従来経路へ落ちる"), "{line}");
    }

    /// task 3110: opt-in 台帳は既定 off の台帳の部分集合で、各行の PTX が実在する。
    ///
    /// ここが赤くなったら「opt-in ゲートが既定 on になった」か「PTX が消えた」。
    #[test]
    fn opt_in_ledger_is_a_subset_of_default_off() {
        assert!(
            OPT_IN_PTX_GATES.len() >= 7,
            "opt-in 台帳が {} 本しかない",
            OPT_IN_PTX_GATES.len()
        );
        for g in OPT_IN_PTX_GATES {
            assert!(
                DEFAULT_OFF_GATES.iter().any(|o| o.env == g.env),
                "{} が既定 off の台帳に無い (分類漏れ)",
                g.env
            );
            assert!(
                !DEFAULT_ON_GATES.iter().any(|o| o.env == g.env),
                "{} が既定 on の台帳にも載っている",
                g.env
            );
            assert!(!(g.on)(), "{} が未設定で on (既定 off でない)", g.env);
            let warn = check_gate(g);
            assert!(warn.is_none(), "{warn:?}");
        }
    }

    /// 同じ env / PTX / entries の組を opt-in 台帳に 2 回載せない。
    #[test]
    fn opt_in_ledger_rows_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for g in OPT_IN_PTX_GATES {
            assert!(
                seen.insert((g.env, g.ptx, g.entries.join(","))),
                "{} / {} が重複",
                g.env,
                g.ptx
            );
        }
    }

    /// 既定 (opt-in は全部 off) では opt-in の監査行を出さない。
    /// serve の起動ログが 1 行のままであることの固定。
    #[test]
    fn opt_in_audit_is_silent_when_all_off() {
        assert!(
            opt_in_audit_lines().is_empty(),
            "既定で opt-in の監査行が出た: {:?}",
            opt_in_audit_lines()
        );
    }

    /// on にしたゲートの PTX が無ければ 1 行の WARN になる (発火の確認)。
    /// opt-in の監査も既定 on の監査と同じ `check_gate` を通る。
    #[test]
    fn opt_in_audit_reports_missing_ptx_when_enabled() {
        let fake = [GatePtx {
            env: "DENNO_TEST_OPT_IN_MISSING",
            ptx: "no_such_kernels_file.ptx",
            entries: &["dno_test"],
            path_env: "",
            on: || true,
        }];
        let lines = audit_table(&fake, "既定 off", true);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains("既定 off の PTX 監査: 1 本"), "{lines:?}");
        assert!(lines[0].ends_with("欠落 1 本"), "{lines:?}");
        assert!(
            lines[1].starts_with("[gates] WARN DENNO_TEST_OPT_IN_MISSING"),
            "{lines:?}"
        );
        // 空の表は行を出さない。
        assert!(audit_table(&[], "既定 off", true).is_empty());
    }

    /// task 2155: 既定 off の台帳は空でなく、未設定で全部 false。
    /// ここが赤くなったら「実験ゲートが既定 on になった」= 既定の数値経路が変わる。
    #[test]
    fn default_off_gates_are_off_when_unset() {
        assert!(
            DEFAULT_OFF_GATES.len() >= 7,
            "台帳が {} 本しかない",
            DEFAULT_OFF_GATES.len()
        );
        let probe = default_off_gate_probe();
        assert_eq!(probe.len(), DEFAULT_OFF_GATES.len());
        for (env, on) in probe {
            assert!(!on, "{env} が未設定で on になる (既定 off でない)");
        }
    }

    /// 台帳の env は重複しない。既定 on の台帳 (`DEFAULT_ON_GATES`) とも交差しない
    /// (同じゲートが両方に載ると既定の解釈が矛盾する)。
    #[test]
    fn default_off_gates_are_disjoint_and_unique() {
        let mut seen = std::collections::HashSet::new();
        for g in DEFAULT_OFF_GATES {
            assert!(seen.insert(g.env), "{} が重複", g.env);
            assert!(
                !DEFAULT_ON_GATES.iter().any(|o| o.env == g.env),
                "{} が既定 on の台帳にも載っている",
                g.env
            );
            assert!(
                !DEFAULT_ON_CUDA_SWITCHES.contains(&g.env),
                "{} が既定 on の切り替えと重複している",
                g.env
            );
            assert!(
                !VALUE_ENVS.contains(&g.env),
                "{} が値の env と重複している",
                g.env
            );
        }
        for v in VALUE_ENVS {
            assert!(!DEFAULT_ON_CUDA_SWITCHES.contains(v), "{v} が重複");
        }
    }
}
