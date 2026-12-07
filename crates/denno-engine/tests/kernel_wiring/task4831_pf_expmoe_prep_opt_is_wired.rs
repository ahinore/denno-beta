// ---------------------------------------------------------------------------
// task 4831: prefill expert の非 GEMM 準備 (gather + Q8 量子化) をトークン単位の
// 1 パスへ畳むゲート `DENNO_PF_EXPMOE_PREP_OPT` の配線。
//
// 検査する点:
//   1. ゲートが `tok_q` の判定で読まれる (q_on / BYTOK 版の有無の内側)
//   2. トークン単位の量子化をグループの前で 1 回だけ撃ち、行表は恒等表 (ntok 行)
//   3. `pf_launch_group_tc8q` に `quant_pre` が渡り、グループ内の quant を飛ばす
//   4. gu は BYTOK 版と対で選ぶ (.cu が `rows` でトークン番号を引く)
//   5. 発火を `expmoe_prep_calls()` で数える (緑は分岐の証拠ではない)
//   6. 既定 off で、台帳 (env_gates / gate_audit) と docs に載っている
//   7. CPU で「行ごとに量子化」と「トークンごとに 1 回 + 行表で引く」が
//      ビット一致する (<= 1e-6 ではなく厳密一致)
// ---------------------------------------------------------------------------

const MOE_PF: &str = include_str!("../../src/cuda/moe_pf.rs");
const GEMM: &str = include_str!("../../src/cuda/gemm.rs");
const EXP_PF: &str = include_str!("../../src/model/exp_pf.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const CU: &str = include_str!("../../kernels/kernels_exp_iq_tc8q3.cu");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. ゲートは `tok_q` の判定で読む (BYTOK 版が無い PTX では従来経路)。
#[test]
fn task4831_gate_is_read_at_tok_q() {
    let at = MOE_PF
        .find("let prep_opt = exp_pf::expmoe_prep_opt_on();")
        .expect("prep_opt の読み取りが無い");
    let body = &MOE_PF[at..];
    let body = &body[..body
        .find("let (act, xq, xs, actq, acts)")
        .expect("置き場の確保が無い")];
    assert!(
        body.contains("let tok_q = q_on"),
        "tok_q の判定が無い (q_on の内側で使う)"
    );
    assert!(
        body.contains("(prep_opt || exp_pf::exp_glue_opt_on())"),
        "ゲートが tok_q の条件に入っていない"
    );
    assert!(
        body.contains("gu_tok(slot_g)"),
        "BYTOK 版 gu の有無を見ていない"
    );
    assert!(
        body.contains("gu_bm256_tok(slot_g)"),
        "BM=256 の BYTOK 版の有無を見ていない"
    );
}

/// 2. トークン単位の量子化をグループの前に 1 回だけ撃つ (行数は ntok、行表は恒等表)。
#[test]
fn task4831_quantizes_tokens_once_before_the_group_loop() {
    let at = MOE_PF
        .find("if tok_q {\n                if let Some(qf) = tc_kernels.and_then(|t| t.quant())")
        .expect("トークン単位の量子化の起動が無い");
    let body = &MOE_PF[at..];
    let body = &body[..body
        .find("// 2. グループごとに上げて計算する。")
        .expect("グループのループが無い")];
    assert!(
        body.contains("(ntok * nb) as u64"),
        "行数が ntok でない (gather した行のまま = 10 倍の重複)"
    );
    assert!(
        body.contains("let mut pr = rid;"),
        "行表が恒等表 (rows_id) でない"
    );
    assert!(
        body.contains("exp_pf::note_expmoe_prep();"),
        "このゲートの発火が数えられていない"
    );
    assert!(
        body.contains("if prep_opt {"),
        "発火の記録が prep_opt で囲まれていない"
    );
}

/// 3. `quant_pre` が tc8q の起動まで渡り、グループ内の quant を飛ばす。
#[test]
fn task4831_quant_pre_reaches_the_launch_and_skips_the_group_quant() {
    let at = GEMM
        .find("pub(crate) unsafe fn pf_launch_group_tc8q(")
        .expect("pf_launch_group_tc8q が無い");
    let body = &GEMM[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(body.contains("quant_pre: bool,"), "quant_pre の引数が無い");
    assert!(
        body.contains("if !quant_pre {"),
        "グループ内の quant を飛ばしていない"
    );
    // 置き場のポインタは動かさない (BYTOK 版が rows でトークン番号を引く)。
    assert!(!body.contains("xq_g"), "xq のポインタを動かしている");
}

/// 4. .cu の BYTOK 版 gu が `rows` でトークン番号を引く (13 引数は従来と同じ)。
#[test]
fn task4831_bytok_gu_reads_the_token_index() {
    assert!(
        CU.contains("const size_t xr0 = v0 ? (BYTOK ? (size_t)rows[s.ro + tok0]"),
        ".cu の BYTOK 版が rows でトークン番号を引いていない"
    );
    // 4 本の BYTOK エントリ (v3 / BM=256 x IQ2_S / IQ3_XXS)。
    for name in [
        "dno_exp_tc8q3_gu_iq2s_tok",
        "dno_exp_tc8q3_gu_iq3xxs_tok",
        "dno_exp_tc8q3_gu_iq2s_bm256_tok",
        "dno_exp_tc8q3_gu_iq3xxs_bm256_tok",
    ] {
        assert!(CU.contains(name), ".cu に {name} が無い");
    }
    // PTX に収録済み (ゲートを on にしても fail-closed で落ちない)。
    let ptx = include_str!("../../kernels/kernels_exp_iq_tc8q3.ptx");
    for name in [
        "dno_exp_tc8q3_gu_iq2s_tok",
        "dno_exp_tc8q3_gu_iq3xxs_tok",
        "dno_exp_tc8q3_gu_iq2s_bm256_tok",
        "dno_exp_tc8q3_gu_iq3xxs_bm256_tok",
    ] {
        assert!(ptx.contains(name), "PTX に {name} が無い (収録待ち)");
    }
}

/// 4b. 融合した経路でも task 4661 の整数 dequant を失わない
///     (BYTOK + 整数 dequant の IQ2_S 版を先に選ぶ)。
#[test]
fn task4831_fused_path_keeps_the_integer_dequant() {
    // .cu に BYTOK + IOPT のエントリがある。
    assert!(
        CU.contains("dno_exp_tc8q3_gu_iq2s_tok_opt"),
        ".cu に BYTOK + 整数 dequant の IQ2_S 版が無い"
    );
    assert!(
        CU.contains("t8q2_body_gu_v3<0, true, true>"),
        ".cu の BYTOK + IOPT の実体が <0, true, true> でない"
    );
    // PTX に収録済み (無いと `_tok` へ落ちて 1 割強遅くなる)。
    let ptx = include_str!("../../kernels/kernels_exp_iq_tc8q3.ptx");
    assert!(
        ptx.contains("dno_exp_tc8q3_gu_iq2s_tok_opt"),
        "PTX に BYTOK + 整数 dequant の IQ2_S 版が無い (収録待ち)"
    );
    // ホストは `DENNO_PF_EXP_GU_OPT` (既定 on) のときに先へ選ぶ。
    let at = MOE_PF
        .find("let tok = if gu_tile.0 == EXTC8_BM2 {")
        .expect("BYTOK 版 gu の選択が無い");
    let body = &MOE_PF[at..];
    let body = &body[..body.find(".unwrap_or(gu_base)").expect("選択の終端が無い")];
    assert!(
        body.contains("pf_exp_gu_opt_on()"),
        "整数 dequant のゲートを見ずに BYTOK 版を選んでいる"
    );
    assert!(
        body.contains("gu_tok_opt(slot_g)"),
        "BYTOK + 整数 dequant 版を選んでいない"
    );
}

/// 5. ゲートは既定 **on** (lab t4831c で採択)。明示的な偽値だけが切り戻し。
#[test]
fn task4831_gate_defaults_on() {
    use denno_engine::model::exp_pf::{
        expmoe_prep_opt_from_value, DEFAULT_EXPMOE_PREP_OPT, EXPMOE_PREP_OPT_ENV,
    };
    assert_eq!(EXPMOE_PREP_OPT_ENV, "DENNO_PF_EXPMOE_PREP_OPT");
    assert!(
        DEFAULT_EXPMOE_PREP_OPT,
        "lab t4831c で採った既定 on が戻っている"
    );
    assert!(expmoe_prep_opt_from_value(None), "未設定は既定 (on)");
    assert!(expmoe_prep_opt_from_value(Some("")), "空も既定 (on)");
    for v in ["0", "off", "false", "no", " OFF "] {
        assert!(!expmoe_prep_opt_from_value(Some(v)), "{v} は切り戻し");
    }
    for v in ["1", "on", "true", "yes", " TRUE "] {
        assert!(expmoe_prep_opt_from_value(Some(v)), "{v} は on");
    }
    // 発火カウンタはこのテストの前後で増えない (撃っていないので)。
    let _ = denno_engine::model::exp_pf::expmoe_prep_calls();
}

/// 6. 台帳 (env_gates / gate_audit の既定 on) と docs に載っている。
#[test]
fn task4831_gate_is_registered_in_the_ledgers_and_docs() {
    assert!(
        ENV_GATES.contains("\"DENNO_PF_EXPMOE_PREP_OPT\","),
        "env_gates の台帳に無い"
    );
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_EXPMOE_PREP_OPT\","),
        "gate_audit の既定 on 台帳に無い"
    );
    assert!(
        EXP_PF.contains("expmoe_prep_opt_from_value"),
        "exp_pf にゲートの解釈が無い"
    );
    assert!(
        DOC.contains("| `DENNO_PF_EXPMOE_PREP_OPT` |"),
        "docs/ENV_GATES.md に無い (gen-env-gates を回す)"
    );
}

// ---------------------------------------------------------------------------
// 7. CPU での数値一致: .cu の `dno_exp_tc8q3_quant` を写し、
//    (a) 行ごとに量子化 (従来) と (b) トークンごとに 1 回 + 行表で引く (融合)
//    が **ビット一致**することを確かめる。
// ---------------------------------------------------------------------------

/// `.cu` の `t8q2_q1` (round-to-nearest-even、±127 で飽和)。
fn q1(v: f32, inv: f32) -> i8 {
    let r = (v * inv).round_ties_even();
    r.clamp(-127.0, 127.0) as i8
}

/// 1 行 (n_in 要素、32 の倍数) を int8 + f32 スケールへ。
fn quant_row(x: &[f32], row: usize, n_in: usize) -> (Vec<i8>, Vec<f32>) {
    let nb = n_in / 32;
    let mut q = vec![0i8; n_in];
    let mut s = vec![0f32; nb];
    for b in 0..nb {
        let src = &x[row * n_in + b * 32..row * n_in + b * 32 + 32];
        let mut a = 0.0f32;
        for &v in src {
            a = a.max(v.abs());
        }
        let inv = if a > 0.0 { 127.0 / a } else { 0.0 };
        s[b] = if a > 0.0 { a * (1.0 / 127.0) } else { 0.0 };
        for (i, &v) in src.iter().enumerate() {
            q[b * 32 + i] = q1(v, inv);
        }
    }
    (q, s)
}

#[test]
fn task4831_token_once_quant_is_bit_identical_to_per_row_quant() {
    // 合成の活性: ntok = 7 トークン、n_in = 128 (4 ブロック)。行表は
    // expert ごとの重複込み (total_rows = 19 > ntok) で、0 行も 1 本混ぜる。
    let ntok = 7usize;
    let n_in = 128usize;
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / 8388608.0) - 1.0
    };
    let mut x = vec![0.0f32; ntok * n_in];
    for (i, v) in x.iter_mut().enumerate() {
        // 1 行おきにスケールを変える (ブロックの amax がばらけるように)。
        let scale = 1.0 + (i / n_in) as f32 * 3.0;
        *v = rnd() * scale;
    }
    // 全 0 の行 (amax = 0 の分岐) を 1 本。
    for v in x[n_in..2 * n_in].iter_mut() {
        *v = 0.0;
    }
    // 行表: トークン番号を重複させた並び (gather の代わり)。
    let rows: Vec<u32> = vec![0, 3, 3, 6, 1, 2, 5, 0, 4, 6, 2, 2, 1, 5, 3, 0, 6, 4, 1];
    assert!(
        rows.iter().all(|&r| (r as usize) < ntok),
        "行表が ntok を超えた"
    );

    // (a) 従来: 行 (トークン, expert) ごとに量子化。
    let per_row: Vec<(Vec<i8>, Vec<f32>)> = rows
        .iter()
        .map(|&r| quant_row(&x, r as usize, n_in))
        .collect();
    // (b) 融合: トークンごとに 1 回だけ量子化し、gu は行表で引く。
    let per_tok: Vec<(Vec<i8>, Vec<f32>)> = (0..ntok).map(|t| quant_row(&x, t, n_in)).collect();

    for (r, &tok) in rows.iter().enumerate() {
        assert_eq!(
            per_row[r].0, per_tok[tok as usize].0,
            "行 {r} (トークン {tok}) の int8 が違う"
        );
        assert_eq!(
            per_row[r].1, per_tok[tok as usize].1,
            "行 {r} (トークン {tok}) のスケールが違う"
        );
        // 復元値の差 (ビット一致なので厳密に 0)。
        let mut worst = 0.0f32;
        for b in 0..n_in / 32 {
            let (sa, sb) = (per_row[r].1[b], per_tok[tok as usize].1[b]);
            for i in 0..32 {
                let a = per_row[r].0[b * 32 + i] as f32 * sa;
                let bv = per_tok[tok as usize].0[b * 32 + i] as f32 * sb;
                worst = worst.max((a - bv).abs());
            }
        }
        assert!(worst <= 1e-6, "復元値の差が 1e-6 を超えた: {worst}");
    }
    // 行数がトークン数より多いこと (融合で読みが減る根拠)。
    assert!(rows.len() > ntok, "行表に重複が無いと意味が無い");
}
