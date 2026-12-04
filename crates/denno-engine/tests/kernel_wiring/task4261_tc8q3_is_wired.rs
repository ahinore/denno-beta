// ---------------------------------------------------------------------------
// task 4261 / 4292: prefill の gu (IQ2_S / IQ3_XXS) の重みを cp.async で smem へ
// 先読みする tc8q3 (`kernels_exp_iq_tc8q3.cu`、`DENNO_PF_TC8Q_V3`) の配線。
// ---------------------------------------------------------------------------

use crate::*;

// task 4261: tc8q2 の gu (IQ2_S) だけ cp.async で重みを smem へ先読みする版
// (`kernels_exp_iq_tc8q3.cu`、`DENNO_PF_TC8Q_V3`)
// ---------------------------------------------------------------------------

const EXP_TC8Q3_SRC: &str = include_str!("../../kernels/kernels_exp_iq_tc8q3.cu");

/// 5 本のエントリ、タイル、cp.async の 3 命令、build_ptx.sh の規則、
/// ホスト側の名前 const、ゲート台帳が揃っていること。
#[test]
fn task4261_tc8q3_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let names = [
        "dno_exp_tc8q3_quant",
        "dno_exp_tc8q3_gu_iq2s",
        "dno_exp_tc8q3_gu_iq3xxs",
        "dno_exp_tc8q3_dn_iq4nl",
        "dno_exp_tc8q3_dn_q2_0",
    ];
    for n in names {
        assert!(
            EXP_TC8Q3_SRC.contains(n),
            "{n} が kernels_exp_iq_tc8q3.cu に無い"
        );
    }
    // tc8q2 と同じタイル + cp.async の生ブロック行長 88 B。
    let d = defines(EXP_TC8Q3_SRC);
    assert_eq!(eval_define("T8Q2_BM", &d), 128, "T8Q2_BM が tc8q2 と違う");
    assert_eq!(eval_define("T8Q2_BN", &d), 64, "T8Q2_BN が tc8q2 と違う");
    assert_eq!(eval_define("T8Q2_LD", &d), 32, "T8Q2_LD が mma の k と違う");
    assert_eq!(
        eval_define("T8Q2_THREADS", &d),
        256,
        "T8Q2_THREADS が tc8q2 と違う"
    );
    assert_eq!(
        eval_define("T8Q2_RAW_LD", &d),
        88,
        "生ブロックの行長が 82 B + 整列 3 B を収める 88 でない"
    );
    // int8 mma と cp.async の 3 命令 (発行 / commit / wait)。
    assert!(
        EXP_TC8Q3_SRC.contains("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"),
        "int8 の mma.m16n8k32 が無い"
    );
    assert!(
        EXP_TC8Q3_SRC.contains("cp.async.ca.shared.global"),
        "cp.async の 4 B コピーが無い"
    );
    assert!(
        EXP_TC8Q3_SRC.contains("cp.async.commit_group"),
        "cp.async.commit_group が無い"
    );
    assert!(
        EXP_TC8Q3_SRC.contains("cp.async.wait_group"),
        "cp.async.wait_group が無い"
    );
    // デコードは smem 版だけを使う (gu の IQ2_S 経路)。
    assert!(
        EXP_TC8Q3_SRC.contains("t8q2_w8_iq2s_s("),
        "smem 上の IQ2_S デコードが無い"
    );
    // 数値不変の担保: mma の断片・積の順・量子化の式が tc8q2 と同一。
    for frag in [
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32",
        "t8q2_pack8(v, &o->lo, &o->hi);",
        "o->s = smax * (43.0f / 127.0f);",
        "ag[j][0] = fmaf((float)(int)cg[0], dx0 * fg.x, ag[j][0]);",
    ] {
        assert!(EXP_TC8Q3_SRC.contains(frag), "tc8q3 版に {frag} が無い");
    }
    let sh = std::fs::read_to_string(manifest.join("kernels/build_ptx.sh"))
        .expect("build_ptx.sh が読める");
    assert!(
        sh.contains("kernels_exp_iq_tc8q3.cu|fmad|compute_90"),
        "build_ptx.sh に exp_iq_tc8q3 の規則が無い"
    );
    assert!(
        sh.contains(" exp_iq_tc8q3\n"),
        "build_ptx.sh の targets_all に exp_iq_tc8q3 が無い"
    );
    let host = std::fs::read_to_string(manifest.join("src/cuda/mod.rs"))
        .expect("src/cuda/mod.rs が読める");
    for n in names {
        assert!(host.contains(n), "ホストの const に {n} が無い");
    }
    assert!(
        host.contains("DENNO_EXP_TC8Q3_PTX"),
        "PTX の差し替え env が無い"
    );
    assert_eq!(rust_const("TC8Q3_QUANT_NARGS"), 6, "quant の引数の数");
    assert_eq!(rust_const("TC8Q3_GU_NARGS"), 13, "gu の引数の数");
    assert_eq!(rust_const("TC8Q3_DN_NARGS"), 11, "down の引数の数");
    let sig = |name: &str| -> usize {
        let at = EXP_TC8Q3_SRC
            .find(&format!("{name}("))
            .unwrap_or_else(|| panic!("{name} の定義が無い"));
        let rest = &EXP_TC8Q3_SRC[at..];
        let open = rest.find('(').expect("(");
        let close = rest.find(")\n{").expect(")");
        rest[open..close].matches(',').count() + 1
    };
    assert_eq!(sig("dno_exp_tc8q3_quant"), 6, "quant の引数の数が違う");
    assert_eq!(sig("dno_exp_tc8q3_gu_iq2s"), 13, "gu の引数の数が違う");
    assert_eq!(sig("dno_exp_tc8q3_dn_iq4nl"), 11, "down の引数の数が違う");
    // ゲート台帳 (task 4292 で既定 on)。
    let ga = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gate_audit.rs"),
    )
    .expect("gate_audit.rs");
    let on = ga
        .split("pub const OPT_IN_PTX_GATES")
        .next()
        .expect("DEFAULT_ON_GATES の範囲");
    assert!(
        on.contains("env: \"DENNO_PF_TC8Q_V3\","),
        "gate_audit の DEFAULT_ON_GATES に DENNO_PF_TC8Q_V3 が無い"
    );
    assert!(
        GATE_AUDIT_SRC.contains("path_env: \"DENNO_EXP_TC8Q3_PTX\""),
        "gate_audit に PTX の差し替え env が無い"
    );
    // VRAM 中立: device の確保を持たない (smem だけ)。
    assert!(
        !EXP_TC8Q3_SRC.contains("cudaMalloc") && !EXP_TC8Q3_SRC.contains("malloc("),
        "tc8q3 の .cu が device の確保を持っている (VRAM 中立でない)"
    );
}

/// task 4261: tc8q3 は prefill 専用 (decode 経路が参照しない) で、選択点は
/// 層優先 prefill の io 関数 1 箇所。VRAM 中立 (新しい置き場が無い)。
#[test]
fn task4261_tc8q3_is_prefill_only() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "src/cuda/moe_dec.rs",
        "src/model/qwen4exp/mod.rs",
        "src/model/qwen4exp/moe.rs",
        "src/model/qwen4exp/mt_exp.rs",
    ] {
        let s = std::fs::read_to_string(manifest.join(rel))
            .unwrap_or_else(|_| panic!("{rel} が読めない"));
        assert!(
            !s.contains("tc8q3") && !s.contains("Iq8q3"),
            "{rel} が tc8q3 を参照している (decode 経路に触ってはいけない)"
        );
    }
    let moe_pf = std::fs::read_to_string(manifest.join("src/cuda/moe_pf.rs"))
        .expect("src/cuda/moe_pf.rs が読めない");
    assert_eq!(
        moe_pf.matches("crate::model::exp_pf::tc8q_v3_on()").count(),
        1,
        "tc8q v3 の選択点が 1 箇所でない"
    );
    let io_start = moe_pf
        .find("fn moe_experts_iq_pf_layer_stream_io(")
        .expect("io 関数が無い");
    let sel = moe_pf
        .find("crate::model::exp_pf::tc8q_v3_on()")
        .expect("選択点が無い");
    assert!(sel > io_start, "選択が層優先 prefill の io 関数より前にある");
    let after = moe_pf[io_start..]
        .find("\nfn ")
        .map(|i| io_start + i)
        .unwrap_or(moe_pf.len());
    assert!(sel < after, "選択が io 関数の外にある");

}
