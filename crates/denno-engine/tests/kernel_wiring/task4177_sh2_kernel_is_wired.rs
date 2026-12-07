use crate::*;

// task 4177: shared expert (Q8_0) を 1 warp = 1 行で回す版
// (`kernels_sh_gu2.cu` の `dno_dec_sh_gu2` / `dno_dec_sh_dn2`、ゲート `DENNO_DEC_SH2`)。
//
// 既定の `dno_dec_sh_gateup_silu` は ncu で grid 80 x 64 (waves/SM 0.02、
// achieved occupancy 4.1%) だった。行を warp に割り当て、k を 32 レーンで
// 飛ばして分担させる (1 レーン 1-2 対) 形に変えたのがこの版。

const SH2_SRC: &str = include_str!("../../kernels/kernels_sh_gu2.cu");

/// 2 エントリの引数 (8 本 / 7 本) と、warp = 行の割り当て。
#[test]
fn task4177_sh2_kernels_take_rows_per_warp() {
    assert_eq!(
        kernel_params(SH2_SRC, "dno_dec_sh_gu2"),
        vec![
            "wg", "wu", "x", "act", "n_in", "n_out", "row_bytes", "warps"
        ],
        "gate/up の引数が違う (9 本版と混同していないか)"
    );
    assert_eq!(
        kernel_params(SH2_SRC, "dno_dec_sh_dn2"),
        vec!["w", "x", "out", "n_in", "n_out", "row_bytes", "warps"],
        "down の引数が違う"
    );
    for s in [
        "const int lane = threadIdx.x & 31;",
        "const int row = blockIdx.x * warps + (threadIdx.x >> 5);",
        "if (row >= n_out) return;",
        "const int np = (n_in >> 5) >> 1;",
        // k は 32 レーンで飛ばして分担する (1 レーン 1-2 対)。
        "for (int off = 1; off < 32; off <<= 1) {",
        "p += 32;",
        // 1 対の積和は sh_gu と同一 (4 アキュムレータ / ブロック 0 -> 1)。
        "acc[j & 3] = __fadd_rn(acc[j & 3], __fmul_rn(y, xv[j]));",
        "const float d1 = dno_sh2_f16_bits((cw[8] >> 16) & 0xffffu);",
    ] {
        assert!(SH2_SRC.contains(s), "`.cu` に {s} が無い");
    }
    // gate と up は同じ x を 1 回だけ読む (同じスレッドが両方を取る)。
    let gu = kernel_body(SH2_SRC, "dno_dec_sh_gu2(");
    assert!(
        gu.contains("dno_sh2_accum_pair(cg, xb, ag);")
            && gu.contains("dno_sh2_accum_pair(cu, xb, au);"),
        "gate と up が同じ xb を使っていない"
    );
}

/// ホスト側の配線 (名前 / 引数の数 / PTX のパス / ゲート / 起動形)。
#[test]
fn task4177_sh2_is_wired_on_the_host() {
    assert!(cuda_rs().contains("const SH2_GU_KERNEL_NAME: &str = \"dno_dec_sh_gu2\";"));
    assert!(cuda_rs().contains("const SH2_DN_KERNEL_NAME: &str = \"dno_dec_sh_dn2\";"));
    assert!(cuda_rs().contains("const SH2_GU_NARGS: usize = 8;"));
    assert!(cuda_rs().contains("const SH2_DN_NARGS: usize = 7;"));
    assert_eq!(
        cuda_rs().matches(".join(\"kernels_sh_gu2.ptx\")").count(),
        1,
        "PTX のパスが違う"
    );
    assert!(cuda_rs().contains("std::env::var(\"DENNO_SH_GU2_PTX\")"));
    assert!(cuda_rs().contains("std::env::var(\"DENNO_DEC_SH2\")"));
    // 既定は 1 = gate/up (2 = down も、0 = 切り戻し)。
    assert!(cuda_rs().contains("pub fn parse_sh2(raw: Option<&str>) -> u8 {"));
    // 起動形: 1 warp = 1 行は block = warps * 32、grid = ceil(n_out / warps)。
    assert!(cuda_rs().contains("n_out.div_ceil(g.rows) as u32,"));
    assert!(cuda_rs().contains("(g.rows * 32) as u32,"));
    assert!(cuda_rs().contains("fn launch_sh2_dn("));
    assert!(cuda_rs().contains("(n_out.div_ceil(warps) as u32, 1, 1),"));
    // 既定の融合 (sh_gu) へ落ちる受け皿を消していない。
    assert!(cuda_rs().contains("fn sh_gu_plan_for("));
    assert!(cuda_rs().contains("if !sh_gu_on() {"));
    // 発火の証拠。
    assert!(cuda_rs().contains("pub fn sh2_line() -> Option<String> {"));
    assert!(cuda_rs().contains("\"[sh-gu2] mode={mode} gu2={} dn2={} ptx={}\""));
    // build_ptx.sh: --list と target。
    // targets_all の末尾に足す (他ブランチとの衝突を避ける規約)。
    assert!(
        BUILD_PTX_SH.contains("    mix_tcsk\n    sh_gu2\n    mix_dn7c\n    mix_nongemm\n    gdn_pre2_split\n)"),
        "build_ptx.sh の targets_all の末尾に無い"
    );
    assert!(
        BUILD_PTX_SH.contains("sh_gu2)       echo \"kernels_sh_gu2.cu|nofmad\" ;;"),
        "build_ptx.sh に target が無い"
    );
}

/// 門番 (純関数) と既定 off の台帳。
#[test]
fn task4177_sh2_shape_and_gate() {
    assert!(cuda_rs().contains("pub fn sh2_shape_ok(k: usize, n: usize, warps: usize) -> bool {"));
    // 実形 (k=2560 / n=640 / warps=2) が通り、64 の倍数でない k は落ちる。
    // ここは純関数なので GPU 無しで確かめられる。
    #[cfg(feature = "cuda")]
    {
        use denno_engine::cuda::{parse_sh2, sh2_shape_ok};
        assert!(sh2_shape_ok(2560, 640, 2), "gate/up の実形が通らない");
        assert!(sh2_shape_ok(640, 2560, 4), "down の実形が通らない");
        assert!(!sh2_shape_ok(2561, 640, 2), "64 の倍数でない k を通した");
        assert!(!sh2_shape_ok(2560, 640, 64), "block 上限を超えた");
        assert!(!sh2_shape_ok(0, 640, 2));
        assert_eq!(parse_sh2(None), 1, "未設定は既定 1 (gate/up だけ)");
        assert_eq!(parse_sh2(Some("1")), 1);
        assert_eq!(parse_sh2(Some("2")), 2);
        assert_eq!(parse_sh2(Some("on")), 2);
        for v in ["", "0", "off", "false", "3"] {
            assert_eq!(parse_sh2(Some(v)), 0, "raw={v:?}");
        }
        // 既定 on の台帳に載っている (PTX と 2 エントリを宣言している)。
        let rows: Vec<_> = denno_engine::gate_audit::DEFAULT_ON_GATES
            .iter()
            .filter(|g| g.env == "DENNO_DEC_SH2")
            .collect();
        assert_eq!(rows.len(), 1, "DENNO_DEC_SH2 の行が台帳に無い/重複");
        assert_eq!(rows[0].ptx, "kernels_sh_gu2.ptx");
        assert_eq!(rows[0].path_env, "DENNO_SH_GU2_PTX");
        assert_eq!(rows[0].entries, &["dno_dec_sh_gu2", "dno_dec_sh_dn2"]);
        assert!((rows[0].on)(), "DENNO_DEC_SH2 が既定 on でない");
        assert!(
            !denno_engine::gate_audit::DEFAULT_OFF_GATES
                .iter()
                .any(|o| o.env == "DENNO_DEC_SH2"),
            "既定 on のゲートが既定 off の台帳にも載っている"
        );
    }
}
