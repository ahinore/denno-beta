use crate::*;

// ---------------------------------------------------------------------------
// task 4432: prefill attention v9 (`kernels_attn_pf9.cu`)
//
// 直接 `mma.sync.aligned.m16n8k16` + `ldmatrix` + `cp.async` で書いた FA2。
// v7 と同じ値になるように「行最大は先頭 32 キーで 1 回」「p は bf16」を守り、
// S/P を smem に落とさずレジスタのまま PV の A へ詰め替える。
// ---------------------------------------------------------------------------

const ATTN_PF9_SRC: &str = include_str!("../../kernels/kernels_attn_pf9.cu");

const GATE_AUDIT_SRC: &str = include_str!("../../src/gate_audit.rs");

/// タイル定数と smem の見積り、ホスト側の定数が一致すること。
#[test]
fn task4432_pf_attn_v9_tiles_and_smem() {
    let d = defines(ATTN_PF9_SRC);
    let bq = eval_define("A9_BQ", &d);
    let g = eval_define("A9_G", &d);
    let r = eval_define("A9_R", &d);
    let bk = eval_define("A9_BK", &d);
    let qd = eval_define("A9_QD", &d);
    let thr = eval_define("A9_THREADS", &d);
    let smem = eval_define("A9_SMEM_BYTES", &d);
    assert_eq!(bq, 48, "A9_BQ が 48 でない");
    assert_eq!(g, 2, "A9_G が 2 (2 head 共有) でない");
    assert_eq!(r, bq * g, "A9_R が BQ*G でない");
    assert_eq!(bk, 16, "A9_BK が 16 キーでない");
    assert_eq!(qd, 264, "A9_QD が 264 でない (16 B 倍数と bank ずらし)");
    assert_eq!(thr, 192, "A9_THREADS が 192 (6 warp) でない");
    // q 96x264 + k 2x16x264 + v 2x16x264 の bf16。
    let expect = r * qd * 2 + 2 * bk * qd * 2 + 2 * bk * qd * 2;
    assert_eq!(expect, smem, "A9_SMEM_BYTES の見積りが違う");
    // sm_120 の opt-in 上限 (99 KiB = 101,376 B) の内側に余裕をもって収まること。
    assert!(smem <= 99_840, "v9 の smem が実機で通った 99,840 B を超える");
    assert_eq!(rust_const("ATTN_PF9_SMEM_BYTES"), smem, "cuda と不一致");
    assert_eq!(rust_const("ATTN_PF9_BQ"), bq, "cuda の ATTN_PF9_BQ が不一致");
    assert_eq!(
        rust_const("ATTN_PF9_THREADS"),
        thr,
        "cuda の ATTN_PF9_THREADS が不一致"
    );
    assert_eq!(rust_const("ATTN_PF9_G"), g, "cuda の ATTN_PF9_G が不一致");
    assert_eq!(rust_const("ATTN_PF9_DH"), 256, "ATTN_PF9_DH が 256 でない");
    // 入口の引数は v7 と同じ 12 個 (ホストの args を共有する)。
    let sig = ATTN_PF9_SRC
        .find("dno_attention_prefill9(")
        .expect("入口 dno_attention_prefill9 が無い");
    let head = &ATTN_PF9_SRC[sig..];
    let head = &head[..head.find(')').expect("引数リストが閉じない")];
    let code: String = head
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(code.matches(',').count(), 11, "引数の数が v7 と違う");
}

/// 直接 mma / ldmatrix / cp.async を使い、S と P を smem に落としていないこと。
#[test]
fn task4432_pf_attn_v9_uses_direct_mma_and_no_smem_roundtrip() {
    for k in [
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
        "cp.async.ca.shared.global",
        "cp.async.commit_group",
        "cp.async.wait_group 2",
    ] {
        assert!(ATTN_PF9_SRC.contains(k), "v9 に {k} が無い");
    }
    // S はレジスタ (float s[2][2][4])、P は bf16 のまま A フラグメントへ。
    assert!(
        ATTN_PF9_SRC.contains("float s[2][2][4];"),
        "S がレジスタ配列でない"
    );
    assert!(
        ATTN_PF9_SRC.contains("pa[hf][0] = dno_a9_bf16x2(p[0][0], p[0][1]);"),
        "P を PV の A フラグメントへ直接詰めていない"
    );
    for k in ["float *s_sm", "float *p_sm", "__nv_bfloat16 *p_sm", "*s_sm", "*p_sm"] {
        assert!(!ATTN_PF9_SRC.contains(k), "S/P の smem 往復が残っている ({k})");
    }
    // 行最大は先頭 32 キーで 1 回だけ (v7 と同じ値の契約)。
    assert!(
        ATTN_PF9_SRC.contains("if (pr == 0) {") && ATTN_PF9_SRC.contains("m0a = (ma > -INFINITY) ? ma : 0.0f;"),
        "行最大が先頭ペアの 1 回になっていない"
    );
    // causal と scale は v7 と同じ。
    assert!(
        ATTN_PF9_SRC.contains("j <= ca") && ATTN_PF9_SRC.contains("s[hf][kt][0] * scale"),
        "causal / scale の扱いが v7 と違う"
    );
    // 2 head 共有 (同じ GQA グループ) の前提をホストが検査していること。
    assert!(
        cuda_rs().contains("pub(crate) fn pf_attn_pf9_shape_ok("),
        "形の門番が無い"
    );
    assert!(
        cuda_rs().contains("group % ATTN_PF9_G == 0"),
        "group が偶数かの検査が無い"
    );
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill9\\0\""),
        "cuda が dno_attention_prefill9 を読んでいない"
    );
    assert!(
        cuda_rs().contains("ATTN_PF9_SMEM_BYTES as c_int"),
        "動的 smem の opt-in をしていない"
    );
}

/// ゲートは task 4476 で既定 on、切り戻し先は v7、check は既定 off。
#[test]
fn task4432_pf_attn_v9_gate_defaults_on_and_chain_order() {
    assert!(
        cuda_rs().contains("pub(crate) fn pf_attn_pf9_from_value("),
        "解釈関数が無い"
    );
    let i = cuda_rs()
        .find("pub(crate) fn pf_attn_pf9_from_value")
        .expect("pf_attn_pf9_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(300).collect();
    assert!(
        body.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_PF_ATTN9)"),
        "解釈が bool_or 形式でない: {body}"
    );
    assert!(
        cuda_rs().contains("pub const DEFAULT_PF_ATTN9: bool = true;"),
        "既定 on の定数が無い (task 4476 で採択)"
    );
    let j = cuda_rs()
        .find("pub(crate) fn pf_attn_pf9_check_from_value")
        .expect("pf_attn_pf9_check_from_value が無い");
    let cbody: String = cuda_rs()[j..].chars().take(300).collect();
    assert!(
        cbody.contains("None => false,"),
        "check の既定が off でない: {cbody}"
    );
    // 連鎖: v9 が撃てたら v7 より先、撃てなければ v7 -> v6 -> v4。
    let i = cuda_rs()
        .find("let v9f = if v4kv.is_some() && pf_attn_pf9_shape_ok(heads, group, dh)")
        .expect("v9 の選択が無い");
    let j = cuda_rs()
        .find("if let Some(fns) = v9f {")
        .expect("v9 の起動が無い");
    let k = cuda_rs()
        .find("} else if let Some(fns) = v7f {")
        .expect("v7 への切り戻しが無い");
    assert!(i < j && j < k, "v9 が v7 より先に撃たれていない");
    let tail: String = cuda_rs()[j..].chars().take(12000).collect();
    assert!(
        tail.contains("(heads / ATTN_PF9_G) as u32")
            && tail.contains("nt.div_ceil(ATTN_PF9_BQ) as u32"),
        "grid が (heads/2, ceil(nt/48)) でない"
    );
    // 診断 (v7 との差) の配線。
    assert!(
        tail.contains("DENNO_PF_ATTN9_CHECK") && tail.contains("pf_attn_pf9_diff("),
        "check の配線が無い"
    );
}

/// `build_ptx.sh` の target と PTX の読み込み先。
#[test]
fn task4432_pf_attn_v9_build_target() {
    assert!(
        BUILD_PTX_SH.contains("attn_pf9)     echo \"kernels_attn_pf9.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_pf9 が compute_90 / nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(targets.contains("attn_pf9"), "targets_all に attn_pf9 が無い");
    assert!(
        cuda_rs().contains("\"kernels_attn_pf9.ptx\""),
        "PTX の置き場所が違う"
    );
    assert!(
        cuda_rs().contains("DENNO_PF_ATTN9_PTX"),
        "PTX の差し替え env が無い"
    );
    // 台帳 (task 4476 で既定 on) に載っていること。
    let on_table = GATE_AUDIT_SRC
        .split("pub const DEFAULT_ON_GATES")
        .nth(1)
        .expect("DEFAULT_ON_GATES");
    let on_table = &on_table[..on_table.find("\n];").expect("台帳の終わり")];
    assert!(
        on_table.contains("env: \"DENNO_PF_ATTN9\",")
            && on_table.contains("ptx: \"kernels_attn_pf9.ptx\",")
            && on_table.contains("entries: &[\"dno_attention_prefill9\"]"),
        "gate_audit の既定 on 台帳に無い"
    );
}

/// v9 の 6 warp の割り当てが (行, キー) と (行, 次元) をちょうど 1 回ずつ覆うこと。
///
/// ここが 1 つでも欠けると、その行/キー/次元は 0 のまま出る (テキストが壊れる)。
/// カーネルの添字の式をそのまま写して数える。
#[test]
fn task4432_pf_attn_v9_work_cover_is_exact() {
    const BQ: usize = 48;
    const G: usize = 2;
    const BK: usize = 16;
    const DH: usize = 256;
    const NW: usize = 6;
    // (a) mask / exp2: (head, 行, キー) — 1 ペア = 32 キー
    let mut seen = vec![0u8; G * BQ * 32];
    for w in 0..NW {
        let gh = w / 3;
        let mt = w % 3;
        for lane in 0..32 {
            let gid = lane >> 2;
            let tq = lane & 3;
            {
                for r in [mt * 16 + gid, mt * 16 + gid + 8] {
                    for hf in 0..2 {
                        for kt in 0..2 {
                            let j = hf * BK + kt * 8 + tq * 2;
                            for d in 0..2 {
                                let idx = (gh * BQ + r) * 32 + j + d;
                                assert_eq!(seen[idx], 0, "重複: head{gh} 行{r} キー{}", j + d);
                                seen[idx] = 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(seen.iter().all(|&v| v == 1), "(head, 行, キー) に欠けがある");
    // (b) PV: (head, 行, 次元)
    let mut seen = vec![0u8; G * BQ * DH];
    for w in 0..NW {
        let gh = w / 3;
        let mt = w % 3;
        for lane in 0..32 {
            let gid = lane >> 2;
            let tq = lane & 3;
            for r in [mt * 16 + gid, mt * 16 + gid + 8] {
                for t in 0..32 {
                    for d in 0..2 {
                        let dim = t * 8 + tq * 2 + d;
                        let idx = (gh * BQ + r) * DH + dim;
                        assert_eq!(seen[idx], 0, "重複: head{gh} 行{r} 次元{dim}");
                        seen[idx] = 1;
                    }
                }
            }
        }
    }
    assert!(seen.iter().all(|&v| v == 1), "(head, 行, 次元) に欠けがある");
    // (c) K/V の流し込み: 16 キー x 32 チャンク = 512 本を 192 スレッドで。
    let mut seen = vec![0u8; BK * 32];
    for tid in 0..192 {
        for rep in 0..3 {
            let c = tid + rep * 192;
            if c >= 512 {
                continue;
            }
            let row = c >> 5;
            let off = (c & 31) * 8;
            let idx = row * 32 + off / 8;
            assert_eq!(seen[idx], 0, "重複: キー{row} 次元{off}");
            seen[idx] = 1;
        }
    }
    assert!(seen.iter().all(|&v| v == 1), "K/V の流し込みに欠けがある");
}
