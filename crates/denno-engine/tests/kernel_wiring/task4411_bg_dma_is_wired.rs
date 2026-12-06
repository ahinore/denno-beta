// ---------------------------------------------------------------------------
// task 4411: expert の前倒し転送 (pinned への写し + 非同期 H2D) を**専用の背景
// ワーカースレッド**で行うゲート `DENNO_PF_EXP_BG_DMA` の配線。
//
// OVERLAP2 (`DENNO_PF_EXP_OVERLAP2`) との違いは「窓の下限を課さない」ことと
// 「エンジン (arena / バウンス / ストリーム / スレッド) を分ける」こと。
// 2 チャンクの 3,826 トークンで前倒しが 0 MB になる穴を埋める。
//
// 検査する点:
//   1. ゲートの読み取りが prefill の前倒し入口にあり、BG_DMA が優先される
//   2. 積む先が専用のエンジン (`pf_bgdma_submit`) へ分かれている
//   3. ワーカースレッド名と台帳のラベルが別 (同じスレッド/arena を共有しない)
//   4. 既定 off (明示しない限り production の経路は 1 バイトも変わらない)
//   5. 台帳 (env_gates / gate_audit) と docs に載っている
// ---------------------------------------------------------------------------

const PREUP: &str = include_str!("../../src/cuda/pf_preup.rs");
const PREFILL: &str = include_str!("../../src/model/qwen4exp/prefill.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. 前倒しの入口が BG_DMA を見て、窓の下限を BG_DMA のときだけ外す。
#[test]
fn task4411_bg_dma_bypasses_the_narrow_window() {
    let at = PREFILL
        .find("pub(crate) fn pf_preup_layer(")
        .expect("pf_preup_layer が無い");
    let body = &PREFILL[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(
        body.contains("crate::cuda::bg_dma_on()"),
        "前倒しの入口が BG_DMA のゲートを読んでいない"
    );
    assert!(
        body.contains("if !bg && !crate::model::exp_pf::early_route_window_ok(nt0, nt_all)"),
        "BG_DMA のときだけ窓の下限を外す形になっていない"
    );
    assert!(
        body.contains("crate::cuda::pf_preup_submit(lw.il, ne, &items)"),
        "前倒しの積み込みを呼んでいない"
    );
}

/// 2. 専用エンジンが別のスレッド名・別の台帳ラベル・別の置き場を持つ。
#[test]
fn task4411_bg_dma_has_its_own_worker_and_arena() {
    assert!(
        PREUP.contains("static BG_ST: std::cell::RefCell<St>"),
        "BG_DMA 専用の置き場 (BG_ST) が無い"
    );
    assert!(
        PREUP.contains("\"pf-bgdma\""),
        "BG_DMA のワーカースレッド名が無い"
    );
    assert!(
        PREUP.contains("\"[exp-pf-bgdma]\""),
        "BG_DMA の台帳ラベルが無い (PCIe / ホストの切り分けが読めない)"
    );
    // 写しと積み込みを別々に数える (task 4411 の切り分けの要件)。
    assert!(
        PREUP.contains("copy_s={copy_s:.2} enq_s={enq_s:.2} wait_s={wait_s:.2}"),
        "台帳に copy / enq / wait の内訳が無い"
    );
    // BG_DMA が on なら OVERLAP2 は積まない (arena を 2 個持たない)。
    let at = PREUP
        .find("pub(crate) fn preup_engine(")
        .expect("preup_engine が無い");
    let body = &PREUP[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(
        body.find("if bg_dma").unwrap_or(usize::MAX)
            < body.find("else if overlap2").unwrap_or(usize::MAX),
        "BG_DMA が優先されていない (arena を 2 個確保する)"
    );
}

/// 3. 既定 off。lab で採るまで production の経路は変わらない。
#[test]
fn task4411_bg_dma_defaults_off() {
    assert!(
        PREUP.contains("pub const DEFAULT_BG_DMA: bool = false;"),
        "既定 off でない"
    );
    assert!(
        PREUP.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_BG_DMA)"),
        "bool_or 形の既定読みでない"
    );
}

/// 4. 台帳と文書に載っている。
#[test]
fn task4411_bg_dma_is_registered_and_documented() {
    for name in ["DENNO_PF_EXP_BG_DMA", "DENNO_PF_EXP_BG_DMA_MB"] {
        assert!(
            ENV_GATES.contains(&format!("\"{name}\"")),
            "KNOWN_ENV_GATES に {name} が無い"
        );
        assert!(DOC.contains(name), "docs/ENV_GATES.md に {name} が無い");
    }
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_EXP_BG_DMA\""),
        "DEFAULT_OFF_GATES に BG_DMA が無い"
    );
    assert!(
        GATE_AUDIT.contains("crate::cuda::bg_dma_from_value"),
        "既定 off の probe が BG_DMA を読んでいない"
    );
}
