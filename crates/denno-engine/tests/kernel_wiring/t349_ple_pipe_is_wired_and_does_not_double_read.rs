use crate::*;

/// task 349: `DENNO_PF_PLE_PIPE` が「プロンプト全体の先読み」を 1 本の生産
/// スレッドで流し、次の 1 チャンク先読みと**二重に走らない**こと。
#[test]
fn t349_ple_pipe_is_wired_and_does_not_double_read() {
    assert!(
        EXP_PF_SRC.contains("pub const PLE_PIPE_ENV: &str = \"DENNO_PF_PLE_PIPE\";"),
        "ゲート名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_PLE_PIPE: bool = true;"),
        "既定が on でない (task 353 の t353a で採用)"
    );
    // 生産スレッドはチャンク順に全部を流し、sync_channel で 1 個ずつ渡す。
    assert!(
        qwen4exp_src().contains("crate::model::exp_pf::ple_pipe()"),
        "qwen4exp からゲートを読んでいない"
    );
    assert!(
        qwen4exp_src().contains("std::sync::mpsc::sync_channel::<Result<Vec<Option<Vec<f32>>>>>(2)"),
        "生産と消費の口が無い"
    );
    assert!(
        qwen4exp_src().contains("let mut s = 0usize;"),
        "生産スレッドが先頭から流していない"
    );
    assert!(
        qwen4exp_src().contains("rx.recv()"),
        "消費者が受け取っていない"
    );
    // 二重読みしない: パイプが居るときは 1 チャンク先読みを起こさない。
    assert!(
        qwen4exp_src().contains("if ple_pre && ple_pipe_rx.is_none() && end < ctx.len() {"),
        "1 チャンク先読みとパイプが同時に走る"
    );
    // 値は変えない: 同じ gather 関数を通る。
    assert!(
        qwen4exp_src().contains("gather_ple_many_rt(rt.as_deref(), &c[..e], s)"),
        "パイプが gather 本体を通っていない"
    );
}
