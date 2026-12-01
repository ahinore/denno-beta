use crate::*;

/// task 349: `DENNO_PF_STREAM_PREAD` が **WC を落として** pread を発火させ、
/// 既定は off のままであること (配線の 6 点)。
#[test]
fn t349_stream_pread_is_wired_through_the_wc_decision() {
    // 1. ゲート名と既定 off。
    assert!(
        EXP_PF_SRC.contains("pub const STREAM_PREAD_ENV: &str = \"DENNO_PF_STREAM_PREAD\";"),
        "ゲート名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_STREAM_PREAD: bool = false;"),
        "既定が off でない"
    );
    // 2. 純関数は「1 系だけ真」。
    assert!(
        EXP_PF_SRC.contains("pub fn stream_pread_from_value(v: Option<&str>) -> bool"),
        "純関数が無い"
    );
    // 3. WC の判断に繋がっている (WC のままだと pread は発火しない)。
    assert!(
        cuda_rs().contains(
            "let wc = exp_pf::stream_wc_for(st.k_mode) && !exp_pf::stream_pread();"
        ),
        "WC の判断にゲートが入っていない (pread が発火しない)"
    );
    // 4. pread の可否は従来どおり `!pin_wc` で決まる (この 1 本を消すと
    //    WC へ read(2) して極端に遅くなる)。
    assert!(
        cuda_rs().contains("&& !st.pin_wc[s]"),
        "pread の可否から pin_wc の条件が消えている"
    );
    // 5. 台帳 (`[exp-pf-stream]`) に spread= が出る。
    assert!(EXP_PF_SRC.contains("spread={}"), "[exp-pf-stream] に spread= が無い");
    // 6. ゲートは pread (task 325) と独立に読める。
    assert!(
        EXP_PF_SRC.contains("std::env::var(STREAM_PREAD_ENV)"),
        "env を読んでいない"
    );
}
