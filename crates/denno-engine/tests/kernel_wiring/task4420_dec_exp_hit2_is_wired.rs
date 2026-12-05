// ---------------------------------------------------------------------------
// task 4420: decode の hot expert を prefill の追い出しから守る
// `DENNO_DEC_EXP_HIT2` (既定 off) の配線。
// ---------------------------------------------------------------------------

use crate::*;

/// ゲート関数・hot の印を付ける経路・犠牲者の選び方・prefill の入口・
/// 台帳 (env / gate_audit / docs) が揃っていること。
#[test]
fn task4420_dec_exp_hit2_is_wired() {
    let vram = include_str!("../../src/model/expert_vram.rs");
    // 1. ゲート関数は既定 off (bool_or(.., DEFAULT_DEC_EXP_HIT2)) で env を読む。
    let at = vram
        .find("pub fn dec_exp_hit2_from_value(")
        .expect("dec_exp_hit2_from_value が無い");
    let body = &vram[at..];
    let body = &body[..body.find("\n}").expect("関数の終わりが無い")];
    assert!(
        body.contains("bool_or(v, false)"),
        "既定 off の bool_or で読んでいない"
    );
    assert!(
        vram.contains("pub const DEFAULT_DEC_EXP_HIT2: bool = false;"),
        "既定が off でない"
    );
    assert!(
        vram.contains("pub const DEC_EXP_HIT2_ENV: &str = \"DENNO_DEC_EXP_HIT2\";"),
        "env 名の const が無い"
    );
    // 2. 実経路のキャッシュは env を見て保護を付ける。
    assert!(
        vram.contains(".with_dec_protect(super::dec_exp_hit2_on())"),
        "init が保護を付けていない"
    );
    // 3. decode の参照 (get_mut / insert / touch_many_count) が印を付ける。
    assert!(
        vram.matches("if protect && !slot.hot {").count() >= 1,
        "get_mut が hot を付けていない"
    );
    assert!(
        vram.contains("let hot = self.protect_dec && !in_prefill_phase();"),
        "insert が hot を付けていない"
    );
    assert!(
        vram.contains("pub fn in_prefill_phase()"),
        "prefill の判定関数が無い"
    );
    // 4. 犠牲者は hot を先に見る (hot でない 1 本を優先)。
    let at = vram.find("fn victim_inner(").expect("victim_inner が無い");
    let body = &vram[at..];
    let body = &body[..body.find("\n    }").expect("関数の終わりが無い")];
    assert!(
        body.contains("let protect = self.protect_dec;"),
        "victim が保護を見ていない"
    );
    assert!(
        body.matches("let hot = protect && ").count() == 2,
        "抽選と全件走査の両方で hot を見ていない"
    );
    assert!(
        body.contains("(hot, f, lu) < (bh, bf, bt)"),
        "hot を最優先の比較キーにしていない (抽選)"
    );
    assert!(
        body.contains("(hot, f, s.last_use) < (bh, bf, bt)"),
        "hot を最優先の比較キーにしていない (全件走査)"
    );
    // 5. prefill の入口でガードを取り、hot を全消しする。
    let pf = include_str!("../../src/model/qwen4exp/prefill.rs");
    assert!(
        pf.contains("crate::model::expert_vram::prefill_phase_guard()"),
        "prefill の入口でガードを取っていない"
    );
    assert!(
        vram.contains("pub fn clear_dec_hot(&mut self)"),
        "hot の全消しが無い"
    );
    // 6. [dec-hit] に保護の台帳が出る (発火を数える)。
    let dh = include_str!("../../src/model/dec_hit.rs");
    assert!(
        dh.contains("expert_vram::hot_stats()"),
        "[dec-hit] が hot_stats を出していない"
    );
    assert!(
        dh.contains("hot={hot_n} hot_marked={hot_marked} hot_fb={hot_fb}"),
        "[dec-hit] の行に hot の欄が無い"
    );
    // 7. 環境変数台帳 (既定 off)。
    let env = include_str!("../../src/env_gates.rs");
    assert!(
        env.contains("\"DENNO_DEC_EXP_HIT2\""),
        "KNOWN_ENV_GATES に無い"
    );
    assert!(
        env.contains("(\"DENNO_DEC_EXP_HIT2\", \"off\")"),
        "KNOWN_ENV_DEFAULTS で既定 off でない"
    );
    // 8. gate_audit の既定 off 台帳に載っている (未設定で false)。
    let audit = include_str!("../../src/gate_audit.rs");
    let at = audit
        .find("pub const DEFAULT_OFF_GATES")
        .expect("DEFAULT_OFF_GATES が無い");
    let table = &audit[at..];
    assert!(
        table.contains("env: \"DENNO_DEC_EXP_HIT2\""),
        "DEFAULT_OFF_GATES に無い"
    );
    assert!(
        table.contains("parse: crate::model::expert_vram::dec_exp_hit2_from_value"),
        "DEFAULT_OFF_GATES の解釈関数が違う"
    );
    // 9. docs/ENV_GATES.md に載っている (gen-env-gates で再生成)。
    let docs = include_str!("../../../../docs/ENV_GATES.md");
    assert!(
        docs.contains("DENNO_DEC_EXP_HIT2"),
        "docs/ENV_GATES.md に無い (gen-env-gates で再生成)"
    );
    // 10. 既定 off の台帳は cuda feature の下にある (テストは cfg で包む)。
    #[cfg(feature = "cuda")]
    {
        use denno_engine::gate_audit::DEFAULT_OFF_GATES;
        let row = DEFAULT_OFF_GATES
            .iter()
            .find(|g| g.env == "DENNO_DEC_EXP_HIT2")
            .expect("DEFAULT_OFF_GATES に DENNO_DEC_EXP_HIT2 が無い");
        assert!(!(row.parse)(None), "未設定で on になっている");
        assert!((row.parse)(Some("1")), "=1 で on にならない");
    }
}
