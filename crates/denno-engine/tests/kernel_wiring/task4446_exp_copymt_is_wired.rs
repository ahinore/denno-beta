// ---------------------------------------------------------------------------
// task 4446: `exp-pf-stream` のホスト写しを 1 MiB のブロックに割り、非 WC の
// リングへは `read(2)` で直接書くゲート `DENNO_PF_EXP_COPYMT` の配線。
//
// 検査する点:
//   1. `pf_copy_into_pin` がゲートを見て、`pread` の立たない層だけ COPYMT へ入る
//   2. ブロック割り (`exp_copymt_blocks`) と `read(2)` (`read_part_ptr`) を通る
//   3. 分割 DMA のリング (非 WC) だけ `read(2)` を許可する
//   4. 既定 off (明示しない限り production の経路は 1 バイトも変わらない)
//   5. 台帳 (env_gates / gate_audit) と docs に載っている
// ---------------------------------------------------------------------------

const PF_CHAIN: &str = include_str!("../../src/cuda/pf_chain.rs");
const EXP_PF: &str = include_str!("../../src/model/exp_pf.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. 入口がゲートを読み、`pread` の立たない層だけを COPYMT にする。
#[test]
fn task4446_copymt_gate_is_read_at_the_copy_entry() {
    let at = PF_CHAIN
        .find("pub(crate) fn pf_copy_into_pin(")
        .expect("pf_copy_into_pin が無い");
    let body = &PF_CHAIN[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(
        body.contains("let copymt = !pread && exp_pf::exp_copymt_on();"),
        "COPYMT のゲートが pread の外側で読まれていない"
    );
    assert!(
        body.contains("pf_copy_into_pin_impl(pin_base, parts, pread, copymt, false);"),
        "大きな pinned へ read(2) を許可してしまっている"
    );
}

/// 2. ブロック割りと `read(2)` が写しの本体に配線されている。
#[test]
fn task4446_copymt_splits_blocks_and_reads() {
    assert!(
        PF_CHAIN.contains("exp_pf::exp_copymt_blocks(r.len)"),
        "写しがブロックに割られていない"
    );
    let at = PF_CHAIN
        .find("let work = |&(off, src, ptr, len, cached, resident): &PfTask|")
        .expect("work が無い");
    let body = &PF_CHAIN[at..];
    let body = &body[..body.find("\n    };\n").unwrap_or(body.len())];
    assert!(body.contains("if allow_read {"), "read(2) の分岐が無い");
    assert!(
        body.contains("exp_pf::read_part_ptr(part, at, dst, len)"),
        "read(2) でリングへ書いていない"
    );
    assert!(
        body.contains("exp_pf::note_copymt(len)"),
        "COPYMT の発火が数えられていない"
    );
}

/// 3. 分割 DMA のリング (非 WC) だけ `read(2)` を許可する。
#[test]
fn task4446_only_the_non_wc_ring_allows_read() {
    let at = PF_CHAIN
        .find("pub(crate) fn pf_copy_into_pin_at(")
        .expect("pf_copy_into_pin_at が無い");
    let body = &PF_CHAIN[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(
        body.contains("pf_copy_into_pin_impl(dst, &sub, pread, copymt, copymt);"),
        "リングの写しが read(2) を許可していない (または許可しすぎ)"
    );
    // 専用プール (本数を振れる) が par 側に配線されている。
    assert!(
        PF_CHAIN.contains("pf_copymt_pool(exp_pf::exp_copymt_threads())"),
        "写し専用プールの選択が無い"
    );
}

/// 4. 既定 off。lab で採るまで production の経路は変わらない。
#[test]
fn task4446_copymt_defaults_off() {
    assert!(
        EXP_PF.contains("pub const DEFAULT_EXP_COPYMT: bool = false;"),
        "既定 off でない"
    );
    assert!(
        EXP_PF.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_EXP_COPYMT)"),
        "bool_or 形の既定読みでない"
    );
}

/// 5. 台帳と文書に載っている。
#[test]
fn task4446_copymt_is_registered_and_documented() {
    for name in ["DENNO_PF_EXP_COPYMT", "DENNO_PF_EXP_COPYMT_THREADS"] {
        assert!(
            ENV_GATES.contains(&format!("\"{name}\"")),
            "KNOWN_ENV_GATES に {name} が無い"
        );
        assert!(DOC.contains(name), "docs/ENV_GATES.md に {name} が無い");
    }
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_EXP_COPYMT\""),
        "DEFAULT_OFF_GATES に COPYMT が無い"
    );
    assert!(
        GATE_AUDIT.contains("crate::model::exp_pf::exp_copymt_from_value"),
        "既定 off の probe が COPYMT を読んでいない"
    );
}
