//! task 4387: GDN prefill のパス 3 を v 列 1/8 版 (`DENNO_PF_GDN_OPT3`) で撃つ配線。
//!
//! - `.cu` に `dno_gdn_c64_scan_opt3` と本体があり、引数は scan_lite と同じ 15 本。
//! - 動的 smem は 25,600 B (`C64_SCAN_SMEM_C64_OPT3`)。ホストの見積りと一致する。
//! - ゲートは既定 off で `KNOWN_ENV_GATES` / `OPT_IN_PTX_GATES` /
//!   `DEFAULT_OFF_GATES` に載る。
//! - 選択は lite より先、grid の y は 8 (`GDN_C64_OPT3_VBLOCKS`)。
//! - o を 1 回だけ書き、状態の lam_last 倍をアキュムレータで行う (値は同じ)。

const GDN_PF_C64_SRC: &str = include_str!("../../kernels/kernels_gdn_pf_c64.cu");

fn manifest() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(manifest().join(rel)).unwrap_or_else(|_| panic!("{rel} が読めない"))
}

#[test]
fn task4387_opt3_entry_is_in_the_cu() {
    assert!(
        GDN_PF_C64_SRC.contains("dno_gdn_c64_scan_opt3"),
        "v 列 1/8 版の entry が .cu に無い"
    );
    assert!(
        GDN_PF_C64_SRC.contains("c64_scan_opt3_body("),
        "v 列 1/8 版の本体が .cu に無い"
    );
    // 引数の数は scan_lite と同じ (ホストは同じ 15 引数を渡す)。
    let sig = |name: &str| -> usize {
        let at = GDN_PF_C64_SRC
            .find(&format!("\n{name}("))
            .unwrap_or_else(|| panic!("{name} の定義が無い"));
        let rest = &GDN_PF_C64_SRC[at..];
        let open = rest.find('(').expect("(");
        let close = rest.find(")\n{").expect(")");
        rest[open..close].matches(',').count() + 1
    };
    assert_eq!(sig("dno_gdn_c64_scan_opt3"), 15, "opt3 の引数の数");
    assert_eq!(sig("dno_gdn_c64_scan_lite"), 15, "lite の引数の数");
    // 動的 smem の #define とホストの見積り。
    assert!(
        GDN_PF_C64_SRC.contains("#define C64_SCAN_SMEM_C64_OPT3 25600"),
        "smem の #define が 25,600 B でない"
    );
    assert!(
        GDN_PF_C64_SRC.contains("#define C64_OPT3_DV 16"),
        "v 列の幅が 16 でない"
    );
    let cuda = read("src/cuda/gdn.rs");
    assert!(
        cuda.contains("pub(crate) fn c64_scan_smem_bytes_opt3(chunk: usize) -> usize {"),
        "ホストの c64_scan_smem_bytes_opt3 が無い"
    );
    // 本体は K/Q/W'/G を共有メモリに持たない (lite と同じ方針)。
    let body_at = GDN_PF_C64_SRC
        .find("c64_scan_opt3_body(")
        .expect("opt3 の本体");
    let body = &GDN_PF_C64_SRC[body_at..];
    for gone in ["sK[", "sQ[", "sW[", "sG["] {
        assert!(
            !body.contains(gone),
            "opt3 の本体が {gone} を共有メモリに持っている"
        );
    }
    // o は 1 回だけ書く (旧の `o_out[idx] +=` の往復をしない)。
    assert!(
        !body.contains("o_out[idx] +="),
        "opt3 が o を 2 回書いている"
    );
    // 状態の lam_last 倍はアキュムレータで行う (sS を 1 往復しない)。
    assert!(
        body.contains("acc.x[q] *= ls;"),
        "状態の lam_last 倍がアキュムレータでない"
    );
    assert!(
        !body.contains("sS[r * LDV + c] *= sLam[C - 1];"),
        "opt3 が sS を共有メモリで 1 往復している"
    );
}

#[test]
fn task4387_opt3_gate_is_registered_and_off() {
    let cuda = read("src/cuda/gdn.rs");
    assert!(
        cuda.contains("pub const PF_GDN_OPT3_ENV: &str = \"DENNO_PF_GDN_OPT3\";"),
        "ゲート名の const が無い"
    );
    assert!(
        cuda.contains("pub const DEFAULT_GDN_OPT3: bool = false;"),
        "既定が off でない"
    );
    assert!(
        cuda.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_GDN_OPT3)"),
        "bool_or の形で読んでいない"
    );
    let eg = read("src/env_gates.rs");
    assert!(
        eg.contains("\"DENNO_PF_GDN_OPT3\","),
        "KNOWN_ENV_GATES に無い"
    );
    let ga = read("src/gate_audit.rs");
    let opt_in = ga
        .split("pub const OPT_IN_PTX_GATES")
        .nth(1)
        .expect("OPT_IN_PTX_GATES");
    assert!(
        opt_in.contains("env: \"DENNO_PF_GDN_OPT3\","),
        "既定 off の PTX 台帳 (OPT_IN_PTX_GATES) に無い"
    );
    assert!(
        opt_in.contains("entries: &[\"dno_gdn_c64_scan_opt3\"]"),
        "台帳の entry が opt3 でない"
    );
    let off = ga
        .split("pub const DEFAULT_OFF_GATES")
        .nth(1)
        .expect("DEFAULT_OFF_GATES");
    assert!(
        off.contains("env: \"DENNO_PF_GDN_OPT3\","),
        "既定 off の台帳 (DEFAULT_OFF_GATES) に無い"
    );
    let doc = read("../../docs/ENV_GATES.md");
    assert!(
        doc.contains("`DENNO_PF_GDN_OPT3`"),
        "docs/ENV_GATES.md に載っていない"
    );
}

#[test]
fn task4387_opt3_is_selected_before_lite_and_uses_8_vblocks() {
    let cuda = read("src/cuda/gdn.rs");
    assert!(
        cuda.contains("pub(crate) const GDN_C64_OPT3_VBLOCKS: usize = 8;"),
        "v ブロック数 8 の const が無い"
    );
    let opt3 = cuda
        .find("Some(f) if gdn_pf_c64_opt3_on() =>")
        .expect("opt3 の選択点が無い");
    let lite = cuda
        .find("Some(f) if gdn_pf_c64_smem2_on() =>")
        .expect("lite の選択点が無い");
    assert!(opt3 < lite, "opt3 の選択が lite より後ろにある");
    assert!(
        cuda.contains("(nv as u32, scan_vblocks as u32, 1),"),
        "grid の y が scan_vblocks でない"
    );
    assert!(
        cuda.contains("\"opt3\" => 8u8,"),
        "実体ログの opt3 のビットが無い"
    );
    assert!(
        cuda.contains("b\"dno_gdn_c64_scan_opt3\\0\""),
        "cuda/ が dno_gdn_c64_scan_opt3 を読んでいない"
    );
    // 既定 off なので decode 経路からは参照されない。
    let prefill = read("src/model/qwen4exp/prefill.rs");
    assert!(
        !prefill.contains("gdn_pf_c64_opt3_on"),
        "prefill.rs が OPT3 を直接見ている"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn task4387_opt3_parse_is_bool_or() {
    // 既定 off の台帳から解釈関数を引いて、未設定・空・明示値を見る
    // (関数は pub(crate) なので台帳の `parse` を通す)。
    let gate = denno_engine::gate_audit::DEFAULT_OFF_GATES
        .iter()
        .find(|g| g.env == "DENNO_PF_GDN_OPT3")
        .expect("DEFAULT_OFF_GATES に無い");
    let parse = gate.parse;
    assert!(!parse(None));
    assert!(!parse(Some("")));
    assert!(!parse(Some("0")));
    assert!(parse(Some("1")));
    assert!(parse(Some("on")));
}
