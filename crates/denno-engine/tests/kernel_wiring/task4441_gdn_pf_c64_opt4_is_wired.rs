//! task 4441: GDN prefill のパス 2 (wy) を Rdec 行 stride 65 版
//! (`DENNO_PF_GDN_OPT4`) で撃ち、パス 3 も v 列 1/8 版 (`dno_gdn_c64_scan_opt3`)
//! にする配線。
//!
//! - `.cu`: `dno_gdn_c64_wy_opt4` (引数は旧 wy と同じ 14 本) と、本体
//!   `c64_wy_body<RDEC_STRIDE>` の 2 本の実体化 (64 / 65)。
//! - 動的 smem は旧 wy と同じ 99,072 B (Rdec は sXb の先頭を使い回す)。
//! - ゲートは既定 off で `KNOWN_ENV_GATES` / `OPT_IN_PTX_GATES` /
//!   `DEFAULT_OFF_GATES` に載り、docs/ENV_GATES.md にも出る。
//! - 選択は wy も scan も opt4 が先。落ち口は旧 wy / opt3 / lite。

const GDN_PF_C64_SRC: &str = include_str!("../../kernels/kernels_gdn_pf_c64.cu");

fn manifest() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(manifest().join(rel)).unwrap_or_else(|_| panic!("{rel} が読めない"))
}

#[test]
fn task4441_wy_opt4_entry_and_template_are_in_the_cu() {
    assert!(
        GDN_PF_C64_SRC.contains("dno_gdn_c64_wy_opt4"),
        "stride 65 版の entry が .cu に無い"
    );
    // 本体は 1 本のテンプレートで、3 つの entry (旧 / opt4 / opt5) がそれを呼ぶ
    // (式の二重管理を避ける)。task 5107 でワイドブロック版が増えた。
    assert!(
        GDN_PF_C64_SRC.contains("c64_wy_body<C64_WY_RDEC_STRIDE, C64_DK, C64_WY_THREADS>(")
            && GDN_PF_C64_SRC
                .contains("c64_wy_body<C64_WY_RDEC_STRIDE_OPT4, C64_WY_LDK_OPT4, C64_WY_THREADS>(")
            && GDN_PF_C64_SRC.contains(
                "c64_wy_body<C64_WY_RDEC_STRIDE_OPT4, C64_WY_LDK_OPT4, C64_WY5_THREADS>("
            ),
        "テンプレートの実体化が 3 本 (旧 / opt4 / opt5) でない"
    );
    // mma のオペランド (sK / sQ) も行 stride を +8 する (128 bf16 = 64 バンク分)。
    assert!(
        GDN_PF_C64_SRC.contains("#define C64_WY_LDK_OPT4 136"),
        "sK/sQ の opt4 の行 stride が 136 でない"
    );
    assert!(
        !GDN_PF_C64_SRC.contains("sQ + (mi * 16) * C64_DK"),
        "sQ の mma 読みがまだ 128 stride (バンク衝突が残る)"
    );
    assert!(
        GDN_PF_C64_SRC.contains("wmma::load_matrix_sync(af, sQ + (mi * 16) * LDK + kk * 16, LDK);"),
        "sQ の mma 読みが LDK を通っていない"
    );
    assert!(
        GDN_PF_C64_SRC.contains("#define C64_WY_RDEC_STRIDE 64"),
        "旧版の stride が 64 でない"
    );
    assert!(
        GDN_PF_C64_SRC.contains("#define C64_WY_RDEC_STRIDE_OPT4 65"),
        "opt4 の stride が 65 でない"
    );
    // 引数の数は旧 wy と同じ (ホストは同じ 14 引数を渡す)。
    let sig = |name: &str| -> usize {
        let at = GDN_PF_C64_SRC
            .find(&format!("\n{name}("))
            .unwrap_or_else(|| panic!("{name} の定義が無い"));
        let rest = &GDN_PF_C64_SRC[at..];
        let open = rest.find('(').expect("(");
        let close = rest.find(")\n{").expect(")");
        rest[open..close].matches(',').count() + 1
    };
    assert_eq!(sig("dno_gdn_c64_wy"), 14, "旧 wy の引数の数");
    assert_eq!(sig("dno_gdn_c64_wy_opt4"), 14, "wy_opt4 の引数の数");
    // バンク衝突の元 (行 stride = C) が本体に残っていないこと。
    assert!(
        !GDN_PF_C64_SRC.contains("sRdec[tid * C +"),
        "Rdec の行 stride がまだ C のまま (32-way のバンク衝突が残る)"
    );
    // Rdec の読みも stride を通っていること (書きだけ直すと値が壊れる)。
    assert!(
        GDN_PF_C64_SRC.contains("sRdec[i * RDEC_STRIDE + j]"),
        "Rdec の読みが stride を通っていない"
    );
    // smem の #define はホストの見積りと一致させる (旧 99,072 / opt4 101,120)。
    assert!(
        GDN_PF_C64_SRC.contains("#define C64_WY_SMEM_C64 99072"),
        "旧 wy の smem が 99,072 B でない"
    );
    assert!(
        GDN_PF_C64_SRC.contains("#define C64_WY_SMEM_C64_OPT4 101120"),
        "opt4 の smem が 101,120 B でない"
    );
}

#[test]
fn task4441_opt4_gate_is_registered_and_on() {
    let cuda = read("src/cuda/gdn.rs");
    assert!(
        cuda.contains("pub const PF_GDN_OPT4_ENV: &str = \"DENNO_PF_GDN_OPT4\";"),
        "ゲート名の const が無い"
    );
    assert!(
        cuda.contains("pub const DEFAULT_GDN_OPT4: bool = true;"),
        "既定が on でない (task 4476 で採択)"
    );
    assert!(
        cuda.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_GDN_OPT4)"),
        "bool_or の形で読んでいない"
    );
    assert!(
        cuda.contains("pub(crate) fn c64_wy_smem_bytes_opt4(chunk: usize) -> usize {"),
        "ホストの c64_wy_smem_bytes_opt4 が無い"
    );
    let eg = read("src/env_gates.rs");
    assert!(
        eg.contains("\"DENNO_PF_GDN_OPT4\","),
        "KNOWN_ENV_GATES に無い"
    );
    // ASCII 昇順 (OPT3 < OPT4 < SUB)。
    let i3 = eg.find("\"DENNO_PF_GDN_OPT3\",").expect("OPT3");
    let i4 = eg.find("\"DENNO_PF_GDN_OPT4\",").expect("OPT4");
    let is = eg.find("\"DENNO_PF_GDN_SUB\",").expect("SUB");
    assert!(
        i3 < i4 && i4 < is,
        "KNOWN_ENV_GATES の並びが ASCII 昇順でない"
    );
    let ga = read("src/gate_audit.rs");
    // task 4476: 既定 on の PTX 台帳へ移した。wy_opt4 と scan_opt3 の両方が要る。
    let on = ga
        .split("pub const DEFAULT_ON_GATES")
        .nth(1)
        .expect("DEFAULT_ON_GATES");
    let on = &on[..on.find("\n];").expect("台帳の終わり")];
    assert!(
        on.contains("env: \"DENNO_PF_GDN_OPT4\","),
        "既定 on の PTX 台帳 (DEFAULT_ON_GATES) に無い"
    );
    assert!(
        on.contains("entries: &[\"dno_gdn_c64_wy_opt4\", \"dno_gdn_c64_scan_opt3\"]"),
        "台帳の entry が wy_opt4 + scan_opt3 でない"
    );
    // 既定 off の台帳からは外れている (同じゲートを両方に載せない)。
    let off = ga
        .split("pub const DEFAULT_OFF_GATES")
        .nth(1)
        .expect("DEFAULT_OFF_GATES");
    let off = &off[..off.find("\n];").expect("台帳の終わり")];
    assert!(
        !off.contains("env: \"DENNO_PF_GDN_OPT4\","),
        "既定 off の台帳 (DEFAULT_OFF_GATES) にまだ残っている"
    );
    let doc = read("../../docs/ENV_GATES.md");
    assert!(
        doc.contains("`DENNO_PF_GDN_OPT4`"),
        "docs/ENV_GATES.md に載っていない"
    );
}

#[test]
fn task4441_opt4_is_selected_before_the_plain_wy_and_scan() {
    let cuda = read("src/cuda/gdn.rs");
    // パス 2: opt4 を先に見て、落ち口が旧 wy。
    let wy = cuda
        .split("// ---- パス 2 ----")
        .nth(1)
        .expect("パス 2 が無い");
    let sel = wy
        .find("Some(f) if gdn_pf_c64_opt4_on() =>")
        .expect("wy の opt4 選択点が無い");
    let plain = wy
        .find("_ => (fns.f_c64_wy, c64_wy_smem_bytes(chunk), \"plain\"),")
        .expect("旧 wy への落ち口が無い");
    assert!(sel < plain, "opt4 の選択が旧 wy より後ろにある");
    assert!(
        wy.contains("c64_wy_smem_bytes_opt4(chunk)"),
        "opt4 の smem 見積りを渡していない"
    );
    assert!(
        cuda.contains("b\"dno_gdn_c64_wy_opt4\\0\""),
        "cuda/ が dno_gdn_c64_wy_opt4 を読んでいない"
    );
    // パス 3: opt4 -> opt3 -> lite の順。
    let s4 = cuda
        .find("Some(f) if gdn_pf_c64_opt4_on() => (")
        .expect("scan の opt4 選択点が無い");
    let s3 = cuda
        .find("Some(f) if gdn_pf_c64_opt3_on() =>")
        .expect("scan の opt3 選択点が無い");
    let lite = cuda
        .find("Some(f) if gdn_pf_c64_smem2_on() =>")
        .expect("lite の選択点が無い");
    assert!(
        s4 < s3 && s3 < lite,
        "scan の選択順が opt4 -> opt3 -> lite でない"
    );
    assert!(
        cuda.contains("\"opt4\" => 16u8,"),
        "実体ログの opt4 のビットが無い"
    );
    assert!(
        cuda.contains("wy の実体: {wy_kind}"),
        "wy の実体を 1 回だけ出す計器が無い (黙って旧 wy へ落ちた場合の証拠)"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn task4441_opt4_is_default_on_and_in_the_on_table() {
    // task 4476: 既定 on。未設定の `on()` が true を返し、台帳は on 側に 1 行。
    let gate = denno_engine::gate_audit::DEFAULT_ON_GATES
        .iter()
        .find(|g| g.env == "DENNO_PF_GDN_OPT4")
        .expect("DEFAULT_ON_GATES に無い");
    assert_eq!(gate.ptx, "kernels_gdn_pf_c64.ptx");
    assert_eq!(gate.entries, &["dno_gdn_c64_wy_opt4", "dno_gdn_c64_scan_opt3"]);
    assert!((gate.on)(), "未設定で on にならない (既定 on でない)");
    assert!(
        !denno_engine::gate_audit::DEFAULT_OFF_GATES
            .iter()
            .any(|g| g.env == "DENNO_PF_GDN_OPT4"),
        "DEFAULT_OFF_GATES にも載っている"
    );
}
