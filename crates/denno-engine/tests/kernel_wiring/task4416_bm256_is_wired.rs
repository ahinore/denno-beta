// ---------------------------------------------------------------------------
// task 4416: prefill expert の gu (IQ2_S / IQ3_XXS) を **BM=256 / 512 スレッド**
// で回すゲート `DENNO_PF_EXP_BM256` の配線。
//
// 1 ブロック = 256 トークン (16 warp x 16 行) にして、重みタイルのデコードを
// 前半 256 スレッド = gate、後半 256 スレッド = up の 1 枚ずつに分ける。
// 重み 1 枚あたりのデコード回数が半減する (P4371 の #1 残件)。
//
// 検査する点:
//   1. `.cu` に BM=256 のエントリと 512 スレッドの launch_bounds がある
//   2. デコードが tid>>8 で 2 枚に分かれている (1 スレッド 1 枚)
//   3. ホスト側の名前 const / 引数の数 / 選択点が揃っている
//   4. 既定 off (明示しない限り production の経路は 1 バイトも変わらない)
//   5. 台帳 (env_gates / gate_audit) と docs に載っている
//   6. VRAM 中立 (device の確保を持たない)
// ---------------------------------------------------------------------------

use crate::*;

const EXP_TC8Q3_SRC: &str = include_str!("../../kernels/kernels_exp_iq_tc8q3.cu");
const GEMM_SRC: &str = include_str!("../../src/cuda/gemm.rs");
const CTX_SRC: &str = include_str!("../../src/cuda/ctx.rs");
const EXP_PF_SRC: &str = include_str!("../../src/model/exp_pf.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. `.cu`: 2 本の BM=256 エントリ、タイルの define、512 スレッド。
#[test]
fn task4416_bm256_kernels_exist() {
    for n in [
        "dno_exp_tc8q3_gu_iq2s_bm256",
        "dno_exp_tc8q3_gu_iq3xxs_bm256",
    ] {
        assert!(
            EXP_TC8Q3_SRC.contains(n),
            "{n} が kernels_exp_iq_tc8q3.cu に無い"
        );
    }
    let d = defines(EXP_TC8Q3_SRC);
    assert_eq!(eval_define("T8Q2_BM2", &d), 256, "BM=256 の define が無い");
    assert_eq!(
        eval_define("T8Q2_THREADS2", &d),
        512,
        "512 スレッドの define が無い"
    );
    assert_eq!(eval_define("T8Q2_BM", &d), 128, "BM=128 の経路が消えた");
    assert_eq!(
        eval_define("T8Q2_THREADS", &d),
        256,
        "256 スレッド版が消えた"
    );
    // 512 スレッド版は 1 ブロック/SM (register を 128 まで使う)。
    assert!(
        EXP_TC8Q3_SRC.contains("__launch_bounds__(T8Q2_THREADS2, 1)"),
        "BM=256 版の launch_bounds が無い"
    );
    // 引数は BM=128 版と同じ 13 本 (ABI を共有する)。
    assert_eq!(rust_const("TC8Q3_GU_NARGS"), 13, "gu の引数の数");
}

/// 2. デコードが 1 スレッド 1 枚に分かれている (この版の機構そのもの)。
#[test]
fn task4416_bm256_splits_the_dequant_between_gate_and_up() {
    let at = EXP_TC8Q3_SRC
        .find("t8q2_body_gu_v3m2(")
        .expect("BM=256 の本体が無い");
    let body = &EXP_TC8Q3_SRC[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(
        body.contains("const int mi = tid >> 8;"),
        "前半/後半 256 スレッドの振り分けが無い"
    );
    assert!(
        body.contains("const unsigned char* wmat = mi ? wu : wg;"),
        "1 スレッドが 2 枚 (gate と up) をデコードしている"
    );
    // ブロックは 16 warp x 16 行 = 256 トークン。
    assert!(
        body.contains("const int m0 = (int)blockIdx.y * T8Q2_BM2;"),
        "m0 が BM=256 で進んでいない"
    );
    // cp.async の積みは 4 分割 (128 行を 512 スレッドで)。
    assert!(
        EXP_TC8Q3_SRC.contains("t8q2_stage_w4<TY>(sRG, sRU, wg, wu, n0, row_bytes, 0, 0, tid);"),
        "4 分割の生ブロック積みが無い"
    );
    // 数値不変の担保: epilogue は v3 と共通の関数を通す。
    assert!(
        body.contains("t8q2_epilogue_gu(ag, au, n0, n_out, nb_out, act8, act_s, rb, tok0, tok1"),
        "epilogue が v3 と共通でない (数値が変わりうる)"
    );
    let v3 = EXP_TC8Q3_SRC
        .find("t8q2_body_gu_v3(")
        .expect("v3 の本体が無い");
    let v3body = &EXP_TC8Q3_SRC[v3..];
    let v3body = &v3body[..v3body.find("\n}\n").unwrap_or(v3body.len())];
    assert!(
        v3body.contains("t8q2_epilogue_gu(ag, au, n0, n_out, nb_out, act8, act_s, rb, tok0, tok1"),
        "v3 の epilogue が共通関数に置き換わっていない"
    );
}

/// 3. ホスト: 名前 const / 読み込み / 選択 / 起動形。
#[test]
fn task4416_bm256_is_wired_on_the_host() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let host = std::fs::read_to_string(manifest.join("src/cuda/mod.rs"))
        .expect("src/cuda/mod.rs が読める");
    for n in [
        "dno_exp_tc8q3_gu_iq2s_bm256",
        "dno_exp_tc8q3_gu_iq3xxs_bm256",
    ] {
        assert!(host.contains(n), "ホストの const に {n} が無い");
    }
    assert!(
        host.contains("gu256: Option<[CUfunction; 2]>"),
        "旧い PTX 用の Optional な持ち方が無い"
    );
    assert!(
        host.contains("pub(crate) const EXTC8_BM2: usize = 256;"),
        "BM=256 の const が無い"
    );
    assert!(
        host.contains("pub(crate) const EXTC8_THREADS2: usize = 512;"),
        "512 スレッドの const が無い"
    );
    // 読み込みは「両方 13 引数のときだけ」。
    let pf = std::fs::read_to_string(manifest.join("src/cuda/moe_pf.rs"))
        .expect("src/cuda/moe_pf.rs が読める");
    assert!(
        pf.contains("has_gu256 = TC8Q3_GU256_NAMES"),
        "PTX のエントリ検査が無い"
    );
    assert!(
        pf.contains("get(&TC8Q3_GU256_NAMES).and_then(|v| v.try_into().ok())"),
        "BM=256 版の gu を読んでいない"
    );
    // 選択点は 1 箇所で、ゲート + 行数の両方を見る。
    assert!(
        pf.contains("let gu2 = if crate::model::exp_pf::pf_exp_bm256_on() {"),
        "ゲートの選択点が無い"
    );
    // カーネルと起動形を対で選ぶ (BM=256 版を BM=128 の形で起動すると出力が壊れる)。
    // task 4451: BYTOK 版を挟むので、対で選ぶ変数は `gu_base` になった
    // (BYTOK を選ばない回は `gu_launch = gu_base` で従来どおり)。
    assert!(
        pf.contains("let (gu_base, gu_tile) = match gu2 {"),
        "カーネルと起動形が対で選ばれていない"
    );
    assert!(
        pf.contains("Some(f) if max_m >= EXTC8_BM2 => {"),
        "256 行未満で BM=256 版を選ばない条件が無い"
    );
    assert!(
        pf.contains("_ => (gu_fn, tc8q_gu_tile(false, max_m, tc.bm())),"),
        "BM=128 への切り戻しが無い"
    );
    assert_eq!(
        pf.matches("pf_exp_bm256_on()").count(),
        1,
        "選択点が 1 箇所でない"
    );
    // 純関数: 256 行未満は BM=128、256 以上は BM=256。
    assert!(
        GEMM_SRC.contains("pub(crate) fn tc8q_gu_tile(bm2: bool, max_m: usize, bm: usize)"),
        "tc8q_gu_tile が無い"
    );
    assert!(
        GEMM_SRC.contains("(EXTC8_BM2, EXTC8_THREADS2 as u32)"),
        "BM=256 の起動形が無い"
    );
    assert!(
        GEMM_SRC.contains("((ff / bn) as u32, tiles_gu, nseg as u32),"),
        "gu の grid が BM=256 のタイル数でない"
    );
    assert!(
        GEMM_SRC.contains("(gu_tile.1, 1, 1),"),
        "gu の blockDim が 512 でない"
    );
    // 関数を引く口。
    assert!(
        CTX_SRC.contains("pub(crate) fn gu_bm256(&self, slot_gu: usize) -> Option<CUfunction>"),
        "TcSet::gu_bm256 が無い"
    );
    assert!(
        CTX_SRC.contains("TcSet::Iq8q3(t) => t.gu256.map(|f| f[slot_gu]),"),
        "gu256 を引いていない"
    );
}

/// 4. 既定 off。lab で採るまで production の経路は変わらない。
#[test]
fn task4416_bm256_defaults_off() {
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_PF_EXP_BM256: bool = false;"),
        "既定 off でない"
    );
    assert!(
        EXP_PF_SRC.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_PF_EXP_BM256)"),
        "bool_or 形の既定読みでない"
    );
    assert!(
        EXP_PF_SRC.contains("pub const PF_EXP_BM256_ENV: &str = \"DENNO_PF_EXP_BM256\";"),
        "env 名の const が無い"
    );
}

/// 5. 台帳と文書に載っている。cuda feature 無しでは台帳の const が無いので、
///    その参照は `#[cfg(feature = "cuda")]` で囲む。
#[test]
fn task4416_bm256_is_registered_and_documented() {
    let name = "DENNO_PF_EXP_BM256";
    assert!(
        ENV_GATES.contains(&format!("\"{name}\"")),
        "KNOWN_ENV_GATES に {name} が無い"
    );
    assert!(DOC.contains(name), "docs/ENV_GATES.md に {name} が無い");
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_EXP_BM256\""),
        "DEFAULT_OFF_GATES に {name} が無い"
    );
    assert!(
        GATE_AUDIT.contains("crate::model::exp_pf::pf_exp_bm256_from_value"),
        "既定 off の probe が {name} を読んでいない"
    );
    #[cfg(feature = "cuda")]
    {
        let probe = denno_engine::gate_audit::default_off_gate_probe();
        let (_, on) = probe
            .iter()
            .find(|(env, _)| *env == name)
            .unwrap_or_else(|| panic!("{name} が DEFAULT_OFF_GATES の probe に無い"));
        assert!(!*on, "{name} の未設定が off でない");
    }
}

/// 6. VRAM 中立: BM=256 版も device の確保を持たない (smem だけ)。
#[test]
fn task4416_bm256_adds_no_device_memory() {
    assert!(
        !EXP_TC8Q3_SRC.contains("cudaMalloc") && !EXP_TC8Q3_SRC.contains("malloc("),
        "tc8q3 の .cu が device の確保を持っている (VRAM 中立でない)"
    );
    // smem は v3 と同じ 2 段 x 64 行 (BM を増やしても smem を増やさない)。
    let at = EXP_TC8Q3_SRC
        .find("t8q2_body_gu_v3m2(")
        .expect("BM=256 の本体が無い");
    let body = &EXP_TC8Q3_SRC[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(
        body.contains("__shared__ __align__(16) unsigned char sRG[2 * 64 *"),
        "生ブロックの smem が 2 段 x 64 行でない"
    );
}
