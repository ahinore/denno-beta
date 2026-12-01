use crate::*;

/// `DENNO_PF_PLE_PIN`: 既定 off、往復バッファが pinned (`PfHostBuf`) になる。
///
/// 台帳 (`SUB_RES_UP`) のバイト数は変わらないので、効いたかは lab の
/// `res_up` / `ple` の ms で見る。
#[cfg(feature = "cuda")]
#[test]
fn task393_ple_pin_is_wired_to_the_round_trip_buffer() {
    assert_eq!(
        qwen4exp_src()
            .matches("pub const PLE_PIN_ENV: &str = \"DENNO_PF_PLE_PIN\";")
            .count(),
        1,
        "env 名の宣言が 1 箇所でない"
    );
    assert!(
        qwen4exp_src().contains("pub const DEFAULT_PLE_PIN: bool = true;"),
        "既定が on でない (lab t393a/t393b で採った)"
    );
    let f = qwen4exp_src()
        .split("pub(crate) fn pf_ple_pin_from_value(")
        .nth(1)
        .expect("解釈が無い");
    let head = &f[..f.find('}').expect("本体が無い")];
    assert!(
        head.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "真値の集合が変わった"
    );
    assert!(
        head.contains("None | Some(\"\") => DEFAULT_PLE_PIN"),
        "未設定・空が既定へ落ちていない"
    );
    // 取る側: ゲート on なら pinned の 1 本を使い回す (長さは要求どおり)。
    let take = qwen4exp_src()
        .split("fn pf_ple_back_take_with(")
        .nth(1)
        .expect("take が無い");
    assert!(
        take[..take.find("\n}\n").expect("本体が無い")]
            .contains("pf_ple_back_take_pin(len, reuse, pf_ple_pin_on())"),
        "take がゲートを見ていない"
    );
    let pin = qwen4exp_src()
        .split("fn pf_ple_back_take_pin(")
        .nth(1)
        .expect("pinned の枝が無い");
    let pbody = &pin[..pin.find("\n}\n").expect("本体が無い")];
    assert!(pbody.contains("if pinned {"), "pinned の枝が無い");
    assert!(
        pbody.contains("PlePinBuf::new(len)"),
        "pinned の確保が無い"
    );
    assert!(
        qwen4exp_src().contains("type PlePinBuf = crate::cuda::PfHostBuf;"),
        "pinned の実体が PfHostBuf でない"
    );
    assert!(
        pbody.contains("Some(b) if b.len() >= len => b"),
        "grow-only の使い回しでない"
    );
    // 返す側: pinned は pinned の置き場へ、Vec は Vec の置き場へ。
    let ret = qwen4exp_src()
        .split("fn pf_ple_back_return(")
        .nth(1)
        .expect("return が無い");
    let rbody = &ret[..ret.find("\n}\n").expect("本体が無い")];
    assert!(
        rbody.contains("Some(buf) => PLE_BACK_PIN.with(|c| *c.borrow_mut() = Some(buf)),"),
        "pinned を返していない"
    );
    assert!(
        rbody.contains("None => PLE_BACK_BUF.with(|c| *c.borrow_mut() = v),"),
        "Vec を返していない"
    );
    // 呼び出し側は今までどおりスライスとして使う (Deref/DerefMut)。
    assert!(
        qwen4exp_src().contains("impl std::ops::DerefMut for PleBack {"),
        "DerefMut が無い (呼び出し側が &mut [f32] を受ける前提が壊れる)"
    );
    // 往復の 2 本のコピーは今までどおり `pf_download_res` / `pf_upload_res`。
    let uses = qwen4exp_src().matches("crate::cuda::pf_download_res(&mut back)").count();
    assert_eq!(
        uses, 2,
        "PLE 層の res D2H が 2 箇所 (層優先 / チャンク優先) に無い"
    );
}
