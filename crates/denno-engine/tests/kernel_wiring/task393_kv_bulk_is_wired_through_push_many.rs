use crate::*;

// ---------------------------------------------------------------------------
// task 393: 既定モデル prefill のホスト仕事を減らす 2 本
//
// 14k cold の `[q4ledger-pf]` (lab t402b の b2、model=flash-next-UD-IQ3_XXS) は
// `full` wall 1,140.4 / cpu 655.1 / exposed 501.6 ms と
// `other` wall 1,091.4 / cpu 1,091.4 / exposed 919.8 ms で、後者の中は
// `res_up=201.0 [h=1148.4MB/14 d=645.3MB/8]` と `ple=202.4 [d=717.7MB/14]`。
// どちらも「チャンクごとに作り直す大きな Vec」と「pageable の同期コピー」で、
// ゲート 2 本 (`DENNO_PF_KV_BULK` / `DENNO_PF_PLE_PIN`) の内側で形だけ変える。
// ---------------------------------------------------------------------------

/// `DENNO_PF_KV_BULK`: 既定 off、env 名は 1 箇所、積む先は `push_many`。
///
/// 緑は発火の証拠ではない (lab の `full` 段の cpu / exposed で数える)。
#[cfg(feature = "cuda")]
#[test]
fn task393_kv_bulk_is_wired_through_push_many() {
    assert_eq!(
        ATTN_SRC
            .matches("pub const PF_KV_BULK_ENV: &str = \"DENNO_PF_KV_BULK\";")
            .count(),
        1,
        "env 名の宣言が 1 箇所でない"
    );
    assert!(
        ATTN_SRC.contains("pub const DEFAULT_PF_KV_BULK: bool = true;"),
        "既定が on でない (lab t393a/t393b で採った)"
    );
    // 解釈は「未設定・空は既定 (off)、明示的な真値だけ on」。
    let f = ATTN_SRC
        .split("pub(crate) fn pf_kv_bulk_from_value(")
        .nth(1)
        .expect("解釈が無い");
    let head = &f[..f.find('}').expect("本体が無い")];
    assert!(
        head.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "真値の集合が変わった"
    );
    assert!(
        head.contains("None | Some(\"\") => DEFAULT_PF_KV_BULK"),
        "未設定・空が既定へ落ちていない"
    );
    // 呼び出し側: 一時バッファはスクラッチから取り、まとめ積みは push_many。
    assert!(
        ATTN_SRC.contains("let kv_bulk = pf_kv_bulk_on();"),
        "呼び出し側がゲートを見ていない"
    );
    assert!(
        ATTN_SRC.contains("let mut kv_scratch = KvBulkScratch::take(nt * kv, kv_bulk);"),
        "一時バッファがスクラッチ経由でない"
    );
    assert!(
        !ATTN_SRC.contains("let mut ks = vec![0f32; nt * kv];\n        let mut vs = vec![0f32; nt * kv];\n        let cache_id"),
        "dev 連鎖の経路にチャンクごとの Vec が残っている"
    );
    assert!(
        ATTN_SRC.contains("if let Err(e) = self.cache.push_many(layer, k, v, nt) {"),
        "pinned 直送の枝が push_many を使っていない"
    );
    assert_eq!(
        ATTN_SRC
            .matches(".push_many(layer, &kv_scratch.k, &kv_scratch.v, nt)?")
            .count(),
        2,
        "落ちた枝 (先に積む / 後ろへ回す) の両方で push_many になっていない"
    );
    // スクラッチは drop で返す (途中で Ok(None) に落ちても取りこぼさない)。
    assert!(
        ATTN_SRC.contains("impl Drop for KvBulkScratch {"),
        "スクラッチの返却が Drop でない"
    );
    assert!(
        ATTN_SRC.contains("if self.reuse {\n            let k = std::mem::take(&mut self.k);"),
        "Drop が使い回しのときだけ返していない"
    );
}
