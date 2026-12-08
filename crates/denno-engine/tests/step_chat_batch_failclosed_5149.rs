//! task 5149: `Engine::step_chat_batch` の失敗時 fail-closed 回帰。
//!
//! 監査で見つかった fail-open: `step_chat_batch` は 1) で全セッションを
//! 無条件にサンプルして `generated` に push・ストリーム送出し、2) で初めて
//! slot / prefill 状態を検証していた。そのため
//!   - 未 install のセッション: Err を返しつつ 1 トークン生成/送出済み
//!   - prefill 途中のセッション: 空の logits から引いたトークンを prefill 途中の
//!     KV に forward して汚し、しかも `Ok([false])` を返す (呼び出し側は成功と誤認)
//! という状態破壊があった。修正後はサンプル前に全セッションを検査し、
//! 不正なら状態を一切変えず Err を返す。
//!
//! 本ファイルは修正後の契約を固定する:
//! 1. 未 install → Err ("not installed")・生成 0・送出 0。
//! 2. prefill 途中 → Err ("prefill が未完了")・生成 0・送出 0・KV 不変。
//! 3. 有効なバッチ (install + prefill 完了) は従来どおり動く。

use denno_engine::testutil::dummy_engine;
use denno_engine::{ChatMessage, ChatSession, GenParams};
use std::cell::Cell;
use std::rc::Rc;

fn greedy(n: usize) -> GenParams {
    GenParams {
        max_tokens: n,
        temperature: Some(0.0),
        ..Default::default()
    }
}
fn msgs(t: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: t.into(),
    }]
}

#[test]
fn uninstalled_batch_fails_without_generating() {
    let mut e = dummy_engine("p5149-batch-uninstalled", None).unwrap();
    let mut s = e.begin_chat(None, &msgs("t0"), &greedy(4)).unwrap();
    let deltas = Rc::new(Cell::new(0usize));
    let d = deltas.clone();
    let mut refs: Vec<&mut ChatSession> = vec![&mut s];
    let mut cbs: Vec<Box<dyn FnMut(&str)>> =
        vec![Box::new(move |_: &str| d.set(d.get() + 1)) as Box<dyn FnMut(&str)>];
    let err = e.step_chat_batch(&mut refs, &mut cbs).unwrap_err();
    drop(cbs);
    assert!(
        format!("{err:#}").contains("not installed"),
        "想定外のエラー: {err:#}"
    );
    assert_eq!(deltas.get(), 0, "失敗したバッチが delta を送出した");
    let o = s.into_output();
    assert_eq!(
        o.output_tokens, 0,
        "失敗したバッチがトークンを生成した (fail-open)"
    );
}

#[test]
fn mid_prefill_batch_fails_without_touching_kv() {
    let mut e = dummy_engine("p5149-batch-midprefill", None).unwrap();
    let mut s = e
        .begin_chat(None, &msgs("t0 t1 t2 t3 t4"), &greedy(4))
        .unwrap();
    e.install_session(&mut s).unwrap();
    // chunk=1 で prefill を途中で止める (prefill_done == false のまま常駐)
    assert!(!e.step_chat_budget(&mut s, 1, &mut |_| {}).unwrap());
    assert!(!s.prefill_done(), "前提: prefill は未完了");
    // install 済みの唯一の busy スロットを観測用に特定する。
    let slot = (0..e.slot_count())
        .find(|&i| e.slot_reserved(i) > 0)
        .expect("install 済みスロットが無い");
    let kv_before = e.slot_kv_len(slot);
    assert!(kv_before > 0, "前提: 1 トークンぶんは prefill 済み");

    let deltas = Rc::new(Cell::new(0usize));
    let d = deltas.clone();
    let mut refs: Vec<&mut ChatSession> = vec![&mut s];
    let mut cbs: Vec<Box<dyn FnMut(&str)>> =
        vec![Box::new(move |_: &str| d.set(d.get() + 1)) as Box<dyn FnMut(&str)>];
    let err = e.step_chat_batch(&mut refs, &mut cbs).unwrap_err();
    drop(cbs);
    assert!(
        format!("{err:#}").contains("prefill が未完了"),
        "想定外のエラー: {err:#}"
    );
    assert_eq!(
        deltas.get(),
        0,
        "prefill 途中のセッションが delta を送出した"
    );
    // 失敗時はスロットを解放し、部分 prefill の KV を捨てる (fail-closed)。
    assert_eq!(e.slot_busy_count(), 0, "失敗後もセッションが常駐扱いのまま");
    assert_eq!(e.slot_reserved_total(), 0);
    assert_eq!(e.slot_kv_len(slot), 0, "部分 prefill の KV が残っている");
    let o = s.into_output();
    assert_eq!(
        o.output_tokens, 0,
        "prefill 途中のセッションがトークンを生成した"
    );
}

#[test]
fn valid_batch_still_runs_after_guard() {
    let mut e = dummy_engine("p5149-batch-valid", None).unwrap();
    let mut s0 = e.begin_chat(None, &msgs("t0"), &greedy(3)).unwrap();
    let mut s1 = e.begin_chat(None, &msgs("t15"), &greedy(3)).unwrap();
    e.install_session(&mut s0).unwrap();
    e.install_session(&mut s1).unwrap();
    assert!(!e.step_chat(&mut s0, &mut |_| {}).unwrap());
    assert!(!e.step_chat(&mut s1, &mut |_| {}).unwrap());
    let mut refs: Vec<&mut ChatSession> = vec![&mut s0, &mut s1];
    let mut cbs: Vec<Box<dyn FnMut(&str)>> = (0..2)
        .map(|_| Box::new(|_: &str| {}) as Box<dyn FnMut(&str)>)
        .collect();
    let done = e
        .step_chat_batch(&mut refs, &mut cbs)
        .expect("有効なバッチが失敗した");
    assert_eq!(done.len(), 2);
    e.release_session(&mut s0);
    e.release_session(&mut s1);
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
}
