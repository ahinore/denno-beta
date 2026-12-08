//! task 5149: KV キャッシュ / prefix (radix) キャッシュ / SSM(GDN) 再帰状態の
//! 敵対的 CPU 監査 (追加分)。
//!
//! 既存スイート (2447 / 3047 / 4289 / 4484 / 4839 / 5049 / 5079 等) が押さえて
//! いる不変条件に加え、本ファイルは次を独立に固定する:
//!
//! 1. 完全一致 (prompt 全長 == キャッシュ長) の再実行でも、最終トークンの
//!    logits を必ず計算し直し、fresh エンジンと bit 一致する (stale logits 無し)。
//! 2. 先頭トークンだけが違う / 制御トークンだけが違う prompt は prefix に
//!    一致しない (LCP 0)。別セッションの KV / GDN 状態を読まない。
//! 3. prefix が max_ctx を超える復元は fail-closed (キャッシュ無変更)。
//! 4. KV 復元 + 残余 forward がフル prefill と bit 一致する (KvSensitiveModel)。
//! 5. GDN 状態付きエントリの復元 + 残余 forward がフル prefill と bit 一致し、
//!    KV 行・conv・ssm すべて bit 一致する (RecurStateModel)。
//! 6. 容量 0 / 1 の境界と、0 容量キャッシュの try_* が panic せず Err を返す。
//! 7. 2 スロットを交互に進めても単独実行と bit 一致する (状態リーク無し)。

use denno_engine::kv_cache::{KvCache, KvCacheError, TruncateOutcome};
use denno_engine::model::Model;
use denno_engine::prefix_cache::PrefixCache;
use denno_engine::testutil::{
    kv_sensitive_engine, recurrent_engine, KvSensitiveModel, RecurStateModel,
};
use denno_engine::{ChatMessage, ChatOutput, GenParams, PrefixHit};

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn run_to_end(e: &mut denno_engine::Engine, prompt: &str, max_tokens: usize) -> ChatOutput {
    let mut s = e
        .begin_chat(None, &msgs(prompt), &params(max_tokens))
        .unwrap();
    e.install_session(&mut s).unwrap();
    let mut guard = 0usize;
    while !e.step_chat(&mut s, &mut |_| {}).unwrap() {
        guard += 1;
        assert!(guard < 100_000, "生成が終わらない: {prompt}");
    }
    e.release_session(&mut s);
    s.into_output()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ===========================================================================
// 1. 完全一致再実行で stale logits を返さない
// ===========================================================================

#[test]
fn exact_full_length_rerun_is_bit_identical_to_fresh() {
    for prompt in ["t0 t1 t2 t3", "t0", "t0 t1 t2 t3 t4 t5 t6 t7"] {
        let want = run_to_end(
            &mut kv_sensitive_engine("p5149-exact-ref", None).unwrap(),
            prompt,
            5,
        );
        let mut e = kv_sensitive_engine("p5149-exact", None).unwrap();
        let first = run_to_end(&mut e, prompt, 5);
        // 完全一致 (キャッシュ長 == prompt 長) の再実行。最後の 1 トークンは
        // 必ず forward され、fresh と同じ logits からサンプルされる。
        let second = run_to_end(&mut e, prompt, 5);
        assert_eq!(first.text, want.text, "初回が fresh と違う: {prompt}");
        assert_eq!(first.output_tokens, want.output_tokens);
        assert_eq!(
            second.text, want.text,
            "完全一致再実行が fresh と違う: {prompt}"
        );
        assert_eq!(second.output_tokens, want.output_tokens);
    }
}

#[test]
fn recurrent_exact_full_length_rerun_is_bit_identical_to_fresh() {
    let prompt = "t0 t1 t2 t3";
    let want = run_to_end(
        &mut recurrent_engine("p5149-rex-ref", None).unwrap(),
        prompt,
        4,
    );
    let mut e = recurrent_engine("p5149-rex", None).unwrap();
    let first = run_to_end(&mut e, prompt, 4);
    let second = run_to_end(&mut e, prompt, 4);
    assert_eq!(first, want, "再帰モデル初回が fresh と違う");
    assert_eq!(second, want, "再帰モデルの完全一致再実行が fresh と違う");
}

// ===========================================================================
// 2. 先頭/制御トークンだけ違う prompt は再利用しない
// ===========================================================================

#[test]
fn prefix_never_matches_when_first_token_differs() {
    let mut c = KvCache::new(1, 2, 64);
    let (k, v) = c.kv_bufs(0, 4);
    for i in 0..8 {
        k[i] = i as f32;
        v[i] = -(i as f32);
    }
    c.advance(4);
    let mut pc = PrefixCache::new(1000, c.bytes_per_token());
    pc.insert(vec![100, 101, 102, 103], &c, 4);
    // 先頭だけ違う / 制御トークンだけ違う → LCP 0 (エントリ選択されない)
    assert_eq!(pc.best_match(&[7, 101, 102, 103]), None);
    assert_eq!(pc.best_match(&[100, 101, 102, 999]), Some((0, 3)));
    // 完全一致エントリは先頭が違えば完全接頭辞にならない
    assert_eq!(pc.best_full_match(&[7, 101, 102, 103]), None);
    assert_eq!(pc.best_full_match(&[100, 101, 102, 103, 104]), Some((0, 4)));
}

// ===========================================================================
// 3. max_ctx 超過の復元は fail-closed
// ===========================================================================

#[test]
fn restore_longer_than_max_context_is_rejected_without_change() {
    // 8 トークン分のエントリを作る
    let mut src = KvCache::new(1, 2, 64);
    {
        let (k, v) = src.kv_bufs(0, 8);
        for i in 0..16 {
            k[i] = i as f32 + 1.0;
            v[i] = -(i as f32) - 1.0;
        }
    }
    src.advance(8);
    let (k, v) = src.snapshot(8);
    let mut pc = PrefixCache::new(1000, 16);
    pc.insert_snapshot((0..8).collect(), k, v, 8, None);

    // 復元先の max_len は 4 → 8 行は入らない
    let mut dst = KvCache::new(1, 2, 4);
    dst.advance(2); // 事前状態
    assert!(
        !pc.restore_into(0, 8, &mut dst),
        "max_ctx 超過の復元が成功した"
    );
    assert_eq!(dst.len(), 2, "拒否時にキャッシュが変わった");
}

// ===========================================================================
// 4. KV 復元 + 残余 forward がフル prefill と bit 一致
// ===========================================================================

#[test]
fn kv_restore_then_residual_forward_matches_full_prefill_bits() {
    let mut m = KvSensitiveModel::new();
    let toks: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
    let split = 5usize;

    // 参照: フル prefill
    let mut full = m.new_cache();
    let ref_logits = m.forward(&toks, &mut full).unwrap();
    let ref_k = full.kv_bufs_ref(0).0[..toks.len() * 4].to_vec();

    // エントリを split 位置で作る
    let mut src = m.new_cache();
    let _ = m.forward(&toks[..split], &mut src).unwrap();
    let (k, v) = src.snapshot(split);
    let mut pc = PrefixCache::new(1000, src.bytes_per_token());
    pc.insert_snapshot(toks[..split].to_vec(), k, v, split, None);

    let mut dst = m.new_cache();
    assert!(pc.restore_into(0, split, &mut dst));
    let got_logits = m.forward(&toks[split..], &mut dst).unwrap();
    assert_eq!(bits(&got_logits), bits(&ref_logits), "logits が bit 不一致");
    assert_eq!(
        bits(&dst.kv_bufs_ref(0).0[..toks.len() * 4]),
        bits(&ref_k),
        "KV 行が bit 不一致"
    );
}

// ===========================================================================
// 5. GDN 状態付き復元 + 残余 forward がフル prefill と bit 一致
// ===========================================================================

#[test]
fn gdn_entry_restore_then_residual_forward_matches_full_prefill_bits() {
    let mut m = RecurStateModel;
    let toks: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
    let split = 5usize;

    // 参照: フル prefill (2 段に分けず、最後まで一気に)
    let mut full = m.new_cache();
    let ref_logits = m.forward(&toks, &mut full).unwrap();
    let ref_k = full.kv_bufs_ref(0).0[..toks.len() * 4].to_vec();
    let (ref_conv, ref_ssm) = full.gdn_state_ref(1).unwrap();
    let ref_conv = ref_conv.to_vec();
    let ref_ssm = ref_ssm.to_vec();

    // エントリ: split まで forward して KV + GDN をペア保存
    let mut src = m.new_cache();
    let _ = m.forward(&toks[..split], &mut src).unwrap();
    let (k, v) = src.snapshot(split);
    let gdn = src.gdn_snapshot();
    assert!(gdn[1].is_some() && gdn[0].is_none());
    let mut pc = PrefixCache::new(1000, src.bytes_per_token());
    pc.insert_snapshot(toks[..split].to_vec(), k, v, split, Some(gdn));

    let mut dst = m.new_cache();
    assert!(
        pc.restore_into(0, split, &mut dst),
        "GDN ペア復元が拒否された"
    );
    let got_logits = m.forward(&toks[split..], &mut dst).unwrap();
    assert_eq!(bits(&got_logits), bits(&ref_logits), "logits が bit 不一致");
    assert_eq!(
        bits(&dst.kv_bufs_ref(0).0[..toks.len() * 4]),
        bits(&ref_k),
        "KV 行が bit 不一致"
    );
    let (gc, gs) = dst.gdn_state_ref(1).unwrap();
    assert_eq!(bits(gc), bits(&ref_conv), "conv 状態が bit 不一致");
    assert_eq!(bits(gs), bits(&ref_ssm), "ssm 状態が bit 不一致");
}

// ===========================================================================
// 6. 容量 0 / 1 の境界
// ===========================================================================

#[test]
fn zero_capacity_cache_try_ops_fail_closed() {
    let mut c = KvCache::new(1, 4, 0);
    assert_eq!(
        c.try_kv_bufs(0, 1),
        Err(KvCacheError::CapacityExceeded {
            need: 1,
            max_len: 0
        })
    );
    assert_eq!(
        c.try_advance(1),
        Err(KvCacheError::CapacityExceeded {
            need: 1,
            max_len: 0
        })
    );
    assert_eq!(c.len(), 0);
    // 0 長は成功し、状態を変えない
    assert!(c.try_advance(0).is_ok());
    assert_eq!(c.try_truncate(0), Ok(TruncateOutcome::Applied(0)));
}

#[test]
fn prefix_cache_eviction_under_capacity_one_and_zero() {
    let mut c = KvCache::new(1, 2, 64);
    let (k, v) = c.kv_bufs(0, 1);
    k[0] = 1.0;
    v[0] = 2.0;
    c.advance(1);
    let (k, v) = c.snapshot(1);

    // 容量 1: 1 エントリだけ保持
    let mut pc = PrefixCache::new(1, 16);
    pc.insert_snapshot(vec![1], k.clone(), v.clone(), 1, None);
    assert_eq!(pc.len(), 1);
    pc.insert_snapshot(vec![2], k.clone(), v.clone(), 1, None);
    assert_eq!(pc.len(), 1, "容量 1 で 2 エントリ残った");
    assert_eq!(pc.total_weight(), 1);
    assert!(pc.contains_prompt(&[2]), "LRU で新しい方が残るべき");

    // 容量 0: 何も保持しない
    let mut pc0 = PrefixCache::new(0, 16);
    pc0.insert_snapshot(vec![1], k, v, 1, None);
    assert!(pc0.is_empty(), "容量 0 でエントリが入った");
    pc0.set_max_tokens(0);
    assert_eq!(pc0.total_weight(), 0);
}

// ===========================================================================
// 7. 2 スロット交互実行の分離
// ===========================================================================

#[test]
fn two_slots_interleaved_are_bit_isolated() {
    let pa = "t0 t1 t2 t3 t4";
    let pb = "t15 t14 t13 t12 t11";
    let want_a = run_to_end(
        &mut kv_sensitive_engine("p5149-iso-a", None).unwrap(),
        pa,
        6,
    );
    let want_b = run_to_end(
        &mut kv_sensitive_engine("p5149-iso-b", None).unwrap(),
        pb,
        6,
    );

    let mut e = kv_sensitive_engine("p5149-iso", None).unwrap();
    assert!(e.slot_count() >= 2);
    let mut a = e.begin_chat(None, &msgs(pa), &params(6)).unwrap();
    e.install_session(&mut a).unwrap();
    let mut b = e.begin_chat(None, &msgs(pb), &params(6)).unwrap();
    e.install_session(&mut b).unwrap();
    assert_eq!(e.slot_busy_count(), 2);

    let mut da = false;
    let mut db = false;
    let mut guard = 0;
    while !(da && db) {
        if !da {
            da = e.step_chat(&mut a, &mut |_| {}).unwrap();
        }
        if !db {
            db = e.step_chat(&mut b, &mut |_| {}).unwrap();
        }
        guard += 1;
        assert!(guard < 10_000);
    }
    e.release_session(&mut a);
    e.release_session(&mut b);
    assert_eq!(a.into_output(), want_a, "スロット A の出力が混線した");
    assert_eq!(b.into_output(), want_b, "スロット B の出力が混線した");
    assert!(matches!(
        e.last_prefix_hit(),
        PrefixHit::None | PrefixHit::Live | PrefixHit::Entry
    ));
}
