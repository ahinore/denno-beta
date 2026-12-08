//! task 5079: prefix_cache / kv_snapshot / multi-session isolation の
//! 敵対的 CPU 監査 (追加分)。
//!
//! 既存スイート (3047 / 4289 / 4484 / 4839 等) が押さえている不変条件のうち、
//! 本ファイルは次の 3 点を独立に固定する:
//!
//! 1. **max_tokens の整数オーバーフロー**: `prompt.len() + max_tokens` を素の
//!    `+` で判定していたため、`max_tokens` が `usize::MAX` 近傍だと和がラップし、
//!    コンテキストへのクランプも KV 予約のハード保証もすり抜けた
//!    (`install_session` の予約が prompt-1 になり、decode 途中で KV 容量超過)。
//!    飽和加算後は必ず `context` にクランプされ、予約は `prompt + (context-prompt)
//!    = context` になる。
//! 2. **同時セッションの分離**: 2 スロットに別プロンプトを載せて 1 ステップずつ
//!    交互に進めても、単独実行と出力がビット一致する (スロット取り違え・
//!    prefix cache 経由の混線が無い)。
//! 3. **境界 (0 / 最大長)**: 空 prompt・kv_len 0 の挿入拒否、n=0 と
//!    n=prompt.len()+1 の復元拒否、n=prompt.len() の復元成功。
//!
//! すべて公開 API と決定的ダミーモデルだけで回す (sleep / 環境変数 / GPU 無し)。

use denno_engine::engine::Engine;
use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::PrefixCache;
use denno_engine::testutil::{dummy_tokenizer, kv_sensitive_engine};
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

/// prefill 完了まで (必要なら decode も) 進めて出力を返す。
fn run_to_end(e: &mut Engine, prompt: &str, max_tokens: usize) -> ChatOutput {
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

// ===========================================================================
// 1. max_tokens の飽和クランプ
// ===========================================================================

/// `max_tokens = usize::MAX` でも `prompt + max_tokens` がラップせず、
/// `context - prompt` にクランプされ、KV 予約が `context` になる。
#[test]
fn huge_max_tokens_is_clamped_to_context_not_wrapped() {
    let mut e = kv_sensitive_engine("p5079-huge-max", None).unwrap();
    let ctx = e.context();
    let mut s = e
        .begin_chat(None, &msgs("t0 t1"), &params(usize::MAX))
        .unwrap();
    let prompt_len = s.input_tokens();
    assert!(prompt_len < ctx, "前提: prompt が context より短い");
    e.install_session(&mut s).unwrap();
    assert_eq!(
        e.slot_reserved_total(),
        ctx,
        "予約 = prompt + (context - prompt) = context でなければならない (ラップした?)"
    );
    // 完走できること (KV 容量超過エラーにならない)。ダミーは EOS で止まり得る。
    let mut guard = 0usize;
    while !e.step_chat(&mut s, &mut |_| {}).unwrap() {
        guard += 1;
        assert!(guard < 10_000, "生成が終わらない");
    }
    e.release_session(&mut s);
    assert_eq!(e.slot_reserved_total(), 0);
    assert_eq!(e.slot_busy_count(), 0);
}

/// `prompt + max_tokens` がちょうど 2^64 でラップする値でも、飽和判定なら
/// クランプされる (release ビルドで実際に起きるケース)。
#[test]
fn max_tokens_wrapping_to_zero_is_still_clamped() {
    let mut e = kv_sensitive_engine("p5079-wrap-zero", None).unwrap();
    let ctx = e.context();
    let probe = e.begin_chat(None, &msgs("t0 t1"), &params(1)).unwrap();
    let prompt_len = probe.input_tokens();
    // prompt_len + max_tokens == usize::MAX + 1 == 0 (mod 2^64)
    let wrapping = usize::MAX - prompt_len + 1;
    let mut s = e
        .begin_chat(None, &msgs("t0 t1"), &params(wrapping))
        .unwrap();
    assert_eq!(s.input_tokens(), prompt_len);
    e.install_session(&mut s).unwrap();
    assert_eq!(
        e.slot_reserved_total(),
        ctx,
        "和が 0 にラップしてクランプをすり抜けた (予約が context でない)"
    );
    e.release_session(&mut s);
}

/// 正常入力 (prompt + max_tokens <= context) の予約は従来どおり
/// `prompt + max_tokens` のまま (数値経路を変えない)。
#[test]
fn normal_max_tokens_reservation_is_unchanged() {
    let mut e = kv_sensitive_engine("p5079-normal-max", None).unwrap();
    let mut s = e.begin_chat(None, &msgs("t0 t1"), &params(7)).unwrap();
    let prompt_len = s.input_tokens();
    e.install_session(&mut s).unwrap();
    assert_eq!(e.slot_reserved_total(), prompt_len + 7);
    e.release_session(&mut s);
}

// ===========================================================================
// 2. 同時セッションの分離 (2 スロットを 1 ステップずつ交互に)
// ===========================================================================

#[test]
fn interleaved_sessions_are_bit_isolated() {
    let pa = "t0 t1 t2 t3 t4";
    let pb = "t15 t14 t13 t12 t11";
    let (want_a, want_b) = {
        let mut fa = kv_sensitive_engine("p5079-iso-ref-a", None).unwrap();
        let mut fb = kv_sensitive_engine("p5079-iso-ref-b", None).unwrap();
        (run_to_end(&mut fa, pa, 6), run_to_end(&mut fb, pb, 6))
    };

    let mut e = kv_sensitive_engine("p5079-iso", None).unwrap();
    assert!(e.slot_count() >= 2, "前提: 2 スロット以上");
    let mut a = e.begin_chat(None, &msgs(pa), &params(6)).unwrap();
    e.install_session(&mut a).unwrap();
    let mut b = e.begin_chat(None, &msgs(pb), &params(6)).unwrap();
    e.install_session(&mut b).unwrap();
    assert_eq!(
        e.slot_busy_count(),
        2,
        "2 セッションが別スロットを占有していない"
    );

    let mut done_a = false;
    let mut done_b = false;
    let mut guard = 0usize;
    while !(done_a && done_b) {
        if !done_a {
            done_a = e.step_chat(&mut a, &mut |_| {}).unwrap();
        }
        if !done_b {
            done_b = e.step_chat(&mut b, &mut |_| {}).unwrap();
        }
        guard += 1;
        assert!(guard < 10_000, "交互実行が終わらない");
    }
    e.release_session(&mut a);
    e.release_session(&mut b);
    let got_a = a.into_output();
    let got_b = b.into_output();
    assert_eq!(
        got_a.text, want_a.text,
        "セッション A の出力が単独実行と違う"
    );
    assert_eq!(
        got_a.output_tokens, want_a.output_tokens,
        "A のトークン数が違う"
    );
    assert_eq!(
        got_b.text, want_b.text,
        "セッション B の出力が単独実行と違う"
    );
    assert_eq!(
        got_b.output_tokens, want_b.output_tokens,
        "B のトークン数が違う"
    );
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
}

// ===========================================================================
// 3. prefix cache の境界 (0 / prompt 長 / prompt 長 + 1)
// ===========================================================================

/// 1 層 KV (kv_dim 2) のキャッシュに n 行書いてスナップショットを返す。
fn filled(n: usize) -> (KvCache, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut c = KvCache::new(1, 2, 64);
    {
        let (k, v) = c.kv_bufs(0, n);
        for i in 0..n * 2 {
            k[i] = i as f32 + 1.0;
            v[i] = -(i as f32) - 1.0;
        }
    }
    c.advance(n);
    let (k, v) = c.snapshot(n);
    (c, k, v)
}

#[test]
fn prefix_boundaries_zero_and_max_context_are_exact() {
    let bpt = 16; // 1 層 × kv_dim 2 × K/V × f32
    let mut pc = PrefixCache::new(1000, bpt);

    // 空 prompt / kv_len 0 は挿入しない。
    let (_, k, v) = filled(4);
    pc.insert_snapshot(Vec::new(), k.clone(), v.clone(), 4, None);
    assert!(pc.is_empty(), "空 prompt が入った");
    pc.insert_snapshot(vec![1, 2, 3, 4], k.clone(), v.clone(), 0, None);
    assert!(pc.is_empty(), "kv_len 0 が入った");

    // 通常挿入。
    pc.insert_snapshot(vec![1, 2, 3, 4], k, v, 4, None);
    assert_eq!(pc.len(), 1);

    let mut dst = KvCache::new(1, 2, 64);
    // n = 0 は reset 経路に任せる (復元しない)。
    assert!(!pc.restore_into(0, 0, &mut dst), "n = 0 を復元した");
    // prompt 長ちょうどは成功し、行がビット一致する。
    assert!(pc.restore_into(0, 4, &mut dst), "prompt 長の復元が失敗");
    assert_eq!(dst.len(), 4);
    let (dk, dv) = dst.kv_bufs_ref(0);
    assert_eq!(dk[..8], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(dv[..2], [-1.0, -2.0]);
    // prompt 長 + 1 は拒否 (kv_len を超える)。
    let mut dst2 = KvCache::new(1, 2, 64);
    assert!(
        !pc.restore_into(0, 5, &mut dst2),
        "prompt 長 + 1 を復元した"
    );
    assert_eq!(dst2.len(), 0, "拒否時にキャッシュが変わった");

    // 復元はコピー: 復元先を書き換えてもエントリは変わらない。
    {
        let (dk, _) = dst.kv_bufs_ref(0);
        let first = dk[0];
        assert_eq!(first, 1.0);
    }
    {
        let (dk, _) = dst.kv_bufs(0, 4);
        dk[0] = 99.0;
    }
    let mut dst3 = KvCache::new(1, 2, 64);
    assert!(pc.restore_into(0, 4, &mut dst3));
    assert_eq!(
        dst3.kv_bufs_ref(0).0[0],
        1.0,
        "エントリが復元先と共有された"
    );
}

/// 復元後にエントリを全退避しても、復元済みキャッシュの続きの計算は変わらない。
#[test]
fn evicting_entries_after_restore_does_not_change_restored_cache() {
    let (src, k, v) = filled(6);
    let mut pc = PrefixCache::new(1000, 16);
    pc.insert_snapshot(vec![1, 2, 3, 4, 5, 6], k, v, 6, None);

    let mut restored = KvCache::new(1, 2, 64);
    assert!(pc.restore_into(0, 6, &mut restored));
    // 退避 (上限 0)。
    pc.set_max_tokens(0);
    assert!(pc.is_empty(), "上限 0 で退避されていない");
    // 復元済みキャッシュは独立 (内容・長さとも維持)。
    assert_eq!(restored.len(), 6);
    let (rk, _) = restored.kv_bufs_ref(0);
    let (sk, _) = src.kv_bufs_ref(0);
    assert_eq!(rk[..12], sk[..12], "退避で復元済みキャッシュが壊れた");
}

/// 参照系の基本契約 (best_match は LCP 最大、best_full_match は完全接頭辞のみ)。
#[test]
fn best_match_contract_smoke() {
    let (_, k, v) = filled(4);
    let mut pc = PrefixCache::new(1000, 16);
    pc.insert_snapshot(vec![1, 2, 3, 4], k.clone(), v.clone(), 4, None);
    pc.insert_snapshot(vec![1, 2, 9, 9], k, v, 4, None);
    assert_eq!(pc.best_match(&[1, 2, 3, 8]), Some((0, 3)));
    assert_eq!(pc.best_full_match(&[1, 2, 3, 4, 8]), Some((0, 4)));
    assert!(pc.best_full_match(&[1, 2, 3, 8]).is_none());
    // エンジン経由でも prefix ヒットの種別が壊れないこと (None/Entry/Live のいずれか)。
    let mut e = kv_sensitive_engine("p5079-hit-kind", None).unwrap();
    let _ = run_to_end(&mut e, "t0 t1 t2", 1);
    let mut s = e.begin_chat(None, &msgs("t0 t1 t2"), &params(1)).unwrap();
    e.install_session(&mut s).unwrap();
    assert!(matches!(
        e.last_prefix_hit(),
        PrefixHit::None | PrefixHit::Live | PrefixHit::Entry
    ));
    e.release_session(&mut s);
    // 使い捨ての tokenizer 参照 (未使用警告避けではなく型の確認)。
    assert!(dummy_tokenizer().is_ok());
}
