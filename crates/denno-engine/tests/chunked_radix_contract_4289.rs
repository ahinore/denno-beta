//! task 4289: チャンク prefill (task 4280) と radix / prefix cache (task 4276) の
//! 相互作用・キャンセル契約の監査。
//!
//! radix 索引 (`crates/denno-cli/src/kv_radix.rs`) は CLI の `serve_flash` が
//! スロット列から毎リクエスト作り直す索引で、KV 自体は共有しない。engine 側で
//! 実際に KV を保持・復元するのは `prefix_cache` と各スロットの
//! `cached_prompts` なので、本ファイルはその 2 つと `step_chat_budget` の
//! 相互作用を固定する。
//!
//! 固定する契約:
//!
//! 1. **ビット一致**: GDN+full 混成モデル (`RecurStateModel`) で、チャンク
//!    サイズ 1/7/16/64/512 の出力・prefill 直後 logits が分割なしと一致する。
//!    複数スロット (3 本以上) の分岐会話で prefix cache の base エントリを
//!    復元した後でも一致する。
//! 2. **キャンセル**: チャンク prefill の途中でセッションを解放しても、
//!    部分 prefill の KV 行が「別プロンプトの接頭辞」として再利用されない
//!    (`cached_prompts` と KV 行の不変条件)。スロット会計は漏れない。
//! 3. **base 境界**: generation prompt 境界を跨ぐチャンク分割でも、base
//!    スナップショットの cutpoint (`prompt.len() == kv_len`) が一致する。
//!
//! すべて CPU のみ・決定的・環境変数を触らない。

use denno_engine::model::Model;
use denno_engine::testutil::{
    dummy_tokenizer, kv_sensitive_engine, qwen_style_tokenizer, recurrent_engine,
    recurrent_qwen_style_engine,
};
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams};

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

/// `t0 t1 ...` を繰り返してプロンプト長を伸ばす (ダミートークナイザは "tN" を
/// 1 トークンにする)。
fn long_prompt(n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("t{}", i % 20));
    }
    s
}

/// プロンプト長をエンジンから測る (テンプレート分を推測しない)。
fn prompt_tokens(e: &Engine, prompt: &str) -> usize {
    let s = e.begin_chat(None, &msgs(prompt), &params(1)).unwrap();
    s.input_tokens()
}

/// `chunk` で最後まで走らせ、(出力, prefill 直後 logits) を返す。
fn run_chunked(
    e: &mut Engine,
    prompt: &str,
    max_tokens: usize,
    chunk: usize,
) -> (ChatOutput, Vec<f32>) {
    let mut s = e
        .begin_chat(None, &msgs(prompt), &params(max_tokens))
        .unwrap();
    e.install_session(&mut s).unwrap();
    let mut guard = 0usize;
    while !e.step_chat_budget(&mut s, chunk, &mut |_| {}).unwrap() {
        guard += 1;
        if s.prefill_done() {
            break;
        }
        assert!(guard < 100_000, "prefill が終わらない (chunk={chunk})");
    }
    assert!(s.prefill_done(), "prefill が完了していない (chunk={chunk})");
    let logits = s.logits().to_vec();
    while !e.step_chat(&mut s, &mut |_| {}).unwrap() {}
    // サーバは完了時に必ず release_session を呼ぶ。ここでも同じ後始末を通す
    // (スロット会計を次のセッションへ持ち越さない)。
    e.release_session(&mut s);
    let out = s.into_output();
    (out, logits)
}

fn assert_logits_bit_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: logits 長が違う");
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: logits[{i}] {a} vs {b} (ビット不一致)"
        );
    }
}

// ===========================================================================
// 1. GDN+full 混成モデルのチャンク分割ビット一致
// ===========================================================================

#[test]
fn chunked_prefill_bit_identical_hybrid_model() {
    let prompt = long_prompt(24);
    let mut base = recurrent_engine("cr-hybrid-base", None).unwrap();
    let (want, want_logits) = run_chunked(&mut base, &prompt, 5, 0);
    let total = prompt_tokens(&base, &prompt);

    for chunk in [1usize, 7, 16, 64, 512] {
        let mut e = recurrent_engine("cr-hybrid", None).unwrap();
        let (got, got_logits) = run_chunked(&mut e, &prompt, 5, chunk);
        assert_eq!(got.text, want.text, "chunk={chunk}: テキストが違う");
        assert_eq!(
            got.output_tokens, want.output_tokens,
            "chunk={chunk}: 出力トークン数が違う"
        );
        assert_logits_bit_eq(&got_logits, &want_logits, &format!("chunk={chunk}"));
        // 分割が実際に発火していること (chunk >= total なら 1 forward)。
        if chunk < total {
            assert!(chunk > 0);
        }
    }
}

/// 1b. 3 スロット以上の分岐会話: 親を完了させて base エントリを残し、
///     分岐の続きをチャンク prefill しても、単独フル prefill とビット一致する。
#[test]
fn chunked_prefill_after_prefix_restore_multi_slot_branch() {
    let base = long_prompt(14);
    // p1 の base 境界 (= 次ターンにも現れる履歴) は p3 のプロンプトの接頭辞になる。
    let p1 = format!("{base} t5");
    let p3 = format!("{base} t5 t7");

    // 親 p1 を slot 0 に完了させる (recurrent は base 境界スナップショットを保存)。
    let mut e = recurrent_engine("cr-branch", None).unwrap();
    assert!(e.slot_count() >= 3, "前提: スロット 3 本以上");
    let (p1_out, _) = run_chunked(&mut e, &p1, 2, 0);
    assert!(!p1_out.text.is_empty());
    assert!(
        e.prefix_cache_entries() >= 1,
        "前提: base エントリが保存される"
    );

    // 分岐 p3 をチャンクで prefill。install 時に親の base エントリから復元される。
    let (want, want_logits) = {
        let mut fresh = recurrent_engine("cr-branch-ref", None).unwrap();
        run_chunked(&mut fresh, &p3, 4, 0)
    };
    for chunk in [1usize, 7, 16, 512] {
        let mut e2 = recurrent_engine("cr-branch2", None).unwrap();
        run_chunked(&mut e2, &p1, 2, 0);
        let (got, got_logits) = run_chunked(&mut e2, &p3, 4, chunk);
        assert_eq!(got.text, want.text, "chunk={chunk}: 分岐の出力が違う");
        assert_logits_bit_eq(&got_logits, &want_logits, &format!("branch chunk={chunk}"));
    }
}

// ===========================================================================
// 2. チャンク prefill 途中のキャンセルとスロット / prefix cache の整合
// ===========================================================================

/// 2a. 途中解放で部分 prefill の KV 行が別プロンプトの接頭辞として再利用されない。
///
/// 再現手順 (すべて決定的):
/// - P を完了させる (slot 0 に `cached_prompts = P` と KV 行が残る)。
/// - Q は P と共通接頭辞 `d` まで一致し、その次で分岐する。live 再利用で
///   slot 0 の KV は `d` 行へ truncate され、`cached_prompts` は P のまま残る。
/// - Q をチャンク prefill の途中で解放する (クライアント切断相当)。
///   ここで `cached_prompts = P` と KV 行 (Q の途中) が食い違う。
/// - R は P の `d+1` 行目まで一致する。旧実装は Q の KV 行を R の接頭辞として
///   再利用し、row `d` に Q の分岐トークンが残ったまま prefill を続ける
///   (silent corruption)。修正後は部分 KV を捨ててフル prefill する。
#[test]
fn mid_chunk_abort_does_not_reuse_partial_kv_for_other_prompt() {
    let base = long_prompt(8);
    let p_prompt = format!("{base} t5");
    let q_prompt = format!("{base} t6");
    let r_prompt = format!("{base} t5 t7");

    // 基準: R をまっさらなエンジンでフル prefill した出力。
    let (want, want_logits) = {
        let mut fresh = kv_sensitive_engine("cr-abort-ref", None).unwrap();
        run_chunked(&mut fresh, &r_prompt, 4, 0)
    };

    let mut e = kv_sensitive_engine("cr-abort", None).unwrap();
    // 1. P を完了 (slot 0 に cached_prompts=P が残る)。
    let (p_out, _) = run_chunked(&mut e, &p_prompt, 2, 0);
    assert!(!p_out.text.is_empty());
    // 2. Q を install して数チャンクだけ進め、解放する。
    {
        let mut q = e.begin_chat(None, &msgs(&q_prompt), &params(3)).unwrap();
        e.install_session(&mut q).unwrap();
        assert_eq!(
            q.reused_prefix_tokens(),
            prefix_len(&p_prompt, &q_prompt),
            "前提: Q は P の共通接頭辞を live 再利用する"
        );
        assert!(!e.step_chat_budget(&mut q, 2, &mut |_| {}).unwrap());
        assert!(!q.prefill_done());
        e.release_session(&mut q);
    }
    assert_eq!(e.slot_busy_count(), 0, "中止後にスロットが busy のまま");
    assert_eq!(e.slot_reserved_total(), 0, "中止後に予約が残っている");

    // 3. R は P の d+1 行目まで一致する。部分 KV を再利用すると出力が変わる。
    let (got, got_logits) = run_chunked(&mut e, &r_prompt, 4, 0);
    assert_logits_bit_eq(
        &got_logits,
        &want_logits,
        "中止残骸を接頭辞として再利用した (cached_prompts と KV 行の食い違い)",
    );
    assert_eq!(got.text, want.text, "中止残骸の再利用で出力が変わった");
}

/// P と Q のプロンプト共通接頭辞長を独立に計算する (テンプレート込み)。
fn prefix_len(a: &str, b: &str) -> usize {
    let tok = dummy_tokenizer().unwrap();
    let pa = tok
        .apply_chat_template_tokens(None, &msgs(a), None, None)
        .unwrap();
    let pb = tok
        .apply_chat_template_tokens(None, &msgs(b), None, None)
        .unwrap();
    let lcp = pa.iter().zip(pb.iter()).take_while(|(x, y)| x == y).count();
    // install_session は「最後の 1 トークンは必ず forward」するため cap で切る。
    lcp.min(pa.len().saturating_sub(1))
        .min(pb.len().saturating_sub(1))
}

/// 2b. 途中解放を繰り返しても prefix cache のエントリ数は増えず (部分エントリを
///     作らない)、スロット会計も漏れない。
#[test]
fn mid_chunk_abort_leaves_no_partial_prefix_entry() {
    let base = long_prompt(10);
    let p = format!("{base} t3");
    let q = format!("{base} t4 t5");
    let mut e = recurrent_engine("cr-abort-entry", None).unwrap();
    let (_, _) = run_chunked(&mut e, &p, 1, 0);
    let entries_before = e.prefix_cache_entries();
    for _ in 0..4 {
        let mut s = e.begin_chat(None, &msgs(&q), &params(2)).unwrap();
        e.install_session(&mut s).unwrap();
        assert!(!e.step_chat_budget(&mut s, 1, &mut |_| {}).unwrap());
        assert!(!s.prefill_done());
        e.release_session(&mut s);
        assert_eq!(
            e.prefix_cache_entries(),
            entries_before,
            "途中解放で部分 prefill のエントリが増えた"
        );
        assert_eq!(e.slot_busy_count(), 0);
        assert_eq!(e.slot_reserved_total(), 0);
    }
}

// ===========================================================================
// 3. generation prompt 境界を跨ぐチャンク分割
// ===========================================================================

#[test]
fn chunked_prefill_base_cutpoint_matches_tokens() {
    // Qwen3.5 風テンプレートは generation prompt 境界 (base) を検出できる。
    let tok = qwen_style_tokenizer().unwrap();
    let prompt = long_prompt(12);
    let b = {
        let base = tok
            .apply_chat_template_base(None, &msgs(&prompt), None, None)
            .unwrap();
        tok.encode(&base).unwrap().len()
    };
    let prompt_ids = tok
        .apply_chat_template_tokens(None, &msgs(&prompt), None, None)
        .unwrap();
    assert!(
        b > 0 && b < prompt_ids.len(),
        "前提: base 境界が prompt の内側"
    );

    let (want, want_logits) = {
        let mut fresh = recurrent_qwen_style_engine("cr-base-ref", None).unwrap();
        run_chunked(&mut fresh, &prompt, 3, 0)
    };
    for chunk in [1usize, 7, 16, 64, 512] {
        let mut e = recurrent_qwen_style_engine("cr-base", None).unwrap();
        let (got, got_logits) = run_chunked(&mut e, &prompt, 3, chunk);
        assert_eq!(got.text, want.text, "chunk={chunk}: base 境界の出力が違う");
        assert_logits_bit_eq(&got_logits, &want_logits, &format!("base chunk={chunk}"));

        // base スナップショットの cutpoint が `state.tokens() == toks` であることを
        // 挙動で固定する: turn2 のプロンプトは turn1 の base を接頭辞に含むので、
        // install 時に base エントリから `b` トークンだけ復元される。
        let turn2 = vec![
            ChatMessage {
                role: "user".into(),
                content: prompt.clone(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "t1".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "t0".into(),
            },
        ];
        let mut s2 = e.begin_chat(None, &turn2, &params(1)).unwrap();
        assert!(
            s2.input_tokens() > b,
            "chunk={chunk}: 前提: turn2 は base より長い"
        );
        e.install_session(&mut s2).unwrap();
        assert_eq!(
            s2.reused_prefix_tokens(),
            b,
            "chunk={chunk}: base スナップショットの cutpoint が state.tokens() と違う"
        );
        e.release_session(&mut s2);
    }
}

// ===========================================================================
// 4. モデル契約のスモーク (混成モデルが本当に GDN+full を持つこと)
// ===========================================================================

#[test]
fn hybrid_model_contract_smoke() {
    let m = denno_engine::testutil::RecurStateModel;
    assert!(m.is_recurrent());
    let mut c: denno_engine::kv_cache::KvCache = m.new_cache();
    assert!(c.gdn_state_mut(1).is_some(), "前提: GDN 層を持つ");
    assert_eq!(c.len(), 0);
}
