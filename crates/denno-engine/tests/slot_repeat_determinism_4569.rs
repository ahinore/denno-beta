//! task 4569: 共有 CPU エンジンのスロット再利用 (KV + GDN) を、同じプロンプトの
//! 反復・接頭辞共有・短いプロンプトの後追い・退避/失敗ロールバックで監査する。
//!
//! CPU-only・合成モデル (層 0 = full attention の KV、層 1 = GDN の conv/ssm を
//! 持つハイブリッド) を使う。実 GGUF は開かない。プロンプトは
//! [`Engine::begin_completion`] に空白区切りの `t0 t1 ...` を渡して
//! **トークン列を厳密に制御** する (chat template を挟まないので、接頭辞関係が
//! トークン単位で自明になる)。
//!
//! 固定する契約:
//! 1. 同一プロンプトを同じエンジン/スロットへ 2 回以上送っても、出力トークンと
//!    prefill 直後の logits が初回・新規エンジンとビット一致する
//!    (`lcp == prompt_len` の経路が残留 KV/GDN 状態を読まない)。
//! 2. 直前リクエストが生成トークンを積んだ後でも、そのプロンプトを接頭辞に
//!    含む長いプロンプトは、生成サフィックスを KV と GDN の両方から切り離して
//!    (エントリ境界へ復元して) 継続し、フル prefill とビット一致する。
//! 3. 長いプロンプトの直後に、その接頭辞である短いプロンプトを同じスロットへ
//!    送っても、残留テールや GDN 状態を 1 トークンも再利用せず、フル prefill と
//!    ビット一致する。
//! 4. prefix cache の退避後・decode 途中の打ち切り後・prefill 失敗後に、
//!    スロットがクリーンな状態へ戻り、次のリクエストが参照とビット一致する。

use anyhow::Result;

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::recurrent_engine;
use denno_engine::{ChatOutput, Engine, GenParams, PrefixHit};

// ---- ヘルパ ---------------------------------------------------------------

/// greedy (temperature = 0) の生成パラメータ。
fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        stop_sequences: Vec::new(),
        seed: None,
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: None,
        no_repeat_ngram_size: None,
    }
}

/// 1 リクエストの観測値 (出力・prefill 直後の logits・再利用の種別)。
struct Run {
    out: ChatOutput,
    logits: Vec<f32>,
    hit: PrefixHit,
}

/// 生プロンプトを最後まで流し、出力と prefill 直後の logits を返す。
///
/// `begin_completion` は chat template を適用せず、渡したテキストをそのまま
/// トークン化する。空白区切りの `t0 t1 ...` は WordLevel トークナイザで
/// そのまま id 列 0,1,... になるため、接頭辞関係を厳密に作れる。
fn run(e: &mut Engine, prompt: &str, max_tokens: usize) -> Run {
    let mut s = e
        .begin_completion(prompt, &greedy(max_tokens))
        .expect("begin_completion 失敗");
    e.install_session(&mut s).expect("install_session 失敗");
    let hit = e.last_prefix_hit();
    // 最初の step は prefill。max_tokens >= 1 なので完了しない。
    assert!(
        !e.step_chat(&mut s, &mut |_| {}).expect("prefill 失敗"),
        "prefill で完了してはならない"
    );
    let logits = s.logits().to_vec();
    while !e.step_chat(&mut s, &mut |_| {}).expect("decode 失敗") {}
    e.release_session(&mut s);
    Run {
        out: s.into_output(),
        logits,
        hit,
    }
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

/// 出力トークン列・停止理由・入力長・prefill logits が完全一致すること。
fn assert_same(got: &Run, want: &Run, ctx: &str) {
    assert_eq!(got.out.text, want.out.text, "{ctx}: 出力テキストが違う");
    assert_eq!(
        got.out.output_tokens, want.out.output_tokens,
        "{ctx}: 生成トークン数が違う"
    );
    assert_eq!(
        got.out.input_tokens, want.out.input_tokens,
        "{ctx}: 入力トークン数が違う"
    );
    assert_eq!(
        got.out.stop_reason, want.out.stop_reason,
        "{ctx}: 停止理由が違う"
    );
    assert_logits_bit_eq(&got.logits, &want.logits, ctx);
}

/// 新規エンジンで同じプロンプトを 1 回流した参照。
fn reference(prompt: &str, max_tokens: usize) -> Run {
    let mut e = recurrent_engine("slot4569-ref", None).expect("参照エンジン構築失敗");
    run(&mut e, prompt, max_tokens)
}

// ===========================================================================
// 1. 同一プロンプトの反復 (lcp == prompt_len)
// ===========================================================================

#[test]
fn identical_prompt_twice_is_bit_identical() {
    let p = "t0 t1 t2 t3 t4 t5";
    let mut e = recurrent_engine("repeat", None).expect("エンジン構築失敗");

    let r1 = run(&mut e, p, 4);
    let r2 = run(&mut e, p, 4);
    let r3 = run(&mut e, p, 4);

    assert_same(&r1, &reference(p, 4), "1 回目 vs 新規エンジン");
    assert_same(&r2, &r1, "2 回目 vs 1 回目");
    assert_same(&r3, &r1, "3 回目 vs 1 回目");

    // 同一プロンプトの完全一致エントリは「最後の 1 トークンを必ず forward する」
    // 都合で Entry 復元には使わない (lcp は prompt_len - 1 に丸められる)。
    // 重要なのは、その経路が残留 KV/GDN を読まずフル prefill と一致すること。
    assert_eq!(
        r2.hit,
        PrefixHit::None,
        "同一プロンプトの再送がエントリ復元経路に入った (残留状態を読む危険)"
    );
}

// ===========================================================================
// 2. 接頭辞共有: 直前リクエストが生成サフィックスを積んだ後
// ===========================================================================

#[test]
fn prefix_share_after_generation_truncates_kv_and_gdn() {
    // p1 は p2 の厳密な接頭辞 (5 トークン)。p1 は decode で生成分を積む。
    let p1 = "t0 t1 t2 t3 t4";
    let p2 = "t0 t1 t2 t3 t4 t5 t6 t7";
    let mut e = recurrent_engine("share", None).expect("エンジン構築失敗");

    let r1 = run(&mut e, p1, 5);
    assert!(
        r1.out.output_tokens > 0,
        "前提: p1 が生成トークンを積んでいない"
    );

    let r2 = run(&mut e, p2, 5);
    // p1 のプロンプト境界 (5 トークン) まで復元して継続している。
    assert_eq!(
        r2.out.cache_read_input_tokens, 5,
        "p1 のプロンプト境界から復元していない (生成サフィックスを再利用した可能性)"
    );
    assert_eq!(
        r2.hit,
        PrefixHit::Entry,
        "接頭辞共有がエントリ復元になっていない"
    );
    assert_same(&r2, &reference(p2, 5), "p2 (接頭辞共有) vs フル prefill");

    // もう一度 p2 を送っても (今度は完全一致) 出力は不変。
    let r2b = run(&mut e, p2, 5);
    assert_same(&r2b, &r2, "p2 の 2 回目 vs 1 回目");

    // p1 へ戻っても生成サフィックスの残留が無い。
    let r1b = run(&mut e, p1, 5);
    assert_same(&r1b, &r1, "p2 の後の p1 vs 初回 p1");
}

// ===========================================================================
// 3. 短いプロンプトが長いプロンプトの後を追う
// ===========================================================================

#[test]
fn shorter_prompt_after_longer_leaves_no_residual_tail() {
    let p_long = "t0 t1 t2 t3 t4 t5 t6 t7 t8";
    let p_short = "t0 t1 t2 t3"; // p_long の厳密な接頭辞
    let mut e = recurrent_engine("shorter", None).expect("エンジン構築失敗");

    let _r_long = run(&mut e, p_long, 5);
    let r_short = run(&mut e, p_short, 5);

    // 再帰モデルは live truncate 不可。接頭辞であっても 1 トークンも再利用せず
    // reset + フル prefill する (残留テール/GDN を読まない)。
    assert_eq!(
        r_short.out.cache_read_input_tokens, 0,
        "長いプロンプトの残留 KV/GDN を短いプロンプトが再利用した"
    );
    assert_eq!(
        r_short.hit,
        PrefixHit::None,
        "短いプロンプトが残留状態の経路に入った"
    );
    assert_same(
        &r_short,
        &reference(p_short, 5),
        "短いプロンプト vs フル prefill",
    );

    // 繰り返しても不変。
    let r_short2 = run(&mut e, p_short, 5);
    assert_same(&r_short2, &r_short, "短いプロンプトの 2 回目 vs 1 回目");
}

// ===========================================================================
// 4. 退避・打ち切り・prefill 失敗のロールバック
// ===========================================================================

#[test]
fn prefix_cache_eviction_falls_back_to_clean_full_prefill() {
    let p1 = "t0 t1 t2 t3 t4";
    let p2 = "t0 t1 t2 t3 t4 t5 t6 t7";
    let mut e = recurrent_engine("evict", None).expect("エンジン構築失敗");

    let _ = run(&mut e, p1, 5);
    assert_eq!(e.prefix_cache_entries(), 1, "前提: p1 のエントリが 1 本");

    // 予算 0 で退避。エントリは消えるが live スロットには p1 + 生成分が残る。
    e.set_prefix_cache_max_tokens(0);
    assert_eq!(e.prefix_cache_entries(), 0, "退避後もエントリが残っている");

    // 再帰モデルは live の生成分を巻き戻せない → reset + フル prefill。
    let r2 = run(&mut e, p2, 5);
    assert_eq!(
        r2.out.cache_read_input_tokens, 0,
        "退避済みなのに live の残留 KV を再利用した"
    );
    assert_same(&r2, &reference(p2, 5), "退避後の p2 vs フル prefill");
}

#[test]
fn aborted_decode_then_rerun_is_clean() {
    let p = "t0 t1 t2 t3 t4 t5";
    let mut e = recurrent_engine("abort", None).expect("エンジン構築失敗");

    // prefill + decode 2 歩だけ進めて、完了せずに解放する (クライアント切断相当)。
    let mut s = e
        .begin_completion(p, &greedy(6))
        .expect("begin_completion 失敗");
    e.install_session(&mut s).expect("install_session 失敗");
    assert!(!e.step_chat(&mut s, &mut |_| {}).expect("prefill 失敗"));
    assert!(!e.step_chat(&mut s, &mut |_| {}).expect("decode 1 失敗"));
    assert!(!e.step_chat(&mut s, &mut |_| {}).expect("decode 2 失敗"));
    e.release_session(&mut s);
    assert_eq!(e.slot_busy_count(), 0, "打ち切ったスロットが busy のまま");
    assert_eq!(e.slot_reserved_total(), 0, "打ち切った予約が残っている");

    // 同一プロンプトの再実行は残留 decode 分を読まず、参照と一致する。
    let r = run(&mut e, p, 4);
    assert_same(&r, &reference(p, 4), "打ち切り後の再実行 vs フル prefill");
    assert_eq!(r.hit, PrefixHit::None, "打ち切り残骸の経路に入った");
}

/// 最初の forward だけ Err を返すモデル (prefill 失敗の再現)。
/// KV 行を書いて len を進めた**後**に失敗し、部分 KV を残す。
struct FailOnceModel {
    failed: bool,
}

impl Model for FailOnceModel {
    fn context(&self) -> usize {
        64
    }

    fn eos_ids(&self) -> &[u32] {
        &[12]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        if !self.failed {
            self.failed = true;
            anyhow::bail!("injected prefill failure (task 4569 probe)");
        }
        let mut logits = vec![0.0f32; 16];
        logits[12] = 5.0; // EOS
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 64)
    }
}

#[test]
fn failed_prefill_rolls_back_slot_and_reservation() {
    use denno_engine::testutil::dummy_tokenizer;

    let make = |failed: bool| {
        Engine::from_parts(
            Box::new(FailOnceModel { failed }),
            dummy_tokenizer().expect("tokenizer"),
            "slot4569-fail",
            None,
        )
    };

    let mut e = make(false);
    let mut s = e
        .begin_completion("t0 t1 t2 t3", &greedy(4))
        .expect("begin_completion 失敗");
    e.install_session(&mut s).expect("install_session 失敗");
    let err = e.step_chat(&mut s, &mut |_| {}).unwrap_err();
    assert!(
        format!("{err:#}").contains("injected"),
        "想定外のエラー: {err:#}"
    );

    // 失敗したリクエストの会計と KV が解放されている。
    assert_eq!(e.slot_reserved_total(), 0, "失敗した予約が残っている");
    assert_eq!(e.slot_busy_count(), 0, "失敗したスロットが busy のまま");

    // 2 本目は通り、参照 (最初から失敗しないエンジン) と一致する。
    let r = run(&mut e, "t0 t1 t2 t3", 4);
    let mut f = make(true);
    let want = run(&mut f, "t0 t1 t2 t3", 4);
    assert_same(&r, &want, "prefill 失敗後の再実行 vs 参照");
}
