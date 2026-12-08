//! task 5149: KV / prefix / SSM(GDN) 再帰状態の差分・敵対ファズ (CPU・決定的)。
//!
//! 既存スイート (2447 / 3047 / 4289 / 4484 / 4839 / 5049 / 5079 等) の上に、
//! 次を独立に固定する:
//!
//! 1. 連続リクエストの差分ファズ: 同一エンジンで多様なプロンプトを流し、各出力が
//!    毎回 fresh エンジンと完全一致する (prefix 再利用・LRU 退避・再帰状態リーク無し)。
//! 2. `PrefixCache::restore_into` の敵対スナップショット・ファズ: 形状の壊れた
//!    エントリ (kv_len / 行長 / GDN マスク / 層数) を渡しても panic せず、
//!    受理したときだけキャッシュが整合し、拒否時は無変更 (fail-closed)。
//! 3. マルチスロット + prefix の統合ファズ: 複数セッションを同時常駐させて
//!    round-robin で進めても、各出力が単独実行と完全一致する (スロット混線無し)。
//! 4. 空 / 1 トークン / コンテキスト満杯の境界で panic しない。

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::PrefixCache;
use denno_engine::testutil::{kv_sensitive_engine, recurrent_engine};
use denno_engine::{ChatMessage, ChatSession, GenParams};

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

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, m: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % m
    }
}

fn run(e: &mut denno_engine::Engine, prompt: &str, max_tokens: usize) -> (String, usize) {
    let mut s = e
        .begin_chat(None, &msgs(prompt), &params(max_tokens))
        .unwrap();
    e.install_session(&mut s).unwrap();
    let mut g = 0;
    while !e.step_chat(&mut s, &mut |_| {}).unwrap() {
        g += 1;
        assert!(g < 100_000, "生成が終わらない: {prompt}");
    }
    e.release_session(&mut s);
    let o = s.into_output();
    (o.text, o.output_tokens)
}

fn random_prompt(r: &mut Lcg) -> String {
    let n = 1 + r.next(6) as usize;
    (0..n)
        .map(|_| format!("t{}", r.next(16)))
        .collect::<Vec<_>>()
        .join(" ")
}

// ===========================================================================
// 1. 連続リクエストの差分ファズ
// ===========================================================================

#[test]
fn fuzz_sequential_prefix_reuse_matches_fresh() {
    let mut r = Lcg(0x5149_0001);
    let mut e = kv_sensitive_engine("p5149-fuzz", None).unwrap();
    e.set_prefix_cache_max_tokens(64);
    for i in 0..300 {
        let p = random_prompt(&mut r);
        let mt = 1 + r.next(5) as usize;
        let got = run(&mut e, &p, mt);
        let want = run(
            &mut kv_sensitive_engine(&format!("p5149-fuzz-ref-{i}"), None).unwrap(),
            &p,
            mt,
        );
        assert_eq!(got, want, "iter {i}: prompt={p:?} max_tokens={mt}");
    }
}

#[test]
fn fuzz_sequential_recurrent_prefix_reuse_matches_fresh() {
    let mut r = Lcg(0x5149_0002);
    let mut e = recurrent_engine("p5149-rfuzz", None).unwrap();
    e.set_prefix_cache_max_tokens(64);
    for i in 0..200 {
        let p = random_prompt(&mut r);
        let mt = 1 + r.next(4) as usize;
        let got = run(&mut e, &p, mt);
        let want = run(
            &mut recurrent_engine(&format!("p5149-rfuzz-ref-{i}"), None).unwrap(),
            &p,
            mt,
        );
        assert_eq!(got, want, "iter {i}: prompt={p:?} max_tokens={mt}");
    }
}

// ===========================================================================
// 2. restore_into の敵対スナップショット・ファズ
// ===========================================================================

fn make_cache(r: &mut Lcg, layers: usize, kv_dim: usize, mask: &[bool], max_len: usize) -> KvCache {
    let mut c = KvCache::new(layers, kv_dim, max_len);
    for (i, &g) in mask.iter().enumerate() {
        if g {
            c.attach_gdn_slot(i, 1 + r.next(3) as usize, 1 + r.next(3) as usize);
        }
    }
    let len = r.next(max_len as u64 + 1) as usize;
    if mask.iter().any(|g| !*g) && kv_dim > 0 {
        if len > 0 {
            let _ = c.kv_bufs(0, len);
        }
    }
    c.advance(len);
    c
}

#[test]
fn restore_into_fuzz_never_panics_and_is_fail_closed() {
    let mut r = Lcg(0x5149_f00d);
    for trial in 0..4000u32 {
        let layers = 1 + r.next(4) as usize;
        let kv_dim = 1 + r.next(4) as usize;
        let mask: Vec<bool> = (0..layers).map(|_| r.next(2) == 0).collect();
        let max_len = r.next(9) as usize;
        let mut dst = make_cache(&mut r, layers, kv_dim, &mask, max_len);

        // 壊れうるエントリを作る
        let plen = 1 + r.next(8) as usize;
        let kv_len = 1 + r.next(8) as usize;
        let mut k = Vec::with_capacity(layers);
        let mut v = Vec::with_capacity(layers);
        for &g in &mask {
            if g {
                if r.next(4) == 0 {
                    k.push(vec![0.0; r.next(6) as usize]);
                    v.push(vec![0.0; r.next(6) as usize]);
                } else {
                    k.push(Vec::new());
                    v.push(Vec::new());
                }
            } else {
                let n = r.next((kv_len * kv_dim + 4) as u64) as usize;
                k.push(vec![1.0; n]);
                v.push(vec![1.0; n]);
            }
        }
        let prompt: Vec<u32> = (0..plen as u32).collect();
        let gdn = if r.next(2) == 0 {
            Some(
                mask.iter()
                    .map(|&g| {
                        if g {
                            Some((
                                vec![0.0; 1 + r.next(3) as usize],
                                vec![0.0; 1 + r.next(3) as usize],
                            ))
                        } else {
                            None
                        }
                    })
                    .collect(),
            )
        } else {
            None
        };
        let mut pc = PrefixCache::new(1000, 16);
        pc.insert_snapshot(prompt.clone(), k, v, kv_len, gdn);

        for n in 0..=(plen + 2) {
            let before_len = dst.len();
            let ok = pc.restore_into(0, n, &mut dst);
            if ok {
                assert_eq!(dst.len(), n, "trial {trial}: 成功したが len が n でない");
                assert!(n <= dst.max_len());
                dst.reset();
            } else {
                assert_eq!(
                    dst.len(),
                    before_len,
                    "trial {trial} n={n}: 拒否したのにキャッシュ長が変わった"
                );
            }
        }
    }
}

// ===========================================================================
// 3. マルチスロット + prefix の統合ファズ
// ===========================================================================

fn solo(prompt: &str, mt: usize) -> (String, usize) {
    run(
        &mut kv_sensitive_engine("p5149-batch-ref", None).unwrap(),
        prompt,
        mt,
    )
}

#[test]
fn interleaved_batches_match_standalone() {
    let mut r = Lcg(0x5149_b00b);
    let vocab: Vec<String> = (0..8)
        .map(|i| format!("t{} t{}", i % 16, (i * 3) % 16))
        .collect();
    let mut e = kv_sensitive_engine("p5149-batch", None).unwrap();
    e.set_prefix_cache_max_tokens(64);

    for round in 0..40u32 {
        let n = 2 + (r.next(3) as usize);
        let mut specs: Vec<(String, usize)> = Vec::new();
        for _ in 0..n {
            let p = vocab[r.next(vocab.len() as u64) as usize].clone();
            let mt = 1 + r.next(5) as usize;
            specs.push((p, mt));
        }
        let mut sess: Vec<ChatSession> = specs
            .iter()
            .map(|(p, mt)| e.begin_chat(None, &msgs(p), &params(*mt)).unwrap())
            .collect();
        for s in sess.iter_mut() {
            e.install_session(s).unwrap();
        }
        let mut done = vec![false; sess.len()];
        let mut guard = 0;
        while done.iter().any(|d| !d) {
            for (i, s) in sess.iter_mut().enumerate() {
                if done[i] {
                    continue;
                }
                done[i] = e.step_chat(s, &mut |_| {}).unwrap();
            }
            guard += 1;
            assert!(guard < 100_000, "round {round} 終わらない");
        }
        for (i, mut s) in sess.into_iter().enumerate() {
            e.release_session(&mut s);
            let got = s.into_output();
            let (want_text, want_tok) = solo(&specs[i].0, specs[i].1);
            assert_eq!(
                got.text, want_text,
                "round {round} sess {i}: 混線 prompt={:?}",
                specs[i].0
            );
            assert_eq!(
                got.output_tokens, want_tok,
                "round {round} sess {i}: トークン数"
            );
        }
    }
}

// ===========================================================================
// 4. プロンプト境界
// ===========================================================================

#[test]
fn empty_completion_prompt_does_not_panic() {
    let mut e = kv_sensitive_engine("p5149-empty", None).unwrap();
    let mut s = e.begin_completion("", &params(2)).unwrap();
    e.install_session(&mut s).unwrap();
    let mut g = 0;
    while !e.step_chat(&mut s, &mut |_| {}).unwrap() {
        g += 1;
        assert!(g < 1000);
    }
    e.release_session(&mut s);
    let _ = s.into_output();
}

#[test]
fn one_token_prompt_runs() {
    let mut e = kv_sensitive_engine("p5149-one", None).unwrap();
    let mut s = e.begin_chat(None, &msgs("t0"), &params(2)).unwrap();
    e.install_session(&mut s).unwrap();
    let mut g = 0;
    while !e.step_chat(&mut s, &mut |_| {}).unwrap() {
        g += 1;
        assert!(g < 1000);
    }
    e.release_session(&mut s);
    let _ = s.into_output();
}

#[test]
fn prompt_filling_context_with_zero_max_tokens() {
    let mut e = kv_sensitive_engine("p5149-full", None).unwrap();
    let ctx = e.context();
    let words: Vec<String> = (0..ctx).map(|i| format!("t{}", i % 16)).collect();
    let text = words.join(" ");
    if let Ok(mut s) = e.begin_chat(None, &msgs(&text), &params(0)) {
        if e.install_session(&mut s).is_ok() {
            let mut g = 0;
            while !e.step_chat(&mut s, &mut |_| {}).unwrap() {
                g += 1;
                assert!(g < 1000);
            }
            e.release_session(&mut s);
        }
    }
}
