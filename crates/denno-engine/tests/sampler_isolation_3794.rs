//! Task 3794: per-request seed / sampler state が並行実行でも隔離されること。
//!
//! 検証する契約:
//! 1. 固定 seed のリクエストは、単独実行でも 8/32 本同時でも **同じトークン列**。
//!    seed 以外のサンプラ設定 (temperature / top_k / top_p / 反復抑止 / stop) を
//!    混ぜても、他のリクエストの設定や RNG 進行に影響されない。
//! 2. seed 無しのリクエストは前のリクエストの RNG 状態を引き継がない
//!    (同じプロンプトを続けて 2 回 seed 無しで走らせると列が変わる)。
//! 3. 反復抑止 / stop バッファ / RNG は次のリクエストへ持ち越さない
//!    (重い設定の後に同じスロットで走らせた素の設定が、新品エンジンの単独実行と一致)。
//! 4. 実行後のスロット / キュー会計が idle に戻る。
//!
//! CPU のみ・モデルファイル不要。`MixModel` は「最終トークン・絶対位置・候補 id」から
//! 決まる非自明な logits を返すので、temperature / top_k / top_p / penalty が実際に
//! サンプル結果へ効く (greedy では検証にならない)。生成 id は 0..9 に限定し、
//! トークナイザは ByteLevel の "t0".."t9" へ写すので、本文からトークン列を一意に
//! 復元できる。
//!
//! API スタイル: ここでは engine の 2 つの入口 (chat = begin_chat /
//! completions = begin_completion) × streaming / non-streaming を「API スタイル」と
//! して扱う。per-request seed を持つのは OpenAI 系の 2 経路だけで、Anthropic /
//! Ollama のリクエストには seed フィールドが無い (両経路も同じ ChatSession /
//! Sampler / Scheduler を通るため、ここの隔離契約がそのまま効く)。

use std::sync::{Arc, Mutex};

use anyhow::Result;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::tool_tokenizer;
use denno_engine::{ChatMessage, ChatSession, Engine, GenParams};
use denno_server::Scheduler;

/// サンプル対象のトークン数 (id 0..=9)。これ以外は -inf で候補外。
const CHOICES: usize = 10;
/// 生成長。EOS は無いので必ずこの数だけ出る。
const STEPS: usize = 12;

// ---------------------------------------------------------------------------
// 決定論的だが非自明な logits を返すモデル
// ---------------------------------------------------------------------------

struct MixModel {
    vocab: usize,
    ctx: usize,
}

/// 最終トークン・絶対位置・候補 id から [-2, 2) の値を作る (LCG ではなく
/// splitmix 風の固定ハッシュ。呼び出し順に依存しない = バッチでも単独でも同じ)。
fn mix(last: u32, end_pos: usize, id: usize) -> f32 {
    let mut x = (last as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (end_pos as u64)
            .wrapping_add(1)
            .wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (id as u64)
            .wrapping_add(1)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    let unit = ((x >> 40) & 0x00FF_FFFF) as f32 / 16_777_216.0; // [0, 1)
    (unit - 0.5) * 4.0
}

impl Model for MixModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        // EOS 無し: max_tokens まで必ず生成する (途中終了で比較長が揺れない)。
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        let start = cache.len();
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        // 絶対位置は「最後に forward したトークンの位置」。prefill が prefix cache で
        // 分割されても単独実行と一致する。
        let end_pos = start + tokens.len().saturating_sub(1);
        let last = tokens.last().copied().unwrap_or(0);
        let mut logits = vec![f32::NEG_INFINITY; self.vocab];
        for (i, slot) in logits.iter_mut().take(CHOICES).enumerate() {
            *slot = mix(last, end_pos, i);
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        // bpt = 8*2*4 = 64 B/token。max_len 4096 でスロット数は既定上限 32。
        KvCache::new(1, 8, 4096)
    }
}

fn new_engine() -> Engine {
    Engine::from_parts(
        Box::new(MixModel {
            vocab: 4096,
            ctx: 4096,
        }),
        tool_tokenizer().expect("test tokenizer"),
        "isolation-3794",
        None,
    )
}

// ---------------------------------------------------------------------------
// リクエスト定義
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Chat,
    Completion,
}

impl Style {
    fn name(self) -> &'static str {
        match self {
            Style::Chat => "chat",
            Style::Completion => "completions",
        }
    }
}

#[derive(Clone)]
struct Req {
    id: usize,
    style: Style,
    stream: bool,
    prompt: String,
    params: GenParams,
    /// 比較対象にできるか (seed 固定)。seed 無しは毎回 RNG が変わるので比較しない。
    seeded: bool,
}

fn prompt_for(id: usize) -> String {
    // 32 本すべてで内容が異なる (id の十の位が 0..3 で必ず変わる)。
    format!(
        "t{} t{} t{} t{}",
        id % 10,
        id / 10,
        (id * 7 + 3) % 10,
        (id * 3 + 5) % 10
    )
}

fn params_for(id: usize) -> GenParams {
    // seed 無しは 7 本に 1 本 (隔離の邪魔にならないことも同時に見る)。
    // id と id+16 は同じ seed を共有する: 共有 RNG があれば互いの進行で
    // 単独実行からずれるので、seed の一致だけでは結合しないことも見る。
    let seed = if id % 7 == 0 {
        None
    } else {
        Some(3794_0000 + ((id % 16) as u64) * 7919)
    };
    let (top_k, top_p) = match id % 3 {
        0 => (None, None),
        1 => (Some(5), None),
        _ => (None, Some(0.9)),
    };
    GenParams {
        max_tokens: STEPS,
        temperature: Some([0.7, 1.0, 1.3][id % 3]),
        top_p,
        top_k,
        // 出現しない停止語: stop バッファの状態だけを動かす。
        stop_sequences: if id % 9 == 0 {
            vec!["zzz".to_string()]
        } else {
            Vec::new()
        },
        seed,
        repetition_penalty: if id % 4 == 0 { Some(1.2) } else { None },
        frequency_penalty: if id % 5 == 0 { Some(0.3) } else { None },
        presence_penalty: if id % 6 == 0 { Some(0.2) } else { None },
        no_repeat_ngram_size: if id % 8 == 0 { Some(2) } else { None },
    }
}

fn sampler_mode(id: usize) -> &'static str {
    match id % 3 {
        0 => "plain",
        1 => "top_k",
        _ => "top_p",
    }
}

fn req_for(id: usize) -> Req {
    Req {
        id,
        style: if id % 2 == 0 {
            Style::Chat
        } else {
            Style::Completion
        },
        stream: (id / 2) % 2 == 1,
        prompt: prompt_for(id),
        params: params_for(id),
        seeded: id % 7 != 0,
    }
}

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn begin(engine: &Engine, req: &Req) -> ChatSession {
    match req.style {
        Style::Chat => engine
            .begin_chat(None, &msgs(&req.prompt), &req.params)
            .expect("begin_chat"),
        Style::Completion => engine
            .begin_completion(&req.prompt, &req.params)
            .expect("begin_completion"),
    }
}

// ---------------------------------------------------------------------------
// 実行と観測
// ---------------------------------------------------------------------------

struct Obs {
    tokens: Vec<u32>,
    text: String,
    streamed: String,
    output_tokens: usize,
}

/// 本文 ("t0t7...") をトークン id 列へ戻す。id 0..9 だけを出させているので一意。
fn parse_tokens(text: &str) -> Vec<u32> {
    let bytes = text.as_bytes();
    assert_eq!(bytes.len() % 2, 0, "本文が 2 文字/token でない: {text:?}");
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i < bytes.len() {
        assert_eq!(bytes[i], b't', "token 接頭辞が t でない: {text:?}");
        let d = bytes[i + 1];
        assert!(d.is_ascii_digit(), "token が t0..t9 でない: {text:?}");
        out.push((d - b'0') as u32);
        i += 2;
    }
    out
}

fn finish(sess: ChatSession, streamed: String) -> Obs {
    let out = sess.into_output();
    let tokens = parse_tokens(&out.text);
    assert_eq!(
        tokens.len(),
        out.output_tokens,
        "本文と output_tokens が食い違う: {:?}",
        out.text
    );
    Obs {
        tokens,
        text: out.text,
        streamed,
        output_tokens: out.output_tokens,
    }
}

/// 単独実行 (1 リクエストだけを install して decode する)。
fn run_on(engine: &mut Engine, req: &Req) -> Obs {
    let mut sess = begin(engine, req);
    engine.install_session(&mut sess).expect("install");
    assert_eq!(engine.slot_busy_count(), 1, "単独実行の busy slot 数");
    let mut streamed = String::new();
    while !engine
        .step_chat(&mut sess, &mut |d: &str| streamed.push_str(d))
        .expect("step_chat")
    {}
    engine.release_session(&mut sess);
    assert_eq!(
        engine.slot_busy_count(),
        0,
        "単独実行後に slot が idle でない"
    );
    finish(sess, streamed)
}

fn run_solo(req: &Req) -> Obs {
    let mut engine = new_engine();
    run_on(&mut engine, req)
}

/// n 本を同時に install し、prefill は 1 本ずつ・decode は全員まとめて進める
/// (scheduler と同じ手順)。戻り値は `reqs` と同じ順。
fn run_batch(reqs: &[Req]) -> Vec<Obs> {
    let mut engine = new_engine();
    assert!(
        engine.slot_count() >= reqs.len(),
        "スロット不足: {} < {}",
        engine.slot_count(),
        reqs.len()
    );
    let mut sessions: Vec<ChatSession> = reqs.iter().map(|r| begin(&engine, r)).collect();
    for sess in sessions.iter_mut() {
        engine.install_session(sess).expect("install");
    }
    assert_eq!(
        engine.slot_busy_count(),
        reqs.len(),
        "同時 install の busy 数"
    );

    let mut streamed: Vec<String> = vec![String::new(); reqs.len()];
    for (i, sess) in sessions.iter_mut().enumerate() {
        let sink = &mut streamed[i];
        engine
            .step_chat(sess, &mut |d: &str| sink.push_str(d))
            .expect("prefill");
    }

    let mut done = vec![false; reqs.len()];
    let mut rounds = 0usize;
    while done.iter().any(|d| !d) {
        rounds += 1;
        assert!(rounds < 1000, "decode が終わらない");
        let alive: Vec<usize> = (0..reqs.len()).filter(|&i| !done[i]).collect();
        let mut batch: Vec<&mut ChatSession> = Vec::new();
        for (i, sess) in sessions.iter_mut().enumerate() {
            if !done[i] {
                batch.push(sess);
            }
        }
        // 並びは `alive` と同じ (done でないものを昇順に拾う)。
        let mut cbs: Vec<Box<dyn FnMut(&str) + '_>> = streamed
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| !done[*i])
            .map(|(_, sink)| Box::new(move |d: &str| sink.push_str(d)) as Box<dyn FnMut(&str)>)
            .collect();
        let res = engine
            .step_chat_batch(&mut batch, &mut cbs)
            .expect("step_chat_batch");
        for (k, &i) in alive.iter().enumerate() {
            if res[k] {
                done[i] = true;
            }
        }
    }

    for sess in sessions.iter_mut() {
        engine.release_session(sess);
    }
    assert_eq!(
        engine.slot_busy_count(),
        0,
        "バッチ後に slot が idle でない"
    );
    assert_eq!(
        engine.slot_reserved_total(),
        0,
        "バッチ後に予約が残っている"
    );

    let mut out = Vec::with_capacity(sessions.len());
    for (i, sess) in sessions.into_iter().enumerate() {
        let st = std::mem::take(&mut streamed[i]);
        out.push(finish(sess, st));
    }
    out
}

/// 決定的なシャッフル (テスト内 LCG)。実行順を固定しつつ並びは散らす。
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    let mut x = seed | 1;
    for i in (1..n).rev() {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((x >> 33) as usize) % (i + 1);
        v.swap(i, j);
    }
    v
}

// ---------------------------------------------------------------------------
// 1. 単独実行 vs 8/32 本同時
// ---------------------------------------------------------------------------

#[test]
fn seeded_requests_match_their_solo_run_at_width_8_and_32() {
    let reqs: Vec<Req> = (0..32).map(req_for).collect();

    // 単独実行はシャッフル順で 1 本ずつ (エンジンは毎回新品)。
    let mut solo: Vec<Option<Obs>> = (0..32).map(|_| None).collect();
    for id in shuffled(32, 0x3794_0001) {
        solo[id] = Some(run_solo(&reqs[id]));
    }

    for width in [8usize, 32] {
        let order = shuffled(width, 0x3794_0002 + width as u64);
        let batch_reqs: Vec<Req> = order.iter().map(|&i| reqs[i].clone()).collect();
        let got = run_batch(&batch_reqs);

        let mut compared = std::collections::BTreeMap::<&str, usize>::new();
        for (slot, req) in batch_reqs.iter().enumerate() {
            let obs = &got[slot];
            // streaming 経路でも delta の連結は最終本文と一致する。
            assert_eq!(
                obs.streamed,
                obs.text,
                "[{} {}] stream delta と本文が違う",
                req.style.name(),
                req.id
            );
            assert_eq!(obs.output_tokens, STEPS, "生成長が違う (id={})", req.id);
            if !req.seeded {
                continue;
            }
            let want = solo[req.id].as_ref().expect("solo").tokens.clone();
            assert_eq!(
                obs.tokens,
                want,
                "width={width} [{} {} stream={}] で単独実行とトークン列が違う (seed={:?})",
                req.style.name(),
                req.id,
                req.stream,
                req.params.seed
            );
            *compared.entry(sampler_mode(req.id)).or_default() += 1;
        }
        // 3 つのサンプラ経路 (plain / top_k / top_p) がこの width で実際に比較された。
        if width == 32 {
            for mode in ["plain", "top_k", "top_p"] {
                assert!(
                    compared.get(mode).copied().unwrap_or(0) > 0,
                    "width={width} で {mode} 経路の比較が無い"
                );
            }
        }
    }
}

/// 同じ width を 2 回 (別エンジン) 走らせても同じ列 = バッチ自体が決定論的。
#[test]
fn batch_runs_are_reproducible() {
    let reqs: Vec<Req> = (0..8).map(req_for).collect();
    let a = run_batch(&reqs);
    let b = run_batch(&reqs);
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        if !reqs[i].seeded {
            continue;
        }
        assert_eq!(x.tokens, y.tokens, "id={i} でバッチ再現性が無い");
    }
}

// ---------------------------------------------------------------------------
// 2. seed 無しは前の RNG 状態を引き継がない
// ---------------------------------------------------------------------------

#[test]
fn unseeded_request_does_not_reuse_previous_rng_state() {
    for style in [Style::Chat, Style::Completion] {
        let mut engine = new_engine();
        let prompt = "t1 t4 t2 t8".to_string();

        let mut seeded = req_for(3);
        seeded.style = style;
        seeded.prompt = prompt.clone();
        seeded.params.seed = Some(424_242);
        seeded.params.repetition_penalty = None;
        seeded.params.frequency_penalty = None;
        seeded.params.presence_penalty = None;
        seeded.params.no_repeat_ngram_size = None;
        let first = run_on(&mut engine, &seeded);

        let mut unseeded = seeded.clone();
        unseeded.params.seed = None;
        unseeded.seeded = false;
        let a = run_on(&mut engine, &unseeded);
        let b = run_on(&mut engine, &unseeded);

        assert_ne!(
            a.tokens,
            first.tokens,
            "[{}] seed 無しが直前の seed 固定リクエストの列を再利用した",
            style.name()
        );
        assert_ne!(
            a.tokens,
            b.tokens,
            "[{}] seed 無しの 2 回が同じ列 = RNG 状態が持ち越されている",
            style.name()
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 反復抑止 / stop バッファは次のリクエストへ漏れない
// ---------------------------------------------------------------------------

#[test]
fn heavy_sampler_state_does_not_leak_into_next_request_in_same_slot() {
    for style in [Style::Chat, Style::Completion] {
        let mut engine = new_engine();
        let prompt = "t2 t5 t9 t1".to_string();

        let mut heavy = req_for(4);
        heavy.style = style;
        heavy.prompt = prompt.clone();
        heavy.params.seed = Some(9_999);
        heavy.params.temperature = Some(0.8);
        heavy.params.top_k = Some(4);
        heavy.params.top_p = None;
        heavy.params.repetition_penalty = Some(1.5);
        heavy.params.frequency_penalty = Some(0.5);
        heavy.params.presence_penalty = Some(0.5);
        heavy.params.no_repeat_ngram_size = Some(2);
        heavy.params.stop_sequences = vec!["zzz".to_string()];
        let _ = run_on(&mut engine, &heavy);

        // 同じプロンプト・同じ seed でも、素の設定なら新品エンジンの単独実行と一致する
        // (反復履歴 / stop バッファ / RNG がスロットに残っていれば食い違う)。
        let mut plain = heavy.clone();
        plain.params.repetition_penalty = None;
        plain.params.frequency_penalty = None;
        plain.params.presence_penalty = None;
        plain.params.no_repeat_ngram_size = None;
        plain.params.stop_sequences.clear();
        plain.params.top_k = None;
        let after = run_on(&mut engine, &plain);

        let mut fresh = new_engine();
        let reference = run_on(&mut fresh, &plain);
        assert_eq!(
            after.tokens,
            reference.tokens,
            "[{}] 前リクエストのサンプラ状態が同じスロットの次リクエストへ漏れた",
            style.name()
        );
    }
}

// ---------------------------------------------------------------------------
// 4. scheduler のキュー / スロット会計が idle に戻る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn scheduler_queue_and_slot_counters_return_to_idle() {
    let engine = Arc::new(Mutex::new(new_engine()));
    let scheduler = Scheduler::spawn(engine.clone(), 64);

    let mut rxs = Vec::new();
    for id in 0..8 {
        let req = req_for(id);
        let rx = scheduler
            .submit_chat(None, msgs(&req.prompt), req.params, None, None, None)
            .expect("submit");
        rxs.push(rx);
    }
    // 受付直後は「キュー + 実行中」が投入数を超えない。
    assert!(
        scheduler.pending() + scheduler.in_flight() <= 8,
        "queued({}) + in_flight({}) > 8",
        scheduler.pending(),
        scheduler.in_flight()
    );

    for rx in rxs {
        let out = rx.await.expect("scheduler dropped").expect("generation");
        assert_eq!(out.output_tokens, STEPS);
    }

    assert_eq!(scheduler.pending(), 0, "キューが idle に戻っていない");
    assert_eq!(scheduler.in_flight(), 0, "in_flight が idle に戻っていない");
    assert_eq!(scheduler.stats().completed, 8, "完了数が合わない");
    let g = engine.lock().unwrap();
    assert_eq!(g.slot_busy_count(), 0, "slot が idle に戻っていない");
    assert_eq!(g.slot_reserved_total(), 0, "slot 予約が残っている");
}
