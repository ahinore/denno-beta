//! task 4294: sampling / logit-processor / stop-sequence / seed 決定論の
//! 端ケース契約監査 (CPU-only)。
//!
//! 対象は `src/sampler.rs` の公開 API と、`Engine` の stop 文字列処理。
//! denno のサンプラに実装されているのは greedy / temperature / top-k / top-p
//! (+ repetition / frequency / presence / no_repeat_ngram) で、`min_p` は
//! 唯一 `src/spec_ngram.rs::offer_draft` の draft 受理判定にだけ存在する。
//! `typical` と `logit_bias` は engine 側にコード経路が無い (GenParams にも
//! フィールドが無い) ため、ここでは「無いこと」を前提に他経路との合成だけを
//! 固定する。`logit_bias` の受理・無視は server 側の監査テストで扱う。
//!
//! 固定する契約 (すべて決定的・外部モデルファイル不要):
//! 1. NaN / ±Inf / 全同値 / 全 -Inf の logits で panic せず、同一入力 2 回で
//!    同一の添字を返し、添字は常に語彙内。
//! 2. temperature = 0.0 / 1e-9 / 100.0、top_k = 0 / 1 / vocab / usize::MAX、
//!    top_p = 0.0 / 1e-6 / 1.0 / 1.5 の端で panic せず決定論的。
//! 3. min_p = 0.0 / 1.0 の境界 (p < min_p で落とす・p == min_p は通す)。
//! 4. repetition_penalty = 0.0 / 1.0 / 10.0 の符号規則と非有限係数の防御。
//! 5. 同一 seed + 同一設定 + 同一入力は、サンプラ単体でも Engine でも完全再現。
//! 6. マルチバイト stop 文字列がトークン境界 (= バイト境界) をまたいでも
//!    停止語を取りこぼさず、未完成 UTF-8 を本文へ漏らさない。

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_repetition_penalty, context_counts, AntiRepetition,
    FreqPresencePenalty, Sampler,
};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};
use denno_engine::testutil::{dummy_engine, ScriptModel};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, Engine, GenParams, StopReason};

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn sampler(
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
) -> Sampler {
    Sampler::new(temp, top_k, top_p, seed)
}

fn draws(s: &mut Sampler, logits: &[f32], n: usize) -> Vec<usize> {
    (0..n).map(|_| s.sample(logits)).collect()
}

/// 素直な比較鎖の argmax (同点は先頭・NaN は無視)。
fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

fn assert_in_range(seq: &[usize], vocab: usize) {
    for &t in seq {
        assert!(t < vocab, "語彙外の添字 {t} (vocab {vocab})");
    }
}

fn bits_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 決定的な logits 生成器 (線形合同法)。
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 6.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

// ---------------------------------------------------------------------------
// 1. 非有限 logits: panic しない・決定論的・語彙内
// ---------------------------------------------------------------------------

#[test]
fn nonfinite_logits_are_panic_free_and_deterministic() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all_nan", vec![f32::NAN; 6]),
        (
            "nan_and_inf",
            vec![f32::NAN, 1.0, f32::NEG_INFINITY, f32::INFINITY, 0.0],
        ),
        ("single_pos_inf", vec![0.0, f32::INFINITY, 2.0, -1.0]),
        ("all_neg_inf", vec![f32::NEG_INFINITY; 8]),
        ("all_equal", vec![1.5; 8]),
        (
            "mixed_extremes",
            vec![f32::NEG_INFINITY, f32::NAN, f32::INFINITY, 0.0, -0.0],
        ),
    ];
    let configs: [(Option<f32>, Option<usize>, Option<f32>); 5] = [
        (Some(0.0), None, None),
        (Some(1.0), None, None),
        (Some(0.7), Some(3), None),
        (Some(0.9), None, Some(0.9)),
        (Some(0.8), Some(4), Some(0.95)),
    ];
    for (name, logits) in &cases {
        for (t, k, p) in configs {
            for seed in [Some(1u64), Some(7)] {
                let mut a = sampler(t, k, p, seed);
                let mut b = sampler(t, k, p, seed);
                let sa = draws(&mut a, logits, 24);
                let sb = draws(&mut b, logits, 24);
                assert_eq!(
                    sa, sb,
                    "非決定的: {name} t={t:?} k={k:?} p={p:?} seed={seed:?}"
                );
                assert_in_range(&sa, logits.len());
            }
        }
    }
    // 単一 +Inf は支配的: greedy / temperature / top-k / top-p のどれでも
    // +Inf の添字が選ばれる (softmax 確率 1)。
    let logits = [0.0f32, f32::INFINITY, 2.0];
    for (t, k, p) in configs {
        let mut s = sampler(t, k, p, Some(3));
        for _ in 0..16 {
            assert_eq!(
                s.sample(&logits),
                1,
                "+Inf 支配トークンが選ばれない t={t:?} k={k:?} p={p:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2a. temperature の端
// ---------------------------------------------------------------------------

#[test]
fn temperature_extremes_are_bounded_and_deterministic() {
    let logits = [0.0f32, 5.0, -3.0, 1.0];
    // temperature = 0 は厳密な argmax。
    let mut g = sampler(Some(0.0), None, None, Some(9));
    for _ in 0..32 {
        assert_eq!(
            g.sample(&logits),
            argmax(&logits),
            "temperature=0 が argmax でない"
        );
    }
    // temperature = 1e-9 は x/t が巨大になり、argmax に確率が集中する
    // (exp(負の巨大値) は f32 で 0 にアンダーフローする)。
    let mut tiny = sampler(Some(1e-9), None, None, Some(9));
    for _ in 0..32 {
        assert_eq!(
            tiny.sample(&logits),
            argmax(&logits),
            "temperature=1e-9 が argmax でない"
        );
    }
    // temperature = 100 はほぼ一様だが決定論的で語彙内。
    let mut a = sampler(Some(100.0), None, None, Some(11));
    let mut b = sampler(Some(100.0), None, None, Some(11));
    let sa = draws(&mut a, &logits, 64);
    let sb = draws(&mut b, &logits, 64);
    assert_eq!(sa, sb);
    assert_in_range(&sa, logits.len());
    // NaN temperature は greedy に倒れる (task 2452)。
    let mut nan_t = sampler(Some(f32::NAN), None, None, Some(9));
    assert_eq!(
        nan_t.sample(&logits),
        argmax(&logits),
        "NaN temperature が greedy に倒れない"
    );
}

// ---------------------------------------------------------------------------
// 2b. top_k の端
// ---------------------------------------------------------------------------

#[test]
fn top_k_edge_values_are_bounded_and_deterministic() {
    let mut lcg = Lcg::new(0x4294_0001);
    let logits = lcg.vec(64);
    let want = argmax(&logits);
    // k = 0 は max(1) に正規化され 1 候補 (= argmax)。k = 1 も argmax。
    for k in [0usize, 1] {
        let mut s = sampler(Some(1.0), Some(k), None, Some(5));
        for _ in 0..32 {
            assert_eq!(s.sample(&logits), want, "top_k={k} が argmax でない");
        }
    }
    // k = vocab / usize::MAX は語彙内にクランプされ panic しない。
    for k in [logits.len(), usize::MAX] {
        let mut a = sampler(Some(1.0), Some(k), None, Some(5));
        let mut b = sampler(Some(1.0), Some(k), None, Some(5));
        let sa = draws(&mut a, &logits, 64);
        let sb = draws(&mut b, &logits, 64);
        assert_eq!(sa, sb, "top_k={k} が非決定的");
        assert_in_range(&sa, logits.len());
    }
    // 語彙 1 でも panic しない。
    let mut one = sampler(Some(1.0), Some(usize::MAX), None, Some(1));
    assert_eq!(one.sample(&[3.0]), 0);
}

// ---------------------------------------------------------------------------
// 2c. top_p の端 (小語彙と 2048 超の部分集合経路の両方)
// ---------------------------------------------------------------------------

#[test]
fn top_p_edge_values_are_bounded_and_deterministic() {
    let mut lcg = Lcg::new(0x4294_0002);
    for n in [8usize, 4096] {
        let logits = lcg.vec(n);
        let want = argmax(&logits);
        // p = 0.0 は最初の要素で必ず cum >= p になり 1 候補 (= argmax)。
        let mut zero = sampler(Some(1.0), None, Some(0.0), Some(5));
        for _ in 0..8 {
            assert_eq!(
                zero.sample(&logits),
                want,
                "top_p=0.0 が argmax でない n={n}"
            );
        }
        // p = 1e-6 / 1.0 / 1.5 は panic せず決定論的・語彙内。
        for p in [1e-6f32, 1.0, 1.5] {
            let mut a = sampler(Some(1.0), None, Some(p), Some(5));
            let mut b = sampler(Some(1.0), None, Some(p), Some(5));
            let sa = draws(&mut a, &logits, 32);
            let sb = draws(&mut b, &logits, 32);
            assert_eq!(sa, sb, "top_p={p} が非決定的 n={n}");
            assert_in_range(&sa, n);
        }
        // NaN top_p も panic せず決定論的 (fallback 経路)。
        let mut na = sampler(Some(1.0), None, Some(f32::NAN), Some(5));
        let mut nb = sampler(Some(1.0), None, Some(f32::NAN), Some(5));
        let sa = draws(&mut na, &logits, 8);
        let sb = draws(&mut nb, &logits, 8);
        assert_eq!(sa, sb);
        assert_in_range(&sa, n);
    }
}

// ---------------------------------------------------------------------------
// 3. min_p の境界 (唯一の実装 = spec_ngram::offer_draft)
// ---------------------------------------------------------------------------

fn draft_index() -> NgramIndex {
    let mut d = NgramIndex::new(3, 100, 8, 4);
    d.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
    d
}

#[test]
fn min_p_boundaries_are_inclusive_and_panic_free() {
    let d = draft_index();
    let ctx: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3];
    let uniform = [0.0f32; 8];
    // min_p = 0.0 はフィルタしない。
    assert_eq!(
        offer_draft(&d, &ctx, 4, 4, &uniform, 0.0),
        vec![1, 2, 3],
        "min_p=0.0 が draft を落とした"
    );
    // p == min_p は通す / p < min_p は落とす。
    let p = 1.0f32 / 8.0;
    assert_eq!(
        offer_draft(&d, &ctx, 4, 4, &uniform, p),
        vec![1, 2, 3],
        "p == min_p は通す"
    );
    assert!(
        offer_draft(&d, &ctx, 4, 4, &uniform, p + 1e-6).is_empty(),
        "p < min_p は落とす"
    );
    // p = 1.0 は min_p = 1.0 を通す。
    let peaked = [0.0f32, 100.0];
    assert_eq!(
        offer_draft(&d, &ctx, 4, 4, &peaked, 1.0),
        vec![1, 2, 3],
        "p=1.0 は min_p=1.0 を通す"
    );
    // 非有限 logits / 非有限 min_p で panic しない (結果は決定論的)。
    for logits in [
        vec![f32::NEG_INFINITY; 8],
        vec![f32::NAN; 8],
        vec![f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ] {
        let a = offer_draft(&d, &ctx, 4, 4, &logits, 0.5);
        let b = offer_draft(&d, &ctx, 4, 4, &logits, 0.5);
        assert_eq!(a, b, "非有限 logits で非決定的");
        let _ = offer_draft(&d, &ctx, 4, 4, &logits, f32::NAN);
    }
}

// ---------------------------------------------------------------------------
// 4. repetition_penalty の端 (0.0 / 1.0 / 10.0) と非有限係数
// ---------------------------------------------------------------------------

#[test]
fn repetition_penalty_edge_values_are_safe() {
    let base: Vec<f32> = vec![20.0, -2.0, 0.0, -0.0, f32::INFINITY, f32::NAN, 1e30, -1e30];
    let ctx: Vec<u32> = (0..base.len() as u32).collect();

    // 0.0 / 1.0 はビット完全 no-op (非有限 logits でも汚さない)。
    for p in [0.0f32, 1.0] {
        let mut x = base.clone();
        apply_repetition_penalty(&mut x, &ctx, p);
        assert_eq!(bits_of(&x), bits_of(&base), "penalty={p} が no-op でない");
    }
    // 10.0: 正は /10、負は *10。非有限はそのまま (比較で分岐しない)。
    let mut x = base.clone();
    apply_repetition_penalty(&mut x, &ctx, 10.0);
    assert_eq!(x[0], 2.0, "20/10 = 2");
    assert_eq!(x[1], -20.0, "-2*10 = -20");
    assert_eq!(x[2].to_bits(), 0.0f32.to_bits(), "0.0 は 0.0 のまま");
    assert_eq!(x[3].to_bits(), (-0.0f32).to_bits(), "-0.0 は -0.0 のまま");
    assert_eq!(x[4], f32::INFINITY);
    assert!(x[5].is_nan());
    // 非有限係数 (inf / NaN) は no-op。
    for p in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut y = base.clone();
        apply_repetition_penalty(&mut y, &ctx, p);
        assert_eq!(
            bits_of(&y),
            bits_of(&base),
            "非有限 penalty={p} が logits を汚した"
        );
    }
    // 語彙外 id は無視。
    let mut z = vec![1.0f32, 2.0];
    apply_repetition_penalty(&mut z, &[99, u32::MAX], 10.0);
    assert_eq!(z, vec![1.0, 2.0]);
}

// ---------------------------------------------------------------------------
// 5. seed 再現性 (サンプラ単体 + Engine)
// ---------------------------------------------------------------------------

#[test]
fn seed_reproducibility_is_exact_across_runs() {
    let mut lcg = Lcg::new(0x4294_0003);
    let logits = lcg.vec(257);
    let configs: [(Option<f32>, Option<usize>, Option<f32>); 4] = [
        (Some(1.0), None, None),
        (Some(0.7), Some(20), None),
        (Some(0.9), None, Some(0.95)),
        (Some(0.8), Some(50), Some(0.9)),
    ];
    for (t, k, p) in configs {
        let mut a = sampler(t, k, p, Some(0xDEAD_BEEF));
        let mut b = sampler(t, k, p, Some(0xDEAD_BEEF));
        let sa = draws(&mut a, &logits, 128);
        let sb = draws(&mut b, &logits, 128);
        assert_eq!(sa, sb, "同一 seed で系列が違う t={t:?} k={k:?} p={p:?}");
    }

    // Engine レベル: 同一 prompt + 同一 config + 同一 seed は完全再現。
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: "t0".into(),
    }];
    let params = GenParams {
        max_tokens: 24,
        temperature: Some(1.0),
        seed: Some(4242),
        ..Default::default()
    };
    let mut e1 = dummy_engine("seed4294", None).unwrap();
    let mut e2 = dummy_engine("seed4294", None).unwrap();
    let o1 = e1.chat(None, &msgs, &params, |_| {}).unwrap();
    let o2 = e1.chat(None, &msgs, &params, |_| {}).unwrap();
    let o3 = e2.chat(None, &msgs, &params, |_| {}).unwrap();
    assert_eq!(o1.text, o2.text, "同一エンジン 2 回目で出力が違う");
    assert_eq!(o1.text, o3.text, "エンジンをまたぐと出力が違う");
}

// ---------------------------------------------------------------------------
// 6. 全同値 / 全 -Inf の決定論 (独立に固定)
// ---------------------------------------------------------------------------

#[test]
fn all_equal_and_all_negative_inf_are_deterministic() {
    for logits in [vec![0.5f32; 16], vec![f32::NEG_INFINITY; 16]] {
        for (t, k, p) in [
            (Some(1.0), None, None),
            (Some(0.9), Some(5), None),
            (Some(1.0), None, Some(0.9)),
        ] {
            let mut a = sampler(t, k, p, Some(21));
            let mut b = sampler(t, k, p, Some(21));
            let sa = draws(&mut a, &logits, 32);
            let sb = draws(&mut b, &logits, 32);
            assert_eq!(sa, sb, "全同値/全 -Inf が非決定的 t={t:?} k={k:?} p={p:?}");
            assert_in_range(&sa, logits.len());
        }
    }
}

// ---------------------------------------------------------------------------
// 7. argmax_first の病的入力 (greedy 高速経路の土台)
// ---------------------------------------------------------------------------

#[test]
fn argmax_first_matches_naive_on_pathological_inputs() {
    let cases: Vec<Vec<f32>> = vec![
        vec![],
        vec![42.0],
        vec![f32::NAN, f32::NAN, f32::NAN],
        vec![f32::NEG_INFINITY; 9],
        vec![f32::NAN, f32::NEG_INFINITY],
        vec![f32::NEG_INFINITY, f32::NAN, f32::INFINITY],
        vec![2.0, 2.0, 2.0],
        vec![f32::NAN, 1.0, f32::NAN],
        vec![1.0, f32::INFINITY, f32::INFINITY],
    ];
    for v in &cases {
        let want = if v.is_empty() { 0 } else { argmax(v) };
        assert_eq!(
            denno_engine::sampler::argmax_first(v),
            want,
            "argmax_first が素直な比較鎖と違う: {v:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. 反復抑止チェーン全体: 非有限係数でも安全・no-op はビット不変
// ---------------------------------------------------------------------------

#[test]
fn anti_repetition_chain_is_safe_with_nonfinite_coefficients() {
    let base = vec![
        1.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.5,
    ];
    let ctx = [0u32, 0, 1, 5];
    // 既定はビット完全 no-op。
    let mut x = base.clone();
    AntiRepetition::default().apply(&mut x, &ctx);
    assert_eq!(
        bits_of(&x),
        bits_of(&base),
        "既定 AntiRepetition が logits を変えた"
    );
    // 非有限係数を含むチェーンでも panic せず、2 回で同一ビット。
    let anti = AntiRepetition {
        repetition_penalty: Some(f32::INFINITY),
        frequency_penalty: Some(f32::NAN),
        presence_penalty: Some(f32::INFINITY),
        no_repeat_ngram_size: Some(2),
    };
    let mut a = base.clone();
    let mut b = base.clone();
    anti.apply(&mut a, &ctx);
    anti.apply(&mut b, &ctx);
    assert_eq!(bits_of(&a), bits_of(&b), "非有限係数チェーンが非決定的");
    // frequency / presence の非有限係数は 0 として落とされる (task 2452)。
    let counts = context_counts(&ctx, base.len());
    let mut c = base.clone();
    apply_freq_presence_penalty(
        &mut c,
        &counts,
        &FreqPresencePenalty {
            frequency: f32::NAN,
            presence: f32::INFINITY,
        },
    );
    assert_eq!(
        bits_of(&c),
        bits_of(&base),
        "非有限 freq/presence が logits を汚した"
    );
}

// ---------------------------------------------------------------------------
// 9-11. マルチバイト stop 文字列がトークン境界をまたぐ (Engine)
// ---------------------------------------------------------------------------

const MODEL_EOS: u32 = 12;
const PROMPT_ID: u32 = 1;
const UNK_ID: u32 = 1000;

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

/// GPT-2 byte_encoder の独立実装。
fn byte_level_escape(bytes: &[u8]) -> String {
    fn is_bs(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }
    let mut map = [0u32; 256];
    for b in 0..256u32 {
        if is_bs(b) {
            map[b as usize] = b;
        }
    }
    let mut n = 0u32;
    for b in 0..256u32 {
        if !is_bs(b) {
            map[b as usize] = 256 + n;
            n += 1;
        }
    }
    bytes
        .iter()
        .map(|&b| char::from_u32(map[b as usize]).unwrap())
        .collect()
}

/// 1 バイト = 1 トークンの ByteLevel トークナイザと、対応する id 列を作る。
fn byte_tokenizer(seq: &[u8]) -> (DennoTokenizer, Vec<u32>) {
    let mut vocab: Vec<(String, u32)> = vec![("P".to_string(), PROMPT_ID)];
    let mut next_id = PROMPT_ID + 1;
    let mut ids = Vec::new();
    for &b in seq {
        let esc = byte_level_escape(&[b]);
        let id = match vocab.iter().find(|(t, _)| *t == esc) {
            Some((_, id)) => *id,
            None => {
                if next_id == MODEL_EOS {
                    next_id += 1;
                }
                let id = next_id;
                next_id += 1;
                vocab.push((esc, id));
                id
            }
        };
        ids.push(id);
    }
    let mut map = serde_json::Map::new();
    for (t, id) in &vocab {
        map.insert(t.clone(), serde_json::json!(id));
    }
    map.insert("[UNK]".into(), serde_json::json!(UNK_ID));
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": true},
        "model": {"type": "WordLevel", "vocab": serde_json::Value::Object(map),
                  "unk_token": "[UNK]"},
    })
    .to_string();
    assert!(
        ids.iter().all(|id| (*id as usize) < 48),
        "ScriptModel の logits 長 (48) を超える id を採番した"
    );
    (DennoTokenizer::from_json_str(&json, None).unwrap(), ids)
}

#[derive(Debug)]
struct Run {
    text: String,
    stop_reason: StopReason,
    stop_sequence: Option<String>,
}

/// 生成バイト列を 1 バイト = 1 トークンで流し、送出テキストと停止情報を返す。
fn run_bytes(seq: &[u8], stops: &[&str], max_tokens: usize) -> Run {
    let (tok, ids) = byte_tokenizer(seq);
    let model = ScriptModel::new(ids, PROMPT_ID);
    let mut eng = Engine::from_parts(Box::new(model), tok, "edges4294", None);
    let params = GenParams {
        max_tokens,
        temperature: Some(0.0),
        stop_sequences: stops.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    let mut sess = eng
        .begin_chat(None, &msgs("P"), &params)
        .expect("begin_chat");
    eng.install_session(&mut sess).expect("install_session");
    let mut streamed = String::new();
    let mut guard = 0;
    while !eng
        .step_chat(&mut sess, &mut |d| streamed.push_str(d))
        .expect("step_chat")
    {
        guard += 1;
        assert!(guard < 200, "生成が停止しない (max_tokens={max_tokens})");
    }
    eng.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(out.text, streamed, "ChatOutput.text と差分連結が食い違った");
    assert!(
        !out.text.contains('\u{FFFD}'),
        "未完成 UTF-8 の U+FFFD が本文へ漏れた: {:?}",
        out.text
    );
    Run {
        text: out.text,
        stop_reason: out.stop_reason,
        stop_sequence: out.stop_sequence,
    }
}

#[test]
fn japanese_stop_split_across_token_bytes_is_matched() {
    // "XあいY" を 1 バイトずつ生成。stop = "あい" は 6 トークンにまたがる。
    let seq = "XあいY".as_bytes();
    let r = run_bytes(seq, &["あい"], seq.len());
    assert_eq!(
        r.stop_reason,
        StopReason::StopSequence,
        "stop を取りこぼした"
    );
    assert_eq!(r.stop_sequence.as_deref(), Some("あい"));
    assert_eq!(
        r.text, "X",
        "停止語より前だけが本文に残るべき: {:?}",
        r.text
    );
}

#[test]
fn emoji_stop_split_across_token_bytes_is_matched() {
    // "z😀q" を 1 バイトずつ生成。stop = "😀" は 4 トークンにまたがる。
    let seq = "z😀q".as_bytes();
    let r = run_bytes(seq, &["😀"], seq.len());
    assert_eq!(
        r.stop_reason,
        StopReason::StopSequence,
        "emoji stop を取りこぼした"
    );
    assert_eq!(r.stop_sequence.as_deref(), Some("😀"));
    assert_eq!(
        r.text, "z",
        "停止語より前だけが本文に残るべき: {:?}",
        r.text
    );
}

#[test]
fn incomplete_multibyte_tail_is_not_emitted_at_max_tokens() {
    // 「あ」= E3 81 82 の途中で max_tokens に達しても U+FFFD を出さない。
    let full = "あ".as_bytes();
    for cut in 1..full.len() {
        let r = run_bytes(&full[..cut], &[], cut);
        assert_eq!(r.stop_reason, StopReason::MaxTokens);
        assert_eq!(
            r.text, "",
            "未完成列が本文へ漏れた (cut={cut}): {:?}",
            r.text
        );
    }
    // 完成していれば最後のトークンでも残る。
    let r = run_bytes(full, &[], full.len());
    assert_eq!(r.text, "あ");
}
