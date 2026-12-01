//! task 3772: decode の expert VRAM ヒット率を 1 リクエスト 1 行で出す。
//!
//! # なぜ要るか
//!
//! 比較対象のエンジンは同じホスト・同じモデルで decode 7.5 ms/tok を出し、
//! そのログは「VRAM に載った expert へのヒット率 94-97%」を報告していた
//! (task 3772 の Context)。こちらは [`crate::model::exp_iq::stats_line`] の
//! `lookups` / `hits` を出していたが、あれは (a) prefill も混ざり、
//! (b) ミスをどこで計算したか (CPU / GPU のミス経路) が分かれず、
//! (c) 層ごとの偏りが読めない。ここでは decode の層ループだけを、
//! 比較対象と同じ定義 (`hits / (tokens x layers x top-k)`) で数える。
//!
//! # 定義
//!
//! - `tokens` = decode の forward 回数 (`is_prefill == false && nt == 1`)。
//! - `routed` = 層ごとの選択 expert 数の合計 (`tokens x 48 x 10` が期待値)。
//! - `hits` = その層を回すとき VRAM に載っていた expert の数。
//! - `miss_cpu` = 載っておらず CPU で計算した数。
//! - `miss_other` = 載っておらず他の経路 (GPU のミス経路) で計算した数。
//!
//! したがって `routed == hits + miss_cpu + miss_other` が常に成り立つ
//! (崩れたぶんは `unacct` に出る = 計測の穴)。
//!
//! # コスト
//!
//! 1 層あたり atomic の加算 4 回、1 トークンあたり 1 回。同期も確保もしない
//! (行の整形はリクエスト終端の 1 回だけ)。`DENNO_Q4_PROFILE=1` のときだけ
//! ミスの CPU 時間と GPU の待ち時間も積む ([`note_miss_cpu_ns`] / [`note_wait`])。

use std::sync::atomic::{AtomicU64, Ordering};

/// `DENNO_DEC_HIT`: `[dec-hit]` の計測。**既定 on**。
///
/// 常時 on が既定だが、A/B (計測そのもののコストを測る) のために明示的な
/// 偽値 (`0` / `off` / `false` / `no`) だけで切れるようにしてある。
pub const DEC_HIT_ENV: &str = "DENNO_DEC_HIT";

/// [`DEC_HIT_ENV`] の解釈 (純関数)。未設定・空は on、明示的な偽値だけ off。
pub fn from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(str::trim).map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("0") | Some("off") | Some("false") | Some("no")
    )
}

/// 計測するか (プロセスで 1 回だけ env を読む)。
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_value(std::env::var(DEC_HIT_ENV).ok().as_deref()))
}

/// 層数の上限 (これを超える層は末尾へまとめる)。
pub const MAX_LAYERS: usize = 256;

static TOKENS: AtomicU64 = AtomicU64::new(0);
static ROUTED: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static MISS_CPU: AtomicU64 = AtomicU64::new(0);
static MISS_OTHER: AtomicU64 = AtomicU64::new(0);
/// ミスを CPU で計算した時間の合計 (ns)。PROFILE のときだけ。
static MISS_CPU_NS: AtomicU64 = AtomicU64::new(0);
/// GPU が CPU のミス結果を待って空転した時間の合計 (ns)。PROFILE のときだけ。
static MISS_WAIT_NS: AtomicU64 = AtomicU64::new(0);

static LAYER_LOOK: [AtomicU64; MAX_LAYERS] = [const { AtomicU64::new(0) }; MAX_LAYERS];
static LAYER_HIT: [AtomicU64; MAX_LAYERS] = [const { AtomicU64::new(0) }; MAX_LAYERS];

/// decode の 1 トークンを数える (層ループの手前で 1 回)。
pub fn note_token() {
    if !enabled() {
        return;
    }
    TOKENS.fetch_add(1, Ordering::Relaxed);
}

/// 1 層ぶんの参照を積む (`lookups` = 選択 expert 数、`hits` = 載っていた数)。
pub fn note_layer(layer: usize, lookups: u32, hits: u32) {
    if !enabled() {
        return;
    }
    let i = layer.min(MAX_LAYERS - 1);
    LAYER_LOOK[i].fetch_add(lookups as u64, Ordering::Relaxed);
    LAYER_HIT[i].fetch_add(hits as u64, Ordering::Relaxed);
    ROUTED.fetch_add(lookups as u64, Ordering::Relaxed);
    HITS.fetch_add(hits as u64, Ordering::Relaxed);
}

/// 載っておらず CPU で計算した本数を積む。
pub fn note_miss_cpu(n: u32) {
    if !enabled() {
        return;
    }
    MISS_CPU.fetch_add(n as u64, Ordering::Relaxed);
}

/// 載っておらず他の経路 (GPU のミス経路) で計算した本数を積む。
pub fn note_miss_other(n: u32) {
    if !enabled() {
        return;
    }
    MISS_OTHER.fetch_add(n as u64, Ordering::Relaxed);
}

/// ミスを CPU で計算した時間 (ns)。PROFILE のときだけ呼ばれる。
pub fn note_miss_cpu_ns(ns: u64) {
    if !enabled() {
        return;
    }
    MISS_CPU_NS.fetch_add(ns, Ordering::Relaxed);
}

/// GPU が CPU のミス結果を待って空転した時間 (ns)。PROFILE のときだけ呼ばれる。
pub fn note_wait(ns: u64) {
    if !enabled() {
        return;
    }
    MISS_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 層ごとのヒット率の (最小, 中央値, 最大)。参照のあった層だけ。
fn layer_spread() -> Option<(f64, f64, f64)> {
    let mut rates: Vec<f64> = Vec::new();
    for i in 0..MAX_LAYERS {
        let l = LAYER_LOOK[i].load(Ordering::Relaxed);
        if l == 0 {
            continue;
        }
        let h = LAYER_HIT[i].load(Ordering::Relaxed);
        rates.push(h as f64 / l as f64);
    }
    if rates.is_empty() {
        return None;
    }
    rates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let min = rates[0];
    let max = rates[rates.len() - 1];
    let n = rates.len();
    let med = if n % 2 == 1 {
        rates[n / 2]
    } else {
        (rates[n / 2 - 1] + rates[n / 2]) / 2.0
    };
    Some((min, med, max))
}

/// 1 リクエストぶんの 1 行。decode のトークンが 0 なら `None`。
pub fn line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let tokens = TOKENS.load(Ordering::Relaxed);
    let routed = ROUTED.load(Ordering::Relaxed);
    // decode のトークンが無い / VRAM の expert 経路を通っていないなら出さない。
    if tokens == 0 || routed == 0 {
        return None;
    }
    let hits = HITS.load(Ordering::Relaxed);
    let miss_cpu = MISS_CPU.load(Ordering::Relaxed);
    let miss_other = MISS_OTHER.load(Ordering::Relaxed);
    let unacct = routed
        .saturating_sub(hits)
        .saturating_sub(miss_cpu)
        .saturating_sub(miss_other);
    let rate = if routed > 0 {
        hits as f64 / routed as f64
    } else {
        0.0
    };
    let spread = layer_spread();
    let (lmin, lmed, lmax) = spread.unwrap_or((0.0, 0.0, 0.0));
    // 常駐 expert 数と tinylfu の追い出し数 (プロセス積算)。CUDA 無しは 0。
    let resident = crate::model::expert_vram::resident_count();
    let evict = crate::model::expert_vram::evictions();
    let cpu_ms = MISS_CPU_NS.load(Ordering::Relaxed) as f64 / 1e6 / tokens as f64;
    let wait_ms = MISS_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6 / tokens as f64;
    Some(format!(
        "[dec-hit] tokens={tokens} routed={routed} hits={hits} rate={rate:.3} \
         miss_cpu={miss_cpu} miss_other={miss_other} unacct={unacct} \
         layer_min={lmin:.3} layer_med={lmed:.3} layer_max={lmax:.3} \
         resident={resident} evict_total={evict} \
         miss_cpu_ms_tok={cpu_ms:.3} miss_wait_ms_tok={wait_ms:.3}"
    ))
}

/// 積算を 0 に戻す (リクエスト終端で 1 回)。
pub fn reset() {
    for c in [
        &TOKENS,
        &ROUTED,
        &HITS,
        &MISS_CPU,
        &MISS_OTHER,
        &MISS_CPU_NS,
        &MISS_WAIT_NS,
    ] {
        c.store(0, Ordering::Relaxed);
    }
    for i in 0..MAX_LAYERS {
        LAYER_LOOK[i].store(0, Ordering::Relaxed);
        LAYER_HIT[i].store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        crate::model::moe_expert::moe_test_lock()
    }

    #[test]
    fn gate_defaults_on_and_only_explicit_false_turns_it_off() {
        assert!(from_value(None), "既定 on");
        assert!(from_value(Some("")), "空は on");
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!from_value(Some(v)), "{v:?} は off");
        }
        for v in ["1", "on", "true", "yes", "2"] {
            assert!(from_value(Some(v)), "{v:?} は on");
        }
    }

    #[test]
    fn empty_until_a_token_is_counted() {
        let _g = lock();
        reset();
        assert!(line().is_none(), "トークン 0 なら行を出さない");
    }

    #[test]
    fn counts_tokens_routed_and_rate() {
        let _g = lock();
        reset();
        note_token();
        // 2 層: 10 中 8 ヒット / 10 中 5 ヒット。
        note_layer(0, 10, 8);
        note_layer(1, 10, 5);
        note_miss_cpu(6);
        note_miss_other(1);
        let l = line().expect("トークン 1 なら行が出る");
        assert!(l.starts_with("[dec-hit] tokens=1 routed=20 hits=13"), "{l}");
        assert!(l.contains("rate=0.650"), "{l}");
        assert!(l.contains("miss_cpu=6"), "{l}");
        assert!(l.contains("miss_other=1"), "{l}");
        assert!(l.contains("unacct=0"), "{l}");
        assert!(l.contains("layer_min=0.500"), "{l}");
        assert!(l.contains("layer_med=0.650"), "{l}");
        assert!(l.contains("layer_max=0.800"), "{l}");
        reset();
    }

    #[test]
    fn median_of_even_layer_count_is_the_middle_pair() {
        let _g = lock();
        reset();
        note_token();
        note_layer(0, 10, 10);
        note_layer(1, 10, 0);
        note_layer(2, 10, 5);
        note_layer(3, 10, 5);
        let l = line().expect("行が出る");
        // 0.0 / 0.5 / 0.5 / 1.0 -> 中央 2 本の平均 = 0.5
        assert!(l.contains("layer_med=0.500"), "{l}");
        reset();
    }

    #[test]
    fn unaccounted_misses_are_visible() {
        let _g = lock();
        reset();
        note_token();
        note_layer(0, 10, 2);
        // ミスの計上を 3 本しかしない = 5 本が穴。
        note_miss_cpu(3);
        let l = line().expect("行が出る");
        assert!(l.contains("unacct=5"), "{l}");
        reset();
    }

    #[test]
    fn wait_and_cpu_time_are_per_token() {
        let _g = lock();
        reset();
        note_token();
        note_token();
        note_layer(0, 10, 10);
        note_layer(0, 10, 10);
        note_miss_cpu_ns(2_000_000); // 2 ms 合計 / 2 トークン = 1.000
        note_wait(500_000); // 0.5 ms 合計 / 2 トークン = 0.250
        let l = line().expect("行が出る");
        assert!(l.contains("miss_cpu_ms_tok=1.000"), "{l}");
        assert!(l.contains("miss_wait_ms_tok=0.250"), "{l}");
        reset();
    }

    #[test]
    fn reset_clears_every_counter() {
        let _g = lock();
        note_token();
        note_layer(0, 10, 1);
        note_miss_cpu(9);
        note_miss_other(1);
        note_miss_cpu_ns(1_000);
        note_wait(1_000);
        reset();
        assert!(line().is_none());
    }
}
