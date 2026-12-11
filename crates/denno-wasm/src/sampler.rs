//! Deterministic panic-free sampler (greedy / temperature / top-k / top-p / repeat penalty).
//!
//! The top-k / nucleus scratch vectors are owned by the `Sampler` and reused across
//! tokens, so steady-state sampling performs **zero heap allocations** per token
//! (important for the WASM fallback running inside a memory-constrained mobile tab).

pub struct Sampler {
    state: u64,
    /// Reused partial top-k candidates `(token_id, logit)`.
    top: Vec<(usize, f32)>,
    /// Reused nucleus probabilities `(token_id, p)`.
    probs: Vec<(usize, f32)>,
}

#[inline]
fn next_f32_from(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((v >> 40) as f32) / ((1u32 << 24) as f32)
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            top: Vec::new(),
            probs: Vec::new(),
        }
    }

    pub fn next_f32(&mut self) -> f32 {
        next_f32_from(&mut self.state)
    }

    /// `(top_capacity, probs_capacity)` — used by tests to assert scratch reuse.
    #[doc(hidden)]
    pub fn scratch_capacity(&self) -> (usize, usize) {
        (self.top.capacity(), self.probs.capacity())
    }

    pub fn sample(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repeat_penalty: f32,
    ) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        // Apply repeat penalty to recent tokens.
        if repeat_penalty.is_finite() && repeat_penalty > 1.0 {
            let start = history.len().saturating_sub(64);
            for &tok in &history[start..] {
                if let Some(l) = logits.get_mut(tok as usize) {
                    if l.is_finite() {
                        if *l > 0.0 {
                            *l /= repeat_penalty;
                        } else {
                            *l *= repeat_penalty;
                        }
                    }
                }
            }
        }

        // Greedy path.
        if !temperature.is_finite() || temperature <= 1e-4 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v.is_finite() && v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let k = top_k.clamp(1, logits.len().min(128));
        let Sampler { state, top, probs } = self;
        // Reuse the scratch vectors: only grows until the first wide top-k call.
        top.clear();
        if top.capacity() < k + 1 {
            top.reserve(k + 1 - top.capacity());
        }

        // Partial top-k selection (avoid sorting 248k entries!).
        let mut min_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            if top.len() < k || v > min_val {
                top.push((i, v));
                if top.len() > k {
                    let mut worst_idx = 0;
                    let mut worst_v = top[0].1;
                    for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                        if tv < worst_v {
                            worst_v = tv;
                            worst_idx = j;
                        }
                    }
                    top.swap_remove(worst_idx);
                    min_val = top.iter().map(|t| t.1).fold(f32::INFINITY, f32::min);
                }
            }
        }
        if top.is_empty() {
            return 0;
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));

        let inv_t = 1.0 / temperature.clamp(0.05, 4.0);
        let max_l = top[0].1;
        probs.clear();
        if probs.capacity() < top.len() {
            probs.reserve(top.len() - probs.capacity());
        }
        let mut sum = 0.0f32;
        for &(idx, v) in top.iter() {
            let p = ((v - max_l) * inv_t).exp();
            sum += p;
            probs.push((idx, p));
        }
        if !(sum > 0.0) || !sum.is_finite() {
            return top[0].0 as u32;
        }
        for (_, p) in probs.iter_mut() {
            *p /= sum;
        }

        // Nucleus (top-p) truncation.
        let tp = if top_p.is_finite() {
            top_p.clamp(0.05, 1.0)
        } else {
            0.9
        };
        let mut cum = 0.0f32;
        let mut keep = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= tp {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep.max(1));
        let norm: f32 = probs.iter().map(|t| t.1).sum();
        let r = next_f32_from(state) * norm;
        let mut acc = 0.0f32;
        for &(idx, p) in probs.iter() {
            acc += p;
            if r <= acc {
                return idx as u32;
            }
        }
        probs[0].0 as u32
    }
}
