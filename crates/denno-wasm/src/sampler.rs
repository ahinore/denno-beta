//! Deterministic panic-free sampler (greedy / temperature / top-k / top-p / repeat penalty).

pub struct Sampler {
    state: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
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
        // Partial top-k selection (avoid sorting 248k entries!).
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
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
        let mut probs: Vec<(usize, f32)> = Vec::with_capacity(top.len());
        let mut sum = 0.0f32;
        for &(idx, v) in &top {
            let p = ((v - max_l) * inv_t).exp();
            sum += p;
            probs.push((idx, p));
        }
        if !(sum > 0.0) || !sum.is_finite() {
            return top[0].0 as u32;
        }
        for (_, p) in &mut probs {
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
        let r = self.next_f32() * norm;
        let mut acc = 0.0f32;
        for &(idx, p) in &probs {
            acc += p;
            if r <= acc {
                return idx as u32;
            }
        }
        probs[0].0 as u32
    }
}
