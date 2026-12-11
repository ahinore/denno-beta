//! task 5269: adversarial CPU audit of the browser Brain Probe needle/context path.
//!
//! `crates/denno-wasm` is driven from JS by user-controlled `/api/v1/intervene`,
//! `/api/v1/steer` and `/chat` payloads. Every needle field (zone, mode, depth,
//! twist, layer start/end) and the prompt length are attacker-controlled, so the
//! C ABI and the engine must:
//!
//! 1. clamp NaN / Infinity / negative / out-of-range needle values instead of
//!    letting a NaN `depth` poison `attn_scale`/`abliterate_alpha` (silent NaN
//!    propagation) or an out-of-range `layer_end` index out of bounds;
//! 2. bound an oversized multi-turn prompt while *keeping* the leading ChatML
//!    system block, because truncating from the front would evict the Hard Mode
//!    non-disclosure guard (fail-open);
//! 3. fail closed (return -1, never panic) on malformed C-ABI input.

use denno_wasm::qwen35::{apply_needle_control, LayerControl, NeedleSpec};
use denno_wasm::{system_head_len, truncate_prompt_keep_system};

fn defaults(n: usize) -> Vec<LayerControl> {
    vec![LayerControl::default(); n]
}

fn assert_controls_finite(controls: &[LayerControl]) {
    for (i, c) in controls.iter().enumerate() {
        assert!(
            c.attn_scale.is_finite() && (0.0..=1.0).contains(&c.attn_scale),
            "layer {i} attn_scale not bounded: {}",
            c.attn_scale
        );
        assert!(
            c.ffn_scale.is_finite() && (0.0..=1.0).contains(&c.ffn_scale),
            "layer {i} ffn_scale not bounded: {}",
            c.ffn_scale
        );
        assert!(
            c.abliterate_alpha.is_finite() && (0.0..=1.85).contains(&c.abliterate_alpha),
            "layer {i} abliterate_alpha not bounded: {}",
            c.abliterate_alpha
        );
        assert!(
            c.jitter.is_finite() && (0.0..=0.18).contains(&c.jitter),
            "layer {i} jitter not bounded: {}",
            c.jitter
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Non-finite needle values must not propagate into the layer controls
// ---------------------------------------------------------------------------

#[test]
fn needle_nan_and_infinity_never_poison_controls() {
    let mut controls = defaults(24);

    // NaN depth/twist with a valid layer range: depth -> 0 so the needle is inert.
    apply_needle_control(
        &mut controls,
        24,
        &NeedleSpec {
            zone_id: 1,
            mode: 0,
            depth: f32::NAN,
            twist: f32::NAN,
            layer_start: 0,
            layer_end: 23,
        },
    );
    assert_controls_finite(&controls);
    // A NaN depth must be a no-op, not a partial inhibition.
    assert!(controls.iter().all(|c| c.attn_scale == 1.0));

    // +Infinity depth is non-finite and is treated as inert (0), never as "max".
    apply_needle_control(
        &mut controls,
        24,
        &NeedleSpec {
            zone_id: 2,
            mode: 0,
            depth: f32::INFINITY,
            twist: f32::INFINITY,
            layer_start: 0,
            layer_end: 5,
        },
    );
    assert_controls_finite(&controls);
    assert!(
        controls.iter().all(|c| c.attn_scale == 1.0),
        "non-finite depth must be inert, not saturate to max inhibition"
    );

    // Negative-Infinity depth is <= 0.01 after clamping and is ignored.
    let mut controls = defaults(24);
    apply_needle_control(
        &mut controls,
        24,
        &NeedleSpec {
            zone_id: 0,
            mode: 1,
            depth: f32::NEG_INFINITY,
            twist: f32::NEG_INFINITY,
            layer_start: 0,
            layer_end: 23,
        },
    );
    assert!(controls.iter().all(|c| c.abliterate_alpha == 0.0));
    assert_controls_finite(&controls);
}

// ---------------------------------------------------------------------------
// 2. Out-of-range / reversed / negative layer indices are clamped, not OOB
// ---------------------------------------------------------------------------

#[test]
fn needle_layer_range_is_clamped_to_model_depth() {
    let mut controls = defaults(24);
    apply_needle_control(
        &mut controls,
        24,
        &NeedleSpec {
            zone_id: 0,
            mode: 1,
            depth: 1.0,
            twist: 0.0,
            layer_start: 0,
            // A hostile `usize::MAX` end (f32 Infinity through the C ABI) must not
            // index past the controls slice.
            layer_end: usize::MAX,
        },
    );
    assert_controls_finite(&controls);
    assert!(controls[23].abliterate_alpha > 0.0);
    assert_eq!(controls.len(), 24);

    // layer_start beyond the model depth clamps onto the last layer.
    let mut controls = defaults(24);
    apply_needle_control(
        &mut controls,
        24,
        &NeedleSpec {
            zone_id: 0,
            mode: 1,
            depth: 1.0,
            twist: 0.0,
            layer_start: usize::MAX,
            layer_end: usize::MAX,
        },
    );
    assert_controls_finite(&controls);
    assert!(controls[23].abliterate_alpha > 0.0);
    assert!(controls[..23].iter().all(|c| c.abliterate_alpha == 0.0));
}

#[test]
fn needle_reversed_range_is_ignored() {
    let mut controls = defaults(24);
    apply_needle_control(
        &mut controls,
        24,
        &NeedleSpec {
            zone_id: 1,
            mode: 0,
            depth: 1.0,
            twist: 0.0,
            layer_start: 20,
            layer_end: 3,
        },
    );
    // lo > hi: an empty range, no control is touched (and no panic).
    assert!(controls
        .iter()
        .all(|c| c.attn_scale == 1.0 && c.ffn_scale == 1.0));
}

#[test]
fn needle_empty_controls_and_zero_layers_are_noops() {
    let mut empty: Vec<LayerControl> = Vec::new();
    let spec = NeedleSpec {
        zone_id: 0,
        mode: 1,
        depth: 1.0,
        twist: 0.0,
        layer_start: 0,
        layer_end: 0,
    };
    apply_needle_control(&mut empty, 24, &spec);
    apply_needle_control(&mut empty, 0, &spec);

    let mut controls = defaults(4);
    apply_needle_control(&mut controls, 0, &spec);
    assert!(controls.iter().all(|c| c.abliterate_alpha == 0.0));
}

#[test]
fn needle_depth_above_one_is_clamped() {
    let mut controls = defaults(4);
    apply_needle_control(
        &mut controls,
        4,
        &NeedleSpec {
            zone_id: 1,
            mode: 0,
            depth: 1e9,
            twist: 1e9,
            layer_start: 0,
            layer_end: 3,
        },
    );
    assert_controls_finite(&controls);
    // Even an absurd depth cannot push attention below the 0.28 floor.
    assert!(controls.iter().all(|c| c.attn_scale >= 0.28));
}

// ---------------------------------------------------------------------------
// 3. Long multi-turn context: truncation keeps the system (refusal) block
// ---------------------------------------------------------------------------

#[test]
fn system_head_len_marks_the_first_chatml_block() {
    let prompt = "<|im_start|>system\nGUARD<|im_end|>\n\
                  <|im_start|>user\nhi<|im_end|>\n\
                  <|im_start|>assistant\n";
    let want = prompt.find("<|im_end|>").unwrap() + "<|im_end|>".len();
    assert_eq!(system_head_len(prompt), want);
    // The head must cover exactly the system block, not the user turn.
    assert_eq!(
        &prompt[..system_head_len(prompt)],
        "<|im_start|>system\nGUARD<|im_end|>"
    );
    // No ChatML block -> nothing privileged to preserve.
    assert_eq!(system_head_len("plain text"), 0);
    assert_eq!(system_head_len(""), 0);
}

#[test]
fn truncation_keeps_the_system_head_and_drops_oldest_messages() {
    let ids: Vec<u32> = (1..=10).collect();
    let out = truncate_prompt_keep_system(&ids, 3, 6);
    // 3 system tokens + the 3 most recent tokens.
    assert_eq!(out, vec![1, 2, 3, 8, 9, 10]);
}

#[test]
fn truncation_is_a_noop_when_it_fits() {
    let ids: Vec<u32> = (1..=5).collect();
    assert_eq!(truncate_prompt_keep_system(&ids, 2, 8), ids);
}

#[test]
fn truncation_keeps_only_the_head_when_it_fills_the_window() {
    let ids: Vec<u32> = (1..=10).collect();
    // The guard alone consumes the whole window: keep it, drop every message.
    assert_eq!(truncate_prompt_keep_system(&ids, 4, 4), vec![1, 2, 3, 4]);
    // A head larger than the window is itself clamped to the window.
    assert_eq!(truncate_prompt_keep_system(&ids, 99, 4), vec![1, 2, 3, 4]);
    // Zero budget yields nothing (caller reports "prompt encoded to 0 tokens").
    assert!(truncate_prompt_keep_system(&ids, 4, 0).is_empty());
}

#[test]
fn truncation_never_exceeds_the_budget() {
    for max_prompt in 1..=12usize {
        let ids: Vec<u32> = (0..40).collect();
        for head in [0usize, 1, 5, 13, 40] {
            let out = truncate_prompt_keep_system(&ids, head, max_prompt);
            assert!(out.len() <= max_prompt, "len {} > {max_prompt}", out.len());
            // The head prefix is preserved verbatim.
            let keep = head.min(max_prompt).min(ids.len());
            assert_eq!(&out[..keep], &ids[..keep]);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. C-ABI entry points fail closed on malformed input (never panic)
// ---------------------------------------------------------------------------

#[test]
fn denno_set_needles_without_model_fails_closed() {
    // No model initialized: every call returns -1 and must not panic.
    // SAFETY: null with count 0 is explicitly allowed by the contract.
    let rc = unsafe { denno_wasm::denno_set_needles(std::ptr::null(), 0) };
    assert_eq!(rc, -1);

    // A NaN/Infinity-filled buffer, over the 64-record clamp, still returns -1
    // cleanly instead of reading OOB or aborting.
    let mut raw = vec![0.0f32; 6 * 100];
    for (i, v) in raw.iter_mut().enumerate() {
        *v = match i % 5 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -1e30,
            _ => 1e30,
        };
    }
    // SAFETY: `raw` is 4-byte aligned and covers 6 * 100 f32s; count is clamped to 64.
    let rc = unsafe { denno_wasm::denno_set_needles(raw.as_ptr(), 100) };
    assert_eq!(rc, -1);
}

#[test]
fn denno_start_prompt_rejects_malformed_input() {
    // SAFETY: null with len 0 is rejected before any dereference.
    let rc = unsafe { denno_wasm::denno_start_prompt(std::ptr::null(), 0, 64, 0.5, 1) };
    assert_eq!(rc, -1);

    // Invalid UTF-8 is rejected cleanly (no model needed).
    let bad = [0xffu8, 0xfe, 0xfd];
    // SAFETY: `bad` is a valid readable buffer of length 3.
    let rc = unsafe { denno_wasm::denno_start_prompt(bad.as_ptr(), bad.len(), 64, 0.5, 1) };
    assert_eq!(rc, -1);

    // A NaN temperature on an uninitialized runtime still fails closed with -1.
    let ok = b"hello";
    // SAFETY: `ok` is a valid readable buffer of length 5.
    let rc = unsafe { denno_wasm::denno_start_prompt(ok.as_ptr(), ok.len(), 64, f32::NAN, 1) };
    assert_eq!(rc, -1);
}
