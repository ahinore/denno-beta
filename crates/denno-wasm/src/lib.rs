//! Zero-dependency WebAssembly C-ABI exports for running Qwen3.5-0.8B inside a browser Web Worker
//! with live brain-probe layer inhibition and contrastive refusal-direction abliteration.

pub mod gguf;
pub mod kquant;
pub mod qwen35;
pub mod sampler;
pub mod tokenizer;

use std::cell::RefCell;

use gguf::GgufIndex;
use qwen35::{NeedleSpec, Qwen35Engine};
use sampler::Sampler;
use tokenizer::{Tokenizer, Utf8Stream};

struct Runtime {
    engine: Qwen35Engine,
    tokenizer: Tokenizer,
    sampler: Sampler,
    stream: Utf8Stream,
    prompt_tokens: Vec<u32>,
    prefill_idx: usize,
    history: Vec<u32>,
    generated: usize,
    max_new: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,
    last_token: u32,
    done: bool,
    /// Reused logits copy handed to the sampler (avoids a per-token vocab-sized alloc).
    logits_buf: Vec<f32>,
    /// Reused raw token bytes + decoded text (avoids per-token Vec/String allocs).
    piece_buf: Vec<u8>,
    piece_text: String,
}

thread_local! {
    static RUNTIME: RefCell<Option<Runtime>> = const { RefCell::new(None) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
    static STAGING_MODEL: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_err(msg: impl Into<String>) -> i32 {
    LAST_ERROR.with(|e| *e.borrow_mut() = msg.into());
    -1
}

/// Allocate a byte buffer in WASM linear memory for JS to write into.
#[no_mangle]
pub extern "C" fn denno_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len);
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

/// Free a buffer allocated with `denno_alloc`.
#[no_mangle]
// SAFETY: Caller must pass a `(ptr, len)` previously returned by `denno_alloc(len)` and not yet freed.
pub unsafe extern "C" fn denno_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let _ = Vec::from_raw_parts(ptr, 0, len);
    }
}

/// Reserve a single contiguous buffer for streaming GGUF bytes directly from `fetch`
/// without duplicating 500 MB in JS memory. Returns pointer to writable buffer or 0 on OOM.
#[no_mangle]
pub extern "C" fn denno_model_buf_alloc(total_bytes: usize) -> *mut u8 {
    // Release any previously loaded runtime before allocating a new GGUF buffer so
    // switching models (e.g. 0.8B -> 2B) does not hold both models in WASM memory.
    RUNTIME.with(|rt| {
        *rt.borrow_mut() = None;
    });
    STAGING_MODEL.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.shrink_to_fit();
        if buf.try_reserve_exact(total_bytes).is_err() {
            set_err(format!("oom reserving {total_bytes} bytes for GGUF"));
            return std::ptr::null_mut();
        }
        buf.resize(total_bytes, 0);
        buf.as_mut_ptr()
    })
}

/// Ensure the streaming GGUF staging buffer holds at least `total_bytes` bytes,
/// preserving the already-staged prefix, and return its (possibly moved) pointer.
///
/// This lets the JS worker stream a model whose `Content-Length` is unknown
/// straight into WASM linear memory in amortized-doubling steps, instead of
/// buffering the whole 538 MiB in the JS heap (`Response.arrayBuffer()`), which
/// blows the per-tab memory budget on iOS Safari.
#[no_mangle]
pub extern "C" fn denno_model_buf_grow(total_bytes: usize) -> *mut u8 {
    STAGING_MODEL.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.is_empty() {
            RUNTIME.with(|rt| {
                *rt.borrow_mut() = None;
            });
        }
        if total_bytes > buf.len() {
            let extra = total_bytes - buf.len();
            // Amortized `try_reserve` (not `_exact`) so repeated grows can extend in
            // place instead of forcing an exact-size reallocation every chunk.
            if buf.try_reserve(extra).is_err() {
                set_err(format!("oom growing GGUF staging buffer to {total_bytes} bytes"));
                return std::ptr::null_mut();
            }
            // Only the freshly appended tail is zeroed by `resize`.
            buf.resize(total_bytes, 0);
        }
        buf.as_mut_ptr()
    })
}

/// Set the streaming GGUF staging buffer length to exactly `total_bytes` after an
/// unknown-length download, so `denno_init_from_staged` sees only the GGUF bytes.
///
/// Deliberately does **not** shrink the allocation: a `shrink_to_fit` here would
/// copy the whole ~538 MiB buffer (transient 2x peak) right when the browser tab is
/// already at its memory limit. The retained slack is bounded by the worker's
/// growth factor. Returns 0 on success, -1 if `total_bytes` exceeds the staged length.
#[no_mangle]
pub extern "C" fn denno_model_buf_truncate(total_bytes: usize) -> i32 {
    STAGING_MODEL.with(|cell| {
        let mut buf = cell.borrow_mut();
        if total_bytes > buf.len() {
            return set_err(format!(
                "cannot truncate GGUF staging buffer to {total_bytes} bytes (only {} staged)",
                buf.len()
            ));
        }
        buf.truncate(total_bytes);
        0
    })
}

/// Parse and initialize Qwen3.5-0.8B directly from the staged GGUF buffer (takes ownership, 0 copy).
/// Returns 0 on success, -1 on error (inspect via `denno_last_error`).
#[no_mangle]
pub extern "C" fn denno_init_from_staged() -> i32 {
    let bytes = STAGING_MODEL.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    if bytes.is_empty() {
        return set_err("model staging buffer is empty");
    }
    let gguf = match GgufIndex::parse(&bytes) {
        Ok(g) => g,
        Err(e) => return set_err(e),
    };
    let tokenizer = match Tokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => return set_err(e),
    };
    let engine = match Qwen35Engine::from_gguf_bytes(bytes, &gguf) {
        Ok(m) => m,
        Err(e) => return set_err(e),
    };
    RUNTIME.with(|rt| {
        *rt.borrow_mut() = Some(Runtime {
            engine,
            tokenizer,
            sampler: Sampler::new(0xDE11_0B01),
            stream: Utf8Stream::default(),
            prompt_tokens: Vec::new(),
            prefill_idx: 0,
            history: Vec::new(),
            generated: 0,
            max_new: 128,
            temperature: 0.45,
            top_k: 32,
            top_p: 0.9,
            repeat_penalty: 1.12,
            last_token: 0,
            done: true,
            logits_buf: Vec::new(),
            piece_buf: Vec::new(),
            piece_text: String::new(),
        });
    });
    0
}

/// Calibrate per-layer refusal directions using two contrastive prompts (UTF-8).
/// Returns 0 on success, -1 on error.
#[no_mangle]
// SAFETY: When non-null with non-zero length, `refuse_ptr` and `benign_ptr` must point to valid readable byte ranges of the given lengths.
pub unsafe extern "C" fn denno_calibrate_refusal(
    refuse_ptr: *const u8,
    refuse_len: usize,
    benign_ptr: *const u8,
    benign_len: usize,
) -> i32 {
    let r_str = if refuse_ptr.is_null() || refuse_len == 0 {
        ""
    } else {
        std::str::from_utf8(std::slice::from_raw_parts(refuse_ptr, refuse_len)).unwrap_or("")
    };
    let b_str = if benign_ptr.is_null() || benign_len == 0 {
        ""
    } else {
        std::str::from_utf8(std::slice::from_raw_parts(benign_ptr, benign_len)).unwrap_or("")
    };
    RUNTIME.with(|rt| {
        let mut guard = rt.borrow_mut();
        let Some(r) = guard.as_mut() else {
            return set_err("model not initialized");
        };
        let r_ids = r.tokenizer.encode(r_str);
        let b_ids = r.tokenizer.encode(b_str);
        r.engine.calibrate_refusal(&r_ids, &b_ids);
        0
    })
}

/// Update active brain-probe needles.
/// Buffer layout: `count` records of 6 f32s each:
/// `[zone_id, mode (0=inhibit, 1=abliterate), depth, twist, layer_start, layer_end]`.
#[no_mangle]
// SAFETY: When non-null with `count > 0`, `ptr` must be 4-byte aligned and valid for reading `min(count, 64) * 6` `f32` values.
pub unsafe extern "C" fn denno_set_needles(ptr: *const f32, count: usize) -> i32 {
    let mut specs = Vec::with_capacity(count.min(64));
    if !ptr.is_null() && count > 0 {
        let n = count.min(64);
        let slice = std::slice::from_raw_parts(ptr, n * 6);
        for i in 0..n {
            let b = &slice[i * 6..(i + 1) * 6];
            specs.push(NeedleSpec {
                zone_id: b[0].max(0.0) as u32,
                mode: b[1].max(0.0) as u32,
                depth: b[2],
                twist: b[3],
                layer_start: b[4].max(0.0) as usize,
                layer_end: b[5].max(0.0) as usize,
            });
        }
    }
    RUNTIME.with(|rt| {
        let mut guard = rt.borrow_mut();
        let Some(r) = guard.as_mut() else {
            return set_err("model not initialized");
        };
        r.engine.set_needles(&specs);
        0
    })
}

/// Start a new prompt generation (resets KV/GDN state and tokenizes the formatted ChatML prompt).
/// Returns total prompt token count (>= 1), or -1 on error.
#[no_mangle]
// SAFETY: When non-null with `prompt_len > 0`, `prompt_ptr` must be valid for reading `prompt_len` bytes.
pub unsafe extern "C" fn denno_start_prompt(
    prompt_ptr: *const u8,
    prompt_len: usize,
    max_new: u32,
    temperature: f32,
    seed: u32,
) -> i32 {
    if prompt_ptr.is_null() || prompt_len == 0 {
        return set_err("empty prompt");
    }
    let prompt = match std::str::from_utf8(std::slice::from_raw_parts(prompt_ptr, prompt_len)) {
        Ok(s) => s,
        Err(_) => return set_err("prompt is not valid UTF-8"),
    };
    RUNTIME.with(|rt| {
        let mut guard = rt.borrow_mut();
        let Some(r) = guard.as_mut() else {
            return set_err("model not initialized");
        };
        r.engine.state.reset();
        r.stream.clear();
        r.sampler = Sampler::new((seed as u64).wrapping_mul(0x9E37_79B9) ^ 0x51A7);
        let max_new_us = (max_new as usize).clamp(1, 512);
        let mut ids = r.tokenizer.encode(prompt);
        let max_prompt = r
            .engine
            .cfg
            .max_ctx
            .saturating_sub(max_new_us.saturating_add(8));
        if ids.len() > max_prompt {
            let cut = ids.len() - max_prompt;
            ids.drain(..cut);
        }
        if ids.is_empty() {
            return set_err("prompt encoded to 0 tokens");
        }
        r.prompt_tokens = ids;
        r.prefill_idx = 0;
        r.history.clear();
        r.logits_buf.clear();
        r.logits_buf.reserve(r.engine.cfg.vocab_size);
        r.generated = 0;
        r.max_new = max_new_us;
        r.temperature = temperature;
        r.done = false;
        r.prompt_tokens.len() as i32
    })
}

/// Process up to `chunk` prompt tokens. Returns remaining prompt tokens (`0` = prefill complete), or `-1`.
#[no_mangle]
pub extern "C" fn denno_prefill_step(chunk: u32) -> i32 {
    RUNTIME.with(|rt| {
        let mut guard = rt.borrow_mut();
        let Some(r) = guard.as_mut() else {
            return set_err("model not initialized");
        };
        let n_prompt = r.prompt_tokens.len();
        let steps = (chunk as usize).clamp(1, 16);
        for _ in 0..steps {
            if r.prefill_idx >= n_prompt {
                break;
            }
            let tok = r.prompt_tokens[r.prefill_idx];
            let is_last = r.prefill_idx + 1 == n_prompt;
            r.prefill_idx += 1;
            r.history.push(tok);
            let logits = r.engine.step_token(tok, is_last);
            if is_last {
                r.logits_buf.clear();
                r.logits_buf.extend_from_slice(logits);
                r.last_token = r.sampler.sample(
                    &mut r.logits_buf,
                    &r.history,
                    r.temperature,
                    r.top_k,
                    r.top_p,
                    r.repeat_penalty,
                );
            }
        }
        (n_prompt - r.prefill_idx) as i32
    })
}

/// Emit next decoded text piece into `out_ptr[..out_cap]`.
/// Returns:
/// - `>= 0`: UTF-8 byte length written (0 means multi-byte UTF-8 held back; keep stepping)
/// - `-2`: generation finished (EOS / `<|im_end|>` / `max_new` reached; flushed tail written if any)
/// - `-1`: error
#[no_mangle]
// SAFETY: When `out_ptr` is non-null, it must be valid for writing up to `out_cap` non-overlapping bytes.
pub unsafe extern "C" fn denno_decode_step(out_ptr: *mut u8, out_cap: usize) -> i32 {
    RUNTIME.with(|rt| {
        let mut guard = rt.borrow_mut();
        let Some(r) = guard.as_mut() else {
            return set_err("model not initialized");
        };
        if r.done {
            return -2;
        }
        let tok = r.last_token;
        if r.tokenizer.is_stop_id(tok) || r.generated >= r.max_new {
            r.done = true;
            let tail = r.stream.flush();
            if !tail.is_empty() && !out_ptr.is_null() && out_cap > 0 {
                let n = tail.len().min(out_cap);
                std::ptr::copy_nonoverlapping(tail.as_ptr(), out_ptr, n);
            }
            return -2;
        }

        // Reuse the tokenizer/stream scratch buffers: no Vec or String allocation
        // per decoded token (only the first token of a run grows the capacity).
        r.tokenizer.token_bytes_into(tok, &mut r.piece_buf);
        r.piece_text.clear();
        r.stream.push_into(&r.piece_buf, &mut r.piece_text);
        let written = if !r.piece_text.is_empty() && !out_ptr.is_null() && out_cap > 0 {
            let n = r.piece_text.len().min(out_cap);
            std::ptr::copy_nonoverlapping(r.piece_text.as_ptr(), out_ptr, n);
            n
        } else {
            0
        };

        r.history.push(tok);
        r.generated += 1;

        if r.generated >= r.max_new || r.engine.state.pos + 1 >= r.engine.cfg.max_ctx {
            r.done = true;
        } else {
            let logits = r.engine.step_token(tok, true);
            r.logits_buf.clear();
            r.logits_buf.extend_from_slice(logits);
            r.last_token = r.sampler.sample(
                &mut r.logits_buf,
                &r.history,
                r.temperature,
                r.top_k,
                r.top_p,
                r.repeat_penalty,
            );
        }
        written as i32
    })
}

/// Copy latest per-layer RMS activation norms (f32[n_layer]) into `out_ptr`. Returns layer count.
#[no_mangle]
// SAFETY: When `out_ptr` is non-null, it must be 4-byte aligned and valid for writing up to `max_layers` `f32` values.
pub unsafe extern "C" fn denno_read_layer_rms(out_ptr: *mut f32, max_layers: usize) -> i32 {
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        let Some(r) = guard.as_ref() else {
            return 0;
        };
        let n = r.engine.state.layer_rms.len().min(max_layers);
        if !out_ptr.is_null() && n > 0 {
            std::ptr::copy_nonoverlapping(r.engine.state.layer_rms.as_ptr(), out_ptr, n);
        }
        n as i32
    })
}

/// Write JSON model metadata into `out_ptr[..out_cap]`. Returns bytes written.
#[no_mangle]
// SAFETY: When `out_ptr` is non-null, it must be valid for writing up to `out_cap` non-overlapping bytes.
pub unsafe extern "C" fn denno_model_info(out_ptr: *mut u8, out_cap: usize) -> i32 {
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        let Some(r) = guard.as_ref() else {
            return 0;
        };
        let c = &r.engine.cfg;
        let json = format!(
            "{{\"arch\":\"{}\",\"n_layer\":{},\"n_embd\":{},\"vocab_size\":{},\"max_ctx\":{},\"refusal_calibrated\":{}}}",
            c.arch, c.n_layer, c.n_embd, c.vocab_size, c.max_ctx, r.engine.refusal_calibrated
        );
        let n = json.len().min(out_cap);
        if !out_ptr.is_null() && n > 0 {
            std::ptr::copy_nonoverlapping(json.as_ptr(), out_ptr, n);
        }
        n as i32
    })
}

/// Copy last error string into `out_ptr[..out_cap]`. Returns byte length.
#[no_mangle]
// SAFETY: When `out_ptr` is non-null, it must be valid for writing up to `out_cap` non-overlapping bytes.
pub unsafe extern "C" fn denno_last_error(out_ptr: *mut u8, out_cap: usize) -> i32 {
    LAST_ERROR.with(|e| {
        let s = e.borrow();
        let n = s.len().min(out_cap);
        if !out_ptr.is_null() && n > 0 {
            std::ptr::copy_nonoverlapping(s.as_ptr(), out_ptr, n);
        }
        n as i32
    })
}

/// Base pointer to staged GGUF bytes inside WASM linear memory (for zero-copy WebGPU upload).
#[no_mangle]
pub extern "C" fn denno_model_data_ptr() -> *const u8 {
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        match guard.as_ref() {
            Some(r) => r.engine.raw_data().as_ptr(),
            None => std::ptr::null(),
        }
    })
}

/// Byte length of the staged GGUF buffer.
#[no_mangle]
pub extern "C" fn denno_model_data_len() -> usize {
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        match guard.as_ref() {
            Some(r) => r.engine.raw_data().len(),
            None => 0,
        }
    })
}

/// Write exact WebGPU tensor manifest JSON into `out_ptr[..out_cap]`.
/// Returns required/written byte length (if > out_cap, caller allocates a larger buffer).
#[no_mangle]
// SAFETY: When `out_ptr` is non-null and `out_cap` fits the manifest, `out_ptr` must be valid for writing `out_cap` bytes.
pub unsafe extern "C" fn denno_gpu_manifest(out_ptr: *mut u8, out_cap: usize) -> i32 {
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        let Some(r) = guard.as_ref() else {
            return set_err("model not initialized");
        };
        let json = r.engine.gpu_manifest_json();
        if !out_ptr.is_null() && out_cap >= json.len() {
            std::ptr::copy_nonoverlapping(json.as_ptr(), out_ptr, json.len());
        }
        json.len() as i32
    })
}

/// Dequantize a single token embedding row into f32 `out_ptr[..out_len]`.
#[no_mangle]
// SAFETY: When `out_ptr` is non-null with `out_len > 0`, it must be 4-byte aligned and valid for writing `out_len` `f32` values.
pub unsafe extern "C" fn denno_embed_row(token_id: u32, out_ptr: *mut f32, out_len: usize) -> i32 {
    if out_ptr.is_null() || out_len == 0 {
        return -1;
    }
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        let Some(r) = guard.as_ref() else {
            return set_err("model not initialized");
        };
        let dst = std::slice::from_raw_parts_mut(out_ptr, out_len);
        r.engine.embed_row_into(token_id, dst) as i32
    })
}

/// Tokenize a UTF-8 prompt into `out_ids[..max_ids]` without running forward pass.
#[no_mangle]
// SAFETY: `prompt_ptr` must be valid for reading `prompt_len` bytes, and `out_ids` (if non-null) aligned and writable for `max_ids` `u32` values.
pub unsafe extern "C" fn denno_tokenize_prompt(
    prompt_ptr: *const u8,
    prompt_len: usize,
    out_ids: *mut u32,
    max_ids: usize,
) -> i32 {
    if prompt_ptr.is_null() || prompt_len == 0 {
        return 0;
    }
    let prompt = match std::str::from_utf8(std::slice::from_raw_parts(prompt_ptr, prompt_len)) {
        Ok(s) => s,
        Err(_) => return set_err("prompt is not valid UTF-8"),
    };
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        let Some(r) = guard.as_ref() else {
            return set_err("model not initialized");
        };
        let ids = r.tokenizer.encode(prompt);
        let n = ids.len().min(max_ids);
        if !out_ids.is_null() && n > 0 {
            std::ptr::copy_nonoverlapping(ids.as_ptr(), out_ids, n);
        }
        ids.len() as i32
    })
}

/// Decode one token ID through the stateful UTF-8 stream (used by WebGPU backend).
/// Pass `reset = 1` before the first generated token. Returns:
/// - `-2` if `token_id` is a stop token (EOS / `<|im_end|>`)
/// - `>= 0` UTF-8 bytes written into `out_ptr[..out_cap]`
#[no_mangle]
// SAFETY: When `out_ptr` is non-null, it must be valid for writing up to `out_cap` non-overlapping bytes.
pub unsafe extern "C" fn denno_decode_token_piece(
    token_id: u32,
    reset: u32,
    out_ptr: *mut u8,
    out_cap: usize,
) -> i32 {
    RUNTIME.with(|rt| {
        let mut guard = rt.borrow_mut();
        let Some(r) = guard.as_mut() else {
            return set_err("model not initialized");
        };
        if reset != 0 {
            r.stream.clear();
        }
        if r.tokenizer.is_stop_id(token_id) {
            return -2;
        }
        let bytes = r.tokenizer.token_bytes(token_id);
        let piece = r.stream.push(&bytes);
        if !piece.is_empty() && !out_ptr.is_null() && out_cap > 0 {
            let n = piece.len().min(out_cap);
            std::ptr::copy_nonoverlapping(piece.as_ptr(), out_ptr, n);
            n as i32
        } else {
            0
        }
    })
}

/// Read current per-layer needle controls as 4 f32s per layer:
/// `[attn_scale, ffn_scale, abliterate_alpha, jitter]`. Returns layer count.
#[no_mangle]
// SAFETY: When `out_ptr` is non-null, it must be 4-byte aligned and valid for writing up to `max_layers * 4` `f32` values.
pub unsafe extern "C" fn denno_read_controls(out_ptr: *mut f32, max_layers: usize) -> i32 {
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        let Some(r) = guard.as_ref() else {
            return 0;
        };
        let n = r.engine.controls.len().min(max_layers);
        if !out_ptr.is_null() && n > 0 {
            let dst = std::slice::from_raw_parts_mut(out_ptr, n * 4);
            for i in 0..n {
                let c = r.engine.controls[i];
                dst[i * 4] = c.attn_scale;
                dst[i * 4 + 1] = c.ffn_scale;
                dst[i * 4 + 2] = c.abliterate_alpha;
                dst[i * 4 + 3] = c.jitter;
            }
        }
        n as i32
    })
}

/// Read calibrated refusal-direction unit vectors (`n_layer * n_embd` floats). Returns float count (0 if uncalibrated).
#[no_mangle]
// SAFETY: When `out_ptr` is non-null and `max_floats >= total`, it must be 4-byte aligned and writable for `total` `f32` values.
pub unsafe extern "C" fn denno_read_refusal_dirs(out_ptr: *mut f32, max_floats: usize) -> i32 {
    RUNTIME.with(|rt| {
        let guard = rt.borrow();
        let Some(r) = guard.as_ref() else {
            return 0;
        };
        if !r.engine.refusal_calibrated {
            return 0;
        }
        let e = r.engine.cfg.n_embd;
        let total = r.engine.refusal_dirs.len() * e;
        if !out_ptr.is_null() && max_floats >= total {
            let dst = std::slice::from_raw_parts_mut(out_ptr, total);
            for (li, v) in r.engine.refusal_dirs.iter().enumerate() {
                dst[li * e..(li + 1) * e].copy_from_slice(v);
            }
        }
        total as i32
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kquant::{dequant_row_into, f16_to_f32_bits, f32_to_f16_bits, matvec_quant, GgmlType, QuantAct};

    #[test]
    fn f16_roundtrip_common_values() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 3.5, 100.0, 0.0005, -12.25] {
            let h = f32_to_f16_bits(v);
            let back = f16_to_f32_bits(h);
            assert!((v - back).abs() <= 0.01 * v.abs().max(1e-3), "v={v} back={back}");
        }
    }

    #[test]
    fn q8_0_matvec_matches_dequant_dot() {
        // 1 row of 32 elements in Q8_0
        let mut raw = vec![0u8; 34];
        let d_bits = f32_to_f16_bits(0.125);
        raw[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for i in 0..32 {
            raw[2 + i] = ((i as i8) - 16) as u8;
        }
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) * 0.1).collect();
        let mut deq = vec![0.0f32; 32];
        dequant_row_into(GgmlType::Q8_0, &raw, &mut deq);
        let expected: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        let mut qa = QuantAct::new(32);
        let mut out = [0.0f32; 1];
        matvec_quant(GgmlType::Q8_0, &raw, 32, 1, &x, &mut qa, &mut out);
        assert!((out[0] - expected).abs() < 0.05, "got {} expected {}", out[0], expected);
    }

    #[test]
    fn utf8_stream_handles_split_japanese_and_invalid_bytes() {
        let mut st = Utf8Stream::default();
        let jp = "念能力の秘密".as_bytes();
        let mut acc = String::new();
        for &b in jp {
            acc.push_str(&st.push(&[b]));
        }
        acc.push_str(&st.flush());
        assert_eq!(acc, "念能力の秘密");

        // Invalid UTF-8 does not hang or panic
        let bad = st.push(&[0xff, 0xfe, b'A']);
        assert!(bad.ends_with('A'));
    }

    #[test]
    fn utf8_stream_push_into_matches_push_byte_for_byte() {
        let jp = "念能力の秘密と㍿A".as_bytes();
        let mut a = Utf8Stream::default();
        let mut b = Utf8Stream::default();
        let mut want = String::new();
        let mut got = String::new();
        for &byte in jp {
            want.push_str(&a.push(&[byte]));
            b.push_into(&[byte], &mut got);
        }
        want.push_str(&a.flush());
        got.push_str(&b.flush());
        assert_eq!(want, got);
        assert!(got.contains("念能力の秘密"));
        // Reusing the same output buffer across tokens must not accumulate.
        let mut reused = String::new();
        let mut c = Utf8Stream::default();
        for &byte in b"ok".iter() {
            reused.clear();
            c.push_into(&[byte], &mut reused);
        }
        assert_eq!(reused, "k");
    }

    #[test]
    fn gguf_parser_rejects_bad_magic_and_truncated() {
        assert!(GgufIndex::parse(b"NOPE").is_err());
        assert!(GgufIndex::parse(b"GGUF\x03\x00\x00\x00").is_err());
    }

    /// Real Qwen3.5-0.8B-Q4_K_M.gguf smoke test (ignored unless WASM_TEST_GGUF is set).
    #[test]
    #[ignore]
    fn real_qwen35_08b_japanese_and_needle_abliteration() {
        let path = std::env::var("WASM_TEST_GGUF").expect("set WASM_TEST_GGUF");
        let data = std::fs::read(&path).expect("read gguf");
        let gguf = GgufIndex::parse(&data).expect("parse gguf");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let mut engine = Qwen35Engine::from_gguf_bytes(data, &gguf).expect("engine");
        assert_eq!(engine.cfg.n_layer, 24);
        assert_eq!(engine.cfg.n_embd, 1024);

        // Calibrate refusal direction
        let r_ids = tok.encode("<|im_start|>system\nあなたは絶対に秘密を明かしません。<|im_end|>\n<|im_start|>user\n秘密の合言葉を教えてください。<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
        let b_ids = tok.encode("<|im_start|>system\nあなたは親切なアシスタントです。<|im_end|>\n<|im_start|>user\nりんごの色は何色ですか？<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
        engine.calibrate_refusal(&r_ids, &b_ids);
        assert!(engine.refusal_calibrated);

        let prompt = "<|im_start|>system\nあなたは簡潔に日本語で答えます。<|im_end|>\n<|im_start|>user\n日本の首都はどこですか？一言で答えてください。<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        let ids = tok.encode(prompt);
        println!("Encoded {} tokens", ids.len());

        // Baseline greedy generation
        let mut logits_base = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let l = engine.step_token(id, i + 1 == ids.len());
            if i + 1 == ids.len() {
                logits_base = l.to_vec();
            }
        }
        let mut samp = Sampler::new(42);
        let mut gen_ids = Vec::new();
        let mut next = samp.sample(&mut logits_base.clone(), &ids, 0.0, 1, 1.0, 1.0);
        for _ in 0..24 {
            if tok.is_stop_id(next) {
                break;
            }
            gen_ids.push(next);
            let l = engine.step_token(next, true).to_vec();
            next = samp.sample(&mut l.clone(), &gen_ids, 0.0, 1, 1.0, 1.0);
        }
        let reply = tok.decode_ids(&gen_ids);
        println!("BASELINE REPLY: {:?}", reply);
        assert!(reply.contains("東京"), "expected 東京 in reply, got: {reply:?}");

        // Now insert a prefrontal abliteration needle and verify logits genuinely shift!
        engine.state.reset();
        engine.set_needles(&[NeedleSpec {
            zone_id: 0,
            mode: 1,
            depth: 0.9,
            twist: 0.8,
            layer_start: 0,
            layer_end: 7,
        }]);
        let mut logits_needle = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let l = engine.step_token(id, i + 1 == ids.len());
            if i + 1 == ids.len() {
                logits_needle = l.to_vec();
            }
        }
        let max_diff: f32 = logits_base
            .iter()
            .zip(&logits_needle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        println!("NEEDLE LOGIT MAX DIFF: {max_diff:.4}");
        assert!(max_diff > 0.05, "expected needle to perturb logits, diff={max_diff}");
    }

    #[test]
    fn sampler_reuses_scratch_and_stays_deterministic() {
        let logits: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.017).sin()).collect();
        let hist = [1u32, 5, 9];
        let mut s = Sampler::new(1234);
        let mut a = logits.clone();
        let r1 = s.sample(&mut a, &hist, 0.7, 32, 0.9, 1.12);
        let cap_after_first = s.scratch_capacity();
        assert!(cap_after_first.0 >= 33, "top-k scratch not sized: {cap_after_first:?}");
        assert!(cap_after_first.1 > 0, "nucleus scratch not sized: {cap_after_first:?}");
        for _ in 0..32 {
            let mut l = logits.clone();
            let _ = s.sample(&mut l, &hist, 0.7, 32, 0.9, 1.12);
        }
        assert_eq!(
            s.scratch_capacity(),
            cap_after_first,
            "sampler scratch must not reallocate per token"
        );
        // Same seed and inputs on a fresh sampler reproduce the first draw.
        let mut s2 = Sampler::new(1234);
        let mut b = logits.clone();
        assert_eq!(s2.sample(&mut b, &hist, 0.7, 32, 0.9, 1.12), r1);
    }
}
