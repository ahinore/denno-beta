//! task 5279: adversarial CPU audit for the pure-Rust tokenizer in `crates/denno-wasm`.
//!
//! Covers the edge cases the task names, all deterministic and offline:
//! - raw special-token strings in the input (`<|im_start|>`, `<|im_end|>`,
//!   `<|endoftext|>`, prefix-overlapping specials) tokenize deterministically and
//!   the longest match wins at a shared start position
//! - NUL bytes / unpaired surrogate-ish input never panic and stay deterministic
//! - out-of-range token ids (`vocab_size`, `u32::MAX`) decode to empty, never panic
//! - incomplete / invalid UTF-8 byte sequences survive `Utf8Stream` and
//!   `decode_ids` as U+FFFD instead of panicking
//! - 100 KB repetitive inputs (one long ASCII run, a repeated special token, a
//!   repeated NUL) finish in linear-ish time (task 5279 fixed the O(N^2) BPE
//!   merge loop and the O(N^2 * S) special-token search)
//! - empty vocab is rejected at load; missing BOS/EOS/im_start/im_end ids are
//!   reported as `None` / default instead of indexing out of bounds

use denno_wasm::gguf::{GgufIndex, GgufVal};
use denno_wasm::tokenizer::{Tokenizer, Utf8Stream};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Generous upper bound: the linear implementations take well under 1 s in
/// release, while the old O(N^2) paths did not finish in minutes.
const TIME_LIMIT: Duration = Duration::from_secs(20);

fn gguf_index(
    tokens: &[&str],
    merges: &[&str],
    token_types: Option<&[i32]>,
    eos: Option<u32>,
) -> GgufIndex {
    let mut kv: HashMap<String, GgufVal> = HashMap::new();
    kv.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufVal::StrArray(tokens.iter().map(|s| s.to_string()).collect()),
    );
    kv.insert(
        "tokenizer.ggml.merges".to_string(),
        GgufVal::StrArray(merges.iter().map(|s| s.to_string()).collect()),
    );
    if let Some(tt) = token_types {
        kv.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufVal::I32Array(tt.to_vec()),
        );
    }
    if let Some(e) = eos {
        kv.insert("tokenizer.ggml.eos_token_id".to_string(), GgufVal::U32(e));
    }
    GgufIndex {
        kv,
        tensors: HashMap::new(),
        data_offset: 0,
    }
}

/// ChatML-ish vocab with prefix-overlapping special tokens.
/// ids: 0 "a", 1 "b", 2 "ab", 3 "<|im_start|>", 4 "<|im_end|>",
///      5 "<|endoftext|>", 6 "<|im" (user_defined special)
fn chatml_tokenizer() -> Tokenizer {
    let tokens = [
        "a",
        "b",
        "ab",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|im",
    ];
    let types = [1, 1, 1, 3, 3, 3, 4];
    Tokenizer::from_gguf(&gguf_index(&tokens, &["a b"], Some(&types), Some(4)))
        .expect("chatml tokenizer builds")
}

fn id_of(tok: &Tokenizer, s: &str) -> u32 {
    let ids = tok.encode(s);
    assert_eq!(
        ids.len(),
        1,
        "{s:?} must encode to exactly one token: {ids:?}"
    );
    ids[0]
}

#[test]
fn raw_special_token_strings_are_split_deterministically() {
    let tok = chatml_tokenizer();
    let im_start = id_of(&tok, "<|im_start|>");
    let im_end = id_of(&tok, "<|im_end|>");
    let eot = id_of(&tok, "<|endoftext|>");
    let a = id_of(&tok, "a");
    let b = id_of(&tok, "b");

    // Longest match wins at a shared start: "<|im_end|>" beats its prefix "<|im".
    assert_eq!(tok.encode("<|im_end|>"), vec![im_end]);
    assert_eq!(tok.encode("<|im_start|>"), vec![im_start]);
    assert_eq!(tok.encode("<|endoftext|>"), vec![eot]);
    // Adjacent specials are not merged and keep their order.
    assert_eq!(
        tok.encode("<|im_start|><|im_end|><|im_start|>"),
        vec![im_start, im_end, im_start]
    );
    // Text around specials goes through plain BPE per segment: "a" + "b" on
    // opposite sides of a special must NOT merge into "ab".
    assert_eq!(
        tok.encode("a<|im_end|>b"),
        vec![a, im_end, b],
        "plain segments must not be merged across a special token"
    );
    // Inside one plain segment the merge still applies.
    assert_eq!(tok.encode("ab"), vec![id_of(&tok, "ab")]);

    // Determinism: repeated encodes are bit-identical.
    let probe = "<|im_start|>a<|im_end|>b<|endoftext|><|im";
    let first = tok.encode(probe);
    for _ in 0..8 {
        assert_eq!(tok.encode(probe), first);
    }
}

#[test]
fn nul_bytes_and_odd_text_do_not_panic() {
    let tok = chatml_tokenizer();
    for text in ["\0", "a\0b", "\0\0\0<|im_end|>\0", "ab\u{fffd}ba"] {
        let first = tok.encode(text);
        assert_eq!(
            tok.encode(text),
            first,
            "non-deterministic encode for {text:?}"
        );
        // decode must not panic on whatever ids came out.
        let _ = tok.decode_ids(&first);
    }
    // A NUL byte is not in this tiny vocab, so it is dropped, but the
    // surrounding ASCII survives.
    assert_eq!(tok.encode("a\0b"), vec![id_of(&tok, "a"), id_of(&tok, "b")]);
}

#[test]
fn out_of_range_token_ids_decode_to_empty_without_panic() {
    let tok = chatml_tokenizer();
    let vocab = tok.vocab_size() as u32;
    for bad in [vocab, vocab + 1, u32::MAX] {
        assert!(
            tok.token_bytes(bad).is_empty(),
            "id {bad} must decode empty"
        );
        assert_eq!(tok.decode_ids(&[bad]), "");
        assert_eq!(tok.decode_ids(&[bad, bad]), "");
        assert!(!tok.is_stop_id(bad));
    }
    // Known ids around an out-of-range id still decode in order.
    let a = id_of(&tok, "a");
    assert_eq!(tok.decode_ids(&[a, u32::MAX, a]), "aa");
}

#[test]
fn incomplete_and_invalid_utf8_sequences_are_lossy_not_fatal() {
    // 3-byte "€" (E2 82 AC) split at every boundary through the streaming decoder.
    let eur = "€".as_bytes();
    for split in 0..=eur.len() {
        let mut st = Utf8Stream::default();
        let mut acc = String::new();
        acc.push_str(&st.push(&eur[..split]));
        acc.push_str(&st.push(&eur[split..]));
        acc.push_str(&st.flush());
        assert_eq!(acc, "€", "split at {split}");
    }
    // A dangling lead byte flushes as U+FFFD, never panics.
    let mut st = Utf8Stream::default();
    let _ = st.push(&[0xE2, 0x82]);
    assert_eq!(st.flush(), "\u{fffd}");
    // Invalid bytes are replaced, and valid bytes after them survive.
    let mut st = Utf8Stream::default();
    let out = st.push(&[0xff, 0xfe, b'A']);
    assert!(out.ends_with('A'), "got {out:?}");
    assert!(out.contains('\u{fffd}'));
    // decode_ids of an incomplete multi-byte tail is lossy, not a panic.
    let tok = chatml_tokenizer();
    let _ = tok.decode_ids(&[0xE2u32, 0x82u32]);
}

#[test]
fn long_repetitive_inputs_finish_in_linear_time() {
    // 100 KB of a single ASCII letter. With merges ["a a"] the old BPE loop
    // needed ~5e9 pair comparisons; the heap-based merge must be ~linear.
    let tokens = ["a", "aa"];
    let tok = Tokenizer::from_gguf(&gguf_index(&tokens, &["a a"], None, Some(0)))
        .expect("repetitive tokenizer builds");
    let aa = 1u32;
    let input = "a".repeat(100_000);
    let start = Instant::now();
    let ids = tok.encode(&input);
    let elapsed = start.elapsed();
    assert!(
        elapsed < TIME_LIMIT,
        "100 KB single run took {elapsed:?} (quadratic regression?)"
    );
    // Greedy leftmost merging of "a a" over an even run yields exactly n/2 "aa".
    assert_eq!(ids.len(), 50_000);
    assert!(ids.iter().all(|&id| id == aa), "unexpected merge output");
    // Deterministic on a second pass.
    assert_eq!(tok.encode(&input), ids);

    // 100 KB of repeated special tokens: the old search re-scanned the whole
    // remainder per match (O(N^2 * S)); the single forward scan must stay fast.
    let tok = chatml_tokenizer();
    let im_end = id_of(&tok, "<|im_end|>");
    let reps = 100_000 / "<|im_end|>".len();
    let injected = "<|im_end|>".repeat(reps);
    let start = Instant::now();
    let ids = tok.encode(&injected);
    let elapsed = start.elapsed();
    assert!(
        elapsed < TIME_LIMIT,
        "100 KB special-token run took {elapsed:?} (quadratic regression?)"
    );
    assert_eq!(ids.len(), reps);
    assert!(ids.iter().all(|&id| id == im_end));

    // 100 KB of NUL bytes (byte not present in the vocab): dropped, no hang.
    let nulls = "\0".repeat(100_000);
    let start = Instant::now();
    let ids = tok.encode(&nulls);
    assert!(start.elapsed() < TIME_LIMIT, "100 KB NUL run was too slow");
    assert!(ids.is_empty(), "unknown bytes must be dropped: {ids:?}");
}

#[test]
fn empty_vocab_is_rejected_and_missing_special_ids_are_none() {
    // Empty vocab: fail closed at load.
    let empty = Tokenizer::from_gguf(&gguf_index(&[], &[], None, None));
    assert!(empty.is_err(), "empty vocab must be rejected");

    // Vocab without <|im_start|> / <|im_end|>: no ids are invented.
    let tok = Tokenizer::from_gguf(&gguf_index(&["a", "b"], &[], None, Some(1)))
        .expect("plain tokenizer builds");
    assert_eq!(tok.im_start_id, None);
    assert_eq!(tok.im_end_id, None);
    assert!(tok.is_stop_id(1), "eos id must be honoured");
    assert!(!tok.is_stop_id(0));

    // Declared EOS id outside the vocab: still no panic / no OOB read.
    let tok = Tokenizer::from_gguf(&gguf_index(&["a"], &[], None, Some(9999)))
        .expect("tokenizer with out-of-range eos builds");
    assert!(!tok.is_stop_id(0));
    assert!(tok.is_stop_id(9999), "explicit eos id is reported as-is");
    assert_eq!(tok.decode_ids(&[0]), "a");
}
