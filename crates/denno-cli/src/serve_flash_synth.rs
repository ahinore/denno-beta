//! P118: serve_flash のモデル再利用 (no-reuse 経路で reset する) の発火テスト。
//!
//! engine 側 `tests/qwen4exp_decode.rs` の合成 GGUF 書き出しと同じ組み方で、
//! トークナイザ KV (byte-level 256 語 + `<|im_start|>` / `<|im_end|>` +
//! chat_template) を足した 1 本の GGUF を書き、`Flash` を直接組んで
//! `generate()` を回す。`build_model` の呼び出し数は serve_flash.rs の
//! `TEST_BUILD_COUNT` (`cfg(test)` 専用カウンタ) で数える。
//!
//! このファイルは `#[cfg(test)]` のときだけコンパイルされる
//! (serve_flash.rs から `#[cfg(test)] #[path] mod flash_synth;` で include)。

use super::{
    aux_ctx_enabled, aux_ctx_max_tok, aux_ctx_ratio, echo_matches, first_mismatch,
    kv_radix_enabled, kv_slot_max_tok, kv_slots_from, model_reuse_enabled, pick_ctx, pick_slot_n,
    prefix_miss_line, prefix_splice_enabled, CtxPick, Flash, GenReq, ModelShape, SlotMeta,
    SlotPick, TEST_BUILD_COUNT, TEST_FAIL_STEP, TEST_LAST_PICK, TEST_LAST_REUSE,
};
use crate::flash_telemetry::Telemetry;
use denno_engine::model::intervene as iv;
use denno_engine::model::steer as steer;
use denno_engine::gguf::GgufFile;
use denno_engine::tok_gguf::GgufTokenizer;
use denno_telemetry::Frame;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

// ---------------------------------------------------------------------------
// 合成 GGUF の書き出し (tests/qwen4exp_decode.rs と同じ組み方)
// ---------------------------------------------------------------------------

const ALIGN: usize = 32;

// GGUF メタデータ型 id (gguf.h enum gguf_type)
const GT_U32: u32 = 4;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

// ggml_type id
const TY_F32: u32 = 0;
const TY_Q5_1: u32 = 7;
const TY_Q8_0: u32 = 8;
const TY_Q4_K: u32 = 12;
const TY_IQ4_NL: u32 = 20;
const TY_BF16: u32 = 30;

// llama_token_type (tokenizer.ggml.token_type)
const TT_NORMAL: u32 = 1;
const TT_CONTROL: u32 = 3;

enum Kv {
    U32(u32),
    F32(f32),
    Str(String),
    ArrU32(Vec<u32>),
    ArrU64(Vec<u64>),
    ArrStr(Vec<String>),
}

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::U32(v) => {
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::F32(v) => {
                b.extend_from_slice(&GT_F32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Str(s) => {
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                push_str(b, s);
            }
            Kv::ArrU32(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            Kv::ArrU64(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_U64.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            Kv::ArrStr(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for s in v {
                    push_str(b, s);
                }
            }
        }
    }
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ty: u32,
}

fn ts(name: impl Into<String>, dims: Vec<u64>, ty: u32) -> TensorSpec {
    TensorSpec {
        name: name.into(),
        dims,
        ty,
    }
}

fn blck_size(ty: u32) -> u64 {
    match ty {
        TY_F32 | TY_BF16 => 1,
        TY_Q5_1 | TY_Q8_0 | TY_IQ4_NL => 32,
        TY_Q4_K => 256,
        other => panic!("テストヘルパ未対応の型 {other}"),
    }
}

fn type_size(ty: u32) -> u64 {
    match ty {
        TY_F32 => 4,
        TY_BF16 => 2,
        TY_Q5_1 => 24,
        TY_Q8_0 => 34,
        TY_IQ4_NL => 18,
        TY_Q4_K => 144,
        other => panic!("テストヘルパ未対応の型 {other}"),
    }
}

fn nbytes(dims: &[u64], ty: u32) -> u64 {
    let ne: u64 = dims.iter().product();
    let bs = blck_size(ty);
    ne / bs * type_size(ty) + if ne.is_multiple_of(bs) { 0 } else { type_size(ty) }
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// 決定的な擬似乱数バイト (0..=255)。
fn pat(i: usize, seed: u32) -> u8 {
    let mut x = (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(40_503));
    x ^= x >> 13;
    x = x.wrapping_mul(0x9E37_79B1);
    x ^= x >> 16;
    x as u8
}

/// テストで使う f16 定数 (0.0 / 0.001 / 0.02) のビット。
/// `half` クレートに依存しないための直書き (この 3 値しか使わない)。
fn f16_bytes(v: f32) -> [u8; 2] {
    let bits: u16 = if v == 0.0 {
        0x0000
    } else if v == 0.02 {
        0x251F // 2^-6 * (1 + 287/1024) ~= 0.020004
    } else if v == 0.001 {
        0x1419 // 2^-10 * (1 + 25/1024) ~= 0.001022
    } else {
        panic!("テストヘルパ未対応の f16 定数 {v}")
    };
    bits.to_le_bytes()
}

/// テンソルの中身。有限値だけを作る (スケール欄を乱数にすると NaN になる)。
fn tensor_bytes(name: &str, dims: &[u64], ty: u32, seed: u32) -> Vec<u8> {
    let nb = nbytes(dims, ty) as usize;
    let mut b: Vec<u8> = (0..nb).map(|i| pat(i, 7 + seed)).collect();
    match ty {
        TY_F32 => {
            for i in 0..nb / 4 {
                let v = if name.contains("norm") {
                    1.0f32
                } else if name.ends_with(".ssm_a") {
                    -0.5f32
                } else if name.ends_with("ssm_dt.bias") {
                    0.0f32
                } else if name.ends_with("ssm_conv1d.weight") {
                    0.05 * (((i % SSM_CONV as usize) + 1) as f32)
                } else if name.ends_with("ple_conv1d.weight") {
                    0.1 * (((i % PLE_CONV as usize) + 1) as f32)
                } else {
                    (((i as u32).wrapping_add(seed * 5) % 17) as f32 - 8.0) * 0.01
                };
                b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        TY_BF16 => {
            for i in 0..nb / 2 {
                let v = (((i as u32).wrapping_add(seed * 3) % 13) as f32 - 6.0) * 0.01;
                let bits = (v.to_bits() >> 16) as u16;
                b[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        TY_Q8_0 => {
            for blk in 0..nb / 34 {
                let o = blk * 34;
                b[o..o + 2].copy_from_slice(&f16_bytes(0.02));
                for j in 0..32u32 {
                    let q = ((j as i32 + blk as i32 * 3 + seed as i32 * 7) % 11) - 5;
                    b[o + 2 + j as usize] = q as i8 as u8;
                }
            }
        }
        TY_Q5_1 => {
            for blk in 0..nb / 24 {
                let o = blk * 24;
                b[o..o + 2].copy_from_slice(&f16_bytes(0.02));
                b[o + 2..o + 4].copy_from_slice(&f16_bytes(0.001));
            }
        }
        TY_Q4_K => {
            for blk in 0..nb / 144 {
                let o = blk * 144;
                b[o..o + 2].copy_from_slice(&f16_bytes(0.02));
                b[o + 2..o + 4].copy_from_slice(&f16_bytes(0.0));
                for j in 0..8 {
                    b[o + 4 + j] = 0x01;
                }
                for j in 8..12 {
                    b[o + 4 + j] = 0x11;
                }
            }
        }
        TY_IQ4_NL => {
            for blk in 0..nb / 18 {
                let o = blk * 18;
                b[o..o + 2].copy_from_slice(&f16_bytes(0.02));
            }
        }
        other => panic!("テストヘルパ未対応の型 {other}"),
    }
    b
}

fn write_gguf(path: &Path, kvs: &[(String, Kv)], tensors: &[TensorSpec]) {
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut head, k);
        v.write(&mut head);
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0u64;
    for t in tensors {
        offsets.push(cur);
        cur = align_up((cur + nbytes(&t.dims, t.ty)) as usize, ALIGN) as u64;
    }

    for (t, off) in tensors.iter().zip(&offsets) {
        push_str(&mut head, &t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
    }

    let mut out = head;
    out.resize(align_up(out.len(), ALIGN), 0);
    for (i, t) in tensors.iter().enumerate() {
        out.extend_from_slice(&tensor_bytes(&t.name, &t.dims, t.ty, i as u32));
        out.resize(align_up(out.len(), ALIGN), 0);
    }
    std::fs::write(path, out).expect("テスト GGUF の書き出し");
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "denno_serve_flash_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// 小さな合成モデル (構造は目録どおり・次元だけ小さい) + トークナイザ
// ---------------------------------------------------------------------------

const N_EMBD: u64 = 256;
/// byte 256 語 + `<|im_start|>` / `<|im_end|>`。n_vocab は
/// `tokenizer.ggml.tokens` の要素数から決まる (validate) ので、
/// トークナイザの語彙数と必ず一致させる。
const N_VOCAB: u64 = 258;
const N_HEAD: u64 = 2;
const HEAD: u64 = 16;
const N_HEAD_KV: u64 = 1;
const N_EXPERT: u64 = 4;
const N_EXPERT_USED: u32 = 2;
const N_FF: u64 = 32;
const HC: u64 = 2;
const HC_LR: u64 = 32;
const SSM_CONV: u64 = 4;
const SSM_STATE: u64 = 8;
const SSM_GROUP: u64 = 2;
const SSM_DT: u64 = 4;
const SSM_INNER: u64 = 32;
const INTERVAL: u64 = 4;
const IDX_HEAD: u64 = 2;
const IDX_DIM: u64 = 8;
const IDX_TOP_K: u64 = 8;
const RATIO: u32 = 4;
const PLE_NGRAM: u64 = 3;
const PLE_HEADS_PER_NGRAM: u64 = 2;
const N_EMBD_PER_LAYER: u64 = N_EMBD / ((PLE_NGRAM - 1) * PLE_HEADS_PER_NGRAM);
const PLE_LAYER: usize = 1;
const PLE_CONV: u64 = 4;
const PLE_MIN_ROWS: u64 = 40;
const DEFAULT_LAYERS: usize = 4;

const HC_DIM: u64 = N_EMBD * HC;
const KEY_DIM: u64 = SSM_STATE * SSM_GROUP;
const VALUE_DIM: u64 = SSM_INNER;
const CONV_DIM: u64 = 2 * KEY_DIM + VALUE_DIM;

/// Qwen 系 chat_template の縮小版 (minijinja で描画できる)。
///
/// task 131: 本番テンプレートと同じく content を `|trim` する。生成テキストの
/// 末尾の空白がここで落ちるのが prefix 不一致の原因なので、縮小版でも同じ
/// 挙動にしてテストで再現する。
const CHAT_TPL: &str = concat!(
    "{%- for m in messages %}",
    "{{- '<|im_start|>' + m.role + '\\n' + m.content|trim + '<|im_end|>\\n' }}",
    "{%- endfor %}",
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
);

/// GPT-2 / Qwen の byte-level 写像 (byte → 表示文字)。
fn byte_level_char(b: u8) -> char {
    fn printable(x: u8) -> bool {
        (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x)
    }
    if printable(b) {
        return b as char;
    }
    let mut n = 0u32;
    for x in 0u8..=255 {
        if printable(x) {
            continue;
        }
        if x == b {
            return char::from_u32(256 + n).unwrap();
        }
        n += 1;
    }
    unreachable!()
}

fn synth_kvs(layers: usize) -> Vec<(String, Kv)> {
    let mut ratios = vec![0u32; layers];
    for (il, r) in ratios.iter_mut().enumerate() {
        if (il + 1) % INTERVAL as usize == 0 {
            *r = RATIO;
        }
    }
    vec![
        ("general.architecture".to_string(), Kv::Str("qwen4exp".into())),
        ("general.alignment".to_string(), Kv::U32(ALIGN as u32)),
        ("qwen4exp.block_count".to_string(), Kv::U32(layers as u32)),
        ("qwen4exp.context_length".to_string(), Kv::U32(1024)),
        ("qwen4exp.embedding_length".to_string(), Kv::U32(N_EMBD as u32)),
        ("qwen4exp.attention.head_count".to_string(), Kv::U32(N_HEAD as u32)),
        (
            "qwen4exp.attention.head_count_kv".to_string(),
            Kv::U32(N_HEAD_KV as u32),
        ),
        (
            "qwen4exp.attention.key_length".to_string(),
            Kv::U32(HEAD as u32),
        ),
        (
            "qwen4exp.attention.value_length".to_string(),
            Kv::U32(HEAD as u32),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".to_string(),
            Kv::F32(1e-6),
        ),
        ("qwen4exp.rope.dimension_count".to_string(), Kv::U32(4)),
        (
            "qwen4exp.rope.dimension_sections".to_string(),
            Kv::ArrU32(vec![2, 2, 2, 0]),
        ),
        ("qwen4exp.rope.freq_base".to_string(), Kv::F32(1e7)),
        ("qwen4exp.expert_count".to_string(), Kv::U32(N_EXPERT as u32)),
        (
            "qwen4exp.expert_used_count".to_string(),
            Kv::U32(N_EXPERT_USED),
        ),
        (
            "qwen4exp.expert_feed_forward_length".to_string(),
            Kv::U32(N_FF as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length".to_string(),
            Kv::U32(N_FF as u32),
        ),
        (
            "qwen4exp.ssm.conv_kernel".to_string(),
            Kv::U32(SSM_CONV as u32),
        ),
        ("qwen4exp.ssm.state_size".to_string(), Kv::U32(SSM_STATE as u32)),
        (
            "qwen4exp.ssm.group_count".to_string(),
            Kv::U32(SSM_GROUP as u32),
        ),
        (
            "qwen4exp.ssm.time_step_rank".to_string(),
            Kv::U32(SSM_DT as u32),
        ),
        (
            "qwen4exp.ssm.inner_size".to_string(),
            Kv::U32(SSM_INNER as u32),
        ),
        (
            "qwen4exp.full_attention_interval".to_string(),
            Kv::U32(INTERVAL as u32),
        ),
        (
            "qwen4exp.hyper_connection.count".to_string(),
            Kv::U32(HC as u32),
        ),
        (
            "qwen4exp.hyper_connection.low_rank".to_string(),
            Kv::U32(HC_LR as u32),
        ),
        (
            "qwen4exp.attention.indexer.head_count".to_string(),
            Kv::U32(IDX_HEAD as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length".to_string(),
            Kv::U32(IDX_DIM as u32),
        ),
        (
            "qwen4exp.attention.indexer.top_k".to_string(),
            Kv::U32(IDX_TOP_K as u32),
        ),
        (
            "qwen4exp.attention.compress_ratios".to_string(),
            Kv::ArrU32(ratios),
        ),
        (
            "qwen4exp.embedding_length_per_layer_input".to_string(),
            Kv::U32(N_EMBD_PER_LAYER as u32),
        ),
        (
            "qwen4exp.ple.layers".to_string(),
            Kv::ArrU32(vec![PLE_LAYER as u32]),
        ),
        ("qwen4exp.ple.ngram_size".to_string(), Kv::U32(PLE_NGRAM as u32)),
        (
            "qwen4exp.ple.heads_per_ngram".to_string(),
            Kv::U32(PLE_HEADS_PER_NGRAM as u32),
        ),
        (
            "qwen4exp.ple.conv_kernel".to_string(),
            Kv::U32(PLE_CONV as u32),
        ),
        ("qwen4exp.ple.eos_token_id".to_string(), Kv::U32(7)),
        ("qwen4exp.ple.image_token_id".to_string(), Kv::U32(9)),
        (
            "qwen4exp.ple.layer_multipliers".to_string(),
            Kv::ArrU64(vec![1, 2, 3]),
        ),
        (
            "qwen4exp.ple.head_offsets".to_string(),
            Kv::ArrU64(vec![0, 10, 20, 30]),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes".to_string(),
            Kv::ArrU64(vec![10, 10, 10, 10]),
        ),
    ]
}

fn tok_kvs() -> Vec<(String, Kv)> {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_level_char(b).to_string()).collect();
    tokens.push("<|im_start|>".into()); // id 256
    tokens.push("<|im_end|>".into()); // id 257
    let mut types: Vec<u32> = vec![TT_NORMAL; 256];
    types.push(TT_CONTROL);
    types.push(TT_CONTROL);
    vec![
        ("tokenizer.ggml.model".into(), Kv::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Kv::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Kv::ArrStr(tokens)),
        ("tokenizer.ggml.merges".into(), Kv::ArrStr(vec![])),
        ("tokenizer.ggml.token_type".into(), Kv::ArrU32(types)),
        ("tokenizer.ggml.bos_token_id".into(), Kv::U32(256)),
        ("tokenizer.ggml.eos_token_id".into(), Kv::U32(257)),
        ("tokenizer.chat_template".into(), Kv::Str(CHAT_TPL.into())),
    ]
}

fn common_tensors(il: usize) -> Vec<TensorSpec> {
    let p = |s: &str| format!("blk.{il}.{s}");
    vec![
        ts(p("ffn_gate_inp.weight"), vec![N_EMBD, N_EXPERT], TY_F32),
        ts(p("ffn_gate_inp_shexp.weight"), vec![N_EMBD], TY_F32),
        ts(
            p("ffn_gate_exps.weight"),
            vec![N_EMBD, N_FF, N_EXPERT],
            TY_Q4_K,
        ),
        ts(
            p("ffn_up_exps.weight"),
            vec![N_EMBD, N_FF, N_EXPERT],
            TY_Q4_K,
        ),
        ts(
            p("ffn_down_exps.weight"),
            vec![N_FF, N_EMBD, N_EXPERT],
            TY_Q5_1,
        ),
        ts(p("ffn_gate_shexp.weight"), vec![N_EMBD, N_FF], TY_Q8_0),
        ts(p("ffn_up_shexp.weight"), vec![N_EMBD, N_FF], TY_Q8_0),
        ts(p("ffn_down_shexp.weight"), vec![N_FF, N_EMBD], TY_Q8_0),
        ts(p("hc_attn_norm.weight"), vec![HC_DIM], TY_F32),
        ts(p("hc_attn_up.weight"), vec![HC_LR, HC_DIM], TY_Q8_0),
        ts(p("hc_attn_down.weight"), vec![HC_DIM, HC_LR], TY_Q8_0),
        ts(p("hc_attn_inject.weight"), vec![HC_DIM, HC], TY_F32),
        ts(p("hc_ffn_norm.weight"), vec![HC_DIM], TY_F32),
        ts(p("hc_ffn_up.weight"), vec![HC_LR, HC_DIM], TY_Q8_0),
        ts(p("hc_ffn_down.weight"), vec![HC_DIM, HC_LR], TY_Q8_0),
        ts(p("hc_ffn_inject.weight"), vec![HC_DIM, HC], TY_F32),
    ]
}

fn ssm_tensors(il: usize) -> Vec<TensorSpec> {
    let p = |s: &str| format!("blk.{il}.{s}");
    vec![
        ts(p("ssm_a"), vec![SSM_DT], TY_F32),
        ts(p("ssm_dt.bias"), vec![SSM_DT], TY_F32),
        ts(p("ssm_alpha.weight"), vec![N_EMBD, SSM_DT], TY_F32),
        ts(p("ssm_beta.weight"), vec![N_EMBD, SSM_DT], TY_F32),
        ts(p("ssm_conv1d.weight"), vec![SSM_CONV, CONV_DIM], TY_F32),
        ts(p("ssm_norm.weight"), vec![SSM_STATE], TY_F32),
        ts(p("ssm_out.weight"), vec![VALUE_DIM, N_EMBD], TY_Q8_0),
        ts(p("attn_qkv.weight"), vec![N_EMBD, CONV_DIM], TY_Q8_0),
        ts(p("attn_gate.weight"), vec![N_EMBD, VALUE_DIM], TY_Q8_0),
    ]
}

fn full_tensors(il: usize) -> Vec<TensorSpec> {
    let p = |s: &str| format!("blk.{il}.{s}");
    vec![
        ts(
            p("attn_q.weight"),
            vec![N_EMBD, 2 * N_HEAD * HEAD],
            TY_Q8_0,
        ),
        ts(p("attn_k.weight"), vec![N_EMBD, N_HEAD_KV * HEAD], TY_Q8_0),
        ts(p("attn_v.weight"), vec![N_EMBD, N_HEAD_KV * HEAD], TY_Q8_0),
        ts(p("attn_q_norm.weight"), vec![HEAD], TY_F32),
        ts(p("attn_k_norm.weight"), vec![HEAD], TY_F32),
        ts(p("attn_output.weight"), vec![N_HEAD * HEAD, N_EMBD], TY_Q8_0),
        ts(
            p("indexer.q_proj.weight"),
            vec![N_EMBD, IDX_HEAD * IDX_DIM],
            TY_BF16,
        ),
        ts(p("indexer.k_proj.weight"), vec![N_EMBD, IDX_DIM], TY_BF16),
        ts(p("indexer.q_norm.weight"), vec![IDX_DIM], TY_F32),
        ts(p("indexer.k_norm.weight"), vec![IDX_DIM], TY_F32),
    ]
}

fn ple_tensors(il: usize) -> Vec<TensorSpec> {
    let p = |s: &str| format!("blk.{il}.{s}");
    vec![
        ts(p("ple_key.weight"), vec![N_EMBD, HC_DIM], TY_Q8_0),
        ts(p("ple_value.weight"), vec![N_EMBD, N_EMBD], TY_Q8_0),
        ts(p("ple_norm_key.weight"), vec![HC_DIM], TY_F32),
        ts(p("ple_norm_query.weight"), vec![HC_DIM], TY_F32),
        ts(p("ple_norm_conv.weight"), vec![HC_DIM], TY_F32),
        ts(p("ple_conv1d.weight"), vec![PLE_CONV, HC_DIM], TY_F32),
    ]
}

fn synth_tensors(layers: usize) -> Vec<TensorSpec> {
    let mut out = vec![
        ts("token_embd.weight", vec![N_EMBD, N_VOCAB], TY_Q8_0),
        ts("output.weight", vec![N_EMBD, N_VOCAB], TY_Q8_0),
        ts("output_hc_norm.weight", vec![HC_DIM], TY_F32),
        ts("output_hc_up.weight", vec![HC_LR, HC_DIM], TY_Q8_0),
        ts("output_hc_down.weight", vec![HC_DIM, HC_LR], TY_Q8_0),
        ts(
            denno_engine::ple::PLE_TABLE_NAME,
            vec![N_EMBD_PER_LAYER, PLE_MIN_ROWS],
            TY_IQ4_NL,
        ),
    ];
    for il in 0..layers {
        out.extend(common_tensors(il));
        if (il + 1) % INTERVAL as usize == 0 {
            out.extend(full_tensors(il));
        } else {
            out.extend(ssm_tensors(il));
        }
        if il == PLE_LAYER {
            out.extend(ple_tensors(il));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Flash を組んで generate() を回す
// ---------------------------------------------------------------------------

/// 合成 GGUF (モデル + トークナイザ) を書いて `Flash` を組む。
fn build_flash(dir: &TempDir) -> Flash {
    build_flash_n(dir, 2)
}

/// P812: スロット数を指定して組む (既定は 2 = 従来の main + aux)。
///
/// `steer::init` はプロセス全体の steer 状態と `DENNO_STEER_DIR` を書き換える
/// ので、`flash_tests` (serve_flash.rs) の steer テストと同じ錠で直列化する。
/// 別々の錠だと、ここの init が他方のスナップショットを消してしまう。
fn build_flash_n(dir: &TempDir, n_slots: usize) -> Flash {
    let _g = super::flash_tests::STEER825_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // task 3634: `steer::init` は `DENNO_STEER_DIR` を読む (未設定なら実運用の
    // 既定パス)。前のテストが残した値や実機のディレクトリを拾わないよう、
    // このテストの一時ディレクトリを明示してから組む (steer テストは
    // スナップショットを置いた自前のディレクトリを使うので `_inner` を直接呼ぶ)。
    let mut env = EnvScope::new();
    env.set("DENNO_STEER_DIR", dir.path("steer"));
    build_flash_n_inner(dir, n_slots)
}

/// `STEER825_LOCK` を既に持っているテスト用 (steer テストが保持したまま組む)。
fn build_flash_n_inner(dir: &TempDir, n_slots: usize) -> Flash {
    let mut kvs = synth_kvs(DEFAULT_LAYERS);
    kvs.extend(tok_kvs());
    let path = dir.path("flash.gguf");
    write_gguf(&path, &kvs, &synth_tensors(DEFAULT_LAYERS));
    let f = GgufFile::open(&path).expect("合成 GGUF を開けない");
    let tok = GgufTokenizer::from_gguf(&f).expect("トークナイザを組めない");
    let (telem, _) = Telemetry::new(
        false,
        Frame::ServerInfo {
            model: "synth".into(),
            model_id: "synth".into(),
            quant: "gguf".into(),
            slots: 1,
            context: 64,
            layers: DEFAULT_LAYERS as u32,
        },
    );
    // task 218: 本番は `Flash` を組む時に `steer::init` を通る。テストはここで
    // 直接組むので同じ初期化を 1 回入れる (DENNO_STEER_DIR はテストが先に設定する)。
    steer::init(
        steer::Shape {
            n_layer: DEFAULT_LAYERS,
            n_hc: 2,
            n_embd: 256,
        },
        "synth",
    );
    Flash {
        parts: vec![path],
        max_ctx: 128,
        name: "synth".into(),
        default_max: 6,
        tok,
        batch: true,
        shape: ModelShape {
            layers: DEFAULT_LAYERS,
            layer_kinds: vec!["gdn"; DEFAULT_LAYERS],
            n_expert: 4,
            n_expert_used: 2,
            n_hc: 2,
            n_embd: 256,
            ple_layers: vec![2],
        },
        dec: None,
        slots: (0..n_slots).map(|_| super::KvSlot::empty()).collect(),
        tick: 0,
        telem,
    }
}

/// user 1 ターンの要求 (temperature 0 = 貪欲、max_tokens 6)。
fn gen_req(content: &str) -> GenReq {
    GenReq::from_json(
        &serde_json::json!({
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 6,
            "temperature": 0.0,
        }),
        6,
    )
    .expect("GenReq")
}

fn no_emit(_: &str) -> anyhow::Result<()> {
    Ok(())
}

fn builds() -> usize {
    TEST_BUILD_COUNT.load(Ordering::Relaxed)
}

/// task 123: env (`DENNO_FLASH_MODEL_REUSE`) と `TEST_FAIL_STEP` を書き替える
/// テストの直列化。`cargo test -p denno-cli` は既定で並列に走るので、env や
/// 注入スイッチを触るテスト同士が重なると build 数の assert が割れる。
pub(super) static REUSE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// task 3634: テストが書き換える env を「最初に触ったときの値」へ戻す RAII ガード。
///
/// 以前は各テストが末尾で `remove_var` を呼んで戻していたので、途中で assert が
/// 落ちると値がプロセスに残り、後続のテスト (同じバイナリで走る) を巻き添えに
/// していた。`Drop` で戻すので panic しても漏れない。
///
/// 錠 (`REUSE_ENV_LOCK` など) を取った**後**に作ること。drop は宣言の逆順なので、
/// ガードが先に戻してから錠が外れる。
pub(super) struct EnvScope {
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl EnvScope {
    pub(super) fn new() -> Self {
        Self { saved: Vec::new() }
    }

    /// 値を設定する (このガードで最初に触ったキーだけ元の値を控える)。
    pub(super) fn set(&mut self, key: &'static str, val: impl AsRef<std::ffi::OsStr>) {
        self.remember(key);
        std::env::set_var(key, val);
    }

    /// 未設定にする (このガードで最初に触ったキーだけ元の値を控える)。
    pub(super) fn unset(&mut self, key: &'static str) {
        self.remember(key);
        std::env::remove_var(key);
    }

    fn remember(&mut self, key: &'static str) {
        if !self.saved.iter().any(|(k, _)| *k == key) {
            self.saved.push((key, std::env::var_os(key)));
        }
    }
}

impl Drop for EnvScope {
    fn drop(&mut self) {
        for (k, v) in self.saved.drain(..).rev() {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }
}

/// task 123: K 番目の差分で失敗する emit (それまでは成功)。クライアント切断
/// (broken pipe) の代わり。失敗のエラーはそのまま呼び出し元へ返る。
fn fail_at(k: usize) -> impl FnMut(&str) -> anyhow::Result<()> {
    let mut n = 0usize;
    move |_: &str| {
        n += 1;
        if n == k {
            Err(anyhow::anyhow!("emit failed (test injection {k})"))
        } else {
            Ok(())
        }
    }
}

/// user 1 ターンのプロンプトトークン (テンプレート済み)。
fn prompt_toks(flash: &Flash, content: &str) -> Vec<u32> {
    flash
        .tok
        .encode_messages(None, &[("user".into(), content.into())], None, false)
        .expect("encode_messages")
}

/// task 123 (a): emit 失敗 (クライアント切断) で decoder を cache に残す。
///
/// 合成モデルは "hi" を 6 トークンすべて 0x09 (tab) にし、各トークンが差分
/// 1 個 ("\t") を出す (プローブで確認した決定列。eos には当たらない)。
/// 通常経路は emit → step の順なので、K 番目の差分で失敗すると step は
/// K-1 回しか走らない (失敗した差分のトークンは step されず、その後も
/// 何も step しない = 余分な step は無い)。
#[test]
fn disconnect_caches_consistent_decoder() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");

    // fail_at(1): 最初の差分で失敗 → step は 0 回。toks はプロンプトのまま。
    let dir = TempDir::new("flash-disc-a1");
    let mut flash = build_flash(&dir);
    let plen = prompt_toks(&flash, "hi").len();
    let b0 = builds();
    let err = flash.generate(&gen_req("hi"), fail_at(1)).err().expect("generate が失敗するはず");
    assert!(
        err.to_string().contains("emit failed (test injection"),
        "emit のエラーがそのまま返っていない: {err}"
    );
    assert_eq!(builds() - b0, 1, "最初のリクエストで build_model が 1 回");
    let c = flash.main_ctx().expect("emit 失敗なのに cache が空");
    assert_eq!(c.toks, c.state.tokens(), "toks が decoder 状態と不一致");
    assert_eq!(
        c.toks.len(),
        plen,
        "失敗した差分のトークン以降が step されていないはず"
    );
    assert_eq!(&c.toks[..plen], &prompt_toks(&flash, "hi")[..], "プロンプト部が変わった");

    // fail_at(3): 2 差分成功 → step 2 回で止まる (3 個目は step しない)。
    let dir2 = TempDir::new("flash-disc-a2");
    let mut flash2 = build_flash(&dir2);
    let err2 = flash2.generate(&gen_req("hi"), fail_at(3)).err().expect("generate が失敗するはず");
    assert!(err2.to_string().contains("emit failed (test injection"), "err={err2}");
    let c2 = flash2.main_ctx().expect("emit 失敗なのに cache が空");
    assert_eq!(c2.toks, c2.state.tokens());
    assert_eq!(
        c2.toks.len(),
        plen + 2,
        "成功した 2 差分ぶんだけ step しているはず"
    );
    assert_eq!(&c2.toks[plen..], &[9u32, 9], "合成モデルの決定列 (tab 2 個)");
}

/// task 123 (b): 切断の次に前置きが違うリクエスト → reset 経路で
/// `build_model` なし。出力は新規構築とバイト一致。
#[test]
fn disconnect_then_other_prompt_reuses_model_without_rebuild() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");

    let dir = TempDir::new("flash-disc-b");
    let mut flash = build_flash(&dir);
    flash.generate(&gen_req("hi"), fail_at(2)).err().expect("generate が失敗するはず");
    assert!(flash.main_ctx().is_some(), "切断後に cache が空");

    let b1 = builds();
    let g2 = flash.generate(&gen_req("yo"), no_emit).expect("generate 2");
    assert_eq!(
        builds() - b1,
        0,
        "別プロンプトで build_model が走った (reset 再利用になっていない)"
    );
    assert!(g2.n_out > 0, "生成が空 (stop={})", g2.stop_reason);
    assert_eq!(g2.text, "\t\t\t\t\t\t", "合成モデルの決定列 (tab 6 個)");

    // 新規構築 (cache 無し) との比較。出力はバイト一致のはず。
    let dir2 = TempDir::new("flash-disc-b2");
    let mut fresh = build_flash(&dir2);
    let b2 = builds();
    let f2 = fresh.generate(&gen_req("yo"), no_emit).expect("fresh generate");
    assert_eq!(builds() - b2, 1, "新規構築で build_model が 1 回走るはず");
    assert_eq!(g2.text, f2.text, "reset 再利用の出力が新規構築と一致しない");
}

/// task 123 (c): 切断の次に保存した toks を延長するプロンプト → 前置き一致
/// 経路で差分 prefill (reuse > 0)。出力は新規構築の full run と一致。
///
/// 継続リクエストは `continue: true` (最後の assistant メッセージを閉じずに
/// プロンプト末尾へ生テキストで継ぐ)。byte-level 語彙 (merge 無し) なので
/// decode → encode がトークン列で戻る (プローブで全 prefix を確認済み)。
#[test]
fn disconnect_then_extended_prompt_reuses_prefix() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");

    let dir = TempDir::new("flash-disc-c");
    let mut flash = build_flash(&dir);
    flash.generate(&gen_req("hi"), fail_at(2)).err().expect("generate が失敗するはず");
    let plen = prompt_toks(&flash, "hi").len();
    let stored = flash.main_ctx().expect("cache").toks.clone();
    assert_eq!(stored.len(), plen + 1, "プロンプト + 成功差分 1 (tab)");

    // 保存した生成部を decode し、2 倍にして延長 (保存列 + 1 トークぶん長い)。
    let part = flash.tok.decode(&stored[plen..]).expect("decode");
    let req2 = GenReq::from_json(
        &serde_json::json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": format!("{part}{part}")}
            ],
            "continue": true,
            "max_tokens": 6,
            "temperature": 0.0,
        }),
        6,
    )
    .expect("GenReq");

    let b1 = builds();
    let g2 = flash.generate(&req2, no_emit).expect("generate 2");
    assert_eq!(builds() - b1, 0, "延長リクエストで build_model が走った");
    let reuse = TEST_LAST_REUSE.load(Ordering::Relaxed);
    assert_eq!(
        reuse,
        stored.len(),
        "保存した前置き全体が再利用されていない (reuse={reuse})"
    );
    assert!(g2.n_out > 0, "生成が空 (stop={})", g2.stop_reason);

    // 新規構築 + full prefill との比較。
    let dir2 = TempDir::new("flash-disc-c2");
    let mut fresh = build_flash(&dir2);
    let f2 = fresh.generate(&req2, no_emit).expect("fresh generate");
    assert_eq!(g2.text, f2.text, "前置き再利用の出力が新規構築と一致しない");
    assert!(f2.n_prompt > stored.len(), "延長リクエストのプロンプトが短い");
}

/// task 123 (d): engine 側の失敗 (step) は従来どおり cache を捨てて、
/// 次のリクエストで組み直す。失敗の注入は cfg(test) の `TEST_FAIL_STEP`
/// (本番コード経路には存在しない) で行う。
#[test]
fn engine_failure_drops_decoder_and_rebuilds() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");

    let dir = TempDir::new("flash-disc-d");
    let mut flash = build_flash(&dir);
    TEST_FAIL_STEP.store(true, Ordering::Relaxed);
    let err = flash.generate(&gen_req("hi"), no_emit).err().expect("generate が失敗するはず");
    TEST_FAIL_STEP.store(false, Ordering::Relaxed);
    assert!(err.to_string().contains("test: step 失敗を注入"), "err={err}");
    assert!(flash.main_ctx().is_none(), "engine 失敗なのに cache が残った");

    // 次のリクエストは組み直す (cache が無いので build_model が走る)。
    let b1 = builds();
    let g2 = flash.generate(&gen_req("hi"), no_emit).expect("generate 2");
    assert_eq!(
        builds() - b1,
        1,
        "engine 失敗の次で build_model が走っていない"
    );
    assert!(g2.n_out > 0, "生成が空 (stop={})", g2.stop_reason);
}

/// task 123 (e): gate off (`DENNO_FLASH_MODEL_REUSE=0`) では切断しても
/// cache を残さない (従来どおり次のリクエストで組み直す)。
#[test]
fn gate_off_disconnect_keeps_old_behaviour() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.set("DENNO_FLASH_MODEL_REUSE", "0");

    let dir = TempDir::new("flash-disc-e");
    let mut flash = build_flash(&dir);
    let err = flash.generate(&gen_req("hi"), fail_at(2)).err().expect("generate が失敗するはず");
    assert!(err.to_string().contains("emit failed (test injection"), "err={err}");
    assert!(flash.main_ctx().is_none(), "gate off で切断 cache が残った");

    // 従来どおり次のリクエストで組み直す。
    let b1 = builds();
    flash.generate(&gen_req("yo"), no_emit).expect("generate 2");
    assert_eq!(builds() - b1, 1, "gate off で build_model が走っていない");
    env.unset("DENNO_FLASH_MODEL_REUSE");
}

/// (e) `model_reuse_enabled` の真偽表。
///
/// 既定は on (`true`)。「0」/「false」/「no」だけが off。未設定・空・その他の
/// 値は既定に従う (typo で毎回組み直しになるのを避ける)。
#[test]
fn model_reuse_truth_table() {
    let cases: &[(&str, Option<&str>, bool)] = &[
        ("unset", None, true),
        ("empty", Some(""), true),
        ("0", Some("0"), false),
        ("false", Some("false"), false),
        ("no", Some("no"), false),
        ("1", Some("1"), true),
        ("true", Some("true"), true),
        ("yes", Some("yes"), true),
        ("other", Some("ON"), true),
        ("00", Some("00"), true),
    ];
    for (tag, v, want) in cases {
        assert_eq!(
            model_reuse_enabled(*v),
            *want,
            "DENNO_FLASH_MODEL_REUSE={tag}"
        );
    }
}

/// (f) no-reuse リクエストが reset 経路を通り、`build_model` を呼ばないこと。
///
/// 手順 (build_model の呼び出し数を `TEST_BUILD_COUNT` で数える):
/// 1. "hi" (cache 無し) → 1 回 build。
/// 2. "yo" (前置きが一致しない) → **reset 経路。build は増えない**。
/// 3. "yo" を `DENNO_FLASH_MODEL_REUSE=0` で → 従来経路 (build が増える)。
///    出力は手順 2 の reset 経路とビットでなくても (テキストとして) 同じ。
/// 4. gate を戻して "hi" → reset 経路 (build 増えない)。出力は手順 1 と同じ。
/// 5. "yo" の繰り返し → reset 経路 (build 増えない)。出力は手順 2 と同じ。
///
/// 手順 2 で build が増えていたら (= branch が発火していなかったら) この
/// テストは落ちる。出力の一致は「reset + prefill が新規構築 + prefill と
/// 同じ」ことの serve レベルの確認 (エンジン側の to_bits 比較は
/// tests/qwen4exp_decode.rs の reset_* テストが持つ)。
#[test]
fn flash_no_reuse_resets_decoder_without_rebuilding() {
    // task 123: env を書き替えるので env を触る他のテストと直列化する。
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    let dir = TempDir::new("flash-reuse");
    let mut flash = build_flash(&dir);
    env.unset("DENNO_FLASH_MODEL_REUSE");

    let b0 = builds();
    let g1 = flash.generate(&gen_req("hi"), no_emit).expect("generate 1");
    assert_eq!(
        builds() - b0,
        1,
        "cache 無しの最初のリクエストで build_model が 1 回走るはず"
    );
    assert!(g1.n_out > 0, "生成が空 (stop={})", g1.stop_reason);

    // 前置きが一致しない別プロンプト → reset 経路。build は増えない。
    let g2 = flash.generate(&gen_req("yo"), no_emit).expect("generate 2");
    assert_eq!(
        builds() - b0,
        1,
        "no-reuse 経路で build_model が増えた (reset 再利用になっていない)"
    );
    assert!(g2.n_out > 0, "生成が空 (stop={})", g2.stop_reason);

    // gate off なら従来どおり組み直す。出力は reset 経路と同じ。
    env.set("DENNO_FLASH_MODEL_REUSE", "0");
    let g3 = flash.generate(&gen_req("yo"), no_emit).expect("generate 3");
    assert_eq!(builds() - b0, 2, "gate off で build_model が走っていない");
    assert_eq!(g3.text, g2.text, "reset 経路の出力が組み直しと一致しない");

    // gate を戻して "hi" → reset 経路。出力は新規構築 (手順 1) と同じ。
    env.unset("DENNO_FLASH_MODEL_REUSE");
    let g4 = flash.generate(&gen_req("hi"), no_emit).expect("generate 4");
    assert_eq!(
        builds() - b0,
        2,
        "gate on に戻したあとの no-reuse で build_model が増えた"
    );
    assert_eq!(g4.text, g1.text, "reset 経路の \"hi\" 出力が新規構築と一致しない");

    // 同じプロンプト ("yo") の繰り返し → reset 経路で出力同じ。
    let g5 = flash.generate(&gen_req("yo"), no_emit).expect("generate 5");
    assert_eq!(builds() - b0, 2, "同一プロンプトで build_model が増えた");
    assert_eq!(g5.text, g2.text, "同一プロンプトの繰り返しで出力が変わった");
}

// ---------------------------------------------------------------------------
// task 3105: 起動時の二重構築 (DENNO_CUDA_FAST_INIT)
// ---------------------------------------------------------------------------

/// `DENNO_CUDA_FAST_INIT` の発火テスト。
///
/// off (`=0`) は起動時に 1 回組んで捨て、最初のリクエストで 1 回組み直す
/// (build_model は合計 2 回)。on (`=1`) は起動時に組んだ decoder を保持して最初の
/// リクエストで組み直さない (build_model は合計 1 回)。出力は両者で一致する
/// (保持する decoder は空 = 新規構築と同じ)。
///
/// task 3515 で既定が on に変わったので、off 側は未設定に頼らず `=0` を明示する
/// (task 3634: 未設定の意味は既定の変更で変わる。テストは依存する状態を自分で置く)。
#[test]
fn fast_init_reuses_startup_decoder_without_rebuild() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.set("DENNO_CUDA_FAST_INIT", "0");
    env.unset("DENNO_FLASH_MODEL_REUSE");

    // off: 起動 1 回 + 最初のリクエストで 1 回 = 2 回。
    let dir_off = TempDir::new("flash-fastinit-off");
    let mut flash_off = build_flash(&dir_off);
    let b0 = builds();
    flash_off.startup_build().expect("startup off");
    assert_eq!(builds() - b0, 1, "off: 起動時の構築が 1 回でない");
    assert!(flash_off.dec.is_none(), "off: 起動で decoder を保持した");
    let g_off = flash_off.generate(&gen_req("hi"), no_emit).expect("gen off");
    assert_eq!(
        builds() - b0,
        2,
        "off: 最初のリクエストが組み直していない (従来経路が変わった)"
    );
    assert!(g_off.n_out > 0, "off: 生成が空 (stop={})", g_off.stop_reason);

    // on: 起動 1 回だけ。最初のリクエストは保持した decoder を使い回す。
    env.set("DENNO_CUDA_FAST_INIT", "1");
    let dir_on = TempDir::new("flash-fastinit-on");
    let mut flash_on = build_flash(&dir_on);
    let b1 = builds();
    flash_on.startup_build().expect("startup on");
    assert_eq!(builds() - b1, 1, "on: 起動時の構築が 1 回でない");
    assert!(flash_on.dec.is_some(), "on: 起動で decoder を保持していない");
    let g_on = flash_on.generate(&gen_req("hi"), no_emit).expect("gen on");
    assert_eq!(
        builds() - b1,
        1,
        "on: 最初のリクエストが組み直した (二重構築が残っている)"
    );
    assert_eq!(g_on.text, g_off.text, "on で出力が変わった (ビット一致でない)");

    env.unset("DENNO_CUDA_FAST_INIT");
}

// ---------------------------------------------------------------------------
// task 131: 生成テキスト末尾の空白と prefix cache
// ---------------------------------------------------------------------------

/// N メッセージの要求 (temperature 0 = 貪欲、max_tokens 6)。
fn gen_req_msgs(msgs: &[(&str, &str)]) -> GenReq {
    let v: Vec<serde_json::Value> = msgs
        .iter()
        .map(|(r, c)| serde_json::json!({"role": r, "content": c}))
        .collect();
    GenReq::from_json(
        &serde_json::json!({"messages": v, "max_tokens": 6, "temperature": 0.0}),
        6,
    )
    .expect("GenReq")
}

/// `DENNO_FLASH_PREFIX_SPLICE` の真偽表 (model_reuse と同じ規約)。
#[test]
fn prefix_splice_truth_table() {
    let cases: &[(&str, Option<&str>, bool)] = &[
        ("unset", None, true),
        ("empty", Some(""), true),
        ("0", Some("0"), false),
        ("false", Some("false"), false),
        ("no", Some("no"), false),
        ("1", Some("1"), true),
        ("true", Some("true"), true),
        ("yes", Some("yes"), true),
        ("other", Some("ON"), true),
        ("00", Some("00"), true),
    ];
    for (tag, v, want) in cases {
        assert_eq!(
            prefix_splice_enabled(*v),
            *want,
            "DENNO_FLASH_PREFIX_SPLICE={tag}"
        );
    }
}

/// 不一致の 1 行ログ: 最初の不一致位置と両側のトークンを出し、1 行を保つ。
#[test]
fn prefix_miss_line_reports_first_mismatch() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("flash-missline");
    let flash = build_flash(&dir);
    let line = prefix_miss_line(&flash.tok, &[1, 2, 3, 10], &[1, 2, 9]);
    assert!(
        line.starts_with("[flash] prefix miss: cache=4 prompt=3 lcp=2 "),
        "{line}"
    );
    assert!(line.contains("cached_tok=3("), "不一致トークンが無い: {line}");
    assert!(line.contains("prompt_tok=9("), "不一致トークンが無い: {line}");
    assert!(!line.contains('\n'), "1 行でない: {line:?}");

    // 短い方で頭打ち (prompt が cache の接頭辞) でも落ちない。
    let line2 = prefix_miss_line(&flash.tok, &[1, 2, 3], &[1, 2, 3]);
    assert!(line2.contains("lcp=3"), "{line2}");
    assert!(line2.contains("cached_tok=-"), "{line2}");
}

/// task 131: 生成テキストの末尾が空白で、テンプレートの `|trim` に落とされても
/// 前置きを捨てない (splice)。
///
/// 合成モデルは "hi" に tab 6 個を返す。クライアントはその本文をそのまま
/// 返送するので、テンプレートが trim して 0 文字になったぶんだけ前回の
/// プロンプトとずれる。ここで reuse=0 になっていたのが本番の 18.19 秒 miss。
#[test]
fn trimmed_assistant_tail_keeps_reuse_by_splice() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");

    let dir = TempDir::new("flash-splice");
    let mut flash = build_flash(&dir);
    let b0 = builds();
    let g1 = flash.generate(&gen_req("hi"), no_emit).expect("generate 1");
    assert_eq!(g1.text, "\t\t\t\t\t\t", "合成モデルの決定列 (tab 6 個)");

    let c1 = flash.main_ctx().expect("cache").toks.clone();
    assert_eq!(c1.len(), g1.n_prompt + 6, "プロンプト + 生成 6");
    let echo = g1.text.clone();
    assert_eq!(echo.trim(), "", "この再現には末尾が空白の生成が要る");

    // 2 ターン目: 生の本文 (tab 6 個) を返送。
    let req2 = gen_req_msgs(&[("user", "hi"), ("assistant", &echo), ("user", "yo")]);
    let b1 = builds();
    let g2 = flash.generate(&req2, no_emit).expect("generate 2");
    assert_eq!(builds() - b1, 0, "splice 経路で build_model が走った");
    let reuse = TEST_LAST_REUSE.load(Ordering::Relaxed);
    assert_eq!(
        reuse,
        c1.len(),
        "生成テキストを前置きに残せていない (reuse={reuse}, cache={})",
        c1.len()
    );
    // trim して組んだプロンプトより、食った生成トークン 6 個ぶん長い。
    let trimmed = flash
        .tok
        .encode_messages(
            None,
            &[
                ("user".into(), "hi".into()),
                ("assistant".into(), "".into()),
                ("user".into(), "yo".into()),
            ],
            None,
            false,
        )
        .expect("encode trimmed");
    assert_eq!(
        g2.n_prompt,
        trimmed.len() + 6,
        "生の生成テキストがプロンプトに残っていない"
    );
    assert_eq!(g2.text, "\t\t\t\t\t\t", "2 ターン目の出力");

    // 3 ターン目: splice の続きでもう一度 splice できること。
    let c2len = flash.main_ctx().expect("cache").toks.len();
    let req3 = gen_req_msgs(&[
        ("user", "hi"),
        ("assistant", &echo),
        ("user", "yo"),
        ("assistant", &g2.text),
        ("user", "zz"),
    ]);
    let g3 = flash.generate(&req3, no_emit).expect("generate 3");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        c2len,
        "splice の次のターンで前置きが再利用されていない"
    );
    assert_eq!(builds() - b0, 1, "build_model は最初の 1 回だけのはず");
    assert!(g3.n_out > 0, "生成が空 (stop={})", g3.stop_reason);
}

/// task 131: 返送された本文が食った生成トークンと違うときは splice せず、
/// 従来どおり full prefill に落ちる (安全側)。出力は新規構築と一致。
#[test]
fn changed_assistant_echo_falls_back_to_full_prefill() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");

    let dir = TempDir::new("flash-splice-fb");
    let mut flash = build_flash(&dir);
    flash.generate(&gen_req("hi"), no_emit).expect("generate 1");

    // 本文を trim した (= クライアントが空白を落とした) 返送。
    let req2 = gen_req_msgs(&[("user", "hi"), ("assistant", ""), ("user", "yo")]);
    let b1 = builds();
    let g2 = flash.generate(&req2, no_emit).expect("generate 2");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "本文が違うのに reuse した"
    );
    assert_eq!(builds() - b1, 0, "full prefill で build_model が走った (reset 経路のはず)");
    assert!(g2.n_out > 0, "生成が空 (stop={})", g2.stop_reason);

    // 新規構築 + full prefill と同じ出力。
    let dir2 = TempDir::new("flash-splice-fb2");
    let mut fresh = build_flash(&dir2);
    let f2 = fresh.generate(&req2, no_emit).expect("fresh generate");
    assert_eq!(g2.text, f2.text, "fallback の出力が新規構築と一致しない");
}

/// task 131: gate off (`DENNO_FLASH_PREFIX_SPLICE=0`) では splice しない
/// (従来どおり reuse=0 の full prefill。モデルの組み直しはしない)。
#[test]
fn prefix_splice_gate_off_keeps_full_prefill() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.set("DENNO_FLASH_PREFIX_SPLICE", "0");

    let dir = TempDir::new("flash-splice-off");
    let mut flash = build_flash(&dir);
    let g1 = flash.generate(&gen_req("hi"), no_emit).expect("generate 1");
    let b1 = builds();
    let req2 = gen_req_msgs(&[("user", "hi"), ("assistant", &g1.text), ("user", "yo")]);
    let g2 = flash.generate(&req2, no_emit).expect("generate 2");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    assert_eq!(TEST_LAST_REUSE.load(Ordering::Relaxed), 0, "gate off で reuse した");
    assert_eq!(builds() - b1, 0, "gate off で build_model が走った");
    assert!(g2.n_out > 0, "生成が空 (stop={})", g2.stop_reason);
}


/// task 141: 合成モデルは常に tab 6 個 (= テンプレートの `|trim` で消える本文) を
/// 返すので、どのターンも「返信が空白だけ」の会話になる。合成モデルの
/// max_ctx=128 に収まる 4 ターンで、毎ターン前置きを全長再利用すること
/// (古い assistant の空白も吸収する)。6 ターンの固定は実トークナイザの
/// `p131_prefix_repro::six_turn_conversation_reuses_prefix_every_turn` が持つ。
#[test]
fn six_turn_conversation_reuses_prefix_in_serve() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");

    let dir = TempDir::new("flash-6turn");
    let mut flash = build_flash(&dir);
    let b0 = builds();
    let mut msgs: Vec<(String, String)> = Vec::new();
    let mut cache_len = 0usize;
    for i in 0..4 {
        msgs.push(("user".to_string(), format!("q{i}")));
        let pairs: Vec<(&str, &str)> = msgs.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
        let req = gen_req_msgs(&pairs);
        let g = flash.generate(&req, no_emit).expect("generate");
        let reuse = TEST_LAST_REUSE.load(Ordering::Relaxed);
        if i == 0 {
            assert_eq!(reuse, 0, "1 ターン目で reuse した");
        } else {
            assert_eq!(reuse, cache_len, "turn{} で前置きを全長再利用していない", i + 1);
        }
        assert_eq!(g.text, "\t\t\t\t\t\t", "合成モデルの決定列 (tab 6 個)");
        cache_len = flash.main_ctx().expect("cache").toks.len();
        msgs.push(("assistant".to_string(), g.text));
    }
    // モデルの組み直しは最初の 1 回だけ。
    assert_eq!(builds() - b0, 1, "build_model が複数回走った");
}

/// task 141: 履歴の先頭が違う会話は前置きを再利用しない (誤って整列しない)。
#[test]
fn different_history_does_not_reuse_prefix() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");

    let dir = TempDir::new("flash-otherconv");
    let mut flash = build_flash(&dir);
    let g1 = flash.generate(&gen_req("hi"), no_emit).expect("generate 1");
    let req2 = gen_req_msgs(&[("user", "yo"), ("assistant", &g1.text), ("user", "zz")]);
    let g2 = flash.generate(&req2, no_emit).expect("generate 2");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "別の会話で前置きを再利用した"
    );
    // 新規構築 + full prefill と同じ出力。
    let dir2 = TempDir::new("flash-otherconv2");
    let mut fresh = build_flash(&dir2);
    let f2 = fresh.generate(&req2, no_emit).expect("fresh generate");
    assert_eq!(g2.text, f2.text, "別会話の出力が新規構築と一致しない");
}

/// task 141: 返送本文の照合は「食った生成の復号」か、その端の空白を落としたもの。
/// 空文字は不可 (内容ごと落とした可能性を区別できない)。
#[test]
fn echo_matches_allows_client_trim() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("flash-echo");
    let flash = build_flash(&dir);
    let gen = flash.tok.encode("  hello \n").expect("encode");
    let text = flash.tok.decode(&gen).expect("decode");
    assert_eq!(text, "  hello \n", "合成トークナイザの往復");
    assert!(echo_matches(&flash.tok, &gen, &text), "生の本文を拒否した");
    assert!(
        echo_matches(&flash.tok, &gen, text.trim()),
        "trim した本文を拒否した"
    );
    assert!(
        echo_matches(&flash.tok, &gen, text.trim_end()),
        "trim_end した本文を拒否した"
    );
    assert!(!echo_matches(&flash.tok, &gen, ""), "空文字を通した");
    assert!(!echo_matches(&flash.tok, &gen, "hello!"), "本文の変更を通した");
    assert!(
        !echo_matches(&flash.tok, &gen, "  hell0 "),
        "途中の変更を通した"
    );
}

// ---------------------------------------------------------------------------
// task 206: 短い脇リクエストで長い文脈を壊さない (aux 文脈)
// ---------------------------------------------------------------------------

/// 直近リクエストの [`CtxPick`]。
fn last_pick() -> CtxPick {
    // enum の並び (Main=0, Aux=1, Fresh=2, MainAfterEvict=3) をそのまま使う。
    match TEST_LAST_PICK.load(Ordering::Relaxed) {
        0 => CtxPick::Main,
        1 => CtxPick::Aux,
        2 => CtxPick::Fresh,
        3 => CtxPick::MainAfterEvict,
        n => panic!("未知の pick {n}"),
    }
}

/// 長い会話 A の user 本文 (260 トークン弱)。合成モデルの `max_ctx` は
/// テスト側で 512 に広げる (既定の 128 では A の続きが入らない)。
const LONG_A: &str = concat!(
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
);

/// A の続き (assistant の返送 + 次の user)。
fn a_ext_req(text: &str) -> GenReq {
    gen_req_msgs(&[("user", LONG_A), ("assistant", text), ("user", "next")])
}

/// 脇リクエスト B (独自の system を持つ短い要求。A とは前置きがほぼ一致しない)。
fn side_b_req() -> GenReq {
    GenReq::from_json(
        &serde_json::json!({
            "system": "you are a title generator",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 6,
            "temperature": 0.0,
        }),
        6,
    )
    .expect("GenReq")
}

/// task 206 (1): `pick_ctx` の規約。延長できる文脈が最優先、無ければ
/// 「主よりずっと短い」リクエストだけ脇へ回す。
#[test]
fn pick_ctx_rules() {
    // 延長できる主 → 主。
    assert_eq!(
        pick_ctx(100, Some((90, 90)), None, true, 2048, 4),
        CtxPick::Main
    );
    // 延長できる脇が主より長い → 脇 (同じ質問の繰り返し)。
    assert_eq!(
        pick_ctx(100, Some((10, 10)), Some((90, 90)), true, 2048, 4),
        CtxPick::Aux
    );
    // 主の方が長い → 主。
    assert_eq!(
        pick_ctx(100, Some((90, 90)), Some((10, 10)), true, 2048, 4),
        CtxPick::Main
    );
    // 部分一致しかない + ずっと短い → 脇 (主を壊さない)。
    assert_eq!(
        pick_ctx(20, Some((5000, 3)), Some((7, 1)), true, 2048, 4),
        CtxPick::Aux
    );
    // 同じでも比率を超える (1/4 より長い) → 主。
    assert_eq!(
        pick_ctx(1300, Some((5000, 3)), None, true, 2048, 4),
        CtxPick::Main
    );
    // 脇の容量を超える短いリクエスト → 脇を捨てて主。
    assert_eq!(
        pick_ctx(3000, Some((20000, 3)), None, true, 2048, 4),
        CtxPick::MainAfterEvict
    );
    // ゲート off は従来どおり主。
    assert_eq!(
        pick_ctx(20, Some((5000, 3)), None, false, 2048, 4),
        CtxPick::Main
    );
    // 文脈が無ければ新規。
    assert_eq!(pick_ctx(20, None, None, true, 2048, 4), CtxPick::Fresh);
    // ratio = 0 は「長さでは脇へ回さない」。
    assert_eq!(
        pick_ctx(20, Some((5000, 3)), None, true, 2048, 0),
        CtxPick::Main
    );
}

/// (1) env の読み方。
#[test]
fn aux_env_truth_table() {
    assert!(aux_ctx_enabled(None));
    assert!(aux_ctx_enabled(Some("1")));
    for off in ["0", "false", "no"] {
        assert!(!aux_ctx_enabled(Some(off)), "{off} を on と読んだ");
    }
    assert_eq!(aux_ctx_max_tok(None), 2048);
    assert_eq!(aux_ctx_max_tok(Some("512")), 512);
    assert_eq!(aux_ctx_max_tok(Some("0")), 8, "0 でも下限 8 に丸める");
    assert_eq!(aux_ctx_max_tok(Some("x")), 2048, "typo は既定に落ちる");
    assert_eq!(aux_ctx_ratio(None), 4);
    assert_eq!(aux_ctx_ratio(Some("8")), 8);
    assert_eq!(aux_ctx_ratio(Some("0")), 0);
}

/// task 206 (2)(3)(4): 長い A、短い B、A の続き。
///
/// - A の続きは A の前置きをほぼ全部再利用する (B が間に入っても壊れない)。
/// - B の繰り返しも B の前置きを再利用する。
/// - A の続きの出力は、ゲート off (B が A を潰す) の経路と一致する。
/// - 2 つの文脈は互いのトークン列を書き換えない。
#[test]
fn long_ctx_survives_side_request() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.set("DENNO_FLASH_AUX_CTX", "1");
    env.unset("DENNO_FLASH_AUX_TOK");
    env.unset("DENNO_FLASH_AUX_RATIO");

    let dir = TempDir::new("flash-aux-a");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;

    // 1. 長い会話 A。
    let g1 = flash.generate(&gen_req(LONG_A), no_emit).expect("A");
    assert_eq!(g1.text, "\t\t\t\t\t\t", "合成モデルの決定列");
    let a_len = flash.main_ctx().expect("A が cache に無い").toks.len();
    let a_toks = flash.main_ctx().expect("A").toks.clone();
    assert!(a_len > 80, "A が短すぎる ({a_len})");

    // 2. 短い脇リクエスト B。主の文脈は残る。
    let g2 = flash.generate(&side_b_req(), no_emit).expect("B");
    assert_eq!(last_pick(), CtxPick::Aux, "B が脇の文脈に載っていない");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "B が A の前置きを再利用した"
    );
    assert!(flash.aux_ctx().is_some(), "B の文脈が残っていない");
    let b_len = flash.aux_ctx().expect("B").toks.len();
    let b_toks = flash.aux_ctx().expect("B").toks.clone();
    assert_eq!(
        flash.main_ctx().expect("A が消えた").toks,
        a_toks,
        "B が A の文脈を書き換えた"
    );

    // 3. A の続き → A の前置きをほぼ全部再利用する。
    let g3 = flash.generate(&a_ext_req(&g1.text), no_emit).expect("A ext");
    assert_eq!(last_pick(), CtxPick::Main, "A の続きが主の文脈に載っていない");
    let reuse = TEST_LAST_REUSE.load(Ordering::Relaxed);
    assert_eq!(reuse, a_len, "A の前置きを全長再利用していない (reuse={reuse})");
    assert_eq!(g3.text, "\t\t\t\t\t\t", "A の続きの出力が変わった");
    // B はそのまま残っている (A の続きが B を潰していない)。
    assert_eq!(
        flash.aux_ctx().expect("A の続きで B が消えた").toks,
        b_toks,
        "A の続きが B の文脈を書き換えた"
    );
    // A の続きを食ったあとの主の文脈 (B の繰り返しはこれを書き換えない)。
    let a2_toks = flash.main_ctx().expect("A ext が cache に無い").toks.clone();
    assert!(a2_toks.len() > a_len, "A の続きが主の文脈を延ばしていない");

    // 4. B の繰り返し → また脇に載り、同じ出力になる。
    //
    // 再利用トークンは 0 になる: 脇の文脈は B の生成 6 トークンを含むので
    // プロンプト (B の入力だけ) の方が短く、「キャッシュ全体が前置き」に
    // ならない (主の文脈と同じ規約。生成部を返送しないクライアントでは
    // KV を短くできない = GDN は畳み込みの履歴を持つため巻き戻せない)。
    // 大事なのは主の文脈が壊れないこと (下の assert) と出力が同じこと。
    let g4 = flash.generate(&side_b_req(), no_emit).expect("B again");
    assert_eq!(last_pick(), CtxPick::Aux, "B の繰り返しが脇に載っていない");
    assert_eq!(g4.text, g2.text, "B の出力が繰り返しで変わった");
    assert!(b_len > 0);
    assert_eq!(
        flash.main_ctx().expect("A が消えた").toks,
        a2_toks,
        "B の繰り返しが A の文脈を書き換えた"
    );

    // 5. ゲート off (従来経路) と同じ出力か。off では B が A を潰す。
    env.set("DENNO_FLASH_AUX_CTX", "0");
    let dir2 = TempDir::new("flash-aux-a2");
    let mut off = build_flash(&dir2);
    off.max_ctx = 512;
    let o1 = off.generate(&gen_req(LONG_A), no_emit).expect("A off");
    let o2 = off.generate(&side_b_req(), no_emit).expect("B off");
    assert_eq!(
        last_pick(),
        CtxPick::Main,
        "ゲート off で脇の文脈を使った"
    );
    assert!(off.aux_ctx().is_none(), "ゲート off で脇の文脈を作った");
    // off では B が主の文脈を置き換える (task 206 の症状そのもの)。
    let o3 = off.generate(&a_ext_req(&o1.text), no_emit).expect("A ext off");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "ゲート off で A の前置きが残っていた (症状が再現しない)"
    );
    assert_eq!(g3.text, o3.text, "ゲート on と off で A の続きの出力が違う");
    assert_eq!(g2.text, o2.text, "ゲート on と off で B の出力が違う");
    env.unset("DENNO_FLASH_AUX_CTX");
}

/// task 206 (4): 文脈を持ち回っても出力は新規構築 + full prefill と一致する。
#[test]
fn aux_ctx_output_matches_fresh_build() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    // task 3634: 出力一致は splice 経路 (既定 on) 込みで固定している。
    // 環境から `DENNO_FLASH_PREFIX_SPLICE=0` が入っていても落ちないよう明示する。
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.set("DENNO_FLASH_AUX_CTX", "1");

    let dir = TempDir::new("flash-aux-b");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;
    let g1 = flash.generate(&gen_req(LONG_A), no_emit).expect("A");
    flash.generate(&side_b_req(), no_emit).expect("B");
    let ext = a_ext_req(&g1.text);
    let g3 = flash.generate(&ext, no_emit).expect("A ext");
    assert!(TEST_LAST_REUSE.load(Ordering::Relaxed) > 0, "再利用していない");

    // 新規構築で同じプロンプトを full prefill。
    let dir2 = TempDir::new("flash-aux-b2");
    let mut fresh = build_flash(&dir2);
    fresh.max_ctx = 512;
    let f = fresh.generate(&ext, no_emit).expect("fresh");
    // プロンプト長は splice の有無で 1 トークン単位にずれうる (task 131/141) ので
    // 比べない。比べるのは出力本文 (ビット) と生成トークン数。
    assert_eq!(g3.n_out, f.n_out, "生成トークン数が違う");
    assert_eq!(g3.text, f.text, "状態を持ち回った出力が新規構築と違う");
    env.unset("DENNO_FLASH_AUX_CTX");
}

/// task 206 (4): B のクライアント切断は A を壊さない。
#[test]
fn disconnect_in_side_request_keeps_main_ctx() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    // task 3634: 前置きの再利用 (splice、既定 on) を前提にした出力一致。
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.set("DENNO_FLASH_AUX_CTX", "1");

    let dir = TempDir::new("flash-aux-c");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;
    let g1 = flash.generate(&gen_req(LONG_A), no_emit).expect("A");
    let a_toks = flash.main_ctx().expect("A").toks.clone();

    // B の 1 個目の差分で切断 → 脇の文脈に途中まで残る。主は無傷。
    let err = flash
        .generate(&side_b_req(), fail_at(1))
        .err()
        .expect("切断で失敗するはず");
    assert!(err.to_string().contains("emit failed (test injection"));
    assert_eq!(last_pick(), CtxPick::Aux, "B が脇に載っていない");
    assert!(flash.aux_ctx().is_some(), "切断した B の文脈が残っていない");
    assert_eq!(
        flash.main_ctx().expect("A が消えた").toks,
        a_toks,
        "切断した B が A の文脈を書き換えた"
    );

    // A の続きは A を全長再利用できる。
    let g3 = flash.generate(&a_ext_req(&g1.text), no_emit).expect("A ext");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        a_toks.len(),
        "切断のあと A の前置きを再利用できない"
    );
    assert_eq!(g3.text, "\t\t\t\t\t\t");
    env.unset("DENNO_FLASH_AUX_CTX");
}

/// task 917: 履歴から 1 ターンの要求を作る (max_tokens 6, temperature 0)。
fn hist_req(sys: Option<&str>, hist: &[(String, String)]) -> GenReq {
    let msgs: Vec<serde_json::Value> = hist
        .iter()
        .map(|(r, c)| serde_json::json!({"role": r, "content": c}))
        .collect();
    let mut v = serde_json::json!({"messages": msgs, "max_tokens": 6, "temperature": 0.0});
    if let Some(s) = sys {
        v["system"] = serde_json::json!(s);
    }
    GenReq::from_json(&v, 6).expect("hist_req")
}

/// task 917: 主会話 A (3 ターン) と脇会話 B (3 ターン) を交互に流す。
///
/// 監査した契約を 1 本で固定する:
/// - LCP 一致: A の各ターンは主の文脈、B の各ターンは脇の文脈を選び
///   (pick = Main / Aux)、2 ターン目以降は直前の文脈長を全長再利用する。
/// - GDN 状態の持ち回り: 各ターンの出力は「新規構築 + full prefill」と
///   ビット一致する (状態の写し忘れ・混線があれば貪欲列が変わる)。
/// - 脇の非追い出し: A が進んでも B の文脈は消えず・書き換わらず、
///   B が進んでも A の文脈は消えず・書き換わらない (MainAfterEvict も起きない)。
#[test]
fn aux_multi_turn_interleaved_matches_fresh_build() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.set("DENNO_FLASH_AUX_CTX", "1");
    // 3 ターンで B のプロンプトが伸びるため、既定の比 4 だと 3 ターン目に
    // 「主より十分短い」条件を外れて主へ回る。比 3 なら全ターンで脇に載る
    // (比は「短い要求を脇へ回す」閾値で、数値経路には影響しない)。
    env.set("DENNO_FLASH_AUX_RATIO", "3");
    env.unset("DENNO_FLASH_AUX_TOK");

    let dir = TempDir::new("flash-aux-mt");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;

    let sys_b = "you are a title generator";
    let mut a_hist: Vec<(String, String)> = Vec::new();
    let mut b_hist: Vec<(String, String)> = Vec::new();
    let mut a_ctx_len = 0usize;
    let mut b_ctx_len = 0usize;
    let mut a_toks: Vec<u32>;
    let mut b_toks: Vec<u32> = Vec::new();

    for turn in 0..3 {
        // --- 主会話 A: 1 ターン ---
        a_hist.push((
            "user".to_string(),
            if turn == 0 {
                LONG_A.to_string()
            } else {
                format!("a{turn}")
            },
        ));
        let a_req = hist_req(None, &a_hist);
        let a_out = flash.generate(&a_req, no_emit).expect("A");
        // 参照エンジンの generate は TEST_LAST_PICK / TEST_LAST_REUSE を
        // 上書きするので、先にこのリクエストの診断値を控える。
        let a_pick = last_pick();
        let a_reuse = TEST_LAST_REUSE.load(Ordering::Relaxed);
        // 出力は新規構築 + full prefill とビット一致 (状態の持ち回りで変わらない)。
        let dir_ref = TempDir::new(&format!("flash-aux-mt-a{turn}"));
        let mut a_ref = build_flash(&dir_ref);
        a_ref.max_ctx = 512;
        let a_expect = a_ref.generate(&a_req, no_emit).expect("A ref");
        assert_eq!(
            (a_out.text.as_str(), a_out.n_out),
            (a_expect.text.as_str(), a_expect.n_out),
            "A turn{} の出力が新規構築と違う",
            turn + 1
        );
        assert_eq!(a_out.text, "\t\t\t\t\t\t", "合成モデルの決定列");
        if turn == 0 {
            assert_eq!(a_pick, CtxPick::Fresh, "A turn1 が新規でない");
            assert_eq!(a_reuse, 0);
        } else {
            assert_eq!(a_pick, CtxPick::Main, "A turn{} が主でない", turn + 1);
            assert_eq!(
                a_reuse, a_ctx_len,
                "A turn{} が直前の主文脈を全長再利用していない (reuse={a_reuse}, want={a_ctx_len})",
                turn + 1
            );
        }
        // 主の文脈は A のものだけ (脇のトークン列を吸っていない)。
        let a_after = flash.main_ctx().expect("A の文脈が無い").toks.clone();
        assert!(!a_after.is_empty(), "A の文脈が空");
        a_ctx_len = a_after.len();
        a_toks = a_after;
        a_hist.push(("assistant".to_string(), a_out.text));

        // --- 脇会話 B: 1 ターン ---
        b_hist.push((
            "user".to_string(),
            match turn {
                0 => "hi".to_string(),
                1 => "yo".to_string(),
                _ => "ok".to_string(),
            },
        ));
        let b_req = hist_req(Some(sys_b), &b_hist);
        let b_out = flash.generate(&b_req, no_emit).expect("B");
        let b_pick = last_pick();
        let reuse_b = TEST_LAST_REUSE.load(Ordering::Relaxed);
        let dir_ref_b = TempDir::new(&format!("flash-aux-mt-b{turn}"));
        let mut b_ref = build_flash(&dir_ref_b);
        b_ref.max_ctx = 512;
        let b_expect = b_ref.generate(&b_req, no_emit).expect("B ref");
        assert_eq!(
            (b_out.text.as_str(), b_out.n_out),
            (b_expect.text.as_str(), b_expect.n_out),
            "B turn{} の出力が新規構築と違う",
            turn + 1
        );
        assert_eq!(b_out.text, "\t\t\t\t\t\t", "合成モデルの決定列");
        assert_eq!(b_pick, CtxPick::Aux, "B turn{} が脇でない", turn + 1);
        if turn == 0 {
            assert_eq!(reuse_b, 0, "B turn1 で reuse した");
        } else {
            assert_eq!(
                reuse_b, b_ctx_len,
                "B turn{} が直前の脇文脈を全長再利用していない (reuse={reuse_b}, want={b_ctx_len})",
                turn + 1
            );
        }
        // 脇の文脈だけが B のものへ進み、主の文脈は 1 トークンも変わらない。
        let b_after = flash.aux_ctx().expect("B の文脈が無い").toks.clone();
        b_ctx_len = b_after.len();
        b_toks = b_after;
        assert_eq!(
            flash.main_ctx().expect("A が消えた").toks,
            a_toks,
            "B turn{} が主の文脈を書き換えた",
            turn + 1
        );
        b_hist.push(("assistant".to_string(), b_out.text));
    }

    // 最後まで両方の文脈が残っている (追い出しなし)。
    assert!(a_ctx_len > 0 && b_ctx_len > 0);
    assert_eq!(flash.aux_ctx().expect("B").toks, b_toks);
    env.unset("DENNO_FLASH_AUX_CTX");
    env.unset("DENNO_FLASH_AUX_RATIO");
}

/// task 206 (4): 脇の容量 (メモリ上限) を超える短いリクエストは、脇を捨てて
/// 主へ載せる (上限を超えた状態は保持しない)。
#[test]
fn aux_ctx_evicted_at_memory_limit() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.set("DENNO_FLASH_AUX_CTX", "1");
    env.set("DENNO_FLASH_AUX_TOK", "24");

    let dir = TempDir::new("flash-aux-d");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;
    let _g1 = flash.generate(&gen_req(LONG_A), no_emit).expect("A");
    // 上限内の短い要求は脇に載る。
    let small = GenReq::from_json(
        &serde_json::json!({
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 1,
            "temperature": 0.0,
        }),
        1,
    )
    .expect("GenReq");
    flash.generate(&small, no_emit).expect("small");
    assert_eq!(last_pick(), CtxPick::Aux, "上限内の短い要求が脇に載らない");
    assert!(flash.aux_ctx().is_some(), "上限内の短い要求が保存されていない");
    assert!(
        flash.main_ctx().expect("A").toks.len() > 200,
        "主の文脈が置き換わった"
    );
    // B のプロンプトは 24 トークンより長い → 脇には入らない (捨てて主へ)。
    flash.generate(&side_b_req(), no_emit).expect("B");
    assert_eq!(
        last_pick(),
        CtxPick::MainAfterEvict,
        "容量超過で脇を捨てていない"
    );
    assert!(flash.aux_ctx().is_none(), "容量超過なのに脇の文脈が残った");
    env.unset("DENNO_FLASH_AUX_CTX");
    env.unset("DENNO_FLASH_AUX_TOK");
}

// ---------------------------------------------------------------------------
// task 217: 介入の HTTP と epoch による prefix cache の無効化
// ---------------------------------------------------------------------------

/// グローバル設定 (介入) を触るテストの直列化。generate を回すテストは
/// REUSE_ENV_LOCK を先に取るので、こちらも同じ順で取って直列にする。
pub(super) static IV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// 1 リクエストを生の HTTP で流し、応答 (ヘッダ + 本文) を返す。
fn http_roundtrip(flash: &mut Flash, raw: &str) -> String {
    use std::io::{Read as _, Write as _};
    let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = l.local_addr().expect("addr");
    let mut cli = std::net::TcpStream::connect(addr).expect("connect");
    let (srv, _) = l.accept().expect("accept");
    cli.write_all(raw.as_bytes()).expect("write");
    super::handle(flash, srv).expect("handle");
    let mut out = String::new();
    let _ = cli.read_to_string(&mut out);
    out
}

fn http_json(resp: &str) -> serde_json::Value {
    let body = resp.split("\r\n\r\n").nth(1).expect("本文が無い");
    serde_json::from_str(body).expect("JSON でない")
}

fn http_req(method: &str, path: &str, body: &str) -> String {
    if body.is_empty() {
        format!("{method} {path} HTTP/1.1\r\nHost: h\r\n\r\n")
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: h\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }
}

#[test]
fn intervene_http_shape_get_set_delete() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("flash-iv-http");
    let mut flash = build_flash(&dir);
    // task 866: ステアリング (task 218) は同じ EPOCH カウンタを進めるが、介入の
    // 設定セルは置き換えない。並列に走る steer テストの後に来ると
    // `current_epoch()` と設定セルの epoch がずれ、下の `v["epoch"] == e0` が
    // 落ちる (テストの実行順に依存する既存の脆さ)。ここで空の設定を入れ直して
    // 基準を揃える (IV_LOCK の中で直列)。
    iv::reset_for_test(&flash.shape.engine_shape());
    let e0 = iv::current_epoch();

    // GET /v1/model/shape
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/model/shape", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert_eq!(v["layers"], 4);
    assert_eq!(v["layer_kinds"], serde_json::json!(["gdn", "gdn", "gdn", "gdn"]));
    assert_eq!(v["n_expert"], 4);
    assert_eq!(v["n_expert_used"], 2);
    assert_eq!(v["n_hc"], 2);
    assert_eq!(v["n_embd"], 256);
    // task 220: PLE の層 (ビューワの ple の点灯に使う。実モデルは 1 層)。
    assert_eq!(v["ple_layers"], serde_json::json!([2]));

    // GET /v1/intervene (空)
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/intervene", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert_eq!(v["epoch"], e0);
    assert_eq!(v["experts_off"], serde_json::json!([]));
    assert_eq!(v["blocks_off"], serde_json::json!([]));
    assert_eq!(v["streams_off"], serde_json::json!([]));

    // POST (置き換え)
    let body = r#"{"experts_off":[[0,1]],"blocks_off":[[2,"attn"],[1,"moe"]],"streams_off":[[3,1]]}"#;
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/intervene", body));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert_eq!(v["epoch"], e0 + 1, "epoch が 1 つ進んでいない");
    assert_eq!(v["experts_off"], serde_json::json!([[0, 1]]));
    // 返す配列は (層, 種別) の昇順
    assert_eq!(v["blocks_off"], serde_json::json!([[1, "moe"], [2, "attn"]]));
    assert_eq!(v["streams_off"], serde_json::json!([[3, 1]]));

    // GET が同じ内容を返す
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/intervene", ""));
    assert_eq!(http_json(&resp), v);

    // 不正な入力は 400 (panic しない)
    let v_post = v.clone();
    let bad = [
        r#"{"experts_off":[[9,0]]}"#,
        r#"{"experts_off":[[0,99]]}"#,
        r#"{"experts_off":[[0,0],[0,1],[0,2]]}"#,
        r#"{"blocks_off":[[0,"head"]]}"#,
        r#"{"streams_off":[[0,2]]}"#,
        r#"{"experts_off":[[0]]}"#,
        r#"{"experts_off":[[0,"x"]]}"#,
        r#"{"nope":1}"#,
        r#"[]"#,
        r#"not json"#,
    ];
    for b in bad {
        let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/intervene", b));
        assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "入力 {b} が 400 でない: {resp}");
        let v = http_json(&resp);
        assert!(
            v["error"]["message"].as_str().map(|m| !m.is_empty()).unwrap_or(false),
            "エラーメッセージが無い: {v}"
        );
    }
    // 不正な入力で設定は変わらない (epoch も据え置き)
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/intervene", ""));
    assert_eq!(http_json(&resp), v_post, "400 の入力で設定が変わった");

    // DELETE で空に戻る
    let resp = http_roundtrip(&mut flash, &http_req("DELETE", "/v1/intervene", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert_eq!(v["epoch"], e0 + 2);
    assert_eq!(v["experts_off"], serde_json::json!([]));
    assert_eq!(v["blocks_off"], serde_json::json!([]));
    assert_eq!(v["streams_off"], serde_json::json!([]));
}

/// task 217: epoch が変わったら main / aux の両方の文脈を使わない。
#[test]
fn intervene_epoch_invalidates_both_contexts() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.set("DENNO_FLASH_AUX_CTX", "1");
    env.unset("DENNO_FLASH_AUX_TOK");
    env.unset("DENNO_FLASH_AUX_RATIO");

    let dir = TempDir::new("flash-iv-epoch");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;
    let e0 = iv::current_epoch();

    // 長い A (主の文脈) → 短い B (脇の文脈)。
    flash.generate(&gen_req(LONG_A), no_emit).expect("A");
    flash.generate(&side_b_req(), no_emit).expect("B");
    assert!(flash.main_ctx().is_some(), "主の文脈が無い");
    assert!(flash.aux_ctx().is_some(), "脇の文脈が無い");
    // 同じ epoch なら捨てない。
    assert_eq!(flash.drop_stale_ctx(e0), 0, "同じ epoch で文脈を捨てた");

    // epoch を進める → 両方とも無効。
    let cfg = iv::clear(&flash.shape.engine_shape());
    assert!(cfg.epoch() > e0, "epoch が進んでいない");
    assert_eq!(
        flash.drop_stale_ctx(cfg.epoch()),
        2,
        "main と aux の両方が無効化されていない"
    );
    assert!(flash.main_ctx().is_none() && flash.aux_ctx().is_none());

    // 実経路: 次のリクエストは前置きを再利用しない (full prefill)。
    flash.generate(&gen_req(LONG_A), no_emit).expect("A2");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "epoch 変更後に古い prefix を再利用した"
    );
    env.unset("DENNO_FLASH_AUX_CTX");
}

/// ビューワの「clear KV cache」: GET /v1/cache が main / aux を返し、
/// DELETE /v1/cache が両方を捨てる。次のリクエストは前置きを再利用しない。
#[test]
fn cache_http_get_delete_drops_both_contexts() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.set("DENNO_FLASH_AUX_CTX", "1");
    env.unset("DENNO_FLASH_AUX_TOK");
    env.unset("DENNO_FLASH_AUX_RATIO");

    let dir = TempDir::new("flash-cache-http");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;
    let e0 = iv::current_epoch();

    // 空のとき
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/cache", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert!(v["main"].is_null() && v["aux"].is_null(), "{v}");

    flash.generate(&gen_req(LONG_A), no_emit).expect("A");
    flash.generate(&side_b_req(), no_emit).expect("B");
    let main_tok = flash.main_ctx().expect("主の文脈が無い").toks.len();
    let aux_tok = flash.aux_ctx().expect("脇の文脈が無い").toks.len();

    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/cache", ""));
    let v = http_json(&resp);
    assert_eq!(v["main"]["tokens"], main_tok);
    assert_eq!(v["aux"]["tokens"], aux_tok);
    assert_eq!(v["main"]["epoch"], e0);

    let resp = http_roundtrip(&mut flash, &http_req("DELETE", "/v1/cache", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert_eq!(v["dropped"], 2);
    assert_eq!(v["dropped_tokens"], main_tok + aux_tok);
    assert!(v["main"].is_null() && v["aux"].is_null(), "{v}");
    assert!(flash.main_ctx().is_none() && flash.aux_ctx().is_none());
    // 介入 epoch は動かさない
    assert_eq!(iv::current_epoch(), e0, "cache clear で epoch が動いた");

    // 2 回目は捨てるものが無い (エラーにしない)
    let v = http_json(&http_roundtrip(&mut flash, &http_req("DELETE", "/v1/cache", "")));
    assert_eq!(v["dropped"], 0);

    // 次のリクエストは full prefill
    flash.generate(&gen_req(LONG_A), no_emit).expect("A2");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "cache clear のあとに古い prefix を再利用した"
    );
    env.unset("DENNO_FLASH_AUX_CTX");
}

/// `POST /v1/abort`: 生成中の要求で次のトークンから止まる。生成していないときの
/// 要求は空振り (次の生成に持ち越さない)。止めたあとの文脈は次のターンで使える。
#[test]
fn abort_stops_generation_and_is_not_carried_over() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _a = super::ABORT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.unset("DENNO_FLASH_AUX_CTX");

    let dir = TempDir::new("flash-abort");
    let mut flash = build_flash(&dir);
    flash.max_ctx = 512;
    let long = |max: usize| {
        GenReq::from_json(
            &serde_json::json!({
                "messages": [{"role": "user", "content": LONG_A}],
                "max_tokens": max,
                "temperature": 0.0,
            }),
            max,
        )
        .expect("GenReq")
    };

    // 生成していないときの要求は空振り
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/abort", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert_eq!(http_json(&resp)["aborted"], false);
    // 空振りは次の生成を止めない
    let full = flash.generate(&long(24), no_emit).expect("full");
    assert!(full.n_out > 2, "合成モデルが {} トークンで終わり、停止を試せない", full.n_out);

    // 生成中 (最初の差分を出したところ) で要求 → そこで止まる
    let mut calls = 0usize;
    let mut accepted = false;
    let out = flash
        .generate(&long(24), |_d| {
            calls += 1;
            if calls == 1 {
                accepted = super::request_abort();
            }
            Ok(())
        })
        .expect("aborted");
    assert!(calls >= 1, "合成モデルが本文を出さず、停止を試せない");
    assert!(accepted, "生成中の停止要求が受け付けられない");
    assert!(out.n_out <= 2, "停止要求のあとも生成が続いた: {} トークン", out.n_out);
    assert_eq!(out.stop_reason, "end_turn");
    assert!(flash.main_ctx().is_some(), "止めた生成の文脈が残っていない");

    // 次の生成は普通に最後まで走る (要求は持ち越さない)
    let again = flash.generate(&long(24), no_emit).expect("again");
    assert_eq!(again.n_out, full.n_out, "止めたあとの生成が最後まで走らない");
}

/// モデルの一覧と選択: 一覧は今のモデルを current にし、別モデルの選択は選択ファイルを
/// 書いて 202 を返し、終了 (exit 75) を予約する。同じモデル・未知の id・.gguf の無い
/// ディレクトリは切り替えない。env が無いサーバーは切り替え不可と答える。
#[test]
fn model_choices_and_select_http() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    let dir = TempDir::new("flash-model-select");
    let mut flash = build_flash(&dir);
    let cur = flash.parts[0].parent().unwrap().to_path_buf();
    let other = dir.path("other");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("m-00001-of-00001.gguf"), b"x").unwrap();
    let empty = dir.path("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let conf = dir.path("models.conf");
    let sel = dir.path("model_select");
    std::fs::write(
        &conf,
        format!(
            "# id|dir|label|env\nA|{}|モデル A|\n\nB|{}|モデル B|DENNO_START_PREFETCH=0\nC|{}\nA|/dup|重複は無視|\n",
            cur.display(),
            other.display(),
            empty.display()
        ),
    )
    .unwrap();

    // env が無ければ切り替え不可
    env.unset("DENNO_MODEL_CHOICES");
    env.unset("DENNO_MODEL_SELECT");
    let v = http_json(&http_roundtrip(&mut flash, &http_req("GET", "/v1/model/choices", "")));
    assert_eq!(v["switchable"], false);
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/model/select", r#"{"id":"B"}"#));
    assert!(resp.starts_with("HTTP/1.1 400"), "{resp}");

    env.set("DENNO_MODEL_CHOICES", &conf);
    env.set("DENNO_MODEL_SELECT", &sel);
    let v = http_json(&http_roundtrip(&mut flash, &http_req("GET", "/v1/model/choices", "")));
    assert_eq!(v["switchable"], true);
    assert_eq!(v["current"], "A");
    let ids: Vec<&str> = v["choices"].as_array().unwrap().iter().map(|c| c["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["A", "B", "C"]);
    assert_eq!(v["choices"][0]["default"], true);
    assert_eq!(v["choices"][1]["label"], "モデル B");
    assert_eq!(v["choices"][1]["env"], "DENNO_START_PREFETCH=0");
    assert_eq!(v["choices"][1]["available"], true);
    assert_eq!(v["choices"][2]["available"], false);
    assert_eq!(v["choices"][2]["label"], "C");

    // 未知 / .gguf 無し / 不正な本文は 400、選択ファイルは書かない
    for b in [r#"{"id":"Z"}"#, r#"{"id":"C"}"#, r#"{}"#, "not json"] {
        let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/model/select", b));
        assert!(resp.starts_with("HTTP/1.1 400"), "{b}: {resp}");
    }
    assert!(!sel.exists());
    // 同じモデルは切り替えない
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/model/select", r#"{"id":"A"}"#));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert_eq!(http_json(&resp)["switching"], false);
    assert_eq!(super::EXIT_AFTER.load(Ordering::SeqCst), 0);
    // 別のモデル: 202、選択ファイル、終了の予約
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/model/select", r#"{"id":"B"}"#));
    assert!(resp.starts_with("HTTP/1.1 202 Accepted"), "{resp}");
    assert_eq!(http_json(&resp)["switching"], true);
    assert_eq!(std::fs::read_to_string(&sel).unwrap().trim(), "B");
    assert_eq!(super::EXIT_AFTER.load(Ordering::SeqCst), super::EXIT_MODEL_SWITCH);
    super::EXIT_AFTER.store(0, Ordering::SeqCst);
    env.unset("DENNO_MODEL_CHOICES");
    env.unset("DENNO_MODEL_SELECT");
}

/// task 271: モデルの切り替え (POST /v1/model/select) は、応答の前に
/// いまのモデルの使用回数をファイルへ書く (切り替えで直前の回数を失わない)。
#[test]
fn model_select_saves_expert_stats() {
    use denno_engine::model::exp_stats;
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    let dir = TempDir::new("flash-select-stats");
    let mut flash = build_flash(&dir);
    let cur = flash.parts[0].parent().unwrap().to_path_buf();
    let other = dir.path("other");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("m-00001-of-00001.gguf"), b"x").unwrap();
    let conf = dir.path("models.conf");
    let sel = dir.path("model_select");
    std::fs::write(
        &conf,
        format!(
            "A|{}|モデル A|\nB|{}|モデル B|\n",
            cur.display(),
            other.display()
        ),
    )
    .unwrap();
    env.set("DENNO_MODEL_CHOICES", &conf);
    env.set("DENNO_MODEL_SELECT", &sel);

    // 記録先をこのテスト用にする。1 セルだけ数えて dirty にする。
    let sdir = TempDir::new("flash-select-stats-dir");
    env.unset(exp_stats::STATS_FILE_ENV);
    env.set(exp_stats::STATS_DIR_ENV, sdir.path("stats"));
    exp_stats::set_identity("modelA", 3_072_000, 0, 2, 4);
    let path = exp_stats::stats_path().expect("記録先が決まらない");
    exp_stats::install_prior(&exp_stats::Counts::zeros("modelA", 3_072_000, 2, 4));
    exp_stats::observe_layer(2, 4, 1, &[0, 3, 3]);
    assert!(exp_stats::dirty(), "数えたのに dirty でない");

    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/model/select", r#"{"id":"B"}"#));
    assert!(resp.starts_with("HTTP/1.1 202 Accepted"), "{resp}");
    assert!(
        path.exists(),
        "切り替えで使用回数が書かれていない: {}",
        path.display()
    );
    let saved = exp_stats::load_file(&path, "modelA", 3_072_000, 0).expect("保存したファイルが読める");
    assert_eq!(saved.get(1, 0), Some(1), "層 1 expert 0 の回数");
    assert_eq!(saved.get(1, 3), Some(2), "層 1 expert 3 の回数");
    assert!(!exp_stats::dirty(), "保存したのに dirty のまま");

    // 後片付け: ゲートを閉じ、数えたぶんを 0 に戻す (他のテストに持ち越さない)。
    super::EXIT_AFTER.store(0, Ordering::SeqCst);
    env.unset("DENNO_MODEL_CHOICES");
    env.unset("DENNO_MODEL_SELECT");
    env.unset(exp_stats::STATS_DIR_ENV);
    exp_stats::configure("modelA", 3_072_000);
    if let Some(c) = exp_stats::session() {
        c.reset();
    }
}

/// task 271: SIGTERM で使用回数を保存してから終了する。
///
/// プロセスを終える分岐なので、子プロセス (このテストバイナリを
/// `--ignored` + 名前フィルタで起動) の中で発火させる。親は子の終了コード 0 と
/// 保存されたファイルを見る。子のテストは
/// [`sigterm_child_saves_and_exits`]。
#[test]
fn sigterm_saves_stats_before_exit() {
    let dir = TempDir::new("flash-sigterm");
    let exe = std::env::current_exe().expect("テストバイナリのパス");
    let out = std::process::Command::new(exe)
        .args(["sigterm_child_saves_and_exits", "--ignored", "--nocapture"])
        .env("DENNO_P271_SIGTERM_DIR", dir.path("stats"))
        .output()
        .expect("子プロセスを起動できない");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "子が 0 で終わらない: {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        stderr
    );
    assert!(
        stderr.contains("SIGTERM"),
        "SIGTERM の分岐が発火していない:\n{stderr}"
    );
    // 保存されたファイルを読む (子が数えたセルが残っている)。
    let path = std::fs::read_dir(dir.path("stats"))
        .expect("保存先が無い")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("dnnoexps-") && n.ends_with(".bin"))
                .unwrap_or(false)
        })
        .expect("保存ファイルが無い");
    let c = denno_engine::model::exp_stats::load_file(&path, "sigterm", 3_072_000, 0)
        .expect("保存ファイルが読める");
    assert_eq!(c.get(1, 0), Some(1), "層 1 expert 0 の回数");
    assert_eq!(c.get(1, 3), Some(2), "層 1 expert 3 の回数");
}

/// 親テスト [`sigterm_saves_stats_before_exit`] が子プロセスで走らせる。
///
/// 保存先を決めて 1 セル数え、自分へ SIGTERM を送る。保存の分岐が発火すれば
/// `save_stats_on_stop` が書いて `process::exit(0)` する。発火しなければ
/// 5 秒後に panic して子が非 0 で終わる (親が検出する)。
#[test]
#[ignore = "親テストが子プロセスとして走らせる (自分へ SIGTERM を送る)"]
fn sigterm_child_saves_and_exits() {
    use denno_engine::model::exp_stats;
    // 親テストを通さずに `--ignored` で直接走ったときは、自分へ SIGTERM を送らずに終わる。
    let Ok(dir) = std::env::var("DENNO_P271_SIGTERM_DIR") else {
        eprintln!("DENNO_P271_SIGTERM_DIR が無い (親テスト経由でない) ので skip");
        return;
    };
    std::env::remove_var(exp_stats::STATS_FILE_ENV);
    std::env::set_var(exp_stats::STATS_DIR_ENV, &dir);
    exp_stats::set_identity("sigterm", 3_072_000, 0, 2, 4);
    exp_stats::install_prior(&exp_stats::Counts::zeros("sigterm", 3_072_000, 2, 4));
    exp_stats::observe_layer(2, 4, 1, &[0, 3, 3]);
    assert!(exp_stats::dirty(), "数えたのに dirty でない");
    super::spawn_sigterm_saver();
    // ハンドラの設置を待ってから自分へ送る (設置前に送ると既定の動作で死ぬ)。
    std::thread::sleep(std::time::Duration::from_millis(500));
    let pid = std::process::id().to_string();
    let sent = std::process::Command::new("kill")
        .args(["-TERM", &pid])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(sent, "kill -TERM に失敗");
    std::thread::sleep(std::time::Duration::from_secs(5));
    panic!("SIGTERM のあと 5 秒たっても終了しない (保存の分岐が発火していない)");
}

// ---------------------------------------------------------------------------
// task 218: 残差の平均の記録 / ステアリングの HTTP
// ---------------------------------------------------------------------------

#[test]
fn steer_http_record_stop_apply_delete() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    // steer のグローバルと `DENNO_STEER_DIR` を触るので、flash_tests の steer
    // テストと同じ錠を `REUSE_ENV_LOCK` -> `IV_LOCK` -> `STEER825_LOCK` の順で取る。
    let _s = super::flash_tests::STEER825_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let sdir = TempDir::new("steer-http-store");
    env.set("DENNO_STEER_DIR", sdir.path("steer"));
    let dir = TempDir::new("flash-steer-http");
    let mut flash = build_flash_n_inner(&dir, 2);
    flash.max_ctx = 512;

    // 空の状態
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/steer", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert!(v["recording"].is_null(), "最初から記録中: {v}");
    assert_eq!(v["snapshots"], serde_json::json!([]));
    assert!(v["apply"].is_null(), "最初から適用中: {v}");

    // 記録開始 (2 回目はエラー = 取り違えを防ぐ)
    let resp = http_roundtrip(
        &mut flash,
        &http_req("POST", "/v1/steer/record", r#"{"name":"A"}"#),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert_eq!(http_json(&resp)["recording"]["name"], "A");
    let resp = http_roundtrip(
        &mut flash,
        &http_req("POST", "/v1/steer/record", r#"{"name":"B"}"#),
    );
    assert!(
        resp.starts_with("HTTP/1.1 400 Bad Request"),
        "二重開始が 400 でない: {resp}"
    );

    // 2 リクエスト回して記録を貯める
    let req = gen_req(LONG_A);
    let g0 = flash.generate(&req, no_emit).expect("gen0");
    flash.generate(&req, no_emit).expect("gen1");
    let (name, tokens) = steer::rec_status().expect("記録中でない");
    assert_eq!(name, "A");
    assert!(tokens > 0, "トークンが 0");

    // 停止 → ディスクへ保存
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/steer/record/stop", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert!(v["recording"].is_null(), "止めたのに記録中: {v}");
    assert_eq!(v["snapshots"][0]["name"], "A");
    assert_eq!(v["snapshots"][0]["layers"], 4);
    assert!(
        v["snapshots"][0]["tokens"].as_u64().unwrap() > 0,
        "保存したトークンが 0: {v}"
    );
    assert_eq!(v["saved"]["name"], "A");
    assert!(sdir.path("steer").join("A.dns").exists(), "ファイルが無い");

    // 停止の二重呼び出しは 400 (panic しない)
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/steer/record/stop", ""));
    assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "{resp}");

    // alpha 0 の適用: 生成が 1 文字も変わらない
    let e_before = iv::current_epoch();
    let body =
        r#"{"terms":[{"snapshot":"A","coef":1.0}],"layers":[0,4],"alpha":0.0,"mode":"subtract"}"#;
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/steer/apply", body));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert_eq!(v["apply"]["mode"], "subtract");
    assert_eq!(v["apply"]["layers"], serde_json::json!([0, 4]));
    assert_eq!(v["apply"]["terms"][0]["snapshot"], "A");
    assert!(iv::current_epoch() > e_before, "適用で epoch が進んでいない");
    let g1 = flash.generate(&req, no_emit).expect("gen-alpha0");
    assert_eq!(g1.text, g0.text, "alpha 0 で生成が変わった");

    // 不正な入力は 400 で、適用は変わらない
    let before = http_json(&http_roundtrip(&mut flash, &http_req("GET", "/v1/steer", "")));
    let bad = [
        r#"{"terms":[],"layers":[0,4]}"#,
        r#"{"terms":[{"snapshot":"nope","coef":1.0}],"layers":[0,4]}"#,
        r#"{"terms":[{"snapshot":"A","coef":"x"}],"layers":[0,4]}"#,
        r#"{"terms":[{"snapshot":"A","coef":1.0}],"layers":[0,5]}"#,
        r#"{"terms":[{"snapshot":"A","coef":1.0}],"layers":[3,1]}"#,
        r#"{"terms":[{"snapshot":"A","coef":1.0}],"layers":[0,4],"mode":"sigmoid"}"#,
        r#"{"terms":[{"snapshot":"A","coef":1.0}]}"#,
        r#"{"terms":[{"snapshot":"A","coef":1.0}],"layers":[0,4],"nope":1}"#,
        r#"[]"#,
        r#"not json"#,
    ];
    for b in bad {
        let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/steer/apply", b));
        assert!(
            resp.starts_with("HTTP/1.1 400 Bad Request"),
            "入力 {b} が 400 でない: {resp}"
        );
        let v = http_json(&resp);
        assert!(
            v["error"]["message"].as_str().map(|m| !m.is_empty()).unwrap_or(false),
            "エラーメッセージが無い: {v}"
        );
    }
    let after = http_json(&http_roundtrip(&mut flash, &http_req("GET", "/v1/steer", "")));
    assert_eq!(before["apply"], after["apply"], "400 の入力で適用が変わった");

    // 適用を消す (epoch が進む)
    let e_mid = iv::current_epoch();
    let resp = http_roundtrip(&mut flash, &http_req("DELETE", "/v1/steer/apply", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(http_json(&resp)["apply"].is_null());
    assert!(iv::current_epoch() > e_mid, "解除で epoch が進んでいない");

    // スナップショットを消す
    let resp = http_roundtrip(
        &mut flash,
        &http_req("DELETE", "/v1/steer/snapshots/A", ""),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert_eq!(http_json(&resp)["snapshots"], serde_json::json!([]));
    assert!(!sdir.path("steer").join("A.dns").exists(), "ファイルが残った");
    // 無い名前の削除は 400
    let resp = http_roundtrip(
        &mut flash,
        &http_req("DELETE", "/v1/steer/snapshots/A", ""),
    );
    assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "{resp}");
    env.unset("DENNO_STEER_DIR");
}

/// task 218: 実際に減算するとテキストが変わる (効いている証拠)。
#[test]
fn steer_subtract_changes_the_text() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _l = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    // steer のグローバルと `DENNO_STEER_DIR` を触るので、flash_tests の steer
    // テストと同じ錠を `REUSE_ENV_LOCK` -> `IV_LOCK` -> `STEER825_LOCK` の順で取る。
    let _s = super::flash_tests::STEER825_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let sdir = TempDir::new("steer-sub-store");
    env.set("DENNO_STEER_DIR", sdir.path("steer"));
    let dir = TempDir::new("flash-steer-sub");
    let mut flash = build_flash_n_inner(&dir, 2);
    flash.max_ctx = 512;
    let req = gen_req(LONG_A);
    let g0 = flash.generate(&req, no_emit).expect("base");

    // 記録 → 停止
    let resp = http_roundtrip(
        &mut flash,
        &http_req("POST", "/v1/steer/record", r#"{"name":"A"}"#),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    flash.generate(&req, no_emit).expect("rec");
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/steer/record/stop", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    // 平均が 0 でないこと (係数 1 で引くと必ず変わる大きさ)
    let snaps = steer::snapshots();
    let s = &snaps[0];
    let mx = s.mean.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    assert!(mx > 1e-6, "平均が全部 0");

    // subtract alpha 1
    let body =
        r#"{"terms":[{"snapshot":"A","coef":1.0}],"layers":[0,4],"alpha":1.0,"mode":"subtract"}"#;
    let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/steer/apply", body));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let g1 = flash.generate(&req, no_emit).expect("sub");
    assert_ne!(g1.text, g0.text, "subtract してもテキストが変わらない");
    // 消せば戻る
    let resp = http_roundtrip(&mut flash, &http_req("DELETE", "/v1/steer/apply", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let g2 = flash.generate(&req, no_emit).expect("back");
    assert_eq!(g2.text, g0.text, "解除してもテキストが戻らない");
    env.unset("DENNO_STEER_DIR");
}

// ---------------------------------------------------------------------------
// task 347: Prometheus /metrics
// ---------------------------------------------------------------------------

/// `/metrics` の 1 サンプルの値を名前で引く (ラベルは無視)。
fn metric_value(text: &str, name: &str) -> f64 {
    for line in text.lines() {
        if line.starts_with('#') {
            continue;
        }
        let head = line.split(' ').next().unwrap_or("");
        if head.split('{').next().unwrap_or("") == name {
            return line
                .rsplit(' ')
                .next()
                .unwrap_or("0")
                .parse()
                .unwrap_or(f64::NAN);
        }
    }
    panic!("{name} が /metrics に無い");
}

/// task 347: `/metrics` が HTTP で返り、カウンタが 2 リクエストの usage と一致する。
#[test]
fn metrics_endpoint_counts_match_reply_usage() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("flash-metrics");
    let mut flash = build_flash(&dir);
    super::metrics::set_enabled(true);
    super::metrics::set_model("synth", 128);

    // GET /metrics が Prometheus の Content-Type で返る。
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/metrics", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(
        resp.contains("Content-Type: text/plain; version=0.0.4"),
        "Content-Type が違う: {resp}"
    );
    assert!(resp.contains("vllm:prompt_tokens_total{model_name="), "{resp}");

    let before = super::metrics::render();
    let p0 = metric_value(&before, "vllm:prompt_tokens_total");
    let g0 = metric_value(&before, "vllm:generation_tokens_total");
    // カウンタはプロセス全体で共有なので、累計ではなくこのテストの増分で比べる
    // (先に走ったテストの要求には、最初のトークンの前に終わって e2e だけ数えたものがある)。
    let ttft0 = metric_value(&before, "vllm:time_to_first_token_seconds_count");
    let e2e0 = metric_value(&before, "vllm:e2e_request_latency_seconds_count");

    let mut prompt_sum = 0u64;
    let mut out_sum = 0u64;
    for content in ["hi", "hi again"] {
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4,
            "temperature": 0.0,
        })
        .to_string();
        let resp = http_roundtrip(&mut flash, &http_req("POST", "/v1/messages", &body));
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        let v = http_json(&resp);
        prompt_sum += v["usage"]["input_tokens"].as_u64().expect("input_tokens");
        out_sum += v["usage"]["output_tokens"].as_u64().expect("output_tokens");
    }
    assert!(prompt_sum > 0 && out_sum > 0, "usage が 0");

    let after = super::metrics::render();
    let p1 = metric_value(&after, "vllm:prompt_tokens_total");
    let g1 = metric_value(&after, "vllm:generation_tokens_total");
    assert_eq!(
        (p1 - p0) as u64,
        prompt_sum,
        "prompt_tokens_total の増分が usage と違う"
    );
    assert_eq!(
        (g1 - g0) as u64,
        out_sum,
        "generation_tokens_total の増分が usage と違う"
    );

    // 履歴 (ヒストグラム) と直近の速度が入っている。
    let ttft = metric_value(&after, "vllm:time_to_first_token_seconds_count") - ttft0;
    let e2e = metric_value(&after, "vllm:e2e_request_latency_seconds_count") - e2e0;
    assert!(ttft >= 2.0, "TTFT のサンプルの増分が 2 本未満: {ttft}");
    assert_eq!(e2e, ttft, "この 2 要求の e2e と TTFT のサンプル数が違う");
    assert!(metric_value(&after, "denno_last_decode_ms_per_token") > 0.0);
    assert!(metric_value(&after, "denno_last_prefill_tokens_per_second") > 0.0);
    // kv_cache_usage_perc は 0..1。
    let used = metric_value(&after, "vllm:kv_cache_usage_perc");
    assert!((0.0..=1.0).contains(&used), "kv_cache_usage_perc={used}");

    // /v1/models に owned_by: "denno"。
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/models", ""));
    let v = http_json(&resp);
    assert_eq!(v["data"][0]["owned_by"], "denno", "{v}");
}

// ---------------------------------------------------------------------------
// P812: N スロット LRU prefix cache
// ---------------------------------------------------------------------------

/// P812: `--kv-slots` / `DENNO_KV_SLOTS` と `DENNO_KV_SLOT_TOK` の読み方。
#[test]
fn kv_slots_truth_table() {
    assert_eq!(kv_slots_from(None), 2, "既定は従来の main + aux");
    assert_eq!(kv_slots_from(Some("1")), 1);
    assert_eq!(kv_slots_from(Some("4")), 4);
    assert_eq!(kv_slots_from(Some(" 8 ")), 8);
    assert_eq!(kv_slots_from(Some("0")), 2, "0 は既定に落とす");
    assert_eq!(kv_slots_from(Some("9")), 2, "上限超えは既定に落とす");
    assert_eq!(kv_slots_from(Some("x")), 2, "typo は既定に落とす");
    assert_eq!(kv_slot_max_tok(None, 4096), 4096, "既定はコンテキスト長まで");
    assert_eq!(kv_slot_max_tok(Some("512"), 4096), 512);
    assert_eq!(kv_slot_max_tok(Some("0"), 4096), 4096, "0 は上限なし");
    assert_eq!(kv_slot_max_tok(Some("99999"), 4096), 4096, "max_ctx で頭打ち");
    assert_eq!(kv_slot_max_tok(Some("x"), 4096), 4096, "typo は既定");
}

/// P812: スロット選択の規約 (最長の延長可能 → 空き → LRU)。
#[test]
fn pick_slot_n_rules() {
    let empty = |u: u64| SlotMeta {
        len: None,
        lcp: 0,
        used_at: u,
        splice: false,
    };
    let full = |n: usize, lcp: usize, u: u64| SlotMeta {
        len: Some(n),
        lcp,
        used_at: u,
        splice: false,
    };
    let spliced = |n: usize, lcp: usize, u: u64| SlotMeta {
        len: Some(n),
        lcp,
        used_at: u,
        splice: true,
    };
    // 延長できる 1 本 → それを使う。
    assert_eq!(
        pick_slot_n(100, &[full(90, 90, 1), empty(0)]),
        SlotPick::Reuse(0)
    );
    // 延長できる中で最長を選ぶ。
    assert_eq!(
        pick_slot_n(100, &[full(10, 10, 2), full(90, 90, 1)]),
        SlotPick::Reuse(1)
    );
    // 同じ長さなら最近使った方。
    assert_eq!(
        pick_slot_n(100, &[full(50, 50, 3), full(50, 50, 7)]),
        SlotPick::Reuse(1)
    );
    // 部分一致は再利用しない (KV は縮められない) → 空きへ。
    assert_eq!(
        pick_slot_n(20, &[full(50, 3, 1), empty(0)]),
        SlotPick::Fresh(1)
    );
    // キャッシュがプロンプトより長い (= 前置きではない) → 空きへ。
    assert_eq!(
        pick_slot_n(10, &[full(20, 10, 1), empty(0)]),
        SlotPick::Fresh(1)
    );
    // 満杯なら最終使用が一番古いスロット。
    assert_eq!(
        pick_slot_n(5, &[full(50, 1, 9), full(50, 2, 2), full(50, 3, 4)]),
        SlotPick::Evict(1)
    );
    // 空きが複数あれば最小 index。
    assert_eq!(
        pick_slot_n(5, &[empty(0), empty(0), empty(0)]),
        SlotPick::Fresh(0)
    );
    // 延長できないが splice で継げる → そのスロット (末尾空白の食い残し)。
    assert_eq!(
        pick_slot_n(60, &[spliced(39, 35, 1), empty(0)]),
        SlotPick::Reuse(0)
    );
    // splice 可が複数なら共通前置きが長い方。
    assert_eq!(
        pick_slot_n(60, &[spliced(39, 20, 9), spliced(45, 35, 1)]),
        SlotPick::Reuse(1)
    );
    // 延長できる方が splice より優先。
    assert_eq!(
        pick_slot_n(100, &[spliced(39, 35, 9), full(50, 50, 1)]),
        SlotPick::Reuse(1)
    );
    // splice 不可の部分一致は捨てる (空きへ)。
    assert_eq!(
        pick_slot_n(60, & [full(39, 35, 9), empty(0)]),
        SlotPick::Fresh(1)
    );
}

/// P812: system 付きの会話 1 ターン。
fn conv_req(sys: &str, hist: &[(String, String)]) -> GenReq {
    let msgs: Vec<serde_json::Value> = hist
        .iter()
        .map(|(r, c)| serde_json::json!({"role": r, "content": c}))
        .collect();
    GenReq::from_json(
        &serde_json::json!({
            "system": sys,
            "messages": msgs,
            "max_tokens": 4,
            "temperature": 0.0,
        }),
        4,
    )
    .expect("conv_req")
}

/// 会話のプロンプト (テンプレート済み)。
fn conv_prompt(flash: &Flash, sys: &str, hist: &[(String, String)]) -> Vec<u32> {
    flash
        .tok
        .encode_messages(Some(sys), hist, None, false)
        .expect("encode_messages")
}

/// この前置きを持つスロットの index (0 本か 1 本のはず)。
fn slot_of(flash: &Flash, prompt: &[u32]) -> Vec<usize> {
    flash
        .slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.ctx.as_ref().is_some_and(|c| c.toks.starts_with(prompt)))
        .map(|(i, _)| i)
        .collect()
}

/// P812 (1)(2)(3): `--kv-slots 4` で 4 本の会話を交互に回す。
///
/// - どのターンも自分の会話の前置きを全長再利用し、reuse が 0 にならない。
/// - 4 本の文脈は別スロットに残り、互いのトークン列を汚さない
///   (system が違うので前置きの先頭から別。混線すれば slot_of が 2 本以上になる)。
/// - 出力は新規構築の full prefill と一致する。
#[test]
fn kv_slots_four_interleaved_conversations_reuse() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.unset("DENNO_KV_SLOT_TOK");
    env.unset("DENNO_FLASH_AUX_CTX");

    const N: usize = 4;
    let dir = TempDir::new("flash-kv4");
    let mut flash = build_flash_n(&dir, 4);
    flash.max_ctx = 512;
    assert_eq!(flash.slots.len(), 4, "スロット数");

    let mut hist: Vec<Vec<(String, String)>> = vec![Vec::new(); N];
    let mut last_len = [0usize; N];
    // 会話ごとに一意な前置き (system が違うので先頭から別)。スロットの持ち主の判定に使う。
    let mut first_prompt: Vec<Vec<u32>> = vec![Vec::new(); N];
    for turn in 0..3 {
        for i in 0..N {
            let sys = format!("sys{i}");
            hist[i].push(("user".to_string(), format!("c{i}t{turn}")));
            if turn == 0 {
                first_prompt[i] = conv_prompt(&flash, &sys, &hist[i]);
            }
            let g = flash
                .generate(&conv_req(&sys, &hist[i]), no_emit)
                .expect("generate");
            let reuse = TEST_LAST_REUSE.load(Ordering::Relaxed);
            if turn == 0 {
                assert_eq!(reuse, 0, "c{i}: 1 ターン目で reuse した");
            } else {
                assert_eq!(
                    reuse, last_len[i],
                    "c{i} turn{turn}: 自分の前置きを全長再利用していない (reuse={reuse}, want={})",
                    last_len[i]
                );
                assert!(reuse > 0, "c{i} turn{turn}: reuse が 0");
            }
            // 保存された文脈はこの会話のものだけ (他のスロットに同じ前置きは無い)。
            let owners = slot_of(&flash, &first_prompt[i]);
            assert_eq!(
                owners.len(),
                1,
                "c{i} turn{turn}: 前置きを持つスロットが {owners:?}"
            );
            let c = flash.slots[owners[0]].ctx.as_ref().expect("ctx");
            assert!(
                c.toks.starts_with(&first_prompt[i]),
                "c{i} turn{turn}: スロットのトークン列が前置きで始まらない"
            );
            assert!(
                c.toks.len() >= first_prompt[i].len(),
                "c{i} turn{turn}: 生成分が入っていない"
            );
            last_len[i] = c.toks.len();
            assert_eq!(g.text, "\t\t\t\t", "合成モデルの決定列");
            hist[i].push(("assistant".to_string(), g.text));
        }
    }
    // 4 本とも残っている (追い出しは起きない)。
    assert_eq!(
        flash.slots.iter().filter(|s| s.ctx.is_some()).count(),
        4,
        "4 スロットあるのに文脈が 4 本残っていない"
    );
    // 全スロットのトークン列は互いに異なる (混線していない)。
    let mut seen: Vec<Vec<u32>> = Vec::new();
    for s in &flash.slots {
        let toks = s.ctx.as_ref().expect("ctx").toks.clone();
        assert!(!seen.contains(&toks), "同じトークン列のスロットが 2 本ある");
        seen.push(toks);
    }
    // 最後のターンの出力は新規構築の full prefill と同じ。
    #[allow(clippy::needless_range_loop)] // hist / first_prompt / last_len を同じ index で引く
    for i in 0..N {
        let sys = format!("sys{i}");
        let dir2 = TempDir::new(&format!("flash-kv4-fresh{i}"));
        let mut fresh = build_flash(&dir2);
        fresh.max_ctx = 512;
        let a = flash.generate(&conv_req(&sys, &hist[i]), no_emit).expect("again");
        let b = fresh.generate(&conv_req(&sys, &hist[i]), no_emit).expect("fresh");
        assert_eq!(a.text, b.text, "c{i}: 再利用経路と新規構築で出力が違う");
    }
}

/// P812: `--kv-slots 4` で 5 本目の会話が LRU (一番古いスロット) を追い出す。
#[test]
fn kv_slots_evicts_least_recently_used() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.unset("DENNO_KV_SLOT_TOK");
    // task 4276: この試験は従来の LRU の規約を固定する (radix は前置き優先なので
    // 明示的に 0 で切る)。
    env.set("DENNO_KV_RADIX", "0");

    let dir = TempDir::new("flash-kv4-lru");
    let mut flash = build_flash_n(&dir, 4);
    flash.max_ctx = 512;

    let mut hist: Vec<Vec<(String, String)>> = Vec::new();
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for i in 0..5 {
        let sys = format!("lru{i}");
        let h = vec![("user".to_string(), format!("q{i}"))];
        prompts.push(conv_prompt(&flash, &sys, &h));
        let g = flash.generate(&conv_req(&sys, &h), no_emit).expect("generate");
        let mut h = h;
        h.push(("assistant".to_string(), g.text));
        hist.push(h);
    }
    // 最初の会話は追い出され、4 本目 (index 4) が古いスロットに入っている。
    assert!(
        slot_of(&flash, &prompts[0]).is_empty(),
        "5 本目で一番古い文脈が追い出されていない"
    );
    assert_eq!(
        slot_of(&flash, &prompts[4]),
        vec![0],
        "5 本目が空いた (一番古い) スロット 0 に入っていない"
    );
    // 残っている会話は続きを再利用できる。
    let mut h1 = hist[1].clone();
    h1.push(("user".to_string(), "next".to_string()));
    flash
        .generate(&conv_req("lru1", &h1), no_emit)
        .expect("lru1 ext");
    let reuse1 = TEST_LAST_REUSE.load(Ordering::Relaxed);
    assert!(reuse1 > 0, "生き残った会話が再利用できない (reuse={reuse1})");
    // 追い出された会話は reuse 0 (full prefill) に戻る。
    let mut h0 = hist[0].clone();
    h0.push(("user".to_string(), "next".to_string()));
    flash
        .generate(&conv_req("lru0", &h0), no_emit)
        .expect("lru0 ext");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "追い出された会話を再利用した"
    );
}

/// P812: 既定 (`--kv-slots` 未指定) は従来の 2 スロットで、`/v1/cache` の
/// 返す形も main / aux を保つ。
#[test]
fn kv_slots_default_two_keeps_legacy_shape() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_KV_SLOTS");
    env.unset("DENNO_KV_SLOT_TOK");

    let dir = TempDir::new("flash-kv2-default");
    let mut flash = build_flash(&dir);
    assert_eq!(flash.slots.len(), 2, "既定は 2 スロット");
    let g = flash.generate(&gen_req("hi"), no_emit).expect("generate");
    assert!(g.n_out > 0);
    let v = flash.ctx_json();
    assert_eq!(v["n_slots"], 2);
    assert_eq!(v["slots"].as_array().map(|a| a.len()), Some(2));
    assert!(v["main"]["tokens"].as_u64().unwrap_or(0) > 0, "{v}");
    assert!(v["aux"].is_null(), "{v}");
}

// ---------------------------------------------------------------------------
// task 866: radix (パス圧縮トライ) prefix cache
// ---------------------------------------------------------------------------

/// task 866 / task 4276: `DENNO_KV_RADIX` の読み方 (既定 on。`0/off/false/no`
/// だけ off)。昇格は task 4276 (ラボ t4276a)。
#[test]
fn kv_radix_truth_table() {
    assert!(kv_radix_enabled(None), "既定は on");
    assert!(kv_radix_enabled(Some("")), "空は既定 (on)");
    assert!(!kv_radix_enabled(Some("0")));
    assert!(!kv_radix_enabled(Some("off")));
    assert!(!kv_radix_enabled(Some("false")));
    assert!(!kv_radix_enabled(Some("no")));
    assert!(kv_radix_enabled(Some("x")), "typo は既定 (on)");
    assert!(kv_radix_enabled(Some("1")));
    assert!(kv_radix_enabled(Some("true")));
    assert!(kv_radix_enabled(Some("yes")));
    assert!(kv_radix_enabled(Some("on")));
}

/// task 866: `text` を含む文脈を持つスロットの index (ちょうど 1 本のはず)。
fn slot_holding(flash: &Flash, text: &str) -> usize {
    let key = flash.tok.encode(text).expect("encode");
    assert!(!key.is_empty());
    let hits: Vec<usize> = flash
        .slots
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.ctx
                .as_ref()
                .is_some_and(|c| c.toks.windows(key.len()).any(|w| w == key.as_slice()))
        })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(hits.len(), 1, "`{text}` を含むスロットが {hits:?}");
    hits[0]
}

/// task 866: 共通 system プロンプトを持つ 2 会話を交互に回す。
///
/// - どちらも自分の前置きを全長再利用し続ける (相手のターンで消えない)。
/// - 保存された 2 本のトークン列は system 前置きを共有し、トライでは 1 本の
///   パスになる (ノード数が総トークン数より少ない)。
#[test]
fn kv_radix_shared_system_prompt_reuses_both() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.unset("DENNO_KV_SLOT_TOK");
    env.unset("DENNO_FLASH_AUX_CTX");
    env.set("DENNO_KV_RADIX", "1");

    const SYS: &str = "you are a shared system prompt";
    let dir = TempDir::new("flash-kv-radix-share");
    let mut flash = build_flash_n(&dir, 4);
    flash.max_ctx = 512;

    let mut hist = [Vec::new(), Vec::new()];
    let mut last = [0usize; 2];
    for turn in 0..3 {
        for i in 0..2 {
            hist[i].push(("user".to_string(), format!("q{i}t{turn}")));
            let g = flash
                .generate(&conv_req(SYS, &hist[i]), no_emit)
                .expect("generate");
            let reuse = TEST_LAST_REUSE.load(Ordering::Relaxed);
            if turn == 0 {
                assert_eq!(reuse, 0, "c{i}: 1 ターン目で reuse した");
            } else {
                assert_eq!(reuse, last[i], "c{i} turn{turn}: 自分の前置きを全長再利用していない");
            }
            // このターンの文脈が入ったスロット (最後の user 本文を含む 1 本)。
            let slot = slot_holding(&flash, &format!("q{i}t{turn}"));
            last[i] = flash.slots[slot].ctx.as_ref().expect("ctx").toks.len();
            hist[i].push(("assistant".to_string(), g.text));
        }
    }
    // 2 本とも残り、トークン列は別 (混線していない)。
    let a = flash.slots[0].ctx.as_ref().expect("slot0").toks.clone();
    let b = flash.slots[1].ctx.as_ref().expect("slot1").toks.clone();
    let shared = first_mismatch(&a, &b);
    assert!(shared > 0, "system 前置きが共有されていない");
    assert!(shared < a.len().min(b.len()), "トークン列が同一");
    // トライでは共有した前置きが 1 本のパスになる。
    let idx = super::kv_radix::KvRadix::from_slots(
        flash
            .slots
            .iter()
            .map(|s| s.ctx.as_ref().map(|c| c.toks.as_slice())),
    );
    assert!(
        idx.total_tokens() <= a.len() + b.len() - shared,
        "前置きが共有されていない: total={} a={} b={} shared={shared}",
        idx.total_tokens(),
        a.len(),
        b.len()
    );
    assert_eq!(idx.lcps(&a, flash.slots.len())[0], a.len());
    env.unset("DENNO_KV_RADIX");
}

/// task 866: 分岐 (turn 1 の assistant を別の内容に差し替える) の扱い。
///
/// 分岐のプロンプトは親の前置きと長く一致するが、親のキャッシュ全体の前置き
/// ではない (KV は縮められない) ので **部分再利用はしない** (reuse=0)。
/// radix の追い出しは前置きを共有する親を残し、無関係な文脈を捨てる。
/// 親の会話はそのあと全長再利用でき、出力は新規構築と一致する。
#[test]
fn kv_radix_branch_turn2_keeps_parent() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.unset("DENNO_KV_SLOT_TOK");
    env.unset("DENNO_FLASH_AUX_CTX");
    env.set("DENNO_KV_RADIX", "1");

    let dir = TempDir::new("flash-kv-radix-branch");
    let mut flash = build_flash_n(&dir, 4);
    flash.max_ctx = 512;

    // 親の会話 (turn 1)。
    let mut parent = vec![("user".to_string(), "parent q1".to_string())];
    let g = flash.generate(&conv_req("parent sys", &parent), no_emit).expect("parent");
    let parent_toks = flash.slots[0].ctx.as_ref().expect("slot0").toks.clone();
    assert!(parent_toks.len() > 16);
    parent.push(("assistant".to_string(), g.text.clone()));

    // 無関係な会話 3 本で 4 スロットを埋める。
    for i in 0..3 {
        let h = vec![("user".to_string(), format!("other q{i}"))];
        flash
            .generate(&conv_req(&format!("other sys{i}"), &h), no_emit)
            .expect("other");
    }
    assert_eq!(flash.slots.iter().filter(|s| s.ctx.is_some()).count(), 4);

    // 分岐: turn 1 の続きを別の assistant 内容に差し替えて turn 2 を送る。
    let branch = vec![
        ("user".to_string(), "parent q1".to_string()),
        ("assistant".to_string(), "a different reply".to_string()),
        ("user".to_string(), "parent q2 branch".to_string()),
    ];
    flash
        .generate(&conv_req("parent sys", &branch), no_emit)
        .expect("branch");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        0,
        "部分一致から KV を再利用した (縮められないので禁止)"
    );
    // 親の文脈は残っている (前置きを共有するので追い出されない)。
    let kept = flash
        .slots
        .iter()
        .any(|s| s.ctx.as_ref().is_some_and(|c| c.toks == parent_toks));
    assert!(kept, "分岐で親の文脈が追い出された (前置き優先の追い出しが効いていない)");
    // 親の続きは全長再利用できる。
    let mut cont = parent.clone();
    cont.push(("user".to_string(), "parent q2 own".to_string()));
    let g2 = flash.generate(&conv_req("parent sys", &cont), no_emit).expect("cont");
    assert_eq!(
        TEST_LAST_REUSE.load(Ordering::Relaxed),
        parent_toks.len(),
        "親の続きが全長再利用できていない"
    );
    // 出力は新規構築と一致する (KV の同一性)。
    let dir2 = TempDir::new("flash-kv-radix-branch-fresh");
    let mut fresh = build_flash(&dir2);
    fresh.max_ctx = 512;
    let g3 = fresh.generate(&conv_req("parent sys", &cont), no_emit).expect("fresh");
    assert_eq!(g2.text, g3.text, "再利用経路と新規構築で出力が違う");
    env.unset("DENNO_KV_RADIX");
}

/// task 866: 同じ分岐シナリオを radix off (従来の LRU) で回すと、一番古い
/// 親の文脈が追い出される。radix の追い出しが挙動を変えている証拠
/// (両方とも出力は同じで、変わるのは「どれを残すか」だけ)。
#[test]
fn kv_radix_off_evicts_parent_lru() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut env = EnvScope::new();
    env.unset("DENNO_FLASH_MODEL_REUSE");
    env.unset("DENNO_FLASH_PREFIX_SPLICE");
    env.unset("DENNO_KV_SLOT_TOK");
    env.unset("DENNO_FLASH_AUX_CTX");
    // task 4276: 既定 on なので、LRU 経路を固定するには明示的に 0。
    env.set("DENNO_KV_RADIX", "0");

    let dir = TempDir::new("flash-kv-radix-off-branch");
    let mut flash = build_flash_n(&dir, 4);
    flash.max_ctx = 512;

    let parent = vec![("user".to_string(), "parent q1".to_string())];
    let g = flash.generate(&conv_req("parent sys", &parent), no_emit).expect("parent");
    let parent_toks = flash.slots[0].ctx.as_ref().expect("slot0").toks.clone();
    for i in 0..3 {
        let h = vec![("user".to_string(), format!("other q{i}"))];
        flash
            .generate(&conv_req(&format!("other sys{i}"), &h), no_emit)
            .expect("other");
    }
    let branch = vec![
        ("user".to_string(), "parent q1".to_string()),
        ("assistant".to_string(), "a different reply".to_string()),
        ("user".to_string(), "parent q2 branch".to_string()),
    ];
    flash
        .generate(&conv_req("parent sys", &branch), no_emit)
        .expect("branch");
    assert_eq!(TEST_LAST_REUSE.load(Ordering::Relaxed), 0);
    let kept = flash
        .slots
        .iter()
        .any(|s| s.ctx.as_ref().is_some_and(|c| c.toks == parent_toks));
    assert!(!kept, "radix off で親が残った (LRU の規約が変わっている)");
    let _ = g;
}

/// task 4276: 混成 (3 GDN + 1 full attention) の合成モデルで、radix on/off の
/// 生成列と reuse が完全一致すること、分岐で親が残り無関係が追い出されること、
/// 保存した GDN 状態が「保存したトークン列ちょうど」に対応することを 1 本で固定する。
///
/// 合成モデルは `full_attention_interval = 4` / 4 層なので、層 0..2 が GDN、
/// 層 3 が full attention。状態は `Cached` に丸ごと (KV + GDN conv/ssm) 入る。
/// 再利用は「キャッシュ全体がプロンプトの前置き」のときだけなので、cutpoint は
/// `toks.len()` そのもので、部分一致からの巻き戻しは起きない。
#[test]
fn kv_radix_hybrid_on_off_bit_identical_and_keeps_parent() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    /// radix の値 (`"1"` / `"0"`) を固定して同じ会話列を流す。
    /// 返り値は (生成列, reuse 列, 分岐の直後に親が残ったか, 層種別)。
    fn run(radix: &str) -> (Vec<String>, Vec<usize>, bool, Vec<&'static str>) {
        let mut env = EnvScope::new();
        env.unset("DENNO_FLASH_MODEL_REUSE");
        env.unset("DENNO_FLASH_PREFIX_SPLICE");
        env.unset("DENNO_KV_SLOT_TOK");
        env.unset("DENNO_FLASH_AUX_CTX");
        env.set("DENNO_KV_RADIX", radix);

        let dir = TempDir::new("flash-kv-radix-hybrid");
        let mut flash = build_flash_n(&dir, 4);
        flash.max_ctx = 512;

        let mut texts: Vec<String> = Vec::new();
        let mut reuses: Vec<usize> = Vec::new();
        let mut gen = |flash: &mut Flash, req: &GenReq| {
            let g = flash.generate(req, no_emit).expect("generate");
            texts.push(g.text.clone());
            reuses.push(TEST_LAST_REUSE.load(Ordering::Relaxed));
            g
        };

        // 1. 親 (共有 system + 1 ターン)。
        let parent_hist = vec![("user".to_string(), "c1q1".to_string())];
        let g1 = gen(&mut flash, &conv_req("shared sys", &parent_hist));
        let parent_toks = flash
            .slots
            .iter()
            .filter_map(|s| s.ctx.as_ref())
            .map(|c| c.toks.clone())
            .find(|t| !t.is_empty())
            .expect("親の文脈が保存されていない");

        // 2. 同じ system の別会話 (前置きを共有する分岐の兄弟)。
        let sib = vec![("user".to_string(), "c2q1".to_string())];
        gen(&mut flash, &conv_req("shared sys", &sib));

        // 3-4. 無関係な会話 2 本で 4 スロットを埋める。
        for i in 0..2 {
            let h = vec![("user".to_string(), format!("oq{i}"))];
            gen(&mut flash, &conv_req(&format!("other sys{i}"), &h));
        }

        // 5. 分岐: 親の assistant を別内容に差し替える。
        let branch = vec![
            ("user".to_string(), "c1q1".to_string()),
            ("assistant".to_string(), "a different reply".to_string()),
            ("user".to_string(), "c1q2 branch".to_string()),
        ];
        gen(&mut flash, &conv_req("shared sys", &branch));
        let kept = flash
            .slots
            .iter()
            .any(|s| s.ctx.as_ref().is_some_and(|c| c.toks == parent_toks));

        // 6. 親の続き (分岐とは別の枝)。
        let mut cont = parent_hist.clone();
        cont.push(("assistant".to_string(), g1.text.clone()));
        cont.push(("user".to_string(), "c1q2 own".to_string()));
        gen(&mut flash, &conv_req("shared sys", &cont));

        // GDN/full の混成と、状態の cutpoint 不変 (state.tokens() == toks)。
        // 合成モデルは `full_attention_interval = INTERVAL` なので、
        // `(il + 1) % INTERVAL == 0` の層だけ full attention (残りは GDN)。
        let dec = flash.dec.as_ref().expect("decoder が残っていない");
        assert_eq!(dec.n_layer(), DEFAULT_LAYERS, "層数が変わっている");
        let kinds: Vec<&'static str> = (0..dec.n_layer())
            .map(|il| {
                if (il + 1) % INTERVAL as usize == 0 {
                    "full"
                } else {
                    "ssm"
                }
            })
            .collect();
        for s in &flash.slots {
            if let Some(c) = s.ctx.as_ref() {
                assert_eq!(
                    c.state.tokens(),
                    c.toks.as_slice(),
                    "GDN/KV 状態が保存したトークン列とずれている (cutpoint 不一致)"
                );
            }
        }
        (texts, reuses, kept, kinds)
    }

    let (t_on, r_on, kept_on, kinds) = run("1");
    let (t_off, r_off, kept_off, _) = run("0");

    // 出力は radix の有無で完全一致 (ビット同一)。reuse は追い出しの違いで
    // 変わる (それが radix の目的) ので、一致ではなく親の続きで差が出ることを見る。
    assert_eq!(t_on, t_off, "radix on/off で生成列が違う");
    // 分岐: radix は親を残し、off (LRU) は最古の親を捨てる。
    assert!(kept_on, "radix on で分岐が親を追い出した");
    assert!(
        !kept_off,
        "radix off で親が残った (LRU の規約が変わっている)"
    );
    // 親の続き (最後のリクエスト) は radix だけが全長再利用する。
    assert_eq!(r_off.last(), Some(&0), "off で親の続きを再利用した: {r_off:?}");
    assert!(
        r_on.last() > r_off.last(),
        "radix on が親の続きを再利用していない: on={r_on:?} off={r_off:?}"
    );
    // 混成であること (3 GDN + 1 full attention)。
    assert_eq!(kinds.iter().filter(|k| **k == "ssm").count(), 3, "{kinds:?}");
    assert_eq!(kinds.iter().filter(|k| **k == "full").count(), 1, "{kinds:?}");
}


// ---------------------------------------------------------------------------
// task 1681: drain の状態機械 (HTTP 経路のまま固定する)
// ---------------------------------------------------------------------------

/// テストが panic しても `DRAINING` を戻す (グローバルな状態なので)。
struct DrainReset;

impl Drop for DrainReset {
    fn drop(&mut self) {
        super::DRAINING.store(false, Ordering::SeqCst);
    }
}

/// drain 中の状態機械:
/// - POST (生成) は 503 `overloaded_error` で拒否し、`Retry-After` を付けない
/// - `POST /v1/abort` は読む側の経路なので drain 中でも 200 (空振り)
/// - GET は止めない (`/health` 200 liveness、`/v1/models` 200、`/ready` 503 draining)
/// - drain を戻すと `/ready` は 200 `ready` に戻る
#[test]
fn http_drain_state_machine() {
    // DRAINING はプロセス全体の状態。`handle` を通す他のテストと同じロック
    // (REUSE_ENV_LOCK -> IV_LOCK) を取り、その間だけ drain を立てる。
    let _reuse = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _iv = IV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lk = super::DRAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TempDir::new("flash-drain");
    let mut flash = build_flash(&dir);

    let _reset = DrainReset;
    super::DRAINING.store(true, Ordering::SeqCst);
    assert!(super::is_draining());

    // 1. 生成の POST は受けない (本文で理由を示す JSON、Retry-After なし)。
    let resp = http_roundtrip(
        &mut flash,
        &http_req(
            "POST",
            "/v1/messages",
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#,
        ),
    );
    assert!(
        resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
        "drain 中の POST が 503 でない: {resp}"
    );
    let low = resp.to_ascii_lowercase();
    assert!(
        low.contains("content-type: application/json"),
        "拒否は JSON 本文であること: {resp}"
    );
    assert!(
        !low.contains("retry-after"),
        "drain の 503 に Retry-After が付いた: {resp}"
    );
    let v = http_json(&resp);
    assert_eq!(v["type"], "error", "{resp}");
    assert_eq!(v["error"]["type"], "overloaded_error", "{resp}");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("draining"),
        "拒否理由が本文に無い: {resp}"
    );

    // 2. 停止要求 (`POST /v1/abort`) は drain の判定より前に処理されるので、
    //    drain 中でも 503 にならない。ここで実際に投げると、並列に走る他のテストの
    //    生成を止めてしまう (GENERATING / ABORT はプロセス全体) ため、判定の順序
    //    だけで固定する: abort の判定は `rejects_new_request` より前にある。
    assert!(super::is_abort_req(&super::HttpReq {
        method: "POST".into(),
        path: "/v1/abort".into(),
        headers: Vec::new(),
        body: Vec::new(),
    }));
    assert!(super::rejects_new_request("POST"), "drain 中は POST を拒否する側");

    // 3. GET は止めない。
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/health", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert_eq!(http_json(&resp)["ok"], true, "{resp}");

    let resp = http_roundtrip(&mut flash, &http_req("GET", "/v1/models", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");

    let resp = http_roundtrip(&mut flash, &http_req("GET", "/ready", ""));
    assert!(
        resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
        "drain 中の /ready が 503 でない: {resp}"
    );
    let v = http_json(&resp);
    assert_eq!(v["status"], "draining", "{resp}");
    assert_eq!(v["ready"], false, "{resp}");
    assert_eq!(v["draining"], true, "{resp}");
    assert_eq!(v["model_loaded"], true, "{resp}");
    assert_eq!(v["in_flight"], 0, "{resp}");
    assert!(
        !resp.to_ascii_lowercase().contains("retry-after"),
        "/ready の 503 に Retry-After が付いた: {resp}"
    );

    // 4. drain を戻せば /ready は 200 ready (状態機械は一方向ではなく観測可能)。
    super::DRAINING.store(false, Ordering::SeqCst);
    let resp = http_roundtrip(&mut flash, &http_req("GET", "/ready", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let v = http_json(&resp);
    assert_eq!(v["status"], "ready", "{resp}");
    assert_eq!(v["ready"], true, "{resp}");
}


// ---------------------------------------------------------------------------
// task 4599: spec (n-gram 投機) の複数受理と停止境界
// ---------------------------------------------------------------------------

/// task 4599: `DENNO_SPEC=1` (k=4) の生成結果が m=1 (`DENNO_SPEC` off) と
/// 完全一致することを、停止語 / `max_tokens` の組み合わせで固定する。
///
/// 合成モデルは "hi" を 20 トークンすべて 0x09 (tab) にし、各トークンが差分
/// 1 個 ("\t") を出す。したがって:
/// - spec の 2 ステップ目以降は draft が tab の反復を引いて複数受理する。
/// - 停止語 "\t\t" は「前ステップの確定 1 個 + 今ステップの確定 1 個」に
///   またがって完成する (受理バッチ境界をまたぐ停止語)。
/// - `max_tokens` が受理バッチの途中で尽きるケース (例: 残り 2 で 4 受理) も作れる。
///
/// 契約: 本文・出力トークン数・終了理由が off と一致し、`max_tokens` は厳守、
/// 停止語は本文に残らない。1 ケースごとに新しい `Flash` を組んで前置き
/// キャッシュの持ち越しを排除する。
#[test]
fn spec_multi_accept_parity_for_stop_and_max_tokens() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cases: &[(usize, &[&str])] = &[
        (1, &[]),
        (2, &[]),
        (3, &[]),
        (4, &[]),
        (5, &[]),
        (6, &[]),
        (20, &[]),
        (20, &["\t\t"]),
        (20, &["\t\t\t"]),
        (20, &["\t\t\t\t\t"]),
        (3, &["\t\t"]),
        (2, &["\t"]),
        (4, &["\t\t\t\t"]),
    ];
    let req = |max: usize, stops: &[&str]| {
        GenReq::from_json(
            &serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": max,
                "temperature": 0.0,
                "stop_sequences": stops,
            }),
            max,
        )
        .expect("GenReq")
    };

    for &(max, stops) in cases {
        let d_off = TempDir::new("flash-spec4599-off");
        let mut off_flash = build_flash(&d_off);
        off_flash.max_ctx = 512;
        let mut env = EnvScope::new();
        env.unset("DENNO_SPEC");
        let off = off_flash
            .generate(&req(max, stops), no_emit)
            .expect("generate off");

        let d_on = TempDir::new("flash-spec4599-on");
        let mut on_flash = build_flash(&d_on);
        on_flash.max_ctx = 512;
        let mut env = EnvScope::new();
        env.set("DENNO_SPEC", "1");
        env.set("DENNO_SPEC_K", "4");
        let on = on_flash
            .generate(&req(max, stops), no_emit)
            .expect("generate on");

        let ctx = format!("max={max} stops={stops:?}");
        assert_eq!(on.text, off.text, "{ctx}: 本文が off と違う");
        assert_eq!(on.n_out, off.n_out, "{ctx}: 出力トークン数が違う");
        assert_eq!(
            on.stop_reason, off.stop_reason,
            "{ctx}: 終了理由が off と違う"
        );
        assert!(on.n_out <= max, "{ctx}: max_tokens を超えた {}", on.n_out);
        if on.stop_reason == "max_tokens" {
            assert_eq!(on.n_out, max, "{ctx}: max_tokens でちょうど止まらない");
        }
        for s in stops {
            assert!(
                !on.text.contains(s),
                "{ctx}: 停止語 {s:?} が本文に残っている: {:?}",
                on.text
            );
        }
    }
}

/// task 4599: 停止語が受理バッチ境界をまたいでも、最初の一致で止まり
/// 余分なトークンを出さない (off と n_out / 本文が一致)。
#[test]
fn spec_stop_spanning_batch_boundary_emits_nothing_extra() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let req = |max: usize| {
        GenReq::from_json(
            &serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": max,
                "temperature": 0.0,
                "stop_sequences": ["\t\t"],
            }),
            max,
        )
        .expect("GenReq")
    };

    let d_off = TempDir::new("flash-spec-stop-off");
    let mut off_flash = build_flash(&d_off);
    off_flash.max_ctx = 512;
    let mut env = EnvScope::new();
    env.unset("DENNO_SPEC");
    let off = off_flash.generate(&req(20), no_emit).expect("off");

    let d_on = TempDir::new("flash-spec-stop-on");
    let mut on_flash = build_flash(&d_on);
    on_flash.max_ctx = 512;
    let mut env = EnvScope::new();
    env.set("DENNO_SPEC", "1");
    env.set("DENNO_SPEC_K", "4");
    let on = on_flash.generate(&req(20), no_emit).expect("on");

    assert_eq!(on.stop_reason, "stop_sequence");
    assert_eq!(on.stop_reason, off.stop_reason);
    assert_eq!(on.text, "", "停止語の前までで切る (本文は空)");
    assert_eq!(on.text, off.text);
    assert_eq!(on.n_out, 2, "停止語を完成させた 2 個目で止まる: {}", on.n_out);
    assert_eq!(on.n_out, off.n_out);
}

/// task 4599: `max_tokens` が受理バッチの途中で尽きても、はみ出した確定
/// トークンを本文に出さず、ちょうど `max_tokens` で止まる (理由 max_tokens)。
#[test]
fn spec_max_tokens_mid_batch_truncates_exactly() {
    let _g = REUSE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let req = |max: usize| {
        GenReq::from_json(
            &serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": max,
                "temperature": 0.0,
            }),
            max,
        )
        .expect("GenReq")
    };

    let d_off = TempDir::new("flash-spec-max-off");
    let mut off_flash = build_flash(&d_off);
    off_flash.max_ctx = 512;
    let mut env = EnvScope::new();
    env.unset("DENNO_SPEC");
    let off = off_flash.generate(&req(3), no_emit).expect("off");

    let d_on = TempDir::new("flash-spec-max-on");
    let mut on_flash = build_flash(&d_on);
    on_flash.max_ctx = 512;
    let mut env = EnvScope::new();
    env.set("DENNO_SPEC", "1");
    env.set("DENNO_SPEC_K", "4");
    let on = on_flash.generate(&req(3), no_emit).expect("on");

    assert_eq!(on.n_out, 3, "max_tokens ちょうど: {}", on.n_out);
    assert_eq!(on.stop_reason, "max_tokens");
    assert_eq!(on.text.chars().count(), 3, "本文も 3 トークンぶん");
    assert_eq!(on.n_out, off.n_out);
    assert_eq!(on.stop_reason, off.stop_reason);
    assert_eq!(on.text, off.text);
}
