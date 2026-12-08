//! task 5119: 投機的デコードの EOS / stop / max_ctx / OOV 受理境界の監査。
//!
//! 対象は公開 API だけ:
//!
//! - [`denno_engine::model::qwen4exp_decode::Qwen4ExpDecoder::spec_verify`]
//!   (合成 GGUF の小さな Qwen4Exp。実モデルは開かない)
//! - [`denno_engine::spec_ngram::NgramIndex`] / `offer_draft`
//!
//! 固定する不変条件 (fail-closed):
//!
//! 1. `q0` が EOS なら **食わない**。`confirmed` は空、`eos = true`、
//!    `logits` は空、`tokens` / KV は 1 トークンも進まない。
//!    max_ctx が埋まっていてもエラーではなく EOS 停止を返す。
//! 2. draft の途中 / 末尾 / 全受理後の bonus で EOS に到達したら、EOS も
//!    その後ろの draft も食わない (post-EOS leak なし)。
//! 3. 語彙外の draft token ID は照合で必ず外れ、食わない (panic しない)。
//! 4. `max_ctx` の残りが 0 / 1 のとき draft は正確に切り詰められ、
//!    `n_offered` / `confirmed` / `tokens` の長さが一致する。
//! 5. 0 / 1 トークンのプロンプトでも spec 出力は通常 decode とビット一致。
//! 6. 反復トークン・ゼロ上限の n-gram 辞書で draft は上限内・非 panic。
//!
//! CPU-only・ネットワーク無し・決定的。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{validate, Qwen4Exp, Qwen4ExpParams};
use denno_engine::model::qwen4exp_attn::FullAttn;
use denno_engine::model::qwen4exp_decode::{argmax, DecoderConfig, Qwen4ExpDecoder};
use denno_engine::model::qwen4exp_ssm::SsmAttn;
use denno_engine::ple::PLE_TABLE_NAME;
use denno_engine::spec_ngram::{offer_draft, NgramIndex};

// ===========================================================================
// 合成 GGUF (tests/specdec_math_bounds_3082.rs と同じ組み方。次元だけ小さい)
// ===========================================================================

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

enum Kv {
    U32(u32),
    F32(f32),
    Str(&'static str),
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
    ne / bs * type_size(ty)
        + if ne.is_multiple_of(bs) {
            0
        } else {
            type_size(ty)
        }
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

fn f16_bytes(v: f32) -> [u8; 2] {
    half::f16::from_f32(v).to_le_bytes()
}

/// `output.weight` の 1 行を別の行へバイト単位で複写する指定
/// (`(dst_row, src_row)`)。
type CopyRow = Option<(usize, usize)>;

/// テンソルの中身。**有限値だけ**を作る (スケール欄を乱数にすると NaN になる)。
fn tensor_bytes(
    name: &str,
    dims: &[u64],
    ty: u32,
    seed: u32,
    zero_ple: bool,
    copy_row: CopyRow,
) -> Vec<u8> {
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
            let bpr = (dims[0] / 32).max(1) as usize;
            for blk in 0..nb / 34 {
                let o = blk * 34;
                let src = match copy_row {
                    Some((dst, s)) if name == "output.weight" && blk / bpr == dst => {
                        s * bpr + blk % bpr
                    }
                    _ => blk,
                };
                b[o..o + 2].copy_from_slice(&f16_bytes(0.02));
                for j in 0..32u32 {
                    let q = ((j as i32 + src as i32 * 3 + seed as i32 * 7) % 11) - 5;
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
            let zero = zero_ple && name == PLE_TABLE_NAME;
            for blk in 0..nb / 18 {
                let o = blk * 18;
                b[o..o + 2].copy_from_slice(&f16_bytes(if zero { 0.0 } else { 0.02 }));
                if zero {
                    for j in 0..16 {
                        b[o + 2 + j] = 0;
                    }
                }
            }
        }
        other => panic!("テストヘルパ未対応の型 {other}"),
    }
    b
}

fn write_gguf(
    path: &Path,
    kvs: &[(String, Kv)],
    tensors: &[TensorSpec],
    zero_ple: bool,
    copy_row: CopyRow,
) {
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
        out.extend_from_slice(&tensor_bytes(
            &t.name, &t.dims, t.ty, i as u32, zero_ple, copy_row,
        ));
        out.resize(align_up(out.len(), ALIGN), 0);
    }
    std::fs::write(path, out).expect("テスト GGUF の書き出し");
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "denno_specdec_mtp_4439_{tag}_{}_{n}",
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
// 小さな合成モデル (構造は目録どおり・次元だけ小さい)
// ---------------------------------------------------------------------------

const N_EMBD: u64 = 256;
const N_VOCAB: u64 = 8;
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

fn synth_kvs(layers: usize) -> Vec<(String, Kv)> {
    let mut ratios = vec![0u32; layers];
    for (il, r) in ratios.iter_mut().enumerate() {
        if (il + 1) % INTERVAL as usize == 0 {
            *r = RATIO;
        }
    }
    vec![
        ("general.architecture".to_string(), Kv::Str("qwen4exp")),
        ("general.alignment".to_string(), Kv::U32(ALIGN as u32)),
        ("qwen4exp.block_count".to_string(), Kv::U32(layers as u32)),
        ("qwen4exp.context_length".to_string(), Kv::U32(1024)),
        (
            "qwen4exp.embedding_length".to_string(),
            Kv::U32(N_EMBD as u32),
        ),
        (
            "qwen4exp.attention.head_count".to_string(),
            Kv::U32(N_HEAD as u32),
        ),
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
        (
            "qwen4exp.expert_count".to_string(),
            Kv::U32(N_EXPERT as u32),
        ),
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
        (
            "qwen4exp.ssm.state_size".to_string(),
            Kv::U32(SSM_STATE as u32),
        ),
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
        (
            "qwen4exp.ple.ngram_size".to_string(),
            Kv::U32(PLE_NGRAM as u32),
        ),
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
        (
            "tokenizer.ggml.tokens".to_string(),
            Kv::ArrStr(vec![String::new(); N_VOCAB as usize]),
        ),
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
        ts(p("attn_q.weight"), vec![N_EMBD, 2 * N_HEAD * HEAD], TY_Q8_0),
        ts(p("attn_k.weight"), vec![N_EMBD, N_HEAD_KV * HEAD], TY_Q8_0),
        ts(p("attn_v.weight"), vec![N_EMBD, N_HEAD_KV * HEAD], TY_Q8_0),
        ts(p("attn_q_norm.weight"), vec![HEAD], TY_F32),
        ts(p("attn_k_norm.weight"), vec![HEAD], TY_F32),
        ts(
            p("attn_output.weight"),
            vec![N_HEAD * HEAD, N_EMBD],
            TY_Q8_0,
        ),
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
            PLE_TABLE_NAME,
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

fn open_synth(dir: &TempDir, name: &str, zero_ple: bool, copy_row: CopyRow) -> GgufFile {
    let path = dir.path(name);
    write_gguf(
        &path,
        &synth_kvs(DEFAULT_LAYERS),
        &synth_tensors(DEFAULT_LAYERS),
        zero_ple,
        copy_row,
    );
    GgufFile::open(&path).expect("合成 GGUF を開けない")
}

fn params(f: &GgufFile) -> Qwen4ExpParams {
    validate(f).expect("validate")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 合成 GGUF から full attention 入りの decoder を組む (serve と同じ構成)。
fn make_decoder_full(f: &GgufFile, max_ctx: usize) -> Qwen4ExpDecoder {
    let p = params(f);
    let full = FullAttn::from_gguf_with(f, &p, max_ctx, false).expect("FullAttn::from_gguf");
    let attn = SsmAttn::with_full(f, &p, Box::new(full)).expect("SsmAttn::with_full");
    let m = Qwen4Exp::with_attn(f, Box::new(attn)).expect("Qwen4Exp::with_attn");
    Qwen4ExpDecoder::new(m, DecoderConfig::new(max_ctx))
}

fn greedy(logits: &[f32]) -> u32 {
    u32::try_from(argmax(logits).expect("argmax")).expect("u32")
}

/// 通常 decode で `n` トークン貪欲生成し、(decoder, 生成列, 各トークン食い
/// 終わり直後の logits, prefill 直後の logits) を返す。
fn gen_off(
    f: &GgufFile,
    prompt: &[u32],
    n: usize,
) -> (Qwen4ExpDecoder, Vec<u32>, Vec<Vec<f32>>, Vec<f32>) {
    let mut d = make_decoder_full(f, 128);
    let mut logits = d.prefill(prompt).expect("prefill");
    let l0 = logits.clone();
    let mut want = Vec::with_capacity(n);
    let mut after = Vec::with_capacity(n);
    for _ in 0..n {
        let id = greedy(&logits);
        want.push(id);
        logits = d.step(id).expect("step");
        after.push(logits.clone());
    }
    (d, want, after, l0)
}
// ===========================================================================
// 1. q0 == EOS は食わない (task 5119 の修正点)
// ===========================================================================

/// `q0` が EOS のとき、engine は EOS を KV に食わずに停止する。
///
/// 旧実装は `feed_one(q0)` を先に呼んでいたので、呼び出し側が誤って
/// `q0 == eos` を渡すと EOS が `tokens` / KV に入り、`confirmed` にも
/// 混ざった (post-EOS leak)。serve は呼ぶ前に break するが、engine の
/// 公開 API 契約として fail-closed にする。
#[test]
fn q0_equal_eos_is_not_consumed() {
    let dir = TempDir::new("q0eos");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
    let (_off, want, _after, l0) = gen_off(&f, &prompt, 8);
    let mut on = make_decoder_full(&f, 128);
    let lp = on.prefill(&prompt).expect("prefill");
    assert_eq!(bits(&lp), bits(&l0), "prefill が通常 decode と違う");
    let q0 = greedy(&lp);
    assert_eq!(q0, want[0]);

    // q0 を EOS として渡す。draft は「本来の継続」なので、旧実装なら
    // q0 を食って draft の照合まで進んでしまう。
    let draft = vec![want[1], want[2], want[3]];
    let st = on
        .spec_verify(q0, &draft, Some(q0))
        .expect("q0 == EOS はエラーではなく EOS 停止");
    assert!(st.eos, "EOS を検知していない: {st:?}");
    assert!(st.confirmed.is_empty(), "EOS (q0) を確定列に入れた: {st:?}");
    assert!(st.logits.is_empty(), "EOS 後の logits がある: {st:?}");
    assert_eq!(st.n_accepted, 0, "{st:?}");
    assert_eq!(st.n_offered, 0, "照合していないのに分母が非 0: {st:?}");
    assert_eq!(on.tokens(), &prompt[..], "EOS を KV に食った");

    // 状態は「prompt まで食った」のまま。q0 を EOS なしで食うと通常
    // decode と同じ logits になる (KV が壊れていないことの証明)。
    let st2 = on.spec_verify(q0, &[], None).expect("spec_verify (続き)");
    assert_eq!(st2.confirmed, vec![q0]);
    assert!(!st2.eos);
    let mut off = make_decoder_full(&f, 128);
    off.prefill(&prompt).expect("prefill off");
    let lg = off.step(q0).expect("step off");
    assert_eq!(
        bits(&st2.logits),
        bits(&lg),
        "EOS 停止後の KV が通常 decode と違う"
    );
}

/// max_ctx が埋まっていても、q0 == EOS はエラーではなく EOS 停止を返す。
#[test]
fn q0_equal_eos_at_full_context_stops_without_error() {
    let dir = TempDir::new("q0eosfull");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![1, 2, 3];
    let max_ctx = prompt.len() + 1;
    let mut on = make_decoder_full(&f, max_ctx);
    let l = on.prefill(&prompt).expect("prefill");
    let fill = greedy(&l);
    // 残り 1 スロットを通常 step で埋める (これで tokens.len() == max_ctx)。
    on.step(fill).expect("step");
    assert_eq!(on.tokens().len(), max_ctx);
    let e = 3u32;
    let st = on
        .spec_verify(e, &[4, 5], Some(e))
        .expect("full context + q0 == EOS はエラーにしない");
    assert!(st.eos, "{st:?}");
    assert!(st.confirmed.is_empty(), "{st:?}");
    assert!(st.logits.is_empty(), "{st:?}");
    assert_eq!(on.tokens().len(), max_ctx, "満杯の KV を進めた");
}

// ===========================================================================
// 2. EOS が draft の途中 / bonus にあるとき後続を食わない
// ===========================================================================

#[test]
fn eos_mid_draft_never_feeds_eos_or_later_draft() {
    let dir = TempDir::new("eosmid");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![2, 4, 6, 1, 3, 5, 7]; // want=[1,1,1,2,5,1,..]
    let (_off, want, _after, _l0) = gen_off(&f, &prompt, 8);
    assert_eq!(want[..6], [1, 1, 1, 2, 5, 1]);

    // EOS = want[3] (draft index 2)。draft は 4 本。受理は 2 本で止まる。
    let eos = want[3];
    let mut on = make_decoder_full(&f, 128);
    on.prefill(&prompt).expect("prefill");
    let draft = vec![want[1], want[2], want[3], want[4]];
    let st = on
        .spec_verify(want[0], &draft, Some(eos))
        .expect("spec_verify");
    assert!(st.eos, "{st:?}");
    assert_eq!(st.n_accepted, 2, "{st:?}");
    assert_eq!(st.confirmed, want[..3].to_vec(), "EOS 前だけが確定: {st:?}");
    assert!(st.logits.is_empty(), "{st:?}");
    assert!(!st.confirmed.contains(&eos), "EOS が確定列に漏れた: {st:?}");
    let mut eaten = prompt.clone();
    eaten.extend_from_slice(&st.confirmed);
    assert_eq!(on.tokens(), &eaten[..], "EOS 以降を食った");
    assert_eq!(on.tokens().len(), prompt.len() + 3);

    // EOS が「全受理後の bonus」でも confirmed には入らず logits は空。
    // q0 と別の値になるプロンプトを使う (want[5] != want[0])。
    let prompt_a: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3];
    let (_oa, want_a, _aa, _la) = gen_off(&f, &prompt_a, 8);
    assert_eq!(want_a[..6], [1, 5, 1, 5, 5, 3]);
    let eos2 = want_a[5];
    assert_ne!(eos2, want_a[0], "bonus の EOS が q0 と同じだと別経路になる");
    let mut on2 = make_decoder_full(&f, 128);
    on2.prefill(&prompt_a).expect("prefill");
    let draft2 = vec![want_a[1], want_a[2], want_a[3], want_a[4]];
    let st2 = on2
        .spec_verify(want_a[0], &draft2, Some(eos2))
        .expect("spec_verify bonus");
    assert!(st2.eos, "{st2:?}");
    assert_eq!(st2.n_accepted, 4, "{st2:?}");
    assert_eq!(st2.confirmed, want_a[..5].to_vec());
    assert!(st2.logits.is_empty());
    assert_eq!(
        on2.tokens().len(),
        prompt_a.len() + 5,
        "bonus の EOS を食った"
    );
}

// ===========================================================================
// 3. 語彙外 draft / 反復 draft
// ===========================================================================

#[test]
fn out_of_vocab_draft_is_never_fed() {
    let dir = TempDir::new("oov");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
    let (_off, want, _after, l0) = gen_off(&f, &prompt, 8);
    let mut on = make_decoder_full(&f, 128);
    on.prefill(&prompt).expect("prefill");
    let q0 = greedy(&l0);
    // 語彙 (N_VOCAB=8) 外の ID を先頭に置く。貪欲と一致しないので必ず棄却。
    for oov in [N_VOCAB as u32, u32::MAX, u32::MAX - 1] {
        let draft = vec![oov, want[1], want[2]];
        let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
        assert_eq!(st.n_accepted, 0, "OOV {oov} が受理された: {st:?}");
        assert_eq!(st.confirmed, vec![q0], "{st:?}");
        assert_eq!(on.tokens().len(), prompt.len() + 1, "OOV を食った");
        assert!(st.logits.iter().all(|v| v.is_finite()), "logits が非有限");
        // 次のステップのために q0 を通常 decode で戻す (状態は prompt+q0)。
        on.reset();
        on.prefill(&prompt).expect("prefill again");
    }
}

#[test]
fn repeated_identical_draft_tokens_are_matched_not_fed_blindly() {
    let dir = TempDir::new("repeat");
    let f = open_synth(&dir, "model.gguf", false, None);
    // 貪欲列が 1,1,1,... と反復するプロンプト (4439 と同じ列)。
    let prompt: Vec<u32> = vec![2, 4, 6, 1, 3, 5, 7];
    let (_off, want, _after, _l0) = gen_off(&f, &prompt, 8);
    assert_eq!(want[..4], [1, 1, 1, 2]);
    let mut on = make_decoder_full(&f, 128);
    on.prefill(&prompt).expect("prefill");
    // 同じ値を 4 本並べた draft: 貪欲と一致する限り受理し、外れたら止まる。
    let draft = vec![want[1], want[1], want[1], want[1]];
    let st = on.spec_verify(want[0], &draft, None).expect("spec_verify");
    let expect: Vec<u32> = want[1..]
        .iter()
        .copied()
        .zip(draft.iter().copied())
        .take_while(|(g, d)| g == d)
        .map(|(g, _)| g)
        .collect();
    assert_eq!(st.n_accepted, expect.len(), "受理数: {st:?}");
    assert_eq!(st.confirmed, want[..1 + expect.len()].to_vec(), "{st:?}");
    assert_eq!(on.tokens().len(), prompt.len() + 1 + expect.len());
}

// ===========================================================================
// 4. max_ctx の残り 0 / 1 で draft を正確に切る
// ===========================================================================

#[test]
fn draft_truncated_exactly_at_ctx_room_zero_and_one() {
    let dir = TempDir::new("room01");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![1, 2, 3];
    let (_off, want, _after, _l0) = gen_off(&f, &prompt, 8);

    for room in [0usize, 1] {
        let max_ctx = prompt.len() + 1 + room;
        let mut on = make_decoder_full(&f, max_ctx);
        on.prefill(&prompt).expect("prefill");
        let draft = vec![want[1], want[2], want[3], want[4]];
        let st = on.spec_verify(want[0], &draft, None).expect("spec_verify");
        let expect_n = room.min(draft.len());
        assert_eq!(st.n_offered, expect_n, "room={room}: {st:?}");
        assert_eq!(st.n_accepted, expect_n, "room={room}: {st:?}");
        assert_eq!(st.confirmed, want[..1 + expect_n].to_vec(), "room={room}");
        assert_eq!(
            on.tokens().len(),
            prompt.len() + 1 + expect_n,
            "room={room}: KV 長が違う"
        );
        assert_eq!(
            on.tokens().len(),
            max_ctx,
            "room={room}: 上限ちょうどでない"
        );
        if expect_n < draft.len() {
            assert_eq!(greedy(&st.logits), want[1 + expect_n], "room={room}");
        }
    }
}

// ===========================================================================
// 5. 0 / 1 トークンのプロンプトでも通常 decode と一致
// ===========================================================================

#[test]
fn zero_and_one_token_prompt_spec_matches_plain_decode() {
    let dir = TempDir::new("shortprompt");
    let f = open_synth(&dir, "model.gguf", false, None);

    // 0 トークン: prefill は空プロンプトを拒否するので、q0 を step で食う。
    {
        let mut off = make_decoder_full(&f, 128);
        let q0 = 1u32;
        let mut logits = off.step(q0).expect("step q0");
        let mut want = vec![q0];
        let mut after = vec![logits.clone()];
        for _ in 0..6 {
            let id = greedy(&logits);
            want.push(id);
            logits = off.step(id).expect("step");
            after.push(logits.clone());
        }
        let mut on = make_decoder_full(&f, 128);
        assert!(on.tokens().is_empty());
        let mut got: Vec<u32> = Vec::new();
        while got.len() < want.len() {
            let p = got.len();
            let take = 3.min(want.len() - p - 1);
            let draft: Vec<u32> = want[p + 1..p + 1 + take].to_vec();
            let st = on.spec_verify(want[p], &draft, None).expect("spec_verify");
            assert!(!st.eos, "空履歴");
            got.extend_from_slice(&st.confirmed);
            assert_eq!(bits(&st.logits), bits(&after[got.len() - 1]), "空履歴");
        }
        assert_eq!(got, want, "空履歴の spec が通常 decode と違う");
        assert_eq!(on.tokens(), &want[..]);
    }

    // 1 トークン: prefill して spec を回す。
    {
        let prompt = vec![3u32];
        let (_off, want, after, l0) = gen_off(&f, &prompt, 6);
        let mut on = make_decoder_full(&f, 128);
        let lp = on.prefill(&prompt).expect("prefill");
        assert_eq!(bits(&lp), bits(&l0), "1 トークン prefill");
        let mut got: Vec<u32> = Vec::new();
        while got.len() < want.len() {
            let p = got.len();
            let take = 3.min(want.len() - p - 1);
            let draft: Vec<u32> = want[p + 1..p + 1 + take].to_vec();
            let st = on.spec_verify(want[p], &draft, None).expect("spec_verify");
            assert!(!st.eos, "1 トークン");
            got.extend_from_slice(&st.confirmed);
            assert_eq!(bits(&st.logits), bits(&after[got.len() - 1]), "1 トークン");
        }
        assert_eq!(got, want, "1 トークンの spec が通常 decode と違う");
    }
}

// ===========================================================================
// 6. n-gram 辞書: 反復 / ゼロ上限 / OOV ID
// ===========================================================================

#[test]
fn ngram_repetition_zero_limits_and_big_ids_are_bounded() {
    // 反復列: draft は max_draft 以下で決定的。
    let mut d = NgramIndex::new(3, 64, 8, 4);
    let toks: Vec<u32> = std::iter::repeat([7u32, 8, 9])
        .take(2_000)
        .flatten()
        .collect();
    d.feed(&toks);
    let a = d.draft(&toks, 4);
    let b = d.draft(&toks, 4);
    assert_eq!(a, b, "同じ入力で draft が変わった");
    assert!(a.len() <= 4, "{a:?}");
    assert!(d.len() <= 64, "エントリ上限を超えた");

    // ゼロ上限は「何も引けない」だけで panic しない。
    let mut z = NgramIndex::new(0, 0, 0, 0);
    z.feed(&[1, 2, 3]);
    assert!(z.draft(&[1, 2, 3], 4).is_empty());
    assert!(z.draft_after(&[1, 2], 3, 4).is_empty());
    assert!(z.len() == 0);

    // 語彙外 (u32::MAX) を含む履歴でも辞書は壊れず、draft は入力をそのまま返す。
    let mut big = NgramIndex::new(2, 32, 4, 2);
    big.feed(&[u32::MAX, 1, u32::MAX, 1, u32::MAX, 1]);
    let dr = big.draft(&[u32::MAX, 1], 2);
    assert_eq!(dr, vec![u32::MAX, 1], "{dr:?}");

    // offer_draft: min_p 無効・語彙外 draft[0] でも panic しない。
    let idx = NgramIndex::new(1, 8, 4, 2);
    let mut idx2 = idx;
    idx2.feed(&[5, 6, 5, 7]);
    let d2 = offer_draft(&idx2, &[5], 6, 2, &[0.0f32; 4], 0.0);
    assert_eq!(d2, vec![5, 7], "{d2:?}");
}
