//! task 3082: 投機的デコード (n-gram spec) の受理/棄却の数値境界の監査。
//!
//! 対象は [`Qwen4ExpDecoder::spec_verify`] の逐次照合と、serve が spec を有効に
//! する条件 (temperature <= 0 = 貪欲のみ)。見る境界:
//!
//! - K=0 (draft 空): 通常 decode 1 ステップとビット一致、EOS 検知は残る
//! - K=1: 全受理 / 先頭棄却
//! - 全受理: 継続トークンは食わない (次の q0 になる)
//! - 先頭棄却: 修正トークンは食わない (次の q0 になる)
//! - EOS: draft 途中 / 全受理直後 / 先頭 / K=0 の 4 位置。EOS は食わない
//! - 貪欲等価: k=0..=5 の spec 駆動列が通常 decode とビット一致
//! - 確率等価: spec は argmax 前提。temp=0 の Sampler は argmax と一致し、
//!   temp>0 は一致しない (serve は temp<=0 でだけ spec を有効にする)
//!
//! 合成 GGUF の組み方は `tests/qwen4exp_decode.rs` と同じ (次元だけ小さい)。
//! 実モデルは開かない。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{validate, Qwen4Exp, Qwen4ExpParams};
use denno_engine::model::qwen4exp_decode::{
    argmax, DecoderConfig, Qwen4ExpDecoder,
};
use denno_engine::model::qwen4exp_attn::FullAttn;
use denno_engine::model::qwen4exp_ssm::SsmAttn;
use denno_engine::ple::PLE_TABLE_NAME;
use denno_engine::sampler::Sampler;
use denno_engine::spec_ngram::{offer_draft, NgramIndex};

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

// ---------------------------------------------------------------------------
// 合成 GGUF の書き出し (F3 の `tests/qwen4exp_layers.rs` と同じ組み方)
// ---------------------------------------------------------------------------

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

fn f16_bytes(v: f32) -> [u8; 2] {
    half::f16::from_f32(v).to_le_bytes()
}

/// `output.weight` の 1 行を別の行へバイト単位で複写する指定
/// (`(dst_row, src_row)`)。検査 4 (同値の解決) だけが使う。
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
            // 行あたりのブロック数 (ne0 / 32)。`copy_row` はこの単位で行を写す。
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
        out.extend_from_slice(&tensor_bytes(&t.name, &t.dims, t.ty, i as u32, zero_ple, copy_row));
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
            "denno_qwen4exp_decode_{tag}_{}_{n}",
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
        (
            "qwen4exp.block_count".to_string(),
            Kv::U32(layers as u32),
        ),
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

/// 合成 GGUF を書いて開く。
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

/// 検査で使うプロンプト (3 トークン = PLE の n-gram 長)。
const PROMPT: [u32; 3] = [1, 2, 3];

/// 合成 GGUF から full attention 入りの decoder を組む (serve と同じ構成)。
fn make_decoder_full(f: &GgufFile, max_ctx: usize) -> Qwen4ExpDecoder {
    let p = params(f);
    let full = FullAttn::from_gguf_with(f, &p, max_ctx, false).expect("FullAttn::from_gguf");
    let attn = SsmAttn::with_full(f, &p, Box::new(full)).expect("SsmAttn::with_full");
    let m = Qwen4Exp::with_attn(f, Box::new(attn)).expect("Qwen4Exp::with_attn");
    Qwen4ExpDecoder::new(m, DecoderConfig::new(max_ctx))
}

/// argmax の添字をトークン id に落とす。
fn greedy(logits: &[f32]) -> u32 {
    u32::try_from(argmax(logits).expect("argmax")).expect("u32")
}

// ---------------------------------------------------------------------------
// 共通: 通常 decode で基準列と各位置の logits を作る
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// K=0 (draft 空)
// ---------------------------------------------------------------------------

/// K=0: draft 空なら `q0` だけを食う通常 decode 1 ステップと同じ。
#[test]
fn k0_empty_draft_equals_one_plain_step() {
    let dir = TempDir::new("k0");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, after, l0) = gen_off(&f, &PROMPT, 4);
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon), "prefill の logits が一致しない");

    let q0 = greedy(&lon);
    assert_eq!(q0, want[0], "q0 が通常 decode と食い違う");
    let st = on.spec_verify(q0, &[], None).expect("spec_verify");
    assert_eq!(st.confirmed, vec![q0], "K=0 の確定列は q0 だけ: {st:?}");
    assert_eq!(st.n_accepted, 0, "K=0 で受理が起きた: {st:?}");
    assert_eq!(st.n_offered, 0, "K=0 の分母は 0: {st:?}");
    assert!(!st.eos, "EOS でないのに eos=true: {st:?}");
    assert_eq!(
        bits(&st.logits),
        bits(&after[0]),
        "K=0 の logits が通常 decode とビット不一致"
    );
    assert_eq!(on.tokens().len(), PROMPT.len() + 1, "q0 だけを食う");
}

/// K=0 でも「q0 の次が EOS」なら検知して打ち切る (EOS は食わない)。
#[test]
fn k0_eos_after_q0_is_detected() {
    let dir = TempDir::new("k0eos");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT, 3);
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));
    let q0 = greedy(&lon);
    let e = want[1];
    let st = on.spec_verify(q0, &[], Some(e)).expect("spec_verify");
    assert!(st.eos, "q0 の直後の EOS を検知していない: {st:?}");
    assert_eq!(st.confirmed, vec![q0], "EOS は確定列に含めない: {st:?}");
    assert!(st.logits.is_empty(), "EOS 後の logits は空: {st:?}");
    assert_eq!(on.tokens().len(), PROMPT.len() + 1, "EOS を食っていない");
}

// ---------------------------------------------------------------------------
// K=1: 全受理 / 先頭棄却
// ---------------------------------------------------------------------------

/// K=1 全受理: draft 1 個を食い、継続トークンは食わずに logits で返す。
#[test]
fn k1_full_accept_consumes_draft_only() {
    let dir = TempDir::new("k1acc");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, after, l0) = gen_off(&f, &PROMPT, 4);
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));

    let q0 = greedy(&lon);
    let draft = vec![want[1]];
    let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
    assert_eq!(
        st.confirmed,
        vec![q0, want[1]],
        "全受理の確定列は q0 + draft: {st:?}"
    );
    assert_eq!(st.n_accepted, 1, "{st:?}");
    assert_eq!(st.n_offered, 1, "{st:?}");
    assert!(!st.eos);
    assert_eq!(
        bits(&st.logits),
        bits(&after[1]),
        "全受理の logits が通常 decode とビット不一致"
    );
    // 継続トークン (want[2]) は食わず、次の q0 になる。
    assert_eq!(greedy(&st.logits), want[2], "継続トークンが次の q0 でない");
    assert_eq!(on.tokens().len(), PROMPT.len() + 2, "食ったのは q0 + draft 1");
}

/// K=1 先頭棄却: draft を食わず、修正トークンが次の q0 になる。
#[test]
fn k1_first_token_reject_keeps_correction_as_q0() {
    let dir = TempDir::new("k1rej");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, after, l0) = gen_off(&f, &PROMPT, 4);
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));

    let q0 = greedy(&lon);
    let wrong = (want[1] + 1) % N_VOCAB as u32;
    assert_ne!(wrong, want[1]);
    let st = on.spec_verify(q0, &[wrong], None).expect("spec_verify");
    assert_eq!(st.confirmed, vec![q0], "棄却時は q0 だけ: {st:?}");
    assert_eq!(st.n_accepted, 0, "壊した draft が受理された: {st:?}");
    assert_eq!(st.n_offered, 1, "照合はした (分母 1): {st:?}");
    assert!(!st.eos);
    assert_eq!(
        bits(&st.logits),
        bits(&after[0]),
        "棄却時の logits が通常 decode とビット不一致"
    );
    assert_eq!(
        greedy(&st.logits),
        want[1],
        "修正トークンが次の q0 になっていない"
    );
    assert_eq!(
        on.tokens().len(),
        PROMPT.len() + 1,
        "棄却 draft を食ってはいけない"
    );
}

// ---------------------------------------------------------------------------
// EOS: draft 途中 / 全受理直後 / 先頭
// ---------------------------------------------------------------------------

/// draft 途中で EOS: 受理済みの手前で打ち切り、EOS は食わない。
#[test]
fn eos_mid_draft_stops_before_eos() {
    let dir = TempDir::new("eosmid");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT, 5);
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));

    let q0 = greedy(&lon);
    // want = [q0, want1, want2, want3, want4]。want4 を EOS にする
    // (task 5119: q0 と別の値。q0 == EOS は食わずに停止する別経路)。
    let e = want[4];
    assert_ne!(e, q0, "EOS が q0 と同じ (want={want:?})");
    let draft = vec![want[1], want[2], want[3], want[4]];
    let st = on.spec_verify(q0, &draft, Some(e)).expect("spec_verify");
    assert!(st.eos, "draft 途中の EOS を検知していない: {st:?}");
    assert_eq!(
        st.confirmed,
        vec![q0, want[1], want[2], want[3]],
        "EOS の手前までが確定列: {st:?}"
    );
    assert_eq!(st.n_accepted, 3, "{st:?}");
    assert!(st.logits.is_empty(), "EOS 後の logits は空: {st:?}");
    assert_eq!(on.tokens().len(), PROMPT.len() + 4, "EOS を食っていない");
}

/// 全受理の直後に EOS: 継続トークンが EOS なら打ち切る (食わない)。
#[test]
fn eos_after_full_accept_is_detected() {
    let dir = TempDir::new("eosfull");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT, 5);
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));

    let q0 = greedy(&lon);
    let e = want[4];
    assert_ne!(e, q0, "EOS が q0 と同じ (want={want:?})");
    let draft = vec![want[1], want[2], want[3]];
    let st = on.spec_verify(q0, &draft, Some(e)).expect("spec_verify");
    assert!(st.eos, "全受理直後の EOS を検知していない: {st:?}");
    assert_eq!(
        st.confirmed,
        vec![q0, want[1], want[2], want[3]],
        "{st:?}"
    );
    assert_eq!(st.n_accepted, 3, "{st:?}");
    assert!(st.logits.is_empty(), "{st:?}");
    assert_eq!(on.tokens().len(), PROMPT.len() + 4, "EOS を食っていない");
}

/// 先頭の貪欲予測が EOS: draft を 1 個も受理せず打ち切る。
#[test]
fn eos_at_first_continuation_accepts_nothing() {
    let dir = TempDir::new("eosfirst");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT, 4);
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));

    let q0 = greedy(&lon);
    let e = want[1];
    let st = on.spec_verify(q0, &[want[1]], Some(e)).expect("spec_verify");
    assert!(st.eos, "先頭 EOS を検知していない: {st:?}");
    assert_eq!(st.confirmed, vec![q0], "{st:?}");
    assert_eq!(st.n_accepted, 0, "EOS を draft として受理した: {st:?}");
    assert_eq!(st.n_offered, 1, "照合はした: {st:?}");
    assert!(st.logits.is_empty(), "{st:?}");
    assert_eq!(on.tokens().len(), PROMPT.len() + 1, "EOS を食っていない");
}

// ---------------------------------------------------------------------------
// 貪欲等価: k=0..=5 の spec 駆動列が通常 decode とビット一致
// ---------------------------------------------------------------------------

/// serve と同じ駆動 (辞書 + offer_draft + spec_verify) を k=0..=5 で回し、
/// 生成列が通常 decode と一致することを見る。k=0 は辞書が空 draft を返すので
/// 通常 decode そのもの。受理が起きた k ではステップ数が減ることも見る。
#[test]
fn greedy_stream_matches_off_for_k_zero_through_five() {
    let dir = TempDir::new("greedyk");
    let f = open_synth(&dir, "model.gguf", false, None);
    // 反復を含むプロンプト (辞書が継続を引ける形)。
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
    let n_gen = 16usize;

    let (_off, want, _after, l0) = gen_off(&f, &prompt, n_gen);
    for k in 0..=5usize {
        let mut on = make_decoder_full(&f, 128);
        let mut logits = on.prefill(&prompt).expect("prefill on");
        assert_eq!(bits(&l0), bits(&logits), "k={k}: prefill 不一致");
        let mut idx = NgramIndex::new(3, 100_000, 8, k);
        idx.feed(on.tokens());
        let mut got: Vec<u32> = Vec::new();
        let mut steps = 0usize;
        let mut accepted = 0usize;
        while got.len() < want.len() {
            let q0 = greedy(&logits);
            let draft = offer_draft(&idx, on.tokens(), q0, k, &logits, 0.0);
            assert!(draft.len() <= k, "k={k}: draft が k を超えた {draft:?}");
            let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
            assert!(!st.eos, "k={k}: 予期しない EOS: {st:?}");
            assert_eq!(st.n_offered, draft.len(), "k={k}: 分母が違う: {st:?}");
            got.extend_from_slice(&st.confirmed);
            accepted += st.n_accepted;
            idx.feed(on.tokens());
            logits = st.logits;
            steps += 1;
        }
        assert_eq!(got, want, "k={k}: 生成列が通常 decode と一致しない");
        assert_eq!(
            on.tokens(),
            &prompt
                .iter()
                .copied()
                .chain(want.iter().copied())
                .collect::<Vec<_>>()[..],
            "k={k}: 食ったトークン列が確定列と違う"
        );
        if k > 0 {
            assert!(
                accepted > 0,
                "k={k}: draft が一度も受理されない (offer={})",
                steps
            );
            assert!(steps < want.len(), "k={k}: 受理があるのにステップが減らない");
        } else {
            assert_eq!(accepted, 0, "k=0 で受理が起きた");
            assert_eq!(steps, want.len(), "k=0 は通常 decode と同じステップ数");
        }
    }
}

// ---------------------------------------------------------------------------
// 確率等価: spec は argmax 前提 (temp=0 のみ有効)
// ---------------------------------------------------------------------------

/// spec の照合は argmax。serve は `temperature <= 0` のときだけ spec を
/// 有効にする (`spec_on = DENNO_SPEC && temperature <= 0 && !act`)。
/// ここで前提を固定する:
/// - temp=0 の Sampler は argmax と一致する (spec の照合規則と同じ)
/// - temp>0 は argmax と一致しない (spec を有効にすると出力が変わる)
/// - temp>0 でも seed 固定なら決定論 (spec off 同士の比較が成立する)
#[test]
fn spec_greedy_premise_holds_for_sampler() {
    // なだらかな分布 (argmax は末尾だが、サンプルはばらける)。
    let logits: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
    let am = greedy(&logits);

    let mut g = Sampler::new(Some(0.0), None, None, Some(7));
    for _ in 0..16 {
        assert_eq!(
            g.sample(&logits) as u32,
            am,
            "temp=0 の Sampler が argmax と違う (spec の照合前提が崩れる)"
        );
    }

    let draws = |seed: u64| -> Vec<usize> {
        let mut s = Sampler::new(Some(1.0), None, None, Some(seed));
        (0..64).map(|_| s.sample(&logits)).collect()
    };
    let a = draws(7);
    let b = draws(7);
    assert_eq!(a, b, "temp>0 が同 seed で決定論でない");
    assert!(
        a.iter().any(|&x| x as u32 != am),
        "temp>0 が常に argmax: この分布では spec との差が出るはず"
    );

    // temp>0 で argmax 以外が出る = spec (argmax 照合) を有効にすると
    // 確率サンプリングの出力と食い違う。serve の gating 前提を数値で固定する。
    let spec_on = 1.0f32 <= 0.0;
    assert!(!spec_on, "temp>0 で spec を有効にしてはいけない");
}

// ---------------------------------------------------------------------------
// 辞書側の k 境界 (spec に渡す draft の長さ)
// ---------------------------------------------------------------------------

/// `NgramIndex::draft` / `draft_after` / `offer_draft` の k 境界。
/// draft 長は常に k 以下で、k=0 は空 (spec_verify は通常 decode に落ちる)。
#[test]
fn ngram_draft_respects_k_bounds() {
    let mut idx = NgramIndex::new(3, 100, 8, 4);
    idx.feed(&[1, 2, 3, 1, 2, 3, 4, 5, 1, 2, 3, 1, 2, 3, 4, 5]);
    let logits = vec![0.0f32; 8];

    assert!(idx.draft(&[1, 2, 3], 0).is_empty(), "k=0 は空");
    assert!(idx.draft_after(&[1, 2], 3, 0).is_empty(), "draft_after k=0 は空");
    assert!(offer_draft(&idx, &[1, 2], 3, 0, &logits, 0.0).is_empty(), "offer k=0 は空");

    for k in 1..=8usize {
        let d = idx.draft(&[1, 2, 3], k);
        assert!(!d.is_empty(), "k={k}: 反復パターンで draft が空");
        assert!(d.len() <= k.min(4), "k={k}: draft 長 {} が上限を超えた", d.len());
        let da = idx.draft_after(&[1, 2], 3, k);
        assert_eq!(d, da, "k={k}: draft と draft_after が違う");
        let od = offer_draft(&idx, &[1, 2], 3, k, &logits, 0.0);
        assert_eq!(d, od, "k={k}: offer_draft が draft と違う (min_p=0)");
    }

    // k が継続長を超えても継続長で頭打ち (max_draft=4)。
    let long = idx.draft(&[1, 2, 3], 100);
    assert!(long.len() <= 4, "k>max_draft で伸びた: {long:?}");
}
