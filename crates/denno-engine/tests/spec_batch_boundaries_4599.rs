//! task 4599: 投機的デコード (n-gram spec) の「1 ステップで複数トークン受理」境界の監査。
//!
//! 対象は [`Qwen4ExpDecoder::spec_verify`] の逐次照合。serve (`serve_flash.rs`) は
//! `spec_verify` が返す `confirmed` を 1 トークンずつ `emit_confirmed` に渡すので、
//! 複数受理時の停止・切り詰め・巻き戻しの正しさは engine 側の
//! `confirmed` / `tokens` / `logits` が m=1 の逐次 decode と一致することに帰着する。
//! ここでは k = 2..=4 の受理で次を固定する:
//!
//! 1. 複数受理の確定列・受理数・`tokens` 長・次ステップ logits が m=1 と一致する。
//! 2. `max_ctx` の残りが draft より短いとき、`draft` をちょうど残りぶんに切り詰め、
//!    `max_ctx` を超えて 1 トークンも食わない (通常 decode の到達点と同じ上限)。
//! 3. EOS が受理列の途中 (2..=4 個目) に来たら、EOS の手前で止まり EOS を食わない
//!    (post-EOS の漏れゼロ)。m=1 で同じ位置まで decode した状態と一致する。
//! 4. 棄却 draft + 修正トークン: 棄却トークンは食わず、KV / GDN 状態が m=1 と一致する
//!    (次の 1 トークンの logits がビット一致 = 状態が 100% 揃っている)。
//!
//! 合成 GGUF の組み方は `tests/specdec_math_bounds_3082.rs` と同じ (次元だけ小さい)。
//! 実モデルは開かない。CPU-only・決定的。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{validate, Qwen4Exp, Qwen4ExpParams};
use denno_engine::model::qwen4exp_attn::FullAttn;
use denno_engine::model::qwen4exp_decode::{argmax, DecoderConfig, Qwen4ExpDecoder};
use denno_engine::model::qwen4exp_ssm::SsmAttn;
use denno_engine::ple::PLE_TABLE_NAME;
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
// 共通: 通常 decode (m=1) の基準列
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

/// 反復を含むプロンプト (n-gram 辞書が長い継続を引ける形)。
const PROMPT_REP: [u32; 10] = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5];

// ---------------------------------------------------------------------------
// 1. k = 2..=4 の複数受理が m=1 と完全一致する
// ---------------------------------------------------------------------------

/// 反復プロンプトで k=2..=4 の spec 駆動列が通常 decode とビット一致し、
/// 受理が実際に複数トークンで起きることを確認する。
///
/// 契約:
/// - 確定列は m=1 の生成列と完全一致する (余分なトークンも欠落も無い)。
/// - 各ステップ後 `tokens` = prompt + 確定列 (KV / GDN も同じ位置)。
/// - 最後の logits は m=1 の同じ位置の logits とビット一致する。
#[test]
fn multi_accept_matches_plain_decode_for_k2_to_k4() {
    let dir = TempDir::new("multiacc");
    let f = open_synth(&dir, "model.gguf", false, None);
    const N_GEN: usize = 16;
    let (_off, want, after, l0) = gen_off(&f, &PROMPT_REP, N_GEN);

    for k in 2..=4usize {
        let mut on = make_decoder_full(&f, 128);
        let mut logits = on.prefill(&PROMPT_REP).expect("prefill on");
        assert_eq!(bits(&l0), bits(&logits), "k={k}: prefill 不一致");
        let mut idx = NgramIndex::new(3, 100_000, 8, k);
        idx.feed(on.tokens());

        let mut got: Vec<u32> = Vec::new();
        let mut max_batch = 0usize;
        while got.len() < want.len() {
            let q0 = greedy(&logits);
            let draft = offer_draft(&idx, on.tokens(), q0, k, &logits, 0.0);
            assert!(draft.len() <= k, "k={k}: draft が k を超えた {draft:?}");
            let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
            assert!(!st.eos, "k={k}: EOS でないのに eos=true");
            max_batch = max_batch.max(st.confirmed.len());
            got.extend_from_slice(&st.confirmed);
            logits = st.logits;
            idx.feed(on.tokens());
            assert_eq!(
                on.tokens().len(),
                PROMPT_REP.len() + got.len(),
                "k={k}: tokens 長が確定列とずれた"
            );
        }
        assert_eq!(got, want, "k={k}: spec の生成列が m=1 と違う");
        assert_eq!(
            on.tokens(),
            &[PROMPT_REP.as_slice(), want.as_slice()].concat()[..],
            "k={k}: 最終 tokens が m=1 と違う"
        );
        assert_eq!(
            bits(&logits),
            bits(&after[N_GEN - 1]),
            "k={k}: 最終 logits が m=1 とビット不一致 (状態がずれている)"
        );
        assert!(
            max_batch >= 2,
            "k={k}: 複数受理が一度も起きなかった (max_batch={max_batch})"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. max_ctx の残りが draft より短い: ちょうど残りぶんに切り詰める
// ---------------------------------------------------------------------------

/// `max_ctx` に収まるのは q0 + 2 トークンだけ、draft は 4 本: 2 本だけ照合し、
/// `max_ctx` を 1 トークンも超えない。通常 decode の到達点と同じ上限。
#[test]
fn max_ctx_truncates_draft_to_exact_room() {
    let dir = TempDir::new("maxctx");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT_REP, 6);

    // prompt(10) + q0(1) + room(2) = 13。
    let max_ctx = PROMPT_REP.len() + 3;
    let mut on = make_decoder_full(&f, max_ctx);
    let lon = on.prefill(&PROMPT_REP).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));
    let q0 = greedy(&lon);
    assert_eq!(q0, want[0]);

    // draft は 4 本 (want[1..5])。room=2 なので 2 本に切り詰められる。
    let draft = vec![want[1], want[2], want[3], want[4]];
    let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
    assert_eq!(st.n_offered, 2, "max_ctx で 2 本に切り詰めるはず: {st:?}");
    assert_eq!(st.confirmed, vec![want[0], want[1], want[2]], "{st:?}");
    assert_eq!(st.n_accepted, 2, "{st:?}");
    assert_eq!(on.tokens().len(), max_ctx, "max_ctx ちょうどまで食う");
    assert_eq!(
        on.tokens(),
        &[PROMPT_REP.as_slice(), &want[..3]].concat()[..]
    );

    // これ以上は 1 トークンも食えない (通常 decode と同じ上限で止まる)。
    assert!(on.step(want[3]).is_err(), "max_ctx を超えて食えてしまった");
    assert_eq!(
        on.tokens().len(),
        max_ctx,
        "失敗した step で tokens が伸びた"
    );
}

/// room = 0 (q0 だけで満杯): draft は 1 本も照合せず、q0 だけ食って止まる。
#[test]
fn max_ctx_zero_room_offers_nothing() {
    let dir = TempDir::new("maxctx0");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT_REP, 4);

    let max_ctx = PROMPT_REP.len() + 1;
    let mut on = make_decoder_full(&f, max_ctx);
    let lon = on.prefill(&PROMPT_REP).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));
    let q0 = greedy(&lon);

    let draft = vec![want[1], want[2], want[3]];
    let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
    assert_eq!(st.n_offered, 0, "room=0 では照合しない: {st:?}");
    assert_eq!(st.confirmed, vec![q0], "{st:?}");
    assert_eq!(on.tokens().len(), max_ctx);
}

// ---------------------------------------------------------------------------
// 3. EOS が受理列の途中 (2..=4 個目) に来る
// ---------------------------------------------------------------------------

/// k=2..=4 で EOS の位置 p=2..=k+1 を総当たりする。EOS は食わず、確定列は
/// EOS の手前まで。`tokens` は m=1 で同じ位置まで decode した状態と一致し、
/// 次の 1 トークンの logits がビット一致する (post-EOS の漏れゼロ)。
///
/// 合成モデルの語彙は 8 なので生成列は同じ値を繰り返す。EOS は「貪欲予測が
/// その値になった位置」でしか検知できないため、`want[..p]` に同じ値が無い
/// (最初に現れる) p だけを使う。2 本のプロンプトで p=2,3,4 を覆う。
#[test]
fn eos_mid_batch_stops_exactly_before_eos() {
    let dir = TempDir::new("eosmid");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompts: [&[u32]; 2] = [&[0, 4, 2], &[2, 1, 5]];
    let mut covered: Vec<(usize, usize)> = Vec::new();

    for prompt in prompts {
        let (_off, want, _after, l0) = gen_off(&f, prompt, 8);
        for k in 2..=4usize {
            for p in 2..=k + 1 {
                if want[..p].contains(&want[p]) {
                    continue;
                }
                covered.push((k, p));
                let mut on = make_decoder_full(&f, 128);
                let lon = on.prefill(prompt).expect("prefill on");
                assert_eq!(bits(&l0), bits(&lon), "prefill 不一致");
                let q0 = greedy(&lon);
                let eos = want[p];
                // 正しい draft (最大 k 本)。EOS 位置まで照合が進む。
                let draft: Vec<u32> = want[1..=k].to_vec();
                let st = on.spec_verify(q0, &draft, Some(eos)).expect("spec_verify");
                assert!(st.eos, "k={k} p={p}: EOS を検知していない: {st:?}");
                assert!(
                    st.logits.is_empty(),
                    "k={k} p={p}: EOS 後の logits は空: {st:?}"
                );
                assert_eq!(
                    st.confirmed,
                    want[..p].to_vec(),
                    "k={k} p={p}: 確定列が EOS の手前まででない"
                );
                assert_eq!(
                    on.tokens(),
                    &[prompt, &want[..p]].concat()[..],
                    "k={k} p={p}: EOS を食った / 余分に食った"
                );
                assert!(
                    !on.tokens()[prompt.len()..].contains(&eos),
                    "k={k} p={p}: EOS が生成トークンに漏れている"
                );

                // 状態が m=1 の同じ位置と一致: 同じ probe を 1 個食わせた logits が
                // ビット一致する (KV + GDN が完全に揃っている証拠)。
                let mut rf = make_decoder_full(&f, 128);
                let mut rl = rf.prefill(prompt).expect("ref prefill");
                for &t in &want[..p] {
                    rl = rf.step(t).expect("ref step");
                }
                // 参照側の logits は EOS を予測している (EOS 位置の確認)。
                assert_eq!(greedy(&rl), eos, "k={k} p={p}: 参照の EOS 位置が違う");
                let probe = (want[p] + 1) % N_VOCAB as u32;
                let a = on.step(probe).expect("spec 側 step");
                let b = rf.step(probe).expect("ref 側 step");
                assert_eq!(
                    bits(&a),
                    bits(&b),
                    "k={k} p={p}: EOS 後の状態が m=1 とずれている"
                );
            }
        }
    }

    // p=2,3,4 のすべてを少なくとも 1 回は踏む (位置の総当たりが痩せていない)。
    for p in 2..=4usize {
        assert!(
            covered.iter().any(|&(_, q)| q == p),
            "EOS 位置 p={p} が一度も試されていない: {covered:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 棄却 draft + 修正トークン: 巻き戻し (食わない) で状態が揃う
// ---------------------------------------------------------------------------

/// 途中棄却: 受理した prefix だけを食い、棄却トークン (修正トークン) は食わない。
/// 次の q0 は修正トークン。状態は m=1 の同じ位置と一致する。
#[test]
fn rejected_draft_leaves_state_aligned_with_plain_decode() {
    let dir = TempDir::new("reject");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT_REP, 8);

    for k in 2..=4usize {
        for acc in 0..k {
            // acc 本は正しく受理、その次を必ず外す。
            let mut on = make_decoder_full(&f, 128);
            let lon = on.prefill(&PROMPT_REP).expect("prefill on");
            assert_eq!(bits(&l0), bits(&lon));
            let q0 = greedy(&lon);

            let mut draft: Vec<u32> = want[1..=k].to_vec();
            let wrong = (draft[acc] + 1) % N_VOCAB as u32;
            assert_ne!(wrong, draft[acc], "N_VOCAB が 1 で外せない");
            draft[acc] = wrong;

            let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
            assert!(!st.eos, "k={k} acc={acc}: EOS でない");
            assert_eq!(
                st.confirmed,
                want[..acc + 1].to_vec(),
                "k={k} acc={acc}: 受理 prefix が違う"
            );
            assert_eq!(st.n_accepted, acc, "k={k} acc={acc}: {st:?}");
            assert_eq!(st.n_offered, k, "k={k} acc={acc}: 照合本数");
            assert_eq!(
                on.tokens(),
                &[PROMPT_REP.as_slice(), &want[..acc + 1]].concat()[..],
                "k={k} acc={acc}: 棄却トークンを食った"
            );
            // 棄却トークンは logits の argmax = 次の q0 になる (修正トークン)。
            assert_eq!(
                greedy(&st.logits),
                want[acc + 1],
                "k={k} acc={acc}: 修正トークンが次の q0 でない"
            );

            // KV / GDN の状態が m=1 の同じ位置と一致する。
            let mut rf = make_decoder_full(&f, 128);
            let mut rl = rf.prefill(&PROMPT_REP).expect("ref prefill");
            for &t in &want[..acc + 1] {
                rl = rf.step(t).expect("ref step");
            }
            assert_eq!(
                greedy(&rl),
                want[acc + 1],
                "k={k} acc={acc}: 参照の次トークンが違う"
            );
            let probe = (want[acc + 1] + 1) % N_VOCAB as u32;
            let a = on.step(probe).expect("spec 側 step");
            let b = rf.step(probe).expect("ref 側 step");
            assert_eq!(
                bits(&a),
                bits(&b),
                "k={k} acc={acc}: 棄却後の状態が m=1 とずれている"
            );
        }
    }
}

/// NgramIndex は確定列 (= 実際に食ったトークン) だけを feed するので、棄却後も
/// 辞書は m=1 と同じ内容になる (同じ末尾で同じ draft を返す)。
#[test]
fn ngram_index_after_reject_matches_plain_feed() {
    let dir = TempDir::new("ngramrej");
    let f = open_synth(&dir, "model.gguf", false, None);
    let (_off, want, _after, l0) = gen_off(&f, &PROMPT_REP, 8);

    let k = 4usize;
    let mut on = make_decoder_full(&f, 128);
    let lon = on.prefill(&PROMPT_REP).expect("prefill on");
    assert_eq!(bits(&l0), bits(&lon));
    let mut idx = NgramIndex::new(3, 100_000, 8, k);
    idx.feed(on.tokens());
    let q0 = greedy(&lon);
    let mut draft: Vec<u32> = want[1..=k].to_vec();
    draft[1] = (draft[1] + 1) % N_VOCAB as u32;
    let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
    idx.feed(on.tokens());

    // m=1 側: spec 側と同じ確定列を feed した辞書と比べる (serve は実際に食った
    // トークンだけを feed するので、両者は同じ列になるはず)。
    let spec_toks = on.tokens().to_vec();
    let mut ri = NgramIndex::new(3, 100_000, 8, k);
    ri.feed(&spec_toks);

    assert_eq!(idx.len(), ri.len(), "エントリ数が違う");
    assert_eq!(idx.fed(), ri.fed(), "feed 済み長が違う");
    let nxt = greedy(&st.logits);
    assert_eq!(
        idx.draft_after(&spec_toks, nxt, k),
        ri.draft_after(&spec_toks, nxt, k),
        "棄却後の辞書が m=1 と違う draft を返す"
    );
}
