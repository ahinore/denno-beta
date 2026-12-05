//! task 4439: 投機的デコード (n-gram / spec_verify) と MTP drafter の
//! 受理境界・EOS/stop 境界・max_tokens 境界・KV 予算/巻き戻し境界の監査。
//!
//! 対象は公開 API だけ:
//!
//! - [`denno_engine::spec_ngram::NgramIndex`] / `offer_draft`
//! - [`denno_engine::model::qwen4exp_decode::Qwen4ExpDecoder::spec_verify`]
//!   (合成 GGUF の小さな Qwen4Exp。実モデルは開かない)
//! - [`denno_engine::model::mtp`] の `MtpModel` / `MtpKvCache` / `KvPolicy`
//!
//! 固定する不変条件:
//!
//! 1. 0 受理 / 部分受理 / 全受理のどの経路でも、確定列と最終 logits が
//!    通常 decode と **ビット一致**し、生成列に重複・欠落が無い。
//! 2. EOS は draft index 0 / 中間 / 末尾 / 全受理後の bonus のどこで現れても
//!    食わない。`confirmed` に EOS は入らず、EOS より後ろの draft も食わない。
//! 3. 複数トークンの stop 列が「受理済みトークン + bonus」に跨っても、
//!    spec_verify は bonus を先に食わないので停止位置を厳密に切り出せる。
//!    停止位置より後ろの確定トークンは本文へ漏れない。
//! 4. max_ctx (= serve の max_tokens に相当するエンジン側の上限) の境界で
//!    draft が切り詰められ、`n_offered` と `confirmed` が一致する。
//!    serve 側の `n_emit = min(confirmed.len(), room)` 相当の駆動でも
//!    max_tokens を 1 トークンも超えない。
//! 5. n-gram 辞書は空 / 単一 / 反復 / ランダム / 大きな u32 の履歴で
//!    panic せず、エントリ数・候補数・draft 長が設定上限に収まり、同じ入力に
//!    対して決定的。
//! 6. MTP の KV 予算は位置数上限で古い行から落ち、`pos_end` は絶対位置のまま
//!    単調。`resync` は保持範囲内だけ戻せる。lm_head 失敗時は KV を 1 行も
//!    残さない。indexer 予算 (`pos >= indexer_top_k`) の境界で draft が
//!    失敗しても KV は変わらない。
//!
//! CPU-only・ネットワーク無し・決定的。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use anyhow::Result;

use denno_engine::gguf::GgufFile;
use denno_engine::model::mtp::{
    expected_tensor_shapes, KvPolicy, MtpConfig, MtpDraft, MtpKvCache, MtpModel,
};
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
// 1. 0 受理 / 部分受理 / 全受理の出力等価
// ===========================================================================

#[derive(Clone, Copy, Debug)]
enum AcceptMode {
    /// 毎ステップ draft 先頭を外して 0 受理。
    None,
    /// 先頭 `n` 個だけ受理し、その次に外れトークンを置く。
    Prefix(usize),
    /// 残りに収まる限り全部受理 (最大 `k`)。
    Full(usize),
}

/// 事前に通常 decode で作った `want` を draft の材料にして spec を回す。
/// 各ステップで「確定列が want の該当区間と一致」「logits が通常 decode の
/// 同位置とビット一致」を検査し、最後に生成列全体の一致を見る。
fn drive_spec_with_known_want(
    f: &GgufFile,
    prompt: &[u32],
    want: &[u32],
    after: &[Vec<f32>],
    mode: AcceptMode,
) {
    let mut on = make_decoder_full(f, 128);
    on.prefill(prompt).expect("prefill on");
    let mut got: Vec<u32> = Vec::new();
    let mut steps = 0usize;
    while got.len() < want.len() {
        let p = got.len();
        let q0 = want[p];
        let remaining = want.len() - p - 1;
        let mut draft: Vec<u32> = Vec::new();
        let expect_acc = match mode {
            AcceptMode::None => {
                // 次の貪欲とは必ず違うトークンを 1 個だけ置く。
                if remaining > 0 {
                    let wrong = (want[p + 1] + 1) % N_VOCAB as u32;
                    draft.push(wrong);
                }
                0
            }
            AcceptMode::Prefix(n) => {
                let take = n.min(remaining);
                draft.extend_from_slice(&want[p + 1..p + 1 + take]);
                if take < remaining {
                    let wrong = (want[p + 1 + take] + 1) % N_VOCAB as u32;
                    draft.push(wrong);
                }
                take
            }
            AcceptMode::Full(k) => {
                let take = k.min(remaining);
                draft.extend_from_slice(&want[p + 1..p + 1 + take]);
                take
            }
        };
        assert!(
            !draft.is_empty() || remaining == 0,
            "step {steps}: draft が空 (remaining={remaining})"
        );
        let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
        assert!(!st.eos, "step {steps}: 予期しない EOS: {st:?}");
        assert_eq!(
            st.n_accepted, expect_acc,
            "step {steps}: 受理数が違う mode={mode:?} draft={draft:?} st={st:?}"
        );
        assert_eq!(
            st.n_offered,
            draft.len(),
            "step {steps}: 分母が違う: {st:?}"
        );
        assert_eq!(
            st.confirmed,
            want[p..p + 1 + expect_acc].to_vec(),
            "step {steps}: 確定列が want と違う mode={mode:?}"
        );
        got.extend_from_slice(&st.confirmed);
        assert_eq!(
            bits(&st.logits),
            bits(&after[got.len() - 1]),
            "step {steps}: logits が通常 decode とビット不一致 mode={mode:?}"
        );
        steps += 1;
        assert!(steps <= want.len() + 2, "spec が進まない");
    }
    assert_eq!(got, want, "生成列が通常 decode と一致しない mode={mode:?}");
    assert_eq!(
        on.tokens(),
        &prompt
            .iter()
            .copied()
            .chain(want.iter().copied())
            .collect::<Vec<_>>()[..],
        "食ったトークン列が確定列と違う mode={mode:?}"
    );
}

#[test]
fn zero_partial_full_accept_match_plain_decode() {
    let dir = TempDir::new("equiv");
    let f = open_synth(&dir, "model.gguf", false, None);
    // 反復を含むプロンプト (draft が当たりやすい)。
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
    let (_off, want, after, l0) = gen_off(&f, &prompt, 14);

    // prefill の logits も通常 decode と一致することから始める。
    let mut probe = make_decoder_full(&f, 128);
    assert_eq!(bits(&l0), bits(&probe.prefill(&prompt).expect("prefill")));

    for mode in [
        AcceptMode::None,
        AcceptMode::Prefix(1),
        AcceptMode::Prefix(2),
        AcceptMode::Prefix(3),
        AcceptMode::Full(1),
        AcceptMode::Full(4),
    ] {
        drive_spec_with_known_want(&f, &prompt, &want, &after, mode);
    }
}

/// 履歴ゼロ (プロンプト空) から spec を始めても通常 decode と一致する。
#[test]
fn empty_prompt_spec_matches_plain_decode() {
    let dir = TempDir::new("emptyprompt");
    let f = open_synth(&dir, "model.gguf", false, None);

    // 参照: 履歴ゼロから q0 を 1 個食い、貪欲で伸ばす。
    let mut off = make_decoder_full(&f, 128);
    let q0 = 1u32;
    let mut logits = off.step(q0).expect("step q0");
    let mut want = vec![q0];
    let mut after = vec![logits.clone()];
    for _ in 0..8 {
        let id = greedy(&logits);
        want.push(id);
        logits = off.step(id).expect("step");
        after.push(logits.clone());
    }

    // spec: prefill 無し (tokens 空) から同じ q0 を渡す。
    let mut on = make_decoder_full(&f, 128);
    assert!(on.tokens().is_empty());
    let mut got = Vec::new();
    let mut p = 0usize;
    while got.len() < want.len() {
        let remaining = want.len() - p - 1;
        let take = 3.min(remaining);
        let draft: Vec<u32> = want[p + 1..p + 1 + take].to_vec();
        let st = on.spec_verify(want[p], &draft, None).expect("spec_verify");
        assert_eq!(st.confirmed, want[p..p + 1 + take].to_vec(), "p={p}");
        got.extend_from_slice(&st.confirmed);
        assert_eq!(bits(&st.logits), bits(&after[got.len() - 1]), "p={p}");
        p = got.len();
    }
    assert_eq!(got, want, "空履歴の spec が通常 decode と違う");
    assert_eq!(on.tokens(), &want[..], "食った列が違う");
}

// ===========================================================================
// 2. EOS: draft index 0 / 中間 / 末尾 / bonus
// ===========================================================================

#[test]
fn eos_at_every_draft_boundary_never_consumes_eos() {
    let dir = TempDir::new("eos");
    let f = open_synth(&dir, "model.gguf", false, None);
    // 貪欲列が同じ値を繰り返すので、EOS の位置ごとに「その位置より前の
    // 貪欲予測に出てこない値」を持つプロンプトを選ぶ。
    let prompt_a: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3]; // want=[1,5,1,5,5,3,..]
    let prompt_c: Vec<u32> = vec![2, 4, 6, 1, 3, 5, 7]; // want=[1,1,1,2,5,..]
    let (_da, want_a, _aa, _la) = gen_off(&f, &prompt_a, 8);
    let (_dc, want_c, _ac, _lc) = gen_off(&f, &prompt_c, 8);
    assert_eq!(want_a[..6], [1, 5, 1, 5, 5, 3]);
    assert_eq!(want_c[..6], [1, 1, 1, 2, 5, 1]);

    // (名前, prompt, want, EOS にするトークン, draft, 期待受理数)
    // want[0]=q0。draft は want[1..] から作る。
    let cases: [(&str, &[u32], &[u32], u32, Vec<u32>, usize); 4] = [
        (
            "index0",
            &prompt_a,
            &want_a,
            want_a[1],
            vec![want_a[1], want_a[2], want_a[3], want_a[4]],
            0,
        ),
        (
            "middle",
            &prompt_c,
            &want_c,
            want_c[3],
            vec![want_c[1], want_c[2], want_c[3], want_c[4]],
            2,
        ),
        (
            "last",
            &prompt_c,
            &want_c,
            want_c[4],
            vec![want_c[1], want_c[2], want_c[3], want_c[4]],
            3,
        ),
        (
            "bonus",
            &prompt_a,
            &want_a,
            want_a[5],
            vec![want_a[1], want_a[2], want_a[3], want_a[4]],
            4,
        ),
    ];

    for (name, prompt, want, eos, draft, want_acc) in cases {
        let mut on = make_decoder_full(&f, 128);
        on.prefill(prompt).expect("prefill");
        let q0 = want[0];
        let st = on.spec_verify(q0, &draft, Some(eos)).expect("spec_verify");
        assert!(st.eos, "{name}: EOS を検知していない: {st:?}");
        assert_eq!(st.n_accepted, want_acc, "{name}: 受理数: {st:?}");
        assert_eq!(
            st.confirmed,
            want[..1 + want_acc].to_vec(),
            "{name}: 確定列: {st:?}"
        );
        assert!(st.logits.is_empty(), "{name}: EOS 後の logits は空: {st:?}");
        // 食った列は prompt + confirmed ちょうど。EOS も EOS 後の draft も
        // 1 個も食っていないことになる (長さと内容の両方で固定)。
        let mut eaten = prompt.to_vec();
        eaten.extend_from_slice(&st.confirmed);
        assert_eq!(on.tokens(), &eaten[..], "{name}: 食った列が違う");
        assert_eq!(
            on.tokens().len(),
            prompt.len() + 1 + want_acc,
            "{name}: EOS を食った (長さが違う)"
        );
    }
}

// ===========================================================================
// 3. 複数トークン stop 列 (受理済み + bonus に跨る)
// ===========================================================================

/// トークン 1 個の決定的な文字列表現。stop 列を一意にする。
fn tok_text(t: u32) -> String {
    format!("[{t}]")
}

/// serve のテキスト走査に相当する最小のエミッタ。
/// 戻り値: (停止後に残るテキスト, 実際に読んだトークン数)。
fn emit_until_stop(tokens: &[u32], stops: &[String]) -> (String, usize) {
    let mut text = String::new();
    let mut fed = 0usize;
    for &t in tokens {
        text.push_str(&tok_text(t));
        fed += 1;
        if let Some(pos) = stops.iter().filter_map(|s| text.find(s)).min() {
            text.truncate(pos);
            return (text, fed);
        }
    }
    (text, fed)
}

#[test]
fn multi_token_stop_spanning_accepted_and_bonus_is_exact() {
    let dir = TempDir::new("stop");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![2, 4, 6, 1, 3, 5, 7]; // want=[1,1,1,2,5,1,..]
    let (_off, want, _after, _l0) = gen_off(&f, &prompt, 8);
    assert_eq!(want[..6], [1, 1, 1, 2, 5, 1]);

    // --- 3a. stop が受理済みトークン 2 個に跨り、その後ろにも受理済みがある ---
    let mut on = make_decoder_full(&f, 128);
    on.prefill(&prompt).expect("prefill");
    let q0 = want[0];
    let draft = vec![want[1], want[2], want[3], want[4]];
    let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
    assert_eq!(st.n_accepted, 4, "全受理のはず: {st:?}");
    assert_eq!(st.confirmed, want[..5].to_vec());

    let stop = format!("{}{}", tok_text(want[2]), tok_text(want[3]));
    let (text, fed) = emit_until_stop(&st.confirmed, &[stop.clone()]);
    assert_eq!(
        fed, 4,
        "stop を完成させたトークンで止まっていない: fed={fed}"
    );
    assert_eq!(
        text,
        format!("{}{}", tok_text(want[0]), tok_text(want[1])),
        "stop より前の本文が違う"
    );
    // stop より後ろの受理済みトークン (want[4]) は本文に出ない。
    assert!(
        !text.contains(&tok_text(want[4])),
        "停止後のトークンが漏れた"
    );

    // --- 3b. stop が「最後の受理トークン + bonus」に跨る ---
    let stop2 = format!("{}{}", tok_text(want[4]), tok_text(want[5]));
    let (only_accepted, fed_a) = emit_until_stop(&st.confirmed, &[stop2.clone()]);
    assert_eq!(
        fed_a,
        st.confirmed.len(),
        "bonus が confirmed に混入している (早すぎる停止): {st:?}"
    );
    assert!(
        !only_accepted.contains(&stop2),
        "bonus 抜きで stop が成立してしまった"
    );
    // bonus は logits の argmax から復元できる (食っていない)。
    let bonus = greedy(&st.logits);
    assert_eq!(bonus, want[5], "bonus が次の q0 でない");
    let mut with_bonus = st.confirmed.clone();
    with_bonus.push(bonus);
    let (text2, fed2) = emit_until_stop(&with_bonus, &[stop2]);
    assert_eq!(fed2, with_bonus.len(), "bonus で stop が完成しない");
    assert_eq!(
        text2,
        format!(
            "{}{}{}{}",
            tok_text(want[0]),
            tok_text(want[1]),
            tok_text(want[2]),
            tok_text(want[3])
        ),
        "stop より前の本文が違う"
    );
}

// ===========================================================================
// 4. max_ctx / max_tokens 境界
// ===========================================================================

#[test]
fn max_ctx_room_truncates_draft_exactly() {
    let dir = TempDir::new("maxctx");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![1, 2, 3];
    let (_off, want, _after, _l0) = gen_off(&f, &prompt, 10);
    let draft_len = 4usize;

    // room = 0, 1, draft_len-1, draft_len, draft_len+1。
    for room in [0usize, 1, draft_len - 1, draft_len, draft_len + 1] {
        let max_ctx = prompt.len() + 1 + room;
        let mut on = make_decoder_full(&f, max_ctx);
        on.prefill(&prompt).expect("prefill");
        let q0 = want[0];
        let draft: Vec<u32> = want[1..1 + draft_len].to_vec();
        let st = on.spec_verify(q0, &draft, None).expect("spec_verify");
        let expect_n = room.min(draft_len);
        assert_eq!(
            st.n_offered, expect_n,
            "room={room}: 分母が切り詰められていない: {st:?}"
        );
        assert_eq!(st.n_accepted, expect_n, "room={room}: 受理数: {st:?}");
        assert_eq!(
            st.confirmed,
            want[..1 + expect_n].to_vec(),
            "room={room}: 確定列: {st:?}"
        );
        assert_eq!(
            on.tokens().len(),
            prompt.len() + 1 + expect_n,
            "room={room}: 食った長さが違う"
        );
        if expect_n < draft_len {
            assert_eq!(
                greedy(&st.logits),
                want[1 + expect_n],
                "room={room}: 切り詰め後の継続が違う"
            );
        }
    }
}

/// serve_flash の spec 経路と同じ規則 (`room = max_tokens - 出力済み`,
/// `n_emit = min(confirmed.len(), room)`) で駆動し、max_tokens を
/// 1 トークンも超えないこと・出力が通常 decode の先頭 prefix と一致する
/// ことを見る。エンジン側の実上限は上の max_ctx テストが固定する。
#[test]
fn max_tokens_budget_emits_exact_prefix() {
    let dir = TempDir::new("maxtok");
    let f = open_synth(&dir, "model.gguf", false, None);
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
    let (_off, want, _after, _l0) = gen_off(&f, &prompt, 12);
    let draft_len = 4usize;

    for max_tokens in [0usize, 1, draft_len - 1, draft_len, draft_len + 1] {
        let mut on = make_decoder_full(&f, 128);
        on.prefill(&prompt).expect("prefill");
        let mut out: Vec<u32> = Vec::new();
        let mut steps = 0usize;
        while out.len() < max_tokens {
            let p = out.len();
            let remaining = want.len() - p - 1;
            if remaining == 0 {
                break;
            }
            let take = draft_len.min(remaining);
            let draft: Vec<u32> = want[p + 1..p + 1 + take].to_vec();
            let st = on.spec_verify(want[p], &draft, None).expect("spec_verify");
            let room = max_tokens - out.len();
            let n_emit = st.confirmed.len().min(room);
            out.extend_from_slice(&st.confirmed[..n_emit]);
            steps += 1;
            assert!(steps <= max_tokens + 1, "進まない");
            if n_emit < st.confirmed.len() {
                break;
            }
        }
        assert!(
            out.len() <= max_tokens,
            "max_tokens={max_tokens}: 超過した {} トークン",
            out.len()
        );
        assert_eq!(
            out,
            want[..max_tokens].to_vec(),
            "max_tokens={max_tokens}: 出力が通常 decode の prefix と違う"
        );
    }
}

// ===========================================================================
// 5. n-gram 辞書の上限・決定性 fuzz
// ===========================================================================

fn lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) as u32
}

#[test]
fn ngram_cache_bounds_and_determinism_under_adversarial_histories() {
    // (max_suffix, max_entries, cand_keep, max_draft)
    let configs = [
        (0usize, 10usize, 4usize, 4usize),
        (1, 1, 1, 1),
        (3, 3, 2, 2),
        (4, 16, 8, 8),
        (3, 100_000, 8, 4),
    ];

    let mut state = 0x0bad_c0de_1234_5678u64;
    let random: Vec<u32> = (0..3000).map(|_| lcg(&mut state)).collect();
    let repetitive: Vec<u32> = (0..3000).map(|i| (i % 7) as u32).collect();
    let constant: Vec<u32> = vec![42; 3000];
    let single = vec![9u32];
    let empty: Vec<u32> = Vec::new();
    let big: Vec<u32> = (0..1000).map(|i| u32::MAX - (i as u32 % 3)).collect();

    let histories: [(&str, &[u32]); 6] = [
        ("empty", &empty),
        ("single", &single),
        ("constant", &constant),
        ("repetitive", &repetitive),
        ("random", &random),
        ("big_u32", &big),
    ];

    for &(max_suffix, max_entries, cand_keep, max_draft) in &configs {
        for (name, hist) in histories {
            let mut idx = NgramIndex::new(max_suffix, max_entries, cand_keep, max_draft);
            // 差分 feed を数回に分けて渡す (境界の継続伸長も踏む)。
            let mut fed = 0usize;
            while fed < hist.len() {
                let step = (fed % 37 + 1).min(hist.len() - fed);
                idx.feed(&hist[..fed + step]);
                fed += step;
                assert_eq!(idx.fed(), fed, "{name}: fed が進んでいない");
            }
            assert!(
                idx.len() <= max_entries,
                "{name}: エントリ数 {} が上限 {max_entries} を超えた",
                idx.len()
            );
            assert_eq!(
                idx.order_len(),
                idx.len(),
                "{name}: FIFO キュー長と map 長が違う"
            );

            // メモリ上限: キー + 候補 + order の素朴な上界。
            let per_key =
                max_suffix * 4 + 16 + cand_keep * (max_draft * 4 + 16) + max_suffix * 4 + 16;
            let bound = max_entries.saturating_mul(per_key);
            assert!(
                idx.footprint_bytes() <= bound,
                "{name}: footprint {} が上界 {bound} を超えた",
                idx.footprint_bytes()
            );

            // draft は k と max_draft の小さい方を超えない。同じ入力に決定的。
            let tails: [&[u32]; 4] = [
                &[],
                &hist[..hist.len().min(1)],
                &hist[hist.len().saturating_sub(2)..],
                hist,
            ];
            for tail in tails {
                for k in [0usize, 1, 2, 4, 9] {
                    let d1 = idx.draft(tail, k);
                    let d2 = idx.draft(tail, k);
                    assert_eq!(d1, d2, "{name}: draft が非決定的");
                    assert!(
                        d1.len() <= k.min(max_draft),
                        "{name}: draft 長 {} が上限 {} を超えた",
                        d1.len(),
                        k.min(max_draft)
                    );
                    if let Some(&q0) = tail.last() {
                        let confirmed = &tail[..tail.len() - 1];
                        assert_eq!(
                            idx.draft_after(confirmed, q0, k),
                            d1,
                            "{name}: draft_after と draft が違う"
                        );
                        let logits = vec![0.0f32; 8];
                        assert_eq!(
                            offer_draft(&idx, confirmed, q0, k, &logits, 0.0),
                            d1,
                            "{name}: offer_draft と draft が違う"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ngram_empty_and_zero_limits_never_draft() {
    let mut idx = NgramIndex::new(3, 100, 8, 4);
    assert!(idx.draft(&[], 4).is_empty());
    assert!(idx.draft_after(&[], 1, 4).is_empty());
    assert!(idx.is_empty());
    idx.feed(&[]);
    assert_eq!(idx.fed(), 0);
    assert!(idx.is_empty());

    for cfg in [
        (0usize, 10usize, 4usize, 4usize),
        (3, 10, 4, 0),
        (3, 10, 0, 4),
        (3, 0, 4, 4),
    ] {
        let mut d = NgramIndex::new(cfg.0, cfg.1, cfg.2, cfg.3);
        d.feed(&[1, 2, 3, 1, 2, 3, 4]);
        assert!(
            d.draft(&[1, 2, 3, 1, 2, 3], 4).is_empty(),
            "cfg={cfg:?}: draft が出た"
        );
        assert!(d.len() <= cfg.1, "cfg={cfg:?}: エントリ上限超過");
    }
}

// ===========================================================================
// 6. MTP: 予算 (KvPolicy) と巻き戻し境界
// ===========================================================================

#[test]
fn kv_policy_parse_boundaries() {
    // 未設定 / 0 は無効。
    assert_eq!(KvPolicy::parse(None, None, 64).unwrap(), KvPolicy::off());
    assert_eq!(
        KvPolicy::parse(Some("0"), Some("0"), 64).unwrap(),
        KvPolicy::off()
    );
    // 位置数はそのまま (前後空白は許す)。
    assert_eq!(
        KvPolicy::parse(Some("1"), None, 64).unwrap().max_pos,
        Some(1)
    );
    assert_eq!(
        KvPolicy::parse(Some(" 7 "), None, 64).unwrap().max_pos,
        Some(7)
    );
    // MiB は行長で割って位置数へ (端数切り捨て)。
    assert_eq!(
        KvPolicy::parse(None, Some("1"), 64).unwrap().max_pos,
        Some(1024 * 1024 / 64)
    );
    // max_pos が優先。
    assert_eq!(
        KvPolicy::parse(Some("3"), Some("1000"), 64)
            .unwrap()
            .max_pos,
        Some(3)
    );
    // 行長 0 で MiB 指定はエラー (換算不能)。
    assert!(KvPolicy::parse(None, Some("1"), 0).is_err());
    // 不正値はエラー。
    assert!(KvPolicy::parse(Some("x"), None, 64).is_err());
    assert!(KvPolicy::parse(None, Some("-1"), 64).is_err());
    // 極端な値は飽和する (panic しない)。
    assert_eq!(
        KvPolicy::parse(Some("18446744073709551615"), None, 64)
            .unwrap()
            .max_pos,
        Some(usize::try_from(u64::MAX).unwrap_or(usize::MAX))
    );
    assert!(KvPolicy::parse(None, Some("18446744073709551615"), 1)
        .unwrap()
        .max_pos
        .is_some());
}

fn kv_row(v: f32, stride: usize) -> (Vec<f32>, Vec<f32>) {
    (vec![v; stride], vec![v + 0.5; stride])
}

#[test]
fn mtp_kv_budget_evicts_oldest_and_resync_is_bounded() {
    let mut kv = MtpKvCache::with_policy(1, 2, KvPolicy { max_pos: Some(3) });
    assert_eq!(kv.stride(), 2);
    for i in 0..5u32 {
        let (k, v) = kv_row(i as f32, 2);
        kv.push_checked(&k, &v).expect("push");
    }
    assert_eq!(kv.len(), 3, "位置上限を超えて保持した");
    assert_eq!(kv.pos_end(), 5, "絶対位置が違う");
    assert_eq!(kv.evicted(), 2, "捨てた行数が違う");
    assert_eq!(kv.k, vec![2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
    assert_eq!(kv.v, vec![2.5, 2.5, 3.5, 3.5, 4.5, 4.5]);

    // 保持範囲の末尾へは戻せる。
    kv.resync(5).expect("resync to pos_end");
    assert_eq!(kv.len(), 3);
    // eviction 済みの位置ちょうどまで戻せる (全行捨てる)。
    kv.resync(2).expect("resync to evicted");
    assert_eq!(kv.len(), 0);
    assert_eq!(kv.pos_end(), 2);
    // それより前 / 持っていない未来はエラー。
    assert!(kv.resync(1).is_err(), "eviction 済みより前に戻せた");
    assert!(kv.resync(3).is_err(), "持っていない位置へ進めた");

    // 不正な行は状態を変えずに弾く。
    let mut kv = MtpKvCache::new(1, 2);
    let (k, v) = kv_row(1.0, 2);
    kv.push_checked(&k, &v).expect("push");
    let before = (kv.k.clone(), kv.v.clone(), kv.pos_end());
    assert!(kv.push_checked(&[1.0], &v).is_err(), "行長不一致を通した");
    assert!(kv.push_checked(&k, &[1.0]).is_err(), "行長不一致を通した");
    assert!(
        kv.push_checked(&[f32::NAN, 0.0], &v).is_err(),
        "NaN を通した"
    );
    assert!(
        kv.push_checked(&k, &[f32::INFINITY, 0.0]).is_err(),
        "inf を通した"
    );
    assert_eq!(
        (kv.k.clone(), kv.v.clone(), kv.pos_end()),
        before,
        "失敗した push が状態を変えた"
    );
}

// ---------------------------------------------------------------------------
// 小さな MTP モデル (tests/mtp_cpu_contract_audit_2197.rs と同じ形)
// ---------------------------------------------------------------------------

fn tiny_cfg() -> MtpConfig {
    MtpConfig {
        n_embd: 8,
        hc: 2,
        low_rank: 4,
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 4,
        n_rot: 2,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        n_expert: 4,
        n_expert_used: 2,
        n_ff_exp: 3,
        n_ff_shexp: 3,
        indexer_n_head: 2,
        indexer_head_dim: 2,
        indexer_top_k: 32,
    }
}

fn val(name: &str, i: usize) -> f32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in name.as_bytes() {
        h = h.wrapping_mul(0x100000001b3) ^ (*b as u64);
    }
    (h.wrapping_add(i as u64).wrapping_mul(2654435761) % 1000) as f32 / 500.0 - 1.0
}

fn write_st(path: &Path, shapes: &[(String, Vec<usize>)]) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape) in shapes {
        let n: usize = shape.iter().product();
        let start = data.len();
        for i in 0..n {
            data.extend_from_slice(&val(name, i).to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let hb =
        serde_json::to_vec(&serde_json::Value::Object(header)).expect("header を JSON にできない");
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&data);
    std::fs::write(path, &out).expect("safetensors を書けない");
}

static MTP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tiny_model(tag: &str) -> (TempDir, MtpConfig, MtpModel) {
    let dir = TempDir::new(tag);
    let cfg = tiny_cfg();
    let p = dir.path(&format!(
        "mtp_{}.safetensors",
        MTP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    write_st(&p, &expected_tensor_shapes(&cfg));
    let m = MtpModel::open_with_config(&p, cfg.clone()).expect("小さなモデルを開けない");
    (dir, cfg, m)
}

const VOCAB: usize = 5;

fn mtp_lm_head(v: &[f32]) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; VOCAB];
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (d, &x) in v.iter().enumerate() {
            acc += x * (((r * 13 + d * 7) % 11) as f32 * 0.21 - 1.0);
        }
        *o = acc;
    }
    Ok(out)
}

fn seed_hidden(cfg: &MtpConfig) -> Vec<f32> {
    (0..cfg.hc * cfg.n_embd)
        .map(|i| (i as f32 * 0.11).sin() * 0.5)
        .collect()
}

fn seed_emb(cfg: &MtpConfig) -> Vec<f32> {
    (0..cfg.n_embd)
        .map(|i| (i as f32 * 0.21).cos() * 0.5)
        .collect()
}

fn emb_of(cfg: &MtpConfig, token: u32) -> Vec<f32> {
    let t = token as usize;
    (0..cfg.n_embd)
        .map(|i| (((t * 7 + i * 3) % 11) as f32 * 0.13) - 0.6)
        .collect()
}

struct Step {
    pos: usize,
    token: u32,
    hidden_next: Vec<f32>,
    hidden_head: Vec<f32>,
}

fn take(d: MtpDraft) -> Step {
    Step {
        pos: d.pos,
        token: d.argmax(),
        hidden_next: d.hidden_next,
        hidden_head: d.hidden_head,
    }
}

fn new_kv(cfg: &MtpConfig) -> MtpKvCache {
    MtpKvCache::new(cfg.n_head_kv, cfg.head_dim)
}

fn draft_step(
    m: &MtpModel,
    kv: &mut MtpKvCache,
    h: &[f32],
    e: &[f32],
    lm: &mut dyn FnMut(&[f32]) -> Result<Vec<f32>>,
) -> Result<Step> {
    m.draft(h, e, kv, lm).map(take)
}

fn reference_decode(m: &MtpModel, cfg: &MtpConfig, n: usize) -> Vec<Step> {
    let mut lm = mtp_lm_head;
    let mut kv = new_kv(cfg);
    let mut h = seed_hidden(cfg);
    let mut e = seed_emb(cfg);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let s = draft_step(m, &mut kv, &h, &e, &mut lm).expect("参照 decode の draft");
        h = s.hidden_next.clone();
        e = emb_of(cfg, s.token);
        out.push(s);
    }
    out
}

/// 予算つき KV で `n` ステップ draft し、各ステップのトークンを返す。
fn draft_tokens_with_kv(m: &MtpModel, cfg: &MtpConfig, kv: &mut MtpKvCache, n: usize) -> Vec<u32> {
    let mut lm = mtp_lm_head;
    let mut h = seed_hidden(cfg);
    let mut e = seed_emb(cfg);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let s = draft_step(m, kv, &h, &e, &mut lm).expect("予算つき draft");
        h = s.hidden_next.clone();
        e = emb_of(cfg, s.token);
        out.push(s.token);
    }
    out
}

#[test]
fn mtp_indexer_budget_boundary_keeps_kv_unchanged() {
    let (_dir, cfg, m) = tiny_model("indexer");
    let mut kv = new_kv(&cfg);
    let mut lm = mtp_lm_head;
    let mut h = seed_hidden(&cfg);
    let mut e = seed_emb(&cfg);
    let top_k = cfg.indexer_top_k;
    for p in 0..top_k {
        let s = draft_step(&m, &mut kv, &h, &e, &mut lm).expect("予算内の draft");
        assert_eq!(s.pos, p);
        h = s.hidden_next;
        e = emb_of(&cfg, s.token);
    }
    assert_eq!(kv.pos_end(), top_k);
    let before = (kv.k.clone(), kv.v.clone());
    // pos == indexer_top_k は draft できない (QSA indexer 予算)。
    let err = m.draft(&h, &e, &mut kv, &mut lm).unwrap_err();
    assert!(
        format!("{err}").contains("indexer_budget"),
        "別のエラー: {err}"
    );
    assert_eq!(kv.pos_end(), top_k, "失敗した draft が位置を進めた");
    assert_eq!((kv.k.clone(), kv.v.clone()), before, "失敗で KV が変わった");
    // 1 つ戻せば再び draft できる。
    kv.resync(top_k - 1).expect("resync");
    let s = draft_step(&m, &mut kv, &h, &e, &mut lm).expect("resync 後の draft");
    assert_eq!(s.pos, top_k - 1);
    assert_eq!(kv.pos_end(), top_k);
}

#[test]
fn mtp_failed_lm_head_leaves_kv_bit_identical_and_retry_matches() {
    let (_dir, cfg, m) = tiny_model("rollback");
    let reference = reference_decode(&m, &cfg, 5);

    let mut kv = new_kv(&cfg);
    let mut lm = mtp_lm_head;
    let mut h = seed_hidden(&cfg);
    let mut e = seed_emb(&cfg);
    for _ in 0..3 {
        let s = draft_step(&m, &mut kv, &h, &e, &mut lm).expect("draft");
        h = s.hidden_next;
        e = emb_of(&cfg, s.token);
    }
    assert_eq!(kv.pos_end(), 3);
    let before = (kv.k.clone(), kv.v.clone(), kv.pos_end());

    let mut failing =
        |_: &[f32]| -> Result<Vec<f32>> { anyhow::bail!("lm_head 失敗 (テスト)") };
    let err = m.draft(&h, &e, &mut kv, &mut failing).unwrap_err();
    assert!(format!("{err}").contains("lm_head"), "別のエラー: {err}");
    assert_eq!(
        (kv.k.clone(), kv.v.clone(), kv.pos_end()),
        before,
        "失敗した draft が KV を残した"
    );

    // 再試行は参照 decode の同位置と一致する。
    let retry = draft_step(&m, &mut kv, &h, &e, &mut lm).expect("再試行");
    assert_eq!(retry.pos, reference[3].pos);
    assert_eq!(retry.token, reference[3].token);
    assert_eq!(bits(&retry.hidden_next), bits(&reference[3].hidden_next));
    assert_eq!(bits(&retry.hidden_head), bits(&reference[3].hidden_head));
    assert_eq!(kv.pos_end(), 4);
}

#[test]
fn mtp_kv_policy_bounds_state_and_is_deterministic() {
    let (_dir, cfg, m) = tiny_model("policy");
    let steps = 6usize;

    // 上限が十分大きいときは無制限と同じ (数値不変)。
    let mut off = new_kv(&cfg);
    let off_tokens = draft_tokens_with_kv(&m, &cfg, &mut off, steps);
    let mut wide =
        MtpKvCache::with_policy(cfg.n_head_kv, cfg.head_dim, KvPolicy { max_pos: Some(64) });
    let wide_tokens = draft_tokens_with_kv(&m, &cfg, &mut wide, steps);
    assert_eq!(off_tokens, wide_tokens, "余裕のある上限で出力が変わった");
    assert_eq!(
        bits(&off.k),
        bits(&wide.k),
        "余裕のある上限で KV が変わった"
    );
    assert_eq!(bits(&off.v), bits(&wide.v));
    assert_eq!(wide.evicted(), 0);

    // 小さい上限では古い行だけ落ち、pos_end は絶対位置のまま。
    let mut small =
        MtpKvCache::with_policy(cfg.n_head_kv, cfg.head_dim, KvPolicy { max_pos: Some(4) });
    let a = draft_tokens_with_kv(&m, &cfg, &mut small, steps);
    assert_eq!(small.len(), 4, "位置上限を超えて保持した");
    assert_eq!(small.pos_end(), steps, "絶対位置が違う");
    assert_eq!(small.evicted(), steps - 4, "捨てた行数が違う");
    assert_eq!(small.k.len(), 4 * small.stride());

    // 同じ設定なら決定的 (eviction 後も含む)。
    let mut small2 =
        MtpKvCache::with_policy(cfg.n_head_kv, cfg.head_dim, KvPolicy { max_pos: Some(4) });
    let b = draft_tokens_with_kv(&m, &cfg, &mut small2, steps);
    assert_eq!(a, b, "予算つき draft が非決定的");
    assert_eq!(bits(&small.k), bits(&small2.k));
    assert_eq!(bits(&small.v), bits(&small2.v));

    // eviction 済みの位置より前へは戻せない。保持範囲内は戻せる。
    assert!(small.resync(small.evicted() - 1).is_err());
    small.resync(small.evicted()).expect("evicted ちょうどへ");
    assert_eq!(small.len(), 0);
    assert_eq!(small.pos_end(), small.evicted());
}
