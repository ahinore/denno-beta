//! task 4399: qwen4exp の GGUF 設定メタデータ境界の監査。
//!
//! 実 GGUF / GPU / ネットワークは使わない。メタデータだけの合成 GGUF を
//! 一時ディレクトリに書き、`Qwen4ExpParams::from_meta` / `validate` /
//! `gdn_params` / `GgufTokenizer::from_gguf` の CPU 経路だけを叩く。
//!
//! 目的は 2 つ:
//! 1. 非既定の寸法 (n_embd=2048 / block_count=40 / ssm.inner_size=4096 /
//!    n_v_heads=32 / hc_low_rank=256 / expert_count=256 /
//!    expert_used_count=8) がそのまま読めること。
//! 2. 壊れた値 (0・不整合・巨大値) が panic せず、説明付きの Err になること。
//!
//! 注: `nextn_predict_layers` は qwen4exp の GGUF メタデータには存在しない。
//! qwen4exp の MTP head は別ファイル `mtp.safetensors` (`model::mtp`) で、
//! `nextn_predict_layers` を持つのは qwen3_5 (`model::qwen35`) 側。ここでは
//! 「qwen4exp に nextn 用の KV が紛れても params は読まない」ことと、
//! 「nextn テンソルが block_count の外にあれば validate が余分として拒否する」
//! ことを固定する。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::model::qwen4exp::{validate, Qwen4ExpParams};
use denno_engine::model::qwen4exp_ssm::gdn_params;
use denno_engine::tok_gguf::GgufTokenizer;

const ALIGN: usize = 32;

// GGUF メタデータ型 id (gguf.h enum gguf_type)
const GT_U32: u32 = 4;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;

// ggml_type id
const TY_F32: u32 = 0;

// ---------------------------------------------------------------------------
// 合成 GGUF の書き出し
// ---------------------------------------------------------------------------

enum Kv {
    U32(u32),
    F32(f32),
    Str(String),
    ArrU32(Vec<u32>),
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
}

fn nbytes(dims: &[u64]) -> u64 {
    dims.iter().product::<u64>() * 4
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// 最小 GGUF (v3)。テンソルは F32 のみ。データ部は 32 B 整列。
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
        cur = align_up((cur + nbytes(&t.dims)) as usize, ALIGN) as u64;
    }

    for (t, off) in tensors.iter().zip(&offsets) {
        push_str(&mut head, &t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&TY_F32.to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
    }

    let mut out = head;
    out.resize(align_up(out.len(), ALIGN), 0);
    for t in tensors {
        out.extend(std::iter::repeat(0x5au8).take(nbytes(&t.dims) as usize));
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
            "denno_q4exp_cfg4399_{tag}_{}_{n}",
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

fn set(kvs: &mut Vec<(String, Kv)>, key: &str, v: Kv) {
    for (k, slot) in kvs.iter_mut() {
        if k == key {
            *slot = v;
            return;
        }
    }
    kvs.push((key.to_string(), v));
}

fn remove(kvs: &mut Vec<(String, Kv)>, key: &str) {
    kvs.retain(|(k, _)| k != key);
}

fn open(dir: &TempDir, name: &str, kvs: &[(String, Kv)], tensors: &[TensorSpec]) -> GgufFile {
    let path = dir.path(name);
    write_gguf(&path, kvs, tensors);
    GgufFile::open(&path).expect("合成 GGUF を開けない")
}

fn params(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> Qwen4ExpParams {
    let f = open(dir, name, kvs, &[]);
    Qwen4ExpParams::from_meta(&f).expect("妥当なメタデータは通るはず")
}

fn errs(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> Vec<String> {
    let f = open(dir, name, kvs, &[]);
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("エラーになるはずが通った: {name}"),
        Err(e) => e.0,
    }
}

fn joined(v: &[String]) -> String {
    v.join("\n")
}

// ---------------------------------------------------------------------------
// 基本の妥当なメタデータ (block_count=1・PLE 無し・小さい寸法)
// ---------------------------------------------------------------------------

fn base_kvs() -> Vec<(String, Kv)> {
    vec![
        ("general.architecture".into(), Kv::Str("qwen4exp".into())),
        ("qwen4exp.block_count".into(), Kv::U32(1)),
        ("qwen4exp.context_length".into(), Kv::U32(128)),
        ("qwen4exp.embedding_length".into(), Kv::U32(256)),
        ("qwen4exp.attention.head_count".into(), Kv::U32(2)),
        ("qwen4exp.attention.head_count_kv".into(), Kv::U32(1)),
        ("qwen4exp.attention.key_length".into(), Kv::U32(64)),
        ("qwen4exp.attention.value_length".into(), Kv::U32(64)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            Kv::F32(1e-6),
        ),
        ("qwen4exp.rope.dimension_count".into(), Kv::U32(4)),
        (
            "qwen4exp.rope.dimension_sections".into(),
            Kv::ArrU32(vec![1, 1, 1, 0]),
        ),
        ("qwen4exp.rope.freq_base".into(), Kv::F32(1e7)),
        ("qwen4exp.expert_count".into(), Kv::U32(2)),
        ("qwen4exp.expert_used_count".into(), Kv::U32(1)),
        ("qwen4exp.expert_feed_forward_length".into(), Kv::U32(64)),
        (
            "qwen4exp.expert_shared_feed_forward_length".into(),
            Kv::U32(64),
        ),
        ("qwen4exp.ssm.conv_kernel".into(), Kv::U32(4)),
        ("qwen4exp.ssm.state_size".into(), Kv::U32(8)),
        ("qwen4exp.ssm.group_count".into(), Kv::U32(2)),
        ("qwen4exp.ssm.time_step_rank".into(), Kv::U32(2)),
        ("qwen4exp.ssm.inner_size".into(), Kv::U32(16)),
        ("qwen4exp.full_attention_interval".into(), Kv::U32(4)),
        ("qwen4exp.hyper_connection.count".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.low_rank".into(), Kv::U32(16)),
        ("qwen4exp.attention.indexer.head_count".into(), Kv::U32(1)),
        ("qwen4exp.attention.indexer.key_length".into(), Kv::U32(16)),
        ("qwen4exp.attention.indexer.top_k".into(), Kv::U32(4)),
        (
            "qwen4exp.attention.compress_ratios".into(),
            Kv::ArrU32(vec![0]),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            Kv::ArrStr(vec!["a".into(), "b".into(), "c".into(), "d".into()]),
        ),
    ]
}

// ---------------------------------------------------------------------------
// 1. 非既定の寸法がそのまま読める
// ---------------------------------------------------------------------------

fn non_default_kvs() -> Vec<(String, Kv)> {
    let mut kvs = vec![
        ("general.architecture".into(), Kv::Str("qwen4exp".into())),
        ("qwen4exp.block_count".into(), Kv::U32(40)),
        ("qwen4exp.context_length".into(), Kv::U32(8192)),
        ("qwen4exp.embedding_length".into(), Kv::U32(2048)),
        ("qwen4exp.attention.head_count".into(), Kv::U32(16)),
        ("qwen4exp.attention.head_count_kv".into(), Kv::U32(2)),
        ("qwen4exp.attention.key_length".into(), Kv::U32(128)),
        ("qwen4exp.attention.value_length".into(), Kv::U32(128)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            Kv::F32(1e-6),
        ),
        ("qwen4exp.rope.dimension_count".into(), Kv::U32(64)),
        (
            "qwen4exp.rope.dimension_sections".into(),
            Kv::ArrU32(vec![16, 16, 16, 16]),
        ),
        ("qwen4exp.rope.freq_base".into(), Kv::F32(1e7)),
        ("qwen4exp.expert_count".into(), Kv::U32(256)),
        ("qwen4exp.expert_used_count".into(), Kv::U32(8)),
        ("qwen4exp.expert_feed_forward_length".into(), Kv::U32(512)),
        (
            "qwen4exp.expert_shared_feed_forward_length".into(),
            Kv::U32(512),
        ),
        ("qwen4exp.ssm.conv_kernel".into(), Kv::U32(4)),
        ("qwen4exp.ssm.state_size".into(), Kv::U32(128)),
        ("qwen4exp.ssm.group_count".into(), Kv::U32(16)),
        ("qwen4exp.ssm.time_step_rank".into(), Kv::U32(32)),
        ("qwen4exp.ssm.inner_size".into(), Kv::U32(4096)),
        ("qwen4exp.full_attention_interval".into(), Kv::U32(4)),
        ("qwen4exp.hyper_connection.count".into(), Kv::U32(4)),
        ("qwen4exp.hyper_connection.low_rank".into(), Kv::U32(256)),
        ("qwen4exp.attention.indexer.head_count".into(), Kv::U32(8)),
        ("qwen4exp.attention.indexer.key_length".into(), Kv::U32(128)),
        ("qwen4exp.attention.indexer.top_k".into(), Kv::U32(2048)),
        (
            "qwen4exp.attention.compress_ratios".into(),
            Kv::ArrU32(vec![0; 40]),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            Kv::ArrStr((0..16).map(|i| format!("tok{i}")).collect()),
        ),
        // qwen4exp の params は読まない (MTP head は mtp.safetensors 側)。
        ("qwen4exp.nextn_predict_layers".into(), Kv::U32(1)),
    ];
    kvs.shrink_to_fit();
    kvs
}

#[test]
fn non_default_dimensions_parse_cleanly() {
    let dir = TempDir::new("nondefault");
    let p = params(&dir, "nd.gguf", &non_default_kvs());

    assert_eq!(p.n_layer, 40);
    assert_eq!(p.n_ctx, 8192);
    assert_eq!(p.n_embd, 2048);
    assert_eq!(p.n_head, 16);
    assert_eq!(p.n_head_kv, 2);
    assert_eq!(p.n_embd_head_k, 128);
    assert_eq!(p.n_embd_head_v, 128);
    assert_eq!(p.n_rot, 64);
    assert_eq!(p.n_expert, 256);
    assert_eq!(p.n_expert_used, 8);
    assert_eq!(p.ssm_d_state, 128);
    assert_eq!(p.ssm_n_group, 16);
    assert_eq!(p.ssm_dt_rank, 32);
    assert_eq!(p.ssm_d_inner, 4096);
    assert_eq!(p.n_hc, 4);
    assert_eq!(p.hc_low_rank, 256);
    assert_eq!(p.full_attn_interval, 4);

    // 層種別と派生次元 (数値経路は触らない)
    assert_eq!(p.n_full_attn_layers(), 10);
    assert_eq!(p.n_ssm_layers(), 30);
    assert!(p.layer_kind(39).is_ok());
    assert_eq!(
        p.layer_kind(39).unwrap(),
        denno_engine::model::qwen4exp::LayerKind::FullAttn
    );
    // full attention 10 層 * kv 2 * (128+128) * f32 4B
    assert_eq!(p.kv_bytes_per_token(), 10 * 2 * (128 + 128) * 4);
    assert_eq!(p.ssm_key_dim(), 128 * 16);
    assert_eq!(p.ssm_conv_dim(), 2 * (128 * 16) + 4096);

    // GDN 側の読み替え: n_v_heads = time_step_rank, head_v_dim = inner/dt
    let g = gdn_params(&p).expect("gdn_params");
    assert_eq!(g.n_v_heads, 32);
    assert_eq!(g.head_v_dim, 128);
    assert_eq!(g.head_k_dim, 128);
}

#[test]
fn nextn_predict_layers_key_is_not_consumed_by_qwen4exp_params() {
    // qwen4exp の GGUF には nextn_predict_layers が無い (MTP は別 safetensors)。
    // 紛れ込んでも params は block_count をそのまま推論トランクとして読む。
    let dir = TempDir::new("nextnkey");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.nextn_predict_layers", Kv::U32(1));
    let p = params(&dir, "nextnkey.gguf", &kvs);
    assert_eq!(p.n_layer, 1);
}

// ---------------------------------------------------------------------------
// 2. 境界・破損値は説明付き Err
// ---------------------------------------------------------------------------

#[test]
fn block_count_zero_is_rejected() {
    let dir = TempDir::new("bc0");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.block_count", Kv::U32(0));
    let e = joined(&errs(&dir, "bc0.gguf", &kvs));
    assert!(e.contains("qwen4exp.block_count: 0 は不正"), "{e}");
}

#[test]
fn expert_used_count_zero_and_over_count_are_rejected() {
    let dir = TempDir::new("expertused");

    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.expert_used_count", Kv::U32(0));
    let e = joined(&errs(&dir, "eu0.gguf", &kvs));
    assert!(e.contains("qwen4exp.expert_used_count: 0 は不正"), "{e}");

    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.expert_used_count", Kv::U32(3));
    let e = joined(&errs(&dir, "eu3.gguf", &kvs));
    assert!(
        e.contains("qwen4exp.expert_used_count: 3 が expert_count = 2 を超える"),
        "{e}"
    );
}

#[test]
fn ssm_inner_size_mismatch_is_rejected() {
    let dir = TempDir::new("ssminner");
    // state_size(8) * time_step_rank(2) = 16 と違う値
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.ssm.inner_size", Kv::U32(15));
    let e = joined(&errs(&dir, "ssm15.gguf", &kvs));
    assert!(
        e.contains("qwen4exp.ssm.inner_size: 15 が state_size * time_step_rank = 16 と違う"),
        "{e}"
    );

    // gdn_params 側の割り切れ検査 (from_meta を迂回した壊れた params)
    let mut p = params(&dir, "ssm_ok.gguf", &base_kvs());
    p.ssm_d_inner = 15;
    let err = gdn_params(&p).expect_err("15 は time_step_rank 2 で割り切れない");
    let msg = format!("{err}");
    assert!(msg.contains("割り切れない"), "{msg}");
}

#[test]
fn head_dim_zero_is_rejected() {
    let dir = TempDir::new("headdim");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.attention.key_length", Kv::U32(0));
    let e = joined(&errs(&dir, "k0.gguf", &kvs));
    assert!(e.contains("qwen4exp.attention.key_length: 0 は不正"), "{e}");

    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.attention.value_length", Kv::U32(0));
    let e = joined(&errs(&dir, "v0.gguf", &kvs));
    assert!(
        e.contains("qwen4exp.attention.value_length: 0 は不正"),
        "{e}"
    );
}

#[test]
fn gqa_head_ratio_and_odd_rope_are_rejected() {
    let dir = TempDir::new("gqa");
    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.attention.head_count", Kv::U32(3));
    set(&mut kvs, "qwen4exp.attention.head_count_kv", Kv::U32(2));
    let e = joined(&errs(&dir, "gqa.gguf", &kvs));
    assert!(
        e.contains("qwen4exp.attention.head_count: 3 が head_count_kv = 2 の整数倍でない"),
        "{e}"
    );

    let mut kvs = base_kvs();
    set(&mut kvs, "qwen4exp.rope.dimension_count", Kv::U32(3));
    let e = joined(&errs(&dir, "rot3.gguf", &kvs));
    assert!(
        e.contains("qwen4exp.rope.dimension_count: 3 が 1..=key_length(64) の偶数でない"),
        "{e}"
    );
}

#[test]
fn missing_required_key_is_reported() {
    let dir = TempDir::new("missingreq");
    let mut kvs = base_kvs();
    remove(&mut kvs, "qwen4exp.ssm.conv_kernel");
    let e = joined(&errs(&dir, "miss.gguf", &kvs));
    assert!(e.contains("qwen4exp.ssm.conv_kernel: キーが無い"), "{e}");
}

#[test]
fn missing_optional_ple_metadata_is_accepted() {
    // base_kvs は qwen4exp.ple.layers を持たない = PLE 無しモデル。
    let dir = TempDir::new("nople");
    let p = params(&dir, "nople.gguf", &base_kvs());
    assert!(p.ple_layers.is_empty());
    assert_eq!(p.n_embd_per_layer, 0);
    assert_eq!(p.ple_ngram_size, 0);
    assert_eq!(p.ple_head_offsets.len(), 0);
}

#[test]
fn kv_bytes_per_token_saturates_instead_of_overflowing() {
    // u32 の範囲では 64-bit usize の積は溢れないが、後段の見積り関数は
    // usize 引数をそのまま受けるので、極端な値でも panic しないことを固定する。
    let dir = TempDir::new("kvbytes");
    let mut p = params(&dir, "kv.gguf", &base_kvs());
    p.n_head_kv = usize::MAX / 2;
    p.n_embd_head_k = usize::MAX / 2;
    p.n_embd_head_v = usize::MAX / 2;
    p.full_attn_interval = 1;
    assert_eq!(p.kv_bytes_per_token(), usize::MAX);

    // 範囲外の層番号は panic せず Err
    let err = p.layer_kind(usize::MAX).expect_err("範囲外は Err");
    let msg = format!("{err}");
    assert!(msg.contains("範囲外"), "{msg}");
}

// ---------------------------------------------------------------------------
// 3. nextn (MTP) テンソルは block_count の外なら validate が拒否する
// ---------------------------------------------------------------------------

#[test]
fn nextn_tensors_beyond_block_count_are_rejected_as_extra() {
    let dir = TempDir::new("nextntensor");
    // block_count=1 なのに blk.1 (範囲外) に nextn テンソルを置く。
    let tensors = vec![TensorSpec {
        name: "blk.1.nextn.eh_proj.weight".into(),
        dims: vec![512, 256],
    }];
    let f = open(&dir, "nextn_tensor.gguf", &base_kvs(), &tensors);
    let e = validate(&f).expect_err("余分なテンソルとして落ちるはず");
    let msg = e.0.join("\n");
    assert!(
        msg.contains("blk.1.nextn.eh_proj.weight: 余分なテンソル"),
        "{msg}"
    );
    assert!(msg.contains("層 1 は範囲外: block_count = 1"), "{msg}");
}

#[test]
fn nextn_tensor_inside_block_count_is_rejected_by_layer_kind() {
    let dir = TempDir::new("nextnin");
    // block_count=1 の層 0 は ssm 層。nextn テンソルは ssm 層の期待表に無い。
    let tensors = vec![TensorSpec {
        name: "blk.0.nextn.eh_proj.weight".into(),
        dims: vec![512, 256],
    }];
    let f = open(&dir, "nextn_in.gguf", &base_kvs(), &tensors);
    let e = validate(&f).expect_err("ssm 層の余分なテンソルとして落ちるはず");
    let msg = e.0.join("\n");
    assert!(
        msg.contains("blk.0.nextn.eh_proj.weight: 余分なテンソル"),
        "{msg}"
    );
    assert!(msg.contains("層 0 は ssm 層"), "{msg}");
}

// ---------------------------------------------------------------------------
// 4. tokenizer.ggml.pre の未知値・欠落・型違い
// ---------------------------------------------------------------------------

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

fn tokenizer_kvs(pre: Option<Kv>) -> Vec<(String, Kv)> {
    let tokens: Vec<String> = (0u8..=255)
        .map(|b| byte_level_char(b).to_string())
        .collect();
    let mut kvs = vec![
        ("tokenizer.ggml.model".into(), Kv::Str("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Kv::ArrStr(tokens)),
        ("tokenizer.ggml.merges".into(), Kv::ArrStr(Vec::new())),
    ];
    if let Some(p) = pre {
        kvs.insert(1, ("tokenizer.ggml.pre".into(), p));
    }
    kvs
}

#[test]
fn tokenizer_pre_unknown_value_is_rejected() {
    let dir = TempDir::new("preunk");
    let f = open(
        &dir,
        "pre_unknown.gguf",
        &tokenizer_kvs(Some(Kv::Str("llama3".into()))),
        &[],
    );
    let Err(err) = GgufTokenizer::from_gguf(&f) else {
        panic!("未知の pre は通さない");
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("tokenizer.ggml.pre = \"llama3\" は未対応"),
        "{msg}"
    );
}

#[test]
fn tokenizer_pre_missing_is_rejected() {
    let dir = TempDir::new("premiss");
    let f = open(&dir, "pre_missing.gguf", &tokenizer_kvs(None), &[]);
    let Err(err) = GgufTokenizer::from_gguf(&f) else {
        panic!("pre 欠落は通さない");
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("メタデータ tokenizer.ggml.pre が無い"),
        "{msg}"
    );
}

#[test]
fn tokenizer_pre_wrong_type_is_rejected() {
    let dir = TempDir::new("pretype");
    let f = open(&dir, "pre_type.gguf", &tokenizer_kvs(Some(Kv::U32(3))), &[]);
    let Err(err) = GgufTokenizer::from_gguf(&f) else {
        panic!("pre の型違いは通さない");
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("メタデータ tokenizer.ggml.pre が文字列でない"),
        "{msg}"
    );
}

#[test]
fn tokenizer_pre_known_values_build() {
    for (i, pre) in ["qwen35", "qwen2", "qwen3"].iter().enumerate() {
        let dir = TempDir::new("preok");
        let f = open(
            &dir,
            &format!("pre_ok_{i}.gguf"),
            &tokenizer_kvs(Some(Kv::Str((*pre).into()))),
            &[],
        );
        let tok =
            GgufTokenizer::from_gguf(&f).unwrap_or_else(|e| panic!("pre={pre:?} は通るはず: {e}"));
        assert_eq!(tok.vocab_size(), 256);
    }
}
