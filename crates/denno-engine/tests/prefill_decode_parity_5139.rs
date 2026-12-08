//! task 5139: CPU prefill と逐次 decode の等価性を、合成の極小モデル
//! (`llama` / `qwen35`) で境界長 `nt = 1, 2, 7, 63, 64, 65, 128` にわたって
//! 監査する。
//!
//! 固定する契約 (すべて CPU-only・外部モデル不要):
//!
//! 1. **一括 prefill vs 逐次 decode**: 長さ `nt` の列を 1 回の `forward` で
//!    食った最終 logits は、1 トークンずつ `forward` した最終 logits と
//!    f32 の許容 `1e-4` 以内で一致する。KV 行 / GDN 状態も同じ許容で一致する。
//! 2. **分割 prefill**: 任意の分割点 `k = 1, 2, 7, 63, 64` (k < nt) で
//!    `forward(seq[..k])` + 残りの逐次 decode が、一括 prefill と一致する。
//!    64 はエンジンのチャンク幅で、63/64/65 はその境界をまたぐ。
//! 3. **reset の残留ゼロ**: 別の系列を食わせてから `cache.reset()` し、
//!    同じ系列を食い直すと、まっさらなキャッシュと同じ logits / KV / GDN に戻る。
//! 4. **セッション再利用**: A -> reset -> B -> reset -> A と往復しても A の
//!    結果が初回と一致する (状態の持ち越しが無い)。
//!
//! 数値経路 (`src/`) には触れない。監査で不一致が出たときだけ最小修正する。

use std::path::{Path, PathBuf};

use denno_engine::kv_cache::KvCache;
use denno_engine::model::qwen35::Qwen35;
use denno_engine::model::{load_model, Model};
use denno_engine::quant::QuantMode;

/// 監査する長さ。64 はエンジンのチャンク幅。
const NTS: [usize; 7] = [1, 2, 7, 63, 64, 65, 128];
/// 分割点 (k < nt のときだけ使う)。
const SPLITS: [usize; 5] = [1, 2, 7, 63, 64];
/// f32 の許容差 (task 5139 の指定)。
const TOL: f32 = 1e-4;

// ===========================================================================
// 比較ヘルパ
// ===========================================================================

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "比較する列の長さが違う");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_close(got: &[f32], want: &[f32], ctx: &str) {
    let d = max_abs_diff(got, want);
    assert!(
        d <= TOL,
        "{ctx}: 最大差 {d:e} が許容 {TOL:e} を超過 (len={})",
        got.len()
    );
}

/// 使用済み KV 行 (全層) の最大差。GDN 層 (スロットを持つ層) は対象外。
fn kv_max_diff(a: &KvCache, b: &KvCache) -> f32 {
    assert_eq!(a.len(), b.len(), "KV 長が違う");
    assert_eq!(a.n_layers(), b.n_layers(), "層数が違う");
    let dim = a.kv_dim();
    let take = a.len() * dim;
    let mut worst = 0.0f32;
    for li in 0..a.n_layers() {
        if a.has_gdn_slot(li) {
            continue;
        }
        let (ka, va) = a.kv_bufs_ref(li);
        let (kb, vb) = b.kv_bufs_ref(li);
        worst = worst.max(max_abs_diff(&ka[..take], &kb[..take]));
        worst = worst.max(max_abs_diff(&va[..take], &vb[..take]));
    }
    worst
}

/// GDN 状態 (conv/ssm) の最大差。スロットを持たない層は無視。
fn gdn_max_diff(a: &KvCache, b: &KvCache) -> f32 {
    let sa = a.gdn_snapshot();
    let sb = b.gdn_snapshot();
    assert_eq!(sa.len(), sb.len(), "GDN スロット数が違う");
    let mut worst = 0.0f32;
    for (oa, ob) in sa.iter().zip(sb.iter()) {
        match (oa, ob) {
            (Some((ca, ma)), Some((cb, mb))) => {
                worst = worst.max(max_abs_diff(ca, cb));
                worst = worst.max(max_abs_diff(ma, mb));
            }
            (None, None) => {}
            _ => panic!("GDN スロットの有無が層ごとに違う"),
        }
    }
    worst
}

fn state_close(a: &KvCache, b: &KvCache, ctx: &str) {
    let kd = kv_max_diff(a, b);
    assert!(kd <= TOL, "{ctx}: KV 行の最大差 {kd:e} が許容超過");
    let gd = gdn_max_diff(a, b);
    assert!(gd <= TOL, "{ctx}: GDN 状態の最大差 {gd:e} が許容超過");
}

/// 1 トークンずつ食って最後の logits を返す。
fn decode_one_by_one(m: &mut dyn Model, cache: &mut KvCache, toks: &[u32]) -> Vec<f32> {
    let mut logits = Vec::new();
    for &t in toks {
        logits = m.forward(&[t], cache).expect("逐次 decode 失敗");
    }
    logits
}

/// 決定的なトークン列 (0..vocab)。長さ n。
fn token_seq(n: usize, vocab: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(13).wrapping_add(5)) % vocab as u32)
        .collect()
}

// ===========================================================================
// 汎用の監査本体
// ===========================================================================

/// 一括 prefill / 分割 prefill / 逐次 decode の 3 経路を突き合わせる。
fn audit_prefill_decode(m: &mut dyn Model, vocab: usize, tag: &str) {
    for &nt in &NTS {
        let seq = token_seq(nt, vocab);
        let ctx = format!("{tag} nt={nt}");

        // 基準: 一括 prefill。
        let mut c_full = m.new_cache();
        let want = m.forward(&seq, &mut c_full).expect("一括 prefill 失敗");
        assert_eq!(c_full.len(), nt, "{ctx}: 一括 prefill 後の KV 長");

        // 1) 逐次 decode。
        let mut c_inc = m.new_cache();
        let got_inc = decode_one_by_one(m, &mut c_inc, &seq);
        assert_eq!(c_inc.len(), nt, "{ctx}: 逐次 decode 後の KV 長");
        assert_close(&got_inc, &want, &format!("{ctx} 逐次 decode"));
        state_close(&c_inc, &c_full, &format!("{ctx} 逐次 decode"));

        // 2) 分割 prefill (k < nt のみ)。
        for &k in &SPLITS {
            if k >= nt {
                continue;
            }
            let mut c = m.new_cache();
            let _ = m.forward(&seq[..k], &mut c).expect("分割 prefill 失敗");
            let got = decode_one_by_one(m, &mut c, &seq[k..]);
            assert_eq!(c.len(), nt, "{ctx} K={k}: KV 長");
            assert_close(&got, &want, &format!("{ctx} 分割 K={k}"));
            state_close(&c, &c_full, &format!("{ctx} 分割 K={k}"));
        }
    }
}

/// reset が前の系列の状態を 1 ビットも残さないこと。
fn audit_reset_clears_state(m: &mut dyn Model, vocab: usize, tag: &str) {
    for &nt in &NTS {
        let seq = token_seq(nt, vocab);
        let ctx = format!("{tag} reset nt={nt}");

        // まっさらなキャッシュでの基準。
        let mut fresh = m.new_cache();
        let want = m.forward(&seq, &mut fresh).expect("基準 prefill 失敗");

        // 別系列を食わせてから reset して食い直す。
        let mut c = m.new_cache();
        let junk: Vec<u32> = (0..7u32).map(|i| (i * 3 + 1) % vocab as u32).collect();
        let _ = m.forward(&junk, &mut c).expect("残骸 prefill 失敗");
        c.reset();
        assert_eq!(c.len(), 0, "{ctx}: reset 後の KV 長");
        let got = m.forward(&seq, &mut c).expect("reset 後の prefill 失敗");
        assert_close(&got, &want, &format!("{ctx} reset 後"));
        state_close(&c, &fresh, &format!("{ctx} reset 後"));
    }
}

/// A -> reset -> B -> reset -> A の往復で A が初回と一致すること。
fn audit_session_reuse(m: &mut dyn Model, vocab: usize, tag: &str) {
    let a = token_seq(70, vocab);
    let b: Vec<u32> = (0..70u32)
        .map(|i| (i.wrapping_mul(7).wrapping_add(11)) % vocab as u32)
        .collect();

    let mut c = m.new_cache();
    let want_a = m.forward(&a, &mut c).expect("A prefill 失敗");
    let state_a_kv = kv_max_diff(&c, &c); // 0 (self)
    assert_eq!(state_a_kv, 0.0);

    c.reset();
    let _ = m.forward(&b, &mut c).expect("B prefill 失敗");

    c.reset();
    let got_a = m.forward(&a, &mut c).expect("A 再 prefill 失敗");
    assert_close(&got_a, &want_a, &format!("{tag} セッション再利用 A"));

    // A を再度まっさらなキャッシュで計算した状態と比較する。
    let mut fresh = m.new_cache();
    let _ = m.forward(&a, &mut fresh).expect("A 新規 prefill 失敗");
    state_close(&c, &fresh, &format!("{tag} セッション再利用 A"));
}

// ===========================================================================
// llama (Qwen2 系 safetensors) の合成モデル
// ===========================================================================

fn write_safetensors_f32(path: &Path, entries: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    for (i, (name, shape, vals)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_json = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_json}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    header.push('}');
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).expect("safetensors を書けない");
}

fn int_weights(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) % 5) as f32 - 2.0
        })
        .collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_5139_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }
}

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const LLAMA_VOCAB: usize = 32;

fn tiny_llama(tag: &str) -> (Box<dyn Model>, TempDir) {
    let e = 16usize;
    let heads = 2usize;
    let kv_heads = 1usize;
    let dh = e / heads; // 8
    let ff = 24usize;
    let ctx = 256usize;
    let layers = 2usize;
    let vocab = LLAMA_VOCAB;
    let kv_dim = kv_heads * dh;

    let dir = TempDir::new(tag);
    let cfg = format!(
        r#"{{"model_type":"qwen2","hidden_size":{e},"num_attention_heads":{heads},
        "num_key_value_heads":{kv_heads},"intermediate_size":{ff},
        "max_position_embeddings":{ctx},"vocab_size":{vocab},
        "num_hidden_layers":{layers},"rms_norm_eps":1e-6,"rope_theta":10000.0,
        "tie_word_embeddings":false,"eos_token_id":{eos}}}"#,
        eos = vocab - 1
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    entries.push((
        "model.embed_tokens.weight".into(),
        vec![vocab, e],
        int_weights(vocab * e, 7),
    ));
    entries.push(("model.norm.weight".into(), vec![e], vec![1.0; e]));
    for li in 0..layers {
        let p = format!("model.layers.{li}.");
        let s = 100 + li as u32 * 40;
        entries.push((format!("{p}input_layernorm.weight"), vec![e], vec![1.0; e]));
        entries.push((
            format!("{p}self_attn.q_proj.weight"),
            vec![heads * dh, e],
            int_weights(heads * dh * e, s + 1),
        ));
        entries.push((
            format!("{p}self_attn.k_proj.weight"),
            vec![kv_dim, e],
            int_weights(kv_dim * e, s + 2),
        ));
        entries.push((
            format!("{p}self_attn.v_proj.weight"),
            vec![kv_dim, e],
            int_weights(kv_dim * e, s + 3),
        ));
        entries.push((
            format!("{p}self_attn.o_proj.weight"),
            vec![e, heads * dh],
            int_weights(e * heads * dh, s + 4),
        ));
        entries.push((
            format!("{p}post_attention_layernorm.weight"),
            vec![e],
            vec![1.0; e],
        ));
        entries.push((
            format!("{p}mlp.gate_proj.weight"),
            vec![ff, e],
            int_weights(ff * e, s + 5),
        ));
        entries.push((
            format!("{p}mlp.up_proj.weight"),
            vec![ff, e],
            int_weights(ff * e, s + 6),
        ));
        entries.push((
            format!("{p}mlp.down_proj.weight"),
            vec![e, ff],
            int_weights(e * ff, s + 7),
        ));
    }
    entries.push((
        "lm_head.weight".into(),
        vec![vocab, e],
        int_weights(vocab * e, 7),
    ));
    write_safetensors_f32(&dir.join("model.safetensors"), &entries);

    let m = load_model(&dir, QuantMode::Fp32).expect("合成 llama のロード失敗");
    (m, dir)
}

// ===========================================================================
// qwen35 (GDN + full attention 混在 GGUF) の合成モデル
// ===========================================================================

const Q35_E: usize = 32;
const Q35_HEADS: usize = 4;
const Q35_KVH: usize = 2;
const Q35_DH: usize = 8;
const Q35_FF: usize = 48;
const Q35_VOCAB: usize = 32;
const Q35_NL: usize = 4; // 4 層 = GDN 3 + full 1 (i % 4 == 3 が full)
const Q35_NK: usize = 2;
const Q35_NV: usize = 2;
const Q35_DK: usize = 4;
const Q35_DV: usize = 4;
const Q35_DCONV: usize = 4;

const Q35_KD: usize = Q35_NK * Q35_DK;
const Q35_VD: usize = Q35_NV * Q35_DV;
const Q35_QKVD: usize = 2 * Q35_KD + Q35_VD;
const Q35_KVDIM: usize = Q35_KVH * Q35_DH;
const Q35_QTOT: usize = Q35_HEADS * Q35_DH * 2;

fn wr_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn wr_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn wr_str(v: &mut Vec<u8>, s: &str) {
    wr_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

fn write_gguf_f32(path: &Path, tensors: &[(String, Vec<u64>, Vec<f32>)]) {
    const ALIGN: usize = 32;
    let mut b = Vec::new();
    wr_u32(&mut b, 0x4655_4747);
    wr_u32(&mut b, 3);
    wr_u64(&mut b, tensors.len() as u64);
    wr_u64(&mut b, 1);
    wr_str(&mut b, "general.architecture");
    wr_u32(&mut b, 8);
    wr_str(&mut b, "qwen3_5");

    let mut off = 0u64;
    let mut data = Vec::new();
    for (name, ne, vals) in tensors {
        wr_str(&mut b, name);
        wr_u32(&mut b, ne.len() as u32);
        for d in ne {
            wr_u64(&mut b, *d);
        }
        wr_u32(&mut b, 0); // GGML_F32
        let pad = (ALIGN - (off as usize % ALIGN)) % ALIGN;
        if pad != 0 {
            off += pad as u64;
            data.extend(std::iter::repeat(0u8).take(pad));
        }
        wr_u64(&mut b, off);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        off += (vals.len() * 4) as u64;
    }
    while b.len() % ALIGN != 0 {
        b.push(0);
    }
    b.extend_from_slice(&data);
    std::fs::write(path, b).unwrap();
}

fn lcg_next(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1103515245).wrapping_add(12345);
    (((*s >> 16) & 0xff) as f32 / 255.0 - 0.5) * 0.16
}

fn tiny_qwen35(tag: &str) -> (Qwen35, TempDir) {
    let dir = TempDir::new(tag);
    let mut st = 0x5139_0001u32;
    let mut w = |n: usize| -> Vec<f32> { (0..n).map(|_| lcg_next(&mut st)).collect() };
    let mut ts: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    ts.push((
        "token_embd.weight".into(),
        vec![Q35_E as u64, Q35_VOCAB as u64],
        w(Q35_VOCAB * Q35_E),
    ));
    ts.push((
        "output.weight".into(),
        vec![Q35_E as u64, Q35_VOCAB as u64],
        w(Q35_VOCAB * Q35_E),
    ));
    ts.push((
        "output_norm.weight".into(),
        vec![Q35_E as u64],
        vec![1.0; Q35_E],
    ));
    for i in 0..Q35_NL {
        let p = format!("blk.{i}.");
        let is_gdn = i % 4 != 3;
        ts.push((
            format!("{p}attn_norm.weight"),
            vec![Q35_E as u64],
            vec![1.0; Q35_E],
        ));
        ts.push((
            format!("{p}post_attention_norm.weight"),
            vec![Q35_E as u64],
            vec![1.0; Q35_E],
        ));
        ts.push((
            format!("{p}ffn_gate.weight"),
            vec![Q35_E as u64, Q35_FF as u64],
            w(Q35_FF * Q35_E),
        ));
        ts.push((
            format!("{p}ffn_up.weight"),
            vec![Q35_E as u64, Q35_FF as u64],
            w(Q35_FF * Q35_E),
        ));
        ts.push((
            format!("{p}ffn_down.weight"),
            vec![Q35_FF as u64, Q35_E as u64],
            w(Q35_E * Q35_FF),
        ));
        if is_gdn {
            ts.push((
                format!("{p}attn_qkv.weight"),
                vec![Q35_E as u64, Q35_QKVD as u64],
                w(Q35_QKVD * Q35_E),
            ));
            ts.push((
                format!("{p}attn_gate.weight"),
                vec![Q35_E as u64, Q35_VD as u64],
                w(Q35_VD * Q35_E),
            ));
            ts.push((
                format!("{p}ssm_beta.weight"),
                vec![Q35_E as u64, Q35_NV as u64],
                w(Q35_NV * Q35_E),
            ));
            ts.push((
                format!("{p}ssm_alpha.weight"),
                vec![Q35_E as u64, Q35_NV as u64],
                w(Q35_NV * Q35_E),
            ));
            ts.push((
                format!("{p}ssm_conv1d.weight"),
                vec![Q35_DCONV as u64, Q35_QKVD as u64],
                w(Q35_QKVD * Q35_DCONV),
            ));
            let a: Vec<f32> = w(Q35_NV).iter().map(|v| -(0.5 + v.abs())).collect();
            ts.push((format!("{p}ssm_a"), vec![Q35_NV as u64], a));
            ts.push((format!("{p}ssm_dt.bias"), vec![Q35_NV as u64], w(Q35_NV)));
            ts.push((
                format!("{p}ssm_norm.weight"),
                vec![Q35_DV as u64],
                vec![1.0; Q35_DV],
            ));
            ts.push((
                format!("{p}ssm_out.weight"),
                vec![Q35_VD as u64, Q35_E as u64],
                w(Q35_E * Q35_VD),
            ));
        } else {
            ts.push((
                format!("{p}attn_q.weight"),
                vec![Q35_E as u64, Q35_QTOT as u64],
                w(Q35_QTOT * Q35_E),
            ));
            ts.push((
                format!("{p}attn_k.weight"),
                vec![Q35_E as u64, Q35_KVDIM as u64],
                w(Q35_KVDIM * Q35_E),
            ));
            ts.push((
                format!("{p}attn_v.weight"),
                vec![Q35_E as u64, Q35_KVDIM as u64],
                w(Q35_KVDIM * Q35_E),
            ));
            ts.push((
                format!("{p}attn_q_norm.weight"),
                vec![Q35_DH as u64],
                vec![1.0; Q35_DH],
            ));
            ts.push((
                format!("{p}attn_k_norm.weight"),
                vec![Q35_DH as u64],
                vec![1.0; Q35_DH],
            ));
            ts.push((
                format!("{p}attn_output.weight"),
                vec![(Q35_HEADS * Q35_DH) as u64, Q35_E as u64],
                w(Q35_E * Q35_HEADS * Q35_DH),
            ));
        }
    }
    write_gguf_f32(&dir.join("model.gguf"), &ts);

    let layer_types: Vec<&str> = (0..Q35_NL)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let tc = serde_json::json!({
        "attention_bias": false,
        "attn_output_gate": true,
        "dtype": "bfloat16",
        "full_attention_interval": 4,
        "head_dim": Q35_DH,
        "hidden_act": "silu",
        "hidden_size": Q35_E,
        "intermediate_size": Q35_FF,
        "layer_types": layer_types,
        "linear_conv_kernel_dim": Q35_DCONV,
        "linear_key_head_dim": Q35_DK,
        "linear_num_key_heads": Q35_NK,
        "linear_num_value_heads": Q35_NV,
        "linear_value_head_dim": Q35_DV,
        "max_position_embeddings": 256,
        "num_attention_heads": Q35_HEADS,
        "num_hidden_layers": Q35_NL,
        "num_key_value_heads": Q35_KVH,
        "output_gate_type": "swish",
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [2, 1, 1],
            "rope_theta": 10000,
            "partial_rotary_factor": 0.25
        },
        "eos_token_id": 0,
        "vocab_size": Q35_VOCAB
    });
    let cfg = serde_json::json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5",
        "text_config": tc,
        "tie_word_embeddings": false
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let cfg: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(dir.join("config.json")).unwrap()).unwrap();
    let model = Qwen35::load(&dir, &cfg, QuantMode::Fp32).expect("合成 Qwen3.5 のロード失敗");
    (model, dir)
}

// ===========================================================================
// テスト
// ===========================================================================

#[test]
fn llama_prefill_decode_parity_across_boundary_lengths() {
    let (mut m, _dir) = tiny_llama("llama");
    audit_prefill_decode(m.as_mut(), LLAMA_VOCAB, "llama");
}

#[test]
fn llama_reset_leaves_zero_residual_state() {
    let (mut m, _dir) = tiny_llama("llama_reset");
    audit_reset_clears_state(m.as_mut(), LLAMA_VOCAB, "llama");
}

#[test]
fn llama_session_reuse_is_stable() {
    let (mut m, _dir) = tiny_llama("llama_reuse");
    audit_session_reuse(m.as_mut(), LLAMA_VOCAB, "llama");
}

#[test]
fn qwen35_prefill_decode_parity_across_boundary_lengths() {
    let (mut m, _dir) = tiny_qwen35("qwen35");
    audit_prefill_decode(&mut m, Q35_VOCAB, "qwen35");
}

#[test]
fn qwen35_reset_leaves_zero_residual_state() {
    let (mut m, _dir) = tiny_qwen35("qwen35_reset");
    audit_reset_clears_state(&mut m, Q35_VOCAB, "qwen35");
}

#[test]
fn qwen35_session_reuse_is_stable() {
    let (mut m, _dir) = tiny_qwen35("qwen35_reuse");
    audit_session_reuse(&mut m, Q35_VOCAB, "qwen35");
}
