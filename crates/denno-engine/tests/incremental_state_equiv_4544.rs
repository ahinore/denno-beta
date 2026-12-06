//! task 4544: 合成 Qwen3.5 (GDN + full attention 混在) の CPU forward 経路で、
//! 「フル prefill」と「分割 prefill + 逐次 decode」が一致すること・prefix
//! スナップショット (KV + GDN) の復元継続・マルチターンの兄弟枝分離を固定する。
//!
//! すべて CPU-only・合成の極小次元 (4 層 = 3 GDN + 1 full)・外部モデル不要。
//! 一時 GGUF はテストごとに `std::env::temp_dir()` に作り、`Drop` で必ず消す。
//!
//! 固定する契約:
//! 1. `forward(tokens[..N])` の最終 logits は、任意の分割点
//!    `K = 1, 2, 7, 63, 64, 65` で `forward(tokens[..K])` + `K..N` の
//!    1 トークンずつ decode と **ビット一致** する (N = 70)。KV 行と
//!    GDN (conv/ssm) 状態も同一位置で一致する。64 はエンジンのチャンク幅で、
//!    K = 63/64/65 はその境界をまたぐ。
//! 2. prefix 境界 K の KV + GDN スナップショットを `PrefixCache` に退避し、
//!    セッションを reset してから復元・継続しても、中断なしの prefill+decode と
//!    ビット一致する。
//! 3. 共通接頭辞 `0..K` を共有する兄弟ターン A/B は、KV 行 (接頭辞は共有・
//!    接尾辞は非共有) も GDN 再帰状態も互いに混ざらない。同一キャッシュで
//!    A -> reset -> B -> reset -> A と往復しても A の結果は不変で、
//!    `PrefixCache` からの復元でも枝の状態が漏れない。

use std::path::{Path, PathBuf};

use denno_engine::kv_cache::KvCache;
use denno_engine::model::qwen35::Qwen35;
use denno_engine::model::Model;
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache};
use denno_engine::quant::QuantMode;

// ---- 合成モデルの次元 (実 27B の構造比を保った極小値) ----------------------
const E: usize = 32; // hidden
const HEADS: usize = 4; // full attention q heads
const KVH: usize = 2; // full attention kv heads
const DH: usize = 8; // head_dim
const FF: usize = 48; // intermediate
const VOCAB: usize = 32;
const NL: usize = 4; // 4 層 = GDN 3 + full 1 (i % 4 == 3 が full)
const NK: usize = 2; // linear_num_key_heads
const NV: usize = 2; // linear_num_value_heads
const DK: usize = 4; // linear_key_head_dim
const DV: usize = 4; // linear_value_head_dim
const DCONV: usize = 4; // linear_conv_kernel_dim

const KD: usize = NK * DK;
const VD: usize = NV * DV;
const QKVD: usize = 2 * KD + VD;
const KVDIM: usize = KVH * DH;
const QTOT: usize = HEADS * DH * 2; // q|gate 融合

const N: usize = 70; // 系列長 (64 を跨ぐ)
const SPLITS: [usize; 6] = [1, 2, 7, 63, 64, 65];

// ---- 一時モデルディレクトリ (必ず削除する) ---------------------------------

struct TempModelDir(PathBuf);

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl std::ops::Deref for TempModelDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

// ---- 最小 GGUF v3 ライタ (F32 のみ) ----------------------------------------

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

/// ne は GGUF 順 (ne[0] = 最速次元 = in_features)。
fn write_gguf_f32(path: &Path, tensors: &[(String, Vec<u64>, Vec<f32>)]) {
    const ALIGN: usize = 32;
    let mut b = Vec::new();
    wr_u32(&mut b, 0x4655_4747); // "GGUF"
    wr_u32(&mut b, 3);
    wr_u64(&mut b, tensors.len() as u64);
    wr_u64(&mut b, 1); // metadata kv count
    wr_str(&mut b, "general.architecture");
    wr_u32(&mut b, 8); // GT_STRING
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

/// 極小 Qwen3.5 (3 GDN + 1 full) の GGUF + config.json を作り、Fp32 でロードする。
fn tiny_model(name: &str) -> (Qwen35, TempModelDir) {
    let dir = std::env::temp_dir().join(format!(
        "denno_4544_{name}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let guard = TempModelDir(dir);

    let mut st = 0x4544_0001u32;
    let mut w = |n: usize| -> Vec<f32> { (0..n).map(|_| lcg_next(&mut st)).collect() };
    let mut ts: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    ts.push((
        "token_embd.weight".into(),
        vec![E as u64, VOCAB as u64],
        w(VOCAB * E),
    ));
    ts.push((
        "output.weight".into(),
        vec![E as u64, VOCAB as u64],
        w(VOCAB * E),
    ));
    ts.push(("output_norm.weight".into(), vec![E as u64], vec![1.0; E]));
    for i in 0..NL {
        let p = format!("blk.{i}.");
        let is_gdn = i % 4 != 3;
        ts.push((format!("{p}attn_norm.weight"), vec![E as u64], vec![1.0; E]));
        ts.push((
            format!("{p}post_attention_norm.weight"),
            vec![E as u64],
            vec![1.0; E],
        ));
        ts.push((
            format!("{p}ffn_gate.weight"),
            vec![E as u64, FF as u64],
            w(FF * E),
        ));
        ts.push((
            format!("{p}ffn_up.weight"),
            vec![E as u64, FF as u64],
            w(FF * E),
        ));
        ts.push((
            format!("{p}ffn_down.weight"),
            vec![FF as u64, E as u64],
            w(E * FF),
        ));
        if is_gdn {
            ts.push((
                format!("{p}attn_qkv.weight"),
                vec![E as u64, QKVD as u64],
                w(QKVD * E),
            ));
            ts.push((
                format!("{p}attn_gate.weight"),
                vec![E as u64, VD as u64],
                w(VD * E),
            ));
            ts.push((
                format!("{p}ssm_beta.weight"),
                vec![E as u64, NV as u64],
                w(NV * E),
            ));
            ts.push((
                format!("{p}ssm_alpha.weight"),
                vec![E as u64, NV as u64],
                w(NV * E),
            ));
            ts.push((
                format!("{p}ssm_conv1d.weight"),
                vec![DCONV as u64, QKVD as u64],
                w(QKVD * DCONV),
            ));
            // ssm_a は負値 (減衰契約)・ssm_norm はゲート重み (~1)
            let a: Vec<f32> = w(NV).iter().map(|v| -(0.5 + v.abs())).collect();
            ts.push((format!("{p}ssm_a"), vec![NV as u64], a));
            ts.push((format!("{p}ssm_dt.bias"), vec![NV as u64], w(NV)));
            ts.push((
                format!("{p}ssm_norm.weight"),
                vec![DV as u64],
                vec![1.0; DV],
            ));
            ts.push((
                format!("{p}ssm_out.weight"),
                vec![VD as u64, E as u64],
                w(E * VD),
            ));
        } else {
            ts.push((
                format!("{p}attn_q.weight"),
                vec![E as u64, QTOT as u64],
                w(QTOT * E),
            ));
            ts.push((
                format!("{p}attn_k.weight"),
                vec![E as u64, KVDIM as u64],
                w(KVDIM * E),
            ));
            ts.push((
                format!("{p}attn_v.weight"),
                vec![E as u64, KVDIM as u64],
                w(KVDIM * E),
            ));
            ts.push((
                format!("{p}attn_q_norm.weight"),
                vec![DH as u64],
                vec![1.0; DH],
            ));
            ts.push((
                format!("{p}attn_k_norm.weight"),
                vec![DH as u64],
                vec![1.0; DH],
            ));
            ts.push((
                format!("{p}attn_output.weight"),
                vec![(HEADS * DH) as u64, E as u64],
                w(E * HEADS * DH),
            ));
        }
    }
    write_gguf_f32(&guard.join("model.gguf"), &ts);

    let layer_types: Vec<&str> = (0..NL)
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
        "head_dim": DH,
        "hidden_act": "silu",
        "hidden_size": E,
        "intermediate_size": FF,
        "layer_types": layer_types,
        "linear_conv_kernel_dim": DCONV,
        "linear_key_head_dim": DK,
        "linear_num_key_heads": NK,
        "linear_num_value_heads": NV,
        "linear_value_head_dim": DV,
        "max_position_embeddings": 256,
        "num_attention_heads": HEADS,
        "num_hidden_layers": NL,
        "num_key_value_heads": KVH,
        "output_gate_type": "swish",
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [2, 1, 1],
            "rope_theta": 10000,
            "partial_rotary_factor": 0.25
        },
        "eos_token_id": 0,
        "vocab_size": VOCAB
    });
    let cfg = serde_json::json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5",
        "text_config": tc,
        "tie_word_embeddings": false
    });
    std::fs::write(
        guard.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let cfg: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(guard.join("config.json")).unwrap()).unwrap();
    let model = Qwen35::load(&guard, &cfg, QuantMode::Fp32).expect("合成 Qwen3.5 のロード失敗");
    (model, guard)
}

// ---- 比較ヘルパ -------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_logits_bit_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: logits 長が違う");
    let diff = max_abs_diff(got, want);
    assert_eq!(
        bits(got),
        bits(want),
        "{ctx}: logits がビット不一致 (maxabs diff = {diff:e})"
    );
}

fn assert_logits_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: logits 長が違う");
    let diff = max_abs_diff(got, want);
    assert!(
        diff <= tol,
        "{ctx}: logits 差 {diff:e} が許容 {tol:e} を超過"
    );
}

/// GDN 状態 (層 index 順) のビット列。
fn gdn_bits(c: &KvCache) -> Vec<Option<(Vec<u32>, Vec<u32>)>> {
    c.gdn_snapshot()
        .iter()
        .map(|o| o.as_ref().map(|(conv, ssm)| (bits(conv), bits(ssm))))
        .collect()
}

/// KV 層 (GDN スロットを持たない層) の使用済み行のビット列。
fn kv_bits(c: &KvCache) -> Vec<(usize, Vec<u32>, Vec<u32>)> {
    let dim = c.kv_dim();
    let take = c.len() * dim;
    let mut out = Vec::new();
    for li in 0..c.n_layers() {
        if c.has_gdn_slot(li) {
            continue;
        }
        let (k, v) = c.kv_bufs_ref(li);
        out.push((
            li,
            k[..take].iter().map(|x| x.to_bits()).collect(),
            v[..take].iter().map(|x| x.to_bits()).collect(),
        ));
    }
    out
}

fn token_seq() -> Vec<u32> {
    // 決定的な 0..VOCAB の列 (値そのものは問わない)
    (0..N)
        .map(|i| ((i as u32).wrapping_mul(13).wrapping_add(5)) % VOCAB as u32)
        .collect()
}

fn decode_one_by_one(m: &mut Qwen35, cache: &mut KvCache, toks: &[u32]) -> Vec<f32> {
    let mut logits = Vec::new();
    for &t in toks {
        logits = m.forward(&[t], cache).expect("decode forward 失敗");
    }
    logits
}

// ===========================================================================
// 1. フル prefill vs 分割 prefill + 逐次 decode (K = 1,2,7,63,64,65)
// ===========================================================================

#[test]
fn split_prefill_incremental_decode_matches_full_prefill() {
    let (mut m, _dir) = tiny_model("split");
    let toks = token_seq();

    let mut c_full = m.new_cache();
    let want = m.forward(&toks, &mut c_full).expect("フル prefill 失敗");
    assert_eq!(c_full.len(), N);
    let want_kv = kv_bits(&c_full);
    let want_gdn = gdn_bits(&c_full);

    for &k in &SPLITS {
        let mut c = m.new_cache();
        let _ = m.forward(&toks[..k], &mut c).expect("分割 prefill 失敗");
        let got = decode_one_by_one(&mut m, &mut c, &toks[k..]);

        assert_eq!(c.len(), N, "K={k}: 最終 KV 長");
        assert_logits_close(&got, &want, 1e-6, &format!("K={k}"));
        assert_logits_bit_eq(&got, &want, &format!("K={k} (ビット)"));
        assert_eq!(kv_bits(&c), want_kv, "K={k}: KV 行が一致しない");
        assert_eq!(gdn_bits(&c), want_gdn, "K={k}: GDN 状態が一致しない");
    }
}

// ===========================================================================
// 2. prefix スナップショット (KV + GDN) の退避・reset・復元・継続
// ===========================================================================

#[test]
fn prefix_snapshot_restore_continues_bit_exact() {
    let (mut m, _dir) = tiny_model("prefix");
    let toks = token_seq();

    for &k in &SPLITS {
        // --- 中断なしの基準: prefill 0..K → 逐次 decode K..N ---
        let mut c_ref = m.new_cache();
        let _ = m
            .forward(&toks[..k], &mut c_ref)
            .expect("基準 prefill 失敗");
        let want = decode_one_by_one(&mut m, &mut c_ref, &toks[k..]);
        let want_kv = kv_bits(&c_ref);
        let want_gdn = gdn_bits(&c_ref);

        // --- prefix 境界 K のスナップショットを退避 ---
        let mut c_pre = m.new_cache();
        let _ = m
            .forward(&toks[..k], &mut c_pre)
            .expect("退避 prefill 失敗");
        let pre_kv = kv_bits(&c_pre);
        let pre_gdn = gdn_bits(&c_pre);
        let (sk, sv) = c_pre.snapshot(k);
        let gdn: GdnStateSnapshot = c_pre.gdn_snapshot();
        let mut pc = PrefixCache::new(100_000, c_pre.bytes_per_token());
        pc.insert_snapshot(toks[..k].to_vec(), sk, sv, k, Some(gdn));

        // 再帰キャッシュへは GDN 状態を持たない KV のみのエントリを復元できない
        // (片側だけの復元で再帰状態を不整合にする経路が構造的に塞がれている)。
        {
            let (k2, v2) = c_pre.snapshot(k);
            let mut pc_kv = PrefixCache::new(100_000, c_pre.bytes_per_token());
            pc_kv.insert_snapshot(toks[..k].to_vec(), k2, v2, k, None);
            let mut c_kv = m.new_cache();
            assert!(
                !pc_kv.restore_into(0, k, &mut c_kv),
                "K={k}: GDN 状態なしのエントリが復元された (KV のみの部分復元)"
            );
            assert_eq!(c_kv.len(), 0, "K={k}: 拒否時に復元先が変更された");
        }

        let (idx, lcp) = pc
            .best_full_match(&toks[..k])
            .expect("prefix エントリが見つからない");
        assert_eq!((idx, lcp), (0, k), "K={k}: full match");
        assert_eq!(pc.best_match(&toks[..k]), Some((0, k)));

        // --- セッションを reset (clear) してから復元・継続 ---
        let mut c = m.new_cache();
        // 前の会話の残骸を模して進めてから reset する
        let _ = m.forward(&toks[..7], &mut c).expect("残骸 prefill 失敗");
        c.reset();
        assert_eq!(c.len(), 0, "K={k}: reset 後 len");
        assert!(
            gdn_bits(&c).iter().all(|s| s
                .as_ref()
                .map_or(true, |(a, b)| a.iter().all(|x| *x == 0)
                    && b.iter().all(|x| *x == 0))),
            "K={k}: reset 後に GDN 状態が零でない"
        );

        assert!(pc.restore_into(idx, k, &mut c), "K={k}: restore_into 失敗");
        assert_eq!(c.len(), k, "K={k}: 復元後の len");
        assert_eq!(kv_bits(&c), pre_kv, "K={k}: 復元 KV 行が退避時と不一致");
        assert_eq!(
            gdn_bits(&c),
            pre_gdn,
            "K={k}: 復元 GDN 状態が退避時と不一致"
        );

        let got = decode_one_by_one(&mut m, &mut c, &toks[k..]);
        assert_eq!(c.len(), N, "K={k}: 復元継続後の len");
        assert_logits_close(&got, &want, 1e-6, &format!("K={k} 復元継続"));
        assert_logits_bit_eq(&got, &want, &format!("K={k} 復元継続 (ビット)"));
        assert_eq!(kv_bits(&c), want_kv, "K={k}: 復元継続の KV 行");
        assert_eq!(gdn_bits(&c), want_gdn, "K={k}: 復元継続の GDN 状態");
    }
}

// ===========================================================================
// 3. 兄弟ターン (共通接頭辞 + 異なる接尾辞) の KV / GDN 分離
// ===========================================================================

#[test]
fn sibling_turns_do_not_cross_contaminate_kv_or_gdn() {
    let (mut m, _dir) = tiny_model("siblings");
    let toks = token_seq();
    let k = 64; // 64 境界そのもの
    let prefix = &toks[..k];
    let suffix_a = [1u32, 2, 3, 4];
    let suffix_b = [5u32, 6, 7, 8];
    let extra = 9u32; // 接尾辞の先の追加 decode トークン
    let prompt_a: Vec<u32> = prefix.iter().chain(suffix_a.iter()).copied().collect();
    let prompt_b: Vec<u32> = prefix.iter().chain(suffix_b.iter()).copied().collect();

    // --- 各枝を独立に計算した基準 ---
    let mut ca = m.new_cache();
    let _ = m.forward(prefix, &mut ca).expect("A prefix 失敗");
    let logits_a = decode_one_by_one(&mut m, &mut ca, &suffix_a);
    let state_a = gdn_bits(&ca);
    let kv_a = kv_bits(&ca);

    let mut cb = m.new_cache();
    let _ = m.forward(prefix, &mut cb).expect("B prefix 失敗");
    let logits_b = decode_one_by_one(&mut m, &mut cb, &suffix_b);
    let state_b = gdn_bits(&cb);
    let kv_b = kv_bits(&cb);

    // 前提: 接尾辞が違えば logits も GDN 状態も KV 接尾辞行も違う
    assert!(
        max_abs_diff(&logits_a, &logits_b) > 1e-6,
        "兄弟枝の logits が同一 (テストが分離を検出できない)"
    );
    assert_ne!(state_a, state_b, "兄弟枝の GDN 状態が同一");
    assert_ne!(kv_a, kv_b, "兄弟枝の KV 行が同一");

    // 共通接頭辞 0..K の KV 行は枝間で完全一致する (共有部分は汚れない)
    let dim = ca.kv_dim();
    let take = k * dim;
    for ((li, ka, va), (li2, kb, vb)) in kv_a.iter().zip(kv_b.iter()) {
        assert_eq!(li, li2);
        assert_eq!(
            &ka[..take],
            &kb[..take],
            "layer {li}: 接頭辞 K 行が枝間で違う"
        );
        assert_eq!(
            &va[..take],
            &vb[..take],
            "layer {li}: 接頭辞 V 行が枝間で違う"
        );
        assert_ne!(
            &ka[take..],
            &kb[take..],
            "layer {li}: 接尾辞 K 行が枝間で同一 (分離を検出できない)"
        );
    }

    // --- 同一キャッシュで A -> reset -> B -> reset -> A と往復 ---
    let mut c = m.new_cache();
    let _ = m.forward(prefix, &mut c).unwrap();
    let again_a = decode_one_by_one(&mut m, &mut c, &suffix_a);
    assert_logits_bit_eq(&again_a, &logits_a, "同一キャッシュ A (初回)");
    assert_eq!(gdn_bits(&c), state_a, "同一キャッシュ A の GDN 状態");

    c.reset();
    let _ = m.forward(prefix, &mut c).unwrap();
    let got_b = decode_one_by_one(&mut m, &mut c, &suffix_b);
    assert_logits_bit_eq(&got_b, &logits_b, "reset 後 B");
    assert_eq!(gdn_bits(&c), state_b, "reset 後 B の GDN 状態");

    c.reset();
    let _ = m.forward(prefix, &mut c).unwrap();
    let again_a2 = decode_one_by_one(&mut m, &mut c, &suffix_a);
    assert_logits_bit_eq(&again_a2, &logits_a, "B の後に A (状態残留)");
    assert_eq!(gdn_bits(&c), state_a, "B の後に A の GDN 状態");

    // --- PrefixCache 経由でも枝の状態が漏れない ---
    // 各枝の「prompt 全長」スナップショットを保存する。
    let bpt = ca.bytes_per_token();
    let mut pc = PrefixCache::new(100_000, bpt);
    for (prompt, cache) in [(&prompt_a, &ca), (&prompt_b, &cb)] {
        let n = prompt.len();
        let (sk, sv) = cache.snapshot(n);
        pc.insert_snapshot(prompt.clone(), sk, sv, n, Some(cache.gdn_snapshot()));
    }
    assert_eq!(pc.len(), 2);
    assert_ne!(
        pc.entries()[0].gdn,
        pc.entries()[1].gdn,
        "兄弟枝の GDN スナップショットが同一 (分離を検出できない)"
    );

    // A を復元して追加 decode した結果は、中断なしの A + extra と一致する。
    let mut fresh_a = m.new_cache();
    let _ = m.forward(&prompt_a, &mut fresh_a).unwrap();
    let want_a_extra = m.forward(&[extra], &mut fresh_a).unwrap();

    let mut rest = m.new_cache();
    let (ia, _) = pc.best_full_match(&prompt_a).unwrap();
    assert!(pc.restore_into(ia, prompt_a.len(), &mut rest));
    let got_a_extra = m.forward(&[extra], &mut rest).unwrap();
    assert_logits_bit_eq(&got_a_extra, &want_a_extra, "A 復元 + extra");

    // 同じキャッシュへ B を復元して追加 decode しても B の基準と一致する。
    let mut fresh_b = m.new_cache();
    let _ = m.forward(&prompt_b, &mut fresh_b).unwrap();
    let want_b_extra = m.forward(&[extra], &mut fresh_b).unwrap();

    let (ib, _) = pc.best_full_match(&prompt_b).unwrap();
    assert!(pc.restore_into(ib, prompt_b.len(), &mut rest), "B 復元失敗");
    let got_b_extra = m.forward(&[extra], &mut rest).unwrap();
    assert_logits_bit_eq(&got_b_extra, &want_b_extra, "B 復元 + extra");
    assert!(
        max_abs_diff(&got_a_extra, &got_b_extra) > 1e-6,
        "復元後の兄弟枝 logits が同一 (枝汚染を検出できない)"
    );
}
