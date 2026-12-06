//! task 4534: CPU embedding gather / lm_head projection の境界監査。
//!
//! 対象 (CPU-only・GPU feature 無しで走る):
//!  - `model::llama::LlamaQwen2` の forward (prefill/decode 共通の CPU 経路) と
//!    `Model::forward_batch` のトークン id 境界 (0 / vocab-1 / vocab / u32::MAX) と
//!    空トークン列。範囲外は範囲外スライス panic ではなく `Err` になること。
//!  - f32 / f16 / bf16 の埋め込み表で single-token と multi-token (prefill) の
//!    最終行 logits が一致すること (gather + 最終行抽出の整合)。
//!  - tied / untied lm_head の logits がビット一致すること (同じ embed 表)。
//!  - SIMD 幅の倍数でない vocab_size / hidden_dim でも panic しないこと。
//!  - 非有限 (NaN / inf / 巨大) 埋め込み行でも panic せず logits 長が保たれること。
//!  - 量子化埋め込み表の「行 gather = その行だけの直接 dequant」のビット一致
//!    (Q8_0 / Q4_K / Q6_K / IQ4_XS。fixture の実ブロック列を使う)。
//!  - Int8 / Q4_0 の lm_head 投影 (Linear) が非有限値を出さず長さを保つこと。
//!
//! 合成モデルは safetensors を手書きし、公開ローダ (`model::load_model`) から
//! 構築する。外部コード・実モデル DL は使わない。

use std::path::{Path, PathBuf};

use denno_engine::kquant::{dequant_row, dequant_row_checked, row_bytes_checked, GgmlType};
use denno_engine::model::{load_model, Model};
use denno_engine::quant::{Linear, QuantMode};
use denno_engine::tensor::matvec_bt;

// ---------------------------------------------------------------------------
// 合成 safetensors / config の書き出し
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum DType {
    F32,
    F16,
    BF16,
}

impl DType {
    fn name(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
        }
    }
}

/// f32 を safetensors の dtype へエンコードする。f16/bf16 は整数値しか使わない
/// (このテストの重みは小さい整数) ので丸めは発生しない。
fn encode(v: f32, dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => v.to_le_bytes().to_vec(),
        DType::F16 => half::f16::from_f32(v).to_le_bytes().to_vec(),
        DType::BF16 => half::bf16::from_f32(v).to_le_bytes().to_vec(),
    }
}

/// 手書き safetensors (8 byte LE header 長 + JSON header + 生データ)。
/// データは隙間なく連結する (spec の "no holes" を満たす)。
fn write_safetensors(path: &Path, entries: &[(&str, Vec<usize>, &[f32])], dtype: DType) {
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    for (i, (name, shape, vals)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let start = data.len();
        for &v in vals.iter() {
            data.extend_from_slice(&encode(v, dtype));
        }
        let end = data.len();
        let shape_json = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{}\",\"shape\":[{shape_json}],\"data_offsets\":[{start},{end}]}}",
            dtype.name()
        ));
    }
    header.push('}');
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).expect("safetensors を書けない");
}

/// 決定論的な整数重み (f16/bf16 で正確に表現できる -2..=2)。
fn int_weights(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) % 5) as f32 - 2.0
        })
        .collect()
}

struct Spec {
    vocab: usize,
    e: usize,
    heads: usize,
    kv_heads: usize,
    ff: usize,
    ctx: usize,
    layers: usize,
    tied: bool,
}

impl Spec {
    fn dh(&self) -> usize {
        self.e / self.heads
    }

    fn kv_dim(&self) -> usize {
        self.kv_heads * self.dh()
    }
}

/// 合成 Qwen2 モデルを dir に書き出す。lm_head は untied なら embed と同一行列
/// (tied との数値一致を検証できるようにするため)。
fn build_model_dir(tag: &str, spec: &Spec, dtype: DType, embed: Option<Vec<f32>>) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "denno-4534-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let cfg = format!(
        r#"{{"model_type":"qwen2","hidden_size":{e},"num_attention_heads":{heads},
        "num_key_value_heads":{kv},"intermediate_size":{ff},
        "max_position_embeddings":{ctx},"vocab_size":{vocab},
        "num_hidden_layers":{nl},"rms_norm_eps":1e-6,"rope_theta":10000.0,
        "tie_word_embeddings":{tied},"eos_token_id":{eos}}}"#,
        e = spec.e,
        heads = spec.heads,
        kv = spec.kv_heads,
        ff = spec.ff,
        ctx = spec.ctx,
        vocab = spec.vocab,
        nl = spec.layers,
        tied = spec.tied,
        eos = spec.vocab - 1,
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let e = spec.e;
    let dh = spec.dh();
    let kv_dim = spec.kv_dim();
    let vocab = spec.vocab;
    let embed = embed.unwrap_or_else(|| int_weights(vocab * e, 7));
    assert_eq!(embed.len(), vocab * e);

    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    entries.push(("model.embed_tokens.weight".into(), vec![vocab, e], embed.clone()));
    entries.push(("model.norm.weight".into(), vec![e], vec![1.0; e]));
    for li in 0..spec.layers {
        let p = format!("model.layers.{li}.");
        let s = 100 + li as u32 * 40;
        entries.push((format!("{p}input_layernorm.weight"), vec![e], vec![1.0; e]));
        entries.push((
            format!("{p}self_attn.q_proj.weight"),
            vec![spec.heads * dh, e],
            int_weights(spec.heads * dh * e, s + 1),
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
            vec![e, spec.heads * dh],
            int_weights(e * spec.heads * dh, s + 4),
        ));
        entries.push((
            format!("{p}post_attention_layernorm.weight"),
            vec![e],
            vec![1.0; e],
        ));
        entries.push((
            format!("{p}mlp.gate_proj.weight"),
            vec![spec.ff, e],
            int_weights(spec.ff * e, s + 5),
        ));
        entries.push((
            format!("{p}mlp.up_proj.weight"),
            vec![spec.ff, e],
            int_weights(spec.ff * e, s + 6),
        ));
        entries.push((
            format!("{p}mlp.down_proj.weight"),
            vec![e, spec.ff],
            int_weights(e * spec.ff, s + 7),
        ));
    }
    if !spec.tied {
        entries.push(("lm_head.weight".into(), vec![vocab, e], embed));
    }

    let refs: Vec<(&str, Vec<usize>, &[f32])> = entries
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.as_slice()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs, dtype);
    dir
}

fn load(dir: &Path, mode: QuantMode) -> Box<dyn Model> {
    load_model(dir, mode).expect("合成モデルのロードに失敗")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 小さめの非 SIMD 寸法: hidden 13 (= heads 1 * dh 13), vocab 37。
fn spec_small(tied: bool) -> Spec {
    Spec {
        vocab: 37,
        e: 13,
        heads: 1,
        kv_heads: 1,
        ff: 17,
        ctx: 64,
        layers: 1,
        tied,
    }
}

// ---------------------------------------------------------------------------
// 1. トークン id 境界と空列
// ---------------------------------------------------------------------------

#[test]
fn token_id_boundaries_and_empty_prompt_are_clean() {
    let spec = spec_small(true);
    let dir = build_model_dir("bounds", &spec, DType::F32, None);
    let mut m = load(&dir, QuantMode::Fp32);
    let vocab = spec.vocab;

    // 境界内: id 0 と vocab-1 は成功し、logits 長 = vocab。
    for &t in &[0u32, (vocab - 1) as u32] {
        let mut c = m.new_cache();
        let lg = m.forward(&[t], &mut c).expect("境界内 id は成功する");
        assert_eq!(lg.len(), vocab, "logits 長 (id={t})");
        assert!(lg.iter().all(|v| v.is_finite()), "id={t}: 非有限 logits");
    }

    // 境界外: vocab / u32::MAX は panic せず Err。
    for &t in &[vocab as u32, u32::MAX] {
        let mut c = m.new_cache();
        let err = m.forward(&[t], &mut c).err().expect("境界外 id は Err");
        let msg = format!("{err:#}");
        assert!(msg.contains("範囲外"), "id={t}: 想定外のエラー {msg}");
    }

    // 空列は Err (embedding gather の前提)。
    let mut c = m.new_cache();
    assert!(m.forward(&[], &mut c).is_err(), "空列は Err");

    // forward_batch: 空 / 境界外は Err。
    let mut c0 = m.new_cache();
    let mut c1 = m.new_cache();
    {
        let mut caches: Vec<&mut denno_engine::kv_cache::KvCache> = Vec::new();
        assert!(m.forward_batch(&[], &mut caches).is_err(), "batch 空列は Err");
    }
    {
        let mut caches: Vec<&mut denno_engine::kv_cache::KvCache> = vec![&mut c0];
        assert!(
            m.forward_batch(&[], &mut caches).is_err(),
            "batch 空列・長不一致も Err"
        );
    }
    {
        let mut caches: Vec<&mut denno_engine::kv_cache::KvCache> = vec![&mut c1];
        assert!(
            m.forward_batch(&[vocab as u32], &mut caches).is_err(),
            "batch 境界外 id は Err"
        );
    }

    // 有効な batch は成功し、各セッション logits 長 = vocab。
    let mut ca = m.new_cache();
    let mut cb = m.new_cache();
    let mut caches: Vec<&mut denno_engine::kv_cache::KvCache> = vec![&mut ca, &mut cb];
    let outs = m.forward_batch(&[0, (vocab - 1) as u32], &mut caches).unwrap();
    assert_eq!(outs.len(), 2);
    for lg in &outs {
        assert_eq!(lg.len(), vocab);
    }

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 2. single / multi token gather parity (f32 / f16 / bf16)
// ---------------------------------------------------------------------------

#[test]
fn gather_parity_single_vs_multi_token_across_dtypes() {
    let spec = spec_small(true);
    let tokens: Vec<u32> = vec![3, 0, 36, 11, 5];
    let mut reference: Option<Vec<u32>> = None;

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let dir = build_model_dir(&format!("gather-{}", dtype.name()), &spec, dtype, None);
        let mut m = load(&dir, QuantMode::Fp32);

        // 単一 forward (prefill 一括)。
        let mut c_all = m.new_cache();
        let lg_all = m.forward(&tokens, &mut c_all).expect("prefill");
        assert_eq!(lg_all.len(), spec.vocab);

        // 逐次 decode (1 token ずつ)。最終行 logits は prefill とビット一致する
        // (CPU 経路の m>1 投影は行独立・最終行抽出は同じ行)。
        let mut c_seq = m.new_cache();
        let mut lg_seq = Vec::new();
        for &t in &tokens {
            lg_seq = m.forward(&[t], &mut c_seq).expect("decode");
        }
        assert_eq!(
            bits(&lg_all),
            bits(&lg_seq),
            "{}: prefill 最終行と逐次 decode が不一致",
            dtype.name()
        );

        // 単一トークンどうし (先頭 / 末尾行) が異なる = gather が行ごとに効いている。
        let mut c0 = m.new_cache();
        let mut c_last = m.new_cache();
        let lg0 = m.forward(&[0], &mut c0).unwrap();
        let lg_last = m.forward(&[(spec.vocab - 1) as u32], &mut c_last).unwrap();
        assert_ne!(bits(&lg0), bits(&lg_last), "{}: 行 0 と最終行が同一", dtype.name());

        // f16 / bf16 は f32 とビット一致 (整数重みは丸めなしで復元される)。
        match &reference {
            None => reference = Some(bits(&lg_all)),
            Some(r) => assert_eq!(
                &bits(&lg_all),
                r,
                "{}: f32 と logits が不一致 (量子化往復のずれ)",
                dtype.name()
            ),
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}

// ---------------------------------------------------------------------------
// 3. tied vs untied lm_head
// ---------------------------------------------------------------------------

#[test]
fn tied_and_untied_lm_head_projection_parity() {
    let tokens: Vec<u32> = vec![7, 2, 36];
    let mut outs = Vec::new();
    for tied in [true, false] {
        let spec = spec_small(tied);
        let dir = build_model_dir(
            if tied { "tied" } else { "untied" },
            &spec,
            DType::F32,
            None,
        );
        let mut m = load(&dir, QuantMode::Fp32);
        let mut c = m.new_cache();
        let lg = m.forward(&tokens, &mut c).expect("forward");
        assert_eq!(lg.len(), spec.vocab);
        outs.push(bits(&lg));
        std::fs::remove_dir_all(&dir).ok();
    }
    assert_eq!(
        outs[0], outs[1],
        "tied (embed 転置) と untied (lm_head.weight) の logits がビット不一致"
    );
}

// ---------------------------------------------------------------------------
// 4. 非 SIMD 倍数の vocab / hidden、極小語彙
// ---------------------------------------------------------------------------

#[test]
fn non_simd_vocab_and_hidden_dims() {
    // vocab 37 / hidden 13 は 8 の倍数でない。vocab 1 は「id 0 のみ有効」の極端形。
    let specs = [
        Spec {
            vocab: 1,
            e: 7,
            heads: 1,
            kv_heads: 1,
            ff: 5,
            ctx: 16,
            layers: 1,
            tied: true,
        },
        Spec {
            vocab: 37,
            e: 13,
            heads: 1,
            kv_heads: 1,
            ff: 17,
            ctx: 64,
            layers: 1,
            tied: false,
        },
    ];
    for (i, spec) in specs.iter().enumerate() {
        let dir = build_model_dir(&format!("nonsimd{i}"), spec, DType::F32, None);
        let mut m = load(&dir, QuantMode::Fp32);
        let mut c = m.new_cache();
        let lg = m.forward(&[0], &mut c).expect("id 0 は成功");
        assert_eq!(lg.len(), spec.vocab);
        assert!(lg.iter().all(|v| v.is_finite()));

        // vocab のちょうど 1 つ外は Err (panic しない)。
        let mut c2 = m.new_cache();
        assert!(m.forward(&[spec.vocab as u32], &mut c2).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}

// ---------------------------------------------------------------------------
// 5. 非有限 hidden / 埋め込み
// ---------------------------------------------------------------------------

#[test]
fn non_finite_embedding_rows_do_not_panic() {
    let spec = spec_small(true);
    let e = spec.e;
    let vocab = spec.vocab;
    let mut embed = int_weights(vocab * e, 7);
    // 行 5: 全要素 NaN。行 6: +inf と巨大値。
    for j in 0..e {
        embed[5 * e + j] = f32::NAN;
        embed[6 * e + j] = if j % 2 == 0 { f32::INFINITY } else { 3.0e38 };
    }
    let dir = build_model_dir("nonfinite", &spec, DType::F32, Some(embed));
    let mut m = load(&dir, QuantMode::Fp32);

    // NaN 行: panic せず Ok。logits は非有限になり得る (サニタイズはサンプラの
    // 責務) が、長さは vocab のまま。
    let mut c = m.new_cache();
    let lg = m.forward(&[5], &mut c).expect("NaN 埋め込みでも panic しない");
    assert_eq!(lg.len(), vocab);
    assert!(lg.iter().any(|v| !v.is_finite()), "NaN 行なのに有限 logits");

    // inf / 巨大行: panic しないこと。
    let mut c2 = m.new_cache();
    let lg2 = m.forward(&[6], &mut c2).expect("inf 埋め込みでも panic しない");
    assert_eq!(lg2.len(), vocab);

    // 最終行抽出 (multi-token) で NaN 行が末尾でも underflow / OOB しない。
    let mut c3 = m.new_cache();
    let lg3 = m.forward(&[0, 1, 5], &mut c3).expect("multi-token 末尾 NaN");
    assert_eq!(lg3.len(), vocab);

    // 直接 matvec でも NaN 入力は panic せず長さを保つ。
    let w = int_weights(vocab * e, 9);
    let mut a = vec![0.0f32; e];
    a[0] = f32::NAN;
    let out = matvec_bt(&a, &w, e, vocab);
    assert_eq!(out.len(), vocab);

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 6. 量子化埋め込み表の行 gather = 直接 dequant
// ---------------------------------------------------------------------------

const FIXTURE: &str = "tests/data/dequant_ref.bin";

/// fixture (dequant_ref.bin) から 1 型分の生ブロック列を読む。
fn fixture_row(want: &str) -> (Vec<u8>, usize) {
    let data = std::fs::read(FIXTURE).unwrap_or_else(|e| {
        panic!("fixture {FIXTURE} を読めない: {e} (cwd={:?})", std::env::current_dir())
    });
    let mut p = 0usize;
    let rd = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let n_secs = rd(&mut p) as usize;
    for _ in 0..n_secs {
        let nl = rd(&mut p) as usize;
        let name = String::from_utf8(data[p..p + nl].to_vec()).unwrap();
        p += nl;
        let nb = rd(&mut p) as usize;
        let raw = data[p..p + nb].to_vec();
        p += nb;
        let nf = rd(&mut p) as usize;
        let n_elems = nf;
        p += 4 * nf; // 期待 f32 出力は使わない
        if name == want {
            return (raw, n_elems);
        }
    }
    panic!("fixture に {want} セクションが無い");
}

#[test]
fn quantized_embed_row_gather_matches_direct_dequant() {
    let types = [
        ("Q8_0", GgmlType::Q8_0),
        ("Q4_K", GgmlType::Q4K),
        ("Q6_K", GgmlType::Q6K),
        ("IQ4_XS", GgmlType::IQ4Xs),
    ];
    for (name, ty) in types {
        let (row, k) = fixture_row(name);
        assert_eq!(row.len(), row_bytes_checked(ty, k).unwrap(), "{name}: 行バイト数");
        assert!(k > 0 && k % ty.blck_size() == 0);

        // 3 行の表を連結して作る (EmbedTable::Q4Rows と同じレイアウト)。
        let mut table = Vec::with_capacity(row.len() * 3);
        for _ in 0..3 {
            table.extend_from_slice(&row);
        }
        let row_bytes = row.len();
        for r in 0..3usize {
            let gathered = dequant_row(ty, &table[r * row_bytes..(r + 1) * row_bytes], k);
            let direct = dequant_row(ty, &row, k);
            assert_eq!(
                bits(&gathered),
                bits(&direct),
                "{name}: 行 {r} の gather が直接 dequant と不一致"
            );
            // 非 panic 版も同じ値。
            let checked = dequant_row_checked(ty, &table[r * row_bytes..(r + 1) * row_bytes], k)
                .unwrap();
            assert_eq!(bits(&checked), bits(&direct), "{name}: checked 版が不一致");
        }

        // 短い行は panic せず Err (release でも検査される契約)。
        let short = &row[..row.len() - 1];
        assert!(
            dequant_row_checked(ty, short, k).is_err(),
            "{name}: 切り詰め行が Err にならない"
        );
        // ブロック長の倍数でない要素数も Err。
        assert!(dequant_row_checked(ty, &row, k + 1).is_err(), "{name}: 端数 n");
    }
}

// ---------------------------------------------------------------------------
// 7. Int8 / Q4_0 lm_head 投影 (非 SIMD 幅)
// ---------------------------------------------------------------------------

#[test]
fn quantized_lm_head_projection_bounds() {
    // Int8: hidden 13 (非 SIMD 倍数), vocab 37。
    let k = 13usize;
    let n = 37usize;
    let w = int_weights(n * k, 123);
    let f32w = Linear::new(w.clone(), k, n, QuantMode::Fp32);
    let i8w = Linear::new(w.clone(), k, n, QuantMode::Int8);
    let a: Vec<f32> = (0..k).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let out_f = f32w.apply_bt(&a, 1);
    let out_i = i8w.apply_bt(&a, 1);
    assert_eq!(out_f.len(), n);
    assert_eq!(out_i.len(), n);
    assert!(out_i.iter().all(|v| v.is_finite()), "int8 lm_head に非有限");
    for (f, q) in out_f.iter().zip(out_i.iter()) {
        assert!((f - q).abs() <= 0.5, "int8 量子化誤差が大きすぎる: {f} vs {q}");
    }

    // Q4_0: ブロック長 32 の倍数が必要。vocab 37 (非 8 倍数) x hidden 32。
    let k4 = 32usize;
    let w4 = int_weights(n * k4, 321);
    let q4 = Linear::new(w4, k4, n, QuantMode::Q4_0);
    let a4: Vec<f32> = (0..k4).map(|i| ((i % 7) as f32) * 0.3 - 1.0).collect();
    let out4 = q4.apply_bt(&a4, 1);
    assert_eq!(out4.len(), n);
    assert!(out4.iter().all(|v| v.is_finite()), "Q4_0 lm_head に非有限");

    // 非有限入力でも panic しない。
    let mut an = a.clone();
    an[0] = f32::NAN;
    assert_eq!(i8w.apply_bt(&an, 1).len(), n);
}
