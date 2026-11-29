//! task 3037: CPU attention のスコアスケール・因果マスク・sliding-window 境界・
//! softmax 正規化を、極端な logits (±1e30)・全マスク行 (-inf)・長さ 1 系列で監査する。
//!
//! 実モデル (111 GB) は使わない。合成 GGUF に F32 の重みを置いた小さな
//! full attention 層 (`AttnLayer`) と、MTP の sliding-window KV
//! (`MtpKvCache` + `KvPolicy`) を CPU だけで回す。
//!
//! 検査の柱:
//!  1. `tensor::softmax` の数値不変条件 (有限 ±1e30 / 全 -inf / 長さ 1 / 空)
//!  2. スコアスケール (`1/sqrt(head_dim)`) が 1 回だけ掛かること
//!  3. 因果界が `j <= pos` で閉じること (batch と 1 トークン版のビット一致、
//!     未来の KV を変えても過去の出力がビット不変)
//!  4. 極端 logits・全 -inf スコアでも attention 出力が有限であること
//!  5. sliding-window (MTP KV) が上限を超えないこと・絶対位置の帳尻・
//!     resync の境界
//!
//! 数値はすべて `to_bits()` で比べる。許容差を置くのは f64 参照との比較だけ。

use std::path::{Path, PathBuf};

use denno_engine::gguf::GgufFile;
use denno_engine::model::mtp::{KvPolicy, MtpKvCache};
use denno_engine::model::qwen4exp::Qwen4ExpParams;
use denno_engine::model::qwen4exp_attn::{AttnCache, AttnLayer};
use denno_engine::tensor::{sgemm_scores_kvstrided, softmax};

// ---- 小モデルの諸元 (構造は本物と同じ、寸法だけ小さい) --------------------
const N_LAYER: usize = 4;
const N_EMBD: usize = 16;
const HEAD_DIM: usize = 8;
const N_ROT: usize = 4;
const ROPE_THETA: f32 = 1e4;
const RMS_EPS: f32 = 1e-6;
/// full attention は層 3 だけ ((3 + 1) % 4 == 0)。
const ATTN_LAYER: usize = 3;

// ---- GGUF 書き出し (qwen4exp_attn_batch.rs と同じ最小構成) ----------------
const ALIGN: usize = 32;
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const TY_F32: u32 = 0;

enum Kv {
    U32(u32),
    Str(&'static str),
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::U32(v) => {
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Str(s) => {
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                push_str(b, s);
            }
        }
    }
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
}

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// 最小 GGUF (v3) を書き出す。データ部は 32 B 整列、テンソルは与えた順に並ぶ。
fn write_gguf(path: &Path, kvs: &[(&'static str, Kv)], tensors: &[TensorSpec]) {
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&((kvs.len() + 1) as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut head, k);
        v.write(&mut head);
    }
    push_str(&mut head, "general.alignment");
    Kv::U32(ALIGN as u32).write(&mut head);

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0usize;
    for t in tensors {
        offsets.push(cur);
        cur = align_up(cur + t.data.len(), ALIGN);
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        push_str(&mut head, &t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.to_le_bytes());
        head.extend_from_slice(&(*off as u64).to_le_bytes());
    }

    let mut out = head;
    out.resize(align_up(out.len(), ALIGN), 0);
    for t in tensors {
        out.extend_from_slice(&t.data);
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
            "denno_attn_softmax_bounds_3037_{tag}_{}_{n}",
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

// ---- 決定的な擬似乱数 (外部 crate を使わない) ----------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(2) | 1)
    }
    fn next_unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 40) as u32;
        u as f32 / (1u32 << 24) as f32
    }
    /// [-0.5, 0.5)
    fn next_sym(&mut self) -> f32 {
        self.next_unit() - 0.5
    }
}

fn f32_data(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `k` 列 `n` 行 (GGUF は ne0 = 列が連続) の F32 行列を擬似乱数で埋める。
fn f32_matrix(k: usize, n: usize, rng: &mut Rng) -> Vec<u8> {
    let mut v = Vec::with_capacity(k * n);
    for _ in 0..k * n {
        v.push(rng.next_sym());
    }
    f32_data(&v)
}

fn params(n_head: usize, n_head_kv: usize, dh: usize) -> Qwen4ExpParams {
    Qwen4ExpParams {
        n_layer: N_LAYER,
        n_ctx: 64,
        n_embd: N_EMBD,
        n_head,
        n_head_kv,
        n_embd_head_k: dh,
        n_embd_head_v: dh,
        rms_eps: RMS_EPS,
        n_rot: N_ROT,
        rope_sections: [2, 2, 2, 0],
        rope_freq_base: ROPE_THETA,
        n_expert: 2,
        n_expert_used: 1,
        n_ff_exp: 8,
        n_ff_shexp: 8,
        ssm_d_conv: 4,
        ssm_d_state: 4,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 4,
        full_attn_interval: 4,
        n_hc: 2,
        hc_low_rank: 4,
        indexer_n_head: 1,
        indexer_head_size: 4,
        indexer_top_k: 8,
        compress_ratios: vec![0, 0, 0, 4],
        n_embd_per_layer: 0,
        ple_layers: Vec::new(),
        ple_ngram_size: 0,
        ple_heads_per_ngram: 0,
        ple_conv_kernel: 0,
        ple_eos_token_id: 0,
        ple_image_token_id: 0,
        ple_layer_multipliers: Vec::new(),
        ple_head_offsets: Vec::new(),
        ple_head_vocab_sizes: Vec::new(),
        n_vocab: 8,
    }
}

/// full attention 層 1 本ぶんのテンソル (全部 F32、値は擬似乱数)。
fn layer_tensors(n_head: usize, n_head_kv: usize, dh: usize, seed: u64) -> Vec<TensorSpec> {
    let n = |s: &str| format!("blk.{ATTN_LAYER}.{s}");
    let q_rows = 2 * n_head * dh;
    let kv_rows = n_head_kv * dh;
    let mut rng = Rng::new(seed);
    let spec = |name: String, dims: Vec<u64>, k: usize, rows: usize, rng: &mut Rng| TensorSpec {
        name,
        dims,
        ty: TY_F32,
        data: f32_matrix(k, rows, rng),
    };
    let q = spec(
        n("attn_q.weight"),
        vec![N_EMBD as u64, q_rows as u64],
        N_EMBD,
        q_rows,
        &mut rng,
    );
    let k = spec(
        n("attn_k.weight"),
        vec![N_EMBD as u64, kv_rows as u64],
        N_EMBD,
        kv_rows,
        &mut rng,
    );
    let v = spec(
        n("attn_v.weight"),
        vec![N_EMBD as u64, kv_rows as u64],
        N_EMBD,
        kv_rows,
        &mut rng,
    );
    let o = spec(
        n("attn_output.weight"),
        vec![(n_head * dh) as u64, N_EMBD as u64],
        n_head * dh,
        N_EMBD,
        &mut rng,
    );
    // norm の重みは 0.5..1.5 (0 だと正規化が潰れる)。
    let qn: Vec<f32> = (0..dh).map(|_| 0.5 + rng.next_unit()).collect();
    let kn: Vec<f32> = (0..dh).map(|_| 0.5 + rng.next_unit()).collect();
    vec![
        q,
        k,
        v,
        o,
        TensorSpec {
            name: n("attn_q_norm.weight"),
            dims: vec![dh as u64],
            ty: TY_F32,
            data: f32_data(&qn),
        },
        TensorSpec {
            name: n("attn_k_norm.weight"),
            dims: vec![dh as u64],
            ty: TY_F32,
            data: f32_data(&kn),
        },
    ]
}

fn kvs() -> Vec<(&'static str, Kv)> {
    vec![("general.architecture", Kv::Str("qwen4exp"))]
}

/// 合成 GGUF を書いて full attention 層を組む。
fn build_layer(dir: &TempDir, n_head: usize, n_head_kv: usize, dh: usize) -> AttnLayer {
    let path = dir.path(&format!("nh{n_head}_kv{n_head_kv}_dh{dh}.gguf"));
    let seed = 2000 + (n_head * 31 + n_head_kv + dh) as u64;
    write_gguf(&path, &kvs(), &layer_tensors(n_head, n_head_kv, dh, seed));
    let f = GgufFile::open(&path).expect("合成 GGUF を開けない");
    let p = params(n_head, n_head_kv, dh);
    AttnLayer::from_gguf(&f, &p, ATTN_LAYER).expect("AttnLayer::from_gguf")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_bits_eq(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: 長さが違う");
    for i in 0..got.len() {
        assert_eq!(
            got[i].to_bits(),
            want[i].to_bits(),
            "{what}: 要素 {i} が {} ({:#010x}) と {} ({:#010x}) で違う",
            got[i],
            got[i].to_bits(),
            want[i],
            want[i].to_bits()
        );
    }
}

fn assert_all_finite(x: &[f32], what: &str) {
    for (i, v) in x.iter().enumerate() {
        assert!(
            v.is_finite(),
            "{what}: 要素 {i} が非有限 ({v}, bits {:#010x})",
            v.to_bits()
        );
    }
}

fn sum_f32(x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for v in x {
        s += *v;
    }
    s
}

// ===========================================================================
// 1. softmax の数値不変条件
// ===========================================================================

/// ±1e30 の有限 logits でも NaN/Inf を出さず、合計 1 に正規化される。
#[test]
fn softmax_extreme_finite_logits_stay_normalized() {
    let cases: Vec<Vec<f32>> = vec![
        vec![1e30, -1e30],
        vec![-1e30, 1e30, 0.0],
        vec![1e30; 8],
        vec![-1e30; 8],
        vec![f32::MAX, -f32::MAX],
        vec![1e30, 1e30, 1e30, 1e30],
        vec![1e30, -1e30, 1e30, -1e30, 0.0],
    ];
    for case in cases {
        let mut p = case.clone();
        softmax(&mut p);
        assert_all_finite(&p, "softmax 極端 logits");
        for (i, v) in p.iter().enumerate() {
            assert!(*v >= 0.0, "負の確率: case={case:?} i={i} p={v}");
            assert!(*v <= 1.0, "確率 > 1: case={case:?} i={i} p={v}");
        }
        let s = sum_f32(&p);
        assert!(
            (s - 1.0).abs() <= 1e-6,
            "合計が 1 でない: case={case:?} sum={s}"
        );
        // 最大 logit の要素は厳密に 1、他は厳密に 0 (差が 2e30 なら exp が 0 に落ちる)
        if case.iter().all(|v| *v == case[0]) {
            let u = 1.0 / case.len() as f32;
            for v in &p {
                assert_eq!(*v, u, "同値 logits が一様でない: case={case:?}");
            }
        }
    }

    // 2 要素で片側が 1e30 上: 厳密に (1, 0)。
    let mut p = vec![1e30f32, -1e30f32];
    softmax(&mut p);
    assert_eq!(p, vec![1.0, 0.0], "支配的な logit が確率 1 でない");

    // 符号を入れ替えると確率も入れ替わる。
    let mut q = vec![-1e30f32, 1e30f32];
    softmax(&mut q);
    assert_eq!(q, vec![0.0, 1.0]);
}

/// 長さ 1 の系列は logit の値によらず確率 1 (NaN/Inf を出さない)。
#[test]
fn softmax_length_one_is_exactly_one() {
    for x in [
        1e30f32,
        -1e30f32,
        0.0,
        f32::MAX,
        -f32::MAX,
        f32::NEG_INFINITY,
    ] {
        let mut p = [x];
        softmax(&mut p);
        assert_eq!(p[0], 1.0, "長さ 1 の softmax が 1 でない (x={x})");
    }
}

/// 全マスク行 (全要素 -inf) は一様分布で合計 1、NaN 無し。
#[test]
fn softmax_all_masked_row_is_uniform() {
    for n in 1..=9usize {
        let mut p = vec![f32::NEG_INFINITY; n];
        softmax(&mut p);
        assert_all_finite(&p, "全 -inf 行");
        let u = 1.0 / n as f32;
        for (i, v) in p.iter().enumerate() {
            assert_eq!(*v, u, "一様でない: n={n} i={i}");
        }
        let s = sum_f32(&p);
        assert!((s - 1.0).abs() <= 1e-6, "全 -inf 行の合計 {s} (n={n})");
    }

    // 空スライスは何もせず panic しない。
    let mut empty: Vec<f32> = Vec::new();
    softmax(&mut empty);
    assert!(empty.is_empty());
}

/// 因果マスクで末尾を -inf にした行: マスク側は厳密に 0、可視側は合計 1。
#[test]
fn softmax_causal_masked_tail_is_zero() {
    let mut row = vec![3.5f32, -1.25, f32::NEG_INFINITY, f32::NEG_INFINITY];
    softmax(&mut row);
    assert_all_finite(&row, "因果マスク行");
    assert_eq!(row[2], 0.0);
    assert_eq!(row[3], 0.0);
    assert!((sum_f32(&row) - 1.0).abs() <= 1e-6);
    assert!(row[0] > row[1], "スコア順が確率順になっていない");

    // 全マスク (長さ 1 の可視で、その 1 個が -inf) も一様に落ちる。
    let mut all = vec![f32::NEG_INFINITY; 5];
    softmax(&mut all);
    for v in &all {
        assert_eq!(*v, 1.0 / 5.0);
    }
}

/// 同じ入力の 2 回呼び出しはビット一致 (決定性)。
#[test]
fn softmax_is_deterministic() {
    let input: Vec<f32> = (0..17).map(|i| (i as f32 * 0.37).sin() * 1e30).collect();
    let mut a = input.clone();
    let mut b = input.clone();
    softmax(&mut a);
    softmax(&mut b);
    assert_eq!(bits(&a), bits(&b), "softmax が決定論的でない");
}

// ===========================================================================
// 2. スコアスケール
// ===========================================================================

/// `sgemm_scores_kvstrided` の alpha が 1 回だけ掛かり、値が手計算と一致する。
#[test]
fn score_scale_applied_once_matches_reference() {
    let dh = HEAD_DIM;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let a0 = 3.0f32;
    // q は 1 行・先頭要素だけ非ゼロ。k は 2 行で先頭要素 1 と 2。
    let mut q = vec![0.0f32; dh];
    q[0] = a0;
    let mut k = vec![0.0f32; 2 * dh];
    k[0] = 1.0;
    k[dh] = 2.0;
    let mut c = vec![0.0f32; 2];
    sgemm_scores_kvstrided(&q, dh, &k, dh, &mut c, 1, dh, 2, scale);
    let want0 = a0 * scale;
    let want1 = 2.0 * a0 * scale;
    assert!((c[0] - want0).abs() <= 1e-6 * want0.abs().max(1.0));
    assert!((c[1] - want1).abs() <= 1e-6 * want1.abs().max(1.0));

    // softmax 後を f64 参照と比べる (スケールが 2 回掛かっていれば値が変わる)。
    let mut p = c.clone();
    softmax(&mut p);
    let (s0, s1) = (want0 as f64, want1 as f64);
    let m = s0.max(s1);
    let (e0, e1) = ((s0 - m).exp(), (s1 - m).exp());
    let z = e0 + e1;
    assert!((p[0] as f64 - e0 / z).abs() <= 1e-6);
    assert!((p[1] as f64 - e1 / z).abs() <= 1e-6);
}

/// 1e30 級のスコアでも有限で、softmax が正規化できる。
#[test]
fn score_scale_extreme_scores_stay_finite() {
    let dh = HEAD_DIM;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let m = 2;
    let n = 3;
    let a = vec![1e15f32; m * dh];
    let b = vec![1e15f32; n * dh];
    let mut c = vec![0.0f32; m * n];
    sgemm_scores_kvstrided(&a, dh, &b, dh, &mut c, m, dh, n, scale);
    for (i, v) in c.iter().enumerate() {
        assert!(
            v.is_finite(),
            "スコア {i} が非有限 ({v})。8 * 1e15 * 1e15 * scale は f32 の範囲内のはず"
        );
        assert!(v.abs() < 1e32, "スコア {i} が想定より大きい ({v})");
    }
    for row in c.chunks_mut(n) {
        softmax(row);
        assert_all_finite(row, "極端スコアの softmax");
        let s = sum_f32(row);
        assert!((s - 1.0).abs() <= 1e-6, "合計 {s}");
    }
}

// ===========================================================================
// 3. 因果マスク (本番 attention)
// ===========================================================================

/// batch のトークン t は「先頭 t+1 行だけのキャッシュでの 1 トークン版」と
/// ビット一致する (= 因果界が `j <= base + t` で閉じている)。
#[test]
fn attend_batch_causal_bound_matches_prefix_attend() {
    let dir = TempDir::new("causal");
    let layer = build_layer(&dir, 2, 1, HEAD_DIM);
    let (row, qd) = (layer.kv_dim(), layer.q_dim());
    let ntok = 6usize;
    let mut rng = Rng::new(7);
    let ks: Vec<Vec<f32>> = (0..ntok)
        .map(|_| (0..row).map(|_| rng.next_sym()).collect())
        .collect();
    let vs: Vec<Vec<f32>> = (0..ntok)
        .map(|_| (0..row).map(|_| rng.next_sym()).collect())
        .collect();
    let qs: Vec<f32> = (0..ntok * qd).map(|_| rng.next_sym()).collect();

    let mut full = AttnCache::new(N_LAYER, 1, HEAD_DIM, 64).unwrap();
    for j in 0..ntok {
        full.push(ATTN_LAYER, &ks[j], &vs[j]).unwrap();
    }
    let batch = layer.attend_batch(&qs, ntok, &full, ATTN_LAYER).unwrap();
    assert_all_finite(&batch, "batch 出力");

    for t in 0..ntok {
        // 先頭 t+1 行だけのキャッシュで 1 トークン版。
        let mut prefix = AttnCache::new(N_LAYER, 1, HEAD_DIM, 64).unwrap();
        for j in 0..=t {
            prefix.push(ATTN_LAYER, &ks[j], &vs[j]).unwrap();
        }
        let q = &qs[t * qd..(t + 1) * qd];
        let one = layer.attend(q, &prefix, ATTN_LAYER).unwrap();
        assert_bits_eq(
            &batch[t * qd..(t + 1) * qd],
            &one,
            &format!("token {t} の batch と 1 トークン版"),
        );

        // `attend_visible(0..=t)` も同じ因果界を表す。
        let cells: Vec<usize> = (0..=t).collect();
        let vis = layer.attend_visible(q, &full, ATTN_LAYER, &cells).unwrap();
        assert_bits_eq(&vis, &one, &format!("token {t} の visible と 1 トークン版"));
    }
}

/// 未来 (自分より後ろ) の KV を書き換えても、過去トークンの出力はビット不変。
#[test]
fn attend_future_kv_change_does_not_touch_past() {
    let dir = TempDir::new("future");
    let layer = build_layer(&dir, 2, 1, HEAD_DIM);
    let (row, qd) = (layer.kv_dim(), layer.q_dim());
    let ntok = 6usize;
    let mut rng = Rng::new(11);
    let ks: Vec<Vec<f32>> = (0..ntok)
        .map(|_| (0..row).map(|_| rng.next_sym()).collect())
        .collect();
    let vs: Vec<Vec<f32>> = (0..ntok)
        .map(|_| (0..row).map(|_| rng.next_sym()).collect())
        .collect();
    let qs: Vec<f32> = (0..ntok * qd).map(|_| rng.next_sym()).collect();

    let mut cache = AttnCache::new(N_LAYER, 1, HEAD_DIM, 64).unwrap();
    for j in 0..ntok {
        cache.push(ATTN_LAYER, &ks[j], &vs[j]).unwrap();
    }
    let before = layer.attend_batch(&qs, ntok, &cache, ATTN_LAYER).unwrap();

    // 位置 4,5 を別の値に差し替える。
    cache.truncate_layer(ATTN_LAYER, 4).unwrap();
    let mut rng2 = Rng::new(999);
    for _ in 4..ntok {
        let k: Vec<f32> = (0..row).map(|_| rng2.next_sym() * 3.0).collect();
        let v: Vec<f32> = (0..row).map(|_| rng2.next_sym() * 3.0).collect();
        cache.push(ATTN_LAYER, &k, &v).unwrap();
    }
    let after = layer.attend_batch(&qs, ntok, &cache, ATTN_LAYER).unwrap();

    // トークン 0..=3 の可視範囲は 0..=3 なので、未来の差し替えに影響されない。
    for t in 0..4 {
        assert_bits_eq(
            &after[t * qd..(t + 1) * qd],
            &before[t * qd..(t + 1) * qd],
            &format!("未来 KV 差し替え後の token {t}"),
        );
    }
    // 差し替えが効いていること (テストが空振りしていない証拠)。
    assert!(
        after[4 * qd..(5 + 1) * qd] != before[4 * qd..(5 + 1) * qd],
        "未来の KV を変えたのにトークン 4/5 の出力が変わっていない"
    );
}

/// 長さ 1: 確率が厳密に 1 なので出力は v 行そのもの (スコアが 1e30 級でも)。
#[test]
fn attend_length_one_returns_v_exactly() {
    let dir = TempDir::new("len1");
    let layer = build_layer(&dir, 2, 1, HEAD_DIM);
    let (row, qd) = (layer.kv_dim(), layer.q_dim());
    let mut rng = Rng::new(21);
    let v: Vec<f32> = (0..row).map(|_| rng.next_sym()).collect();

    for kmag in [1.0f32, 1e15f32, -1e15f32] {
        let mut cache = AttnCache::new(N_LAYER, 1, HEAD_DIM, 64).unwrap();
        let k: Vec<f32> = (0..row)
            .map(|i| if i % 2 == 0 { kmag } else { -kmag })
            .collect();
        cache.push(ATTN_LAYER, &k, &v).unwrap();
        let q: Vec<f32> = (0..qd).map(|_| 1e15).collect();
        let out = layer.attend(&q, &cache, ATTN_LAYER).unwrap();
        assert_all_finite(&out, "長さ 1 の attend");
        // 出力 head ごとに v 行の同じ head 区間と一致 (n_head=2, n_head_kv=1)。
        for h in 0..2 {
            assert_bits_eq(
                &out[h * HEAD_DIM..(h + 1) * HEAD_DIM],
                &v[..HEAD_DIM],
                &format!("長さ 1 の出力 head {h} (kmag={kmag})"),
            );
        }
        let batch = layer.attend_batch(&q, 1, &cache, ATTN_LAYER).unwrap();
        assert_bits_eq(&batch, &out, "長さ 1 の batch と単独");
    }
}

/// 全スコア -inf (全マスク相当) の attention は一様平均に落ち、有限。
#[test]
fn attend_all_neg_inf_scores_is_uniform_average() {
    let dir = TempDir::new("allinf");
    let layer = build_layer(&dir, 1, 1, HEAD_DIM);
    let (row, qd) = (layer.kv_dim(), layer.q_dim());
    let n = 5usize;
    let mut rng = Rng::new(31);
    let vs: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..row).map(|_| rng.next_sym()).collect())
        .collect();
    let mut cache = AttnCache::new(N_LAYER, 1, HEAD_DIM, 64).unwrap();
    for j in 0..n {
        // k = -inf, q > 0 → 内積 -inf。softmax の全 -inf 分岐に入る。
        cache
            .push(ATTN_LAYER, &vec![f32::NEG_INFINITY; row], &vs[j])
            .unwrap();
    }
    let q = vec![1.0f32; qd];
    let out = layer.attend(&q, &cache, ATTN_LAYER).unwrap();
    assert_all_finite(&out, "全 -inf スコアの attend");

    // 手計算: p = 1/n を j 昇順に足す。
    let p = 1.0f32 / n as f32;
    let mut want = vec![0.0f32; qd];
    for j in 0..n {
        for d in 0..qd {
            want[d] += p * vs[j][d];
        }
    }
    assert_bits_eq(&out, &want, "全 -inf スコアの一様平均");
}

/// 極端 logits (|score| ~ 2.8e30) でも出力が有限で、最大スコア行の v に一致する。
#[test]
fn attend_extreme_logits_dominant_row_wins() {
    let dir = TempDir::new("extreme");
    let layer = build_layer(&dir, 1, 1, HEAD_DIM);
    let (row, qd) = (layer.kv_dim(), layer.q_dim());
    let mut rng = Rng::new(41);
    let v0: Vec<f32> = (0..row).map(|_| rng.next_sym()).collect();
    let v1: Vec<f32> = (0..row).map(|_| rng.next_sym()).collect();
    let v2: Vec<f32> = (0..row).map(|_| rng.next_sym()).collect();
    let mut cache = AttnCache::new(N_LAYER, 1, HEAD_DIM, 64).unwrap();
    cache.push(ATTN_LAYER, &vec![1e15f32; row], &v0).unwrap();
    cache.push(ATTN_LAYER, &vec![-1e15f32; row], &v1).unwrap();
    cache.push(ATTN_LAYER, &vec![0.0f32; row], &v2).unwrap();

    let q = vec![1e15f32; qd];
    let out = layer.attend(&q, &cache, ATTN_LAYER).unwrap();
    assert_all_finite(&out, "極端 logits の attend");
    // スコア: 8e30*scale, -8e30*scale, 0 → max は行 0、他は exp(-∞) = 0。
    assert_bits_eq(&out, &v0, "極端 logits で最大スコア行が選ばれていない");

    // batch でも NaN/Inf が出ない (因果界は各トークンで閉じる)。
    let qs: Vec<f32> = (0..3 * qd).map(|_| 1e15f32).collect();
    let batch = layer.attend_batch(&qs, 3, &cache, ATTN_LAYER).unwrap();
    assert_all_finite(&batch, "極端 logits の batch");
    // token 0 は行 0 だけを見る → v0。
    assert_bits_eq(&batch[..qd], &v0, "batch token 0 が v0 でない");
}

// ===========================================================================
// 4. sliding-window (MTP KV) の境界
// ===========================================================================

fn row_of(i: usize, w: usize) -> Vec<f32> {
    vec![i as f32; w]
}

/// 上限を超えたら古い位置から捨て、残るのは最新 `cap` 行。絶対位置の帳尻も合う。
#[test]
fn sliding_window_keeps_newest_rows_and_absolute_pos() {
    let cap = 3usize;
    let mut kv = MtpKvCache::with_policy(1, 2, KvPolicy { max_pos: Some(cap) });
    for i in 0..10usize {
        kv.push_checked(&row_of(i, 2), &row_of(10_000 + i, 2))
            .unwrap();
        assert!(kv.len() <= cap, "push {i} 後に上限 {} を超えた", kv.len());
        assert_eq!(kv.pos_end(), i + 1, "絶対位置がずれた (push {i})");
    }
    assert_eq!(kv.len(), cap);
    assert_eq!(kv.evicted(), 7);
    assert_eq!(kv.max_pos(), Some(cap));
    // 残る行は絶対位置 7,8,9。
    for j in 0..cap {
        assert_eq!(
            &kv.k[j * 2..(j + 1) * 2],
            &row_of(7 + j, 2)[..],
            "k の残り行 {j} が最新でない"
        );
        assert_eq!(
            &kv.v[j * 2..(j + 1) * 2],
            &row_of(10_000 + 7 + j, 2)[..],
            "v の残り行 {j} が k と揃っていない"
        );
    }
}

/// 上限に届くまでは 1 行も捨てない (無制限版とビット一致)。
#[test]
fn sliding_window_under_cap_matches_unbounded() {
    let mut plain = MtpKvCache::new(1, 2);
    let mut gated = MtpKvCache::with_policy(1, 2, KvPolicy { max_pos: Some(4) });
    for i in 0..4usize {
        plain.push(&row_of(i, 2), &row_of(i + 100, 2));
        gated.push(&row_of(i, 2), &row_of(i + 100, 2));
    }
    assert_eq!(gated.evicted(), 0);
    assert_eq!(bits(&plain.k), bits(&gated.k));
    assert_eq!(bits(&plain.v), bits(&gated.v));
    assert_eq!(plain.pos_end(), gated.pos_end());
}

/// 上限 0 / 未設定は無制限として扱う (env 側で弾く契約)。
#[test]
fn sliding_window_zero_or_none_cap_keeps_all() {
    for policy in [KvPolicy::off(), KvPolicy { max_pos: Some(0) }] {
        let mut kv = MtpKvCache::with_policy(1, 2, policy);
        for i in 0..5usize {
            kv.push_checked(&row_of(i, 2), &row_of(i, 2)).unwrap();
        }
        assert_eq!(kv.len(), 5, "上限 {policy:?} で行が捨てられた");
        assert_eq!(kv.evicted(), 0);
        assert_eq!(kv.pos_end(), 5);
    }
}

/// resync の境界: eviction 済みの位置へは戻せない。先へは伸ばせない。
#[test]
fn sliding_window_resync_bounds() {
    let mut kv = MtpKvCache::with_policy(1, 2, KvPolicy { max_pos: Some(2) });
    for i in 0..5usize {
        kv.push_checked(&row_of(i, 2), &row_of(i, 2)).unwrap();
    }
    assert_eq!((kv.len(), kv.evicted(), kv.pos_end()), (2, 3, 5));

    assert!(kv.resync(2).is_err(), "eviction 済みの位置へ戻せてしまった");
    assert!(kv.resync(6).is_err(), "持っていない位置へ進めてしまった");
    kv.resync(5).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (2, 5), "同じ位置で変わった");

    kv.resync(4).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (1, 4));
    // 残るのは絶対位置 3 の行 (先頭が落ちる)。
    assert_eq!(&kv.k[..2], &row_of(3, 2)[..]);

    kv.resync(3).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (0, 3), "全捨てができていない");

    // 空からもう一度積むと絶対位置は 3 から続く。
    kv.push_checked(&row_of(77, 2), &row_of(77, 2)).unwrap();
    assert_eq!((kv.len(), kv.pos_end()), (1, 4));
    assert_eq!(&kv.k[..2], &row_of(77, 2)[..]);
}

/// push_checked は行長・非有限値・stride 0 を release でも弾く。
#[test]
fn sliding_window_push_checked_rejects_bad_rows() {
    let mut kv = MtpKvCache::new(1, 2);
    assert!(
        kv.push_checked(&[1.0], &[1.0, 2.0]).is_err(),
        "行長の不一致を通した"
    );
    assert!(
        kv.push_checked(&[1.0, f32::INFINITY], &[0.0, 0.0]).is_err(),
        "k の Inf を通した"
    );
    assert!(
        kv.push_checked(&[0.0, 0.0], &[f32::NAN, 0.0]).is_err(),
        "v の NaN を通した"
    );
    assert_eq!(kv.len(), 0, "弾いたのに積まれている");

    let mut zero = MtpKvCache::new(0, 0);
    assert!(zero.push_checked(&[], &[]).is_err(), "stride 0 を通した");
}

/// sliding window の attention は「残った行だけ」を見る。絶対位置の対応が
/// ずれていないことを、行に埋めた絶対位置の値で固定する。
#[test]
fn sliding_window_rows_encode_absolute_positions() {
    let cap = 4usize;
    let mut kv = MtpKvCache::with_policy(1, 1, KvPolicy { max_pos: Some(cap) });
    for i in 0..13usize {
        kv.push_checked(&[i as f32], &[i as f32]).unwrap();
    }
    assert_eq!(kv.evicted(), 9);
    // 保持行 j の値 = evicted + j (古い位置を落としただけ)。
    for j in 0..kv.len() {
        assert_eq!(kv.k[j], (kv.evicted() + j) as f32);
        assert_eq!(kv.v[j], (kv.evicted() + j) as f32);
    }
    // 直近 cap 本 = 絶対位置 [9, 12]。
    assert_eq!(kv.k[0], 9.0);
    assert_eq!(kv.k[kv.len() - 1], 12.0);
    assert_eq!(kv.pos_end(), 13);
}
