//! Task 5049: GDN 再帰状態・conv1d リング・chunked prefill 境界・セッション
//! リセット分離の敵対的 CPU 監査 (CPU 専用・合成小次元・外部ファイルなし)。
//!
//! 監査対象 (公開 API のみ):
//! `GdnParams` / `GdnWeights` / `GdnState` / `GdnCore` / `forward_token_core` /
//! `forward_batch_core_gate` / `scan_chunked_core` / `chunk_plan` / `GateKind` /
//! `denno_engine::gdn::wy::wy_head_scan` / `KvCache` / `kv_slot_audit`。
//!
//! 観点:
//! 1. chunk サイズ 1 / 2 / 7 / 16 / 系列長の約数 (exact multiple) / 系列長より
//!    大きい chunk で、chunked prefill が token 逐次と一致する (conv は bit 一致)。
//! 2. `chunk_plan` の全域不変条件 (被覆・空 chunk 無し・chunk 数上限)。
//! 3. `forward_batch_core_gate` (CPU バッチ prefill) が逐次と bit 一致し、
//!    任意の chunk 境界で分割しても bit 一致する (conv リングの巻き戻し)。
//! 4. `GdnState::reset` と `KvCache::reset` が状態を完全に零化し、reset 後の
//!    系列が新品状態と bit 一致する (会話をまたぐ状態リーク無し)。
//! 5. GDN スロット付きキャッシュの巻き戻し (truncate) は拒否され、状態不変。
//! 6. gdn_snapshot / gdn_restore は所有コピーで bit 一致・別キャッシュへ漏れない。
//! 7. 非有限 (NaN / Inf) の入力・初期状態を注入しても panic せず、有限値へ
//!    握り潰さず伝播する (fail-closed)。reset は非有限も消す。

use denno_engine::gdn::wy::wy_head_scan;
use denno_engine::gdn::{
    chunk_plan, forward_batch_core_gate, forward_token_core, scan_chunked_core, GateKind, GdnCore,
    GdnParams, GdnState, GdnWeights,
};
use denno_engine::kv_cache::{KvCache, TruncateError, TruncateOutcome};
use denno_engine::kv_slot_audit;

// ---- 決定的な合成データ ------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

/// nk=2 / nv=4 (タイル repeat 規約)・d_conv=4 (conv 履歴 cs=3) の小型形状。
fn params() -> GdnParams {
    GdnParams {
        n_embd: 8,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k_dim: 4,
        head_v_dim: 4,
        d_conv: 4,
        eps: 1e-6,
    }
}

fn weights(p: &GdnParams, seed: u32) -> GdnWeights {
    let mut s = seed;
    GdnWeights {
        w_qkv: vec_lcg(p.qkv_dim() * p.n_embd, &mut s),
        w_gate: vec_lcg(p.value_dim() * p.n_embd, &mut s),
        w_beta: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        w_alpha: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
        // 減衰契約: ssm_a < 0。head ごとに強さを変える。
        ssm_a: (0..p.n_v_heads).map(|h| -0.3 - 0.2 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.05 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 0.9 + 0.05 * i as f32).collect(),
        w_out: vec_lcg(p.n_embd * p.value_dim(), &mut s),
    }
}

fn core(w: &GdnWeights) -> GdnCore<'_> {
    GdnCore {
        conv1d: &w.conv1d,
        ssm_a: &w.ssm_a,
        ssm_dt: &w.ssm_dt,
        ssm_norm: &w.ssm_norm,
    }
}

/// 投影済み行 (トークン方向に平坦化)。
struct Rows {
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta_raw: Vec<f32>,
    alpha: Vec<f32>,
    n: usize,
}

fn rows(p: &GdnParams, n: usize, seed: u32) -> Rows {
    let mut s = seed;
    Rows {
        qkv: vec_lcg(n * p.qkv_dim(), &mut s),
        z: vec_lcg(n * p.value_dim(), &mut s),
        beta_raw: vec_lcg(n * p.n_v_heads, &mut s),
        alpha: vec_lcg(n * p.n_v_heads, &mut s),
        n,
    }
}

impl Rows {
    /// 先頭 `lo` から `hi` までのスライス (chunk 分割用)。
    fn slice(&self, p: &GdnParams, lo: usize, hi: usize) -> Rows {
        Rows {
            qkv: self.qkv[lo * p.qkv_dim()..hi * p.qkv_dim()].to_vec(),
            z: self.z[lo * p.value_dim()..hi * p.value_dim()].to_vec(),
            beta_raw: self.beta_raw[lo * p.n_v_heads..hi * p.n_v_heads].to_vec(),
            alpha: self.alpha[lo * p.n_v_heads..hi * p.n_v_heads].to_vec(),
            n: hi - lo,
        }
    }
}

fn nonzero_state(p: &GdnParams, seed: u32) -> GdnState {
    let mut s = seed;
    GdnState {
        conv: vec_lcg(p.conv_state_len(), &mut s)
            .into_iter()
            .map(|v| 0.3 * v)
            .collect(),
        ssm: vec_lcg(p.ssm_state_len(), &mut s)
            .into_iter()
            .map(|v| 0.2 * v)
            .collect(),
    }
}

// ---- 実行ヘルパ --------------------------------------------------------------

/// token 逐次 AR (out_w 投影前の y [n × value_dim])。state を前進させる。
fn run_seq(p: &GdnParams, cw: &GdnCore<'_>, r: &Rows, st: &mut GdnState) -> Vec<f32> {
    let cd = p.qkv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(r.n * vd);
    for t in 0..r.n {
        y.extend_from_slice(&forward_token_core(
            p,
            cw,
            &r.qkv[t * cd..(t + 1) * cd],
            &r.z[t * vd..(t + 1) * vd],
            &r.beta_raw[t * nv..(t + 1) * nv],
            &r.alpha[t * nv..(t + 1) * nv],
            st,
        ));
    }
    y
}

fn run_chunked(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    r: &Rows,
    st: &mut GdnState,
    nc: usize,
    cl: usize,
) -> Vec<f32> {
    scan_chunked_core(p, cw, &r.qkv, &r.z, &r.beta_raw, &r.alpha, st, nc, cl)
}

fn run_batch(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    r: &Rows,
    st: &mut GdnState,
    gate: GateKind,
) -> Vec<f32> {
    forward_batch_core_gate(p, cw, &r.qkv, &r.z, &r.beta_raw, &r.alpha, st, gate)
}

/// 長さ n を chunk 長 c で割った (n_chunks, chunk_len)。端数は末尾 chunk に寄る。
fn uniform_plan(n: usize, c: usize) -> (usize, usize) {
    ((n + c - 1) / c, c)
}

// ---- 検証ヘルパ --------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "長さ不一致 ({} vs {})", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    let d = max_abs_diff(a, b);
    let scale = b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let tol = 1e-5 + 1e-5 * scale;
    assert!(d <= tol, "{what}: max abs diff {d:.3e} > {tol:.3e}");
}

fn assert_finite(v: &[f32], what: &str) {
    for (i, &x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] が有限でない: {x}");
    }
}

// ============================================================================
// 1. chunk サイズ不変性 (1 / 2 / 7 / 16 / 約数 / 系列長より大きい)
// ============================================================================

/// 代表的な系列長で、指定した chunk サイズすべてについて chunked prefill が
/// token 逐次と一致すること。conv 状態 (入力末尾 cs 本の関数) は bit 一致。
/// 1 chunk に収まる (chunk_len >= n) 分割は演算順序が逐次と同一なので
/// y・ssm も bit 一致する — これを明示的に要求する。
#[test]
fn chunk_sizes_1_2_7_16_and_beyond_match_recurrent() {
    let p = params();
    let w = weights(&p, 0x5049_0001);
    let cw = core(&w);
    let vd = p.value_dim();

    for &t_len in &[1usize, 2, 7, 16, 17, 32, 33, 64, 100] {
        let r = rows(&p, t_len, 0x5049_0100 + t_len as u32);
        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &cw, &r, &mut st_seq);
        assert_eq!(y_seq.len(), t_len * vd);
        assert_finite(&y_seq, "逐次 y");

        // 1 / 2 / 7 / 16 / 系列長 (1 chunk) / 系列長より大きい chunk。
        let mut sizes = vec![1usize, 2, 7, 16, t_len, t_len + 5];
        // exact multiple: t_len の約数 (2 以上) を 1 つ足す。
        if let Some(d) = (2..t_len).rev().find(|d| t_len % d == 0) {
            sizes.push(d);
        }
        sizes.sort_unstable();
        sizes.dedup();

        for cl in sizes {
            let (nc, cl) = uniform_plan(t_len, cl);
            assert!(nc >= 1 && cl >= 1);
            assert!(nc * cl >= t_len, "T={t_len} cl={cl}: 被覆不足");

            let mut st_ch = GdnState::new(&p);
            let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
            assert_eq!(y_ch.len(), t_len * vd, "T={t_len} cl={cl}: y 長");
            assert_finite(&y_ch, &format!("T={t_len} cl={cl}: chunked y"));

            if nc == 1 {
                // 単一 chunk: 逐次と同じ演算順序 → bit 一致。
                assert_eq!(
                    bits(&y_ch),
                    bits(&y_seq),
                    "T={t_len} cl={cl}: 単一 chunk なのに y が bit 不一致"
                );
                assert_eq!(
                    bits(&st_ch.ssm),
                    bits(&st_seq.ssm),
                    "T={t_len} cl={cl}: 単一 chunk なのに ssm が bit 不一致"
                );
            } else {
                assert_close(&y_ch, &y_seq, &format!("T={t_len} cl={cl}: y"));
                assert_close(&st_ch.ssm, &st_seq.ssm, &format!("T={t_len} cl={cl}: ssm"));
            }
            // conv は「最終 cs 入力」だけの関数なので分割に依らず bit 一致。
            assert_eq!(
                bits(&st_ch.conv),
                bits(&st_seq.conv),
                "T={t_len} cl={cl}: conv 状態が bit 不一致"
            );
        }
    }
}

/// 非零初期状態から開始しても、chunk サイズを変えて一致すること
/// (初期 conv 履歴が chunk 境界で巻き戻される経路)。
#[test]
fn chunk_sizes_match_from_nonzero_initial_state() {
    let p = params();
    let w = weights(&p, 0x5049_0200);
    let cw = core(&w);
    let n = 23usize;
    let r = rows(&p, n, 0x5049_0201);
    let st0 = nonzero_state(&p, 0x5049_0202);

    let mut st_seq = st0.clone();
    let y_seq = run_seq(&p, &cw, &r, &mut st_seq);

    for &cl in &[1usize, 2, 7, 16, 23, 31] {
        let (nc, cl) = uniform_plan(n, cl);
        let mut st_ch = st0.clone();
        let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
        if nc == 1 {
            assert_eq!(bits(&y_ch), bits(&y_seq), "cl={cl}: 単一 chunk y");
            assert_eq!(
                bits(&st_ch.ssm),
                bits(&st_seq.ssm),
                "cl={cl}: 単一 chunk ssm"
            );
        } else {
            assert_close(&y_ch, &y_seq, &format!("cl={cl}: y"));
            assert_close(&st_ch.ssm, &st_seq.ssm, &format!("cl={cl}: ssm"));
        }
        assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv), "cl={cl}: conv");
    }
}

// ============================================================================
// 2. chunk_plan の全域不変条件
// ============================================================================

/// `chunk_plan` が返す (n_chunks, chunk_len) は
///   - n == 0 → (1, 0)
///   - n > 0 → chunk_len >= 1・n_chunks * chunk_len >= n (被覆)
///   - 末尾 chunk が空にならない ((n_chunks-1) * chunk_len < n)
///   - n_chunks <= max_chunks
/// を常に満たすこと。加えて n <= min_tokens では 1 chunk 逐次相当。
#[test]
fn chunk_plan_invariants_exhaustive() {
    for n in 0usize..=200 {
        for &min_tokens in &[0usize, 1, 7, 64, 300] {
            for &chunk_tokens in &[1usize, 2, 3, 7, 16, 64, 256] {
                for &max_chunks in &[1usize, 2, 3, 16, 64] {
                    let (nc, cl) = chunk_plan(n, min_tokens, chunk_tokens, max_chunks);
                    let tag = format!(
                        "n={n} min={min_tokens} ct={chunk_tokens} mc={max_chunks} -> ({nc},{cl})"
                    );
                    if n == 0 {
                        assert_eq!((nc, cl), (1, 0), "{tag}");
                        continue;
                    }
                    assert!(nc >= 1, "{tag}: n_chunks が 0");
                    assert!(cl >= 1, "{tag}: chunk_len が 0");
                    assert!(
                        nc.checked_mul(cl).map_or(false, |c| c >= n),
                        "{tag}: 系列を被覆していない"
                    );
                    assert!(
                        (nc - 1) * cl < n,
                        "{tag}: 末尾 chunk が空 (chunk_len が大きすぎる)"
                    );
                    assert!(nc <= max_chunks, "{tag}: chunk 数が上限超過");
                    if n <= min_tokens {
                        assert_eq!((nc, cl), (1, n), "{tag}: min_tokens 以下は 1 chunk");
                    }
                }
            }
        }
    }
}

/// 過大な chunk 数 (末尾に空 chunk が複数できる) を渡しても、空 chunk を
/// 読み飛ばして逐次と一致し、状態を余計に進めないこと。
#[test]
fn over_provisioned_chunk_count_ignores_empty_tail() {
    let p = params();
    let w = weights(&p, 0x5049_0350);
    let cw = core(&w);
    let n = 5usize;
    let r = rows(&p, n, 0x5049_0351);

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &r, &mut st_seq);

    for &(nc, cl) in &[
        (n + 3, 1usize),
        (n + 1, 2),
        (2, n + 7),
        (3, n),
        (1, n + 100),
    ] {
        assert!(nc * cl >= n, "({nc},{cl}) が被覆しない");
        let mut st = GdnState::new(&p);
        let y = run_chunked(&p, &cw, &r, &mut st, nc, cl);
        assert_eq!(y.len(), n * p.value_dim(), "({nc},{cl}) y 長");
        if nc == 1 {
            assert_eq!(bits(&y), bits(&y_seq), "({nc},{cl}) 単一 chunk y");
            assert_eq!(
                bits(&st.ssm),
                bits(&st_seq.ssm),
                "({nc},{cl}) 単一 chunk ssm"
            );
        } else {
            assert_close(&y, &y_seq, &format!("({nc},{cl}) y"));
            assert_close(&st.ssm, &st_seq.ssm, &format!("({nc},{cl}) ssm"));
        }
        assert_eq!(bits(&st.conv), bits(&st_seq.conv), "({nc},{cl}) conv");
    }
}

/// `chunk_plan` の出力をそのまま `scan_chunked_core` に渡して逐次と一致する。
#[test]
fn chunk_plan_outputs_feed_scan_correctly() {
    let p = params();
    let w = weights(&p, 0x5049_0300);
    let cw = core(&w);
    for &n in &[1usize, 5, 16, 33, 70] {
        let r = rows(&p, n, 0x5049_0301 + n as u32);
        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &cw, &r, &mut st_seq);
        for &(min_tokens, chunk_tokens, max_chunks) in &[
            (0usize, 1usize, 64usize),
            (0, 2, 8),
            (0, 7, 4),
            (0, 16, 2),
            (0, 16, 16),
            (4, 3, 8),
        ] {
            let (nc, cl) = chunk_plan(n, min_tokens, chunk_tokens, max_chunks);
            let mut st_ch = GdnState::new(&p);
            let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
            if nc == 1 {
                assert_eq!(bits(&y_ch), bits(&y_seq), "n={n} ({nc},{cl}) y");
            } else {
                assert_close(&y_ch, &y_seq, &format!("n={n} ({nc},{cl}) y"));
                assert_close(&st_ch.ssm, &st_seq.ssm, &format!("n={n} ({nc},{cl}) ssm"));
            }
            assert_eq!(
                bits(&st_ch.conv),
                bits(&st_seq.conv),
                "n={n} ({nc},{cl}) conv"
            );
        }
    }
}

// ============================================================================
// 3. CPU バッチ prefill (forward_batch_core_gate) の chunk 分割 bit 一致
// ============================================================================

/// 全系列を 1 回で処理した結果が token 逐次と bit 一致し、任意の境界で 2 分割
/// しても結果 (y・conv・ssm) が 1 回処理と bit 一致すること。
/// 境界は conv 履歴 cs=3 の内側 (1,2,3) と外側 (4,7, ...) を含める。
#[test]
fn batch_prefill_split_boundaries_are_bit_exact() {
    let p = params();
    let w = weights(&p, 0x5049_0400);
    let cw = core(&w);
    let n = 19usize;
    let r = rows(&p, n, 0x5049_0401);
    let st0 = nonzero_state(&p, 0x5049_0402);

    for gate in [GateKind::Silu, GateKind::Sigmoid] {
        // 参照: token 逐次。
        let mut st_seq = st0.clone();
        let y_seq: Vec<f32> = {
            let cd = p.qkv_dim();
            let vd = p.value_dim();
            let nv = p.n_v_heads;
            let mut y = Vec::new();
            for t in 0..n {
                y.extend_from_slice(&denno_engine::gdn::forward_token_core_gate(
                    &p,
                    &cw,
                    &r.qkv[t * cd..(t + 1) * cd],
                    &r.z[t * vd..(t + 1) * vd],
                    &r.beta_raw[t * nv..(t + 1) * nv],
                    &r.alpha[t * nv..(t + 1) * nv],
                    &mut st_seq,
                    gate,
                ));
            }
            y
        };

        // 1 回処理 = 逐次と bit 一致。
        let mut st_whole = st0.clone();
        let y_whole = run_batch(&p, &cw, &r, &mut st_whole, gate);
        assert_eq!(bits(&y_whole), bits(&y_seq), "gate={gate:?}: 1 回処理 y");
        assert_eq!(
            bits(&st_whole.conv),
            bits(&st_seq.conv),
            "gate={gate:?}: conv"
        );
        assert_eq!(bits(&st_whole.ssm), bits(&st_seq.ssm), "gate={gate:?}: ssm");

        // 2 分割 (各境界) でも 1 回処理と bit 一致。
        for split in [1usize, 2, 3, 4, 7, n - 1] {
            let a = r.slice(&p, 0, split);
            let b = r.slice(&p, split, n);
            let mut st = st0.clone();
            let mut y = run_batch(&p, &cw, &a, &mut st, gate);
            y.extend_from_slice(&run_batch(&p, &cw, &b, &mut st, gate));
            assert_eq!(
                bits(&y),
                bits(&y_whole),
                "gate={gate:?} split={split}: 分割 y が 1 回処理と不一致"
            );
            assert_eq!(
                bits(&st.conv),
                bits(&st_whole.conv),
                "gate={gate:?} split={split}: conv が不一致"
            );
            assert_eq!(
                bits(&st.ssm),
                bits(&st_whole.ssm),
                "gate={gate:?} split={split}: ssm が不一致"
            );
        }
    }
}

// ============================================================================
// 4. リセットの完全性 (会話をまたぐ状態リーク無し)
// ============================================================================

/// `GdnState::reset` は `GdnState::new` と bit 一致の状態に戻し、非有限の
/// ゴミも消す。reset 後の系列は新品状態の系列と bit 一致する。
#[test]
fn gdn_state_reset_equals_fresh_and_no_bleed() {
    let p = params();
    let w = weights(&p, 0x5049_0500);
    let cw = core(&w);
    let r = rows(&p, 17, 0x5049_0501);

    // 新品状態での系列。
    let mut st_fresh = GdnState::new(&p);
    let y_fresh = run_seq(&p, &cw, &r, &mut st_fresh);

    // 前会話の残骸 (有限値 + 非有限) を入れて reset。
    let mut st = nonzero_state(&p, 0x5049_0502);
    st.conv[0] = f32::NAN;
    st.ssm[0] = f32::INFINITY;
    st.reset();

    let fresh_zero = GdnState::new(&p);
    assert_eq!(
        bits(&st.conv),
        bits(&fresh_zero.conv),
        "reset 後の conv が零でない"
    );
    assert_eq!(
        bits(&st.ssm),
        bits(&fresh_zero.ssm),
        "reset 後の ssm が零でない"
    );

    let y = run_seq(&p, &cw, &r, &mut st);
    assert_eq!(bits(&y), bits(&y_fresh), "reset 後の系列が新品と不一致");
    assert_eq!(
        bits(&st.conv),
        bits(&st_fresh.conv),
        "reset 後の conv が新品と不一致"
    );
    assert_eq!(
        bits(&st.ssm),
        bits(&st_fresh.ssm),
        "reset 後の ssm が新品と不一致"
    );
}

/// `KvCache::reset` は len と全 GDN スロットを零化し、reset 後の系列が
/// 新品キャッシュの系列と bit 一致すること (スロット再利用の状態リーク検査)。
#[test]
fn kv_cache_reset_zeroes_gdn_and_matches_fresh() {
    let p = params();
    let w = weights(&p, 0x5049_0600);
    let cw = core(&w);
    let (conv_len, ssm_len) = (p.conv_state_len(), p.ssm_state_len());

    // 層 0 = GDN、層 1 = full attention。
    let mut c = KvCache::new(2, 4, 64);
    c.attach_gdn_slot(0, conv_len, ssm_len);

    // KV 行と GDN 状態に「前会話」の値を入れる。
    {
        let (k, v) = c.kv_bufs(1, 3);
        k[..12].fill(1.5);
        v[..12].fill(-2.5);
    }
    c.advance(3);
    {
        let (cv, s) = c.gdn_state_mut(0).unwrap();
        cv.fill(0.25);
        s.fill(-0.75);
    }
    let epoch_before = c.epoch();

    c.reset();
    assert_eq!(c.len(), 0, "reset 後 len が 0 でない");
    assert_eq!(c.epoch(), epoch_before + 1, "reset は epoch を進めるべき");
    assert!(
        kv_slot_audit::audit_reset_complete(&c).is_ok(),
        "reset 後の状態が零化されていない: {:?}",
        kv_slot_audit::audit_reset_complete(&c)
    );

    // reset 後の系列が新品キャッシュの系列と bit 一致。
    let r = rows(&p, 13, 0x5049_0601);

    let mut fresh = KvCache::new(2, 4, 64);
    fresh.attach_gdn_slot(0, conv_len, ssm_len);
    let (y_fresh, conv_fresh, ssm_fresh) = run_rows_into_slot(&p, &cw, &r, &mut fresh, 0);
    let (y_re, conv_re, ssm_re) = run_rows_into_slot(&p, &cw, &r, &mut c, 0);

    assert_eq!(bits(&y_re), bits(&y_fresh), "reset 後の y が新品と不一致");
    assert_eq!(
        bits(&conv_re),
        bits(&conv_fresh),
        "reset 後の conv が新品と不一致"
    );
    assert_eq!(
        bits(&ssm_re),
        bits(&ssm_fresh),
        "reset 後の ssm が新品と不一致"
    );
}

/// セッション A の状態が残ったスロットを (abort 相当の) reset で捨ててから
/// 別セッション B を走らせると、新品スロットで B を走らせた結果と bit 一致する。
/// A の部分 prefill 途中で切った場合 (部分系列) も同様。
#[test]
fn abort_then_reset_has_zero_cross_session_bleed() {
    let p = params();
    let w = weights(&p, 0x5049_0700);
    let cw = core(&w);
    let (conv_len, ssm_len) = (p.conv_state_len(), p.ssm_state_len());

    let rows_a = rows(&p, 11, 0x5049_0701);
    let rows_b = rows(&p, 13, 0x5049_0702);

    let mut fresh = KvCache::new(1, 4, 64);
    fresh.attach_gdn_slot(0, conv_len, ssm_len);
    let (y_ref, conv_ref, ssm_ref) = run_rows_into_slot(&p, &cw, &rows_b, &mut fresh, 0);

    for partial in [0usize, 3, 7, 11] {
        let mut c = KvCache::new(1, 4, 64);
        c.attach_gdn_slot(0, conv_len, ssm_len);
        // セッション A (完了または途中まで) を走らせて状態を進める。
        let a = rows_a.slice(&p, 0, partial);
        let _ = run_rows_into_slot(&p, &cw, &a, &mut c, 0);
        // abort / 新セッション: reset でスロットを捨てる。
        c.reset();
        // セッション B。
        let (y, conv, ssm) = run_rows_into_slot(&p, &cw, &rows_b, &mut c, 0);
        assert_eq!(
            bits(&y),
            bits(&y_ref),
            "partial={partial}: B の y に A が漏れた"
        );
        assert_eq!(
            bits(&conv),
            bits(&conv_ref),
            "partial={partial}: conv に A が漏れた"
        );
        assert_eq!(
            bits(&ssm),
            bits(&ssm_ref),
            "partial={partial}: ssm に A が漏れた"
        );
    }
}

// ---- KvCache スロットを使った GDN 実行ヘルパ --------------------------------

/// キャッシュの GDN スロット `layer` を GdnState として借り、`r` を逐次実行して
/// 状態を書き戻す。(y, conv, ssm) を返す。
fn run_rows_into_slot(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    r: &Rows,
    c: &mut KvCache,
    layer: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut st = {
        let (conv, ssm) = c.gdn_state_mut(layer).expect("GDN スロットが無い");
        GdnState {
            conv: conv.to_vec(),
            ssm: ssm.to_vec(),
        }
    };
    let y = run_seq(p, cw, r, &mut st);
    let (conv, ssm) = c.gdn_state_mut(layer).expect("GDN スロットが消えた");
    conv.copy_from_slice(&st.conv);
    ssm.copy_from_slice(&st.ssm);
    (y, st.conv, st.ssm)
}

// ============================================================================
// 5. GDN スロット付きキャッシュの巻き戻し拒否
// ============================================================================

/// GDN 状態は位置スライスできないため、truncate による巻き戻しは
/// `RewindUnsupported` で拒否され、len・状態は無変更。同長 no-op と
/// 現在長より長い要求 (クランプ) は安全。
#[test]
fn gdn_cache_truncate_rewind_is_rejected_without_mutation() {
    let mut c = KvCache::new(1, 4, 32);
    c.attach_gdn_slot(0, 6, 10);
    c.advance(5);
    {
        let (cv, s) = c.gdn_state_mut(0).unwrap();
        cv.copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        s.fill(0.5);
    }
    let before_conv = c.gdn_state_ref(0).unwrap().0.to_vec();
    let before_ssm = c.gdn_state_ref(0).unwrap().1.to_vec();

    assert_eq!(
        c.try_truncate(2),
        Err(TruncateError::RewindUnsupported {
            current: 5,
            requested: 2
        })
    );
    assert_eq!(c.len(), 5, "拒否時に len が変わった");
    assert_eq!(
        c.gdn_state_ref(0).unwrap().0,
        &before_conv[..],
        "拒否時に conv が変わった"
    );
    assert_eq!(
        c.gdn_state_ref(0).unwrap().1,
        &before_ssm[..],
        "拒否時に ssm が変わった"
    );

    // 同長は no-op。
    assert_eq!(c.try_truncate(5), Ok(TruncateOutcome::Applied(5)));
    assert_eq!(c.len(), 5);

    // 現在長より長い要求はクランプ (状態無変更)。
    assert_eq!(c.try_truncate(9), Ok(TruncateOutcome::Clamped(5)));
    assert_eq!(c.len(), 5);
    assert_eq!(c.gdn_state_ref(0).unwrap().0, &before_conv[..]);
}

// ============================================================================
// 6. gdn_snapshot / gdn_restore の分離と所有コピー
// ============================================================================

/// スナップショットは所有コピーで、復元は bit 一致。取得後に元キャッシュを
/// 書き換えてもスナップショット・復元先は影響を受けない (状態リーク無し)。
#[test]
fn gdn_snapshot_restore_is_owned_and_isolated() {
    let mut a = KvCache::new(2, 4, 32);
    a.attach_gdn_slot(0, 6, 10);
    {
        let (cv, s) = a.gdn_state_mut(0).unwrap();
        cv.copy_from_slice(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0]);
        s.fill(0.25);
    }
    let snap = a.gdn_snapshot();

    // 元キャッシュを書き換えてもスナップショットは変わらない。
    {
        let (cv, s) = a.gdn_state_mut(0).unwrap();
        cv.fill(99.0);
        s.fill(-99.0);
    }
    assert_eq!(
        snap[0].as_ref().unwrap().0,
        &[1.0, -2.0, 3.0, -4.0, 5.0, -6.0]
    );
    assert_eq!(snap[0].as_ref().unwrap().1, &[0.25f32; 10][..]);

    // 別キャッシュへ復元すると bit 一致。元の書き換えは漏れない。
    let mut b = KvCache::new(2, 4, 32);
    b.attach_gdn_slot(0, 6, 10);
    b.gdn_restore(&snap);
    let (cv, s) = b.gdn_state_ref(0).unwrap();
    assert_eq!(bits(cv), bits(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0]));
    assert_eq!(bits(s), bits(&[0.25f32; 10]));
    // 復元先は独立 (a の書き換えが b に漏れていない)。
    let mut c = KvCache::new(2, 4, 32);
    c.attach_gdn_slot(0, 6, 10);
    c.gdn_restore(&snap);
    assert_eq!(
        bits(c.gdn_state_ref(0).unwrap().0),
        bits(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0])
    );
    // 2 スロットのエイリアスが無いことも監査で確認。
    kv_slot_audit::audit_no_alias(&[&b, &c]).expect("スロット間で状態が共有された");
}

// ============================================================================
// 7. 非有限 (NaN / Inf) の fail-closed
// ============================================================================

/// 初期 conv/ssm 状態に NaN/Inf を入れても逐次・chunked とも panic せず、
/// 非有限が出力へ伝播する (有限値に握り潰さない)。reset で消える。
#[test]
fn non_finite_initial_state_propagates_without_panic() {
    let p = params();
    let w = weights(&p, 0x5049_0800);
    let cw = core(&w);
    let r = rows(&p, 9, 0x5049_0801);

    for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for field in ["conv", "ssm"] {
            let mut st = nonzero_state(&p, 0x5049_0802);
            match field {
                "conv" => st.conv[0] = bad,
                "ssm" => st.ssm[0] = bad,
                _ => unreachable!(),
            }

            // 逐次: panic せず非有限が伝播。
            let seq = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut s = st.clone();
                run_seq(&p, &cw, &r, &mut s)
            }));
            let y_seq = seq.expect("逐次経路が panic した");
            assert!(
                y_seq.iter().any(|x| !x.is_finite()),
                "state.{field}={bad}: 逐次出力が全て有限 = 非有限が握り潰された"
            );

            // chunked (cl=1 / cl=7 / 系列長より大きい): panic せず非有限が伝播。
            for &cl in &[1usize, 7, r.n + 3] {
                let (nc, cl) = uniform_plan(r.n, cl);
                let ch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut s = st.clone();
                    run_chunked(&p, &cw, &r, &mut s, nc, cl)
                }));
                let y_ch = ch.expect("chunked 経路が panic した");
                assert!(
                    y_ch.iter().any(|x| !x.is_finite()),
                    "state.{field}={bad} cl={cl}: chunked 出力が全て有限"
                );
            }

            // reset で非有限が消え、新品状態と bit 一致。
            let mut s = st.clone();
            s.reset();
            let fresh = GdnState::new(&p);
            assert_eq!(
                bits(&s.conv),
                bits(&fresh.conv),
                "reset が conv の NaN/Inf を消せない"
            );
            assert_eq!(
                bits(&s.ssm),
                bits(&fresh.ssm),
                "reset が ssm の NaN/Inf を消せない"
            );
        }
    }
}

/// 入力行 (qkv / z / alpha) の NaN/Inf でも panic せず非有限が伝播する。
/// alpha=±Inf は softplus/exp が well-defined に畳み込むため有限出力が正しい。
#[test]
fn non_finite_inputs_propagate_without_panic() {
    let p = params();
    let w = weights(&p, 0x5049_0900);
    let cw = core(&w);
    let n = 7usize;

    for field in ["qkv", "z"] {
        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut r = rows(&p, n, 0x5049_0901);
            match field {
                "qkv" => r.qkv[0] = bad,
                "z" => r.z[0] = bad,
                _ => unreachable!(),
            }
            let seq = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut s = GdnState::new(&p);
                run_seq(&p, &cw, &r, &mut s)
            }))
            .expect("逐次経路が panic した");
            assert!(
                seq.iter().any(|x| !x.is_finite()),
                "{field}={bad}: 逐次出力が全て有限 = 握り潰し"
            );
            let (nc, cl) = uniform_plan(n, 4);
            let ch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut s = GdnState::new(&p);
                run_chunked(&p, &cw, &r, &mut s, nc, cl)
            }))
            .expect("chunked 経路が panic した");
            assert!(
                ch.iter().any(|x| !x.is_finite()),
                "{field}={bad}: chunked 出力が全て有限 = 握り潰し"
            );
        }
    }

    // alpha = ±Inf: softplus/exp が畳み込む → 有限 (fail-closed ではない)。
    for &bad in &[f32::INFINITY, f32::NEG_INFINITY] {
        let mut r = rows(&p, n, 0x5049_0902);
        r.alpha[0] = bad;
        let y = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut s = GdnState::new(&p);
            run_seq(&p, &cw, &r, &mut s)
        }))
        .expect("alpha=±Inf で panic した");
        assert_finite(&y, "alpha=±Inf の出力");
    }
}

// ============================================================================
// 8. WY チャンク版スキャンの chunk サイズ不変性
// ============================================================================

/// `wy_head_scan` は chunk 長を 1 / 2 / 7 / 16 / 32 / 系列長 / 系列長より
/// 大きくしても同じ値に収束する (演算順序の違いのみ)。端数 chunk も通す。
#[test]
fn wy_chunk_size_invariance() {
    let (dk, dv) = (8usize, 8usize);
    let n = 37usize;
    let mut seed = 0x5049_0a00u64;
    let rnd = |seed: &mut u64| -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32) / 16_777_216.0 - 0.5
    };
    let k: Vec<f32> = (0..n * dk).map(|_| rnd(&mut seed) * 0.3).collect();
    let q: Vec<f32> = (0..n * dk).map(|_| rnd(&mut seed) * 0.3).collect();
    let v: Vec<f32> = (0..n * dv).map(|_| rnd(&mut seed)).collect();
    let eg: Vec<f32> = (0..n).map(|_| 0.6 + 0.4 * (rnd(&mut seed) + 0.5)).collect();
    let b: Vec<f32> = (0..n).map(|_| 0.5 + 0.5 * rnd(&mut seed)).collect();
    let s0: Vec<f32> = (0..dk * dv).map(|_| rnd(&mut seed) * 0.2).collect();

    // 基準は c=32 (カーネルと同じ)。
    let mut s_base = s0.clone();
    let mut o_base = vec![0f32; n * dv];
    wy_head_scan(dk, dv, 32, &k, &q, &v, &eg, &b, &mut s_base, &mut o_base);

    for &c in &[1usize, 2, 7, 16, 32, n, n + 5] {
        let mut s = s0.clone();
        let mut o = vec![0f32; n * dv];
        wy_head_scan(dk, dv, c, &k, &q, &v, &eg, &b, &mut s, &mut o);
        for (i, (a, b2)) in o_base.iter().zip(o.iter()).enumerate() {
            assert!(
                (a - b2).abs() <= 2e-5 * (1.0 + a.abs()),
                "c={c}: o[{i}] が動いた ({a} vs {b2})"
            );
        }
        for (i, (a, b2)) in s_base.iter().zip(s.iter()).enumerate() {
            assert!(
                (a - b2).abs() <= 2e-5 * (1.0 + a.abs()),
                "c={c}: s[{i}] が動いた ({a} vs {b2})"
            );
        }
    }
}
