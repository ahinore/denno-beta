//! P2207: GDN/SSM 再帰状態 (conv バッファ + SSM 行列) の
//! 「途中位置でのスナップショット / 復元 / ゼロ化」を直列に監査する CPU 専用テスト
//! (合成小次元・外部モデルなし)。
//!
//! 固定する契約:
//! - 系列の途中で `GdnState` を clone して退避し、そこから継続した出力は
//!   中断なしで最後まで流した出力と f32 ビット一致する (Silu / Sigmoid 両ゲート)。
//! - 別インスタンスへ `copy_from_slice` で復元した状態からの継続も同じくビット一致。
//! - `KvCache` の GDN スロット (`gdn_snapshot` / `gdn_restore`) と、
//!   `kv_snapshot::save` / `load` のファイル往復を挟んだ途中復元でも継続がビット一致。
//! - 復元を省くと出力が変わる (= テストが状態復元を実際に見ている)。
//! - `GdnState::reset` は NaN / ±Inf / -0.0 を含む残渣も含めて全要素を +0.0 に戻し、
//!   `GdnState::new` とビット同一・次のトークン出力もビット同一。
//! - `KvCache::reset` は全 GDN スロットを +0.0 に戻し、len を 0 にし、epoch を進める。
//!   リセットを挟んだ別ターンは「新品の状態で始めた同ターン」とビット一致する
//!   (= ターン間の状態漏れが無い)。リセットを省くと漏れる。
//! - `kv_snapshot::encode` は GDN スロットを持つキャッシュを
//!   `n_tokens != cache.len()` で保存することを拒否する (再帰状態は位置に紐づく)。
//! - `gdn_restore` はスロットがあるのに状態が無い組み合わせを黙って据え置かず panic する。

use denno_engine::gdn::{forward_token_core_gate, GateKind, GdnCore, GdnParams, GdnState};
use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{encode, load, save, SnapshotError};

// ---- 決定的な合成データ ------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

fn params(nk: usize, nv: usize, dk: usize, dv: usize, dc: usize, n_embd: usize) -> GdnParams {
    GdnParams {
        n_embd,
        n_k_heads: nk,
        n_v_heads: nv,
        head_k_dim: dk,
        head_v_dim: dv,
        d_conv: dc,
        eps: 1e-6,
    }
}

/// 1 層ぶんの重み (小さい f32 テンソル群)。
struct Layer {
    p: GdnParams,
    conv1d: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    ssm_norm: Vec<f32>,
}

impl Layer {
    fn new(p: GdnParams, seed: u32) -> Self {
        let mut s = seed;
        let conv1d = vec_lcg(p.conv_dim() * p.d_conv, &mut s);
        let ssm_a = (0..p.n_v_heads).map(|h| -0.6 - 0.13 * h as f32).collect();
        let ssm_dt = (0..p.n_v_heads).map(|h| 0.03 * h as f32).collect();
        let ssm_norm = (0..p.head_v_dim).map(|i| 0.8 + 0.05 * i as f32).collect();
        Layer {
            p,
            conv1d,
            ssm_a,
            ssm_dt,
            ssm_norm,
        }
    }

    fn core(&self) -> GdnCore<'_> {
        GdnCore {
            conv1d: &self.conv1d,
            ssm_a: &self.ssm_a,
            ssm_dt: &self.ssm_dt,
            ssm_norm: &self.ssm_norm,
        }
    }
}

/// 投影済み入力 (層 × トークンで決まる)。
struct Proj {
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta_raw: Vec<f32>,
    alpha: Vec<f32>,
}

fn proj(li: usize, tok: usize, l: &Layer) -> Proj {
    let p = &l.p;
    let mut s = 0x9e37_79b9u32
        .wrapping_mul(li as u32 + 1)
        .wrapping_add((tok as u32).wrapping_mul(2_654_435_761))
        .wrapping_add(0x1234_5678);
    Proj {
        qkv: vec_lcg(p.conv_dim(), &mut s),
        z: vec_lcg(p.value_dim(), &mut s),
        beta_raw: vec_lcg(p.n_v_heads, &mut s),
        alpha: vec_lcg(p.n_v_heads, &mut s),
    }
}

/// 3 層 (head 数・dk/dv・d_conv を変えてタイル repeat 規約も通す)。
fn layers() -> Vec<Layer> {
    vec![
        Layer::new(params(2, 2, 4, 4, 3, 8), 0x1111_2222),
        Layer::new(params(1, 3, 3, 5, 4, 8), 0x3333_4444),
        Layer::new(params(2, 4, 2, 3, 2, 6), 0x5555_6666),
    ]
}

fn fresh_states(ls: &[Layer]) -> Vec<GdnState> {
    ls.iter().map(|l| GdnState::new(&l.p)).collect()
}

/// 非零初期状態 (conv プロローグと状態持ち越しを通す)。
fn seeded_states(ls: &[Layer]) -> Vec<GdnState> {
    ls.iter()
        .enumerate()
        .map(|(i, l)| {
            let mut s = 0xdead_0000u32.wrapping_add(i as u32 * 977);
            GdnState {
                conv: vec_lcg(l.p.conv_state_len(), &mut s)
                    .into_iter()
                    .map(|v| 0.25 * v)
                    .collect(),
                ssm: vec_lcg(l.p.ssm_state_len(), &mut s)
                    .into_iter()
                    .map(|v| 0.2 * v)
                    .collect(),
            }
        })
        .collect()
}

/// トークン列 `toks` を流し、各トークンの最終層出力 (擬似 logits) を返す。
fn run(ls: &[Layer], states: &mut [GdnState], toks: &[usize], gate: GateKind) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(toks.len());
    for &t in toks {
        let mut y = Vec::new();
        for (li, l) in ls.iter().enumerate() {
            let pr = proj(li, t, l);
            y = forward_token_core_gate(
                &l.p,
                &l.core(),
                &pr.qkv,
                &pr.z,
                &pr.beta_raw,
                &pr.alpha,
                &mut states[li],
                gate,
            );
        }
        out.push(y);
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn outs_bits(o: &[Vec<f32>]) -> Vec<Vec<u32>> {
    o.iter().map(|v| bits(v)).collect()
}

/// 出力ベクトル列を貪欲にトークン化する (logits の argmax 相当)。
fn argmax_tokens(o: &[Vec<f32>]) -> Vec<usize> {
    o.iter()
        .map(|v| {
            let mut best = 0usize;
            for (i, x) in v.iter().enumerate().skip(1) {
                if *x > v[best] {
                    best = i;
                }
            }
            best
        })
        .collect()
}

fn state_bits(st: &GdnState) -> (Vec<u32>, Vec<u32>) {
    (bits(&st.conv), bits(&st.ssm))
}

fn states_bits(ss: &[GdnState]) -> Vec<(Vec<u32>, Vec<u32>)> {
    ss.iter().map(state_bits).collect()
}

/// 状態を KvCache の GDN スロットへ書き、`advance` で系列長も合わせる。
fn fill_slots(cache: &mut KvCache, states: &[GdnState], len: usize) {
    for (i, st) in states.iter().enumerate() {
        let (cv, ssm) = cache.gdn_state_mut(i).expect("GDN スロットが無い");
        assert_eq!(cv.len(), st.conv.len());
        assert_eq!(ssm.len(), st.ssm.len());
        cv.copy_from_slice(&st.conv);
        ssm.copy_from_slice(&st.ssm);
    }
    cache.advance(len);
}

/// スロットを GdnState へ読み戻す。
fn read_slots(cache: &KvCache, states: &mut [GdnState]) {
    let snap = cache.gdn_snapshot();
    assert_eq!(snap.len(), states.len());
    for (i, st) in states.iter_mut().enumerate() {
        let (cv, ssm) = snap[i].as_ref().expect("GDN スロットが無い");
        assert_eq!(cv.len(), st.conv.len());
        assert_eq!(ssm.len(), st.ssm.len());
        st.conv.copy_from_slice(cv);
        st.ssm.copy_from_slice(ssm);
    }
}

fn gdn_cache(ls: &[Layer], max_len: usize) -> KvCache {
    let mut c = KvCache::new(ls.len(), 4, max_len);
    for (i, l) in ls.iter().enumerate() {
        c.attach_gdn_slot(i, l.p.conv_state_len(), l.p.ssm_state_len());
    }
    c
}

const TOKS: [usize; 10] = [3, 11, 7, 0, 19, 5, 23, 2, 13, 29];
const SPLIT: usize = 4;

// ---- 1. 途中 clone からの継続がビット一致 ------------------------------------

#[test]
fn mid_sequence_clone_restore_is_bit_identical() {
    for gate in [GateKind::Silu, GateKind::Sigmoid] {
        let ls = layers();
        let mut ref_states = fresh_states(&ls);
        let full = run(&ls, &mut ref_states, &TOKS, gate);
        assert_eq!(full.len(), TOKS.len());

        // 中断なしの前半と、途中 clone からの後半
        let mut a = fresh_states(&ls);
        let head = run(&ls, &mut a, &TOKS[..SPLIT], gate);
        let saved = a.clone();
        let tail_a = run(&ls, &mut a, &TOKS[SPLIT..], gate);
        assert_eq!(outs_bits(&head), outs_bits(&full[..SPLIT]));
        assert_eq!(
            outs_bits(&tail_a),
            outs_bits(&full[SPLIT..]),
            "clone 復元後の継続が中断なしと不一致 ({gate:?})"
        );

        // 別インスタンスへ copy_from_slice で復元 (gdn_restore と同じ写し方)
        let mut b = fresh_states(&ls);
        let _ = run(&ls, &mut b, &TOKS[..SPLIT], gate);
        for (dst, src) in b.iter_mut().zip(saved.iter()) {
            dst.conv.copy_from_slice(&src.conv);
            dst.ssm.copy_from_slice(&src.ssm);
        }
        assert_eq!(states_bits(&b), states_bits(&saved));
        let tail_b = run(&ls, &mut b, &TOKS[SPLIT..], gate);
        assert_eq!(
            outs_bits(&tail_b),
            outs_bits(&full[SPLIT..]),
            "コピー復元後の継続が中断なしと不一致 ({gate:?})"
        );
        assert_eq!(argmax_tokens(&tail_b), argmax_tokens(&full[SPLIT..]));
        assert_eq!(
            states_bits(&b),
            states_bits(&ref_states),
            "最終状態が不一致"
        );

        // tooth: 状態を復元しないと継続が変わる
        let mut c = fresh_states(&ls);
        let _ = run(&ls, &mut c, &TOKS[..SPLIT], gate);
        for st in c.iter_mut() {
            st.reset();
        }
        let tail_c = run(&ls, &mut c, &TOKS[SPLIT..], gate);
        assert_ne!(
            outs_bits(&tail_c),
            outs_bits(&full[SPLIT..]),
            "状態を捨てても一致した (テストが状態を見ていない, {gate:?})"
        );
    }
}

// ---- 2. KvCache スロット経由の途中スナップショット / 復元 ---------------------

#[test]
fn mid_sequence_kv_cache_slot_snapshot_restore_is_bit_identical() {
    let ls = layers();
    let mut ref_states = fresh_states(&ls);
    let full = run(&ls, &mut ref_states, &TOKS, GateKind::Silu);

    let mut src_states = fresh_states(&ls);
    let head = run(&ls, &mut src_states, &TOKS[..SPLIT], GateKind::Silu);
    assert_eq!(outs_bits(&head), outs_bits(&full[..SPLIT]));

    let mut c1 = gdn_cache(&ls, 32);
    fill_slots(&mut c1, &src_states, SPLIT);
    let snap = c1.gdn_snapshot();

    let mut c2 = gdn_cache(&ls, 32);
    c2.gdn_restore(&snap);
    assert_eq!(c2.len(), 0);
    assert_eq!(
        gdn_slot_bits(&c1),
        gdn_slot_bits(&c2),
        "スロット復元がビット一致しない"
    );

    let mut dst_states = fresh_states(&ls);
    read_slots(&c2, &mut dst_states);
    assert_eq!(states_bits(&dst_states), states_bits(&src_states));

    let tail = run(&ls, &mut dst_states, &TOKS[SPLIT..], GateKind::Silu);
    assert_eq!(
        outs_bits(&tail),
        outs_bits(&full[SPLIT..]),
        "KvCache スロット復元後の継続が不一致"
    );
    assert_eq!(states_bits(&dst_states), states_bits(&ref_states));
}

fn gdn_slot_bits(c: &KvCache) -> Vec<Option<(Vec<u32>, Vec<u32>)>> {
    c.gdn_snapshot()
        .iter()
        .map(|o| o.as_ref().map(|(a, b)| (bits(a), bits(b))))
        .collect()
}

// ---- 3. kv_snapshot のファイル往復を挟んだ途中復元 --------------------------

#[test]
fn mid_sequence_kv_snapshot_file_roundtrip_continues_bit_identically() {
    let ls = layers();
    let mut ref_states = fresh_states(&ls);
    let full = run(&ls, &mut ref_states, &TOKS, GateKind::Sigmoid);

    let mut src_states = fresh_states(&ls);
    let _ = run(&ls, &mut src_states, &TOKS[..SPLIT], GateKind::Sigmoid);

    let dir = std::env::temp_dir().join(format!(
        "denno_gdn2207_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    ));
    let fp = 0x2207_0000_1234_5678u64;
    let prompt: Vec<u32> = TOKS[..SPLIT].iter().map(|&t| t as u32 + 1000).collect();

    let mut src = gdn_cache(&ls, 32);
    fill_slots(&mut src, &src_states, SPLIT);
    let path = save(&src, SPLIT, &dir, fp, &prompt, 0).expect("保存に失敗");
    assert!(path.exists());

    let mut dst = gdn_cache(&ls, 32);
    load(&mut dst, &path, fp, &prompt).expect("読み込みに失敗");
    assert_eq!(dst.len(), SPLIT);
    assert_eq!(
        gdn_slot_bits(&src),
        gdn_slot_bits(&dst),
        "ファイル往復で GDN 状態が変化"
    );

    let mut dst_states = fresh_states(&ls);
    read_slots(&dst, &mut dst_states);
    let tail = run(&ls, &mut dst_states, &TOKS[SPLIT..], GateKind::Sigmoid);
    assert_eq!(
        outs_bits(&tail),
        outs_bits(&full[SPLIT..]),
        "ファイル往復を挟んだ継続が中断なしと不一致"
    );
    assert_eq!(states_bits(&dst_states), states_bits(&ref_states));

    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 4. encode は位置に紐づく GDN 状態の途中保存を拒否 ----------------------

#[test]
fn encode_rejects_gdn_snapshot_before_cache_tail() {
    let ls = layers();
    let mut c = gdn_cache(&ls, 32);
    fill_slots(&mut c, &seeded_states(&ls), 5);
    assert_eq!(c.len(), 5);

    // 末尾より手前 = KV は [0..4] だが GDN 状態は 5 時点 → 静かに壊れるので拒否
    let e = encode(&c, 4, 7, &[1, 2, 3, 4]).unwrap_err();
    assert!(
        matches!(e, SnapshotError::ShapeMismatch(_)),
        "GDN キャッシュの途中保存が拒否されない: {e}"
    );
    // 末尾と一致すれば通る
    assert!(encode(&c, 5, 7, &[1, 2, 3, 4, 5]).is_ok());

    // GDN スロットの無い (純 KV) キャッシュは prefix 保存を従来どおり許可
    let mut plain = KvCache::new(2, 4, 32);
    let _ = plain.kv_bufs(0, 5);
    plain.advance(5);
    assert!(
        encode(&plain, 4, 7, &[1, 2, 3, 4]).is_ok(),
        "純 KV キャッシュの prefix 保存まで拒否してしまった"
    );
}

// ---- 5. gdn_restore はスロットと状態の欠落を黙って通さない ------------------

#[test]
fn gdn_restore_rejects_state_missing_for_existing_slot() {
    let ls = layers();
    let mut c = gdn_cache(&ls, 32);
    let none_states: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; ls.len()];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        c.gdn_restore(&none_states);
    }));
    assert!(r.is_err(), "スロットがあるのに None 状態を黙って受理した");

    // スロットの無い純 KV キャッシュなら None は正常 (panic しない)
    let mut plain = KvCache::new(ls.len(), 4, 32);
    plain.gdn_restore(&none_states);
}

// ---- 6. reset は残渣 (NaN / ±Inf / -0.0) も含めて完全にゼロ化する ----------

#[test]
fn reset_zeroes_all_residual_state_completely() {
    let ls = layers();
    for gate in [GateKind::Silu, GateKind::Sigmoid] {
        let mut st = seeded_states(&ls);
        let _ = run(&ls, &mut st, &TOKS, gate);
        // 残渣を直接注入する (有限値・非有限値・負のゼロ)
        for s in st.iter_mut() {
            let (nc, ns) = (s.conv.len(), s.ssm.len());
            s.conv[0] = f32::NAN;
            s.conv[nc - 1] = -0.0;
            s.ssm[0] = f32::INFINITY;
            s.ssm[ns - 1] = f32::NEG_INFINITY;
        }
        for s in st.iter_mut() {
            s.reset();
        }
        for (l, s) in ls.iter().zip(st.iter()) {
            assert!(
                s.conv.iter().chain(s.ssm.iter()).all(|x| x.to_bits() == 0),
                "reset 後に非ゼロ/負のゼロが残った ({gate:?})"
            );
            assert_eq!(*s, GdnState::new(&l.p), "reset 後が新規状態と一致しない");
        }

        // リセット後の次トークン出力は新品の状態とビット一致する
        let mut fresh = fresh_states(&ls);
        let mut y_reset = Vec::new();
        let mut y_fresh = Vec::new();
        for (li, l) in ls.iter().enumerate() {
            let pr = proj(li, 77, l);
            y_reset = forward_token_core_gate(
                &l.p,
                &l.core(),
                &pr.qkv,
                &pr.z,
                &pr.beta_raw,
                &pr.alpha,
                &mut st[li],
                gate,
            );
            y_fresh = forward_token_core_gate(
                &l.p,
                &l.core(),
                &pr.qkv,
                &pr.z,
                &pr.beta_raw,
                &pr.alpha,
                &mut fresh[li],
                gate,
            );
        }
        assert_eq!(
            bits(&y_reset),
            bits(&y_fresh),
            "reset 後の出力が新品と不一致"
        );
    }
}

// ---- 7. ターン間隔離: reset を挟めば状態が漏れない -------------------------

#[test]
fn kv_cache_reset_isolates_turns_completely() {
    let ls = layers();
    let turn_a: [usize; 6] = [1, 4, 9, 16, 25, 36];
    let turn_b: [usize; 5] = [2, 6, 12, 20, 30];

    // 参照: 新品状態で turn B
    let mut ref_states = fresh_states(&ls);
    let b_ref = run(&ls, &mut ref_states, &turn_b, GateKind::Sigmoid);

    // turn A → スロットへ書き出し → cache.reset → turn B
    let mut states = fresh_states(&ls);
    let _ = run(&ls, &mut states, &turn_a, GateKind::Sigmoid);
    let mut c = gdn_cache(&ls, 64);
    fill_slots(&mut c, &states, turn_a.len());
    let epoch_before = c.epoch();
    c.reset();
    assert_eq!(c.len(), 0);
    assert!(c.epoch() > epoch_before, "reset が epoch を進めていない");
    assert!(
        gdn_slot_bits(&c).iter().all(|o| o
            .as_ref()
            .is_some_and(|(a, b)| { a.iter().all(|x| *x == 0) && b.iter().all(|x| *x == 0) })),
        "reset 後に GDN スロットがゼロでない"
    );
    read_slots(&c, &mut states);
    assert!(
        states
            .iter()
            .all(|s| s.conv.iter().chain(s.ssm.iter()).all(|x| x.to_bits() == 0)),
        "reset 後の状態が完全なゼロでない"
    );
    let b_after = run(&ls, &mut states, &turn_b, GateKind::Sigmoid);
    assert_eq!(
        outs_bits(&b_after),
        outs_bits(&b_ref),
        "reset を挟んだ別ターンが新品状態と不一致 (状態漏れ)"
    );
    assert_eq!(states_bits(&states), states_bits(&ref_states));

    // tooth: reset を省くと前ターンの状態が漏れて出力が変わる
    let mut leak = fresh_states(&ls);
    let _ = run(&ls, &mut leak, &turn_a, GateKind::Sigmoid);
    let b_leak = run(&ls, &mut leak, &turn_b, GateKind::Sigmoid);
    assert_ne!(
        outs_bits(&b_leak),
        outs_bits(&b_ref),
        "reset を省いても一致した (テストが漏れを見ていない)"
    );
}

// ---- 8. clone は値のコピーで、元と独立している -----------------------------

#[test]
fn state_clone_is_bit_identical_and_independent() {
    let ls = layers();
    let mut st = seeded_states(&ls);
    let _ = run(&ls, &mut st, &TOKS, GateKind::Silu);
    let cloned = st.clone();
    assert_eq!(states_bits(&cloned), states_bits(&st));

    let mut c2 = cloned.clone();
    c2[0].conv[0] = 1234.5;
    assert_ne!(
        c2[0].conv[0].to_bits(),
        st[0].conv[0].to_bits(),
        "clone が共有されている"
    );
    assert_eq!(
        states_bits(&cloned),
        states_bits(&st),
        "clone 側の変更が元へ波及した"
    );
}
