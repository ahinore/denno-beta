//! task 4519: CPU のみ・決定的な監査 — 文脈長の上限、KV スロット境界、
//! RoPE の周波数/スケーリング境界。
//!
//! 実モデル・GPU は使わない。公開 API だけで以下を回す:
//!
//! - `tensor::rope_row` / `tensor::rope_rows` (dense rotate_half)
//! - `model::qwen4exp_attn::rope_neox_partial` / `rope_mrope_partial`
//! - `model::qwen4exp_attn::AttnCache` (full attention の max_ctx 強制)
//! - `kv_cache::KvCache` (full attention / GDN+full 混在の容量・書き込み境界)
//! - `model::qwen4exp::Qwen4ExpParams::from_meta` (n_ctx / rope メタデータ検証)
//!
//! ## YaRN / linear / NTK スケーリングについて
//!
//! このツリーの推論経路には YaRN / linear / NTK の適用コードが**存在しない**
//! (`rope.scaling.*` を読む箇所は engine にゼロ。`denno-cli` の `info` が
//! `rope_scaling` を表示するだけ)。RoPE のスケーリングに相当する自由度は
//! 「底 `theta`」と「位置 `pos`」の 2 つだけなので、このファイルでは
//! - `theta` を極端値 (1e4 / 1e6 / 1e7 / 0 / 負 / NaN / Inf) に振る
//! - 位置をスケール倍した値 (0.5x / 1x / 4x / 32x、0x = 位置 0) で回す
//! ことで、スケーリングが入った場合に等価な入力面を監査する。YaRN の
//! 非線形な次元別補間は実装が無いため対象外 (捏造しない)。
//!
//! 数値は有限性・ノルム保存・ビット恒等で見る。許容差は量子化ではなく
//! f32 角度丸めのぶんだけ置く。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::gguf::GgufFile;
use denno_engine::kv_cache::{KvCache, KvCacheError, TruncateOutcome};
use denno_engine::model::qwen4exp::Qwen4ExpParams;
use denno_engine::model::qwen4exp_attn::{rope_mrope_partial, rope_neox_partial, AttnCache};
use denno_engine::tensor::{rope_row, rope_rows};

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

/// 決定的な入力 (線形合同法)。プロセス外の状態を持たない。
fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_all_finite(x: &[f32], what: &str) {
    for (i, v) in x.iter().enumerate() {
        assert!(v.is_finite(), "{what}: 要素 {i} が非有限 ({v})");
    }
}

/// 位置監査の集合。`max_ctx` を境に「ちょうど」「1 手前」「1 先」と
/// 表現限界 (u32::MAX / usize::MAX) を並べる。
fn boundary_positions(max_ctx: usize) -> Vec<usize> {
    let mut v = vec![
        0usize,
        max_ctx.saturating_sub(1),
        max_ctx,
        max_ctx.saturating_add(1),
        u32::MAX as usize,
        usize::MAX,
    ];
    v.sort_unstable();
    v.dedup();
    v
}

// ---------------------------------------------------------------------------
// RoPE: 位置の上限境界
// ---------------------------------------------------------------------------

/// dense / partial NeoX の両方が `max_ctx` の前後と表現限界の位置で
/// panic せず、OOB スライスも起こさない。実形状の範囲では有限値を保つ。
#[test]
fn rope_positions_at_context_boundaries_do_not_panic() {
    let (heads, dh) = (4usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(width, 4519_01);
    for &max_ctx in &[1usize, 2, 64, 4096, 65_536, 131_072] {
        for &pos in &boundary_positions(max_ctx) {
            let mut dense = src.clone();
            rope_row(&mut dense, heads, dh, pos, 1.0e7);
            // 表現限界の位置は f32 角度が巨大になるが、実運用の位置
            // (<= 131072) では有限値でなければならない。
            if pos <= 131_072 {
                assert_all_finite(&dense, &format!("dense pos={pos}"));
            }

            let mut neox = src.clone();
            rope_neox_partial(&mut neox, heads, dh, 32, pos, 1.0e7);
            if pos <= 131_072 {
                assert_all_finite(&neox, &format!("neox pos={pos}"));
            }
            // 長さは不変 (回転は in-place の要素数保存)。
            assert_eq!(dense.len(), width);
            assert_eq!(neox.len(), width);
        }
    }
}

/// pos = 0 は dense / partial / M-RoPE のどれもビット恒等。
#[test]
fn rope_position_zero_is_bit_exact_identity() {
    let src = lcg_vec(8 * 64, 4519_02);
    for &theta in &[1.0e4f32, 1.0e6, 1.0e7] {
        let mut a = src.clone();
        rope_row(&mut a, 8, 64, 0, theta);
        assert_eq!(bits(&a), bits(&src), "dense pos=0 theta={theta}");

        let mut b = src.clone();
        rope_neox_partial(&mut b, 8, 64, 32, 0, theta);
        assert_eq!(bits(&b), bits(&src), "neox pos=0 theta={theta}");

        let mut c = src.clone();
        rope_mrope_partial(&mut c, 8, 64, 32, [4, 4, 4, 4], 0, 0, 0, 0, theta);
        assert_eq!(bits(&c), bits(&src), "mrope pos=0 theta={theta}");
    }
}

/// `rope_rows` は行ごとの `rope_row(pos0 + i)` とビット一致し、`pos0` が
/// 上限付近でも加算がオーバーフローしない (飽和位置まで)。
#[test]
fn rope_rows_matches_per_row_near_context_limit() {
    let (rows, heads, dh) = (3usize, 4usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(rows * width, 4519_03);
    for &pos0 in &[0usize, 131_069, 131_070, 131_071] {
        let mut whole = src.clone();
        rope_rows(&mut whole, rows, heads, dh, pos0, 1.0e7);
        let mut per_row = src.clone();
        for i in 0..rows {
            rope_row(
                &mut per_row[i * width..(i + 1) * width],
                heads,
                dh,
                pos0 + i,
                1.0e7,
            );
        }
        assert_eq!(bits(&whole), bits(&per_row), "pos0={pos0}");
    }
}

// ---------------------------------------------------------------------------
// RoPE: theta の極端値
// ---------------------------------------------------------------------------

/// 正の有限 theta (1e4 / 1e6 / 1e7) では有限値かつノルム保存。
#[test]
fn rope_valid_extreme_theta_stays_finite_and_norm_preserving() {
    let (heads, dh, n_rot) = (4usize, 64usize, 32usize);
    let width = heads * dh;
    let src = lcg_vec(width, 4519_04);
    for &theta in &[1.0e4f32, 1.0e6, 1.0e7] {
        for &pos in &[0usize, 1, 4096, 65_535, 65_536, 131_072] {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, theta);
            assert_all_finite(&x, &format!("theta={theta} pos={pos}"));
            // 各 head のノルムは回転で保存される (f64 評価、相対 1e-5)。
            for h in 0..heads {
                let base = h * dh;
                let n0: f64 = src[base..base + dh]
                    .iter()
                    .map(|v| (*v as f64) * (*v as f64))
                    .sum::<f64>()
                    .sqrt();
                let n1: f64 = x[base..base + dh]
                    .iter()
                    .map(|v| (*v as f64) * (*v as f64))
                    .sum::<f64>()
                    .sqrt();
                let rel = (n0 - n1).abs() / n0.max(1e-30);
                assert!(
                    rel <= 1e-5,
                    "theta={theta} pos={pos} head={h}: ノルム保存が崩れた (rel={rel:.3e})"
                );
            }
        }
    }
}

/// 不正な theta (0 / 負 / NaN / -Inf) は回転を掛けず恒等に倒し、NaN を
/// 伝播させない。+Inf は「正」なのでガードを通るが、指数が負の次元は
/// `Inf^(-x) = 0` で無回転になり、指数 0 の次元だけが有限に回る
/// (production では読込時に正の有限値以外を拒否する)。
#[test]
fn rope_invalid_theta_is_identity_and_finite() {
    let src = lcg_vec(4 * 64, 4519_05);
    let bad = [0.0f32, -1.0, f32::NAN, f32::NEG_INFINITY];
    for &theta in &bad {
        let mut a = src.clone();
        rope_row(&mut a, 4, 64, 8192, theta);
        assert_eq!(bits(&a), bits(&src), "dense theta={theta} が恒等でない");
        assert_all_finite(&a, &format!("dense theta={theta}"));

        let mut b = src.clone();
        rope_neox_partial(&mut b, 4, 64, 32, 8192, theta);
        assert_eq!(bits(&b), bits(&src), "neox theta={theta} が恒等でない");
        assert_all_finite(&b, &format!("neox theta={theta}"));

        let mut c = src.clone();
        rope_mrope_partial(&mut c, 4, 64, 32, [8, 8, 8, 8], 8192, 8192, 8192, 0, theta);
        assert_eq!(bits(&c), bits(&src), "mrope theta={theta} が恒等でない");
    }

    // +Inf: NaN を出さず有限に留まる (回転はする)。
    let mut inf = src.clone();
    rope_row(&mut inf, 4, 64, 8192, f32::INFINITY);
    assert_all_finite(&inf, "dense theta=+Inf");
    let mut inf_neox = src.clone();
    rope_neox_partial(&mut inf_neox, 4, 64, 32, 8192, f32::INFINITY);
    assert_all_finite(&inf_neox, "neox theta=+Inf");
}

// ---------------------------------------------------------------------------
// RoPE: linear / YaRN 相当の位置スケール
// ---------------------------------------------------------------------------

/// linear スケーリング (位置を 1/s 倍する) の等価入力。scale in
/// {0.5, 1, 4, 32} で位置を倍し、0 倍は位置 0 の恒等に縮退することを確認。
/// YaRN/NTK はツリーに実装が無い (モジュール冒頭の注記)。
#[test]
fn rope_linear_position_scaling_is_finite_and_monotone_in_position() {
    let (heads, dh, n_rot) = (2usize, 64usize, 32usize);
    let width = heads * dh;
    let src = lcg_vec(width, 4519_06);
    let base_pos = 4096usize;
    for &scale in &[0.5f64, 1.0, 4.0, 32.0] {
        let pos = (base_pos as f64 * scale) as usize;
        let mut x = src.clone();
        rope_neox_partial(&mut x, heads, dh, n_rot, pos, 1.0e7);
        assert_all_finite(&x, &format!("scale={scale} pos={pos}"));
    }
    // scale 0 は位置 0 と等価 = 恒等。
    let mut zero = src.clone();
    rope_neox_partial(&mut zero, heads, dh, n_rot, 0, 1.0e7);
    assert_eq!(bits(&zero), bits(&src), "scale=0 が恒等でない");
    // 位置スケールが効いている (0.5x と 1x は別の回転)。
    let mut half = src.clone();
    rope_neox_partial(&mut half, heads, dh, n_rot, 2048, 1.0e7);
    let mut full = src.clone();
    rope_neox_partial(&mut full, heads, dh, n_rot, 4096, 1.0e7);
    assert_ne!(bits(&half), bits(&full), "位置スケールが回転に効いていない");
}

// ---------------------------------------------------------------------------
// RoPE: partial rotary_dim
// ---------------------------------------------------------------------------

/// partial rotary_dim = 0 / 奇数 / head_dim / head_dim 超 を安全に扱う。
/// - 0: 無回転 (ビット恒等)
/// - 奇数: floor(n_rot/2) 対だけ回し、末尾は不変
/// - head_dim 超: head_dim にクランプされ、head の外を触らない
#[test]
fn rope_partial_rotary_dim_boundaries_are_safe() {
    let (heads, dh) = (3usize, 64usize);
    let src = lcg_vec(heads * dh, 4519_07);
    for &n_rot in &[0usize, 1, 3, 31, 32, 63, 64, 65, 128, usize::MAX] {
        for &pos in &[0usize, 4096, 131_072] {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, 1.0e7);
            assert_all_finite(&x, &format!("n_rot={n_rot} pos={pos}"));
            let eff = n_rot.min(dh);
            let rotated = eff / 2;
            for h in 0..heads {
                let base = h * dh;
                // 回転対の後半 (j + rotated) までが触られ、それ以降は不変。
                for d in (2 * rotated)..dh {
                    assert_eq!(
                        x[base + d].to_bits(),
                        src[base + d].to_bits(),
                        "n_rot={n_rot} pos={pos} head={h} d={d}: 回転範囲外が変わった"
                    );
                }
            }
            if eff == 0 {
                assert_eq!(bits(&x), bits(&src), "n_rot={n_rot}: 無回転のはず");
            }
        }
    }
}

/// M-RoPE も極端な位置 (表現限界) で panic せず、長さを保存する。
#[test]
fn rope_mrope_extreme_positions_are_safe() {
    let (heads, dh) = (2usize, 64usize);
    let src = lcg_vec(heads * dh, 4519_08);
    for &pos in &[0usize, 131_072, u32::MAX as usize, usize::MAX] {
        let mut x = src.clone();
        rope_mrope_partial(
            &mut x,
            heads,
            dh,
            32,
            [8, 8, 8, 8],
            pos,
            pos / 2,
            pos / 3,
            pos,
            1.0e7,
        );
        assert_eq!(x.len(), src.len());
        if pos <= 131_072 {
            assert_all_finite(&x, &format!("mrope pos={pos}"));
        }
    }
}

// ---------------------------------------------------------------------------
// KV cache (full attention): 容量・書き込み境界
// ---------------------------------------------------------------------------

/// `KvCache` の full attention 経路。max_len = 0 / 1 / 2 / 64 / 4096 で
/// - 0 容量は書き込みが `CapacityExceeded` (panic しない `try_*`)
/// - ちょうど max_len まで進めて、1 超えで `CapacityExceeded`
/// - バッファ長は `cap * kv_dim` で、len 行を超える読み書きが起きない
#[test]
fn kv_cache_full_attention_capacity_boundaries() {
    for &max_len in &[0usize, 1, 2, 64, 4096] {
        let mut c = KvCache::new(2, 8, max_len);
        assert_eq!(c.max_len(), max_len);
        assert_eq!(c.len(), 0);
        assert_eq!(c.capacity(), 0);

        // 0 トークンは常に通る。
        assert_eq!(c.try_advance(0), Ok(()));

        if max_len == 0 {
            assert_eq!(
                c.try_kv_bufs(0, 1).err(),
                Some(KvCacheError::CapacityExceeded {
                    need: 1,
                    max_len: 0
                })
            );
            assert_eq!(
                c.try_advance(1),
                Err(KvCacheError::CapacityExceeded {
                    need: 1,
                    max_len: 0
                })
            );
            continue;
        }

        // ちょうど max_len まで進める。
        c.try_advance(max_len).expect("exact max_len は通る");
        assert_eq!(c.len(), max_len);
        // 追加は容量超過で拒否 (状態不変)。
        assert_eq!(
            c.try_advance(1),
            Err(KvCacheError::CapacityExceeded {
                need: max_len + 1,
                max_len
            })
        );
        assert_eq!(c.len(), max_len);
        // 書き込みバッファ要求も超過を拒否する。
        assert_eq!(
            c.try_kv_bufs(0, 1).err(),
            Some(KvCacheError::CapacityExceeded {
                need: max_len + 1,
                max_len
            })
        );

        // 先頭から max_len 行ぶんを実際に書ける (境界の最終行まで)。
        let mut c = KvCache::new(2, 8, max_len);
        for pos in 0..max_len {
            let (k, v) = c.try_kv_bufs(0, 1).expect("境界内の書き込み");
            let off = pos * 8;
            k[off..off + 8].fill(pos as f32);
            v[off..off + 8].fill(-(pos as f32));
            c.try_advance(1).expect("境界内の前進");
        }
        assert_eq!(c.len(), max_len);
        let (k, v) = c.kv_bufs_ref(0);
        assert_eq!(k.len(), c.capacity() * 8);
        assert_eq!(k[0], 0.0);
        assert_eq!(k[(max_len - 1) * 8], (max_len - 1) as f32);
        assert_eq!(v[(max_len - 1) * 8], -((max_len - 1) as f32));
    }
}

/// GDN+full 混在キャッシュ: GDN 層は KV を確保しない (bytes_per_token から
/// 除外)、full 層だけが容量境界に従う。スロットの確保・零化も max_len に
/// 依存せず安全。
#[test]
fn kv_cache_hybrid_gdn_full_capacity_boundaries() {
    for &max_len in &[0usize, 1, 2, 64, 4096] {
        let mut c = KvCache::new(4, 8, max_len);
        c.attach_gdn_slot(0, 3, 5);
        c.attach_gdn_slot(2, 3, 5);
        assert!(c.has_gdn_slot(0));
        assert!(c.has_gdn_slot(2));
        assert!(!c.has_gdn_slot(1));

        // full 層 2 本ぶんだけを数える (GDN 層は KV 非保持)。
        assert_eq!(c.bytes_per_token(), 2 * 8 * 2 * 4);

        // GDN 層の KV バッファは空のまま (呼び出し側契約)。
        if max_len > 0 {
            let (gk, gv) = c.try_kv_bufs(0, 1).expect("容量内");
            assert!(gk.is_empty() && gv.is_empty());
            let (fk, _) = c.try_kv_bufs(1, 1).expect("容量内");
            assert_eq!(fk.len(), 1 * 8);
        }

        if max_len == 0 {
            assert_eq!(
                c.try_advance(1),
                Err(KvCacheError::CapacityExceeded {
                    need: 1,
                    max_len: 0
                })
            );
            continue;
        }

        // ちょうど max_len まで前進 → 次は拒否。
        c.try_advance(max_len).expect("exact max_len");
        assert_eq!(
            c.try_advance(1),
            Err(KvCacheError::CapacityExceeded {
                need: max_len + 1,
                max_len
            })
        );
        // GDN 状態はゼロ初期化のまま。
        let (conv, ssm) = c.gdn_state_ref(0).expect("GDN スロット");
        assert_eq!(conv.len(), 3);
        assert_eq!(ssm.len(), 5);
        assert!(conv.iter().all(|v| *v == 0.0));
        assert!(ssm.iter().all(|v| *v == 0.0));
        // reset 後も境界は不変。
        c.reset();
        assert_eq!(c.len(), 0);
        c.try_advance(max_len).expect("reset 後の exact max_len");
    }
}

/// 複数ターンの蓄積がちょうど上限で止まる (decode が max_ctx に当たる)。
#[test]
fn kv_cache_multi_turn_accumulation_stops_at_max() {
    let max_len = 8usize;
    let mut c = KvCache::new(1, 4, max_len);
    let mut turn = 0;
    loop {
        match c.try_advance(2) {
            Ok(()) => {
                turn += 1;
                assert_eq!(c.len(), 2 * turn);
            }
            Err(e) => {
                assert_eq!(
                    e,
                    KvCacheError::CapacityExceeded {
                        need: c.len() + 2,
                        max_len
                    }
                );
                break;
            }
        }
    }
    assert_eq!(c.len(), max_len);
    assert_eq!(turn, max_len / 2);
}

/// prefix cache の restore は max_len ちょうどまで。超過は panic で止まる
/// (OOB コピーは起きない)。
#[test]
fn kv_cache_restore_at_exact_max_len() {
    let max_len = 4usize;
    let mut c = KvCache::new(1, 4, max_len);
    for pos in 0..max_len {
        let (k, _) = c.try_kv_bufs(0, 1).unwrap();
        k[pos * 4..(pos + 1) * 4].fill(pos as f32);
        c.try_advance(1).unwrap();
    }
    let (k, v) = c.snapshot(max_len);
    c.reset();
    c.restore(&k, &v, max_len);
    assert_eq!(c.len(), max_len);
    assert_eq!(c.kv_bufs_ref(0).0[(max_len - 1) * 4], (max_len - 1) as f32);
    // ちょうど同じ長さへの truncate は no-op。
    assert_eq!(
        c.try_truncate(max_len),
        Ok(TruncateOutcome::Applied(max_len))
    );
    // 現在長を超える目標は安全にクランプ。
    assert_eq!(
        c.try_truncate(max_len + 10),
        Ok(TruncateOutcome::Clamped(max_len))
    );
}

#[test]
#[should_panic(expected = "restore")]
fn kv_cache_restore_beyond_max_len_panics() {
    let mut c = KvCache::new(1, 4, 4);
    for pos in 0..4 {
        let (k, _) = c.try_kv_bufs(0, 1).unwrap();
        k[pos * 4..(pos + 1) * 4].fill(pos as f32);
        c.try_advance(1).unwrap();
    }
    let (k, v) = c.snapshot(4);
    c.restore(&k, &v, 5); // max_len = 4 を超える
}

// ---------------------------------------------------------------------------
// AttnCache (full attention): max_ctx 強制
// ---------------------------------------------------------------------------

fn row_vec(row: usize, seed: f32) -> Vec<f32> {
    (0..row).map(|i| seed + i as f32).collect()
}

/// max_ctx = 0 は構築で拒否。1 / 2 / 64 / 4096 はちょうど max_ctx まで
/// 積めて、次の push / push_many がエラー (OOB なし)。
#[test]
fn attn_cache_enforces_max_ctx_at_exact_boundary() {
    // max_ctx = 0 は不正。
    let e = match AttnCache::new(2, 2, 4, 0) {
        Ok(_) => panic!("max_ctx=0 は Err のはずが通った"),
        Err(e) => e,
    };
    assert!(format!("{e}").contains("max_ctx=0"), "{e}");

    for &max_ctx in &[1usize, 2, 64, 4096] {
        let mut c = AttnCache::new(2, 2, 4, max_ctx).expect("valid max_ctx");
        assert_eq!(c.max_ctx(), max_ctx);
        assert_eq!(c.row(), 8);
        let k = row_vec(8, 1.0);
        let v = row_vec(8, 2.0);
        for pos in 0..max_ctx {
            c.push(0, &k, &v).unwrap_or_else(|e| {
                panic!("max_ctx={max_ctx} pos={pos}: 境界内の push が失敗: {e}")
            });
            assert_eq!(c.len(0).unwrap(), pos + 1);
        }
        // ちょうど max_ctx に到達。
        assert_eq!(c.len(0).unwrap(), max_ctx);
        // K/V の可視長は max_ctx * row で、それを超えない。
        assert_eq!(c.k(0).unwrap().len(), max_ctx * 8);
        assert_eq!(c.v(0).unwrap().len(), max_ctx * 8);
        // 次の 1 位置は拒否 (明示 clear を要求)。
        let e = c.push(0, &k, &v).expect_err("max_ctx+1 は Err");
        assert!(format!("{e}").contains("max_ctx"), "{e}");
        assert_eq!(c.len(0).unwrap(), max_ctx);
    }
}

/// push_many も同じ境界: n = max_ctx は通り、max_ctx + 1 と
/// cur + n > max_ctx は Err。層の外はエラー。
#[test]
fn attn_cache_push_many_boundaries() {
    for &max_ctx in &[1usize, 2, 64, 4096] {
        let row = 8usize;
        let mut c = AttnCache::new(2, 2, 4, max_ctx).unwrap();
        let k = row_vec(row * max_ctx, 0.5);
        let v = row_vec(row * max_ctx, 1.5);
        c.push_many(0, &k, &v, max_ctx).expect("n = max_ctx は通る");
        assert_eq!(c.len(0).unwrap(), max_ctx);
        let e = c.push_many(0, &k, &v, 1).expect_err("max_ctx+1 は Err");
        assert!(format!("{e}").contains("max_ctx"), "{e}");
        assert_eq!(c.len(0).unwrap(), max_ctx);

        // 空から n = max_ctx + 1 も Err (先に容量を超える)。
        let mut c = AttnCache::new(1, 2, 4, max_ctx).unwrap();
        let big = row_vec(row * (max_ctx + 1), 0.0);
        let e = c
            .push_many(0, &big, &big, max_ctx + 1)
            .expect_err("max_ctx+1 は Err");
        assert!(format!("{e}").contains("max_ctx"), "{e}");
        assert_eq!(c.len(0).unwrap(), 0);

        // 層の範囲外はエラー。
        let mut c = AttnCache::new(1, 2, 4, max_ctx).unwrap();
        assert!(c.push(1, &row_vec(row, 0.0), &row_vec(row, 0.0)).is_err());
    }
}

/// truncate_layer は境界内で往復し、max_ctx を超える戻し先は Err。
#[test]
fn attn_cache_truncate_layer_bounds() {
    let max_ctx = 64usize;
    let mut c = AttnCache::new(1, 2, 4, max_ctx).unwrap();
    let k = row_vec(8, 0.0);
    for _ in 0..max_ctx {
        c.push(0, &k, &k).unwrap();
    }
    c.truncate_layer(0, max_ctx).expect("同じ長さは no-op");
    c.truncate_layer(0, 0).expect("0 へ巻き戻し");
    assert_eq!(c.len(0).unwrap(), 0);
    let e = c.truncate_layer(0, 1).expect_err("現在長を超える");
    assert!(format!("{e}").contains("超える"), "{e}");
    // 巻き戻し後は先頭から再び積める。
    c.push(0, &k, &k).expect("再 push");
    assert_eq!(c.len(0).unwrap(), 1);
}

// ---------------------------------------------------------------------------
// n_ctx / rope メタデータの上限検証 (合成 GGUF)
// ---------------------------------------------------------------------------

const GT_U32: u32 = 4;
const GT_F32: u32 = 6;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const ALIGN: usize = 32;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("denno_crs4519_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

enum Kv {
    U32(u32),
    F32(f32),
    Str(&'static str),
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

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

fn write_gguf(path: &Path, kvs: &[(String, Kv)]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut out, k);
        v.write(&mut out);
    }
    out.resize(align_up(out.len(), ALIGN), 0);
    std::fs::write(path, out).expect("テスト GGUF の書き出し");
}

fn base_kvs() -> Vec<(String, Kv)> {
    let mut kvs: Vec<(String, Kv)> = vec![
        ("general.architecture".into(), Kv::Str("qwen4exp")),
        ("qwen4exp.block_count".into(), Kv::U32(2)),
        ("qwen4exp.context_length".into(), Kv::U32(1024)),
        ("qwen4exp.embedding_length".into(), Kv::U32(16)),
        ("qwen4exp.attention.head_count".into(), Kv::U32(2)),
        ("qwen4exp.attention.head_count_kv".into(), Kv::U32(1)),
        ("qwen4exp.attention.key_length".into(), Kv::U32(4)),
        ("qwen4exp.attention.value_length".into(), Kv::U32(4)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            Kv::F32(1e-6),
        ),
        ("qwen4exp.rope.dimension_count".into(), Kv::U32(4)),
        (
            "qwen4exp.rope.dimension_sections".into(),
            Kv::ArrU32(vec![1, 1, 1, 1]),
        ),
        ("qwen4exp.rope.freq_base".into(), Kv::F32(1e7)),
        ("qwen4exp.expert_count".into(), Kv::U32(4)),
        ("qwen4exp.expert_used_count".into(), Kv::U32(2)),
        ("qwen4exp.expert_feed_forward_length".into(), Kv::U32(16)),
        (
            "qwen4exp.expert_shared_feed_forward_length".into(),
            Kv::U32(16),
        ),
        ("qwen4exp.ssm.conv_kernel".into(), Kv::U32(4)),
        ("qwen4exp.ssm.state_size".into(), Kv::U32(4)),
        ("qwen4exp.ssm.group_count".into(), Kv::U32(2)),
        ("qwen4exp.ssm.time_step_rank".into(), Kv::U32(2)),
        ("qwen4exp.ssm.inner_size".into(), Kv::U32(8)),
        ("qwen4exp.full_attention_interval".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.count".into(), Kv::U32(2)),
        ("qwen4exp.hyper_connection.low_rank".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.head_count".into(), Kv::U32(2)),
        ("qwen4exp.attention.indexer.key_length".into(), Kv::U32(4)),
        ("qwen4exp.attention.indexer.top_k".into(), Kv::U32(8)),
        (
            "qwen4exp.attention.compress_ratios".into(),
            Kv::ArrU32(vec![0, 2]),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            Kv::ArrStr(vec![String::new(); 8]),
        ),
    ];
    kvs.sort_by(|a, b| a.0.cmp(&b.0));
    kvs
}

fn set_kv(kvs: &mut [(String, Kv)], key: &str, v: Kv) {
    let full = format!("qwen4exp.{key}");
    let pos = kvs
        .iter()
        .position(|(k, _)| *k == full)
        .unwrap_or_else(|| panic!("テスト用 KV が無い: {full}"));
    kvs[pos].1 = v;
}

fn open(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> GgufFile {
    let p = dir.path().join(name);
    write_gguf(&p, kvs);
    GgufFile::open(&p).expect("open 合成 GGUF")
}

fn err_text(e: denno_engine::model::qwen4exp::Qwen4ExpError) -> String {
    e.0.join("\n")
}

fn expect_err(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> String {
    let f = open(dir, name, kvs);
    match Qwen4ExpParams::from_meta(&f) {
        Ok(_) => panic!("{name}: エラーになるはずが通った"),
        Err(e) => err_text(e),
    }
}

fn expect_ok(dir: &TempDir, name: &str, kvs: &[(String, Kv)]) -> Qwen4ExpParams {
    let f = open(dir, name, kvs);
    Qwen4ExpParams::from_meta(&f).unwrap_or_else(|e| panic!("{name}: {}", err_text(e)))
}

/// `n_ctx` は 0 と上限 (1<<24) 超を拒否し、上限ちょうどは受理する。
#[test]
fn n_ctx_upper_boundary_is_enforced() {
    const MAX_CONTEXT: u32 = 1 << 24;

    let dir = TempDir::new("ctx_zero");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "context_length", Kv::U32(0));
    let m = expect_err(&dir, "ctx_zero.gguf", &kvs);
    assert!(m.contains("qwen4exp.context_length"), "{m}");

    let dir = TempDir::new("ctx_max");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "context_length", Kv::U32(MAX_CONTEXT));
    let p = expect_ok(&dir, "ctx_max.gguf", &kvs);
    assert_eq!(p.n_ctx, MAX_CONTEXT as usize);

    let dir = TempDir::new("ctx_max_plus1");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "context_length", Kv::U32(MAX_CONTEXT + 1));
    let m = expect_err(&dir, "ctx_max_plus1.gguf", &kvs);
    assert!(m.contains("qwen4exp.context_length"), "{m}");
    assert!(m.contains("上限"), "{m}");

    let dir = TempDir::new("ctx_u32max");
    let mut kvs = base_kvs();
    set_kv(&mut kvs, "context_length", Kv::U32(u32::MAX));
    let m = expect_err(&dir, "ctx_u32max.gguf", &kvs);
    assert!(m.contains("qwen4exp.context_length"), "{m}");
}

/// `rope.dimension_count` は 1..=head_dim の偶数のみ受理。0 / 奇数 /
/// head_dim 超は拒否する。
#[test]
fn rope_dimension_count_metadata_boundaries() {
    for &bad in &[0u32, 3, 5] {
        let dir = TempDir::new("rot_bad");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, "rope.dimension_count", Kv::U32(bad));
        let m = expect_err(&dir, "rot_bad.gguf", &kvs);
        assert!(
            m.contains("qwen4exp.rope.dimension_count"),
            "n_rot={bad}: {m}"
        );
    }
    for &good in &[2u32, 4] {
        let dir = TempDir::new("rot_good");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, "rope.dimension_count", Kv::U32(good));
        let p = expect_ok(&dir, "rot_good.gguf", &kvs);
        assert_eq!(p.n_rot, good as usize);
    }
}

/// `rope.freq_base` は正の有限値のみ受理。0 / 負 / NaN / Inf は拒否。
#[test]
fn rope_freq_base_metadata_boundaries() {
    for &bad in &[0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let dir = TempDir::new("freq_bad");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, "rope.freq_base", Kv::F32(bad));
        let m = expect_err(&dir, "freq_bad.gguf", &kvs);
        assert!(
            m.contains("qwen4exp.rope.freq_base"),
            "freq_base={bad}: {m}"
        );
    }
    for &good in &[1.0e4f32, 1.0e6, 1.0e7] {
        let dir = TempDir::new("freq_good");
        let mut kvs = base_kvs();
        set_kv(&mut kvs, "rope.freq_base", Kv::F32(good));
        let p = expect_ok(&dir, "freq_good.gguf", &kvs);
        assert_eq!(p.rope_freq_base, good);
    }
}
