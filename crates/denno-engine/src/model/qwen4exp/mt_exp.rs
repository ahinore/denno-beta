// task 2670: 多トークン検証 (`forward_verify_m`) の MoE 段で、同じ expert を
// c 本 (2..=4) の活性が共有するときに重みブロックを 1 回だけ読む経路。
//
// ここに置くのは **ゲート / 束ね方 (純関数) / 台帳 / CPU ミラー** だけ。
// GPU の起動は `crate::cuda::exp_mt`。
//
// # 束ね方
//
// 層 `il` について、トークン `t = 0..m` のルータが選んだ `(t, expert)` を
// 集め、`expert` の昇順に束ねる。同じ束の中の行 (トークン) はトークン昇順。
// 1 トークンぶんの足し込みは「index 昇順の逐次」なので、束ねた結果から
// トークンごとに expert 昇順で足し直せば、逐次の `moe_ffn_quant` と同じ
// 丸め順になる。
//
// # 数値の契約
//
// `.cu` (`kernels_exp_mt.cu`) の 1 行ぶんの演算列は v2 の単行カーネル
// (`dno_exp_gemv_<ty>`) と同一。重みブロックの前置き (d / スケール / 表引き) は
// 行に依らないので c 本で共有しても値は変わらない。
//
// task 3025: 演算列は **検証列のベースラインである pf カーネル**
// (`kernels_exp_iq_pf.cu`、1 本のアキュムレータ + j 昇順) に合わせた。v2 の
// 4 本 + fold4 では md5 が合わなかった (P2670)。下の `mirror_gemv` はその
// 演算列を Rust で 1 対 1 に写したもので、`mirror_gemv(ty, row, xs)` の
// 各列が `mirror_gemv(ty, row, &[x])` とビット一致することをテストで固定する。

use crate::kquant::GgmlType;

/// 1 回の起動で同時に食える列 (トークン) 数の上限 (`.cu` の `MT_MAX_M`)。
pub const MT_MAX_M: usize = 4;

/// `DENNO_CUDA_DEC_MT_EXP` の値の解釈 (純関数)。明示的な真値だけ on。
///
/// task 3025: int-auto には多トークン検証の別ゲートが無い (入口は
/// 常に有効な入口 `forward_verify_m`) ので、値の解釈はここに持つ。
pub fn dec_mt_exp_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

#[cfg(test)]
pub(crate) static DEC_MT_EXP_FORCE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
pub fn set_dec_mt_exp_for_test(v: Option<bool>) {
    DEC_MT_EXP_FORCE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `DENNO_CUDA_DEC_MT_EXP` (**既定 off**)。
///
/// 毎回 env を読む (検証 1 回につき 1 回)。
pub fn dec_mt_exp_enabled() -> bool {
    #[cfg(test)]
    {
        match DEC_MT_EXP_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    dec_mt_exp_from_value(std::env::var("DENNO_CUDA_DEC_MT_EXP").ok().as_deref())
}

/// 多トークン MoE 経路を使うか (純関数)。
///
/// ゲート on / `m` が 2..=4 の 2 つが揃ったときだけ。
///
/// task 3025: int-auto には多トークン検証の別ゲートが無い (入口は常に
/// `forward_verify_m`) ので、`dec_mt` の条件は落とした。
pub fn dec_mt_exp_use(gate: bool, m: usize) -> bool {
    gate && (2..=MT_MAX_M).contains(&m)
}

/// 1 つの expert を共有する行 (トークン) の束。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtGroup {
    pub expert: usize,
    /// この expert を選んだトークン (昇順)。
    pub rows: Vec<usize>,
}

/// `(token, expert)` の並びを expert 昇順の束へ。束の中はトークン昇順。
///
/// 入力はトークン昇順であることを前提にしない (同じ expert が何度出てもよい)。
/// 出力の `expert` は昇順なので、呼び出し側はそのまま index 昇順の足し込みに使える。
pub fn group_entries(entries: &[(usize, usize)]) -> Vec<MtGroup> {
    let mut sorted: Vec<(usize, usize)> = entries.to_vec();
    // expert 昇順、同じ expert 内はトークン昇順。
    sorted.sort_unstable_by_key(|&(t, e)| (e, t));
    let mut out: Vec<MtGroup> = Vec::new();
    for (t, e) in sorted {
        match out.last_mut() {
            Some(g) if g.expert == e => {
                if g.rows.last() != Some(&t) {
                    g.rows.push(t);
                }
            }
            _ => out.push(MtGroup {
                expert: e,
                rows: vec![t],
            }),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 台帳 (`[dec-mt-exp]`)
// ---------------------------------------------------------------------------

use std::sync::atomic::{AtomicU64, Ordering};

static MT_LAYERS: AtomicU64 = AtomicU64::new(0);
static MT_UNIQUE: AtomicU64 = AtomicU64::new(0);
static MT_ROWS: AtomicU64 = AtomicU64::new(0);
static MT_DEDUP_ROWS: AtomicU64 = AtomicU64::new(0);
static MT_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);
static MT_LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// `[dec-mt-exp]` を出すか (`DENNO_MTP_STATS=1` のときだけ)。
fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DENNO_MTP_STATS").is_some())
}

/// 1 層ぶんを積む。
///
/// `total_rows` = その層で実際に回した (トークン, expert) の数、
/// `saved_bytes` = 重みを読み直さずに済んだバイト数
/// (`Σ (c-1) * 3 行列の 1 expert あたりのバイト数`)。
pub fn note_layer(unique_experts: usize, total_rows: usize, saved_bytes: usize) {
    if !stats_on() {
        return;
    }
    MT_LAYERS.fetch_add(1, Ordering::Relaxed);
    MT_UNIQUE.fetch_add(unique_experts as u64, Ordering::Relaxed);
    MT_ROWS.fetch_add(total_rows as u64, Ordering::Relaxed);
    MT_DEDUP_ROWS.fetch_add(total_rows.saturating_sub(unique_experts) as u64, Ordering::Relaxed);
    MT_SAVED_BYTES.fetch_add(saved_bytes as u64, Ordering::Relaxed);
}

/// 多列カーネルを撃った回数 (発火の証拠。テスト用)。
pub fn note_launch() {
    MT_LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

/// 多列カーネルを撃った回数。
pub fn launches() -> u64 {
    MT_LAUNCHES.load(Ordering::Relaxed)
}

/// 積算を 0 に戻す (テスト用)。
pub fn reset() {
    for a in [
        &MT_LAYERS,
        &MT_UNIQUE,
        &MT_ROWS,
        &MT_DEDUP_ROWS,
        &MT_SAVED_BYTES,
        &MT_LAUNCHES,
    ] {
        a.store(0, Ordering::Relaxed);
    }
}

/// `[dec-mt-exp]` の書式 (純関数。テストで固定する)。
///
/// `launches` は多列カーネルを撃った回数。`layers` だけだと「1 層で 1 回」を
/// 前提にした数になるので、発火の証拠はこちらで読む (0 なら従来経路に落ちている)。
fn format_line(
    layers: u64,
    unique: u64,
    rows: u64,
    dedup: u64,
    saved: u64,
    launches: u64,
) -> String {
    let pct = if rows == 0 {
        0.0
    } else {
        100.0 * dedup as f64 / rows as f64
    };
    format!(
        "[dec-mt-exp] layers={layers} unique_experts={unique} total_rows={rows} \
         dedup_rows={dedup} dedup_pct={pct:.1} weight_saved_MB={:.2} launches={launches}",
        saved as f64 / (1024.0 * 1024.0)
    )
}

/// `[dec-mt-exp]` の 1 行 (積んでいなければ空)。呼ぶと積算は 0 に戻る。
pub fn line() -> Option<String> {
    if !stats_on() {
        return None;
    }
    let layers = MT_LAYERS.swap(0, Ordering::Relaxed);
    if layers == 0 {
        return None;
    }
    let unique = MT_UNIQUE.swap(0, Ordering::Relaxed);
    let rows = MT_ROWS.swap(0, Ordering::Relaxed);
    let dedup = MT_DEDUP_ROWS.swap(0, Ordering::Relaxed);
    let saved = MT_SAVED_BYTES.swap(0, Ordering::Relaxed);
    let launches = MT_LAUNCHES.swap(0, Ordering::Relaxed);
    Some(format_line(layers, unique, rows, dedup, saved, launches))
}

// ---------------------------------------------------------------------------
// CPU ミラー (kernels_exp_mt.cu の演算列を 1 対 1 に写す)
// ---------------------------------------------------------------------------

/// f16 (2 バイト LE) -> f32。`.cu` の `mt_f16` と同じビット列を作る。
fn f16_at(b: &[u8]) -> f32 {
    let h = (b[0] as u32) | ((b[1] as u32) << 8);
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let man = h & 0x3ff;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    (b[off] as u32)
        | ((b[off + 1] as u32) << 8)
        | ((b[off + 2] as u32) << 16)
        | ((b[off + 3] as u32) << 24)
}

fn sgn(mask: u32, j: usize) -> f32 {
    if mask & (1 << j) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// warp の 16,8,4,2,1 の木 (lane 0 の値だけを使うので範囲外は無視できる)。
fn warp_reduce(mut v: [f32; 32]) -> f32 {
    for off in [16usize, 8, 4, 2, 1] {
        let prev = v;
        for i in 0..32 - off {
            v[i] = prev[i] + prev[i + off];
        }
    }
    v[0]
}

/// 1 行 (重みの 1 行) × c 本の x の内積を、カーネルと同じ演算列で作る。
///
/// `row` は 1 行ぶんの生バイト (`row_bytes`)、`xs[r]` は長さ `n_in` の入力。
/// 戻り値は `xs.len()` 個 (`.cu` の `obase[(outoff+r)*n_out + row]` と同じ値)。
/// `n_in` は型のブロックで割り切れること (満たさなければ空を返す)。
pub fn mirror_gemv(ty: GgmlType, row: &[u8], xs: &[&[f32]], n_in: usize) -> Vec<f32> {
    let c = xs.len();
    if c == 0 || c > MT_MAX_M {
        return Vec::new();
    }
    let bs = ty.blck_size();
    if bs == 0 || n_in % bs != 0 || row.len() < n_in / bs * ty.type_size() {
        return Vec::new();
    }
    if xs.iter().any(|x| x.len() < n_in) {
        return Vec::new();
    }
    // レーンごとの結果を作り、最後に木で畳む。
    let mut per_lane = [[0.0f32; 32]; MT_MAX_M];
    for lane in 0..32usize {
        // pf カーネルと同じ 1 本のアキュムレータ (j 昇順に逐次)。
        let mut acc = [0.0f32; MT_MAX_M];
        match ty {
            GgmlType::IQ2S => {
                let ib32 = lane >> 2;
                let l4 = lane & 3;
                let nb = n_in / 256;
                let grid = crate::kquant::iq2s_grid();
                for b in 0..nb {
                    let blk = &row[b * 82..b * 82 + 82];
                    let d = f16_at(blk);
                    let qh = blk[66 + ib32] as u32;
                    let idx = (blk[2 + lane] as u32) | ((qh << (8 - 2 * l4)) & 0x300);
                    let sc = blk[74 + ib32] as u32;
                    let nib = if l4 & 2 != 0 { sc >> 4 } else { sc & 0x0f };
                    let db = d * (0.5 + nib as f32) * 0.25;
                    let gr = grid[idx as usize];
                    let sg = blk[34 + lane] as u32;
                    for r in 0..c {
                        let xv = &xs[r][b * 256 + lane * 8..b * 256 + lane * 8 + 8];
                        for j in 0..8 {
                            let gv = ((gr >> (8 * j)) & 0xff) as f32;
                            let p = (db * gv) * sgn(sg, j);
                            acc[r] += p * xv[j];
                        }
                    }
                }
            }
            GgmlType::IQ3Xxs => {
                let ib32 = lane >> 2;
                let l4 = lane & 3;
                let nb = n_in / 256;
                let grid = crate::kquant::iq3xxs_grid();
                let ks = crate::kquant::ksigns_iq2xs();
                for b in 0..nb {
                    let blk = &row[b * 98..b * 98 + 98];
                    let d = f16_at(blk);
                    let aux = u32_at(blk, 66 + ib32 * 4);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    let sg = ks[((aux >> (7 * l4)) & 127) as usize] as u32;
                    let g1 = grid[blk[2 + ib32 * 8 + 2 * l4] as usize];
                    let g2 = grid[blk[2 + ib32 * 8 + 2 * l4 + 1] as usize];
                    for r in 0..c {
                        let xv = &xs[r][b * 256 + lane * 8..b * 256 + lane * 8 + 8];
                        for j in 0..4 {
                            let gv = ((g1 >> (8 * j)) & 0xff) as f32;
                            let p = (db * gv) * sgn(sg, j);
                            if j & 1 == 0 {
                                acc[r] += p * xv[j];
                            } else {
                                acc[r] += p * xv[j];
                            }
                        }
                        for j in 0..4 {
                            let gv = ((g2 >> (8 * j)) & 0xff) as f32;
                            let p = (db * gv) * sgn(sg, j + 4);
                            if j & 1 == 0 {
                                acc[r] += p * xv[4 + j];
                            } else {
                                acc[r] += p * xv[4 + j];
                            }
                        }
                    }
                }
            }
            GgmlType::IQ4Xs => {
                let g = lane >> 2;
                let h4 = lane & 3;
                let half = h4 >> 1;
                let nb = n_in / 256;
                let kv = crate::kquant::kvalues_iq4nl();
                for b in 0..nb {
                    let blk = &row[b * 136..b * 136 + 136];
                    let d = f16_at(blk);
                    let sh = (blk[2] as u32) | ((blk[3] as u32) << 8);
                    let sl = blk[4 + (g >> 1)] as u32;
                    let ls = ((sl >> (4 * (g & 1))) & 0x0f) | (((sh >> (2 * g)) & 3) << 4);
                    let dl = d * (ls as f32 - 32.0);
                    let jbase = (h4 & 1) * 8;
                    let q0 = u32_at(blk, 8 + g * 16 + jbase);
                    let q1 = u32_at(blk, 8 + g * 16 + jbase + 4);
                    for r in 0..c {
                        let xv = &xs[r][b * 256 + lane * 8..b * 256 + lane * 8 + 8];
                        for j in 0..8 {
                            let word = if j < 4 { q0 } else { q1 };
                            let byte = (word >> ((j & 3) * 8)) & 0xff;
                            let q = if half != 0 { byte >> 4 } else { byte & 0x0f };
                            let p = dl * (kv[q as usize] as f32);
                            acc[r] += p * xv[j];
                        }
                    }
                }
            }
            GgmlType::IQ4Nl => {
                // pf と同じ: 1 レーン = 1 ブロック (32 要素)、b = lane, lane+32, ...
                let nb = n_in / 32;
                let kv = crate::kquant::kvalues_iq4nl();
                let mut b = lane;
                while b < nb {
                    let blk = &row[b * 18..b * 18 + 18];
                    let d = f16_at(blk);
                    let mut w = [0.0f32; 32];
                    for j in 0..16 {
                        let lo = (blk[2 + j] as u32) & 0x0f;
                        let hi = (blk[2 + j] as u32) >> 4;
                        w[j] = d * (kv[lo as usize] as f32);
                        w[16 + j] = d * (kv[hi as usize] as f32);
                    }
                    for r in 0..c {
                        let xv = &xs[r][b * 32..b * 32 + 32];
                        for j in 0..32 {
                            acc[r] += w[j] * xv[j];
                        }
                    }
                    b += 32;
                }
            }
            _ => return Vec::new(),
        }
        for r in 0..c {
            per_lane[r][lane] = acc[r];
        }
    }
    (0..c).map(|r| warp_reduce(per_lane[r])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_truth_table() {
        // 明示的な真値だけ on。
        for v in ["1", "on", "true", "yes", "TRUE", " 1 "] {
            assert!(dec_mt_exp_from_value(Some(v)), "{v}");
        }
        for v in ["0", "off", "false", "", "no", "2"] {
            assert!(!dec_mt_exp_from_value(Some(v)), "{v}");
        }
        assert!(!dec_mt_exp_from_value(None));
    }

    #[test]
    fn use_requires_gate_and_m_range() {
        assert!(dec_mt_exp_use(true, 2));
        assert!(dec_mt_exp_use(true, 4));
        assert!(!dec_mt_exp_use(true, 1));
        assert!(!dec_mt_exp_use(true, 5));
        assert!(!dec_mt_exp_use(false, 3));
    }

    #[test]
    fn force_override_works() {
        set_dec_mt_exp_for_test(Some(true));
        assert!(dec_mt_exp_enabled());
        set_dec_mt_exp_for_test(Some(false));
        assert!(!dec_mt_exp_enabled());
        set_dec_mt_exp_for_test(None);
    }

    #[test]
    fn group_entries_ascending_and_token_order() {
        // 2 トークンが同じ expert を選ぶ (c = 2)。
        let g = group_entries(&[(0, 7), (0, 3), (1, 7)]);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].expert, 3);
        assert_eq!(g[0].rows, vec![0]);
        assert_eq!(g[1].expert, 7);
        assert_eq!(g[1].rows, vec![0, 1]);

        // c = 3 / c = 4。
        let g = group_entries(&[(0, 5), (1, 5), (2, 5)]);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].rows, vec![0, 1, 2]);
        let g = group_entries(&[(0, 9), (1, 9), (2, 9), (3, 9)]);
        assert_eq!(g[0].rows, vec![0, 1, 2, 3]);

        // 入力の並びが崩れていても expert 昇順 / トークン昇順に直す。
        let g = group_entries(&[(2, 4), (0, 9), (1, 4), (0, 4)]);
        assert_eq!(g[0].expert, 4);
        assert_eq!(g[0].rows, vec![0, 1, 2]);
        assert_eq!(g[1].expert, 9);
        assert_eq!(g[1].rows, vec![0]);

        // 重複 (同じ (t, e) が 2 回) は 1 行に畳む。
        let g = group_entries(&[(1, 2), (1, 2)]);
        assert_eq!(g[0].rows, vec![1]);
    }

    // ---- CPU ミラー: 多列の各列 == 単列 ----

    fn f16_bits(v: f32) -> [u8; 2] {
        // テスト用: 0.0078125 (= 2^-7) ちょうど。仮数 0。
        assert_eq!(v, 0.0078125);
        [0x00, 0x20]
    }

    fn fill_row(ty: GgmlType, n_in: usize, seed: u64) -> Vec<u8> {
        let rb = n_in / ty.blck_size() * ty.type_size();
        let mut row = vec![0u8; rb];
        let mut s = seed | 1;
        for b in row.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        // d フィールドだけは有限値に固定する (NaN / inf を避ける)。
        let bs = ty.blck_size();
        let tb = ty.type_size();
        for blk in 0..n_in / bs {
            row[blk * tb] = f16_bits(0.0078125)[0];
            row[blk * tb + 1] = f16_bits(0.0078125)[1];
        }
        row
    }

    fn xs_for(c: usize, n_in: usize) -> Vec<Vec<f32>> {
        (0..c)
            .map(|r| {
                (0..n_in)
                    .map(|i| {
                        let v = ((i as u64 * 2654435761 + r as u64 * 40503) % 2000) as f32;
                        v / 1000.0 - 1.0
                    })
                    .collect()
            })
            .collect()
    }

    fn check_ty(ty: GgmlType, n_in: usize) {
        let row = fill_row(ty, n_in, 0x1234_5678);
        for c in 1..=MT_MAX_M {
            let xs = xs_for(c, n_in);
            let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
            let mt = mirror_gemv(ty, &row, &refs, n_in);
            assert_eq!(mt.len(), c, "{ty:?} c={c}");
            for r in 0..c {
                let one = mirror_gemv(ty, &row, &[xs[r].as_slice()], n_in);
                assert_eq!(
                    mt[r].to_bits(),
                    one[0].to_bits(),
                    "{ty:?} n_in={n_in} c={c} r={r}: {} != {}",
                    mt[r],
                    one[0]
                );
            }
        }
    }

    #[test]
    fn mirror_mt_matches_single_iq2s() {
        check_ty(GgmlType::IQ2S, 512);
        check_ty(GgmlType::IQ2S, 2560);
    }

    #[test]
    fn mirror_mt_matches_single_iq3xxs() {
        check_ty(GgmlType::IQ3Xxs, 512);
        check_ty(GgmlType::IQ3Xxs, 2560);
    }

    #[test]
    fn mirror_mt_matches_single_iq4xs() {
        check_ty(GgmlType::IQ4Xs, 512);
        check_ty(GgmlType::IQ4Xs, 2560);
    }

    #[test]
    fn mirror_mt_matches_single_iq4nl() {
        // IQ4_NL は 32 要素ブロック (k = 480 は 15 ブロック = 32 レーンで割り切れない)。
        check_ty(GgmlType::IQ4Nl, 480);
        check_ty(GgmlType::IQ4Nl, 2560);
    }

    #[test]
    fn mirror_rejects_unsupported() {
        let row = vec![0u8; 64];
        let x = vec![0.0f32; 256];
        assert!(mirror_gemv(GgmlType::Q8_0, &row, &[x.as_slice()], 256).is_empty());
    }

    #[test]
    fn stats_line_and_reset() {
        // DENNO_MTP_STATS が無い環境では line() は空 (積まない)。
        reset();
        note_layer(10, 20, 1000);
        if std::env::var_os("DENNO_MTP_STATS").is_none() {
            assert!(line().is_none());
        }
        reset();
        assert_eq!(launches(), 0);
    }

    #[test]
    fn ledger_line_reports_launches() {
        // 発火の証拠: 撃った回数が台帳の行に出ること (旧版は swap して捨てていた)。
        let s = format_line(4, 54, 90, 36, 73 * 1024 * 1024, 7);
        assert_eq!(
            s,
            "[dec-mt-exp] layers=4 unique_experts=54 total_rows=90 dedup_rows=36 \
             dedup_pct=40.0 weight_saved_MB=73.00 launches=7"
        );
        // 撃っていない (従来経路に落ちた) ときは 0。
        assert!(format_line(1, 1, 1, 0, 0, 0).ends_with(" launches=0"));
        // rows=0 でも割り算で落ちない。
        assert!(format_line(1, 0, 0, 0, 0, 0).contains("dedup_pct=0.0"));
    }
}
