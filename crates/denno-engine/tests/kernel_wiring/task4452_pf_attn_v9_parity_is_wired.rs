// ---------------------------------------------------------------------------
// task 4452: prefill attention v9 の数値一致 (v7 との max_abs <= 1e-3)
//
// lab t4432b で v9 の `DENNO_PF_ATTN9_CHECK` が max_abs 4.4e-3..1.6e-2 だった。
// 原因は 2 つで、どちらも「v7 と同じ値」の契約から外れていたこと:
//   1. QK を直接 `mma.m16n8k16` で回していた (v7 は `wmma.m16n16k16`)。f32 の
//      丸めが 1 ULP 違い、p の bf16 丸めの境界をまれに跨ぐ。
//   2. l を**丸める前の f32 の p** で足していた (v7 は p_sm の bf16 を足す)。
//      l が最大 2e-3 相対でずれ、出力がその比だけ動く。
// ここでは (a) ソースが両方を v7 に揃えていること、(b) l の式の差が実際に
// 1e-2 級のずれを生むこと (修正前) と 1e-5 未満に収まること (修正後) を
// CPU のミラーで固定する。
// ---------------------------------------------------------------------------

const ATTN_PF9_SRC: &str = include_str!("../../kernels/kernels_attn_pf9.cu");
const ATTN_PF7_SRC: &str = include_str!("../../kernels/kernels_attn_pf7.cu");

/// f32 を bf16 (round-to-nearest-even) に丸めて f32 に戻す。
/// カーネルの `cvt.rn.bf16.f32` + 上位 16 bit の読み直しと同じ。
fn bf16_rn(x: f32) -> f32 {
    let b = x.to_bits();
    let lsb = (b >> 16) & 1;
    let round = 0x7fff + lsb;
    let r = (b.wrapping_add(round)) & 0xffff_0000;
    f32::from_bits(r)
}

/// xorshift で [0,1) の列を作る (テストの再現性のため固定)。
fn unit_seq(mut s: u64, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push(((s >> 11) as f64 / (1u64 << 53) as f64) as f32);
    }
    out
}

/// QK は v7 と同じ wmma.m16n16k16、PV はレジスタの mma.m16n8k16 のまま。
#[test]
fn task4452_pf_attn_v9_qk_uses_v7_wmma_shape() {
    assert!(
        ATTN_PF9_SRC.contains("#include <mma.h>"),
        "v9 が mma.h を読んでいない"
    );
    // QK のループが wmma で、col_major の B (K^T) を読んでいること。
    assert!(
        ATTN_PF9_SRC.contains("wmma::fragment<wmma::accumulator, 16, 16, 16, float> sp[2];"),
        "QK が m16n16k16 のアキュムレータでない"
    );
    assert!(
        ATTN_PF9_SRC.contains("wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,")
            && ATTN_PF9_SRC.contains("wmma::col_major>"),
        "QK の B が v7 と同じ col_major の wmma でない"
    );
    assert!(
        ATTN_PF9_SRC.contains("wmma::mma_sync(sp[hf], af, bf, sp[hf]);"),
        "QK を wmma::mma_sync で撃っていない"
    );
    // v7 も同じ形であること (片方だけ変わったら気づけるように)。
    assert!(
        ATTN_PF7_SRC.contains("wmma::fragment<wmma::accumulator, 16, 16, 16, float> sp;")
            && ATTN_PF7_SRC.contains("wmma::col_major>"),
        "v7 の QK の形が変わっている (比較の基準が壊れた)"
    );
    // S は依然レジスタで、PV は直接 mma のまま (速度の利得を捨てていない)。
    assert!(
        ATTN_PF9_SRC.contains("float s[2][2][4];"),
        "S がレジスタでない"
    );
    assert!(
        ATTN_PF9_SRC.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
        "PV の直接 mma が消えている"
    );
    assert!(
        !ATTN_PF9_SRC.contains("dno_a9_mma(s[hf]"),
        "QK がまだ直接 mma のまま (v7 と 1 ULP ずれる)"
    );
}

/// l は bf16 に丸めた p の和 (v7 の `l += bf16(p_sm)` と同じ)。
#[test]
fn task4452_pf_attn_v9_l_sums_bf16_rounded_p() {
    // v9 の l の式が丸めヘルパを通していること。
    let i = ATTN_PF9_SRC.find("l0 += (").expect("l0 の和が無い");
    let seg: String = ATTN_PF9_SRC[i..].chars().take(400).collect();
    assert!(
        seg.contains("dno_a9_bf16r(p[0][0])") && seg.contains("dno_a9_bf16r(p[1][1])"),
        "l0 が bf16 丸めの p を足していない: {seg}"
    );
    assert!(
        seg.contains("l1 += (dno_a9_bf16r(p[0][2])"),
        "l1 が bf16 丸めの p を足していない: {seg}"
    );
    // ヘルパは cvt.rn.bf16.f32 で、上位 16 bit を f32 として読み直す。
    let j = ATTN_PF9_SRC
        .find("dno_a9_bf16r(float x)")
        .expect("dno_a9_bf16r が無い");
    let h: String = ATTN_PF9_SRC[j..].chars().take(240).collect();
    assert!(
        h.contains("cvt.rn.bf16.f32") && h.contains("<< 16"),
        "dno_a9_bf16r の丸めが v7 の bf16 と違う: {h}"
    );
    // v7 が bf16 を足していることも確認 (基準)。
    assert!(
        ATTN_PF7_SRC.contains("l += __bfloat162float(p_sm[tid * A7_PD + kk]);"),
        "v7 の l の契約が変わっている"
    );
}

/// l の式の差だけで出力が 1e-2 級に動くこと (修正前) と、修正後は 1e-5 未満で
/// あることを、v9 と同じ「4 要素ずつ 2 段 + quad 合計」の順で確かめる。
#[test]
fn task4452_pf_attn_v9_l_order_and_rounding_mirror() {
    // 1 行 32 キー。v9 は tq ごとにキー {2tq,2tq+1} を持ち、hf/kt の順で足す。
    // quad (tq=0..3) を shfl_xor 1,2 で畳む = ((tq0+tq1)+(tq2+tq3))。
    let mut worst_old = 0.0f32;
    let mut worst_new = 0.0f32;
    for seed in 1..=64u64 {
        let p = unit_seq(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15), 32);
        // v7: キー昇順に bf16(p) を 1 個ずつ足す。
        let mut l_v7 = 0.0f32;
        for &x in &p {
            l_v7 += bf16_rn(x);
        }
        // v9 (修正前): f32 の p を (p0+p1)+(p8+p9) の順で足す。
        let mut tq_old = [0.0f32; 4];
        // v9 (修正後): bf16(p) を同じ順で足す。
        let mut tq_new = [0.0f32; 4];
        for tq in 0..4 {
            let (mut a, mut b) = (0.0f32, 0.0f32);
            for hf in 0..2 {
                let j0 = hf * 16 + tq * 2;
                let j1 = hf * 16 + 8 + tq * 2;
                a += (p[j0] + p[j0 + 1]) + (p[j1] + p[j1 + 1]);
                b += (bf16_rn(p[j0]) + bf16_rn(p[j0 + 1])) + (bf16_rn(p[j1]) + bf16_rn(p[j1 + 1]));
            }
            tq_old[tq] = a;
            tq_new[tq] = b;
        }
        let quad = |v: [f32; 4]| (v[0] + v[1]) + (v[2] + v[3]);
        let l_old = quad(tq_old);
        let l_new = quad(tq_new);
        worst_old = worst_old.max(((l_old - l_v7) / l_v7).abs());
        worst_new = worst_new.max(((l_new - l_v7) / l_v7).abs());
    }
    // 実測 (このミラー、64 通り): 修正前 8.2e-4 / 修正後 0。修正前の 8e-4 は
    // 出力の大きさ (O(10)) を掛けると lab の max_abs 4.4e-3..1.6e-2 と同程度。
    assert!(
        worst_old > 3e-4,
        "修正前の l のずれが小さすぎる (ミラーが効いていない): {worst_old:e}"
    );
    // 修正後は足す順だけの差 (f32 の丸め ~1e-6)。
    assert!(
        worst_new < 1e-5,
        "修正後の l が v7 と合わない: {worst_new:e}"
    );
}
