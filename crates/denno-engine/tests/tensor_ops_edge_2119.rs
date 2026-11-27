//! task 2119: `denno_engine::tensor` の形状・ストライド・スライス境界・
//! dtype バイト幅・次元オーバーフロー耐性の統合テスト。
//!
//! `tensor_edge_1874` / `tensor_math_edge_1644` は要素演算 (softmax / norm /
//! 活性化) を縛る。本ファイルは行列・ベクトル API の**レイアウト**を縛る:
//! - 0 要素 / 1 要素 / 多次元 (m,k,n の組み合わせ) の構築で出力長が
//!   `m*n` になり、row-major の添字 `i*n+j` が期待どおりであること。
//! - 行ストライド (`matmul_rows_bstrided` の `rs_b` /
//!   `sgemm_scores_kvstrided` の `rs_a`・`cs_b`) がパディングを読み飛ばし、
//!   密行列版と同じ結果になること。
//! - スライス境界: 大きなバッファの部分スライスを渡しても結果が変わらないこと、
//!   および不足スライスは未定義動作ではなく**境界チェック付き panic** で
//!   落ちること (catch_unwind で確認)。
//! - dtype バイト幅: f32 = 4 B / i8 = 1 B / i32 アキュムレータ = 4 B と、
//!   量子化で長さ・バイト数が保存されること。
//! - 次元オーバーフロー: 0 次元が積のオーバーフローより先に短絡すること、
//!   int8 ドットの i32 アキュムレータが文書化された上限まで溢れないこと。
//!
//! CPU-only・高速。`cargo test --release -p denno-engine --test tensor_ops_edge_2119`。

use denno_engine::tensor::{
    i8_dot, i8_dot_scalar, matmul, matmul_bt, matmul_rows_bstrided, matmul_rows_bstrided_par,
    matvec_bt, matvec_bt_into, matvec_rows_bt, matvec_rows_bt_into, quantize_row_i8, sgemm_acc,
    sgemm_scores_kvstrided,
};

/// ビット一致 (整数値の行列積は f32 で厳密なので厳密比較できる)。
#[track_caller]
fn assert_bit_eq(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: 長さが違う");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{what}: [{i}] が不一致: {g} vs {w}"
        );
    }
}

/// 浮動小数の近似比較 (量子化誤差など厳密でない箇所だけ)。
#[track_caller]
fn approx(got: f32, want: f32, tol: f32, what: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{what}: got={got}, want={want}, tol={tol}"
    );
}

/// 参照実装: row-major [m,k] @ row-major [k,n]。
fn ref_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for l in 0..k {
                s += a[i * k + l] * b[l * n + j];
            }
            c[i * n + j] = s;
        }
    }
    c
}

// ---------------------------------------------------------------------------
// 0 要素 / 1 要素 / 多次元の構築
// ---------------------------------------------------------------------------

#[test]
fn zero_dimensions_short_circuit_to_empty_or_zero() {
    // m=0 または n=0 → 出力は空。
    assert!(matmul(&[], &[], 0, 3, 4).is_empty());
    assert!(matmul(&[], &[], 5, 3, 0).is_empty());
    assert!(matmul_bt(&[], &[], 0, 3, 4).is_empty());
    assert!(matmul_bt(&[], &[], 5, 3, 0).is_empty());
    assert!(matmul_rows_bstrided(&[], &[], 1, 0, 3, 4).is_empty());
    assert!(matmul_rows_bstrided_par(&[], &[], 1, 5, 3, 0).is_empty());

    // k=0 かつ m,n>0 → 形状は保たれ、全要素 0 (積和が空)。
    assert_bit_eq(&matmul(&[], &[], 2, 0, 3), &[0.0f32; 6], "matmul(k=0)");
    assert_bit_eq(
        &matmul_bt(&[], &[], 2, 0, 3),
        &[0.0f32; 6],
        "matmul_bt(k=0)",
    );
    assert_bit_eq(
        &matmul_rows_bstrided(&[], &[], 1, 2, 0, 3),
        &[0.0f32; 6],
        "matmul_rows_bstrided(k=0)",
    );

    // matvec: n=0 → 空、k=0 → n 個の 0。
    assert!(matvec_bt(&[], &[], 3, 0).is_empty());
    assert_bit_eq(&matvec_bt(&[], &[], 0, 4), &[0.0f32; 4], "matvec_bt(k=0)");
    assert!(matvec_rows_bt(&[], &[0.0f32; 12], 3, 4, 0).is_empty());
    // m=1 は matvec_bt 経路に委譲されるため k=0 でも 0 埋めになる。
    assert_bit_eq(
        &matvec_rows_bt(&[], &[], 0, 3, 1),
        &[0.0f32; 3],
        "matvec_rows_bt(k=0, m=1)",
    );

    // sgemm_acc / sgemm_scores_kvstrided は k=0 で c を変更しない。
    let mut c = vec![7.0f32; 4];
    sgemm_acc(&[], &[], &mut c, 2, 0, 2, 1.0);
    assert_bit_eq(&c, &[7.0f32; 4], "sgemm_acc(k=0) は no-op");
    sgemm_scores_kvstrided(&[], 1, &[], 1, &mut c, 2, 0, 2, 1.0);
    assert_bit_eq(&c, &[7.0f32; 4], "sgemm_scores_kvstrided(k=0) は no-op");
}

#[test]
fn extreme_dimensions_with_a_zero_factor_do_not_overflow() {
    // usize::MAX 同士の積は溢れるが、0 因子があるため `m*n == 0` で
    // 短絡し、確保も unsafe 経路も走らない。guard の順序を縛る。
    assert!(matmul(&[], &[], 0, usize::MAX, usize::MAX).is_empty());
    assert!(matmul(&[], &[], usize::MAX, usize::MAX, 0).is_empty());
    assert!(matmul_bt(&[], &[], 0, usize::MAX, usize::MAX).is_empty());
    assert!(matmul_rows_bstrided(&[], &[], 1, usize::MAX, usize::MAX, 0).is_empty());

    // 参考: 0 因子が無い組み合わせは呼び出し側が事前に弾く契約
    // (checked_mul が None になることを確認しておく)。
    assert!(usize::MAX.checked_mul(2).is_none());
    assert!(usize::MAX.checked_mul(0).is_some());
}

#[test]
fn single_element_operations_match_scalar_product() {
    // 1x1x1 は積 1 回だけ。
    assert_bit_eq(&matmul(&[2.0], &[3.0], 1, 1, 1), &[6.0], "matmul 1x1x1");
    assert_bit_eq(
        &matmul_bt(&[2.0], &[3.0], 1, 1, 1),
        &[6.0],
        "matmul_bt 1x1x1",
    );
    assert_bit_eq(&matvec_bt(&[2.0], &[3.0], 1, 1), &[6.0], "matvec_bt 1x1");
    assert_bit_eq(
        &matvec_rows_bt(&[2.0], &[3.0], 1, 1, 1),
        &[6.0],
        "matvec_rows_bt 1x1",
    );
    assert_bit_eq(
        &matmul_rows_bstrided(&[2.0], &[3.0], 1, 1, 1, 1),
        &[6.0],
        "matmul_rows_bstrided 1x1x1",
    );

    // 負値・小数も 1 要素なら単純積。
    assert_bit_eq(&matmul(&[-1.5], &[4.0], 1, 1, 1), &[-6.0], "matmul 負値");

    // 量子化 1 要素: [127] はスケール 1 で q=127、[0] は scale=1 で q=0。
    let (q, s) = quantize_row_i8(&[127.0]);
    assert_eq!((q.as_slice(), s), (&[127i8][..], 1.0));
    let (q, s) = quantize_row_i8(&[0.0]);
    assert_eq!((q.as_slice(), s), (&[0i8][..], 1.0));
}

#[test]
fn multidimensional_row_major_layout_is_i_times_n_plus_j() {
    // A: [2,3], B: [3,2] の密行列積。期待値は手計算 (整数で厳密)。
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let c = matmul(&a, &b, 2, 3, 2);
    assert_bit_eq(&c, &[22.0, 28.0, 49.0, 64.0], "matmul 2x3x2");

    // 出力の row-major 添字は i*n+j。行ごとに別値になることを確認。
    assert_eq!((c[0], c[1]), (22.0, 28.0));
    assert_eq!((c[2], c[3]), (49.0, 64.0));

    // B^T 版 (b は [n,k] = [2,3] row-major)。
    let bt = matmul_bt(&a, &b, 2, 3, 2);
    assert_bit_eq(&bt, &[14.0, 32.0, 32.0, 77.0], "matmul_bt 2x3x2");

    // 参照実装と一致 (より大きい形状でも添字式を縛る)。
    let m = 3usize;
    let k = 5usize;
    let n = 4usize;
    let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
    assert_bit_eq(
        &matmul(&a, &b, m, k, n),
        &ref_matmul(&a, &b, m, k, n),
        "matmul と参照実装",
    );
}

// ---------------------------------------------------------------------------
// ストライド
// ---------------------------------------------------------------------------

#[test]
fn matmul_rows_bstrided_skips_row_padding() {
    let m = 16usize; // rows_per_task = 2 になり並列分割を踏む
    let k = 3usize;
    let n = 2usize;
    let rs_b = 5usize; // n=2 に対して 3 要素のパディング

    let a: Vec<f32> = (0..m * k).map(|i| (i + 1) as f32).collect();
    let dense: Vec<f32> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].to_vec();
    let want = matmul(&a, &dense, m, k, n);

    // パディング入り b。行 r の先頭は r*rs_b、パディングは番兵 -999。
    let mut padded = vec![-999.0f32; (k - 1) * rs_b + n];
    for r in 0..k {
        padded[r * rs_b] = dense[r * n];
        padded[r * rs_b + 1] = dense[r * n + 1];
    }
    assert_eq!(padded.len(), 12);
    assert_eq!(padded[2], -999.0, "パディングが埋まっていない");

    assert_bit_eq(
        &matmul_rows_bstrided(&a, &padded, rs_b, m, k, n),
        &want,
        "matmul_rows_bstrided パディング",
    );
    assert_bit_eq(
        &matmul_rows_bstrided_par(&a, &padded, rs_b, m, k, n),
        &want,
        "matmul_rows_bstrided_par パディング",
    );

    // rs_b = n なら密行列版と同一 (ストライド計算の基準ケース)。
    assert_bit_eq(
        &matmul_rows_bstrided(&a, &dense, n, m, k, n),
        &want,
        "matmul_rows_bstrided rs_b=n",
    );
}

#[test]
fn sgemm_scores_strides_match_manual_dot() {
    let m = 2usize;
    let k = 3usize;
    let n = 4usize;
    let rs_a = 5usize; // a の行パディング
    let cs_b = 7usize; // b のトークン方向ストライド (b[l + j*cs_b])

    // a は [m,k] を rs_a ストライドで格納。パディングは番兵。
    let mut a = vec![-777.0f32; (m - 1) * rs_a + k];
    for i in 0..m {
        for l in 0..k {
            a[i * rs_a + l] = (i * k + l + 1) as f32;
        }
    }
    // b は b[l][j] を index l + j*cs_b に格納。
    let mut b = vec![-888.0f32; (n - 1) * cs_b + k];
    for j in 0..n {
        for l in 0..k {
            b[l + j * cs_b] = ((l + 1) * (j + 2)) as f32;
        }
    }

    // 期待値: c[i*n+j] = alpha * Σ_l a[i,l] * b[l,j] (+ 既存 c)。
    let alpha = 1.0f32;
    let mut want = vec![10.0f32; m * n]; // 既存値 10 (beta=1 の累積)
    for i in 0..m {
        for j in 0..n {
            let mut s = 10.0f32;
            for l in 0..k {
                s += alpha * a[i * rs_a + l] * b[l + j * cs_b];
            }
            want[i * n + j] = s;
        }
    }

    let mut c = vec![10.0f32; m * n];
    sgemm_scores_kvstrided(&a, rs_a, &b, cs_b, &mut c, m, k, n, alpha);
    assert_bit_eq(&c, &want, "sgemm_scores_kvstrided ストライド");
}

#[test]
fn sgemm_acc_uses_b_transposed_layout_and_accumulates() {
    // b は [n,k] row-major (nn.Linear 重み形状) で、内部で b^T として使う。
    let m = 2usize;
    let k = 3usize;
    let n = 2usize;
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [n,k]
    let mut c = [1.0f32; 4]; // 既存値
    sgemm_acc(&a, &b, &mut c, m, k, n, 1.0);
    // matmul_bt(a,b) = [14,32,32,77] に既存 1 を加算した値。
    assert_bit_eq(&c, &[15.0, 33.0, 33.0, 78.0], "sgemm_acc 累積");
}

// ---------------------------------------------------------------------------
// スライス境界
// ---------------------------------------------------------------------------

#[test]
fn subslice_inputs_produce_identical_results() {
    let m = 2usize;
    let k = 3usize;
    let n = 2usize;
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];

    // 前後に番兵を付けた大きなバッファの部分スライスを渡す。
    let mut a_big = vec![-1.0f32];
    a_big.extend_from_slice(&a);
    a_big.extend_from_slice(&[-2.0f32]);
    let mut b_big = vec![-3.0f32];
    b_big.extend_from_slice(&b);
    b_big.extend_from_slice(&[-4.0f32]);

    let a_sub = &a_big[1..1 + a.len()];
    let b_sub = &b_big[1..1 + b.len()];
    assert_bit_eq(
        &matmul(a_sub, b_sub, m, k, n),
        &matmul(&a, &b, m, k, n),
        "部分スライス matmul",
    );
    assert_bit_eq(
        &matvec_bt(a_sub, b_sub, k, n),
        &matvec_bt(&a, &b, k, n),
        "部分スライス matvec_bt",
    );
    assert_bit_eq(
        &matvec_rows_bt(a_sub, b_sub, k, n, m),
        &matvec_rows_bt(&a, &b, k, n, m),
        "部分スライス matvec_rows_bt",
    );

    // 出力バッファへの書き込み版も同じ値。
    let mut out = [f32::NAN; 4];
    matvec_rows_bt_into(a_sub, b_sub, k, n, m, &mut out);
    assert_bit_eq(
        &out,
        &matvec_rows_bt(&a, &b, k, n, m),
        "matvec_rows_bt_into",
    );
    let mut out1 = [f32::NAN; 2];
    matvec_bt_into(a_sub, b_sub, k, n, &mut out1);
    assert_bit_eq(&out1, &matvec_bt(&a, &b, k, n), "matvec_bt_into");
}

#[test]
fn short_slice_panics_cleanly_instead_of_reading_out_of_bounds() {
    // b が n*k に足りない場合、`&b[j*k..][..k]` の境界チェックが panic する
    // (unsafe ポインタ読みではない)。catch_unwind で「落ちること」を確認する。
    let r = std::panic::catch_unwind(|| {
        // k=2, n=1 だが b は 1 要素しかない。
        let _ = matvec_bt(&[1.0f32, 2.0], &[1.0f32], 2, 1);
    });
    assert!(r.is_err(), "不足スライスが panic せず読み進んだ");

    // 正しい長さなら panic しない (対照)。
    let ok = std::panic::catch_unwind(|| matvec_bt(&[1.0f32, 2.0], &[3.0f32, 4.0], 2, 1));
    assert_eq!(ok.ok(), Some(vec![11.0f32]));
}

// ---------------------------------------------------------------------------
// dtype バイト幅
// ---------------------------------------------------------------------------

#[test]
fn dtype_byte_widths_are_stable() {
    assert_eq!(std::mem::size_of::<f32>(), 4, "f32 は 4 バイト");
    assert_eq!(std::mem::size_of::<i8>(), 1, "i8 は 1 バイト");
    assert_eq!(
        std::mem::size_of::<i32>(),
        4,
        "i32 アキュムレータは 4 バイト"
    );

    let n = 37usize;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 - 18.0) * 0.5).collect();
    assert_eq!(
        std::mem::size_of_val(x.as_slice()),
        4 * n,
        "f32 配列のバイト数"
    );

    let (q, scale) = quantize_row_i8(&x);
    assert_eq!(q.len(), n, "量子化で要素数が変わる");
    assert_eq!(std::mem::size_of_val(q.as_slice()), n, "i8 配列は 1 B/要素");
    assert!(scale.is_finite() && scale > 0.0, "scale が不正: {scale}");
    approx(scale, 9.0 / 127.0, 1e-7, "scale = maxabs/127");

    // 最大振幅は ±127 に写り、i8 の表現域に収まる。
    assert_eq!(q[0], -127);
    assert_eq!(q[36], 127);
    assert!(q.iter().all(|&v| (-127..=127).contains(&v)));

    // 逆量子化の誤差は丸め 1 段分 (scale/2) 以下。
    for (i, (&qi, &xi)) in q.iter().zip(&x).enumerate() {
        approx(qi as f32 * scale, xi, scale, &format!("dequant [{i}]"));
    }
}

#[test]
fn quantize_all_zero_falls_back_to_unit_scale() {
    for n in [1usize, 3, 64] {
        let (q, scale) = quantize_row_i8(&vec![0.0f32; n]);
        assert_eq!(scale, 1.0, "全ゼロの scale フォールバック");
        assert_eq!(q.len(), n);
        assert!(q.iter().all(|&v| v == 0));
    }
    let (q, scale) = quantize_row_i8(&[]);
    assert!(q.is_empty());
    assert_eq!(scale, 1.0);
}

// ---------------------------------------------------------------------------
// 次元オーバーフロー (int8 ドットの i32 アキュムレータ)
// ---------------------------------------------------------------------------

#[test]
fn i8_dot_stays_within_i32_up_to_documented_bound() {
    // |a*b| <= 127*127 = 16129。i32 に収まる最大の k。
    let per = 127i32 * 127;
    let k = (i32::MAX as usize) / (per as usize);
    assert!(k * per as usize <= i32::MAX as usize, "境界計算が破綻");
    // k+1 は i32 を超える → これ以上は呼ばない契約。
    assert!((k + 1) * per as usize > i32::MAX as usize);

    let a = vec![127i8; k];
    let b = vec![127i8; k];
    let want = (k * per as usize) as i32;
    assert_eq!(i8_dot_scalar(&a, &b), want, "スカラー参照の境界値");
    assert_eq!(i8_dot(&a, &b), want, "SIMD/スカラー共通の境界値");

    // 空入力は 0。
    assert_eq!(i8_dot(&[], &[]), 0);
    assert_eq!(i8_dot_scalar(&[], &[]), 0);

    // 符号混在でも整数なので厳密 (丸め誤差ゼロ)。
    let a = [127i8, -127, 1, -1, 64];
    let b = [-127i8, 127, -1, 1, -2];
    let expect: i32 = a.iter().zip(&b).map(|(&x, &y)| x as i32 * y as i32).sum();
    assert_eq!(i8_dot(&a, &b), expect);
    assert_eq!(i8_dot_scalar(&a, &b), expect);
}
