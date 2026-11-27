//! task 2222: モデルのフットプリント見積り (KV / SSM / dense / expert) の監査。
//!
//! 対象は `gpu_budget` / `mem_audit` / `auto_config` の**純ロジック**だけで、
//! GPU・実 VRAM・実モデル・env を読まない (CPU-only・決定的)。
//!
//! 縛るもの:
//! - KV 項 ([`flash_budget`] の `kv_host_max`) が文脈長と full 層数に対して
//!   単調で、`文脈長 × 層数 × kv_dim × 2 × 4 B` に厳密に一致すること
//!   (2 倍の文脈長で厳密に 2 倍 = 丸めの入る余地が無い)。
//! - 実行時の `KvCache::bytes_per_token` が見積りと同じ値になり、GDN 層を
//!   除いた本数で数えていること (見積りと実キャッシュの一致)。
//! - SSM (GDN) 状態が**文脈長に依存しない**こと (O(1))。見積り式には SSM 項が
//!   無いので、実形状での大きさをここで数値として固定する。
//! - Q8_0 の KV 表現が F16/BF16 の厳密に 17/32 (= 0.5 + ブロックの scale 分)
//!   であること。F32 に対しては 17/64。
//! - dense / expert のバイト数がテンソルの次元と量子型から作った実バイト数に
//!   一致し、Q8_0 へ作り直される型だけが見積り (Q8 の行長) に置き換わること。
//! - 1M 文脈・`usize::MAX` 級の理論入力で u64 / usize が溢れず、飽和すること。
//! - `auto_config` の dense / expert 分割がモデル総量を保存し、
//!   `gpu_budget` の分類と同じ総量を指すこと。
//! - `mem_audit` の MiB 換算が切り上げで、巨大な合計でも飽和して回り込まないこと。
//!
//! `cargo test --release -p denno-engine --test mem_footprint_audit_2222`。

use denno_engine::auto_config::{
    plan_gpu_config, quant_from_expert_types, sum_model_bytes, ModelQuant,
};
use denno_engine::gdn::GdnParams;
use denno_engine::gpu_budget::{
    budget_line, classify_weights, flash_budget, n_full_layers, q8_0_row_bytes, FlashBudget,
    WeightTotals,
};
use denno_engine::kquant::GgmlType;
use denno_engine::kv_cache::KvCache;
use denno_engine::mem_audit::{table_lines, TAG_EXPERTS, TAG_KV_MIRROR, TAG_WEIGHTS};
use denno_engine::model::qwen4exp::Qwen4ExpParams;
use denno_engine::model::qwen4exp_ssm::gdn_params;

/// 1 MiB。
const MIB: u64 = 1 << 20;

/// flash-next の実形状 (既定モデルのメタデータ値)。
fn flashnext_params(n_layer: usize, n_ctx: usize) -> Qwen4ExpParams {
    Qwen4ExpParams {
        n_layer,
        n_ctx,
        n_embd: 2560,
        n_head: 24,
        n_head_kv: 2,
        n_embd_head_k: 256,
        n_embd_head_v: 256,
        rms_eps: 1e-6,
        n_rot: 64,
        rope_sections: [11, 11, 10, 0],
        rope_freq_base: 1e7,
        n_expert: 512,
        n_expert_used: 10,
        n_ff_exp: 640,
        n_ff_shexp: 640,
        ssm_d_conv: 4,
        ssm_d_state: 128,
        ssm_n_group: 16,
        ssm_dt_rank: 48,
        ssm_d_inner: 6144,
        full_attn_interval: 4,
        n_hc: 4,
        hc_low_rank: 320,
        indexer_n_head: 4,
        indexer_head_size: 128,
        indexer_top_k: 2048,
        compress_ratios: vec![0; n_layer],
        n_embd_per_layer: 160,
        ple_layers: vec![1],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 8,
        ple_conv_kernel: 4,
        ple_eos_token_id: 248044,
        ple_image_token_id: 248056,
        ple_layer_multipliers: vec![1, 1, 1],
        ple_head_offsets: vec![0, 1],
        ple_head_vocab_sizes: vec![100, 100],
        n_vocab: 248320,
    }
}

/// `Qwen4ExpParams::layer_kind` と同じ規則 ((il + 1) % interval == 0 が full)。
fn actual_full_layers(n_layer: usize, interval: usize) -> usize {
    if interval == 0 {
        return 0;
    }
    (0..n_layer).filter(|il| (il + 1) % interval == 0).count()
}

/// 量子型と次元から「実際のテンソルのバイト数」を出す (ggml のブロック定義)。
fn tensor_bytes(ty: GgmlType, k: u64, n: u64) -> u64 {
    let bs = ty.blck_size() as u64;
    let ts = ty.type_size() as u64;
    assert!(k > 0 && n > 0, "次元が 0");
    assert_eq!(k % bs, 0, "{ty:?} の行長 {k} がブロック {bs} の倍数でない");
    (k / bs) * ts * n
}

/// KV 1 行 (K または V の 1 トークン) のバイト数 (f32 レイアウト)。
fn kv_row_f32(kv_dim: usize) -> u64 {
    kv_dim as u64 * std::mem::size_of::<f32>() as u64
}

// ---------------------------------------------------------------------------
// KV: 文脈長への単調性・線形性
// ---------------------------------------------------------------------------

/// 文脈長を 2 倍にすると KV が厳密に 2 倍になり、他の項は動かない。
#[test]
fn kv_is_linear_and_monotone_in_context() {
    let totals = WeightTotals {
        dev_bytes: 5 * MIB,
        dev_tensors: 3,
        host_bytes: 2 * MIB,
        host_tensors: 2,
        expert_bytes: 9 * MIB,
        expert_tensors: 4,
        max_k: 2560,
        max_n: 12288,
    };
    let (full, kv_dim) = (12usize, 512usize);
    let per_tok = full as u64 * kv_row_f32(kv_dim) * 2;
    assert_eq!(per_tok, 49_152, "12 層 x kv_dim 512 x 2(K,V) x 4 B");

    let mut prev = 0u64;
    for ctx in [1usize, 1024, 4096, 16_384, 65_536, 1 << 20] {
        let b = flash_budget(totals, full, kv_dim, ctx, false);
        assert_eq!(
            b.kv_host_max,
            (ctx as u64) * per_tok,
            "ctx={ctx} の KV が式と違う"
        );
        assert!(b.kv_host_max > prev, "ctx={ctx} で単調に増えていない");
        prev = b.kv_host_max;
        // 文脈長に比例してよいのは KV だけ (他項は同じ値)。
        assert_eq!(b.weights_dev, totals.dev_bytes);
        assert_eq!(b.host_weights, totals.host_bytes);
        assert_eq!(b.experts_ram, totals.expert_bytes);
        assert_eq!(b.staging_peak, (totals.max_k + totals.max_n) * 4);
        assert_eq!(b.arena_dev, 0);
    }

    // 2 倍の文脈長 = 厳密に 2 倍 (整数演算なので丸めが入らない)。
    for ctx in [1usize, 3, 4096, 14_018, 65_536] {
        let a = flash_budget(totals, full, kv_dim, ctx, false).kv_host_max;
        let b = flash_budget(totals, full, kv_dim, ctx * 2, false).kv_host_max;
        assert_eq!(b, a * 2, "ctx={ctx} で 2 倍になっていない");
    }

    // 実形状の節目: 16k = 768 MiB / 64k = 3,072 MiB (lab の起動行と同じ値)。
    let mib_of = |ctx: usize| {
        let kv = flash_budget(totals, full, kv_dim, ctx, false).kv_host_max;
        kv.div_ceil(MIB)
    };
    assert_eq!(mib_of(8_192), 384);
    assert_eq!(mib_of(16_384), 768);
    assert_eq!(mib_of(32_768), 1_536);
    assert_eq!(mib_of(65_536), 3_072);
}

/// full 層数に単調で、見積りの層数は実装の層選択規則を下回らない (上界)。
#[test]
fn kv_scales_with_full_layer_count_and_never_underestimates() {
    let totals = WeightTotals::default();
    let (kv_dim, ctx) = (512usize, 16_384usize);
    let per_layer = ctx as u64 * kv_row_f32(kv_dim) * 2;

    let mut prev = 0u64;
    for n_layer in [0usize, 4, 12, 24, 48, 61, 64, 96] {
        let full = n_full_layers(n_layer, 4);
        let kv = flash_budget(totals, full, kv_dim, ctx, false).kv_host_max;
        assert_eq!(kv, full as u64 * per_layer, "n_layer={n_layer}");
        assert!(kv >= prev, "n_layer={n_layer} で単調でない");
        prev = kv;
    }

    // 見積りは常に実際の full 層数以上 (過小評価しない)。割り切れる形では一致。
    for n_layer in [1usize, 2, 7, 12, 48, 61, 63, 64, 65, 100] {
        for interval in [1usize, 2, 3, 4, 5, 8] {
            let est = n_full_layers(n_layer, interval);
            let act = actual_full_layers(n_layer, interval);
            assert!(
                est >= act,
                "n_layer={n_layer} interval={interval}: 見積り {est} < 実際 {act}"
            );
            if n_layer % interval == 0 {
                assert_eq!(est, act, "n_layer={n_layer} interval={interval} で食い違う");
            }
        }
    }
    // 実モデル (48 層 / 64 層、区間 4) は割り切れるので一致する。
    assert_eq!(n_full_layers(48, 4), 12);
    assert_eq!(n_full_layers(64, 4), 16);
    assert_eq!(n_full_layers(48, 0), 0, "区間 0 は 0 除算にしない");
}

/// 見積りと実行時キャッシュ (`KvCache::bytes_per_token`) が同じ値を指す。
#[test]
fn kv_estimate_matches_the_runtime_cache_bytes_per_token() {
    let (n_layer, kv_dim, max_ctx) = (48usize, 512usize, 65_536usize);
    let p = flashnext_params(n_layer, max_ctx);
    let g = gdn_params(&p).expect("GDN パラメータ");

    // 実装と同じ規則で GDN 層に状態スロットを付け、残りが KV を持つ層。
    let mut cache = KvCache::new(n_layer, kv_dim, max_ctx);
    let mut gdn_layers = 0usize;
    for il in 0..n_layer {
        if (il + 1) % p.full_attn_interval != 0 {
            cache.attach_gdn_slot(il, g.conv_state_len(), g.ssm_state_len());
            gdn_layers += 1;
        }
    }
    let full = n_full_layers(n_layer, p.full_attn_interval);
    assert_eq!(full + gdn_layers, n_layer, "層の振り分けが総数と合わない");

    let per_tok = cache.bytes_per_token();
    assert_eq!(
        per_tok as u64,
        full as u64 * kv_row_f32(kv_dim) * 2,
        "実キャッシュの B/token が見積りと違う"
    );
    assert_eq!(per_tok, 49_152);

    // 見積りの KV は B/token x 文脈長に一致する。
    let est = flash_budget(WeightTotals::default(), full, kv_dim, max_ctx, false).kv_host_max;
    assert_eq!(est, per_tok as u64 * max_ctx as u64);

    // 実際にトークンを積んでも B/token は変わらない (静的な値)。
    let full_layer0 = (0..n_layer)
        .find(|il| (il + 1) % p.full_attn_interval == 0)
        .expect("full 層が無い");
    {
        let (k, v) = cache.kv_bufs(full_layer0, 4096);
        assert_eq!(k.len(), 4096 * kv_dim);
        assert_eq!(v.len(), 4096 * kv_dim);
    }
    cache.advance(4096);
    assert_eq!(cache.len(), 4096);
    assert_eq!(cache.bytes_per_token(), per_tok, "積んだ後で値が変わった");

    // GDN 層を除いているので、除かないキャッシュのちょうど 1/4 (12/48)。
    let plain = KvCache::new(n_layer, kv_dim, max_ctx);
    assert_eq!(plain.bytes_per_token(), per_tok * 4);
    assert_eq!(gdn_layers, 36);
}

// ---------------------------------------------------------------------------
// SSM (GDN) 状態: 文脈長に依存しない
// ---------------------------------------------------------------------------

/// SSM 状態のバイト数は文脈長に依存せず、層数だけに比例する。
///
/// `flash_budget` に SSM 項は無い (見積りは KV + dense + expert だけ)。
/// ここで実形状の大きさを数値として固定し、KV に対して無視できることを示す。
#[test]
fn ssm_state_is_constant_in_context_and_per_layer() {
    let mut seen = None;
    for n_ctx in [1usize, 4096, 65_536, 1 << 20] {
        let p = flashnext_params(48, n_ctx);
        let g = gdn_params(&p).expect("GDN パラメータ");
        // 実モデルの定数 (GdnParams::qwen4exp) と同じ形であること。
        let real = GdnParams::qwen4exp();
        assert_eq!(g.conv_state_len(), real.conv_state_len());
        assert_eq!(g.ssm_state_len(), real.ssm_state_len());

        let per_layer =
            (g.conv_state_len() + g.ssm_state_len()) as u64 * std::mem::size_of::<f32>() as u64;
        // conv: (2*key + value) * (d_conv - 1) = 10,240 * 3 = 30,720 floats
        assert_eq!(g.conv_state_len(), 30_720);
        // ssm: n_v_heads * head_k_dim * head_v_dim = 48 * 128 * 128
        assert_eq!(g.ssm_state_len(), 786_432);
        assert_eq!(per_layer, 3_268_608);

        match seen {
            None => seen = Some(per_layer),
            Some(v) => assert_eq!(v, per_layer, "SSM が文脈長で変わった"),
        }
    }
    let per_layer = seen.expect("値が無い");

    // 48 層のうち GDN は 36 層。合計は約 112 MiB で、1M 文脈の KV (48 GiB) の
    // 0.23% = 見積りに SSM 項が無くても桁は変わらない。
    let gdn_layers = 48 - n_full_layers(48, 4);
    assert_eq!(gdn_layers, 36);
    let ssm_total = per_layer * gdn_layers as u64;
    assert_eq!(ssm_total, 117_669_888);
    assert_eq!(ssm_total.div_ceil(MIB), 113, "112.2 MiB の切り上げ");
    let kv_1m = flash_budget(WeightTotals::default(), 12, 512, 1 << 20, false).kv_host_max;
    assert!(
        ssm_total * 100 < kv_1m,
        "SSM {ssm_total} が 1M 文脈 KV {kv_1m} の 1% を超えた"
    );
    // 16k 文脈 (KV 768 MiB) では SSM は KV の 15% 弱 = 見積りの誤差として許容。
    let kv_16k = flash_budget(WeightTotals::default(), 12, 512, 16_384, false).kv_host_max;
    assert!(
        ssm_total * 100 > kv_16k * 14,
        "16k で SSM が KV の 14% 未満"
    );
    assert!(ssm_total * 100 < kv_16k * 16, "16k で SSM が KV の 16% 超");
}

// ---------------------------------------------------------------------------
// Q8 vs F16/BF16 の KV バイト比
// ---------------------------------------------------------------------------

/// Q8_0 の KV は F16/BF16 の厳密に 17/32 (0.5 + ブロックの scale 分)。
#[test]
fn q8_kv_is_half_of_f16_plus_block_scale_overhead() {
    let kv_dim = 512u64;
    // 1 行 = kv_dim 要素。Q8_0 は 32 要素で 34 B (f16 scale 2 B + 32 B)。
    let q8_row = q8_0_row_bytes(kv_dim).expect("kv_dim は 32 の倍数");
    assert_eq!(q8_row, 544, "512 / 32 * 34");
    assert_eq!(q8_row, (kv_dim / 32) * 34);

    for tokens in [1u64, 1024, 4096, 65_536, 1 << 20] {
        // K と V の 2 本。
        let elems = tokens * kv_dim * 2;
        let f16 = elems * 2;
        let bf16 = elems * 2;
        let f32 = elems * 4;
        let q8 = tokens * q8_row * 2;

        assert_eq!(f16, bf16, "F16 と BF16 は同じ 2 B/要素");
        // 厳密な比: q8 / f16 = 17/32、q8 / f32 = 17/64。
        assert_eq!(q8 * 32, f16 * 17, "tokens={tokens}: q8 が 17/32 でない");
        assert_eq!(q8 * 64, f32 * 17, "tokens={tokens}: q8 が 17/64 でない");
        // 「約 0.5 倍 + scale のぶん」= 半分より大きく、F16 よりは小さい。
        assert!(q8 > f16 / 2, "tokens={tokens}: 0.5 倍を下回った");
        assert!(q8 < f16, "tokens={tokens}: F16 を上回った");
        // ブロックあたりの scale は 2 B = 1/16 ぶん (34/32 - 1 = 1/16)。
        assert_eq!((q8 - f16 / 2) * 16, f16 / 2, "scale 分が 1/16 でない");
    }

    // 32 の倍数でない行長は Q8_0 で表せない (None)。0 も None。
    assert_eq!(q8_0_row_bytes(0), None);
    assert_eq!(q8_0_row_bytes(31), None);
    assert_eq!(q8_0_row_bytes(33), None);
    assert_eq!(q8_0_row_bytes(32), Some(34));
}

// ---------------------------------------------------------------------------
// dense / expert: 次元と量子型からの実バイト数との一致
// ---------------------------------------------------------------------------

/// `classify_weights` の 3 分割が次元から作った実バイト数に一致し、
/// Q8_0 へ作り直される型だけが見積りに置き換わる。
#[test]
fn dense_and_expert_bytes_match_tensor_dimensions() {
    // (名前, 型, k, n)
    let rows: Vec<(&str, GgmlType, u64, u64)> = vec![
        ("blk.3.attn_q.weight", GgmlType::Q8_0, 2560, 12288),
        ("blk.3.attn_k.weight", GgmlType::Q5_1, 2560, 512),
        ("blk.0.ffn_gate_shexp.weight", GgmlType::Q4K, 2560, 640),
        ("blk.0.ffn_gate_inp.weight", GgmlType::F32, 2560, 512),
        ("blk.0.hc_attn_down.weight", GgmlType::Bf16, 2560, 320),
        ("blk.0.ssm_out.weight", GgmlType::IQ3Xxs, 2560, 6144),
        ("blk.0.ffn_gate_exps.weight", GgmlType::Q4K, 2560, 32768),
        ("blk.0.ffn_down_exps.weight", GgmlType::IQ2S, 2560, 32768),
        ("output_norm.weight", GgmlType::F32, 2560, 1),
    ];
    let tensors: Vec<(&str, GgmlType, [u64; 4], u64)> = rows
        .iter()
        .map(|&(name, ty, k, n)| (name, ty, [k, n, 1, 1], tensor_bytes(ty, k, n)))
        .collect();
    let total_nbytes: u64 = tensors.iter().map(|t| t.3).sum();
    let w = classify_weights(tensors.iter().map(|t| (t.0, t.1, t.2, t.3)));

    // 分割の本数は入力の本数と一致する (取りこぼしも二重計上も無い)。
    assert_eq!(
        w.dev_tensors + w.host_tensors + w.expert_tensors,
        rows.len()
    );
    assert_eq!(
        w.dev_tensors, 4,
        "Q8_0 / Q5_1 / Q4_K(shexp) / IQ3_XXS(Q8 へ作り直し)"
    );
    assert_eq!(w.host_tensors, 3, "F32 x2 / BF16");
    assert_eq!(w.expert_tensors, 2, "_exps.weight の 2 本");

    // expert は元のバイト数のまま (mmap / pread)。
    let expert_expected =
        tensor_bytes(GgmlType::Q4K, 2560, 32768) + tensor_bytes(GgmlType::IQ2S, 2560, 32768);
    assert_eq!(w.expert_bytes, expert_expected);

    // IQ3_XXS は Q8_0 へ作り直されるので、元バイト数ではなく Q8 の行長で見積る。
    let iq_raw = tensor_bytes(GgmlType::IQ3Xxs, 2560, 6144);
    let iq_q8 = q8_0_row_bytes(2560).expect("Q8 行長") * 6144;
    assert!(
        iq_q8 > iq_raw,
        "Q8 の見積りが元より小さい (作り直しの意味が無い)"
    );

    // デバイス側: 作り直さない型は元のバイト数、IQ3_XXS だけ Q8 の見積り。
    let dev_expected = tensor_bytes(GgmlType::Q8_0, 2560, 12288)
        + tensor_bytes(GgmlType::Q5_1, 2560, 512)
        + tensor_bytes(GgmlType::Q4K, 2560, 640)
        + iq_q8;
    assert_eq!(w.dev_bytes, dev_expected);

    // ホスト側は F32 / BF16 の元バイト数。
    let host_expected = tensor_bytes(GgmlType::F32, 2560, 512)
        + tensor_bytes(GgmlType::Bf16, 2560, 320)
        + tensor_bytes(GgmlType::F32, 2560, 1);
    assert_eq!(w.host_bytes, host_expected);

    let accounted = w.dev_bytes + w.host_bytes + w.expert_bytes;
    assert_eq!(
        accounted,
        total_nbytes - iq_raw + iq_q8,
        "3 分割の合計が元バイト数 + 作り直し差分に一致しない"
    );

    // 見積りに使う最大の入出力長も次元から取る (expert は含めない)。
    assert_eq!(w.max_k, 2560);
    assert_eq!(w.max_n, 12288);

    // 実形状の見積り: Q8 の行長は type_size の式と同じ (独立な参照)。
    assert_eq!(
        q8_0_row_bytes(2560),
        Some(tensor_bytes(GgmlType::Q8_0, 2560, 1))
    );
}

// ---------------------------------------------------------------------------
// 1M 文脈と極端値: 溢れない
// ---------------------------------------------------------------------------

/// 1M 文脈の理論値が u128 の厳密値に一致し、極端値は飽和して回り込まない。
#[test]
fn one_million_context_and_extremes_do_not_overflow() {
    let totals = WeightTotals::default();
    let exact = |layers: usize, kv_dim: usize, ctx: usize| -> u64 {
        let v = layers as u128 * ctx as u128 * kv_dim as u128 * 2 * 4;
        v.min(u64::MAX as u128) as u64
    };

    // 1M 文脈 (実形状 16 full 層)。
    let kv = flash_budget(totals, 16, 512, 1 << 20, false).kv_host_max;
    assert_eq!(kv, exact(16, 512, 1 << 20));
    assert_eq!(kv, 68_719_476_736, "16 x 512 x 2 x 4 x 1M");
    assert!(kv < u64::MAX, "1M 文脈で飽和した");

    // usize::MAX 級の理論入力: 飽和して u64::MAX になり、回り込まない。
    let big = flash_budget(totals, usize::MAX, usize::MAX, usize::MAX, false);
    assert_eq!(big.kv_host_max, u64::MAX, "飽和していない");
    let big2 = flash_budget(totals, usize::MAX, 512, 1 << 20, false);
    assert_eq!(big2.kv_host_max, exact(usize::MAX, 512, 1 << 20));
    assert!(big2.kv_host_max >= kv, "層数で単調でない");

    // staging も飽和する (max_k + max_n が巨大)。
    let st = flash_budget(
        WeightTotals {
            max_k: u64::MAX,
            max_n: u64::MAX,
            ..Default::default()
        },
        usize::MAX,
        usize::MAX,
        usize::MAX,
        true,
    );
    assert_eq!(st.staging_peak, u64::MAX);
    assert_eq!(st.arena_dev, 1 << 30);

    // 整形しても溢れない (mib は飽和して丸める)。
    let mut b = FlashBudget {
        max_ctx: usize::MAX,
        weights_dev: u64::MAX,
        weights_dev_tensors: usize::MAX,
        staging_peak: u64::MAX,
        arena_dev: u64::MAX,
        kv_host_max: u64::MAX,
        host_weights: u64::MAX,
        experts_ram: u64::MAX,
    };
    let line = budget_line(&b);
    assert!(line.contains("kv=17592186044415 MiB"), "{line}");
    assert!(line.contains("staging=17592186044415 MiB"), "{line}");
    b.kv_host_max = 0;
    assert!(budget_line(&b).contains("kv=0 MiB"));
}

/// `mem_audit` の MiB 換算は切り上げで、巨大な合計でも飽和して回り込まない。
#[test]
fn mem_audit_table_uses_ceiling_and_saturates() {
    // 768 MiB ちょうどの KV 1 本。
    let rows = vec![(TAG_KV_MIRROR, 1usize, 805_306_368usize)];
    let lines = table_lines("t", Some((1000, 2000)), &rows);
    assert!(lines[0].contains("dev used 1000 MiB"), "{lines:?}");
    assert!(lines[0].contains("ledger 768 MiB (1 "), "{lines:?}");
    assert!(lines[0].contains("residual 232 MiB"), "{lines:?}");
    assert!(lines[1].contains("kv mirror"), "{lines:?}");
    assert!(lines[1].contains("768 MiB"), "{lines:?}");
    assert!(lines[2].contains("sum"), "{lines:?}");

    // 1 B は切り上げて 1 MiB (切り捨てなら 0 になる)。
    let tiny = table_lines("t", None, &[(TAG_WEIGHTS, 1, 1)]);
    assert!(tiny[0].contains("ledger 1 MiB"), "{tiny:?}");

    // free > total でも residual は 0 (アンダーフローしない)。
    let lines = table_lines("t", Some((5000, 1000)), &rows);
    assert!(lines[0].contains("dev used 0 MiB"), "{lines:?}");
    assert!(lines[0].contains("residual 0 MiB"), "{lines:?}");

    // usize::MAX 級の合計でも飽和し、負に回り込まない。
    let huge = vec![(TAG_EXPERTS, 2usize, usize::MAX), (TAG_WEIGHTS, 1, 1 << 20)];
    let lines = table_lines("t", Some((0, usize::MAX)), &huge);
    assert!(lines[0].contains("residual 0 MiB"), "飽和して 0: {lines:?}");
    assert!(
        lines.last().unwrap().contains("sum"),
        "合計行が無い: {lines:?}"
    );
    // 切り上げ MiB は単調 (合計が 1 B 増えると段が上がる)。
    let a = table_lines("t", None, &[(TAG_WEIGHTS, 1, 1 << 20)]);
    let b = table_lines("t", None, &[(TAG_WEIGHTS, 1, (1 << 20) + 1)]);
    assert!(a[0].contains("ledger 1 MiB"), "{a:?}");
    assert!(b[0].contains("ledger 2 MiB"), "{b:?}");
}

// ---------------------------------------------------------------------------
// auto_config: dense / expert の分割
// ---------------------------------------------------------------------------

/// dense と expert の分割がモデル総量を保存し、分類の総量と一致する。
#[test]
fn auto_config_dense_expert_split_is_conserved() {
    // gpu_budget の分類で数えた「モデル総量」を auto_config に渡す。
    let tensors = vec![
        ("blk.0.attn_q.weight", GgmlType::Q8_0, [2560u64, 4096, 1, 1]),
        (
            "blk.0.ffn_gate_exps.weight",
            GgmlType::Q4K,
            [2560, 65536, 1, 1],
        ),
    ];
    let total: u64 = tensors
        .iter()
        .map(|(_, ty, d)| tensor_bytes(*ty, d[0], d[1]))
        .sum();
    let model_bytes = sum_model_bytes([total]);
    assert_eq!(model_bytes, total);

    for quant in [ModelQuant::Q3, ModelQuant::Q4] {
        let plan = plan_gpu_config(32_768, 65_536, model_bytes, quant);
        // model_mb は gpu_budget の総量と同じ切り捨て。
        assert_eq!(plan.model_mb, total >> 20);
        // dense の推定は割合の式どおり (切り捨て)。
        assert_eq!(
            plan.dense_est_mb,
            plan.model_mb.saturating_mul(quant.dense_pct()) / 100
        );
        assert!(plan.dense_est_mb <= plan.model_mb);
        // expert 予算は「総量 - dense 推定」を超えない。
        assert!(plan.expert_vram_mb <= plan.model_mb - plan.dense_est_mb);
        // dense 予算は dense 推定を超えない (小さいカードでも 256 MiB の床は残る)。
        assert!(plan.gpu_weight_mb <= plan.dense_est_mb.max(256));
    }
    // Q3 のほうが dense の割合が大きい (実測 68% 対 51%)。
    let q3 = plan_gpu_config(32_768, 65_536, 111 * 1024 * MIB, ModelQuant::Q3);
    let q4 = plan_gpu_config(32_768, 65_536, 111 * 1024 * MIB, ModelQuant::Q4);
    assert!(q3.dense_est_mb > q4.dense_est_mb);
    // モデルが大きいほど dense 推定は単調非減少。
    let small = plan_gpu_config(32_768, 65_536, 8 * 1024 * MIB, ModelQuant::Q4);
    let large = plan_gpu_config(32_768, 65_536, 111 * 1024 * MIB, ModelQuant::Q4);
    assert!(large.dense_est_mb >= small.dense_est_mb);

    // 極端なファイル長の和は飽和する (回り込まない)。
    assert_eq!(sum_model_bytes([u64::MAX, 1]), u64::MAX);
    assert_eq!(
        sum_model_bytes([u64::MAX / 2 + 1, u64::MAX / 2 + 1]),
        u64::MAX
    );
    assert_eq!(sum_model_bytes(Vec::<u64>::new()), 0);
}

/// expert の量子型から Q3 / Q4 を決める規則 (4 bit 系が 1 本でもあれば Q4)。
#[test]
fn auto_config_quant_classification_matches_the_rule() {
    assert_eq!(quant_from_expert_types([]), None);
    assert_eq!(
        quant_from_expert_types([GgmlType::Q4K]),
        Some(ModelQuant::Q4)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::Q5_1]),
        Some(ModelQuant::Q4)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::Q6K]),
        Some(ModelQuant::Q4)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::IQ3Xxs]),
        Some(ModelQuant::Q3)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::IQ2S, GgmlType::IQ4Nl]),
        Some(ModelQuant::Q3),
        "IQ4_NL は 4 bit でも Q4 系の判定には入らない (実装の規則)"
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::IQ3Xxs, GgmlType::Q4K]),
        Some(ModelQuant::Q4),
        "1 本でも 4 bit 系があれば Q4"
    );
}
