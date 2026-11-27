//! P2039: `denno_engine::prof` のスコープ計時・入れ子・reset・summary の
//! CPU-only 公開 API 統合テスト。
//!
//! `prof` の有効/無効はプロセス全体で 1 度だけ環境変数から読んで固定される
//! (`OnceLock`)。1 つのテストバイナリの中で「無効」と「有効」の両モードは
//! 作れないため、このファイルは自分自身のバイナリを子プロセスとして起動し、
//! モードごとに 1 本の子テストを走らせる。親側は子の終了コードと
//! 「1 passed」だけを検査する。
//!
//! - 無効モード: 既定 (DENNO_PROFILE 未設定) の素通しと、カウンタが 1 つも
//!   動かないことを見る。
//! - 有効モード: 反復スコープ / 入れ子スコープの会計、フェーズ分離、reset の
//!   消去、summary の有限・非負・決定性を見る。
//!
//! ネットワーク・GPU・外部モデルは一切使わない。

use std::process::Command;
use std::time::Instant;

use denno_engine::prof::{self, Phase};

/// 子プロセスへモードを伝える目印。親の実行では未設定なので子テストは即 return する。
const CHILD_ENV: &str = "DENNO_PROF_EDGE_2039_CHILD";

// ---------------------------------------------------------------------------
// 親: 子プロセスの起動
// ---------------------------------------------------------------------------

/// 自前のバイナリを `--exact` で 1 本だけ走らせる。
///
/// 環境は毎回明示する (親の env を継承すると `OnceLock` の初期値が揺れる)。
fn run_child(mode: &str, test: &str) -> String {
    let exe = std::env::current_exe().expect("テストバイナリのパスが取れない");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test, "--test-threads=1", "--nocapture"])
        .env(CHILD_ENV, mode)
        .env_remove("DENNO_PROFILE")
        .env_remove("DENNO_PROFILE_SAMPLE")
        .env_remove("DENNO_TELEMETRY");
    if mode == "enabled" {
        cmd.env("DENNO_PROFILE", "1");
    }
    let out = cmd.output().expect("子テストプロセスを起動できない");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "子テスト {test} ({mode}) が失敗した\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("1 passed"),
        "子テスト {test} が 1 本も走っていない\nstdout:\n{stdout}"
    );
    stdout
}

/// 既定 (DENNO_PROFILE 未設定) のプロセスで無効経路を検証する。
#[test]
fn prof_default_path_is_noop() {
    run_child("default", "child_default_path");
}

/// DENNO_PROFILE=1 のプロセスで計時・入れ子・reset・summary を検証する。
#[test]
fn prof_enabled_records_nested_and_resets() {
    run_child("enabled", "child_enabled_path");
}

// ---------------------------------------------------------------------------
// summary の読み取り (子テスト専用)
// ---------------------------------------------------------------------------

/// `[name]` 節の行だけを取り出す (節の見出しは `  [` で始まる)。
fn section<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    let head = format!("  [{name}]");
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        if line.starts_with("  [") {
            inside = line.starts_with(&head);
            continue;
        }
        if inside {
            out.push(line);
        }
    }
    out
}

/// 節の行から op 行 `(ms, calls, self ms)` を取る。無ければ `None`。
///
/// 表の行は `op ms calls share tok/call via self` の 7 列。内訳の行は列が
/// 足りないので自然に外れる (誤って拾わない)。
fn op_row(lines: &[&str], op: &str) -> Option<(f64, u64, f64)> {
    for line in lines {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 7 || cols[0] != op {
            continue;
        }
        let ms = cols[1].parse::<f64>().ok()?;
        let calls = cols[2].parse::<u64>().ok()?;
        let self_ms = cols[6].parse::<f64>().ok()?;
        return Some((ms, calls, self_ms));
    }
    None
}

/// summary に出る数値がすべて有限・非負であること (0 除算の兆候を許さない)。
fn assert_stats_finite(text: &str) {
    assert!(!text.contains("NaN"), "NaN 表記が出た:\n{text}");
    assert!(!text.contains("inf"), "inf 表記が出た:\n{text}");
    assert!(!text.contains("Inf"), "Inf 表記が出た:\n{text}");
    for line in text.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 2 {
            continue;
        }
        if let Ok(v) = cols[1].parse::<f64>() {
            assert!(v.is_finite(), "有限でない数値 {v}: {line}");
            assert!(v >= 0.0, "負の数値 {v}: {line}");
        }
    }
}

// ---------------------------------------------------------------------------
// 子: 無効 (既定) 経路
// ---------------------------------------------------------------------------

#[test]
fn child_default_path() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("default") {
        return;
    }

    prof::reset();
    assert!(!prof::enabled(), "DENNO_PROFILE 未設定では無効であること");
    assert_eq!(prof::phase(), Phase::Decode, "既定フェーズは decode");

    // 計測 OFF は値の素通し (戻り値・呼び出し回数が変わらない)。
    assert_eq!(prof::time(prof::EMBED, || 41u32), 41);
    assert_eq!(prof::time_n(prof::EMBED, 4, || 42u32), 42);
    assert_eq!(prof::time_full(prof::EMBED, 4, true, || 43u32), 43);
    assert_eq!(prof::time_layer(prof::EMBED, 0, || 44u32), 44);
    assert_eq!(prof::time_if_on(prof::EMBED, || 45u32), 45);
    assert_eq!(prof::time_if_on_n(prof::EMBED, 4, || 46u32), 46);
    assert_eq!(prof::time_n_ev(prof::QKV, 8, || 47u32), 47);
    assert_eq!(prof::time_layer_n(prof::ATTN, 3, 8, || 48u32), 48);

    // Ambient の入れ子 / Seq / 分割表 / リクエスト壁時計も no-op。
    {
        let _outer = prof::Ambient::enter(prof::EMBED);
        {
            let _inner = prof::Ambient::enter(prof::ATTN);
        }
    }
    let mut seq = prof::Seq::begin(prof::EMBED, Instant::now());
    seq.lap(prof::ATTN);
    seq.end();
    prof::split_sample(prof::SPLIT_CHAIN_FIRST, 1_234, 1);
    prof::push(prof::SL_STEP, 999, 1);
    prof::split_step_begin();
    prof::add_request_wall(5_000);
    prof::set_phase(Phase::Decode);

    // どのカウンタも 1 つも動いていない。
    for p in [Phase::Prefill, Phase::Decode, Phase::Both] {
        for op in 0..prof::N_OPS {
            assert_eq!(prof::parent_self_ns(p.idx(), op), 0, "{p:?} op {op}");
        }
        assert_eq!(prof::serve_ticks_for(p.idx()), 0);
        assert_eq!(prof::serve_samples(p.idx()), 0);
        assert_eq!(prof::linear_stage_total(p), (0, 0));
        for t in 0..prof::SPLIT_TABLES {
            assert_eq!(prof::split_sample_count(p, t), 0);
        }
    }
    assert_eq!(prof::request_wall(), (0, 0));
    assert_eq!(prof::split_step_count(), 0);
    for t in 0..prof::SPLIT_TABLES {
        assert_eq!(prof::split_tick_count(t), 0);
    }

    // 0 件の summary は決定的で、NaN / inf を出さない。
    let a = prof::summary();
    let b = prof::summary();
    assert_eq!(a, b, "0 件の summary は決定的");
    assert!(a.contains("[decode] (no calls)"), "{a}");
    assert!(a.contains("TOTAL 0.0 ms"), "{a}");
    assert_stats_finite(&a);
}

// ---------------------------------------------------------------------------
// 子: 有効経路
// ---------------------------------------------------------------------------

/// 経過時間が必ず 0 でなくなる程度に回す (ns 分解能の下限に依存しない)。
fn spin(seed: u64) -> u64 {
    let mut x = seed;
    for _ in 0..2_000 {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
    }
    std::hint::black_box(x)
}

#[test]
fn child_enabled_path() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("enabled") {
        return;
    }

    prof::reset();
    assert!(prof::enabled(), "DENNO_PROFILE=1 では有効であること");
    prof::set_phase(Phase::Decode);

    // (1) 反復スコープ: 同じ op を 3 回。calls が 3、ns は非負。
    for i in 0..3u64 {
        assert_eq!(prof::time(prof::EMBED, || spin(i + 1)), spin(i + 1));
    }
    let snap = prof::summary();
    let decode = section(&snap, "decode");
    let (_, calls, self_ms) = op_row(&decode, "embed").expect("embed 行が無い");
    assert_eq!(calls, 3, "反復 3 回が calls に出る");
    assert!(self_ms >= 0.0 && self_ms.is_finite());

    let embed_self = prof::parent_self_ns(Phase::Decode.idx(), prof::EMBED);
    assert!(embed_self > 0, "embed の self は正の時間を持つ");

    // (2) 1 段の入れ子: Ambient(EMBED) の中で ATTN を 2 回。
    // 子の時間は親 (embed) に積まれるが、親の self は動かない。
    {
        let _outer = prof::Ambient::enter(prof::EMBED);
        for i in 0..2u64 {
            assert_eq!(prof::time(prof::ATTN, || spin(i + 10)), spin(i + 10));
        }
    }
    let snap = prof::summary();
    let decode = section(&snap, "decode");
    let (_, embed_calls, _) = op_row(&decode, "embed").expect("embed 行が無い");
    let (_, attn_calls, _) = op_row(&decode, "attn_core").expect("attn_core 行が無い");
    assert_eq!(embed_calls, 5, "親は子の call 数も包む (3 + 2)");
    assert_eq!(attn_calls, 2);
    assert_eq!(
        prof::parent_self_ns(Phase::Decode.idx(), prof::EMBED),
        embed_self,
        "入れ子の子は親の self を膨らませない"
    );
    let attn_self = prof::parent_self_ns(Phase::Decode.idx(), prof::ATTN);
    assert!(attn_self > 0, "attn_core の self は正の時間を持つ");

    // (3) 2 段の入れ子: Ambient(EMBED) > Ambient(ATTN) > RMSNORM を 1 回。
    // 孫は直接の親 (attn) にだけ入り、その self は動かない。
    {
        let _outer = prof::Ambient::enter(prof::EMBED);
        let _inner = prof::Ambient::enter(prof::ATTN);
        assert_eq!(prof::time(prof::RMSNORM, || spin(99)), spin(99));
    }
    let snap = prof::summary();
    let decode = section(&snap, "decode");
    let (_, rms_calls, _) = op_row(&decode, "rmsnorm").expect("rmsnorm 行が無い");
    assert_eq!(rms_calls, 1);
    assert!(prof::parent_self_ns(Phase::Decode.idx(), prof::RMSNORM) > 0);
    assert_eq!(
        prof::parent_self_ns(Phase::Decode.idx(), prof::EMBED),
        embed_self,
        "2 段の入れ子でも祖父の self は動かない"
    );
    assert_eq!(
        prof::parent_self_ns(Phase::Decode.idx(), prof::ATTN),
        attn_self,
        "孫は直接の親 (attn) の self を膨らませない"
    );
    // calls は入れ子の子も包む (時間の self とは別の会計)。
    let (_, embed_calls3, _) = op_row(&decode, "embed").expect("embed 行が無い");
    let (_, attn_calls3, _) = op_row(&decode, "attn_core").expect("attn_core 行が無い");
    assert_eq!(embed_calls3, 6, "孫の call も祖父 (embed) に積まれる");
    assert_eq!(attn_calls3, 3, "孫の call は直接の親 (attn) に積まれる");

    // (4) フェーズ分離: prefill で 1 回だけ測ると prefill 側にだけ出る。
    prof::with_phase(Phase::Prefill, || {
        assert_eq!(prof::time(prof::EMBED, || spin(7)), spin(7));
    });
    let text = prof::summary();
    let prefill = section(&text, "prefill");
    let (_, pre_calls, _) = op_row(&prefill, "embed").expect("prefill の embed 行が無い");
    assert_eq!(pre_calls, 1, "prefill は 1 call だけ");
    let decode = section(&text, "decode");
    let (_, dec_calls, _) = op_row(&decode, "embed").expect("decode の embed 行が無い");
    assert_eq!(
        dec_calls, embed_calls3,
        "prefill の 1 call は decode に混ざらない"
    );

    // (5) 同じ状態なら summary は決定的で、数値は有限・非負。
    assert_eq!(text, prof::summary(), "summary は決定的");
    assert_stats_finite(&text);
    assert!(text.contains("TOTAL "), "{text}");

    // (6) reset は記録済みのサンプルを消す (2 回呼んでも同じ 0 状態)。
    prof::reset();
    prof::reset();
    for p in [Phase::Prefill, Phase::Decode, Phase::Both] {
        for op in 0..prof::N_OPS {
            assert_eq!(prof::parent_self_ns(p.idx(), op), 0, "{p:?} op {op}");
        }
    }
    assert_eq!(prof::request_wall(), (0, 0));
    let cleared = prof::summary();
    assert!(cleared.contains("[prefill] (no calls)"), "{cleared}");
    assert!(cleared.contains("[decode] (no calls)"), "{cleared}");
    assert!(cleared.contains("TOTAL 0.0 ms"), "{cleared}");
    assert_stats_finite(&cleared);
}
