//! task 2941: レート制限の時計単調性・補充境界・0/極値設定の監査。
//!
//! 対象は [`denno_server::ratelimit`] のトークンバケット。実時間に依存しないよう
//! `Instant` を注入する `*_at` API だけを使う (決定論的)。検査する契約:
//!
//! - 無効設定 (`rpm=0`) と `burst=0` は除算・オーバーフロー・panic を起こさない。
//! - `burst=1` と `rpm=u32::MAX` でも有効時の不変条件 (`burst>=1`, `per_second>0`) が保たれ、
//!   補充・`Retry-After` の計算が有限で `>= 1` に収まる。
//! - 補充は境界で厳密 (1 秒ぶんちょうどで 1 トークン、その手前では不足)。
//! - 時計が逆行しても補充しない (`saturating_duration_since`)。
//! - 16 タスク同時でもゼロ補充窓では通る数はちょうど `burst` (厳密 `allowed <= burst`)。
//!
//! 監査の結論: `ratelimit.rs` の整数演算は `rpm / 60` の除算だけで、加算・乗算は
//! 全て f64。`Retry-After` の f64→u64 キャストは Rust では飽和キャストなので
//! 未定義動作・panic は無い。時刻は `saturating_duration_since` で逆行を吸収し、
//! 状態は `Mutex` で直列化される。よって修正が必要な算術オーバーフロー / 競合は
//! 見つからなかった (本ファイルはその不変条件を固定する回帰テスト)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::header;
use denno_server::ratelimit::{
    too_many_requests_response, Decision, RateLimitConfig, RateLimiter, TokenBucket,
};

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

// ---------------------------------------------------------------------------
// 1. 無効設定 (rpm=0) と burst=0: 除算ゼロ・オーバーフロー・panic を起こさない
// ---------------------------------------------------------------------------

#[test]
fn disabled_configs_are_inert_and_never_panic() {
    let t0 = Instant::now();

    // rpm=0 は burst の値に関わらず無効。
    for burst in [None, Some(0), Some(1), Some(1_000), Some(u32::MAX)] {
        let c = RateLimitConfig::new(0, burst);
        assert_eq!(
            c,
            RateLimitConfig::DISABLED,
            "rpm=0 は常に無効: burst={burst:?}"
        );
        assert!(!c.is_enabled());
        // 無効でも per_second は panic せず 0 を返す (呼ばれても除算しない設計)。
        assert_eq!(c.per_second(), 0.0);

        assert!(
            TokenBucket::new(c).is_none(),
            "無効設定でバケットを作らない"
        );
        assert!(TokenBucket::new_at(c, t0).is_none());

        let l = RateLimiter::from_config(c);
        assert!(!l.is_enabled());
        // 無効なら推論パスも素通しで、時刻を渡しても panic しない。
        assert_eq!(l.check_at("/v1/messages", t0), Decision::Allow);
        assert_eq!(l.check_at("/health", t0), Decision::Allow);
    }

    // 文字列解決でも 0 は無効。
    assert_eq!(
        RateLimitConfig::parse(Some("0"), Some("0")),
        RateLimitConfig::DISABLED
    );
    assert!(!RateLimitConfig::parse(Some("0"), Some("8")).is_enabled());
}

#[test]
fn burst_zero_falls_back_to_default_without_division_by_zero() {
    // burst=0 (env の "0" / 明示 0) は 1 秒ぶんへフォールバックし、必ず >= 1。
    for rpm in [1u32, 7, 59, 60, 61, 600, 1200, u32::MAX] {
        let expected = std::cmp::max(1, rpm / 60);
        for burst in [None, Some(0)] {
            let c = RateLimitConfig::new(rpm, burst);
            assert!(c.is_enabled(), "rpm={rpm}: 有効であるべき");
            assert_eq!(c.burst, expected, "rpm={rpm} burst={burst:?}");
            assert!(c.burst >= 1);
            assert!(c.per_second() > 0.0, "rpm={rpm}: per_second が 0");
            assert!(c.per_second().is_finite());
        }
        assert_eq!(
            RateLimitConfig::parse(Some(&rpm.to_string()), Some("0")).burst,
            expected
        );
    }
}

#[test]
fn burst_one_is_enabled_and_exact() {
    let t0 = Instant::now();
    for rpm in [1u32, 60, 600, u32::MAX] {
        let c = RateLimitConfig::new(rpm, Some(1));
        assert!(c.is_enabled());
        assert_eq!(c.burst, 1);

        let b = TokenBucket::new_at(c, t0).expect("有効");
        assert!(approx(b.available_tokens(t0), 1.0));
        assert!(b.try_acquire_at(t0).is_ok(), "rpm={rpm}: 1 個目は通る");
        // 同一時刻 = 補充なし。2 個目は拒否で Retry-After は 1 以上。
        match b.try_acquire_at(t0) {
            Ok(()) => panic!("rpm={rpm}: 容量超過を通した"),
            Err(secs) => assert!(secs >= 1, "rpm={rpm}: Retry-After=0"),
        }
    }
}

#[test]
fn huge_rpm_and_huge_burst_stay_finite() {
    let t0 = Instant::now();
    // rpm=u32::MAX, burst 省略 (1 秒ぶん)。f64 で表現できる範囲に収まる。
    let c = RateLimitConfig::new(u32::MAX, None);
    assert!(c.is_enabled());
    assert_eq!(c.burst, u32::MAX / 60);
    assert!(c.per_second().is_finite() && c.per_second() > 0.0);

    let b = TokenBucket::new_at(c, t0).expect("有効");
    let avail = b.available_tokens(t0);
    assert!(avail.is_finite(), "available={avail}");
    assert!(approx(avail, c.burst as f64));

    // 大量取得しても tokens は負にならず、有限のまま。
    for _ in 0..1_000 {
        assert!(b.try_acquire_at(t0).is_ok());
    }
    assert!(b.available_tokens(t0).is_finite());
    assert!(b.available_tokens(t0) >= 0.0);

    // 遠い未来まで進めても容量で頭打ち、f64 は有限。
    let far = t0 + Duration::from_secs(60 * 60 * 24 * 365);
    let capped = b.available_tokens(far);
    assert!(capped.is_finite() && approx(capped, c.burst as f64));

    // burst も u32::MAX にした極端設定。初期値がちょうど表現できる (< 2^53)。
    let c2 = RateLimitConfig::new(u32::MAX, Some(u32::MAX));
    let b2 = TokenBucket::new_at(c2, t0).expect("有効");
    assert!(approx(b2.available_tokens(t0), u32::MAX as f64));
    assert!(b2.try_acquire_at(t0).is_ok());

    // 極大 rpm で枯らした後の Retry-After は有限かつ >= 1 (0 に丸めない)。
    let c3 = RateLimitConfig::new(u32::MAX, Some(1));
    let b3 = TokenBucket::new_at(c3, t0).expect("有効");
    assert!(b3.try_acquire_at(t0).is_ok());
    match b3.try_acquire_at(t0) {
        Ok(()) => panic!("枯らしたのに通した"),
        Err(secs) => assert!(secs >= 1, "Retry-After={secs}"),
    }
}

// ---------------------------------------------------------------------------
// 2. 補充の厳密な境界
// ---------------------------------------------------------------------------

#[test]
fn refill_boundary_is_exact_at_one_second() {
    let t0 = Instant::now();

    // 60 rpm = 1 token/sec、burst=1。ちょうど 1 秒手前は不足、1 秒で 1 トークン。
    let early = TokenBucket::new_at(RateLimitConfig::new(60, Some(1)), t0).expect("有効");
    assert!(early.try_acquire_at(t0).is_ok());
    assert_eq!(
        early.try_acquire_at(t0 + Duration::from_millis(999)),
        Err(1),
        "999ms では 0.999 トークンで不足"
    );

    let exact = TokenBucket::new_at(RateLimitConfig::new(60, Some(1)), t0).expect("有効");
    assert!(exact.try_acquire_at(t0).is_ok());
    assert!(
        exact.try_acquire_at(t0 + Duration::from_secs(1)).is_ok(),
        "ちょうど 1 秒で 1 トークン回復して通る"
    );

    // 120 rpm = 2 token/sec、burst=1。499ms は不足、500ms でちょうど 1 トークン。
    let half = TokenBucket::new_at(RateLimitConfig::new(120, Some(1)), t0).expect("有効");
    assert!(half.try_acquire_at(t0).is_ok());
    assert_eq!(
        half.try_acquire_at(t0 + Duration::from_millis(499)),
        Err(1),
        "499ms では 0.998 トークンで不足"
    );

    let half_ok = TokenBucket::new_at(RateLimitConfig::new(120, Some(1)), t0).expect("有効");
    assert!(half_ok.try_acquire_at(t0).is_ok());
    assert!(
        half_ok
            .try_acquire_at(t0 + Duration::from_millis(500))
            .is_ok(),
        "500ms = 0.5s * 2/s = 1 トークン"
    );
}

#[test]
fn refill_accumulates_fractionally_and_clamps_to_capacity() {
    let t0 = Instant::now();
    // 60 rpm = 1 token/sec、burst=10。
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(10)), t0).expect("有効");
    for _ in 0..10 {
        assert!(b.try_acquire_at(t0).is_ok());
    }
    // 3 秒で 3 トークン回復 (容量 10 未満)。
    assert!(approx(b.available_tokens(t0 + Duration::from_secs(3)), 3.0));
    // その時点で 1 個使うと残 2。
    assert!(b.try_acquire_at(t0 + Duration::from_secs(3)).is_ok());
    assert!(approx(b.available_tokens(t0 + Duration::from_secs(3)), 2.0));
    // 長時間放置で容量 10 を超えない。
    assert!(approx(
        b.available_tokens(t0 + Duration::from_secs(10_000)),
        10.0
    ));
}

#[test]
fn retry_after_is_integer_seconds_with_exact_ceiling() {
    let t0 = Instant::now();
    // burst=1 を 1 個で枯らした直後 (tokens=0, deficit=1) の Retry-After は
    // ceil(1 / (rpm/60)) = ceil(60/rpm)。丸め誤差を含めない整数値で固定する。
    let cases: &[(u32, u64)] = &[
        (1, 60),  // 60/1
        (7, 9),   // ceil(60/7 = 8.571..)
        (30, 2),  // 60/30
        (60, 1),  // 60/60
        (120, 1), // ceil(0.5)
        (600, 1), // ceil(0.1)
        (u32::MAX, 1),
    ];
    for &(rpm, expected) in cases {
        let b = TokenBucket::new_at(RateLimitConfig::new(rpm, Some(1)), t0).expect("有効");
        assert!(b.try_acquire_at(t0).is_ok(), "rpm={rpm}");
        assert_eq!(
            b.try_acquire_at(t0),
            Err(expected),
            "rpm={rpm}: Retry-After が期待値でない"
        );
    }

    // どの設定でも 0 秒を返さない (即時リトライのループ防止)。
    for rpm in [1u32, 2, 3, 5, 59, 60, 61, 359, 360, 3600] {
        let b = TokenBucket::new_at(RateLimitConfig::new(rpm, Some(1)), t0).expect("有効");
        assert!(b.try_acquire_at(t0).is_ok());
        match b.try_acquire_at(t0) {
            Ok(()) => panic!("rpm={rpm}: 枯らしたのに通した"),
            Err(secs) => assert!(secs >= 1, "rpm={rpm}: Retry-After={secs}"),
        }
    }
}

#[test]
fn too_many_requests_response_clamps_retry_after_to_at_least_one() {
    // 0 を渡しても Retry-After ヘッダと本文は 1 秒に丸める。
    let resp = too_many_requests_response(0);
    let secs = resp
        .headers()
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .expect("Retry-After ヘッダが無い");
    assert_eq!(secs, "1", "0 秒は 1 に丸める");

    let resp = too_many_requests_response(7);
    let secs = resp
        .headers()
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .expect("Retry-After ヘッダが無い");
    assert_eq!(secs, "7");
}

// ---------------------------------------------------------------------------
// 3. 時計単調性: 逆行しても補充しない・panic しない
// ---------------------------------------------------------------------------

#[test]
fn backwards_clock_does_not_refill_or_move_last() {
    let t0 = Instant::now();
    // 60 rpm = 1 token/sec、burst=10。
    let b = TokenBucket::new_at(RateLimitConfig::new(60, Some(10)), t0).expect("有効");
    for _ in 0..10 {
        assert!(b.try_acquire_at(t0).is_ok());
    }
    assert!(approx(b.available_tokens(t0), 0.0));

    // 過去の時刻で問い合わせても補充しない (saturating_duration_since)。
    let past = t0.checked_sub(Duration::from_secs(5)).expect("過去時刻");
    assert_eq!(b.try_acquire_at(past), Err(1), "逆行で枠が増えた");
    assert!(approx(b.available_tokens(t0), 0.0), "逆行で残高が増えた");

    // last が過去へ動いていなければ、t0 から 3 秒で 3 トークンだけ回復する。
    // (もし last が past に動いていたら 8 秒ぶん回復してしまう。)
    assert!(b.try_acquire_at(t0 + Duration::from_secs(3)).is_ok());
    assert!(
        approx(b.available_tokens(t0 + Duration::from_secs(3)), 2.0),
        "逆行が last を過去へ動かした"
    );
}

// ---------------------------------------------------------------------------
// 4. 16 タスク同時・ゼロ補充窓で allowed <= burst を厳密に満たす
// ---------------------------------------------------------------------------

#[test]
fn sixteen_concurrent_tasks_never_exceed_burst_in_zero_refill_window() {
    let t0 = Instant::now();
    const TASKS: usize = 16;
    const ATTEMPTS: usize = 64;
    const BURST: u32 = 7;

    let limiter = RateLimiter::from_config_at(RateLimitConfig::new(60, Some(BURST)), t0);
    assert!(limiter.is_enabled());

    let allowed = Arc::new(AtomicUsize::new(0));
    let denied = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(TASKS);
    for _ in 0..TASKS {
        let l = limiter.clone();
        let allowed = allowed.clone();
        let denied = denied.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..ATTEMPTS {
                // 固定した t0 を渡す = 補充ゼロの窓。
                match l.check_at("/v1/messages", t0) {
                    Decision::Allow => {
                        allowed.fetch_add(1, Ordering::SeqCst);
                    }
                    Decision::Deny { retry_after_secs } => {
                        assert!(retry_after_secs >= 1, "Retry-After=0");
                        denied.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let allowed = allowed.load(Ordering::SeqCst);
    let denied = denied.load(Ordering::SeqCst);
    assert_eq!(
        allowed, BURST as usize,
        "ゼロ補充窓ではちょうど burst 個だけ通る"
    );
    assert!(
        allowed <= BURST as usize,
        "allowed({allowed}) > burst({BURST})"
    );
    assert_eq!(allowed + denied, TASKS * ATTEMPTS, "取りこぼし");
}
