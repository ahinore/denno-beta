//! task 1716: serve-flash の連続バッチング用スケジューラ
//! (`src/flash_batch.rs`) の計測カウンタと飽和時の挙動の監査試験。
//!
//! denno-cli は bin クレートなので lib 経由では取り込めない。既存の
//! `tests/flash_batch_edge_1606.rs` と同じく `#[path]` で実ファイルをそのまま
//! 取り込み、実装そのものを叩く。
//!
//! 固定する契約:
//!
//! 1. カウンタの保存則:
//!    - `accepted = started + queued + cancelled_queued`
//!      (受付けた id は「開始済み」「queue 待ち」「queue 中に取消」のどれか 1 つ)
//!    - `started = active + completed + cancelled_active`
//!      (開始した id は「実行中」「完了」「実行中に取消」のどれか 1 つ)
//!    - `rejected_duplicate` は `accepted` に含めない。
//! 2. `peak_active` は実際の同時占有数の最大に一致し、`max_batch` を超えない。
//!    `admit` だけではスロットを占有しないので 0 のまま。
//! 3. 飽和 (queue がスロット数より多い) でも、1 step に上げる prefill は 1 本、
//!    decode 列は `max_batch` 本以下。queue は無制限に積める。
//! 4. cancel と再 admit の高速な往復で panic せず、状態とカウンタがずれない
//!    (同じ id を取消直後に積み直せる)。
//! 5. 未知 id の cancel / complete は no-op でカウンタを動かさない。
//!
//! 決定性: 乱数は固定種の LCG だけ。スレッド・時刻・環境変数は使わない。

#[path = "../src/flash_batch.rs"]
mod flash_batch;

use flash_batch::{AdmitError, BatchScheduler, CancelOutcome, MAX_BATCH};

/// 実装とは独立に数える参照の台帳。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Tally {
    accepted: u64,
    started: u64,
    completed: u64,
    cancelled_queued: u64,
    cancelled_active: u64,
    rejected_duplicate: u64,
    peak_active: usize,
}

impl Tally {
    /// 実装の `stats()` と突き合わせ、保存則も検査する。
    fn check(&self, s: &BatchScheduler, ctx: &str) {
        let st = s.stats();
        assert_eq!(st.accepted, self.accepted, "accepted ({ctx})");
        assert_eq!(st.started, self.started, "started ({ctx})");
        assert_eq!(st.completed, self.completed, "completed ({ctx})");
        assert_eq!(
            st.cancelled_queued, self.cancelled_queued,
            "cancelled_queued ({ctx})"
        );
        assert_eq!(
            st.cancelled_active, self.cancelled_active,
            "cancelled_active ({ctx})"
        );
        assert_eq!(
            st.rejected_duplicate, self.rejected_duplicate,
            "rejected_duplicate ({ctx})"
        );
        assert_eq!(st.peak_active, self.peak_active, "peak_active ({ctx})");

        // 保存則 1: 受付けた id の行き先は 3 つだけ。
        assert_eq!(
            st.accepted,
            st.started + s.queued() as u64 + st.cancelled_queued,
            "accepted = started + queued + cancelled_queued ({ctx})"
        );
        // 保存則 2: 開始した id の行き先は 3 つだけ。
        assert_eq!(
            st.started,
            s.active() as u64 + st.completed + st.cancelled_active,
            "started = active + completed + cancelled_active ({ctx})"
        );
        // 上限と単調性。
        assert!(
            st.peak_active <= s.max_batch(),
            "peak_active {} > max_batch {} ({ctx})",
            st.peak_active,
            s.max_batch()
        );
        assert!(
            st.peak_active >= s.active(),
            "peak_active {} < active {} ({ctx})",
            st.peak_active,
            s.active()
        );
        s.check_invariants()
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
    }
}

#[test]
fn counters_follow_lifecycle_exactly() {
    let mut s = BatchScheduler::new(2);
    let mut t = Tally::default();
    t.check(&s, "new");

    // 受付だけではスロットを占有しない。
    assert_eq!(s.admit(1), Ok(0));
    t.accepted += 1;
    assert_eq!(s.admit(2), Ok(1));
    t.accepted += 1;
    assert_eq!(s.admit(3), Ok(2));
    t.accepted += 1;
    assert_eq!(s.active(), 0);
    assert_eq!(s.stats().peak_active, 0);
    t.check(&s, "after admits");

    // 1 step に 1 本だけ prefill。
    let p = s.plan_step();
    assert_eq!(p.prefill.map(|a| a.id), Some(1));
    t.started += 1;
    t.peak_active = t.peak_active.max(s.active());
    t.check(&s, "prefill 1");

    let p = s.plan_step();
    assert_eq!(p.prefill.map(|a| a.id), Some(2));
    t.started += 1;
    t.peak_active = t.peak_active.max(s.active());
    t.check(&s, "prefill 2");

    // 満杯。ここから先は prefill が止まる。
    let p = s.plan_step();
    assert_eq!(p.prefill, None);
    assert_eq!(p.decode.len(), 2);
    t.check(&s, "saturated");

    // 二重受付は拒否のみ。状態は変えない (実行中 / queue 中の両方)。
    assert_eq!(s.admit(2), Err(AdmitError::Duplicate(2)), "実行中と重複");
    t.rejected_duplicate += 1;
    t.check(&s, "duplicate active");
    assert_eq!(s.admit(3), Err(AdmitError::Duplicate(3)), "queue と重複");
    t.rejected_duplicate += 1;
    t.check(&s, "duplicate queued");

    // 実行中の取消と queue 中の取消。
    assert_eq!(s.cancel(1), CancelOutcome { queued: false, active: true });
    t.cancelled_active += 1;
    t.check(&s, "cancel active");
    assert_eq!(s.cancel(3), CancelOutcome { queued: true, active: false });
    t.cancelled_queued += 1;
    t.check(&s, "cancel queued");

    // 完了。
    assert!(s.complete(2));
    t.completed += 1;
    t.check(&s, "complete");

    // 未知 id は no-op。
    assert!(s.cancel(999).is_noop());
    assert!(!s.complete(999));
    t.check(&s, "unknown ids");
    assert!(s.is_idle());
    assert_eq!(s.stats().peak_active, 2);
}

#[test]
fn peak_active_is_exact_at_saturation_for_every_width() {
    for max in 1..=MAX_BATCH {
        let mut s = BatchScheduler::new(max);
        let mut t = Tally::default();
        // 飽和させる: スロット数の 3 倍を積む。
        for id in 0..(max as u64 * 3) {
            s.admit(id).unwrap();
            t.accepted += 1;
        }
        // 十分な step でスロットを埋め切る。
        for _ in 0..(max + 4) {
            let p = s.plan_step();
            if p.prefill.is_some() {
                t.started += 1;
            }
            t.peak_active = t.peak_active.max(s.active());
            assert!(p.decode.len() <= max, "max={max}");
            t.check(&s, &format!("max={max} fill"));
        }
        assert_eq!(s.active(), max, "max={max}");
        assert_eq!(s.stats().peak_active, max, "max={max} peak");
        assert_eq!(s.queued(), max * 2, "max={max} 残り");
        // 飽和中の二重受付も拒否だけでカウンタを汚さない。
        assert_eq!(s.admit(0), Err(AdmitError::Duplicate(0)), "max={max}");
        assert_eq!(s.stats().accepted, (max * 3) as u64, "max={max}");
        assert_eq!(s.stats().rejected_duplicate, 1, "max={max}");
    }
}

#[test]
fn queue_saturation_drains_one_prefill_per_step() {
    let mut s = BatchScheduler::new(3);
    let mut t = Tally::default();
    for id in 0..20u64 {
        s.admit(id).unwrap();
        t.accepted += 1;
    }
    assert_eq!(s.queued(), 20);
    assert_eq!(s.active(), 0);

    // 3 本ずつ埋め、その後は 1 本ずつ入れ替わる。
    let mut order = Vec::new();
    for step in 0..20 {
        let p = s.plan_step();
        if let Some(a) = p.prefill {
            order.push(a.id);
            t.started += 1;
        }
        t.peak_active = t.peak_active.max(s.active());
        t.check(&s, &format!("step={step}"));
        if s.active() == 3 && s.queued() > 0 {
            // 最も古いスロットを完了させて次を上げる。
            let oldest = p.decode.first().copied();
            if let Some(a) = oldest {
                assert!(s.complete(a.id));
                t.completed += 1;
            }
        }
    }
    // 受付順に上げた (FIFO)。
    assert_eq!(order, (0..20u64).collect::<Vec<_>>());
    assert_eq!(s.queued(), 0, "全部 prefill に上がった");
    t.check(&s, "drained");
}

#[test]
fn admission_alone_never_occupies_slots() {
    // queue は無制限に積める (飽和時も落ちない)。
    let mut s = BatchScheduler::new(1);
    let mut t = Tally::default();
    for id in 0..500u64 {
        assert_eq!(s.admit(id), Ok(id as usize));
        t.accepted += 1;
    }
    assert_eq!(s.queued(), 500);
    assert_eq!(s.active(), 0);
    assert_eq!(s.position_of(0), Some(0));
    assert_eq!(s.position_of(499), Some(499));
    assert_eq!(s.stats().peak_active, 0);
    assert!(!s.is_idle());
    t.check(&s, "500 queued");
}

#[test]
fn cancel_all_while_saturated_then_reuse_same_ids() {
    let mut s = BatchScheduler::new(4);
    let mut t = Tally::default();
    for id in 0..12u64 {
        s.admit(id).unwrap();
        t.accepted += 1;
    }
    for _ in 0..4 {
        if s.plan_step().prefill.is_some() {
            t.started += 1;
        }
    }
    t.peak_active = t.peak_active.max(s.active());
    assert_eq!(s.active(), 4);

    // 実行中も queue 中も全部取消す。
    for id in 0..12u64 {
        let c = s.cancel(id);
        match (c.queued, c.active) {
            (false, true) => t.cancelled_active += 1,
            (true, false) => t.cancelled_queued += 1,
            (false, false) => panic!("id={id} が追跡されていない"),
            (true, true) => panic!("id={id} が queue とスロットの両方にある"),
        }
        t.check(&s, &format!("cancel id={id}"));
    }
    assert!(s.is_idle());
    assert_eq!(s.queued(), 0);
    assert_eq!(s.active(), 0);

    // 同じ id をそのまま積み直せる (取消が状態を残さない)。
    for id in 0..12u64 {
        assert_eq!(s.admit(id), Ok(id as usize), "id={id} の再受付");
        t.accepted += 1;
    }
    t.check(&s, "re-admit all");
    for _ in 0..4 {
        if s.plan_step().prefill.is_some() {
            t.started += 1;
        }
    }
    assert_eq!(s.active(), 4);
    t.check(&s, "re-filled");
}

#[test]
fn rapid_cancel_readmit_cycles_do_not_panic_or_leak() {
    // 1 本のスロットを、取消と再受付で 2000 回往復させる。
    let mut s = BatchScheduler::new(1);
    let mut t = Tally::default();
    for cycle in 0..2000u64 {
        let id = cycle % 4;
        if s.admit(id).is_ok() {
            t.accepted += 1;
        }
        if s.plan_step().prefill.is_some() {
            t.started += 1;
        }
        t.peak_active = t.peak_active.max(s.active());
        let c = s.cancel(id);
        match (c.queued, c.active) {
            (false, true) => t.cancelled_active += 1,
            (true, false) => t.cancelled_queued += 1,
            (false, false) => panic!("cycle={cycle} id={id} が追跡されていない"),
            (true, true) => panic!("cycle={cycle} id={id} が二重追跡"),
        }
        assert!(s.is_idle(), "cycle={cycle}");
        t.check(&s, &format!("cycle={cycle}"));
    }
    assert_eq!(s.stats().accepted, 2000);
    assert_eq!(s.stats().started, 2000);
    assert_eq!(s.stats().cancelled_active, 2000);
    assert_eq!(s.stats().peak_active, 1);
}

#[test]
fn complete_then_cancel_is_noop_and_counters_do_not_drift() {
    let mut s = BatchScheduler::new(2);
    let mut t = Tally::default();
    s.admit(1).unwrap();
    t.accepted += 1;
    s.plan_step();
    t.started += 1;
    t.peak_active = 1;
    assert!(s.complete(1));
    t.completed += 1;
    // 完了済みの id への cancel / complete は何も動かさない。
    assert!(s.cancel(1).is_noop());
    assert!(!s.complete(1));
    t.check(&s, "after complete");

    // queue 中の id への complete も無効 (queue からは消えない)。
    s.admit(2).unwrap();
    t.accepted += 1;
    assert!(!s.complete(2));
    assert_eq!(s.position_of(2), Some(0));
    t.check(&s, "complete queued");
}

#[test]
fn randomized_ops_match_independent_tally() {
    for &max in &[1usize, 2, 3, 5, 8] {
        let mut s = BatchScheduler::new(max);
        let mut t = Tally::default();
        let mut seed = 0x1716_1716_1716u64 ^ ((max as u64) << 40);
        let mut rnd = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for step in 0..3000 {
            match rnd(10) {
                // 受付は多め。取消と再受付が重なる状況を作る。
                0..=3 => {
                    let id = rnd(12);
                    match s.admit(id) {
                        Ok(pos) => {
                            assert_eq!(pos, s.queued() - 1, "返す待ち位置は末尾");
                            t.accepted += 1;
                        }
                        Err(AdmitError::Duplicate(d)) => {
                            assert_eq!(d, id);
                            assert!(
                                s.slot_of(id).is_some() || s.position_of(id).is_some(),
                                "拒否した id は追跡中"
                            );
                            t.rejected_duplicate += 1;
                        }
                    }
                }
                4..=6 => {
                    let p = s.plan_step();
                    if let Some(a) = p.prefill {
                        t.started += 1;
                        assert_eq!(s.slot_of(a.id), Some(a.slot));
                        assert!(
                            p.decode.iter().all(|d| d.id != a.id),
                            "prefill 中の 1 本は decode に入れない"
                        );
                    }
                    assert!(p.decode.len() <= max, "max={max} step={step}");
                    assert!(p.decode.windows(2).all(|w| w[0].slot < w[1].slot));
                    t.peak_active = t.peak_active.max(s.active());
                }
                7 | 8 => {
                    let id = rnd(12);
                    let c = s.cancel(id);
                    match (c.queued, c.active) {
                        (false, true) => t.cancelled_active += 1,
                        (true, false) => t.cancelled_queued += 1,
                        (false, false) => {}
                        (true, true) => panic!("二重追跡 step={step}"),
                    }
                }
                _ => {
                    let id = rnd(12);
                    if s.complete(id) {
                        t.completed += 1;
                    }
                }
            }
            t.check(&s, &format!("max={max} step={step}"));
            assert!(s.active() <= max);
        }
    }
}
