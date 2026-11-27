//! task 1674: serve-flash 連続バッチング用スロットスケジューラ
//! (`src/flash_batch.rs`) の公平性・バッチ上限・キャンセル境界試験。
//!
//! `tests/flash_batch_edge_1606.rs` と同じく bin クレートの実ファイルを
//! `#[path]` で取り込み、実装そのものを叩く。src/ は変更しない。
//!
//! 固定する契約 (batch_size = 1, 2, 4, 8 の全水準):
//!
//! 1. 受付は FIFO。prefill に上がる順は受付順と完全に一致し、1 本も
//!    飛ばさない・追い越さない。decode 列はスロット番号の昇順で、幅は
//!    max_batch を超えない。
//! 2. スロットが埋まっている間は prefill が止まり、queue は伸びるだけで
//!    取りこぼしも拒否もされない (受付は queue 満杯という概念を持たない)。
//!    空きが出た step で FIFO 先頭が必ず上がる = 枯渇しない。
//! 3. 実行中の `cancel` は即座にスロットを空け、他のリクエストのスロットを
//!    動かさず、次の `plan_step` で FIFO 先頭がその番号に入る。
//! 4. queue 中の `cancel` は相対順を保って抜くだけで、後続の prefill 順を
//!    崩さない。
//! 5. 二重受付は queue 満杯の境界でも状態を変えずに拒否する。
//! 6. どの水準でも `check_invariants` が常に成り立ち、peak_active は
//!    max_batch を超えない。
//!
//! 数値経路 (decode の出力) には触れない。ここで見るのは並び順と
//! スロット割り当てだけ。

#[path = "../src/flash_batch.rs"]
mod flash_batch;

use flash_batch::{AdmitError, BatchScheduler, CancelOutcome, SlotAssign, MAX_BATCH};

/// 公平性試験で使う全水準。
const LEVELS: [usize; 4] = [1, 2, 4, 8];

#[test]
fn batch_cap_matrix_keeps_decode_sorted_and_bounded() {
    for &max in &LEVELS {
        let mut s = BatchScheduler::new(max);
        assert_eq!(s.max_batch(), max, "水位 max={max}");

        let total = 32u64;
        for id in 0..total {
            assert_eq!(s.admit(id), Ok(id as usize), "max={max} id={id}");
        }
        assert_eq!(s.queued(), total as usize, "max={max}");
        assert_eq!(s.active(), 0, "max={max}");

        // 第 1 段: 完了させずに回す。prefill は max 本で止まり、
        // それ以上 queue から抜かない。
        let mut prefilled = Vec::new();
        for step in 0..(total as usize * 2) {
            let p = s.plan_step();
            if let Some(a) = p.prefill {
                assert_eq!(s.slot_of(a.id), Some(a.slot), "max={max} step={step}");
                prefilled.push(a.id);
            }
            assert!(p.decode.len() <= max, "max={max} step={step}");
            assert!(
                p.decode.windows(2).all(|w| w[0].slot < w[1].slot),
                "max={max} step={step} decode がスロット昇順でない"
            );
            if let Some(a) = p.prefill {
                assert!(
                    p.decode.iter().all(|d| d.id != a.id),
                    "max={max} step={step} prefill 中が decode に混ざった"
                );
            }
            s.check_invariants()
                .unwrap_or_else(|e| panic!("max={max} step={step}: {e}"));
        }
        assert_eq!(
            prefilled,
            (0..max as u64).collect::<Vec<_>>(),
            "max={max} 満杯までは受付順"
        );
        assert_eq!(s.active(), max, "max={max}");
        assert_eq!(s.stats().peak_active, max, "max={max}");
        assert_eq!(s.queued(), total as usize - max, "max={max}");

        // 第 2 段: 1 本完了させるごとに 1 本 prefill。残りも受付順に流れる。
        let mut running: Vec<u64> = (0..max as u64).collect();
        let mut rest = Vec::new();
        while rest.len() < total as usize - max {
            let old = running.remove(0);
            assert!(s.complete(old), "max={max} id={old}");
            let p = s.plan_step();
            if let Some(a) = p.prefill {
                assert_eq!(
                    a.slot,
                    s.slot_of(a.id).unwrap(),
                    "max={max} prefill 直後に slot が一致"
                );
                rest.push(a.id);
                running.push(a.id);
            }
            s.check_invariants()
                .unwrap_or_else(|e| panic!("max={max} 第 2 段: {e}"));
        }
        assert_eq!(
            rest,
            (max as u64..total).collect::<Vec<_>>(),
            "max={max} 残りも受付順"
        );
        assert_eq!(s.stats().started, total, "max={max} 全件 prefill 済み");
        assert_eq!(s.stats().accepted, total, "max={max}");
        assert_eq!(s.stats().rejected_duplicate, 0, "max={max}");
        assert_eq!(s.queued(), 0, "max={max} queue は空");
        assert_eq!(s.active(), max, "max={max}");
        assert!(s.stats().peak_active <= max, "max={max} peak 上限");
    }
}

#[test]
fn batch_size_one_is_strictly_sequential() {
    let mut s = BatchScheduler::new(1);
    assert_eq!(s.max_batch(), 1);
    for id in 0..4u64 {
        s.admit(id).unwrap();
    }

    // 1 step = prefill 1 本のみ。decode は空。queue は 1 本ずつ減る。
    let p = s.plan_step();
    assert_eq!(p.prefill, Some(SlotAssign { id: 0, slot: 0 }));
    assert!(p.decode.is_empty());
    assert_eq!(s.queued(), 3);

    // 埋まっている間は prefill が止まり、decode はその 1 本だけ。
    let q = s.plan_step();
    assert_eq!(q.prefill, None);
    assert_eq!(q.decode, vec![SlotAssign { id: 0, slot: 0 }]);
    assert_eq!(s.queued(), 3);

    // 完了させると次の FIFO 先頭が同じスロット 0 に入る。
    assert!(s.complete(0));
    let r = s.plan_step();
    assert_eq!(r.prefill, Some(SlotAssign { id: 1, slot: 0 }));
    assert!(r.decode.is_empty());
    assert_eq!(s.active(), 1);
    assert!(s.check_invariants().is_ok());
}

#[test]
fn fifo_fairness_no_request_starves_under_completion_cycle() {
    // max=4 で 12 本を完走させる。prefill 順が受付順と一致し、追い越しが無い。
    let mut s = BatchScheduler::new(4);
    let ids: Vec<u64> = (100..112).collect();
    for (pos, id) in ids.iter().enumerate() {
        assert_eq!(s.admit(*id), Ok(pos), "id={id}");
    }

    let mut started = Vec::new();
    let mut running: Vec<u64> = Vec::new();
    while started.len() < ids.len() {
        let p = s.plan_step();
        if let Some(a) = p.prefill {
            started.push(a.id);
            running.push(a.id);
        }
        // いま走っている中で最も古い 1 本を完了させる (定常状態の模擬)。
        if !running.is_empty() {
            let old = running.remove(0);
            assert!(s.complete(old), "id={old}");
        }
        s.check_invariants().unwrap_or_else(|e| panic!("{e}"));
    }
    assert_eq!(started, ids, "prefill 順 = 受付順 (追い越しなし)");
    assert!(s.stats().peak_active <= 4, "peak 上限");
    while let Some(old) = running.first().copied() {
        running.remove(0);
        assert!(s.complete(old), "id={old}");
    }
    assert!(s.is_idle());
    assert_eq!(s.stats().accepted, ids.len() as u64);
    assert_eq!(s.stats().completed, ids.len() as u64);
}

#[test]
fn queue_full_boundary_blocks_prefill_but_never_rejects_admit() {
    for &max in &LEVELS {
        let mut s = BatchScheduler::new(max);
        // まず max 本を走らせて満杯にする。
        for id in 0..max as u64 {
            s.admit(id).unwrap();
            s.plan_step();
        }
        assert_eq!(s.active(), max, "max={max}");
        let full = s.plan_step();
        assert_eq!(full.prefill, None, "max={max} 満杯で prefill は止まる");
        assert_eq!(full.decode.len(), max, "max={max}");

        // 満杯でも受付は成功し、待ち位置は 0 から詰まる。
        let extra = max as u64 + 3;
        for i in 0..extra {
            assert_eq!(
                s.admit(1000 + i),
                Ok(i as usize),
                "max={max} queue は伸びるだけ"
            );
        }
        assert_eq!(s.queued(), extra as usize, "max={max}");
        // 満杯中の step では queue が減らない。
        let still_full = s.plan_step();
        assert_eq!(still_full.prefill, None, "max={max}");
        assert_eq!(s.queued(), extra as usize, "max={max} 満杯中は queue が減らない");

        // queue 末尾 id の二重受付も拒否され、状態は変わらない。
        let dup_id = 1000 + extra - 1;
        let before = (s.active(), s.queued(), s.stats().accepted);
        assert_eq!(s.admit(dup_id), Err(AdmitError::Duplicate(dup_id)));
        assert_eq!(
            (s.active(), s.queued(), s.stats().accepted),
            before,
            "max={max} 拒否で状態が動いた"
        );
        assert_eq!(s.stats().rejected_duplicate, 1, "max={max}");

        // 1 本完了させると、その step で FIFO 先頭が空きスロットに入る。
        assert!(s.complete(0), "max={max}");
        let resume = s.plan_step();
        let a = resume.prefill.expect("空きが出たら prefill が再開する");
        assert_eq!(a.id, 1000, "max={max} FIFO 先頭が入る");
        assert_eq!(a.slot, 0, "max={max} 空いた最小番号を使う");
        assert_eq!(s.queued(), extra as usize - 1, "max={max}");
        assert!(s.check_invariants().is_ok(), "max={max}");
    }
}

#[test]
fn mid_run_cancel_frees_slot_and_preserves_other_assignments() {
    for &max in &LEVELS {
        let mut s = BatchScheduler::new(max);
        let total = (max as u64) * 3;
        for id in 0..total {
            s.admit(id).unwrap();
        }
        for _ in 0..max {
            s.plan_step();
        }
        assert_eq!(s.active(), max, "max={max}");

        // 中間スロット (max/2) を実行中にキャンセルする。
        let victim = (max / 2) as u64;
        let victim_slot = s.slot_of(victim).expect("実行中のはず");
        let others: Vec<(u64, usize)> = (0..max as u64)
            .filter(|id| *id != victim)
            .map(|id| (id, s.slot_of(id).unwrap()))
            .collect();

        assert_eq!(
            s.cancel(victim),
            CancelOutcome {
                queued: false,
                active: true
            },
            "max={max}"
        );
        assert_eq!(s.active(), max - 1, "max={max}");
        // 他のリクエストのスロットは一切動かない。
        for (id, slot) in &others {
            assert_eq!(s.slot_of(*id), Some(*slot), "max={max} id={id}");
        }

        // 次の step: 空いた番号に FIFO 先頭 (victim の次に古い) が入る。
        let p = s.plan_step();
        assert_eq!(
            p.prefill,
            Some(SlotAssign {
                id: max as u64,
                slot: victim_slot
            }),
            "max={max}"
        );
        assert_eq!(s.active(), max, "max={max} 満杯に戻る");
        assert_eq!(s.stats().cancelled_active, 1, "max={max}");
        assert!(s.check_invariants().is_ok(), "max={max}");
    }
}

#[test]
fn mid_run_queue_cancel_does_not_reorder_remaining_prefills() {
    for &max in &LEVELS {
        let mut s = BatchScheduler::new(max);
        let total = (max as u64) * 4 + 4;
        for id in 0..total {
            s.admit(id).unwrap();
        }
        for _ in 0..max {
            s.plan_step();
        }

        // queue の真ん中を 2 本抜く。
        let a = max as u64 + 1;
        let b = max as u64 + 3;
        assert_eq!(
            s.cancel(a),
            CancelOutcome {
                queued: true,
                active: false
            },
            "max={max}"
        );
        assert_eq!(
            s.cancel(b),
            CancelOutcome {
                queued: true,
                active: false
            },
            "max={max}"
        );
        // 残りの相対順は受付順のまま、位置は詰まる。
        assert_eq!(s.position_of(max as u64), Some(0), "max={max}");
        assert_eq!(s.position_of(a), None, "max={max}");
        assert_eq!(s.position_of(max as u64 + 2), Some(1), "max={max}");
        assert_eq!(s.position_of(b), None, "max={max}");
        assert_eq!(s.position_of(max as u64 + 4), Some(2), "max={max}");

        // 以降の prefill 順は抜いた 2 本を除いた受付順。
        let want: Vec<u64> = (max as u64..total)
            .filter(|id| *id != a && *id != b)
            .collect();
        let mut running: Vec<u64> = (0..max as u64).collect();
        let mut got = Vec::new();
        while got.len() < want.len() {
            let old = running.remove(0);
            assert!(s.complete(old));
            if let Some(x) = s.plan_step().prefill {
                got.push(x.id);
                running.push(x.id);
            }
            s.check_invariants()
                .unwrap_or_else(|e| panic!("max={max}: {e}"));
        }
        assert_eq!(got, want, "max={max} 相対順が崩れた");
        assert_eq!(s.stats().cancelled_queued, 2, "max={max}");
        assert_eq!(s.queued(), 0, "max={max}");
    }
}

#[test]
fn cancel_every_active_request_drains_to_idle_and_reuses_slots() {
    for &max in &LEVELS {
        let mut s = BatchScheduler::new(max);
        for id in 0..(max as u64 * 2) {
            s.admit(id).unwrap();
        }
        for _ in 0..max {
            s.plan_step();
        }
        assert_eq!(s.active(), max, "max={max}");

        // 実行中を全部キャンセル → 空スロットを FIFO 順に埋め直す。
        for id in 0..max as u64 {
            assert!(s.cancel(id).active, "max={max} id={id}");
        }
        assert_eq!(s.active(), 0, "max={max}");
        assert_eq!(s.stats().cancelled_active, max as u64, "max={max}");
        assert!(s.check_invariants().is_ok(), "max={max}");

        let mut got = Vec::new();
        for _ in 0..max {
            if let Some(a) = s.plan_step().prefill {
                got.push((a.id, a.slot));
            }
        }
        let want: Vec<(u64, usize)> = (0..max)
            .map(|slot| (max as u64 + slot as u64, slot))
            .collect();
        assert_eq!(got, want, "max={max} 空き番号の小さい順に FIFO");
        assert_eq!(s.queued(), 0, "max={max}");
        assert!(s.check_invariants().is_ok(), "max={max}");
    }
}

#[test]
fn duplicate_rejection_at_and_above_cap_is_state_preserving() {
    for &max in &LEVELS {
        let mut s = BatchScheduler::new(max);
        for id in 0..max as u64 {
            s.admit(id).unwrap();
            s.plan_step();
        }
        // 満杯: 実行中 id の再受付は拒否され、状態は動かない。
        for id in 0..max as u64 {
            let before = (s.active(), s.queued(), s.stats());
            assert_eq!(s.admit(id), Err(AdmitError::Duplicate(id)), "max={max}");
            let after = (s.active(), s.queued(), s.stats());
            assert_eq!((after.0, after.1), (before.0, before.1), "max={max}");
            assert_eq!(after.2.accepted, before.2.accepted, "max={max}");
            assert_eq!(
                after.2.rejected_duplicate,
                before.2.rejected_duplicate + 1,
                "max={max}"
            );
        }
        assert!(s.check_invariants().is_ok(), "max={max}");
    }

    // 上限を超える max_batch 指定は MAX_BATCH に丸まり、そこでも同じ境界。
    let mut hi = BatchScheduler::new(MAX_BATCH + 64);
    assert_eq!(hi.max_batch(), MAX_BATCH);
    for id in 0..MAX_BATCH as u64 {
        hi.admit(id).unwrap();
        hi.plan_step();
    }
    assert_eq!(hi.active(), MAX_BATCH);
    assert_eq!(hi.admit(0), Err(AdmitError::Duplicate(0)));
    assert_eq!(hi.plan_step().prefill, None, "MAX_BATCH で満杯");
    assert!(hi.check_invariants().is_ok());
}
