// Task 6600: WebGPU fused lm_head + top-K vocabulary projection, decode
// readback/reduction optimization.
//
// Covers (CPU-only, no GPU required):
//   * the emitted fused lm_head + top-K kernel (`buildLmHeadFusedTopkWgsl`):
//     the packed `vec4<f32>` reduction bank (`redv`, 256 vec4 = 1024 f32 =
//     4 KiB, byte-identical footprint to the old scalar bank), the single
//     barrier-separated vec4 merge tree, the single-pass per-workgroup top-K
//     insertion that replaced the per-rank selection-sort rescan, and the
//     once-per-pass `pen_mask` word load;
//   * workgroup memory <= 16 KiB and storage bindings <= 8 for every quant kind
//     (Q4_K / Q5_K / Q6_K / Q8_0 / F32) x subgroup / f16 / topK profile, with
//     `lintWgslHygiene` clean;
//   * the shipping defaults: the engine-side builder default is barrier-only +
//     f32 staging (no `enable subgroups`, no `enable f16`) and
//     `pages/game_wasm_worker.mjs` still pins
//     `{ disableSubgroups: true, disableShaderF16: true }`;
//   * numerical parity of the rewritten top-K tail: the new single-pass
//     insertion is bit-identical to the old selection sort over the 64 staged
//     candidates (ties, sentinel rows, NaN, K = 1..8);
//   * greedy argmax parity (`jsGreedyArgmax`) and top-K ranking / tie-breaking
//     (`jsTopkCandGroups`, `jsParallelTopkCand`) against a brute-force sort of
//     the full vocabulary, including non-multiple-of-64 tail rows and the large
//     151k-248k vocabularies the fused kernel targets.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
  buildLmHeadFusedTopkWgsl,
  buildTopkCandWgsl,
  buildGreedyArgmaxWgsl,
  jsGreedyArgmax,
  jsTopkCandGroups,
  jsParallelTopkCand,
  jsLmHeadCandidates,
  jsLmHeadTopkFused,
  applyRepeatPenaltyInPlace,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  LMHEAD_ROWS_PER_WG,
} from './game_webgpu_engine.mjs';

const KINDS = ['q4k', 'q5k', 'q6k', 'q8_0', 'f32'];
// The sentinel as it reads back out of a Float32Array (-1e30 is not exactly
// representable in f32, so `=== -1e30` would be a false failure).
const SENT = new Float32Array([-1e30])[0];

// ---------------------------------------------------------------------------
// Helpers: deterministic RNG + brute-force references.
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Full-vocabulary brute force in the exact (value desc, id asc) total order.
// NaN never compares greater; values <= -1e30 read as empty slots.
function bruteTopK(logits, k) {
  const idx = [];
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (!(v > -1e30)) continue;
    idx.push(i);
  }
  idx.sort((a, b) => {
    const va = logits[a];
    const vb = logits[b];
    if (va !== vb) return vb > va ? 1 : -1;
    return a - b;
  });
  return idx.slice(0, k).map((i) => ({ id: i, v: logits[i] }));
}

// Old tail: per-rank selection sort over the 64 staged candidates, blanking the
// winner with the -1e31 sentinel. Kept here purely as the parity oracle.
function topkSelectionSort(candIds, candVals, K) {
  const vals = Array.from(candVals);
  const ids = Array.from(candIds, (v) => v >>> 0);
  const outV = [];
  const outI = [];
  for (let kk = 0; kk < K; kk++) {
    let bestv = -1e30;
    let besti = 0;
    let bestq = 0;
    for (let q = 0; q < 64; q++) {
      const cv = vals[q];
      const ci = ids[q];
      if (cv > bestv || (cv === bestv && ci < besti)) {
        bestv = cv;
        besti = ci;
        bestq = q;
      }
    }
    outV.push(bestv);
    outI.push(besti);
    vals[bestq] = -1e31;
  }
  return { ids: outI, vals: outV };
}

// New tail: single-pass K-deep insertion, exactly the emitted WGSL.
function topkInsertion(candIds, candVals, K) {
  const bv = new Array(K).fill(-1e30);
  const bi = new Array(K).fill(0);
  for (let q = 0; q < 64; q++) {
    const cv = candVals[q];
    const ci = candIds[q] >>> 0;
    if (cv <= -1e30) continue;
    if (cv > bv[K - 1] || (cv === bv[K - 1] && ci < bi[K - 1])) {
      let pos = K - 1;
      for (let kj = K - 1; kj > 0; kj--) {
        if (cv > bv[kj - 1] || (cv === bv[kj - 1] && ci < bi[kj - 1])) {
          bv[kj] = bv[kj - 1];
          bi[kj] = bi[kj - 1];
          pos = kj - 1;
        } else {
          break;
        }
      }
      bv[pos] = cv;
      bi[pos] = ci;
    }
  }
  return { ids: bi, vals: bv };
}

// ---------------------------------------------------------------------------
// 1. The rewritten top-K tail is bit-identical to the old selection sort.
// ---------------------------------------------------------------------------
test('6600: single-pass top-K insertion matches the old selection sort exactly', () => {
  const rng = mulberry32(0x6600);
  for (let trial = 0; trial < 200; trial++) {
    const ids = new Uint32Array(64);
    const vals = new Float32Array(64);
    // A tiny value alphabet forces frequent exact ties; the id order is
    // scrambled so the id-asc tie-break actually has work to do.
    for (let q = 0; q < 64; q++) {
      ids[q] = Math.floor(rng() * 248320);
      const r = rng();
      vals[q] = r < 0.1 ? -1e30 : r < 0.14 ? NaN : Math.floor(rng() * 5) - 2;
    }
    for (let K = 1; K <= 8; K++) {
      const a = topkSelectionSort(ids, vals, K);
      const b = topkInsertion(ids, vals, K);
      assert.deepEqual(b.ids, a.ids, `trial=${trial} K=${K}: ids diverged`);
      for (let k = 0; k < K; k++) {
        assert.ok(
          b.vals[k] === a.vals[k] || (Number.isNaN(b.vals[k]) && Number.isNaN(a.vals[k])),
          `trial=${trial} K=${K} slot=${k}: vals diverged`,
        );
      }
    }
  }
  // Degenerate blocks: all sentinels, and a single real candidate.
  const allSent = { ids: new Uint32Array(64), vals: new Float32Array(64).fill(-1e30) };
  for (let K = 1; K <= 8; K++) {
    assert.deepEqual(topkInsertion(allSent.ids, allSent.vals, K), topkSelectionSort(allSent.ids, allSent.vals, K));
  }
  const one = { ids: new Uint32Array(64), vals: new Float32Array(64).fill(-1e30) };
  one.ids[37] = 1234;
  one.vals[37] = 7.5;
  for (let K = 1; K <= 8; K++) {
    const r = topkInsertion(one.ids, one.vals, K);
    assert.equal(r.ids[0], 1234, `K=${K}: single candidate id`);
    assert.equal(r.vals[0], 7.5, `K=${K}: single candidate value`);
    for (let k = 1; k < K; k++) {
      assert.equal(r.ids[k], 0, `K=${K} slot=${k}: padded id`);
      assert.equal(r.vals[k], -1e30, `K=${K} slot=${k}: padded sentinel`);
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Emitted WGSL: packed vec4 reduction + single-pass top-K tail.
// ---------------------------------------------------------------------------
test('6600: fused kernel packs the reduction bank and scans candidates once', () => {
  for (const kind of KINDS) {
    const src = buildLmHeadFusedTopkWgsl(kind);
    const tag = kind;
    // Packed vec4 bank: same 4 KiB footprint, no scalar red[] left behind.
    assert.match(src, /var<workgroup> redv: array<vec4<f32>, 256>;/, `${tag}: packed bank`);
    assert.ok(!/\bred\[/.test(src), `${tag}: scalar red bank must be gone`);
    // One barrier-separated vec4 merge tree per pass, no per-row scalar lines.
    assert.equal(
      (src.match(/redv\[ry \* 32u \+ tid\] = redv\[ry \* 32u \+ tid\] \+ redv\[ry \* 32u \+ tid \+ s\];/g) || [])
        .length,
      2,
      `${tag}: one vec4 tree line per pass`,
    );
    // Both passes load their single pen_mask word once, not once per row.
    assert.equal((src.match(/let mw = atomicLoad\(&pen_mask\[/g) || []).length, 2, `${tag}: pen_mask loads`);
    assert.match(src, /let mw = atomicLoad\(&pen_mask\[0u\]\);/, `${tag}: pass-0 mask word`);
    assert.match(src, /let mw = atomicLoad\(&pen_mask\[1u\]\);/, `${tag}: pass-1 mask word`);
    // Single-pass top-K: one candidate scan, no selection-sort rescan / sentinel
    // store. `cand_v[q]` is read exactly once, and the winner is never blanked.
    assert.equal((src.match(/cand_v\[q\]/g) || []).length, 1, `${tag}: candidates scanned once`);
    assert.equal((src.match(/cand_i\[q\]/g) || []).length, 1, `${tag}: candidate ids scanned once`);
    assert.ok(!/bestq/.test(src), `${tag}: selection-sort winner tracking must be gone`);
    assert.ok(!/-1e31/.test(src), `${tag}: sentinel blanking must be gone`);
    assert.match(src, /for \(var q: u32 = 0u; q < 64u; q = q \+ 1u\)/, `${tag}: single candidate loop`);
    assert.match(src, /if \(cv <= -1e30\) \{ continue; \}/, `${tag}: sentinel rows skipped`);
    // Budget + hygiene at the shipping default.
    assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: smem ${sumWorkgroupBytes(src)}`);
    assert.ok(countStorageBindings(src) <= 8, `${tag}: bindings ${countStorageBindings(src)}`);
    assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
  }
});

test('6600: kernel shape + budget hold across subgroup / f16 / topK profiles', () => {
  const profiles = [
    { label: 'default', opts: {} },
    { label: 'sg16', opts: { subgroups: true, subgroupSize: 16 } },
    { label: 'sg32', opts: { subgroups: true, subgroupSize: 32 } },
    { label: 'f16', opts: { shaderF16: true } },
    { label: 'sg32+f16', opts: { subgroups: true, subgroupSize: 32, shaderF16: true } },
  ];
  for (const kind of KINDS) {
    for (const p of profiles) {
      for (let topK = 1; topK <= 8; topK++) {
        const src = buildLmHeadFusedTopkWgsl(kind, { ...p.opts, topK });
        const tag = `${kind}/${p.label}/K=${topK}`;
        assert.deepEqual(lintWgslHygiene(src), [], `${tag}: ${JSON.stringify(lintWgslHygiene(src))}`);
        assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: smem ${sumWorkgroupBytes(src)}`);
        assert.ok(countStorageBindings(src) <= 8, `${tag}: bindings ${countStorageBindings(src)}`);
        assert.match(src, new RegExp(`var bv: array<f32, ${topK}>;`), `${tag}: rank array`);
        assert.match(src, new RegExp(`var bi: array<u32, ${topK}>;`), `${tag}: id array`);
        assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
      }
    }
  }
  // The builder still rejects out-of-range K.
  assert.throws(() => buildLmHeadFusedTopkWgsl('q4k', { topK: 0 }), RangeError);
  assert.throws(() => buildLmHeadFusedTopkWgsl('q4k', { topK: 9 }), RangeError);
});

test('6600: shipping defaults keep subgroups and shader-f16 disabled', () => {
  // Engine-side default: barrier-only tree, f32 activation staging.
  for (const kind of KINDS) {
    const src = buildLmHeadFusedTopkWgsl(kind);
    assert.ok(!/enable subgroups/.test(src), `${kind}: default must not enable subgroups`);
    assert.ok(!/enable f16/.test(src), `${kind}: default must not enable f16`);
    assert.match(src, /var<workgroup> x_smem: array<f32, 2048>;/, `${kind}: default staging is f32`);
    assert.match(src, /for \(var s: u32 = 16u; s > 0u; s = s >> 1u\)/, `${kind}: barrier tree`);
  }
  // Worker-side shipping options are untouched by this task.
  const worker = readFileSync(new URL('./game_wasm_worker.mjs', import.meta.url), 'utf8');
  assert.match(worker, /disableSubgroups: true,/, 'worker: disableSubgroups default');
  assert.match(worker, /disableShaderF16: true,/, 'worker: disableShaderF16 default');
});

// ---------------------------------------------------------------------------
// 3. Greedy argmax parity + tie-breaking.
// ---------------------------------------------------------------------------
test('6600: jsGreedyArgmax matches a full-vocabulary argmax, lowest id on ties', () => {
  const rng = mulberry32(0x6601);
  for (const vocab of [1, 7, 63, 64, 65, 127, 1000, 4096]) {
    const logits = Float32Array.from({ length: vocab }, () => Math.floor(rng() * 7) - 3);
    const cand = jsLmHeadCandidates(logits, 0, vocab, { rowsPerWg: LMHEAD_ROWS_PER_WG, candPerWg: 2 });
    const got = jsGreedyArgmax(cand.ids, cand.vals);
    const ref = bruteTopK(logits, 1)[0];
    assert.equal(got.id, ref.id, `vocab=${vocab}: argmax id`);
    assert.equal(got.val, ref.v, `vocab=${vocab}: argmax value`);
  }
  // Explicit global tie: the lowest id must win even across blocks.
  const logits = new Float32Array(200).fill(-5);
  logits[3] = 9;
  logits[130] = 9;
  logits[199] = 9;
  const cand = jsLmHeadCandidates(logits, 0, 200, { rowsPerWg: 64, candPerWg: 2 });
  assert.equal(jsGreedyArgmax(cand.ids, cand.vals).id, 3, 'cross-block tie -> lowest id');
  // Sentinel-only / empty candidate buffer never produces a real token.
  const empty = jsGreedyArgmax([0, 0], [-1e30, -1e30]);
  assert.equal(empty.id, 0);
  assert.equal(empty.val, -1e30);
  // NaN candidates never win.
  const nanIds = [0, 1, 2];
  const nanVals = [NaN, 4, NaN];
  assert.equal(jsGreedyArgmax(nanIds, nanVals).id, 1, 'NaN ignored');
});

// ---------------------------------------------------------------------------
// 4. Top-K ranking / tie-breaking across the two-stage merge.
// ---------------------------------------------------------------------------
test('6600: jsParallelTopkCand ranking and tie-breaks match brute force', () => {
  const rng = mulberry32(0x6602);
  for (const n of [1, 2, 5, 64, 512, 1000]) {
    const ids = new Uint32Array(n);
    const vals = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      ids[i] = (i * 37) % Math.max(1, n);
      vals[i] = Math.floor(rng() * 5) - 2; // heavy ties
    }
    for (const K of [1, 2, 4, 8]) {
      const got = jsParallelTopkCand(ids, vals, K);
      // Brute force over the candidate buffer itself.
      const order = Array.from({ length: n }, (_, i) => i)
        .filter((i) => vals[i] > -1e30)
        .sort((a, b) => (vals[b] - vals[a]) || (ids[a] - ids[b]));
      const want = order.slice(0, K).map((i) => ({ id: ids[i], v: vals[i] }));
      for (let k = 0; k < K; k++) {
        if (k < want.length) {
          assert.equal(got.ids[k], want[k].id, `n=${n} K=${K} slot=${k}: id`);
          assert.equal(got.vals[k], want[k].v, `n=${n} K=${K} slot=${k}: val`);
        } else {
          assert.equal(got.ids[k], 0, `n=${n} K=${K} slot=${k}: padded id`);
          assert.equal(got.vals[k], SENT, `n=${n} K=${K} slot=${k}: padded sentinel`);
        }
      }
    }
  }
  // numGroups > 1 keeps each contiguous group's top-K independently.
  const ids = Uint32Array.from([5, 1, 9, 3, 7, 2, 8, 4]);
  const vals = Float32Array.from([1, 9, 2, 8, 3, 7, 4, 6]);
  const grouped = jsTopkCandGroups(ids, vals, 2, 2);
  // chunk = ceil(8 / 2) = 4: group 0 (idx 0..3) -> (9@1, 8@3); group 1
  // (idx 4..7) -> (7@2, 6@4). Each group is ranked independently.
  assert.deepEqual(Array.from(grouped.ids), [1, 3, 2, 4]);
  assert.deepEqual(Array.from(grouped.vals), [9, 8, 7, 6]);
});

// ---------------------------------------------------------------------------
// 5. Non-multiple-of-64 vocabulary tails + large vocabularies.
// ---------------------------------------------------------------------------
test('6600: per-block candidates cover every row exactly once incl. tail rows', () => {
  for (const vocab of [1, 63, 64, 65, 127, 129, 1000, 151935]) {
    const logits = Float32Array.from({ length: vocab }, (_, i) => ((i * 13) % 29) - 14 + i * 1e-5);
    const cand = jsLmHeadCandidates(logits, 0, vocab, { rowsPerWg: 64, candPerWg: 2 });
    const seen = new Set(cand.ids);
    assert.equal(seen.size, cand.ids.length, `vocab=${vocab}: duplicate candidate ids`);
    const blocks = Math.ceil(vocab / 64);
    let wantCount = 0;
    for (let b = 0; b < blocks; b++) wantCount += Math.min(2, Math.min(vocab, (b + 1) * 64) - b * 64);
    assert.equal(cand.ids.length, wantCount, `vocab=${vocab}: candidate count`);
    for (const id of cand.ids) assert.ok(id >= 0 && id < vocab, `vocab=${vocab}: id ${id} in range`);
    // The tail block's candidates are still its true top rows.
    const lastStart = (blocks - 1) * 64;
    const tail = bruteTopK(logits.subarray(lastStart, vocab), 2).map((r) => r.id + lastStart);
    const gotTail = cand.ids.slice(-Math.min(2, vocab - lastStart));
    assert.deepEqual(gotTail, tail, `vocab=${vocab}: tail block top rows`);
  }
});

test('6600: 151k-248k vocab fused top-2 equals the full-vocabulary reference', () => {
  for (const vocab of [151935, 248319]) {
    const logits = Float32Array.from({ length: vocab }, (_, i) => Math.sin(i * 0.0007) * 3 + (i % 61) * 1e-4);
    // Exact tie at the top, one in each half: the id-asc rule must survive the
    // two-stage merge and the non-multiple-of-64 tail.
    logits[Math.floor(vocab / 3)] = 9.25;
    logits[vocab - 2] = 9.25;
    const history = [1, 5, 5];
    const penalty = 1.0;
    const pen = applyRepeatPenaltyInPlace(Float32Array.from(logits), history, penalty);
    const ref = bruteTopK(pen, 2);
    // Stage 1: per-workgroup top-2 over the fused lm_head. Stage 2: the
    // 256-group topk_cand merge (the shipping 512-entry telemetry layout).
    const fused = jsLmHeadTopkFused(logits, history, penalty, {
      rowsPerWg: 64,
      candPerWg: 2,
      numGroups: 256,
      chunks: [
        { rowStart: 0, rows: vocab },
      ],
    });
    assert.equal(fused.ids.length, 512, `vocab=${vocab}: 256 groups x top-2`);
    // Final readback: one 256-lane global merge over the 512 candidates.
    const merged = jsParallelTopkCand(fused.ids, fused.vals, 2);
    for (let k = 0; k < 2; k++) {
      assert.equal(merged.ids[k], ref[k].id, `vocab=${vocab} top-${k + 1}: id`);
      assert.ok(Math.abs(merged.vals[k] - ref[k].v) <= 1e-5, `vocab=${vocab} top-${k + 1}: val`);
    }
    // Greedy decode reads back 4 bytes: the same winner from the same buffer.
    assert.equal(jsGreedyArgmax(fused.ids, fused.vals).id, ref[0].id, `vocab=${vocab}: greedy id`);
  }
});

// ---------------------------------------------------------------------------
// 6. Merge kernels stay lint-clean and within budget.
// ---------------------------------------------------------------------------
test('6600: topk_cand and greedy_argmax kernels stay lint-clean within budget', () => {
  for (let K = 1; K <= 8; K++) {
    const src = buildTopkCandWgsl({ topK: K });
    assert.deepEqual(lintWgslHygiene(src), [], `topk_cand K=${K}: ${JSON.stringify(lintWgslHygiene(src))}`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `topk_cand K=${K}: smem ${sumWorkgroupBytes(src)}`);
    assert.ok(countStorageBindings(src) <= 8, `topk_cand K=${K}: bindings`);
  }
  const greedy = buildGreedyArgmaxWgsl();
  assert.deepEqual(lintWgslHygiene(greedy), [], `greedy_argmax: ${JSON.stringify(lintWgslHygiene(greedy))}`);
  assert.ok(sumWorkgroupBytes(greedy) <= 16 * 1024, `greedy_argmax: smem ${sumWorkgroupBytes(greedy)}`);
  assert.ok(countStorageBindings(greedy) <= 8, 'greedy_argmax: bindings');
});
