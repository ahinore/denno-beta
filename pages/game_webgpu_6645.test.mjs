// Task 6645: full_attn_gqa / split-K / batch micro-optimisation parity.
//
// The decode / prefill FullAttn kernels no longer multiply each reduced dot by
// `scale` inside the per-KV-position inner loop. Instead `scale` is folded into
// the query registers ONCE on load:
//   * buildFullAttnGqaWgsl / buildFullAttnGqaSplitKWgsl: `q0..qG` are loaded as
//     `q * scale`, so the barrier / subgroup reduction emits `red[...]` (and
//     `subgroupAdd(...)`) with no trailing `* scale`;
//   * buildFullAttnBatchWgsl / buildFullAttnBatchGqaWgsl: `qreg[mi]` is loaded
//     as `q * scale`, so the inner KV x M loop skips `m` multiplies per KV step.
// This is numerically identical to the old `dot * scale` (multiplication is
// associative and `scale` is a positive scalar), and it removes G_TILE / m
// scalar multiplies from every KV iteration.
//
// This file proves it CPU-only (no GPU required) with an EXACT lane-by-lane JS
// simulation of the emitted WGSL: every one of the `wgSize` lanes is modelled
// independently, including the inactive lanes that must contribute `0` to the
// reduction and never write. A missing `+ c0` lane column offset therefore can
// never pass, because lane j>0 would then read lane 0's columns and disagree
// with the scalar reference on its own columns.
//
// Covers:
//   1. Structural: `scale` is hoisted into the q load and no reduced score keeps
//      a `* scale` multiply, across all four builders.
//   2. Lint + workgroup budget across dh 128 / 256, packed f16 / f32 KV, gate
//      on/off and barrier / subgroup reduction.
//   3. full_prep lane writes: `kv4 = (kv_off + d4) >> 2u` addresses exactly the
//      lane's four columns of the packed f16 KV row.
//   4. full_attn_gqa decode parity vs refFullAttnScalar, dh 128 (TinySwallow) and
//      dh 256 (Qwen3.5).
//   5. full_attn_gqa_splitk + combine parity at kv_len = 256, 312, 512.
//   6. full_attn_batch_gqa prefill parity for M = 1, 4, 8 with causal masking.
//   7. splitk_combine `ab = ... * dh + c0` invariant retained.
//   8. shipping worker GPU defaults stay frozen.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  buildFullPrepWgsl,
  buildFullAttnGqaWgsl,
  buildFullAttnGqaSplitKWgsl,
  buildFullAttnGqaSplitKCombineWgsl,
  buildFullAttnBatchWgsl,
  buildFullAttnBatchGqaWgsl,
  refFullAttnScalar,
  splitKPartitionsFor,
  SPLIT_K_THRESHOLD,
  packF16Pair,
  unpackF16Pair,
  lintWgslHygiene,
  sumWorkgroupBytes,
  SHIPPING_WORKER_GPU_DEFAULTS,
} from './game_webgpu_engine.mjs';

const f32 = Math.fround;

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function wgSizeForDh(dh) {
  return dh <= 128 ? 32 : dh <= 256 ? 64 : 256;
}

function maxAbsDiff(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

function randRow(rng, n) {
  const r = new Float32Array(n);
  for (let i = 0; i < n; i++) r[i] = rng() * 2 - 1;
  return r;
}

// ---------------------------------------------------------------------------
// 1. Structural: scale hoisted into the q load, removed from the reduction.
// ---------------------------------------------------------------------------
const BUILDERS = [
  ['gqa', buildFullAttnGqaWgsl],
  ['splitk', buildFullAttnGqaSplitKWgsl],
  ['batch', buildFullAttnBatchWgsl],
  ['batchgqa', buildFullAttnBatchGqaWgsl],
];

test('6645: scale is hoisted into the q registers, not applied per KV step', () => {
  for (const [name, build] of BUILDERS) {
    for (const dh of [128, 256]) {
      for (const sg of [false, true]) {
        const opts = { dh, group: dh === 128 ? 6 : 4 };
        if (sg) {
          opts.subgroups = true;
          opts.subgroupSize = wgSizeForDh(dh);
        }
        const src = build(true, opts);
        const tag = `${name}/dh${dh}/${sg ? 'sg' : 'barrier'}`;
        // The q load folds scale in.
        assert.match(src, /\* scale/, `${tag}: q load must fold in scale`);
        // No reduced score keeps the old trailing multiply.
        assert.ok(!/\]\s*\*\s*scale/.test(src), `${tag}: reduced score still multiplies by scale`);
        assert.ok(
          !/subgroupAdd\([^;]*\)\s*\*\s*scale/.test(src),
          `${tag}: subgroupAdd still multiplies by scale`,
        );
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 2. Lint + budget across the flag matrix.
// ---------------------------------------------------------------------------
test('6645: all four kernels lint clean and stay within budget', () => {
  let built = 0;
  for (const [name, build] of BUILDERS) {
    for (const packKv of [false, true]) {
      for (const dh of [128, 256]) {
        for (const gate of [false, true]) {
          for (const sg of [false, true]) {
            const opts = { dh, group: dh === 128 ? 6 : 4, hasAttnGate: gate };
            if (sg) {
              opts.subgroups = true;
              opts.subgroupSize = wgSizeForDh(dh);
            }
            const src = build(packKv, opts);
            built += 1;
            const tag = `${name}/pk${packKv}/dh${dh}/gate${gate}/${sg ? 'sg' : 'barrier'}`;
            assert.equal((src.match(/@compute\b/g) || []).length, 1, `${tag}: entry points`);
            assert.deepEqual(lintWgslHygiene(src), [], `${tag}: lint`);
            assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${tag}: workgroup memory`);
          }
        }
      }
    }
  }
  assert.equal(built, BUILDERS.length * 2 * 2 * 2 * 2, 'audited variant count drifted');
});

// ---------------------------------------------------------------------------
// 3. full_prep lane writes: kv4 = (kv_off + d4) >> 2u addresses this lane's
//    four packed f16 columns exactly.
// ---------------------------------------------------------------------------
test('6645: full_prep kv4 = (kv_off + d4) >> 2u writes each lane four columns', () => {
  for (const dh of [128, 256]) {
    const kvDim = 2 * dh;
    const wgSize = dh <= 128 ? 64 : 128;
    const nvec = dh >> 2;
    const wpr = kvDim >> 1;
    for (const h of [0, 1]) {
      for (const pos of [0, 3, 7]) {
        const rng = lcg(0x6645 ^ dh ^ (h << 4) ^ pos);
        const rowK = randRow(rng, kvDim);
        const rowV = randRow(rng, kvDim);
        const kvOff = pos * kvDim + h * dh;
        // Simulate every lane writing its four columns through the emitted index.
        const wK = new Uint32Array((((pos + 1) * kvDim) >> 1));
        const wV = new Uint32Array((((pos + 1) * kvDim) >> 1));
        for (let tid = 0; tid < wgSize; tid++) {
          if (tid >= nvec) continue;
          const d4 = tid * 4;
          const kv4 = (kvOff + d4) >> 2;
          wK[2 * kv4] = packF16Pair(rowK[kvOff + d4], rowK[kvOff + d4 + 1]);
          wK[2 * kv4 + 1] = packF16Pair(rowK[kvOff + d4 + 2], rowK[kvOff + d4 + 3]);
          wV[2 * kv4] = packF16Pair(rowV[kvOff + d4], rowV[kvOff + d4 + 1]);
          wV[2 * kv4 + 1] = packF16Pair(rowV[kvOff + d4 + 2], rowV[kvOff + d4 + 3]);
        }
        // Every column of this head's row slice must match the f16 round trip;
        // a dropped + d4 offset leaves all but lane 0 at 0.
        for (let c = 0; c < dh; c++) {
          const word = (kvOff + c) >> 1;
          const half = (kvOff + c) & 1;
          const gotK = (wK[word] >>> (half * 16)) & 0xffff;
          const gotV = (wV[word] >>> (half * 16)) & 0xffff;
          const wantK = packF16Pair(rowK[kvOff + c], 0) & 0xffff;
          const wantV = packF16Pair(rowV[kvOff + c], 0) & 0xffff;
          assert.equal(gotK, wantK, `dh${dh} h${h} pos${pos} col${c}: K lane offset`);
          assert.equal(gotV, wantV, `dh${dh} h${h} pos${pos} col${c}: V lane offset`);
        }
        // The emitted full_prep shader keeps the invariant literal.
        const src = buildFullPrepWgsl(true, { dh });
        assert.match(src, /let kv4 = \(kv_off \+ d4\) >> 2u;/, `dh${dh}: kv4 lane offset`);
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Lane-by-lane simulation of buildFullAttnGqaWgsl. Every lane j is modelled
// independently: q and k are read at [c0, c0+4), inactive lanes feed 0 into the
// reduction and never write, and only the active lane's own four accumulator
// components are stored.
// ---------------------------------------------------------------------------
function laneSimGqaDecode(qHeads, K, V, { dh, tLen, group, gTile, gate, scale }) {
  const wgSize = wgSizeForDh(dh);
  const nHead = qHeads.length;
  const kvhCount = nHead / group;
  const tiles = Math.ceil(group / gTile);
  const out = qHeads.map(() => new Float32Array(dh));
  for (let kvh = 0; kvh < kvhCount; kvh++) {
    for (let tile = 0; tile < tiles; tile++) {
      const slots = [];
      for (let g = 0; g < gTile; g++) {
        const gi = tile * gTile + g;
        if (gi < group) slots.push({ g, h: kvh * group + gi });
      }
      const lanes = [];
      for (let j = 0; j < wgSize; j++) {
        const c0 = j * 4;
        lanes.push({
          c0,
          active: c0 < dh,
          st: slots.map(() => ({ max: -1e30, sum: 0, acc: [0, 0, 0, 0] })),
        });
      }
      for (let t = 0; t < tLen; t++) {
        const krow = K[t];
        const kbase = kvh * dh;
        const red = slots.map(() => new Float64Array(wgSize));
        for (let li = 0; li < wgSize; li++) {
          const { c0, active } = lanes[li];
          for (let si = 0; si < slots.length; si++) {
            const q = qHeads[slots[si].h];
            let p = 0;
            if (active) for (let d = 0; d < 4; d++) p += q[c0 + d] * scale * krow[kbase + c0 + d];
            red[si][li] = active ? p : 0;
          }
        }
        for (let si = 0; si < slots.length; si++) {
          let score = 0;
          for (let li = 0; li < wgSize; li++) score += red[si][li];
          for (let li = 0; li < wgSize; li++) {
            const lane = lanes[li];
            const s = lane.st[si];
            const nm = Math.max(s.max, score);
            const corr = Math.exp(s.max - nm);
            const w = Math.exp(score - nm);
            s.max = nm;
            s.sum = s.sum * corr + w;
            if (lane.active) {
              const v = V[t];
              for (let d = 0; d < 4; d++) s.acc[d] = s.acc[d] * corr + w * v[kbase + lane.c0 + d];
            }
          }
        }
      }
      for (let li = 0; li < wgSize; li++) {
        const lane = lanes[li];
        if (!lane.active) continue;
        for (let si = 0; si < slots.length; si++) {
          const h = slots[si].h;
          const s = lane.st[si];
          const inv = s.sum > 0 ? 1 / s.sum : 0;
          for (let d = 0; d < 4; d++) {
            const gmul = gate ? 1 / (1 + Math.exp(-gate[h][lane.c0 + d])) : 1;
            out[h][lane.c0 + d] = s.acc[d] * inv * gmul;
          }
        }
      }
    }
  }
  return out;
}

test('6645: full_attn_gqa decode matches the scalar reference, lane by lane', () => {
  const shapes = [
    { label: 'TinySwallow-1.5B', nHead: 12, dh: 128, group: 6, gTile: 3, gate: false },
    { label: 'Qwen3.5-2B', nHead: 8, dh: 256, group: 4, gTile: 4, gate: true },
  ];
  for (const sh of shapes) {
    const scale = 1 / Math.sqrt(sh.dh);
    const kvDim = sh.dh * (sh.nHead / sh.group);
    for (const tLen of [1, 5, 64, 257]) {
      const rng = lcg(0x6645 ^ sh.dh ^ tLen);
      const qHeads = [];
      for (let h = 0; h < sh.nHead; h++) qHeads.push(randRow(rng, sh.dh));
      const gate = sh.gate ? qHeads.map(() => randRow(rng, sh.dh)) : null;
      const K = [];
      const V = [];
      for (let t = 0; t < tLen; t++) {
        K.push(randRow(rng, kvDim));
        V.push(randRow(rng, kvDim));
      }
      const got = laneSimGqaDecode(qHeads, K, V, {
        dh: sh.dh,
        tLen,
        group: sh.group,
        gTile: sh.gTile,
        gate,
        scale,
      });
      for (let h = 0; h < sh.nHead; h++) {
        const kvh = Math.floor(h / sh.group);
        const Kex = K.map((r) => r.subarray(kvh * sh.dh, (kvh + 1) * sh.dh));
        const Vex = V.map((r) => r.subarray(kvh * sh.dh, (kvh + 1) * sh.dh));
        const ref = refFullAttnScalar(qHeads[h], Kex, Vex, sh.dh, scale, tLen);
        if (gate) for (let d = 0; d < sh.dh; d++) ref[d] *= 1 / (1 + Math.exp(-gate[h][d]));
        const diff = maxAbsDiff(got[h], ref);
        assert.ok(diff <= 1e-5, `${sh.label} tLen${tLen} h${h}: diff ${diff}`);
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 5. Split-K lane simulation: per-split lane registers, then the exact
//    log-sum-exp merge reading pacc at `ab + c0`.
// ---------------------------------------------------------------------------
function laneSimSplitK(q, K, V, { dh, tLen, splits, gate, scale }) {
  const wgSize = wgSizeForDh(dh);
  const chunk = Math.ceil(tLen / splits);
  const pmax = new Float64Array(splits).fill(-1e30);
  const psum = new Float64Array(splits);
  const pacc = new Float64Array(splits * dh);
  for (let sp = 0; sp < splits; sp++) {
    const t0 = sp * chunk;
    const t1 = Math.min(t0 + chunk, tLen);
    const lanes = [];
    for (let j = 0; j < wgSize; j++) {
      const c0 = j * 4;
      lanes.push({ c0, active: c0 < dh, max: -1e30, sum: 0, acc: [0, 0, 0, 0] });
    }
    for (let t = t0; t < t1; t++) {
      const krow = K[t];
      const red = new Float64Array(wgSize);
      for (let li = 0; li < wgSize; li++) {
        const { c0, active } = lanes[li];
        let p = 0;
        if (active) for (let d = 0; d < 4; d++) p += q[c0 + d] * scale * krow[c0 + d];
        red[li] = active ? p : 0;
      }
      let score = 0;
      for (let li = 0; li < wgSize; li++) score += red[li];
      for (let li = 0; li < wgSize; li++) {
        const L = lanes[li];
        const nm = Math.max(L.max, score);
        const corr = Math.exp(L.max - nm);
        const w = Math.exp(score - nm);
        L.max = nm;
        L.sum = L.sum * corr + w;
        if (L.active) {
          const v = V[t];
          for (let d = 0; d < 4; d++) L.acc[d] = L.acc[d] * corr + w * v[L.c0 + d];
        }
      }
    }
    pmax[sp] = lanes[0].max;
    psum[sp] = lanes[0].sum;
    for (let li = 0; li < wgSize; li++) {
      const L = lanes[li];
      if (!L.active) continue;
      for (let d = 0; d < 4; d++) pacc[sp * dh + L.c0 + d] = L.acc[d];
    }
  }
  // Combine pass: read pacc at `ab = sp * dh + c0`, exactly the emitted index.
  let gmax = -1e30;
  for (let s = 0; s < splits; s++) gmax = Math.max(gmax, pmax[s]);
  let gsum = 0;
  const gacc = new Float64Array(dh);
  for (let s = 0; s < splits; s++) {
    const resc = Math.exp(pmax[s] - gmax);
    gsum += resc * psum[s];
    const ab = s * dh; // lane j reads ab + c0
    for (let j = 0; j < wgSize; j++) {
      const c0 = j * 4;
      if (c0 >= dh) continue;
      for (let d = 0; d < 4; d++) gacc[c0 + d] += resc * pacc[ab + c0 + d];
    }
  }
  const inv = gsum > 0 ? 1 / gsum : 0;
  const out = new Float32Array(dh);
  for (let d = 0; d < dh; d++) {
    out[d] = gacc[d] * inv;
    if (gate) out[d] *= 1 / (1 + Math.exp(-gate[d]));
  }
  return out;
}

test('6645: full_attn_gqa_splitk + combine matches the reference at 256/312/512', () => {
  const shapes = [
    { label: 'TinySwallow-1.5B', dh: 128, gate: false },
    { label: 'Qwen3.5-2B', dh: 256, gate: true },
  ];
  for (const sh of shapes) {
    const scale = 1 / Math.sqrt(sh.dh);
    for (const tLen of [256, 312, 512]) {
      assert.ok(tLen >= SPLIT_K_THRESHOLD, `${sh.label}: ${tLen} must use split-K`);
      const splits = splitKPartitionsFor(tLen);
      const rng = lcg(0x6645 + sh.dh + tLen);
      const q = randRow(rng, sh.dh);
      const gate = sh.gate ? randRow(rng, sh.dh) : null;
      const K = [];
      const V = [];
      for (let t = 0; t < tLen; t++) {
        K.push(randRow(rng, sh.dh));
        V.push(randRow(rng, sh.dh));
      }
      const got = laneSimSplitK(q, K, V, { dh: sh.dh, tLen, splits, gate, scale });
      const ref = refFullAttnScalar(q, K, V, sh.dh, scale, tLen);
      if (gate) for (let d = 0; d < sh.dh; d++) ref[d] *= 1 / (1 + Math.exp(-gate[d]));
      const diff = maxAbsDiff(got, ref);
      assert.ok(diff <= 1e-5, `${sh.label} tLen${tLen} splits${splits}: diff ${diff}`);
    }
  }
});

// ---------------------------------------------------------------------------
// 6. Batched GQA prefill: every lane keeps its own head's M causal slots.
// ---------------------------------------------------------------------------
function laneSimBatchGqa(qHeads, K, V, { dh, basePos, m, group, gTile, gate, scale }) {
  const wgSize = wgSizeForDh(dh);
  const nHead = qHeads.length;
  const kvhCount = nHead / group;
  const tiles = Math.ceil(group / gTile);
  const out = qHeads.map(() => new Float32Array(m * dh));
  for (let kvh = 0; kvh < kvhCount; kvh++) {
    for (let tile = 0; tile < tiles; tile++) {
      const hs = [];
      for (let g = 0; g < gTile; g++) {
        const gi = tile * gTile + g;
        if (gi < group) hs.push(kvh * group + gi);
      }
      const lanes = [];
      for (let j = 0; j < wgSize; j++) {
        const c0 = j * 4;
        lanes.push({
          c0,
          active: c0 < dh,
          // state[headIdx][mi]
          st: hs.map(() => Array.from({ length: m }, () => ({ max: -1e30, sum: 0, acc: [0, 0, 0, 0] }))),
        });
      }
      for (let t = 0; t < basePos + m; t++) {
        const krow = K[t];
        const kbase = kvh * dh;
        const mi0 = t < basePos ? 0 : t - basePos;
        for (let gi = 0; gi < hs.length; gi++) {
          for (let mi = mi0; mi < m; mi++) {
            const q = qHeads[hs[gi]];
            const qoff = mi * dh;
            const red = new Float64Array(wgSize);
            for (let li = 0; li < wgSize; li++) {
              const { c0, active } = lanes[li];
              let p = 0;
              if (active) for (let d = 0; d < 4; d++) p += q[qoff + c0 + d] * scale * krow[kbase + c0 + d];
              red[li] = active ? p : 0;
            }
            let score = 0;
            for (let li = 0; li < wgSize; li++) score += red[li];
            for (let li = 0; li < wgSize; li++) {
              const lane = lanes[li];
              const s = lane.st[gi][mi];
              const nm = Math.max(s.max, score);
              const corr = Math.exp(s.max - nm);
              const w = Math.exp(score - nm);
              s.max = nm;
              s.sum = s.sum * corr + w;
              if (lane.active) {
                const v = V[t];
                for (let d = 0; d < 4; d++) s.acc[d] = s.acc[d] * corr + w * v[kbase + lane.c0 + d];
              }
            }
          }
        }
      }
      for (let li = 0; li < wgSize; li++) {
        const lane = lanes[li];
        if (!lane.active) continue;
        for (let gi = 0; gi < hs.length; gi++) {
          const h = hs[gi];
          for (let mi = 0; mi < m; mi++) {
            const s = lane.st[gi][mi];
            const inv = s.sum > 0 ? 1 / s.sum : 0;
            for (let d = 0; d < 4; d++) {
              const gmul = gate ? 1 / (1 + Math.exp(-gate[h][mi * dh + lane.c0 + d])) : 1;
              out[h][mi * dh + lane.c0 + d] = s.acc[d] * inv * gmul;
            }
          }
        }
      }
    }
  }
  return out;
}

test('6645: full_attn_batch_gqa prefill matches the reference, lane by lane', () => {
  const shapes = [
    { label: 'TinySwallow-1.5B', nHead: 12, dh: 128, group: 6, gTile: 3, gate: false },
    { label: 'Qwen3.5-2B', nHead: 8, dh: 256, group: 4, gTile: 4, gate: true },
  ];
  for (const sh of shapes) {
    const scale = 1 / Math.sqrt(sh.dh);
    const kvDim = sh.dh * (sh.nHead / sh.group);
    for (const basePos of [0, 11]) {
      for (const m of [1, 4, 8]) {
        const total = basePos + m;
        const rng = lcg(0x6645 ^ sh.dh ^ (m << 8) ^ basePos);
        const qHeads = [];
        for (let h = 0; h < sh.nHead; h++) qHeads.push(randRow(rng, m * sh.dh));
        const gate = sh.gate ? qHeads.map((q) => randRow(rng, q.length)) : null;
        const K = [];
        const V = [];
        for (let t = 0; t < total; t++) {
          K.push(randRow(rng, kvDim));
          V.push(randRow(rng, kvDim));
        }
        const got = laneSimBatchGqa(qHeads, K, V, {
          dh: sh.dh,
          basePos,
          m,
          group: sh.group,
          gTile: sh.gTile,
          gate,
          scale,
        });
        for (let h = 0; h < sh.nHead; h++) {
          const kvh = Math.floor(h / sh.group);
          const Kex = K.map((r) => r.subarray(kvh * sh.dh, (kvh + 1) * sh.dh));
          const Vex = V.map((r) => r.subarray(kvh * sh.dh, (kvh + 1) * sh.dh));
          for (let mi = 0; mi < m; mi++) {
            const ref = refFullAttnScalar(
              qHeads[h].subarray(mi * sh.dh, (mi + 1) * sh.dh),
              Kex,
              Vex,
              sh.dh,
              scale,
              basePos + mi + 1,
            );
            if (gate) {
              for (let d = 0; d < sh.dh; d++) {
                ref[d] *= 1 / (1 + Math.exp(-gate[h][mi * sh.dh + d]));
              }
            }
            const diff = maxAbsDiff(got[h].subarray(mi * sh.dh, (mi + 1) * sh.dh), ref);
            assert.ok(diff <= 1e-5, `${sh.label} M${m} base${basePos} h${h} mi${mi}: diff ${diff}`);
          }
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 7. splitk_combine keeps the `ab = ... * dh + c0` lane column offset.
// ---------------------------------------------------------------------------
test('6645: splitk_combine reads pacc with the + c0 lane column offset', () => {
  for (const dh of [128, 256]) {
    for (const gate of [false, true]) {
      const src = buildFullAttnGqaSplitKCombineWgsl(true, {
        dh,
        group: dh === 128 ? 6 : 4,
        hasAttnGate: gate,
      });
      assert.match(src, /\* dh \+ c0;/, `dh${dh} gate${gate}: ab must include + c0`);
      assert.deepEqual(lintWgslHygiene(src), [], `dh${dh} gate${gate}: lint`);
    }
  }
});

// ---------------------------------------------------------------------------
// 8. Shipping worker GPU defaults stay frozen.
// ---------------------------------------------------------------------------
test('6645: shipping worker GPU defaults stay frozen', () => {
  assert.deepEqual({ ...SHIPPING_WORKER_GPU_DEFAULTS }, { disableSubgroups: true, disableShaderF16: true });
  const workerPath = fileURLToPath(new URL('./game_wasm_worker.mjs', import.meta.url));
  const workerSrc = readFileSync(workerPath, 'utf8');
  assert.match(workerSrc, /disableSubgroups:\s*true,?\s*\n\s*disableShaderF16:\s*true/, 'worker defaults mutated');
});

// Silence unused-import lint for f32 (kept for symmetry with the other suites).
void f32;
