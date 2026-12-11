// Task 6665: WebGPU Apple GPU / SIMD32 shared-memory WAR-race static audit and
// comprehensive barrier linter across ALL WGSL builders.
//
// CPU-only (no GPU). The task has three parts:
//   1. AUDIT: `lintAllEngineShaders()` now runs a general workgroup write-after-
//      read (WAR) detector over every emitted shader (matvec / matmul / packed /
//      fused SwiGLU / embed+norm / GDN / FullAttn / Split-K / ResAddRmsNorm /
//      lm_head / topk). It must stay empty across every quant x subgroup x f16 x
//      gate x packKv combination.
//   2. REGRESSION: the detector must flag a deliberately re-introduced hazard of
//      the exact class Apple SIMD32 exposed -- GDN q/k `sq[0]`/`sk[0]` read then
//      `sq[j]`/`sk[j]` overwritten with the intervening barrier deleted -- and the
//      loop-tail WAR in a FullAttn reduction.
//   3. ADVERSARIAL SIMD32 WARP SKEW: a cooperative-thread simulator runs the
//      exact barrier schedule of the GDN, FullAttn, ResAddRmsNorm and lm_head
//      reductions while warps execute in adversarial orders (warp 0 racing ahead
//      of warps 1..3, any permutation). The shipped schedule is bit-exact under
//      every order; deleting the critical barrier corrupts the result, proving
//      the test is sensitive to the real race.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  lintWgslHygiene,
  lintAllEngineShaders,
  buildGdnStepWgsl,
  buildGdnConvStepWgsl,
  buildFullAttnWgsl,
  buildFullAttnBatchWgsl,
  buildResAddRmsNormWgsl,
  buildLmHeadFusedTopkWgsl,
  buildMatvecDecode4Wgsl,
  buildRmsNormWgsl,
  buildTopkCandWgsl,
} from './game_webgpu_engine.mjs';

// ---------------------------------------------------------------------------
// Adversarial warp-skew cooperative-thread simulator.
//
// A workgroup of `lanes` threads is split into 32-lane warps (Apple SIMD32). The
// program is a list of PHASES separated by an implicit `workgroupBarrier()`.
// Within a phase, warps execute in an arbitrary order (each warp runs all of its
// lanes to the phase end before the next warp starts) -- the strongest legal
// skew, i.e. a warp that races ahead to the barrier and waits. A correct barrier
// schedule is invariant to that ordering; a missing barrier is not.
// ---------------------------------------------------------------------------
function skewOrder(nWarps, seed) {
  const a = [...Array(nWarps).keys()];
  let s = seed >>> 0;
  for (let i = a.length - 1; i > 0; i--) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const j = s % (i + 1);
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function runPhases(lanes, phases, seed) {
  const warp = 32;
  const nWarps = Math.ceil(lanes / warp);
  const mem = new Float64Array(8192);
  let sd = seed >>> 0;
  for (const phase of phases) {
    const order = skewOrder(nWarps, sd++);
    for (const w of order) {
      const lo = w * warp;
      const hi = Math.min(lanes, lo + warp);
      for (let l = lo; l < hi; l++) phase(l, mem);
    }
  }
  return mem;
}

// A log2(wgSize) shared-memory sum tree exactly like `emitFullReduce`'s barrier
// path: `arr[tid] = expr`, barrier, then `if (tid < s) arr[tid] += arr[tid+s]`
// with a barrier after every stage.
function treePhases(arrOff, wgSize, valueOf, unsafeSkipStage = -1) {
  const phases = [];
  phases.push((l, m) => { m[arrOff + l] = valueOf(l); });
  let stage = 0;
  for (let s = wgSize >> 1; s > 0; s >>= 1) {
    if (stage !== unsafeSkipStage) {
      phases.push((l, m) => {
        if (l < s) m[arrOff + l] += m[arrOff + l + s];
      });
    } else {
      // Hazard injection: this stage runs in the SAME phase as the previous one
      // (no barrier between them), so a warp that races ahead reads a slot that
      // another warp has not yet folded.
      phases[phases.length - 1] = ((prev, cur) => (l, m) => { prev(l, m); cur(l, m); })(
        phases[phases.length - 1],
        (l, m) => { if (l < s) m[arrOff + l] += m[arrOff + l + s]; },
      );
    }
    stage++;
  }
  return phases;
}

const EPS = 1e-5;

// ---------------------------------------------------------------------------
// 1. GDN q/k L2 reduction: `sq[0]`/`sk[0]` broadcast read then `sq[j]`/`sk[j]`
//    rewritten. This is the live iPhone Safari NaN regression.
// ---------------------------------------------------------------------------
function gdnProgram(lanes, { unsafe }) {
  const dk = lanes;
  const q = new Float64Array(dk);
  const k = new Float64Array(dk);
  for (let i = 0; i < dk; i++) {
    q[i] = Math.sin(i * 0.37) + 0.3;
    k[i] = Math.cos(i * 0.21) - 0.2;
  }
  const SQ = 0;
  const SK = 256;
  const QI = 512;
  const KI = 768;
  const phases = [
    (l, m) => { m[SQ + l] = q[l] * q[l]; m[SK + l] = k[l] * k[l]; },
  ];
  for (let s = dk >> 1; s > 0; s >>= 1) {
    phases.push((l, m) => {
      if (l < s) { m[SQ + l] += m[SQ + l + s]; m[SK + l] += m[SK + l + s]; }
    });
  }
  const read = (l, m) => {
    m[QI + l] = 1 / Math.sqrt(m[SQ] + EPS);
    m[KI + l] = 1 / Math.sqrt(m[SK] + EPS);
  };
  const write = (l, m) => {
    m[SQ + l] = q[l] * m[QI + l];
    m[SK + l] = k[l] * m[KI + l];
  };
  if (unsafe) {
    // No workgroupBarrier() between the broadcast read and the rewrite.
    phases.push((l, m) => { read(l, m); write(l, m); });
  } else {
    phases.push(read);
    phases.push(write);
  }
  const qRef = 1 / Math.sqrt(q.reduce((a, v) => a + v * v, 0) + EPS);
  const kRef = 1 / Math.sqrt(k.reduce((a, v) => a + v * v, 0) + EPS);
  return { lanes, phases, q, k, qRef, kRef, SQ, SK, QI, KI };
}

test('6665: GDN q/k reduction is WAR-free under adversarial SIMD32 warp skew', () => {
  const lanes = 128; // buildGdnStepWgsl @workgroup_size(128)
  const { phases, q, k, qRef, kRef, SQ, SK, QI, KI } = gdnProgram(lanes, { unsafe: false });
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let l = 0; l < lanes; l++) {
      assert.ok(Math.abs(m[QI + l] - qRef) < 1e-6, `seed=${seed} lane=${l} q_inv ${m[QI + l]} != ${qRef}`);
      assert.ok(Math.abs(m[KI + l] - kRef) < 1e-6, `seed=${seed} lane=${l} k_inv`);
      assert.ok(Math.abs(m[SQ + l] - q[l] * qRef) < 1e-6, `seed=${seed} lane=${l} sq`);
      assert.ok(Math.abs(m[SK + l] - k[l] * kRef) < 1e-6, `seed=${seed} lane=${l} sk`);
    }
  }
});

test('6665: deleting the GDN q/k barrier is detected by the skew simulator AND the linter', () => {
  const lanes = 128;
  const { phases, qRef, QI } = gdnProgram(lanes, { unsafe: true });
  let corrupted = 0;
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let l = 0; l < lanes; l++) {
      if (Math.abs(m[QI + l] - qRef) > 1e-3) { corrupted++; break; }
    }
  }
  assert.ok(corrupted > 0, 'unsafe GDN program must corrupt under warp skew');

  // Static linter: the shipped shader is clean; delete the barrier and the
  // general workgroup-WAR rule fires.
  const good = buildGdnStepWgsl();
  assert.deepEqual(lintWgslHygiene(good).filter((v) => v.rule === 'workgroup-war'), []);
  const bad = good.replace(
    /(let k_inv = inverseSqrt\(sk\[0\][\s\S]*?\n)(\s*workgroupBarrier\(\);\n)(\s*sq\[j\] = q_raw \* q_inv;)/,
    '$1$3',
  );
  assert.notEqual(bad, good, 'barrier removal did not apply');
  const hits = lintWgslHygiene(bad).filter((v) => v.rule === 'workgroup-war');
  assert.ok(hits.length >= 1, 'linter missed the GDN q/k WAR');
  assert.match(hits[0].detail, /sq\[0\]/);
});

// ---------------------------------------------------------------------------
// 2. FullAttn score reduction: `red[0]` broadcast read, then the NEXT KV step
//    rewrites `red[j]`. The loop-tail barrier is the only thing between them.
// ---------------------------------------------------------------------------
function fullAttnProgram(lanes, { unsafe }) {
  const red = 0;
  const p1 = new Float64Array(lanes);
  const p2 = new Float64Array(lanes);
  for (let l = 0; l < lanes; l++) { p1[l] = Math.sin(l * 0.13) + 1.1; p2[l] = Math.cos(l * 0.17) + 1.2; }
  const S1 = 512;
  const S2 = 1024;
  const phases = [];
  // KV step 1: stage partial, tree, read red[0].
  phases.push((l, m) => { m[red + l] = p1[l]; });
  for (let s = lanes >> 1; s > 0; s >>= 1) {
    phases.push((l, m) => { if (l < s) m[red + l] += m[red + l + s]; });
  }
  const read1 = (l, m) => { m[S1 + l] = m[red]; };
  // KV step 2: stage partial, tree, read red[0].
  const stage2 = (l, m) => { m[red + l] = p2[l]; };
  const tree2 = [];
  for (let s = lanes >> 1; s > 0; s >>= 1) tree2.push((l, m) => { if (l < s) m[red + l] += m[red + l + s]; });
  const read2 = (l, m) => { m[S2 + l] = m[red]; };
  if (unsafe) {
    phases.push((l, m) => { read1(l, m); stage2(l, m); });
    phases.push(...tree2);
  } else {
    phases.push(read1);
    phases.push(stage2);
    phases.push(...tree2);
  }
  phases.push(read2);
  const ref1 = p1.reduce((a, v) => a + v, 0);
  const ref2 = p2.reduce((a, v) => a + v, 0);
  return { lanes, phases, ref1, ref2, S1, S2 };
}

test('6665: FullAttn reduction loop-tail barrier is WAR-free under warp skew', () => {
  const lanes = 64; // buildFullAttnWgsl dh=256 -> @workgroup_size(64)
  const { phases, ref1, ref2, S1, S2 } = fullAttnProgram(lanes, { unsafe: false });
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let l = 0; l < lanes; l++) {
      assert.ok(Math.abs(m[S1 + l] - ref1) < 1e-6, `seed=${seed} lane=${l} score1`);
      assert.ok(Math.abs(m[S2 + l] - ref2) < 1e-6, `seed=${seed} lane=${l} score2`);
    }
  }
});

test('6665: deleting the FullAttn loop-tail barrier is detected by skew AND linter', () => {
  const lanes = 64;
  const { phases, ref1, S1 } = fullAttnProgram(lanes, { unsafe: true });
  let corrupted = 0;
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let l = 0; l < lanes; l++) if (Math.abs(m[S1 + l] - ref1) > 1e-3) { corrupted++; break; }
  }
  assert.ok(corrupted > 0, 'unsafe FullAttn program must corrupt under warp skew');

  const good = buildFullAttnWgsl(true, { dh: 256 });
  assert.deepEqual(lintWgslHygiene(good).filter((v) => v.rule === 'workgroup-war'), []);
  const bad = good.replace(/max_s = new_max;\n    workgroupBarrier\(\);\n  \}/, 'max_s = new_max;\n  }');
  assert.notEqual(bad, good, 'barrier removal did not apply');
  const hits = lintWgslHygiene(bad).filter((v) => v.rule === 'workgroup-war');
  assert.ok(hits.length >= 1, 'linter missed the FullAttn loop-carried WAR');
  assert.match(hits[0].detail, /red\[0\]/);
});

// ---------------------------------------------------------------------------
// 3. ResAddRmsNorm: a 256-lane (8-warp) tree. Removing an inter-stage barrier is
//    a real race (RAW across warps); the shipped schedule is invariant.
// ---------------------------------------------------------------------------
function resAddProgram(lanes, { unsafeSkipStage }) {
  const red = 0;
  const x = new Float64Array(lanes);
  for (let l = 0; l < lanes; l++) x[l] = Math.sin(l * 0.07) + 1.5;
  const phases = treePhases(red, lanes, (l) => x[l] * x[l], unsafeSkipStage);
  const OUT = 2048;
  phases.push((l, m) => { m[OUT + l] = 1 / Math.sqrt(m[red] / lanes + EPS); });
  const ref = 1 / Math.sqrt(x.reduce((a, v) => a + v * v, 0) / lanes + EPS);
  return { lanes, phases, ref, OUT };
}

test('6665: ResAddRmsNorm 256-lane tree is race-free under adversarial warp skew', () => {
  const lanes = 256; // buildResAddRmsNormWgsl @workgroup_size(256)
  const { phases, ref, OUT } = resAddProgram(lanes, { unsafeSkipStage: -1 });
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let l = 0; l < lanes; l++) {
      assert.ok(Math.abs(m[OUT + l] - ref) < 1e-6, `seed=${seed} lane=${l} inv`);
    }
  }
});

test('6665: deleting an inter-stage tree barrier corrupts ResAddRmsNorm under skew', () => {
  const lanes = 256;
  const { phases, ref, OUT } = resAddProgram(lanes, { unsafeSkipStage: 2 });
  let corrupted = 0;
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let l = 0; l < lanes; l++) if (Math.abs(m[OUT + l] - ref) > 1e-3) { corrupted++; break; }
  }
  assert.ok(corrupted > 0, 'a missing tree-stage barrier must corrupt under warp skew');
});

// ---------------------------------------------------------------------------
// 4. lm_head fused top-k: `redv[ry * 32]` is read by each 32-lane row group, and
//    the next pass rewrites `redv[ry * 32 + tid]`. The groups partition the
//    buffer, so no cross-warp WAR exists even when warps run in any order.
// ---------------------------------------------------------------------------
function lmHeadProgram(lanes, { sharedBuffer }) {
  const groups = lanes / 32;
  const redv = 0;
  const acc = new Float64Array(lanes);
  for (let l = 0; l < lanes; l++) acc[l] = Math.sin(l * 0.11) + 2.0;
  const slot = (l, m) => (sharedBuffer ? 0 : (l >> 5) * 32);
  const phases = [];
  const pass = (vals) => {
    // stage the four accumulators of this pass
    phases.push((l, m) => { m[redv + slot(l, m) + (l & 31)] = vals[l]; });
    for (let s = 16; s > 0; s >>= 1) {
      phases.push((l, m) => {
        if ((l & 31) < s) {
          const base = redv + slot(l, m);
          m[base + (l & 31)] += m[base + (l & 31) + s];
        }
      });
    }
  };
  pass(acc);
  // read the group leader slot (broadcast within the group) into REG[l]
  const REG = 4096;
  phases.push((l, m) => { m[REG + l] = m[redv + slot(l, m)]; });
  // second pass rewrites the same slots
  const acc2 = acc.map((v) => v * 0.5 + 0.25);
  pass(acc2);
  const ref = [];
  for (let g = 0; g < groups; g++) {
    let s = 0;
    for (let i = 0; i < 32; i++) s += acc[g * 32 + i];
    ref.push(s);
  }
  return { lanes, groups, phases, ref, REG, sharedBuffer };
}

test('6665: lm_head top-k reduction partitions redv and is WAR-free under warp skew', () => {
  const lanes = 256; // buildLmHeadFusedTopkWgsl @workgroup_size(256)
  const { groups, phases, ref, REG } = lmHeadProgram(lanes, { sharedBuffer: false });
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let g = 0; g < groups; g++) {
      for (let i = 0; i < 32; i++) {
        const l = g * 32 + i;
        assert.ok(Math.abs(m[REG + l] - ref[g]) < 1e-6, `seed=${seed} g=${g} lane=${l}`);
      }
    }
  }
});

test('6665: a shared (un-partitioned) redv would race under warp skew', () => {
  const lanes = 256;
  const { phases, ref, REG } = lmHeadProgram(lanes, { sharedBuffer: true });
  let corrupted = 0;
  for (let seed = 0; seed < 24; seed++) {
    const m = runPhases(lanes, phases, seed);
    for (let g = 0; g < 8; g++) {
      const l = g * 32;
      if (Math.abs(m[REG + l] - ref[g]) > 1e-3) { corrupted++; break; }
    }
  }
  assert.ok(corrupted > 0, 'a shared reduction buffer must corrupt across groups');
});

// ---------------------------------------------------------------------------
// 5. Full-matrix audit: every builder variant must be WAR-clean.
// ---------------------------------------------------------------------------
test('6665: lintAllEngineShaders reports zero workgroup-WAR hazards', () => {
  const results = lintAllEngineShaders();
  assert.deepEqual(results, [], `engine shaders are not WAR-clean: ${JSON.stringify(results.slice(0, 5))}`);
});

test('6665: every audited builder family is covered and individually clean', () => {
  const builds = {
    matvec: [() => buildMatvecDecode4Wgsl('q4k'), () => buildMatvecDecode4Wgsl('q6k', { subgroups: true, subgroupSize: 32 })],
    rms_norm: [() => buildRmsNormWgsl(), () => buildRmsNormWgsl({ subgroups: true, subgroupSize: 32 })],
    gdn_step: [() => buildGdnStepWgsl(), () => buildGdnStepWgsl({ chunkGates: true }), () => buildGdnStepWgsl({ subgroups: true, subgroupSize: 32 })],
    gdn_conv_step: [() => buildGdnConvStepWgsl(), () => buildGdnConvStepWgsl({ chunkGates: true })],
    full_attn: [() => buildFullAttnWgsl(true, { dh: 128 }), () => buildFullAttnWgsl(true, { dh: 130 }), () => buildFullAttnBatchWgsl(true, { dh: 128 })],
    res_add_norm: [() => buildResAddRmsNormWgsl(), () => buildResAddRmsNormWgsl({ subgroups: true, subgroupSize: 32 })],
    lm_head: [() => buildLmHeadFusedTopkWgsl('q4k'), () => buildLmHeadFusedTopkWgsl('q6k', { subgroups: true, subgroupSize: 32 })],
    topk: [() => buildTopkCandWgsl()],
  };
  for (const [family, variants] of Object.entries(builds)) {
    for (const build of variants) {
      const src = build();
      const hits = lintWgslHygiene(src).filter((v) => v.rule === 'workgroup-war');
      assert.deepEqual(hits, [], `${family}: ${JSON.stringify(hits)}`);
    }
  }
});

test('6665: shipping worker GPU defaults stay frozen', async () => {
  const { SHIPPING_WORKER_GPU_DEFAULTS } = await import('./game_webgpu_engine.mjs');
  assert.deepEqual({ ...SHIPPING_WORKER_GPU_DEFAULTS }, { disableSubgroups: true, disableShaderF16: true });
});
