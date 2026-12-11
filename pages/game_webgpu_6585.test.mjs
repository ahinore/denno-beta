// Task 6585: GDN (linear-attention) decode / M>1 prefill memory-coalescing and
// state-update audit.
//
// Covers, CPU-only (no GPU required):
//   * the fused gdn_conv_step kernel's new d_conv == 4 register-resident conv
//     window: each lane keeps its 3-tap history + four conv weights in registers
//     for the whole token loop, so conv_state is read once before and written
//     once after the loop instead of being shifted through global memory on
//     every token (the task-6275 win folded into the fused kernel). Static
//     assertions pin the emitted fast path + the exact generic fallback and the
//     resource budget (<= 8 storage bindings, <= 16 KiB workgroup memory, no
//     subgroup / f16 extension required, lint-clean);
//   * numerical parity of the full fused GDN pipeline against an INDEPENDENT
//     scalar reference (explicit conv+SiLU pass -> refGdnStepScalar) for
//     multi-step single-token decode, exercising the conv ring-buffer
//     wrap-around (T > d_conv - 1);
//   * M>1 chunked prefill matching T single-token sequential decode calls within
//     f32 tolerance (output y, conv ring-buffer state and recurrent ssm state),
//     across the aligned vec4 shape (dk, dv % 4 == 0), the dk % 4 != 0 scalar
//     tail, and the generic d_conv != 4 fallback.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildGdnConvStepWgsl,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  jsGdnConvStepFused,
  refGdnStepScalar,
} from './game_webgpu_engine.mjs';

// ---------------------------------------------------------------------------
// Small deterministic RNG + array helpers (self-contained; no shared harness).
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

function randArr(rng, n, scale = 1) {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = (rng() * 2 - 1) * scale;
  return a;
}

function maxAbsDiff(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

// Independent scalar depthwise causal conv1d + SiLU reference. One channel at a
// time, an explicit global ring buffer shifted per token; no vectorisation.
function refGdnConv(qkv, w, state0, cd, dc, m) {
  const cs = dc - 1;
  const st = Float64Array.from(state0);
  const out = new Float64Array(m * cd);
  for (let mi = 0; mi < m; mi++) {
    for (let c = 0; c < cd; c++) {
      const cur = qkv[mi * cd + c];
      let acc = 0;
      for (let t = 0; t < cs; t++) acc += w[c * dc + t] * st[c * cs + t];
      acc += w[c * dc + cs] * cur;
      for (let t = 0; t + 1 < cs; t++) st[c * cs + t] = st[c * cs + t + 1];
      if (cs > 0) st[c * cs + cs - 1] = cur;
      out[mi * cd + c] = acc / (1 + Math.exp(-acc));
    }
  }
  return { out, st };
}

// ---------------------------------------------------------------------------
// 1. Static audit of the fused conv+step kernel: register-window conv fast path,
//    exact generic fallback, and the resource budget.
// ---------------------------------------------------------------------------
test('6585: fused gdn_conv_step emits a d_conv==4 register-window conv + generic fallback', () => {
  const src = buildGdnConvStepWgsl();
  assert.deepEqual(lintWgslHygiene(src), [], 'fused conv+step: hygiene');

  // d_conv == 4 fast-path branch exists.
  assert.match(src, /if \(dc == 4u\) \{/, 'missing d_conv==4 fast-path branch');

  // The 3-tap q/k/v history is loaded into registers BEFORE the token loop.
  const fastStart = src.indexOf('if (dc == 4u)');
  const loopAt = src.indexOf('for (var mi: u32 = 0u;');
  assert.ok(fastStart >= 0 && loopAt > fastStart, 'fast path must precede the token loop');
  const fastPre = src.slice(fastStart, loopAt);
  assert.match(fastPre, /s0q = gdn_state\[qb\];/, 'q history load before loop');
  assert.match(fastPre, /s0v = vec4<f32>\(gdn_state\[vb\]/, 'v vec4 history load before loop');
  assert.match(fastPre, /wq3 = ssm_const\[qw \+ 3u\];/, 'q conv weights hoisted before loop');
  assert.match(fastPre, /wv3 = vec4<f32>\(ssm_const\[vw \+ 3u\]/, 'v conv weights hoisted before loop');

  // Per-token advance is a pure register shift (no global conv_state traffic).
  assert.match(
    src,
    /s0q = s1q;\s*\n\s*s1q = s2q;\s*\n\s*s2q = curq;/,
    'q 3-tap register shift',
  );
  assert.match(
    src,
    /s0v = s1v;\s*\n\s*s1v = s2v;\s*\n\s*s2v = curv;/,
    'v 3-tap register shift',
  );

  // conv_state is written back ONCE, AFTER the token loop (inside `if (dc == 4u)`).
  const postAt = src.indexOf('gdn_state[qb] = s0q;');
  assert.ok(postAt > loopAt, 'conv_state store must happen after the token loop');
  assert.match(src, /gdn_state\[vb\] = s0v\.x;/, 'v vec4 history store after loop');

  // The generic d_conv != 4 fallback keeps the dynamic global ring-buffer shift.
  assert.match(
    src,
    /for \(var t: u32 = 0u; t \+ 1u < cs; t = t \+ 1u\)/,
    'generic shift loop present for d_conv != 4',
  );
  // The fast path must not contain a per-token global conv_state shift: only the
  // pre-loads and the single post-store group touch conv_state in that branch.
  assert.ok(!/gdn_state\[cvv0 \* cs \+ t\]/.test(fastPre), 'fast path must not shift conv_state per token');

  // Resource budget: 7 storage buffers (+ 1 uniform = 8 bindings), workgroup
  // memory well within 16 KiB, and no subgroup/f16 extensions required.
  assert.equal(countStorageBindings(src), 8, '8 bindings (7 storage + 1 uniform)');
  assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `workgroup memory ${sumWorkgroupBytes(src)} B <= 16 KiB`);
  assert.ok(!/\benable\s+subgroups\s*;/.test(src), 'no subgroup extension required');
  assert.ok(!/\benable\s+f16\s*;/.test(src), 'no f16 extension required');

  // Subgroup variants stay lint-clean and within budget.
  for (const sg of [
    { subgroups: true, subgroupSize: 16 },
    { subgroups: true, subgroupSize: 32 },
    { subgroups: true, subgroupSize: 64 },
  ]) {
    const v = buildGdnConvStepWgsl(sg);
    assert.deepEqual(lintWgslHygiene(v), [], `fused conv+step sg${sg.subgroupSize}: hygiene`);
    assert.ok(countStorageBindings(v) <= 8, `fused conv+step sg${sg.subgroupSize}: bindings`);
    assert.ok(sumWorkgroupBytes(v) <= 16 * 1024, `fused conv+step sg${sg.subgroupSize}: shared`);
  }
});

// ---------------------------------------------------------------------------
// 2. Multi-step single-token decode vs an independent scalar reference, with the
//    conv ring buffer wrapping around (T > d_conv - 1).
// ---------------------------------------------------------------------------
function makeCase(rng, dims, T) {
  const cfg = { ...dims, rms_eps: 1e-6 };
  const kd = cfg.ssm_nk * cfg.ssm_dk;
  const vd = cfg.ssm_nv * cfg.ssm_dv;
  const qkvDim = 2 * kd + vd;
  const dc = cfg.ssm_d_conv;
  const cs = dc - 1;
  const stateLen = cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dv;
  const qkv = randArr(rng, T * qkvDim, 1.2);
  const convW = randArr(rng, qkvDim * dc, 0.9);
  const convState0 = randArr(rng, qkvDim * cs, 0.5);
  const z = randArr(rng, T * vd, 1.0);
  const alpha = randArr(rng, T * cfg.ssm_nv, 0.8);
  const beta = randArr(rng, T * cfg.ssm_nv, 0.8);
  const ssmConst = new Float32Array(2 * cfg.ssm_nv + cfg.ssm_dv);
  for (let i = 0; i < ssmConst.length; i++) ssmConst[i] = (rng() * 2 - 1) * 0.5;
  // Keep the decay per head < 1 so the recurrence is stable (negative ssm_const[h]).
  for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
  const ssmState0 = randArr(rng, stateLen, 0.4);
  return { cfg, kd, vd, qkvDim, dc, cs, qkv, convW, convState0, z, alpha, beta, ssmConst, ssmState0 };
}

test('6585: multi-step single-token decode (ring-buffer wrap-around) matches scalar reference', () => {
  const dimsList = [
    { ssm_nk: 1, ssm_nv: 1, ssm_dk: 4, ssm_dv: 4, ssm_d_conv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16, ssm_d_conv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 6, ssm_dv: 8, ssm_d_conv: 4 }, // dk % 4 != 0 scalar tail
    { ssm_nk: 4, ssm_nv: 4, ssm_dk: 128, ssm_dv: 32, ssm_d_conv: 4 }, // Qwen3.5-shaped ratio
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 8, ssm_d_conv: 3 }, // generic fallback
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 8, ssm_d_conv: 5 }, // generic fallback
  ];
  const T = 9; // > cs for every case -> the ring buffer fully wraps at least twice
  for (const dims of dimsList) {
    for (let seed = 1; seed <= 2; seed++) {
      const c = makeCase(mulberry32(seed * 977 + dims.ssm_dk * 7 + dims.ssm_d_conv), dims, T);
      const { cfg, vd, qkvDim, dc, cs } = c;
      const tag = `T=${T} seed=${seed} ${JSON.stringify(dims)}`;

      // Independent scalar reference: explicit conv pass -> scalar recurrence.
      const convRef = refGdnConv(c.qkv, c.convW, c.convState0, qkvDim, dc, T);
      const sRef = Float32Array.from(c.ssmState0);
      const yRef = refGdnStepScalar(cfg, Float32Array.from(convRef.out), c.z, c.alpha, c.beta, c.ssmConst, sRef, T);

      // Sequential single-token decode carrying conv_state and ssm_state.
      const convSeq = Float32Array.from(c.convState0);
      const sSeq = Float32Array.from(c.ssmState0);
      const ySeq = new Float32Array(T * vd);
      for (let t = 0; t < T; t++) {
        const yt = jsGdnConvStepFused(
          cfg,
          c.qkv.subarray(t * qkvDim, (t + 1) * qkvDim),
          c.convW,
          convSeq,
          c.z.subarray(t * vd, (t + 1) * vd),
          c.alpha.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.beta.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.ssmConst,
          sSeq,
          1,
        );
        ySeq.set(yt, t * vd);
      }

      assert.ok(maxAbsDiff(ySeq, yRef) <= 1e-4, `y parity vs scalar ${tag} (${maxAbsDiff(ySeq, yRef)})`);
      assert.ok(maxAbsDiff(sSeq, sRef) <= 1e-4, `ssm state parity vs scalar ${tag}`);
      assert.ok(maxAbsDiff(convSeq, convRef.st) <= 1e-4, `conv ring-buffer parity vs scalar ${tag}`);
      for (let i = 0; i < ySeq.length; i++) assert.ok(Number.isFinite(ySeq[i]), `non-finite y at ${i} ${tag}`);

      // Ring-buffer structural check: after T >= cs tokens the conv_state of each
      // channel holds its last cs input samples in order (t=0 is the oldest).
      if (T >= cs) {
        for (let ch = 0; ch < qkvDim; ch++) {
          for (let k = 0; k < cs; k++) {
            const expected = c.qkv[(T - cs + k) * qkvDim + ch];
            assert.ok(
              Math.abs(convSeq[ch * cs + k] - expected) <= 1e-5,
              `ring-buffer wrap ch=${ch} slot=${k} ${tag}`,
            );
          }
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// 3. M>1 chunked prefill must equal T single-token sequential decode calls within
//    f32 tolerance (output y, conv ring-buffer state, recurrent ssm state).
// ---------------------------------------------------------------------------
test('6585: M>1 chunked prefill matches single-token sequential decode', () => {
  const dimsList = [
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16, ssm_d_conv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 6, ssm_dv: 8, ssm_d_conv: 4 }, // dk % 4 != 0 tail
    { ssm_nk: 4, ssm_nv: 4, ssm_dk: 128, ssm_dv: 32, ssm_d_conv: 4 },
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 8, ssm_d_conv: 3 }, // generic fallback
  ];
  for (const dims of dimsList) {
    for (const T of [4, 8, 16]) {
      for (let seed = 1; seed <= 2; seed++) {
        const c = makeCase(mulberry32(seed * 613 + T * 29 + dims.ssm_dk), dims, T);
        const { cfg, vd, qkvDim } = c;
        const tag = `T=${T} seed=${seed} ${JSON.stringify(dims)}`;

        // Chunked prefill: one fused M=T call.
        const convChunk = Float32Array.from(c.convState0);
        const sChunk = Float32Array.from(c.ssmState0);
        const yChunk = jsGdnConvStepFused(cfg, c.qkv, c.convW, convChunk, c.z, c.alpha, c.beta, c.ssmConst, sChunk, T);

        // Sequential decode: T fused M=1 calls carrying both states.
        const convSeq = Float32Array.from(c.convState0);
        const sSeq = Float32Array.from(c.ssmState0);
        const ySeq = new Float32Array(T * vd);
        for (let t = 0; t < T; t++) {
          const yt = jsGdnConvStepFused(
            cfg,
            c.qkv.subarray(t * qkvDim, (t + 1) * qkvDim),
            c.convW,
            convSeq,
            c.z.subarray(t * vd, (t + 1) * vd),
            c.alpha.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
            c.beta.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
            c.ssmConst,
            sSeq,
            1,
          );
          ySeq.set(yt, t * vd);
        }

        assert.ok(maxAbsDiff(yChunk, ySeq) <= 1e-4, `chunked vs sequential y ${tag} (${maxAbsDiff(yChunk, ySeq)})`);
        assert.ok(maxAbsDiff(convChunk, convSeq) <= 1e-4, `chunked vs sequential conv_state ${tag}`);
        assert.ok(maxAbsDiff(sChunk, sSeq) <= 1e-4, `chunked vs sequential ssm_state ${tag}`);
      }
    }
  }
});
