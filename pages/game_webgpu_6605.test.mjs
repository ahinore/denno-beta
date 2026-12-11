// Task 6605: GDN M>1 prefill / decode hot-path audit -- hoisted chunk-wide
// decay/beta precompute + token-invariant L2 scale, for BOTH the fused
// (ssm_nv == ssm_nk, Qwen3.5-0.8B shape) and the two-dispatch
// (ssm_nv != ssm_nk, Qwen3.5-2B shape) GDN paths.
//
// Covers, CPU-only (no GPU required):
//   * static structure of the new `opts.chunkGates` emission in
//     buildGdnStepWgsl (two-dispatch step) and buildGdnConvStepWgsl (fused
//     conv+step): the per-token `exp(ssm_const[h]*softplus(alpha+ssm_const[nv+h]))`
//     / `sigmoid(beta)` chain is precomputed once for the whole chunk, one lane
//     per token, into shared arrays BEFORE the token loop, the loop only reads
//     them, tokens >= 128 keep the exact lane-0 fallback, `inverseSqrt(f32(dk))`
//     is hoisted, and the row offsets are running adds. The default (legacy)
//     emission is pinned unchanged so the 6150/6195 barrier contract holds;
//   * resource budget on every variant: <= 8 bindings, <= 16 KiB workgroup
//     memory, no required subgroup / f16 extension, hygiene-clean;
//   * numerical parity of M>1 chunked prefill against single-token sequential
//     decode (and against an independent scalar reference) for the Qwen3.5-0.8B
//     GDN shape (nv == nk -> fused conv+step) and the Qwen3.5-2B shape
//     (nv != nk -> separate conv + step), plus a small generic ratio;
//   * the JS mirror of the hoisted gate path is bit-identical to the legacy
//     per-token gate computation.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import {
  buildGdnStepWgsl,
  buildGdnConvStepWgsl,
  lintWgslHygiene,
  countStorageBindings,
  sumWorkgroupBytes,
  jsGdnConvAll,
  jsGdnConvStepFused,
  jsGdnStepVectorized,
  refGdnStepScalar,
  shaderSources,
} from './game_webgpu_engine.mjs';

// ---------------------------------------------------------------------------
// Helpers (self-contained: deterministic RNG, diff, reference conv).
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

// Independent scalar depthwise causal conv1d + SiLU (explicit global ring
// buffer, one channel at a time).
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
  // Keep the per-head decay < 1 so the recurrence is stable.
  for (let h = 0; h < cfg.ssm_nv; h++) ssmConst[h] = -Math.abs(ssmConst[h]) - 0.1;
  const ssmState0 = randArr(rng, stateLen, 0.4);
  return { cfg, kd, vd, qkvDim, dc, cs, qkv, convW, convState0, z, alpha, beta, ssmConst, ssmState0 };
}

// ---------------------------------------------------------------------------
// 1. Static audit: hoisted chunk-wide gate precompute + hoisted L2 scale in both
//    GDN step kernels, with the legacy emission left bit-for-bit intact.
// ---------------------------------------------------------------------------
const KERNELS = [
  ['gdn_step', buildGdnStepWgsl],
  ['gdn_conv_step_fused', buildGdnConvStepWgsl],
];

test('6605: both GDN step kernels hoist the chunk-wide decay/beta precompute', () => {
  for (const [label, build] of KERNELS) {
    const src = build({ chunkGates: true });
    assert.deepEqual(lintWgslHygiene(src), [], `${label}: hygiene`);

    // Shared gate arrays + one pre-loop barrier.
    assert.match(src, /var<workgroup> s_egv: array<f32, 128>;/, `${label}: decay array`);
    assert.match(src, /var<workgroup> s_bv: array<f32, 128>;/, `${label}: beta array`);
    assert.match(
      src,
      /for \(var g: u32 = j; g < min\(params\.m, 128u\); g = g \+ 128u\) \{/,
      `${label}: one lane per token precompute loop`,
    );
    assert.match(src, /s_egv\[g\] = exp\(ssm_const\[h\] \* softplus\(/, `${label}: decay formula`);
    assert.match(src, /s_bv\[g\] = sigmoid\(beta_buf\[g \* nv \+ h\]\);/, `${label}: beta formula`);

    // The precompute (and its single barrier) sits BEFORE the token loop.
    const preAt = src.indexOf('for (var g: u32 = j;');
    const loopAt = src.indexOf('for (var mi: u32 = 0u;');
    assert.ok(preAt > 0 && loopAt > preAt, `${label}: precompute must precede the token loop`);
    const preBar = src.indexOf('workgroupBarrier();', preAt);
    assert.ok(preBar > preAt && preBar < loopAt, `${label}: precompute barrier before the loop`);

    // The token loop only reads the arrays (eg_tok/b_tok), and eg/b come from
    // them rather than from a per-token lane-0 chain.
    const loopBody = src.slice(loopAt);
    assert.match(loopBody, /eg_tok = s_egv\[mi\];/, `${label}: loop reads the decay array`);
    assert.match(loopBody, /b_tok = s_bv\[mi\];/, `${label}: loop reads the beta array`);
    assert.match(loopBody, /let eg = eg_tok;/, `${label}: eg bound from the hoisted value`);
    assert.match(loopBody, /let b = b_tok;/, `${label}: b bound from the hoisted value`);

    // Exactly one per-token transcendental chain survives, and only inside the
    // `mi >= 128` fallback (correctness for an unbounded M).
    assert.equal((src.match(/s_eg = exp\(/g) || []).length, 1, `${label}: one fallback decay chain`);
    assert.equal((src.match(/s_b = sigmoid\(/g) || []).length, 1, `${label}: one fallback beta chain`);
    assert.match(loopBody, /if \(mi < 128u\) \{/, `${label}: bounded-chunk fast branch`);
    const fallbackAt = loopBody.indexOf('} else {');
    assert.ok(fallbackAt > 0, `${label}: fallback branch present`);
    assert.match(
      loopBody.slice(fallbackAt),
      /if \(j == 0u\) \{\s*\n\s*s_eg = exp\(/,
      `${label}: fallback keeps the exact lane-0 formula`,
    );

    // Token-invariant L2 scale hoisted into one register.
    assert.match(src, /let dk_rsqrt = inverseSqrt\(f32\(dk\)\);/, `${label}: dk_rsqrt hoisted`);
    assert.equal((src.match(/inverseSqrt\(f32\(dk\)\)/g) || []).length, 1, `${label}: single rsqrt site`);
    assert.match(src, /inverseSqrt\((?:red|sq)\[0\] \+ params\.eps\) \* dk_rsqrt;/, `${label}: q scale uses the hoist`);

    // Row offsets are running adds, not per-token multiplies.
    assert.match(src, /var toff: u32 = 0u;/, `${label}: toff running variable`);
    assert.match(src, /var yoff: u32 = h \* dv \+ c0;/, `${label}: yoff running variable`);
    assert.match(src, /toff = toff \+ qkv_dim;/, `${label}: toff advanced by += qkv_dim`);
    assert.match(src, /yoff = yoff \+ vd;/, `${label}: yoff advanced by += vd`);
    assert.ok(!/let toff = mi \* qkv_dim;/.test(src), `${label}: toff must not be recomputed`);
    assert.ok(!/let yoff = mi \* vd/.test(src), `${label}: yoff must not be recomputed`);

    // Budget: 7 storage + 1 uniform bindings, 2 x 128 f32 gate arrays on top of
    // the 3 x 128 reduction scratch (2568 B total, far under 16 KiB).
    assert.equal(countStorageBindings(src), 8, `${label}: 8 bindings`);
    assert.ok(sumWorkgroupBytes(src) <= 16 * 1024, `${label}: workgroup memory ${sumWorkgroupBytes(src)} B`);
    assert.ok(!/enable subgroups;/.test(src), `${label}: barrier mode needs no subgroups`);
    assert.ok(!/enable f16;/.test(src), `${label}: no f16 extension`);

    // Subgroup variants stay clean and in budget.
    for (const sgSize of [16, 32, 64]) {
      const v = build({ chunkGates: true, subgroups: true, subgroupSize: sgSize });
      assert.deepEqual(lintWgslHygiene(v), [], `${label} sg${sgSize}: hygiene`);
      assert.ok(countStorageBindings(v) <= 8, `${label} sg${sgSize}: bindings`);
      assert.ok(sumWorkgroupBytes(v) <= 16 * 1024, `${label} sg${sgSize}: shared`);
      assert.match(v, /subgroupAdd\(dot\(out4, out4\)\)/, `${label} sg${sgSize}: out reduce`);
    }
  }
});

test('6605: the default GDN step emission keeps the 6150/6195 lane-0 contract', () => {
  for (const [label, build] of KERNELS) {
    const src = build();
    // No gate arrays / precompute in the default emission.
    assert.ok(!src.includes('s_egv'), `${label}: default must not emit gate arrays`);
    assert.ok(!src.includes('var eg_tok'), `${label}: default must not emit the hoisted pick`);
    assert.ok(!src.includes('let eg = eg_tok;'), `${label}: default must read s_eg`);
    assert.equal((src.match(/s_eg = exp\(/g) || []).length, 1, `${label}: default lane-0 decay once`);
    assert.equal((src.match(/s_b = sigmoid\(/g) || []).length, 1, `${label}: default lane-0 beta once`);
    // The lane-0 block still precedes the first barrier (free synchronisation).
    const lane0 = src.indexOf('if (j == 0u)');
    const firstBar = src.indexOf('workgroupBarrier()');
    assert.ok(lane0 > 0 && lane0 < firstBar, `${label}: lane-0 gates before the first barrier`);
    // The token-invariant hoists apply to the default emission too.
    assert.match(src, /let dk_rsqrt = inverseSqrt\(f32\(dk\)\);/, `${label}: dk_rsqrt hoisted`);
    assert.match(src, /var yoff: u32 = h \* dv \+ c0;/, `${label}: yoff running variable`);
    assert.deepEqual(lintWgslHygiene(src), [], `${label}: default hygiene`);
  }
  // The engine ships the chunk-gate emission for every GDN layer (introspection
  // registry carries it, so the CPU-only shader lint covers what runs).
  const sources = shaderSources();
  for (const key of ['gdn_step_chunk_gates', 'gdn_conv_step_fused_chunk_gates']) {
    assert.ok(sources[key], `shaderSources() must expose ${key}`);
    assert.match(sources[key], /for \(var g: u32 = j;/, `${key}: chunk precompute`);
    assert.deepEqual(lintWgslHygiene(sources[key]), [], `${key}: hygiene`);
  }
  // Dispatch wiring: the engine builds both GDN step pipelines with chunkGates.
  const modulePath = fileURLToPath(new URL('./game_webgpu_engine.mjs', import.meta.url));
  const moduleSrc = readFileSync(modulePath, 'utf8');
  assert.match(
    moduleSrc,
    /const gdnNormOpts = \{ \.\.\.normOpts, chunkGates: true \};/,
    'engine must select the chunk-gate emission for GDN',
  );
  assert.match(moduleSrc, /buildGdnStepWgsl\(gdnNormOpts\)/, 'gdn_step uses gdnNormOpts');
  assert.match(moduleSrc, /buildGdnConvStepWgsl\(gdnNormOpts\)/, 'fused gdn_conv_step uses gdnNormOpts');
});

// ---------------------------------------------------------------------------
// 2. JS mirror parity: the hoisted gate path is numerically identical to the
//    legacy per-token gate computation (same f32 formula, same inputs).
// ---------------------------------------------------------------------------
test('6605: hoisted chunk-gate JS mirror is bit-identical to the legacy path', () => {
  const dimsList = [
    { ssm_nk: 2, ssm_nv: 2, ssm_dk: 8, ssm_dv: 16, ssm_d_conv: 4 },
    { ssm_nk: 2, ssm_nv: 3, ssm_dk: 8, ssm_dv: 8, ssm_d_conv: 4 },
    { ssm_nk: 1, ssm_nv: 2, ssm_dk: 6, ssm_dv: 12, ssm_d_conv: 4 },
  ];
  for (const dims of dimsList) {
    for (const M of [1, 5]) {
      const c = makeCase(mulberry32(31 * M + dims.ssm_nk * 5 + dims.ssm_nv), dims, M);
      const convOut = randArr(mulberry32(M + 7), M * c.qkvDim, 1.1);
      const sLegacy = Float32Array.from(c.ssmState0);
      const sHoist = Float32Array.from(c.ssmState0);
      const yLegacy = jsGdnStepVectorized(c.cfg, convOut, c.z, c.alpha, c.beta, c.ssmConst, sLegacy, M);
      const yHoist = jsGdnStepVectorized(c.cfg, convOut, c.z, c.alpha, c.beta, c.ssmConst, sHoist, M, {
        chunkGates: true,
      });
      const tag = `M=${M} ${JSON.stringify(dims)}`;
      assert.equal(maxAbsDiff(yHoist, yLegacy), 0, `hoisted y must be bit-identical ${tag}`);
      assert.equal(maxAbsDiff(sHoist, sLegacy), 0, `hoisted state must be bit-identical ${tag}`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. Qwen3.5-0.8B GDN shape (ssm_nv == ssm_nk -> fused conv+step): M>1 chunked
//    prefill must match T single-token sequential decode calls.
// ---------------------------------------------------------------------------
test('6605: 0.8B shape (nv == nk) M>1 prefill matches sequential decode', () => {
  const dims = { ssm_nk: 16, ssm_nv: 16, ssm_dk: 128, ssm_dv: 128, ssm_d_conv: 4 };
  for (const T of [4, 8]) {
    for (let seed = 1; seed <= 2; seed++) {
      const c = makeCase(mulberry32(seed * 4099 + T), dims, T);
      const { cfg, vd, qkvDim } = c;
      const tag = `T=${T} seed=${seed}`;

      // Independent scalar reference: explicit conv pass -> scalar recurrence.
      const convRef = refGdnConv(c.qkv, c.convW, c.convState0, qkvDim, c.dc, T);
      const sRef = Float32Array.from(c.ssmState0);
      const yRef = refGdnStepScalar(cfg, Float32Array.from(convRef.out), c.z, c.alpha, c.beta, c.ssmConst, sRef, T);

      // Chunked prefill through the hoisted-gate mirror of the fused kernel.
      const convChunk = Float32Array.from(c.convState0);
      const sChunk = Float32Array.from(c.ssmState0);
      const yChunk = jsGdnConvStepFused(
        cfg, c.qkv, c.convW, convChunk, c.z, c.alpha, c.beta, c.ssmConst, sChunk, T, { chunkGates: true },
      );

      // Sequential single-token decode carrying both states.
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
          { chunkGates: true },
        );
        ySeq.set(yt, t * vd);
      }

      assert.ok(maxAbsDiff(yChunk, yRef) <= 1e-4, `0.8B y vs scalar ${tag} (${maxAbsDiff(yChunk, yRef)})`);
      assert.ok(maxAbsDiff(sChunk, sRef) <= 1e-4, `0.8B state vs scalar ${tag}`);
      assert.ok(maxAbsDiff(yChunk, ySeq) <= 1e-4, `0.8B chunked vs sequential y ${tag}`);
      assert.ok(maxAbsDiff(convChunk, convSeq) <= 1e-4, `0.8B conv_state ${tag}`);
      assert.ok(maxAbsDiff(sChunk, sSeq) <= 1e-4, `0.8B ssm_state ${tag}`);
    }
  }
});

// ---------------------------------------------------------------------------
// 4. Qwen3.5-2B GDN shape (ssm_nv != ssm_nk -> separate conv + step dispatch):
//    M>1 chunked prefill must match T single-token sequential decode calls.
// ---------------------------------------------------------------------------
test('6605: 2B shape (nv != nk) M>1 prefill matches sequential decode', () => {
  const dims = { ssm_nk: 16, ssm_nv: 32, ssm_dk: 128, ssm_dv: 128, ssm_d_conv: 4 };
  for (const T of [4, 8]) {
    for (let seed = 1; seed <= 2; seed++) {
      const c = makeCase(mulberry32(seed * 6151 + T), dims, T);
      const { cfg, vd, qkvDim } = c;
      const tag = `T=${T} seed=${seed}`;

      // Independent scalar reference: explicit conv pass -> scalar recurrence.
      const convRef = refGdnConv(c.qkv, c.convW, c.convState0, qkvDim, c.dc, T);
      const sRef = Float32Array.from(c.ssmState0);
      const yRef = refGdnStepScalar(cfg, Float32Array.from(convRef.out), c.z, c.alpha, c.beta, c.ssmConst, sRef, T);

      // Two-dispatch chunked prefill: standalone conv -> hoisted-gate step.
      const convChunk = Float32Array.from(c.convState0);
      const sChunk = Float32Array.from(c.ssmState0);
      const convOutChunk = jsGdnConvAll(cfg, c.qkv, c.convW, convChunk, T);
      const yChunk = jsGdnStepVectorized(
        cfg, convOutChunk, c.z, c.alpha, c.beta, c.ssmConst, sChunk, T, { chunkGates: true },
      );

      // Sequential single-token decode carrying both states.
      const convSeq = Float32Array.from(c.convState0);
      const sSeq = Float32Array.from(c.ssmState0);
      const ySeq = new Float32Array(T * vd);
      for (let t = 0; t < T; t++) {
        const convOutT = jsGdnConvAll(
          cfg,
          c.qkv.subarray(t * qkvDim, (t + 1) * qkvDim),
          c.convW,
          convSeq,
          1,
        );
        const yt = jsGdnStepVectorized(
          cfg,
          convOutT,
          c.z.subarray(t * vd, (t + 1) * vd),
          c.alpha.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.beta.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.ssmConst,
          sSeq,
          1,
          { chunkGates: true },
        );
        ySeq.set(yt, t * vd);
      }

      assert.ok(maxAbsDiff(yChunk, yRef) <= 1e-4, `2B y vs scalar ${tag} (${maxAbsDiff(yChunk, yRef)})`);
      assert.ok(maxAbsDiff(sChunk, sRef) <= 1e-4, `2B state vs scalar ${tag}`);
      assert.ok(maxAbsDiff(yChunk, ySeq) <= 1e-4, `2B chunked vs sequential y ${tag}`);
      assert.ok(maxAbsDiff(convChunk, convSeq) <= 1e-4, `2B conv_state ${tag}`);
      assert.ok(maxAbsDiff(sChunk, sSeq) <= 1e-4, `2B ssm_state ${tag}`);
    }
  }
});

// ---------------------------------------------------------------------------
// 5. Small generic nv != nk ratios (dk/dv tails, d_conv != 4) keep the same
//    chunk-vs-sequential parity on the two-dispatch path.
// ---------------------------------------------------------------------------
test('6605: generic nv != nk ratios keep chunk/sequential parity', () => {
  const dimsList = [
    { ssm_nk: 2, ssm_nv: 3, ssm_dk: 8, ssm_dv: 8, ssm_d_conv: 4 },
    { ssm_nk: 3, ssm_nv: 4, ssm_dk: 6, ssm_dv: 12, ssm_d_conv: 4 }, // dk % 4 != 0 tail
    { ssm_nk: 2, ssm_nv: 3, ssm_dk: 8, ssm_dv: 8, ssm_d_conv: 3 }, // generic conv fallback
    { ssm_nk: 1, ssm_nv: 2, ssm_dk: 128, ssm_dv: 128, ssm_d_conv: 4 }, // 128-lane reduce
  ];
  for (const dims of dimsList) {
    for (const T of [3, 7]) {
      const c = makeCase(mulberry32(T * 137 + dims.ssm_nk * 11 + dims.ssm_nv * 3), dims, T);
      const { cfg, vd, qkvDim } = c;
      const tag = `T=${T} ${JSON.stringify(dims)}`;

      const convRef = refGdnConv(c.qkv, c.convW, c.convState0, qkvDim, c.dc, T);
      const sRef = Float32Array.from(c.ssmState0);
      const yRef = refGdnStepScalar(cfg, Float32Array.from(convRef.out), c.z, c.alpha, c.beta, c.ssmConst, sRef, T);

      const convChunk = Float32Array.from(c.convState0);
      const sChunk = Float32Array.from(c.ssmState0);
      const yChunk = jsGdnStepVectorized(
        cfg, jsGdnConvAll(cfg, c.qkv, c.convW, convChunk, T), c.z, c.alpha, c.beta, c.ssmConst, sChunk, T,
        { chunkGates: true },
      );

      const convSeq = Float32Array.from(c.convState0);
      const sSeq = Float32Array.from(c.ssmState0);
      const ySeq = new Float32Array(T * vd);
      for (let t = 0; t < T; t++) {
        const convOutT = jsGdnConvAll(cfg, c.qkv.subarray(t * qkvDim, (t + 1) * qkvDim), c.convW, convSeq, 1);
        const yt = jsGdnStepVectorized(
          cfg, convOutT,
          c.z.subarray(t * vd, (t + 1) * vd),
          c.alpha.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.beta.subarray(t * cfg.ssm_nv, (t + 1) * cfg.ssm_nv),
          c.ssmConst, sSeq, 1, { chunkGates: true },
        );
        ySeq.set(yt, t * vd);
      }

      assert.ok(maxAbsDiff(yChunk, yRef) <= 1e-4, `y vs scalar ${tag} (${maxAbsDiff(yChunk, yRef)})`);
      assert.ok(maxAbsDiff(yChunk, ySeq) <= 1e-4, `chunked vs sequential y ${tag}`);
      assert.ok(maxAbsDiff(convChunk, convSeq) <= 1e-4, `conv_state ${tag}`);
      assert.ok(maxAbsDiff(sChunk, sSeq) <= 1e-4, `ssm_state ${tag}`);
    }
  }
});
